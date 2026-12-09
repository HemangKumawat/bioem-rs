//! Zero-dependency pure-Rust NVIDIA AMGX GPU solver and C-ABI library for `DUNEuro`.

pub mod amgx_ffi;
pub mod cem;
pub mod csr;
pub mod meg;
pub mod p1_fem;
pub mod pod_rom;
pub mod resourced;
pub mod source_models;

use std::ffi::{CStr, c_char, c_int};
use std::io::Write;
use std::path::Path;
use std::slice;

fn log_cabi_err(msg: &str) {
    let _ = writeln!(std::io::stderr().lock(), "[duneuro-amgx] {msg}");
}

pub use amgx_ffi::{AmgxError, AmgxIrSolver, AmgxPreset, AmgxSolver, DEFAULT_AMGX_LIB, SolveReport};
pub use cem::{
    CemElectrodeSpec, CemPatch, assemble_cem_coupled_csr, extract_cem_patches,
    parse_cem_electrodes_file, spmv_cem_all_patches_add, spmv_cem_patch_add,
    spmv_cem_volume_tissue_add,
};
pub use csr::{
    CsrError, affine_combine_csr, pin_first_dof_csr, residual_csr_parallel, spmv_csr_parallel,
    true_relative_residual_parallel,
};
pub use meg::{
    MegCoilGroup, MegQuadOrder, assemble_meg_secondary_rhs_batch, parse_meg_coils_file,
    post_process_meg_local_subtraction, primary_biot_savart_channels, tet_volume_and_grads,
};
pub use p1_fem::{
    AnisoMode, AssembledCsr, SymTensor3, TetMesh, assemble_p1_anisotropic_stiffness_csr,
    assemble_p1_stiffness_csr, load_gmsh2_tets, project_p1_all_tissues_into_basis_parallel,
    project_p1_anisotropic_mode_into_basis_parallel, select_scalp_cap_vertices,
    spmv_p1_anisotropic_mode_parallel, spmv_p1_pinned_parallel, spmv_p1_tissue_parallel,
    sym_tensor_is_spd, sym_tensor_isotropic, sym_tensor_matvec, sym_tensor_uniaxial,
};
pub use pod_rom::{
    orthonormalize_mgs2, project_csr_into_basis, reconstruct_from_basis, solve_dense_linear,
};
pub use resourced::{RESOURCED_YIELD_EXIT_CODE, ResourcedContext};
pub use source_models::{
    AffineLocalSubRhs, LocalSubConfig, LocalSubPatch, MeshAdjacency,
    assemble_local_subtraction_affine, assemble_local_subtraction_rhs,
    assemble_partial_integration_rhs, build_local_sub_patch, grad_u_infinity, u_infinity,
};

/// C-ABI solver options passed to [`duneuro_amgx_create`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CAmgxOptions {
    /// Solver relative residual tolerance (e.g. `1e-13`).
    pub tol: f64,
    /// Independent CPU true-residual acceptance ceiling (e.g. `1e-11`).
    pub max_true_rel: f64,
    /// Maximum PCG iterations per RHS (e.g. `400`).
    pub max_iters: i32,
    /// Non-zero to apply `DUNEuro`'s symmetric `fixFirstDOF` pinning on `K` and zero `rhs[:, 0]`.
    pub pin_first_dof: i32,
    /// Non-zero to run independent parallel FP64 CPU true-residual verification per RHS.
    pub check_true_residual: i32,
    /// NULL for default (`pcg_classical`), preset name, or path to a declarative `registry/solvers/*.json` file.
    pub preset_cstr: *const c_char,
    /// NULL for default portable soname (`libamgxsh.so`) or NUL-terminated UTF-8 path to `libamgxsh.so`.
    pub lib_path_cstr: *const c_char,
}

/// C-ABI summary metrics written by [`duneuro_amgx_solve`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CAmgxReport {
    /// AMG hierarchy setup time in seconds.
    pub setup_seconds: f64,
    /// Pure GPU upload + solve + download time in seconds.
    pub pure_gpu_seconds: f64,
    /// Independent parallel Rust CPU true-residual verification time in seconds.
    pub verify_seconds: f64,
    /// Maximum true FP64 relative residual `||K x - b||_2 / ||b||_2`.
    pub max_true_rel_residual: f64,
    /// Maximum PCG iterations on any RHS.
    pub max_iterations: i32,
    /// Total PCG iterations across all RHS.
    pub total_iterations: i32,
}

/// Opaque C-ABI handle owning a persistent GPU [`AmgxSolver`] and options.
#[derive(Debug)]
pub struct AmgxHandle {
    solver: AmgxSolver,
    pin_first_dof: bool,
    check_true_residual: bool,
    max_true_rel: f64,
    resourced: ResourcedContext,
}

/// Create a persistent GPU AMGX solver handle on a fixed CSR sparsity graph.
///
/// Returns NULL on error. Must be freed with [`duneuro_amgx_destroy`].
///
/// # Safety
/// - `row_ptr` must point to `n + 1` valid `i32` values.
/// - `col_idx` and `values` must point to `nnz` valid elements.
/// - `opts` must be a valid non-null [`CAmgxOptions`] pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn duneuro_amgx_create(
    n: usize,
    nnz: usize,
    row_ptr: *const i32,
    col_idx: *const i32,
    values: *const f64,
    opts: *const CAmgxOptions,
) -> *mut AmgxHandle {
    if row_ptr.is_null() || col_idx.is_null() || values.is_null() || opts.is_null() || n == 0 {
        return std::ptr::null_mut();
    }
    // SAFETY: Caller guarantees `opts` points to an initialized `CAmgxOptions`.
    let opt = unsafe { *opts };
    // SAFETY: Caller guarantees `row_ptr` has `n + 1` readable elements.
    let rp = unsafe { slice::from_raw_parts(row_ptr, n + 1) };
    // SAFETY: Caller guarantees `col_idx` has `nnz` readable elements.
    let ci = unsafe { slice::from_raw_parts(col_idx, nnz) };
    // SAFETY: Caller guarantees `values` has `nnz` readable elements.
    let vals = unsafe { slice::from_raw_parts(values, nnz) };

    let preset_name = if opt.preset_cstr.is_null() {
        "pcg_classical"
    } else {
        // SAFETY: Caller guarantees `preset_cstr` is a valid NUL-terminated string.
        match unsafe { CStr::from_ptr(opt.preset_cstr) }.to_str() {
            Ok(s) => s,
            Err(_) => return std::ptr::null_mut(),
        }
    };
    let lib_path = if opt.lib_path_cstr.is_null() {
        DEFAULT_AMGX_LIB
    } else {
        // SAFETY: Caller guarantees `lib_path_cstr` is a valid NUL-terminated string.
        match unsafe { CStr::from_ptr(opt.lib_path_cstr) }.to_str() {
            Ok(s) => s,
            Err(_) => return std::ptr::null_mut(),
        }
    };
    let pin = opt.pin_first_dof != 0;
    let final_vals = if pin {
        match pin_first_dof_csr(rp, ci, vals, 1.0) {
            Ok(v) => v,
            Err(err) => {
                log_cabi_err(&format!("pin_first_dof error: {err}"));
                return std::ptr::null_mut();
            }
        }
    } else {
        vals.to_vec()
    };

    let p = Path::new(preset_name);
    let solver_res = if p.extension().and_then(|e| e.to_str()) == Some("json") || p.is_file() {
        match std::fs::read_to_string(p) {
            Ok(cfg_json) => {
                AmgxSolver::from_config_json(rp.to_vec(), ci.to_vec(), final_vals, &cfg_json, lib_path)
            }
            Err(err) => {
                log_cabi_err(&format!(
                    "failed reading solver config '{}': {err}",
                    p.display()
                ));
                return std::ptr::null_mut();
            }
        }
    } else {
        match AmgxPreset::parse(preset_name) {
            Ok(preset) => AmgxSolver::new(
                rp.to_vec(),
                ci.to_vec(),
                final_vals,
                preset,
                opt.tol,
                opt.max_iters,
                lib_path,
            ),
            Err(err) => {
                log_cabi_err(&format!("invalid preset '{preset_name}': {err}"));
                return std::ptr::null_mut();
            }
        }
    };
    let solver = match solver_res {
        Ok(s) => s,
        Err(err) => {
            log_cabi_err(&format!("create error: {err}"));
            return std::ptr::null_mut();
        }
    };

    let handle = Box::new(AmgxHandle {
        solver,
        pin_first_dof: pin,
        check_true_residual: opt.check_true_residual != 0,
        max_true_rel: opt.max_true_rel,
        resourced: ResourcedContext::from_env(),
    });
    Box::into_raw(handle)
}

/// Replace CSR nonzero values on an existing GPU handle (for fast affine `K(sigma)` updates)
/// and re-run AMG setup. Returns `0` on success.
///
/// # Safety
/// - `handle` must be a live handle returned by [`duneuro_amgx_create`].
/// - `values` must point to `nnz` readable `f64` elements.
/// - `setup_seconds_out` may be NULL or point to writable `f64` storage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn duneuro_amgx_update_values(
    handle: *mut AmgxHandle,
    nnz: usize,
    values: *const f64,
    setup_seconds_out: *mut f64,
) -> c_int {
    if handle.is_null() || values.is_null() {
        return 1;
    }
    // SAFETY: Caller guarantees `handle` is exclusively accessed and live.
    let h = unsafe { &mut *handle };
    if nnz != h.solver.nnz() {
        return 2;
    }
    // SAFETY: Caller guarantees `values` has `nnz` readable elements.
    let vals = unsafe { slice::from_raw_parts(values, nnz) };
    let final_vals = if h.pin_first_dof {
        match pin_first_dof_csr(h.solver.row_ptr(), h.solver.col_idx(), vals, 1.0) {
            Ok(v) => v,
            Err(_) => return 3,
        }
    } else {
        vals.to_vec()
    };
    let Ok(sec) = h.solver.update_values(final_vals) else {
        return 4;
    };
    if !setup_seconds_out.is_null() {
        // SAFETY: Caller guarantees `setup_seconds_out` is valid writable storage.
        unsafe {
            *setup_seconds_out = sec;
        }
    }
    0
}

/// Combine `n_comp` compartment unit-stiffness arrays `K(sigma) = sum_c sigma_c K^(c)` on CPU in
/// parallel, apply `fixFirstDOF` if configured on `handle`, upload to GPU, and re-run AMG setup.
/// Returns `0` on success.
///
/// # Safety
/// - `handle` must be live.
/// - `sigmas` and `unit_ptrs` must each point to `n_comp` elements, and each `unit_ptrs[c]` must
///   point to `handle.nnz` readable `f64` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn duneuro_amgx_update_affine(
    handle: *mut AmgxHandle,
    n_comp: usize,
    sigmas: *const f64,
    unit_ptrs: *const *const f64,
    setup_seconds_out: *mut f64,
) -> c_int {
    if handle.is_null() || sigmas.is_null() || unit_ptrs.is_null() || n_comp == 0 {
        return 1;
    }
    // SAFETY: Caller guarantees `handle` is live and exclusively accessed.
    let h = unsafe { &mut *handle };
    let nnz = h.solver.nnz();
    // SAFETY: Caller guarantees `sigmas` has `n_comp` elements.
    let sig_slice = unsafe { slice::from_raw_parts(sigmas, n_comp) };
    // SAFETY: Caller guarantees `unit_ptrs` has `n_comp` pointers.
    let ptr_slice = unsafe { slice::from_raw_parts(unit_ptrs, n_comp) };
    let mut unit_slices: Vec<&[f64]> = Vec::with_capacity(n_comp);
    for &p in ptr_slice {
        if p.is_null() {
            return 2;
        }
        // SAFETY: Caller guarantees each `unit_ptrs[c]` has `nnz` readable `f64` elements.
        unit_slices.push(unsafe { slice::from_raw_parts(p, nnz) });
    }
    let Ok(combined) = affine_combine_csr(
        h.solver.row_ptr(),
        h.solver.col_idx(),
        sig_slice,
        &unit_slices,
        h.pin_first_dof,
    ) else {
        return 3;
    };
    let Ok(sec) = h.solver.update_values(combined) else {
        return 4;
    };
    if !setup_seconds_out.is_null() {
        // SAFETY: Caller guarantees `setup_seconds_out` is writable.
        unsafe {
            *setup_seconds_out = sec;
        }
    }
    0
}

/// Solve `n_rhs` row-major right-hand sides on an existing GPU handle.
/// Returns `0` on success, `75` if `resourced` requested cooperative yield, or small error code.
///
/// # Safety
/// - `handle` must be live.
/// - `rhs_flat` and `sol_flat` must point to `n_rhs * n` elements (`sol_flat` writable).
/// - `x0_flat` and `report_out` may be NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn duneuro_amgx_solve(
    handle: *const AmgxHandle,
    n_rhs: usize,
    rhs_flat: *const f64,
    x0_flat: *const f64,
    sol_flat: *mut f64,
    report_out: *mut CAmgxReport,
) -> c_int {
    if handle.is_null() || rhs_flat.is_null() || sol_flat.is_null() || n_rhs == 0 {
        return 1;
    }
    // SAFETY: Caller guarantees `handle` is live for the duration of the call.
    let h = unsafe { &*handle };
    let n = h.solver.n();
    let total = n_rhs.saturating_mul(n);
    // SAFETY: Caller guarantees `rhs_flat` has `n_rhs * n` readable elements.
    let rhs = unsafe { slice::from_raw_parts(rhs_flat, total) };
    // SAFETY: Caller guarantees `sol_flat` has `n_rhs * n` writable elements.
    let sol_dst = unsafe { slice::from_raw_parts_mut(sol_flat, total) };
    let x0 = if x0_flat.is_null() {
        None
    } else {
        // SAFETY: Caller guarantees `x0_flat` has `n_rhs * n` readable elements.
        Some(unsafe { slice::from_raw_parts(x0_flat, total) })
    };

    let mut rhs_buf = rhs.to_vec();
    if h.pin_first_dof {
        for r in 0..n_rhs {
            rhs_buf[r * n] = 0.0;
        }
    }

    let (sol, rep) = match h.solver.solve_many_with_resourced(
        &rhs_buf,
        x0,
        h.check_true_residual,
        h.max_true_rel,
        Some(&h.resourced),
    ) {
        Ok(pair) => pair,
        Err(AmgxError::Yielded { .. }) => return RESOURCED_YIELD_EXIT_CODE,
        Err(err) => {
            log_cabi_err(&format!("solve error: {err}"));
            return 5;
        }
    };
    sol_dst.copy_from_slice(&sol);

    if !report_out.is_null() {
        let c_rep = CAmgxReport {
            setup_seconds: rep.setup_seconds,
            pure_gpu_seconds: rep.pure_gpu_seconds,
            verify_seconds: rep.verify_seconds,
            max_true_rel_residual: rep.max_true_rel_residual,
            max_iterations: i32::try_from(rep.max_iterations).unwrap_or(i32::MAX),
            total_iterations: i32::try_from(rep.total_iterations).unwrap_or(i32::MAX),
        };
        // SAFETY: Caller guarantees `report_out` is valid writable storage.
        unsafe {
            *report_out = c_rep;
        }
    }
    0
}

/// Destroy an [`AmgxHandle`] allocated by [`duneuro_amgx_create`]. Safe on NULL.
///
/// # Safety
/// `handle` must be NULL or a live pointer previously returned by [`duneuro_amgx_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn duneuro_amgx_destroy(handle: *mut AmgxHandle) {
    if !handle.is_null() {
        // SAFETY: Reclaims the `Box<AmgxHandle>` created via `Box::into_raw`.
        drop(unsafe { Box::from_raw(handle) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pin_first_dof_matches_symmetric_zeroing() {
        let rp = [0, 3, 6, 9];
        let ci = [0, 1, 2, 0, 1, 2, 0, 1, 2];
        let vals = [4.0, -1.0, -0.5, -1.0, 5.0, -2.0, -0.5, -2.0, 6.0];
        let pinned = pin_first_dof_csr(&rp, &ci, &vals, 1.0).expect("pin must succeed");
        assert_eq!(pinned, vec![1.0, 0.0, 0.0, 0.0, 5.0, -2.0, 0.0, -2.0, 6.0]);
    }

    #[test]
    fn affine_combine_then_pin_exact() {
        let rp = [0, 2, 4];
        let ci = [0, 1, 0, 1];
        let k0 = [2.0, -1.0, -1.0, 2.0];
        let k1 = [1.0, -0.5, -0.5, 3.0];
        let combined =
            affine_combine_csr(&rp, &ci, &[0.3, 1.5], &[&k0, &k1], true).expect("combine");
        assert!((combined[0] - 1.0).abs() < 1e-15);
        assert!((combined[1]).abs() < 1e-15);
        assert!((combined[2]).abs() < 1e-15);
        assert!((combined[3] - (0.3 * 2.0 + 1.5 * 3.0)).abs() < 1e-15);
    }

    #[test]
    fn parallel_true_residual_exact_zero() {
        let rp = [0, 2, 4];
        let ci = [0, 1, 0, 1];
        let vals = [3.0, -1.0, -1.0, 4.0];
        let x = [2.0, -1.0];
        let b = [7.0, -6.0];
        let rel = true_relative_residual_parallel(&rp, &ci, &vals, &x, &b).expect("residual");
        assert!(rel < 1e-15, "expected exact zero residual, got {rel}");
    }

    #[test]
    fn adversarial_csr_and_preset_reject_bad_inputs() {
        // Missing (0,0) diagonal entry in row 0 must fail closed
        let rp = [0, 1, 2];
        let ci = [1, 0];
        let vals = [-1.0, -1.0];
        assert_eq!(
            pin_first_dof_csr(&rp, &ci, &vals, 1.0),
            Err(CsrError::MissingOriginDiag(0))
        );
        // Unknown preset must fail closed
        assert!(AmgxPreset::parse("bogus_solver").is_err());
        // Mismatched row_ptr terminal nnz must fail closed
        assert!(matches!(
            csr::validate_csr(&[0, 2, 99], &ci, &vals),
            Err(CsrError::InvalidLayout(_))
        ));
        // Empty external JSON config must fail closed before dlopen
        assert!(matches!(
            AmgxSolver::from_config_json(
                vec![0, 1],
                vec![0],
                vec![1.0],
                "   \n\t  ",
                DEFAULT_AMGX_LIB
            ),
            Err(AmgxError::InvalidConfig(_))
        ));
        // Default AMGX library must be a portable soname, never a machine-specific path
        assert_eq!(DEFAULT_AMGX_LIB, "libamgxsh.so");
    }
}
