//! Native pure-Rust CLI for GPU AMGX self-test, Gmsh P1 FEM assembly, and multi-million-DOF EEG transfer solves.

use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use duneuro_amgx::{
    AffineLocalSubRhs, AmgxIrSolver, AmgxPreset, AmgxSolver, AnisoMode, DEFAULT_AMGX_LIB,
    LocalSubConfig, MegQuadOrder, MeshAdjacency, ResourcedContext, SymTensor3,
    assemble_cem_coupled_csr, assemble_local_subtraction_affine, assemble_local_subtraction_rhs,
    assemble_meg_secondary_rhs_batch, assemble_p1_anisotropic_stiffness_csr,
    assemble_p1_stiffness_csr, assemble_partial_integration_rhs, extract_cem_patches,
    load_gmsh2_tets, orthonormalize_mgs2, parse_cem_electrodes_file, parse_meg_coils_file,
    pin_first_dof_csr, post_process_meg_local_subtraction, primary_biot_savart_channels,
    project_p1_all_tissues_into_basis_parallel, reconstruct_from_basis, select_scalp_cap_vertices,
    solve_dense_linear, spmv_cem_all_patches_add, spmv_csr_parallel,
    spmv_p1_anisotropic_mode_parallel, spmv_p1_pinned_parallel, spmv_p1_tissue_parallel,
    sym_tensor_isotropic, sym_tensor_uniaxial,
};

fn build_3d_jump_laplacian(m: usize) -> (Vec<i32>, Vec<i32>, Vec<f64>) {
    let n = m * m * m;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::with_capacity(n * 7);
    let mut values = Vec::with_capacity(n * 7);

    let center = f64::from(u32::try_from(m).unwrap_or(1)) * 0.5;
    let weight = |x: usize, y: usize, z: usize| -> f64 {
        let dx = f64::from(u32::try_from(x).unwrap_or(0)) - center;
        let dy = f64::from(u32::try_from(y).unwrap_or(0)) - center;
        let dz = f64::from(u32::try_from(z).unwrap_or(0)) - center;
        let r = (dx * dx + dy * dy + dz * dz).sqrt();
        if r > 0.23 * center * 2.0 && r < 0.37 * center * 2.0 {
            (1.0_f64 / 188.0).sqrt()
        } else {
            1.0
        }
    };

    row_ptr.push(0);
    for z in 0..m {
        for y in 0..m {
            for x in 0..m {
                let row = (z * m + y) * m + x;
                let w_self = weight(x, y, z);
                let mut entries: Vec<(usize, f64)> = Vec::with_capacity(7);
                let mut deg = 0.0_f64;
                let nbrs = [
                    (x > 0).then(|| (x - 1, y, z)),
                    (x + 1 < m).then(|| (x + 1, y, z)),
                    (y > 0).then(|| (x, y - 1, z)),
                    (y + 1 < m).then(|| (x, y + 1, z)),
                    (z > 0).then(|| (x, y, z - 1)),
                    (z + 1 < m).then(|| (x, y, z + 1)),
                ];
                for (nx, ny, nz) in nbrs.into_iter().flatten() {
                    let col = (nz * m + ny) * m + nx;
                    let w_nbr = weight(nx, ny, nz);
                    entries.push((col, -w_self * w_nbr));
                    deg += 1.0;
                }
                // Dirichlet-like shift + interior Laplacian gives strictly SPD matrix
                entries.push((row, (deg + 0.01) * w_self * w_self));
                entries.sort_unstable_by_key(|&(c, _)| c);
                for (c, v) in entries {
                    col_idx.push(i32::try_from(c).unwrap_or(0));
                    values.push(v);
                }
                row_ptr.push(i32::try_from(col_idx.len()).unwrap_or(0));
            }
        }
    }
    (row_ptr, col_idx, values)
}

fn parse_sigma_map(spec: &str) -> Result<BTreeMap<u16, f64>, String> {
    let mut map = BTreeMap::new();
    for part in spec.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let (k, v) = p
            .split_once('=')
            .ok_or_else(|| format!("expected tag=sigma pair, got '{p}'"))?;
        let tag: u16 = k
            .trim()
            .parse()
            .map_err(|e| format!("invalid tag '{k}': {e}"))?;
        let sig: f64 = v
            .trim()
            .parse()
            .map_err(|e| format!("invalid conductivity '{v}': {e}"))?;
        map.insert(tag, sig);
    }
    if map.is_empty() {
        return Err("empty conductivity map".to_owned());
    }
    Ok(map)
}

fn build_solver_from_arg(
    rp: Vec<i32>,
    ci: Vec<i32>,
    vals: Vec<f64>,
    preset_or_json: &str,
    tol: f64,
    max_iters: i32,
    lib_path: &str,
) -> Result<(AmgxSolver, String), String> {
    let p = Path::new(preset_or_json);
    if p.extension().and_then(|e| e.to_str()) == Some("json") || p.is_file() {
        let cfg_json = std::fs::read_to_string(p)
            .map_err(|e| format!("failed reading solver config '{}': {e}", p.display()))?;
        let label = p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("external_json")
            .to_owned();
        let slv = AmgxSolver::from_config_json(rp, ci, vals, &cfg_json, lib_path)
            .map_err(|e| e.to_string())?;
        Ok((slv, label))
    } else {
        let preset = AmgxPreset::parse(preset_or_json).map_err(|e| e.to_string())?;
        let slv = AmgxSolver::new(rp, ci, vals, preset, tol, max_iters, lib_path)
            .map_err(|e| e.to_string())?;
        Ok((slv, preset.as_str().to_owned()))
    }
}

#[expect(clippy::too_many_lines, reason = "CLI orchestration for Gmsh load, assembly, batched GPU solve, and JSON report")]
fn run_solve_msh(args: &[String], out: &mut impl Write) -> ExitCode {
    let Some(mesh_path) = args.get(2) else {
        let _ = writeln!(
            out,
            "Usage: duneuro-amgx solve-msh <mesh.msh> <tag=sigma,...> [n_elec=64] [preset_or_solver.json] [threads=16] [batch=8]"
        );
        return ExitCode::from(2);
    };
    let Some(sigma_spec) = args.get(3) else {
        let _ = writeln!(io::stderr().lock(), "error: missing tag=sigma,... argument");
        return ExitCode::from(2);
    };
    let n_elec: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(64);
    let preset_str = args.get(5).map_or("pcg_classical", String::as_str);
    let threads: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(16);
    let batch_rhs: usize = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(8).max(1);
    let lib_path = env::var("AMGX_LIB_PATH").unwrap_or_else(|_| DEFAULT_AMGX_LIB.to_owned());

    let sigmas = match parse_sigma_map(sigma_spec) {
        Ok(m) => m,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let t_load = Instant::now();
    let mesh = match load_gmsh2_tets(Path::new(mesh_path)) {
        Ok(m) => m,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let load_s = t_load.elapsed().as_secs_f64();
    let n_nodes = mesh.nodes.len();
    let n_tets = mesh.tets.len();

    let elecs = select_scalp_cap_vertices(&mesh, n_elec);
    if elecs.len() < 2 {
        let _ = writeln!(io::stderr().lock(), "error: found fewer than 2 scalp vertices");
        return ExitCode::FAILURE;
    }

    let t_asm = Instant::now();
    let csr = match assemble_p1_stiffness_csr(&mesh, &sigmas, threads) {
        Ok(c) => c,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let asm_s = t_asm.elapsed().as_secs_f64();
    let nnz = csr.values.len();
    // Free mesh memory before uploading CSR to GPU
    drop(mesh);

    let vals = match pin_first_dof_csr(&csr.row_ptr, &csr.col_idx, &csr.values, 1.0) {
        Ok(v) => v,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };
    drop(csr.values);

    let (solver, solver_label) = match build_solver_from_arg(
        csr.row_ptr,
        csr.col_idx,
        vals,
        preset_str,
        1e-12,
        800,
        &lib_path,
    ) {
        Ok(pair) => pair,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };

    // Solve N_elec - 1 grounded EEG transfer columns in bounded-RAM batches
    let n_rhs_total = elecs.len() - 1;
    let ref_v = elecs[0];
    let mut total_gpu_s = 0.0_f64;
    let mut total_verify_s = 0.0_f64;
    let mut max_iters = 0_usize;
    let mut max_true_rel = 0.0_f64;
    let mut setup_s = 0.0_f64;

    let mut done = 0_usize;
    while done < n_rhs_total {
        let cur = (n_rhs_total - done).min(batch_rhs);
        let mut rhs_batch = vec![0.0_f64; cur * n_nodes];
        for b in 0..cur {
            let ev = elecs[1 + done + b];
            let base = b * n_nodes;
            if ev != 0 {
                rhs_batch[base + ev] = 1.0;
            }
            if ref_v != 0 {
                rhs_batch[base + ref_v] -= 1.0;
            }
        }
        match solver.solve_many(&rhs_batch, None, true, 1e-10) {
            Ok((_sol, rep)) => {
                if done == 0 {
                    setup_s = rep.setup_seconds;
                }
                total_gpu_s += rep.pure_gpu_seconds;
                total_verify_s += rep.verify_seconds;
                max_iters = max_iters.max(rep.max_iterations);
                max_true_rel = max_true_rel.max(rep.max_true_rel_residual);
            }
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "error: {e}");
                return ExitCode::FAILURE;
            }
        }
        done += cur;
    }

    let ms_per_ch = total_gpu_s * 1000.0 / f64::from(u32::try_from(n_rhs_total).unwrap_or(1));
    let _ = writeln!(
        out,
        "{{\"mesh\":\"{mesh_path}\",\"n_nodes\":{n_nodes},\"n_tets\":{n_tets},\"nnz\":{nnz},\"n_rhs\":{n_rhs_total},\"preset\":\"{solver_label}\",\"load_s\":{load_s:.3},\"assemble_s\":{asm_s:.3},\"amg_setup_s\":{setup_s:.4},\"gpu_solve_s\":{total_gpu_s:.3},\"ms_per_ch\":{ms_per_ch:.2},\"cpu_verify_s\":{total_verify_s:.3},\"max_iters\":{max_iters},\"max_true_rel\":{max_true_rel:.3e}}}"
    );
    ExitCode::SUCCESS
}

fn run_dump_csr(args: &[String], out: &mut impl Write) -> ExitCode {
    let (Some(mesh_path), Some(sigma_spec), Some(prefix)) = (args.get(2), args.get(3), args.get(4))
    else {
        let _ = writeln!(out, "Usage: duneuro-amgx dump-csr <mesh.msh> <tag=sigma,...> <out_prefix>");
        return ExitCode::from(2);
    };
    let sigmas = match parse_sigma_map(sigma_spec) {
        Ok(m) => m,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mesh = match load_gmsh2_tets(Path::new(mesh_path)) {
        Ok(m) => m,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let csr = match assemble_p1_stiffness_csr(&mesh, &sigmas, 8) {
        Ok(c) => c,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let save_indices = |suffix: &str, data: &[i32]| -> io::Result<()> {
        let mut f = std::fs::File::create(format!("{prefix}.{suffix}"))?;
        let mut buf = Vec::with_capacity(data.len() * 4);
        for &v in data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        f.write_all(&buf)
    };
    let save_values = |suffix: &str, data: &[f64]| -> io::Result<()> {
        let mut f = std::fs::File::create(format!("{prefix}.{suffix}"))?;
        let mut buf = Vec::with_capacity(data.len() * 8);
        for &v in data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        f.write_all(&buf)
    };
    if let Err(e) = save_indices("rp.i32", &csr.row_ptr)
        .and_then(|()| save_indices("ci.i32", &csr.col_idx))
        .and_then(|()| save_values("val.f64", &csr.values))
    {
        let _ = writeln!(io::stderr().lock(), "error writing CSR: {e}");
        return ExitCode::FAILURE;
    }
    let _ = writeln!(out, "{{\"n\":{},\"nnz\":{}}}", csr.n, csr.values.len());
    ExitCode::SUCCESS
}

#[expect(clippy::too_many_lines, reason = "zero-setup discrete adjoint conductivity sensitivity + Euler & FD gatekeepers")]
fn run_adjoint_sigma(args: &[String], out: &mut impl Write) -> ExitCode {
    let (Some(mesh_path), Some(sigma_spec)) = (args.get(2), args.get(3)) else {
        let _ = writeln!(
            out,
            "Usage: duneuro-amgx adjoint-sigma <mesh.msh> <tag=sigma,...> [n_elec=16] [preset_or_json] [threads=16] [fd_tag]"
        );
        return ExitCode::from(2);
    };
    let n_elec: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(16);
    let preset_str = args.get(5).map_or("pcg_classical", String::as_str);
    let threads: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(16);
    let fd_tag_opt: Option<u16> = args.get(7).and_then(|s| s.parse().ok());
    let lib_path = env::var("AMGX_LIB_PATH").unwrap_or_else(|_| DEFAULT_AMGX_LIB.to_owned());

    let sigmas = match parse_sigma_map(sigma_spec) {
        Ok(m) => m,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mesh = match load_gmsh2_tets(Path::new(mesh_path)) {
        Ok(m) => m,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let csr = match assemble_p1_stiffness_csr(&mesh, &sigmas, threads) {
        Ok(c) => c,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let n_nodes = csr.n;
    let pinned_vals = match pin_first_dof_csr(&csr.row_ptr, &csr.col_idx, &csr.values, 1.0) {
        Ok(v) => v,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let (mut solver, solver_label) = match build_solver_from_arg(
        csr.row_ptr,
        csr.col_idx,
        pinned_vals,
        preset_str,
        1e-13,
        400,
        &lib_path,
    ) {
        Ok(p) => p,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let elecs = select_scalp_cap_vertices(&mesh, n_elec);
    let ref_v = elecs[0];
    let n_rhs = elecs.len().saturating_sub(1);
    let mut rhs_base = vec![0.0_f64; n_rhs * n_nodes];
    for (r, &ev) in elecs.iter().skip(1).enumerate() {
        let base = r * n_nodes;
        if ref_v != 0 {
            rhs_base[base + ref_v] = -1.0;
        }
        if ev != 0 {
            rhs_base[base + ev] = 1.0;
        }
    }

    let (t_base, rep_base) = match solver.solve_many(&rhs_base, None, true, 1e-11) {
        Ok(p) => p,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "base solve error: {e}");
            return ExitCode::FAILURE;
        }
    };

    // Reuse the EXACT SAME GPU AMG hierarchy (0.000 s re-setup!) for all compartment adjoints!
    let mut sum_dt = vec![0.0_f64; n_rhs * n_nodes];
    let mut adjoint_gpu_s = 0.0_f64;
    let mut adjoint_spmv_s = 0.0_f64;
    let mut fd_adj_target: Option<Vec<f64>> = None;

    for (&tag, &sig) in &sigmas {
        let mut single_map: BTreeMap<u16, f64> = sigmas.keys().map(|&k| (k, 0.0)).collect();
        single_map.insert(tag, sig);
        let comp_csr = match assemble_p1_stiffness_csr(&mesh, &single_map, threads) {
            Ok(c) => c,
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "comp assemble error: {e}");
                return ExitCode::FAILURE;
            }
        };
        let comp_zeroed = match pin_first_dof_csr(&comp_csr.row_ptr, &comp_csr.col_idx, &comp_csr.values, 0.0) {
            Ok(v) => v,
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "comp zero error: {e}");
                return ExitCode::FAILURE;
            }
        };

        let ts0 = Instant::now();
        let mut rhs_adj = vec![0.0_f64; n_rhs * n_nodes];
        for r in 0..n_rhs {
            let off = r * n_nodes;
            let f_col = match spmv_csr_parallel(
                &comp_csr.row_ptr,
                &comp_csr.col_idx,
                &comp_zeroed,
                &t_base[off..off + n_nodes],
                -1.0,
            ) {
                Ok(v) => v,
                Err(e) => {
                    let _ = writeln!(io::stderr().lock(), "spmv error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            rhs_adj[off..off + n_nodes].copy_from_slice(&f_col);
        }
        adjoint_spmv_s += ts0.elapsed().as_secs_f64();

        let (dt_k, rep_k) = match solver.solve_many(&rhs_adj, None, true, 1e-11) {
            Ok(p) => p,
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "adjoint solve error for tag {tag}: {e}");
                return ExitCode::FAILURE;
            }
        };
        adjoint_gpu_s += rep_k.pure_gpu_seconds;
        for (acc, &val) in sum_dt.iter_mut().zip(&dt_k) {
            *acc += val;
        }
        if fd_tag_opt == Some(tag) {
            fd_adj_target = Some(dt_k);
        }
    }

    // Falsifier Gate 1: Exact Euler homogeneity identity `||sum_k dT/dln(sigma_k) + T|| / ||T||`
    let mut max_euler_rel = 0.0_f64;
    for r in 0..n_rhs {
        let off = r * n_nodes;
        let mut diff_sq = 0.0_f64;
        let mut base_sq = 0.0_f64;
        for i in 0..n_nodes {
            let d = sum_dt[off + i] + t_base[off + i];
            diff_sq += d * d;
            base_sq += t_base[off + i] * t_base[off + i];
        }
        max_euler_rel = max_euler_rel.max((diff_sq / base_sq.max(1e-30)).sqrt());
    }

    // Falsifier Gate 2 (optional): Independent centered finite-difference cross-check on `fd_tag`
    let mut max_fd_rel = -1.0_f64;
    if let (Some(fd_tag), Some(adj_sol)) = (fd_tag_opt, fd_adj_target) {
        let delta = 1e-5_f64;
        let base_sig = sigmas[&fd_tag];
        let mut s_plus = sigmas.clone();
        s_plus.insert(fd_tag, base_sig * delta.exp());
        let mut s_minus = sigmas.clone();
        s_minus.insert(fd_tag, base_sig * (-delta).exp());

        let c_p = assemble_p1_stiffness_csr(&mesh, &s_plus, threads).expect("fd plus asm");
        let v_p = pin_first_dof_csr(&c_p.row_ptr, &c_p.col_idx, &c_p.values, 1.0).expect("fd plus pin");
        let _ = solver.update_values(v_p).expect("fd plus update");
        let (t_p, _) = solver.solve_many(&rhs_base, None, true, 1e-11).expect("fd plus solve");

        let c_m = assemble_p1_stiffness_csr(&mesh, &s_minus, threads).expect("fd minus asm");
        let v_m = pin_first_dof_csr(&c_m.row_ptr, &c_m.col_idx, &c_m.values, 1.0).expect("fd minus pin");
        let _ = solver.update_values(v_m).expect("fd minus update");
        let (t_m, _) = solver.solve_many(&rhs_base, None, true, 1e-11).expect("fd minus solve");

        max_fd_rel = 0.0;
        for r in 0..n_rhs {
            let off = r * n_nodes;
            let mut diff_sq = 0.0_f64;
            let mut ref_sq = 0.0_f64;
            for i in 0..n_nodes {
                let fd_val = (t_p[off + i] - t_m[off + i]) / (2.0 * delta);
                let d = adj_sol[off + i] - fd_val;
                diff_sq += d * d;
                ref_sq += adj_sol[off + i] * adj_sol[off + i];
            }
            max_fd_rel = max_fd_rel.max((diff_sq / ref_sq.max(1e-30)).sqrt());
        }
    }

    let _ = writeln!(
        out,
        "{{\"mode\":\"adjoint-sigma\",\"mesh\":\"{mesh_path}\",\"n_nodes\":{n_nodes},\"n_tets\":{},\"n_tissues\":{},\"n_rhs\":{n_rhs},\"preset\":\"{solver_label}\",\"amg_setup_s\":{:.4},\"adjoint_re_setup_s\":0.0,\"base_gpu_s\":{:.3},\"adjoint_all_tissues_gpu_s\":{adjoint_gpu_s:.3},\"adjoint_spmv_s\":{adjoint_spmv_s:.3},\"max_euler_rel_err\":{max_euler_rel:.3e},\"fd_check_tag\":{},\"max_fd_rel_err\":{max_fd_rel:.3e}}}",
        mesh.tets.len(),
        sigmas.len(),
        rep_base.setup_seconds,
        rep_base.pure_gpu_seconds,
        fd_tag_opt.map_or(-1_i32, i32::from),
    );
    if max_euler_rel < 1e-11 && (max_fd_rel < 0.0 || max_fd_rel < 1e-7) {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

#[expect(clippy::too_many_lines, reason = "CLI orchestration for mixed-precision FP32-AMG + FP64-IR benchmark")]
fn run_solve_msh_ir(args: &[String], out: &mut impl Write) -> ExitCode {
    let (Some(mesh_path), Some(sigma_spec)) = (args.get(2), args.get(3)) else {
        let _ = writeln!(
            out,
            "Usage: duneuro-amgx solve-msh-ir <mesh.msh> <tag=sigma,...> [n_elec=64] [preset=pcg_classical] [threads=16] [batch=8]"
        );
        return ExitCode::from(2);
    };
    let n_elec: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(64);
    let preset_str = args.get(5).map_or("pcg_classical", String::as_str);
    let threads: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(16);
    let batch: usize = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(8);
    let lib_path = env::var("AMGX_LIB_PATH").unwrap_or_else(|_| DEFAULT_AMGX_LIB.to_owned());

    let sigmas = match parse_sigma_map(sigma_spec) {
        Ok(m) => m,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let preset = match AmgxPreset::parse(preset_str) {
        Ok(p) => p,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let t0 = Instant::now();
    let mesh = match load_gmsh2_tets(Path::new(mesh_path)) {
        Ok(m) => m,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let load_s = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let csr = match assemble_p1_stiffness_csr(&mesh, &sigmas, threads) {
        Ok(c) => c,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let asm_s = t1.elapsed().as_secs_f64();
    let n_nodes = csr.n;
    let nnz = csr.values.len();
    let elecs = select_scalp_cap_vertices(&mesh, n_elec);
    let ref_v = elecs[0];
    let n_rhs_total = elecs.len().saturating_sub(1);

    let pinned_vals = match pin_first_dof_csr(&csr.row_ptr, &csr.col_idx, &csr.values, 1.0) {
        Ok(v) => v,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let ir_solver = match AmgxIrSolver::new(
        csr.row_ptr,
        csr.col_idx,
        pinned_vals,
        preset,
        1e-5,
        120,
        &lib_path,
    ) {
        Ok(s) => s,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let mut total_gpu_s = 0.0_f64;
    let mut total_outer_cpu_s = 0.0_f64;
    let mut max_inner_iters: usize = 0;
    let mut max_outer_steps: usize = 0;
    let mut max_true_rel = 0.0_f64;
    let mut setup_s = 0.0_f64;

    let mut done = 0;
    while done < n_rhs_total {
        let cur = (n_rhs_total - done).min(batch);
        let mut rhs_batch = vec![0.0_f64; cur * n_nodes];
        for r in 0..cur {
            let ev = elecs[1 + done + r];
            let base = r * n_nodes;
            if ref_v != 0 {
                rhs_batch[base + ref_v] = -1.0;
            }
            if ev != 0 {
                rhs_batch[base + ev] = 1.0;
            }
        }
        match ir_solver.solve_ir_many(&rhs_batch, 1e-12, 6) {
            Ok((_sol, rep, outer_k)) => {
                if done == 0 {
                    setup_s = rep.setup_seconds;
                }
                total_gpu_s += rep.pure_gpu_seconds;
                total_outer_cpu_s += rep.verify_seconds;
                max_inner_iters = max_inner_iters.max(rep.max_iterations);
                max_outer_steps = max_outer_steps.max(outer_k);
                max_true_rel = max_true_rel.max(rep.max_true_rel_residual);
            }
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "IR solve error: {e}");
                return ExitCode::FAILURE;
            }
        }
        done += cur;
    }

    let ms_per_ch =
        (total_gpu_s + total_outer_cpu_s) * 1000.0 / f64::from(u32::try_from(n_rhs_total).unwrap_or(1));
    let _ = writeln!(
        out,
        "{{\"mode\":\"solve-msh-ir\",\"mesh\":\"{mesh_path}\",\"n_nodes\":{n_nodes},\"n_tets\":{},\"nnz\":{nnz},\"n_rhs\":{n_rhs_total},\"preset\":\"{}\",\"load_s\":{load_s:.3},\"assemble_s\":{asm_s:.3},\"f32_amg_setup_s\":{setup_s:.4},\"f32_gpu_solve_s\":{total_gpu_s:.3},\"f64_outer_cpu_s\":{total_outer_cpu_s:.3},\"total_ms_per_ch\":{ms_per_ch:.2},\"max_outer_ir_steps\":{max_outer_steps},\"max_inner_f32_iters\":{max_inner_iters},\"max_true_f64_rel\":{max_true_rel:.3e}}}",
        mesh.tets.len(),
        preset.as_str(),
    );
    ExitCode::SUCCESS
}

#[expect(clippy::too_many_lines, reason = "full pure-Rust GPU transfer + parallel LSUB/PI leadfield pipeline")]
fn run_leadfield_msh(args: &[String], out: &mut impl Write) -> ExitCode {
    // Usage: duneuro-amgx leadfield-msh <mesh.msh> <tag=sigma,...> <elec_verts.txt> <dipoles.txt> <out_f64.bin> [model=lsub2] [preset_or_json] [threads=16]
    let (Some(mesh_path), Some(sigma_spec), Some(elec_path), Some(dip_path), Some(out_bin)) = (
        args.get(2),
        args.get(3),
        args.get(4),
        args.get(5),
        args.get(6),
    ) else {
        let _ = writeln!(
            out,
            "Usage: duneuro-amgx leadfield-msh <mesh.msh> <tag=sigma,...> <elec_verts.txt|auto:N> <dipoles.txt> <out_f64.bin> [model=lsub2|lsub1|lsub0|lsub2_unrest|pi] [preset_or_json] [threads=16]"
        );
        return ExitCode::from(2);
    };
    let model_str = args.get(7).map_or("lsub2", String::as_str);
    let preset_str = args.get(8).map_or("pcg_classical", String::as_str);
    let threads: usize = args.get(9).and_then(|s| s.parse().ok()).unwrap_or(16);
    let lib_path = env::var("AMGX_LIB_PATH").unwrap_or_else(|_| DEFAULT_AMGX_LIB.to_owned());

    let sigmas = match parse_sigma_map(sigma_spec) {
        Ok(m) => m,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let t0 = Instant::now();
    let mesh = match load_gmsh2_tets(Path::new(mesh_path)) {
        Ok(m) => m,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let load_s = t0.elapsed().as_secs_f64();

    // Parse electrode vertex indices (or auto:N scalp cap)
    let elecs: Vec<usize> = if let Some(rest) = elec_path.strip_prefix("auto:") {
        let n_el: usize = rest.parse().unwrap_or(64);
        select_scalp_cap_vertices(&mesh, n_el)
    } else {
        let txt = match std::fs::read_to_string(elec_path) {
            Ok(s) => s,
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "failed reading elec file: {e}");
                return ExitCode::FAILURE;
            }
        };
        txt.lines()
            .filter_map(|l| l.trim().parse::<usize>().ok())
            .collect()
    };
    if elecs.len() < 2 {
        let _ = writeln!(io::stderr().lock(), "need at least 2 electrodes");
        return ExitCode::FAILURE;
    }

    // Parse dipoles: `tet_id x y z mx my mz` per line
    let dip_txt = match std::fs::read_to_string(dip_path) {
        Ok(s) => s,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "failed reading dipoles file: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut dipoles: Vec<(usize, [f64; 3], [f64; 3])> = Vec::new();
    for line in dip_txt.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 7 {
            continue;
        }
        let Ok(tid) = parts[0].parse::<usize>() else { continue };
        let Ok(x) = parts[1].parse::<f64>() else { continue };
        let Ok(y) = parts[2].parse::<f64>() else { continue };
        let Ok(z) = parts[3].parse::<f64>() else { continue };
        let Ok(mx) = parts[4].parse::<f64>() else { continue };
        let Ok(my) = parts[5].parse::<f64>() else { continue };
        let Ok(mz) = parts[6].parse::<f64>() else { continue };
        dipoles.push((tid, [x, y, z], [mx, my, mz]));
    }
    if dipoles.is_empty() {
        let _ = writeln!(io::stderr().lock(), "no valid dipoles parsed from {dip_path}");
        return ExitCode::FAILURE;
    }

    // 1. Assemble P1 stiffness & solve EEG transfer matrix T on GPU
    let t1 = Instant::now();
    let csr = match assemble_p1_stiffness_csr(&mesh, &sigmas, threads) {
        Ok(c) => c,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "assemble error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let asm_s = t1.elapsed().as_secs_f64();
    let n_nodes = csr.n;
    let pinned = match pin_first_dof_csr(&csr.row_ptr, &csr.col_idx, &csr.values, 1.0) {
        Ok(v) => v,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "pin error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let (solver, solver_label) = match build_solver_from_arg(
        csr.row_ptr,
        csr.col_idx,
        pinned,
        preset_str,
        1e-13,
        400,
        &lib_path,
    ) {
        Ok(p) => p,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "solver create error: {e}");
            return ExitCode::FAILURE;
        }
    };

    // Build point-electrode transfer RHS for ALL `n_elec` electrodes (row e = delta_{e} - delta_{ref=0})
    let n_elec = elecs.len();
    let n_rhs = n_elec - 1;
    let ref_v = elecs[0];
    let mut transfer_rows: Vec<Vec<f64>> = Vec::with_capacity(n_rhs);
    let mut gpu_s = 0.0_f64;
    let mut setup_s = 0.0_f64;
    let mut max_true_rel = 0.0_f64;
    let batch = 8_usize.min(n_rhs.max(1));
    let mut done = 0;
    while done < n_rhs {
        let cur = (n_rhs - done).min(batch);
        let mut rhs_b = vec![0.0_f64; cur * n_nodes];
        for r in 0..cur {
            let ev = elecs[1 + done + r];
            let base = r * n_nodes;
            if ref_v != 0 {
                rhs_b[base + ref_v] = -1.0;
            }
            if ev != 0 {
                rhs_b[base + ev] = 1.0;
            }
        }
        let (sol_b, rep) = match solver.solve_many(&rhs_b, None, true, 1e-10) {
            Ok(p) => p,
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "transfer solve error: {e}");
                return ExitCode::FAILURE;
            }
        };
        if done == 0 {
            setup_s = rep.setup_seconds;
        }
        gpu_s += rep.pure_gpu_seconds;
        max_true_rel = max_true_rel.max(rep.max_true_rel_residual);
        for r in 0..cur {
            transfer_rows.push(sol_b[r * n_nodes..(r + 1) * n_nodes].to_vec());
        }
        done += cur;
    }

    // 2. Build compact vertex->tet adjacency once and assemble all dipole RHS + dot against T in parallel!
    let t_adj = Instant::now();
    let adj = MeshAdjacency::build(&mesh);
    let adj_s = t_adj.elapsed().as_secs_f64();

    let model_list: Vec<&str> = model_str
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if model_list.is_empty() {
        let _ = writeln!(io::stderr().lock(), "empty model list");
        return ExitCode::from(2);
    }

    let n_dip = dipoles.len();
    let n_threads = threads.clamp(1, n_dip.max(1));
    let chunk = n_dip.div_ceil(n_threads);
    let mesh_ref = &mesh;
    let adj_ref = &adj;
    let sig_ref = &sigmas;
    let tr_ref = &transfer_rows;
    let dip_ref = &dipoles;

    let mut per_model_json: Vec<String> = Vec::with_capacity(model_list.len());
    let mut last_lf_s = 0.0_f64;
    let mut last_avg_nnz = 0.0_f64;
    let mut last_max_q = 0.0_f64;

    for &mname in &model_list {
        let (is_pi, n_layers, restrict) = match mname {
            "pi" => (true, 0, true),
            "lsub0" => (false, 0, true),
            "lsub1" => (false, 1, true),
            "lsub2" => (false, 2, true),
            "lsub3" => (false, 3, true),
            "lsub1_unrest" => (false, 1, false),
            "lsub2_unrest" => (false, 2, false),
            other => {
                let _ = writeln!(io::stderr().lock(), "unknown model '{other}'");
                return ExitCode::from(2);
            }
        };

        let t_lf = Instant::now();
        let mut lf_flat = vec![0.0_f64; n_dip * n_elec];
        let mut max_charge_err = 0.0_f64;
        let mut total_nnz_rhs = 0_u64;

        let stats: Vec<(f64, u64)> = std::thread::scope(|s| {
            let mut handles = Vec::new();
            for (tid_chunk, out_slice) in lf_flat.chunks_mut(chunk * n_elec).enumerate() {
                let d_start = tid_chunk * chunk;
                let d_count = out_slice.len() / n_elec;
                handles.push(s.spawn(move || {
                    let mut local_max_q = 0.0_f64;
                    let mut local_nnz = 0_u64;
                    for loc in 0..d_count {
                        let (tet_id, pos, mom) = dip_ref[d_start + loc];
                        let sparse_rhs: Vec<(u32, f64)> = if is_pi {
                            assemble_partial_integration_rhs(mesh_ref, tet_id, mom).to_vec()
                        } else {
                            assemble_local_subtraction_rhs(
                                mesh_ref,
                                adj_ref,
                                sig_ref,
                                tet_id,
                                pos,
                                mom,
                                LocalSubConfig { n_layers, restrict },
                            )
                        };
                        local_nnz += u64::try_from(sparse_rhs.len()).unwrap_or(0);
                        let mut sum_b = 0.0_f64;
                        let mut norm_b = 0.0_f64;
                        for &(_, val) in &sparse_rhs {
                            sum_b += val;
                            norm_b += val.abs();
                        }
                        if norm_b > 0.0 {
                            local_max_q = local_max_q.max(sum_b.abs() / norm_b);
                        }
                        let dst = &mut out_slice[loc * n_elec..(loc + 1) * n_elec];
                        dst[0] = 0.0;
                        for e in 0..n_rhs {
                            let trow = &tr_ref[e];
                            let mut acc = 0.0_f64;
                            for &(v_idx, b_val) in &sparse_rhs {
                                acc += trow[usize::try_from(v_idx).unwrap_or(0)] * b_val;
                            }
                            dst[e + 1] = acc;
                        }
                    }
                    (local_max_q, local_nnz)
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or((0.0, 0)))
                .collect()
        });
        for (q_err, nnz_c) in stats {
            max_charge_err = max_charge_err.max(q_err);
            total_nnz_rhs += nnz_c;
        }
        let lf_s = t_lf.elapsed().as_secs_f64();

        let dest_path = if model_list.len() == 1 {
            out_bin.clone()
        } else {
            format!("{out_bin}_{mname}.bin")
        };
        let mut bytes = Vec::with_capacity(lf_flat.len() * 8);
        for &v in &lf_flat {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        if let Err(e) = std::fs::write(&dest_path, &bytes) {
            let _ = writeln!(io::stderr().lock(), "failed writing {dest_path}: {e}");
            return ExitCode::FAILURE;
        }

        let avg_nnz =
            f64::from(u32::try_from(total_nnz_rhs / u64::try_from(n_dip).unwrap_or(1)).unwrap_or(0));
        let us_dip = lf_s * 1e6 / f64::from(u32::try_from(n_dip).unwrap_or(1));
        last_lf_s = lf_s;
        last_avg_nnz = avg_nnz;
        last_max_q = max_charge_err;
        per_model_json.push(format!(
            "\"{mname}\":{{\"file\":\"{dest_path}\",\"rhs_and_lf_s\":{lf_s:.3},\"us_per_dip\":{us_dip:.1},\"avg_rhs_nnz\":{avg_nnz:.1},\"max_charge_conservation_err\":{max_charge_err:.3e}}}"
        ));
    }

    if model_list.len() == 1 {
        let _ = writeln!(
            out,
            "{{\"mode\":\"leadfield-msh\",\"mesh\":\"{mesh_path}\",\"model\":\"{model_str}\",\"preset\":\"{solver_label}\",\"n_nodes\":{n_nodes},\"n_tets\":{},\"n_elec\":{n_elec},\"n_dip\":{n_dip},\"load_s\":{load_s:.3},\"assemble_s\":{asm_s:.3},\"amg_setup_s\":{setup_s:.4},\"transfer_gpu_s\":{gpu_s:.3},\"adj_s\":{adj_s:.3},\"rhs_and_lf_s\":{last_lf_s:.3},\"us_per_dip\":{:.1},\"avg_rhs_nnz\":{last_avg_nnz:.1},\"max_charge_conservation_err\":{last_max_q:.3e},\"max_transfer_true_rel\":{max_true_rel:.3e}}}",
            mesh.tets.len(),
            last_lf_s * 1e6 / f64::from(u32::try_from(n_dip).unwrap_or(1)),
        );
    } else {
        let _ = writeln!(
            out,
            "{{\"mode\":\"leadfield-msh\",\"mesh\":\"{mesh_path}\",\"preset\":\"{solver_label}\",\"n_nodes\":{n_nodes},\"n_tets\":{},\"n_elec\":{n_elec},\"n_dip\":{n_dip},\"load_s\":{load_s:.3},\"assemble_s\":{asm_s:.3},\"amg_setup_s\":{setup_s:.4},\"transfer_gpu_s\":{gpu_s:.3},\"adj_s\":{adj_s:.3},\"max_transfer_true_rel\":{max_true_rel:.3e},\"models\":{{{}}}}}",
            mesh.tets.len(),
            per_model_json.join(","),
        );
    }
    ExitCode::SUCCESS
}

fn parse_sigma_rows_file(path: &str) -> Result<Vec<BTreeMap<u16, f64>>, String> {
    let txt = std::fs::read_to_string(path).map_err(|e| format!("failed reading {path}: {e}"))?;
    let mut rows = Vec::new();
    for line in txt.lines() {
        let s = line.trim();
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        rows.push(parse_sigma_map(s)?);
    }
    if rows.is_empty() {
        return Err(format!("no conductivity rows parsed from {path}"));
    }
    Ok(rows)
}

type TransferBatchCb<'a> = &'a mut dyn FnMut(usize, usize, &[f64]) -> Result<(), String>;

#[expect(clippy::too_many_lines, reason = "full streaming GPU POD-Galerkin offline builder + held-out FEM gatekeeper")]
fn run_pod_rom(args: &[String], out: &mut impl Write) -> ExitCode {
    // Usage: duneuro-amgx pod-rom <mesh.msh> <elec_verts.txt> <train_sigmas.txt> <test_sigmas.txt> <dipoles.txt> <out_dir> [model=lsub2] [preset_or_json] [threads=16]
    let (
        Some(mesh_path),
        Some(elec_path),
        Some(train_path),
        Some(test_path),
        Some(dip_path),
        Some(out_dir_str),
    ) = (
        args.get(2),
        args.get(3),
        args.get(4),
        args.get(5),
        args.get(6),
        args.get(7),
    )
    else {
        let _ = writeln!(
            out,
            "Usage: duneuro-amgx pod-rom <mesh.msh> <elec_verts.txt> <train_sigmas.txt> <test_sigmas.txt> <dipoles.txt> <out_dir> [model=lsub2|pi] [preset_or_json] [threads=16]"
        );
        return ExitCode::from(2);
    };
    let model_str = args.get(8).map_or("lsub2", String::as_str);
    let preset_str = args.get(9).map_or("pcg_classical", String::as_str);
    let threads: usize = args.get(10).and_then(|s| s.parse().ok()).unwrap_or(16);
    let lib_path = env::var("AMGX_LIB_PATH").unwrap_or_else(|_| DEFAULT_AMGX_LIB.to_owned());

    let out_dir = Path::new(out_dir_str);
    if let Err(e) = std::fs::create_dir_all(out_dir) {
        let _ = writeln!(io::stderr().lock(), "mkdir failed: {e}");
        return ExitCode::FAILURE;
    }

    let t0 = Instant::now();
    let mesh = match load_gmsh2_tets(Path::new(mesh_path)) {
        Ok(m) => m,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "mesh load error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let load_s = t0.elapsed().as_secs_f64();
    let n_nodes = mesh.nodes.len();

    let elecs: Vec<usize> = match std::fs::read_to_string(elec_path) {
        Ok(s) => s.lines().filter_map(|l| l.trim().parse::<usize>().ok()).collect(),
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "elec load error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let train_sigmas = match parse_sigma_rows_file(train_path) {
        Ok(v) => v,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "{e}");
            return ExitCode::FAILURE;
        }
    };
    let test_sigmas = match parse_sigma_rows_file(test_path) {
        Ok(v) => v,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "{e}");
            return ExitCode::FAILURE;
        }
    };
    let dip_txt = match std::fs::read_to_string(dip_path) {
        Ok(s) => s,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "dip load error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut dipoles: Vec<(usize, [f64; 3], [f64; 3])> = Vec::new();
    for line in dip_txt.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 7 {
            continue;
        }
        if let (Ok(tid), Ok(x), Ok(y), Ok(z), Ok(mx), Ok(my), Ok(mz)) = (
            parts[0].parse::<usize>(),
            parts[1].parse::<f64>(),
            parts[2].parse::<f64>(),
            parts[3].parse::<f64>(),
            parts[4].parse::<f64>(),
            parts[5].parse::<f64>(),
            parts[6].parse::<f64>(),
        ) {
            dipoles.push((tid, [x, y, z], [mx, my, mz]));
        }
    }
    let n_elec = elecs.len();
    let n_rhs = n_elec - 1;
    let n_train = train_sigmas.len();
    let n_test = test_sigmas.len();
    let n_dip = dipoles.len();
    let tags_sorted: Vec<u16> = train_sigmas[0].keys().copied().collect();
    let n_tags = tags_sorted.len();
    let ref_v = elecs[0];

    // 1. Matrix-free compartment projection eliminates O(n_tags * nnz) unit CSR allocations (~11.5 GiB on 35M-tet meshes!)
    let unit_asm_s = 0.0_f64;

    // 2. Precompute dipole affine RHS decompositions (exact for both PI and restricted LSUB2)
    let t_dip = Instant::now();
    let adj = MeshAdjacency::build(&mesh);
    let is_pi = model_str == "pi";
    let n_layers: usize = match model_str {
        "pi" | "lsub0" => 0,
        "lsub1" => 1,
        "lsub2" => 2,
        "lsub3" => 3,
        other => {
            let _ = writeln!(io::stderr().lock(), "pod-rom unsupported model '{other}'");
            return ExitCode::from(2);
        }
    };
    let affine_dips: Vec<AffineLocalSubRhs> = dipoles
        .iter()
        .map(|&(tid, pos, mom)| {
            if is_pi {
                AffineLocalSubRhs {
                    dip_tag: mesh.tags[tid],
                    b_const: assemble_partial_integration_rhs(&mesh, tid, mom).to_vec(),
                    b_trans_by_tag: BTreeMap::new(),
                }
            } else {
                assemble_local_subtraction_affine(&mesh, &adj, tid, pos, mom, n_layers)
            }
        })
        .collect();
    let dip_prep_s = t_dip.elapsed().as_secs_f64();

    // Helper: solve full GPU transfer matrix in streaming batches of 8 electrodes (never holds all n_rhs * n_nodes in RAM!)
    let solve_transfer_batches =
        |sig: &BTreeMap<u16, f64>, on_batch: TransferBatchCb<'_>| -> Result<f64, String> {
        let csr = assemble_p1_stiffness_csr(&mesh, sig, threads)?;
        let pinned = pin_first_dof_csr(&csr.row_ptr, &csr.col_idx, &csr.values, 1.0)
            .map_err(|e| e.to_string())?;
        let (solver, _) = build_solver_from_arg(
            csr.row_ptr,
            csr.col_idx,
            pinned,
            preset_str,
            1e-13,
            400,
            &lib_path,
        )?;
        let mut max_rel = 0.0_f64;
        let batch = 8_usize.min(n_rhs.max(1));
        let mut done = 0;
        while done < n_rhs {
            let cur = (n_rhs - done).min(batch);
            let mut rhs_b = vec![0.0_f64; cur * n_nodes];
            for r in 0..cur {
                let ev = elecs[1 + done + r];
                let base = r * n_nodes;
                if ref_v != 0 {
                    rhs_b[base + ref_v] = -1.0;
                }
                if ev != 0 {
                    rhs_b[base + ev] = 1.0;
                }
            }
            let (sol_b, rep) = solver
                .solve_many(&rhs_b, None, true, 1e-10)
                .map_err(|e| e.to_string())?;
            max_rel = max_rel.max(rep.max_true_rel_residual);
            on_batch(done, cur, &sol_b)?;
            done += cur;
        }
        Ok(max_rel)
    };

    // 3. Stream K_train GPU transfer snapshots to temporary NVMe file (low host RAM footprint!)
    let snap_path = out_dir.join("_pod_snapshots_tmp.bin");
    let t_snaps = Instant::now();
    let mut max_snap_res = 0.0_f64;
    {
        let mut f = match File::create(&snap_path) {
            Ok(f) => f,
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "create snap tmp failed: {e}");
                return ExitCode::FAILURE;
            }
        };
        let mut byte_buf = vec![0_u8; n_nodes * 8];
        for (s_idx, sig) in train_sigmas.iter().enumerate() {
            let rel = match solve_transfer_batches(sig, &mut |_done, cur, sol_b| {
                for r in 0..cur {
                    let row = &sol_b[r * n_nodes..(r + 1) * n_nodes];
                    for (k, &v) in row.iter().enumerate() {
                        byte_buf[k * 8..(k + 1) * 8].copy_from_slice(&v.to_le_bytes());
                    }
                    f.write_all(&byte_buf)
                        .map_err(|err| format!("snap write error: {err}"))?;
                }
                Ok(())
            }) {
                Ok(rel) => rel,
                Err(e) => {
                    let _ = std::fs::remove_file(&snap_path);
                    let _ = writeln!(io::stderr().lock(), "train snapshot {s_idx} solve failed: {e}");
                    return ExitCode::FAILURE;
                }
            };
            max_snap_res = max_snap_res.max(rel);
            let _ = writeln!(
                io::stderr().lock(),
                "[pod-rom] train snapshot {}/{n_train} done (true_rel={rel:.2e})",
                s_idx + 1
            );
        }
    }
    let train_snaps_s = t_snaps.elapsed().as_secs_f64();

    // 4. Build per-electrode orthonormal POD basis V_e (streaming 1 electrode at a time -> ~2 GiB RAM!)
    //    Project K_{r,e}^{(c)} = V_e^T K^{(c)} V_e matrix-free in ONE pass over tets, plus b_{r,e} & B_{e,d}.
    let t_proj = Instant::now();
    let r_max = n_train;
    let mut r_per_elec = vec![0_usize; n_rhs];
    let mut k_red_all = vec![0.0_f64; n_rhs * n_tags * r_max * r_max];
    let mut b_red_all = vec![0.0_f64; n_rhs * r_max];
    let mut dip_const_all = vec![0.0_f64; n_dip * n_rhs * r_max];
    let mut dip_trans_all = vec![0.0_f64; n_dip * n_tags * n_rhs * r_max];

    // Also compute exact full-mesh a-posteriori residual norm on test_sigmas[0] matrix-free while V_e is in RAM!
    let mut test0_full_res_rel = 0.0_f64;
    let test0_sig = &test_sigmas[0];

    {
        let mut f = match File::open(&snap_path) {
            Ok(f) => f,
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "reopen snap tmp failed: {e}");
                return ExitCode::FAILURE;
            }
        };
        let mut byte_buf = vec![0_u8; n_nodes * 8];
        let tag_pos: BTreeMap<u16, usize> = tags_sorted
            .iter()
            .enumerate()
            .map(|(i, &tg)| (tg, i))
            .collect();

        for e in 0..n_rhs {
            let basis = {
                let mut snaps_e: Vec<Vec<f64>> = Vec::with_capacity(n_train);
                for s_idx in 0..n_train {
                    let offset = u64::try_from((s_idx * n_rhs + e) * n_nodes * 8).unwrap_or(0);
                    if f.seek(SeekFrom::Start(offset)).is_err()
                        || f.read_exact(&mut byte_buf).is_err()
                    {
                        let _ = std::fs::remove_file(&snap_path);
                        let _ = writeln!(io::stderr().lock(), "snap read error e={e} s={s_idx}");
                        return ExitCode::FAILURE;
                    }
                    let mut col = Vec::with_capacity(n_nodes);
                    for ch in byte_buf.chunks_exact(8) {
                        col.push(f64::from_le_bytes([
                            ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
                        ]));
                    }
                    snaps_e.push(col);
                }
                orthonormalize_mgs2(&snaps_e, 1e-13)
            };
            let r = basis.len();
            r_per_elec[e] = r;

            // Project ALL unit compartment stiffnesses into V_e in ONE matrix-free tet pass!
            let kr_all =
                project_p1_all_tissues_into_basis_parallel(&mesh, &tags_sorted, &basis, threads);
            for c_idx in 0..n_tags {
                let c_off = c_idx * r * r;
                for i in 0..r {
                    for j in 0..r {
                        k_red_all[((e * n_tags + c_idx) * r_max + i) * r_max + j] =
                            kr_all[c_off + i * r + j];
                    }
                }
            }

            // Project electrode transfer RHS b_e = e_{ev} - e_{ref_v} (with DOF 0 zeroed)
            let ev = elecs[1 + e];
            for k in 0..r {
                let mut br = 0.0_f64;
                if ev != 0 {
                    br += basis[k][ev];
                }
                if ref_v != 0 {
                    br -= basis[k][ref_v];
                }
                b_red_all[e * r_max + k] = br;
            }

            // Project affine dipole RHS components into V_e
            for (d_idx, aff) in affine_dips.iter().enumerate() {
                for k in 0..r {
                    let q = &basis[k];
                    let mut acc = 0.0_f64;
                    for &(v_idx, val) in &aff.b_const {
                        acc += q[usize::try_from(v_idx).unwrap_or(0)] * val;
                    }
                    dip_const_all[(d_idx * n_rhs + e) * r_max + k] = acc;

                    for (&tg, vec_t) in &aff.b_trans_by_tag {
                        if let Some(&c_idx) = tag_pos.get(&tg) {
                            let mut t_acc = 0.0_f64;
                            for &(v_idx, val) in vec_t {
                                t_acc += q[usize::try_from(v_idx).unwrap_or(0)] * val;
                            }
                            dip_trans_all[((d_idx * n_tags + c_idx) * n_rhs + e) * r_max + k] =
                                t_acc;
                        }
                    }
                }
            }

            // Compute true full-mesh residual on unseen test_sigmas[0] matrix-free (Lean 4 `pod_aposteriori_energy_bound`)
            let mut k_test0 = vec![0.0_f64; r * r];
            for (c_idx, &tg) in tags_sorted.iter().enumerate() {
                let sc = test0_sig[&tg];
                for i in 0..r {
                    for j in 0..r {
                        k_test0[i * r + j] +=
                            sc * k_red_all[((e * n_tags + c_idx) * r_max + i) * r_max + j];
                    }
                }
            }
            let b_e_r = &b_red_all[e * r_max..e * r_max + r];
            if let Ok(a_e) = solve_dense_linear(&k_test0, b_e_r, r) {
                let u_rom = reconstruct_from_basis(&basis, &a_e);
                let ku = spmv_p1_pinned_parallel(&mesh, test0_sig, &u_rom, 1.0, threads);
                let mut res_sq = 0.0_f64;
                for (vi, &kui) in ku.iter().enumerate() {
                    let bi = if vi == ev && ev != 0 {
                        1.0
                    } else if vi == ref_v && ref_v != 0 {
                        -1.0
                    } else {
                        0.0
                    };
                    let diff = bi - kui;
                    res_sq += diff * diff;
                }
                let b_norm = f64::from(u8::from(ev != 0) + u8::from(ref_v != 0)).sqrt();
                test0_full_res_rel = test0_full_res_rel.max(res_sq.sqrt() / b_norm.max(1.0));
            }
        }
    }
    let _ = std::fs::remove_file(&snap_path);
    let proj_s = t_proj.elapsed().as_secs_f64();

    // 5. Evaluate POD-Galerkin ROM on ALL K_test unseen conductivity vectors and gatekeep vs full GPU FEM!
    let eval_rom_lf = |sig: &BTreeMap<u16, f64>| -> Result<Vec<f64>, String> {
        let mut a_all = vec![0.0_f64; n_rhs * r_max];
        for e in 0..n_rhs {
            let r = r_per_elec[e];
            let mut k_mat = vec![0.0_f64; r * r];
            for (c_idx, &tg) in tags_sorted.iter().enumerate() {
                let sc = sig[&tg];
                for i in 0..r {
                    for j in 0..r {
                        k_mat[i * r + j] +=
                            sc * k_red_all[((e * n_tags + c_idx) * r_max + i) * r_max + j];
                    }
                }
            }
            let b_vec = &b_red_all[e * r_max..e * r_max + r];
            let a_e = solve_dense_linear(&k_mat, b_vec, r)?;
            a_all[e * r_max..e * r_max + r].copy_from_slice(&a_e);
        }
        let mut lf = vec![0.0_f64; n_dip * n_elec];
        for d in 0..n_dip {
            let sig0 = sig[&affine_dips[d].dip_tag];
            let dst = &mut lf[d * n_elec..(d + 1) * n_elec];
            dst[0] = 0.0;
            for e in 0..n_rhs {
                let r = r_per_elec[e];
                let a_e = &a_all[e * r_max..e * r_max + r];
                let mut val = 0.0_f64;
                for k in 0..r {
                    let mut bd_k = dip_const_all[(d * n_rhs + e) * r_max + k];
                    for (c_idx, &tg) in tags_sorted.iter().enumerate() {
                        bd_k += (sig[&tg] / sig0)
                            * dip_trans_all[((d * n_tags + c_idx) * n_rhs + e) * r_max + k];
                    }
                    val += a_e[k] * bd_k;
                }
                dst[e + 1] = val;
            }
        }
        Ok(lf)
    };

    let t_gate = Instant::now();
    let mut rom_eval_total_s = 0.0_f64;
    let mut max_test_rel_l2 = 0.0_f64;
    let mut max_test_rdm = 0.0_f64;
    let mut max_test_mag_err = 0.0_f64;
    let mut all_rel_l2: Vec<f64> = Vec::with_capacity(n_test * n_dip);
    let m_f = f64::from(u32::try_from(n_elec).unwrap_or(1));

    for (t_idx, sig) in test_sigmas.iter().enumerate() {
        let t_re = Instant::now();
        let rom_lf = match eval_rom_lf(sig) {
            Ok(v) => v,
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "rom eval failed: {e}");
                return ExitCode::FAILURE;
            }
        };
        rom_eval_total_s += t_re.elapsed().as_secs_f64();

        // Precompute sparse dipole RHS vectors for this test conductivity, then contract streaming batches!
        let sparse_rhss: Vec<Vec<(u32, f64)>> = dipoles
            .iter()
            .map(|&(tid, pos, mom)| {
                if is_pi {
                    assemble_partial_integration_rhs(&mesh, tid, mom).to_vec()
                } else {
                    assemble_local_subtraction_rhs(
                        &mesh,
                        &adj,
                        sig,
                        tid,
                        pos,
                        mom,
                        LocalSubConfig {
                            n_layers,
                            restrict: true,
                        },
                    )
                }
            })
            .collect();
        let mut ref_lf = vec![0.0_f64; n_dip * n_elec];
        if let Err(e) = solve_transfer_batches(sig, &mut |done, cur, sol_b| {
            for r in 0..cur {
                let e = done + r;
                let trow = &sol_b[r * n_nodes..(r + 1) * n_nodes];
                for (d, sparse_rhs) in sparse_rhss.iter().enumerate() {
                    let mut acc = 0.0_f64;
                    for &(vi, bv) in sparse_rhs {
                        acc += trow[usize::try_from(vi).unwrap_or(0)] * bv;
                    }
                    ref_lf[d * n_elec + e + 1] = acc;
                }
            }
            Ok(())
        }) {
            let _ = writeln!(io::stderr().lock(), "test FEM solve {t_idx} failed: {e}");
            return ExitCode::FAILURE;
        }
        let _ = writeln!(
            io::stderr().lock(),
            "[pod-rom] held-out FEM gatekeep {}/{n_test} done",
            t_idx + 1
        );

        for d in 0..n_dip {
            let ref_col = &ref_lf[d * n_elec..(d + 1) * n_elec];
            let rom_col = &rom_lf[d * n_elec..(d + 1) * n_elec];
            let mean_ref: f64 = ref_col.iter().sum::<f64>() / m_f;
            let mean_rom: f64 = rom_col.iter().sum::<f64>() / m_f;
            let mut n2_ref = 0.0_f64;
            let mut n2_rom = 0.0_f64;
            let mut n2_diff = 0.0_f64;
            for e in 0..n_elec {
                let vr = ref_col[e] - mean_ref;
                let vo = rom_col[e] - mean_rom;
                n2_ref += vr * vr;
                n2_rom += vo * vo;
                n2_diff += (vo - vr).powi(2);
            }
            let nr = n2_ref.sqrt().max(1e-30);
            let no = n2_rom.sqrt().max(1e-30);
            let rel_l2 = n2_diff.sqrt() / nr;
            let mut rdm2 = 0.0_f64;
            for e in 0..n_elec {
                let vr = (ref_col[e] - mean_ref) / nr;
                let vo = (rom_col[e] - mean_rom) / no;
                rdm2 += (vo - vr).powi(2);
            }
            let rdm = rdm2.sqrt();
            let mag_err = (no / nr - 1.0).abs();
            max_test_rel_l2 = max_test_rel_l2.max(rel_l2);
            max_test_rdm = max_test_rdm.max(rdm);
            max_test_mag_err = max_test_mag_err.max(mag_err);
            all_rel_l2.push(rel_l2);
        }
    }
    all_rel_l2.sort_by(f64::total_cmp);
    let med_test_rel_l2 = all_rel_l2[all_rel_l2.len() / 2];
    let gate_s = t_gate.elapsed().as_secs_f64();

    // 6. Export compact binary ROM tensors so Python can evaluate 10,000+ realistic-head draws in < 1s!
    let write_f64s = |name: &str, data: &[f64]| -> Result<(), String> {
        let mut bytes = Vec::with_capacity(data.len() * 8);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(out_dir.join(name), &bytes).map_err(|e| format!("write {name}: {e}"))
    };
    let dip_tags_f64: Vec<f64> = affine_dips.iter().map(|a| f64::from(a.dip_tag)).collect();
    let r_per_elec_f64: Vec<f64> = r_per_elec
        .iter()
        .map(|&r| f64::from(u32::try_from(r).unwrap_or(0)))
        .collect();
    if let Err(e) = write_f64s("k_red.bin", &k_red_all)
        .and_then(|()| write_f64s("b_red.bin", &b_red_all))
        .and_then(|()| write_f64s("dip_const.bin", &dip_const_all))
        .and_then(|()| write_f64s("dip_trans.bin", &dip_trans_all))
        .and_then(|()| write_f64s("dip_tags.bin", &dip_tags_f64))
        .and_then(|()| write_f64s("r_per_elec.bin", &r_per_elec_f64))
    {
        let _ = writeln!(io::stderr().lock(), "{e}");
        return ExitCode::FAILURE;
    }

    let ms_per_rom_eval =
        rom_eval_total_s * 1000.0 / f64::from(u32::try_from(n_test).unwrap_or(1));
    let tags_json: Vec<String> = tags_sorted.iter().map(u16::to_string).collect();
    let summary = format!(
        "{{\"mode\":\"pod-rom\",\"mesh\":\"{mesh_path}\",\"model\":\"{model_str}\",\"n_nodes\":{n_nodes},\"n_tets\":{},\"n_elec\":{n_elec},\"n_rhs\":{n_rhs},\"n_tags\":{n_tags},\"tags\":[{}],\"n_train\":{n_train},\"n_test\":{n_test},\"n_dip\":{n_dip},\"r_max\":{r_max},\"r_min\":{},\"load_s\":{load_s:.3},\"unit_asm_s\":{unit_asm_s:.3},\"dip_prep_s\":{dip_prep_s:.3},\"train_snaps_gpu_s\":{train_snaps_s:.3},\"proj_s\":{proj_s:.3},\"gatekeep_s\":{gate_s:.3},\"ms_per_rom_eval\":{ms_per_rom_eval:.3},\"max_train_fem_rel\":{max_snap_res:.3e},\"test0_full_mesh_res_rel\":{test0_full_res_rel:.3e},\"heldout_median_rel_l2\":{med_test_rel_l2:.3e},\"heldout_max_rel_l2\":{max_test_rel_l2:.3e},\"heldout_max_rdm\":{max_test_rdm:.3e},\"heldout_max_mag_err\":{max_test_mag_err:.3e}}}",
        mesh.tets.len(),
        tags_json.join(","),
        r_per_elec.iter().copied().min().unwrap_or(0),
    );
    let _ = std::fs::write(out_dir.join("pod_rom_summary.json"), format!("{summary}\n"));
    let _ = writeln!(out, "{summary}");
    ExitCode::SUCCESS
}

struct MegModelSpec {
    name: String,
    is_pi: bool,
    n_layers: usize,
    restrict: bool,
    secondary_only: bool,
}

#[expect(clippy::too_many_lines, reason = "pure-Rust GPU MEG/OPM Biot-Savart transfer + multi-model PI/LSUB leadfield pipeline")]
fn run_meg_leadfield_msh(args: &[String], out: &mut impl Write) -> ExitCode {
    // Usage: duneuro-amgx meg-leadfield-msh <mesh.msh> <tag=sigma,...> <coils.txt> <dipoles.txt> <out_f64.bin> [models=lsub2] [quad_order=2] [preset_or_json] [threads=16] [batch_coils=16]
    let (Some(mesh_path), Some(sigma_spec), Some(coils_path), Some(dip_path), Some(out_bin)) = (
        args.get(2),
        args.get(3),
        args.get(4),
        args.get(5),
        args.get(6),
    ) else {
        let _ = writeln!(
            out,
            "Usage: duneuro-amgx meg-leadfield-msh <mesh.msh> <tag=sigma,...> <coils.txt> <dipoles.txt> <out_f64.bin> [models=lsub2] [quad_order=2|5|1|adaptive] [preset_or_json] [threads=16] [batch_coils=16]"
        );
        return ExitCode::from(2);
    };
    let model_str = args.get(7).map_or("lsub2", String::as_str);
    let quad_str = args.get(8).map_or("2", String::as_str);
    let preset_str = args.get(9).map_or("pcg_classical", String::as_str);
    let threads: usize = args.get(10).and_then(|s| s.parse().ok()).unwrap_or(16);
    let batch_coils: usize = args.get(11).and_then(|s| s.parse().ok()).unwrap_or(16).max(1);
    let lib_path = env::var("AMGX_LIB_PATH").unwrap_or_else(|_| DEFAULT_AMGX_LIB.to_owned());

    let quad = match MegQuadOrder::parse(quad_str) {
        Ok(q) => q,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::from(2);
        }
    };
    let sigmas = match parse_sigma_map(sigma_spec) {
        Ok(m) => m,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let (coil_groups, n_ch) = match parse_meg_coils_file(Path::new(coils_path)) {
        Ok(p) => p,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let dip_txt = match std::fs::read_to_string(dip_path) {
        Ok(s) => s,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "failed reading dipoles file: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut dipoles: Vec<(usize, [f64; 3], [f64; 3])> = Vec::new();
    for line in dip_txt.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 7 {
            continue;
        }
        let Ok(tid) = parts[0].parse::<usize>() else { continue };
        let Ok(x) = parts[1].parse::<f64>() else { continue };
        let Ok(y) = parts[2].parse::<f64>() else { continue };
        let Ok(z) = parts[3].parse::<f64>() else { continue };
        let Ok(mx) = parts[4].parse::<f64>() else { continue };
        let Ok(my) = parts[5].parse::<f64>() else { continue };
        let Ok(mz) = parts[6].parse::<f64>() else { continue };
        dipoles.push((tid, [x, y, z], [mx, my, mz]));
    }
    if dipoles.is_empty() {
        let _ = writeln!(io::stderr().lock(), "no valid dipoles parsed from {dip_path}");
        return ExitCode::FAILURE;
    }

    let model_list: Vec<&str> = model_str
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if model_list.is_empty() {
        let _ = writeln!(io::stderr().lock(), "empty model list");
        return ExitCode::from(2);
    }

    let mut specs: Vec<MegModelSpec> = Vec::with_capacity(model_list.len());
    for &mname in &model_list {
        let (base, sec_only) = match mname.strip_suffix("_sec") {
            Some(b) => (b, true),
            None => (mname, false),
        };
        let (is_pi, n_layers, restrict) = match base {
            "pi" => (true, 0, true),
            "lsub0" => (false, 0, true),
            "lsub1" => (false, 1, true),
            "lsub2" => (false, 2, true),
            "lsub3" => (false, 3, true),
            "lsub1_unrest" => (false, 1, false),
            "lsub2_unrest" => (false, 2, false),
            other => {
                let _ = writeln!(io::stderr().lock(), "unknown MEG model '{other}'");
                return ExitCode::from(2);
            }
        };
        specs.push(MegModelSpec {
            name: mname.to_owned(),
            is_pi,
            n_layers,
            restrict,
            secondary_only: sec_only,
        });
    }

    let t0 = Instant::now();
    let mesh = match load_gmsh2_tets(Path::new(mesh_path)) {
        Ok(m) => m,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let load_s = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let csr = match assemble_p1_stiffness_csr(&mesh, &sigmas, threads) {
        Ok(c) => c,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "assemble error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let asm_s = t1.elapsed().as_secs_f64();
    let n_nodes = csr.n;
    let pinned = match pin_first_dof_csr(&csr.row_ptr, &csr.col_idx, &csr.values, 1.0) {
        Ok(v) => v,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "pin error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let (solver, solver_label) = match build_solver_from_arg(
        csr.row_ptr,
        csr.col_idx,
        pinned,
        preset_str,
        1e-13,
        400,
        &lib_path,
    ) {
        Ok(p) => p,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "solver create error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let needs_adj = specs.iter().any(|s| !s.is_pi);
    let t_adj = Instant::now();
    let adj_opt = if needs_adj {
        Some(MeshAdjacency::build(&mesh))
    } else {
        None
    };
    let adj_s = t_adj.elapsed().as_secs_f64();

    // Pre-assemble sparse dipole RHS vectors once per model (~5 MiB for 10k dipoles)
    let n_dip = dipoles.len();
    let t_dip = Instant::now();
    let mut sparse_rhs_by_model: Vec<Vec<Vec<(u32, f64)>>> = Vec::with_capacity(specs.len());
    for spec in &specs {
        let n_threads = threads.clamp(1, n_dip.max(1));
        let chunk = n_dip.div_ceil(n_threads);
        let mesh_ref = &mesh;
        let adj_ref = adj_opt.as_ref();
        let sig_ref = &sigmas;
        let dip_ref = &dipoles;
        let is_pi = spec.is_pi;
        let cfg = LocalSubConfig {
            n_layers: spec.n_layers,
            restrict: spec.restrict,
        };
        let parts: Vec<Vec<Vec<(u32, f64)>>> = std::thread::scope(|s| {
            let mut handles = Vec::new();
            for w in 0..n_threads {
                let d_start = w * chunk;
                if d_start >= n_dip {
                    break;
                }
                let d_end = (d_start + chunk).min(n_dip);
                handles.push(s.spawn(move || {
                    let mut out_chunk = Vec::with_capacity(d_end - d_start);
                    for &(tid, pos, mom) in &dip_ref[d_start..d_end] {
                        let b = if is_pi {
                            assemble_partial_integration_rhs(mesh_ref, tid, mom).to_vec()
                        } else {
                            assemble_local_subtraction_rhs(
                                mesh_ref,
                                adj_ref.expect("adj built"),
                                sig_ref,
                                tid,
                                pos,
                                mom,
                                cfg,
                            )
                        };
                        out_chunk.push(b);
                    }
                    out_chunk
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("dipole rhs worker panicked"))
                .collect()
        });
        let mut flat = Vec::with_capacity(n_dip);
        for p in parts {
            flat.extend(p);
        }
        sparse_rhs_by_model.push(flat);
    }
    let dip_rhs_s = t_dip.elapsed().as_secs_f64();

    // Stream coil batches: assemble Biot-Savart secondary RHS -> GPU solve -> dot dipoles immediately
    let mut sec_by_model: Vec<Vec<f64>> = vec![vec![0.0_f64; n_dip * n_ch]; specs.len()];
    let mut meg_rhs_asm_s = 0.0_f64;
    let mut gpu_s = 0.0_f64;
    let mut setup_s = 0.0_f64;
    let mut dot_s = 0.0_f64;
    let mut max_true_rel = 0.0_f64;
    let mut max_rhs_sum_err = 0.0_f64;

    let mut g_done = 0_usize;
    while g_done < coil_groups.len() {
        let g_end = (g_done + batch_coils).min(coil_groups.len());
        let batch_groups = &coil_groups[g_done..g_end];

        let t_ba = Instant::now();
        let rhs_pairs =
            assemble_meg_secondary_rhs_batch(&mesh, &sigmas, batch_groups, quad, None, threads);
        meg_rhs_asm_s += t_ba.elapsed().as_secs_f64();

        let b_ch = rhs_pairs.len();
        let mut ch_ids = Vec::with_capacity(b_ch);
        let mut rhs_flat = vec![0.0_f64; b_ch * n_nodes];
        for (loc_r, (ch_idx, vec_s)) in rhs_pairs.into_iter().enumerate() {
            ch_ids.push(ch_idx);
            let sum_s: f64 = vec_s.iter().sum();
            let l1_s: f64 = vec_s.iter().map(|v| v.abs()).sum();
            if l1_s > 0.0 {
                max_rhs_sum_err = max_rhs_sum_err.max(sum_s.abs() / l1_s);
            }
            let dst = &mut rhs_flat[loc_r * n_nodes..(loc_r + 1) * n_nodes];
            dst.copy_from_slice(&vec_s);
            dst[0] = 0.0; // exact pin_first_dof compatible since 1^T s == 0
        }

        let (sol_flat, rep) = match solver.solve_many(&rhs_flat, None, true, 1e-10) {
            Ok(p) => p,
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "MEG transfer solve error: {e}");
                return ExitCode::FAILURE;
            }
        };
        drop(rhs_flat);
        if g_done == 0 {
            setup_s = rep.setup_seconds;
        }
        gpu_s += rep.pure_gpu_seconds;
        max_true_rel = max_true_rel.max(rep.max_true_rel_residual);

        // Immediately dot solved batch rows against every dipole's sparse RHS
        let t_dot = Instant::now();
        let n_threads = threads.clamp(1, n_dip.max(1));
        let chunk = n_dip.div_ceil(n_threads);
        for (m_idx, sec_buf) in sec_by_model.iter_mut().enumerate() {
            let rhs_list = &sparse_rhs_by_model[m_idx];
            let sol_ref = &sol_flat;
            let ch_ref = &ch_ids;
            std::thread::scope(|s| {
                for (w, out_slice) in sec_buf.chunks_mut(chunk * n_ch).enumerate() {
                    let d_start = w * chunk;
                    let d_count = out_slice.len() / n_ch;
                    s.spawn(move || {
                        for loc_d in 0..d_count {
                            let b_sparse = &rhs_list[d_start + loc_d];
                            let row_out = &mut out_slice[loc_d * n_ch..(loc_d + 1) * n_ch];
                            for (loc_r, &ch_idx) in ch_ref.iter().enumerate() {
                                let trow = &sol_ref[loc_r * n_nodes..(loc_r + 1) * n_nodes];
                                let mut acc = 0.0_f64;
                                for &(vi, bv) in b_sparse {
                                    acc += trow[usize::try_from(vi).unwrap_or(0)] * bv;
                                }
                                row_out[ch_idx] = acc;
                            }
                        }
                    });
                }
            });
        }
        dot_s += t_dot.elapsed().as_secs_f64();
        g_done = g_end;
    }

    // Apply exact LSUB MEG post-processing + primary Biot-Savart subtraction in parallel across dipoles
    let t_pp = Instant::now();
    let mut written_paths: Vec<String> = Vec::with_capacity(specs.len());
    for (m_idx, spec) in specs.iter().enumerate() {
        let buf = &mut sec_by_model[m_idx];
        let n_threads = threads.clamp(1, n_dip.max(1));
        let chunk = n_dip.div_ceil(n_threads);
        let mesh_ref = &mesh;
        let adj_ref = adj_opt.as_ref();
        let sig_ref = &sigmas;
        let dip_ref = &dipoles;
        let cg_ref = &coil_groups;
        let is_pi = spec.is_pi;
        let sec_only = spec.secondary_only;
        let cfg = LocalSubConfig {
            n_layers: spec.n_layers,
            restrict: spec.restrict,
        };
        std::thread::scope(|s| {
            for (w, out_slice) in buf.chunks_mut(chunk * n_ch).enumerate() {
                let d_start = w * chunk;
                let d_count = out_slice.len() / n_ch;
                s.spawn(move || {
                    for loc_d in 0..d_count {
                        let (tid, pos, mom) = dip_ref[d_start + loc_d];
                        let row_out = &mut out_slice[loc_d * n_ch..(loc_d + 1) * n_ch];
                        if !is_pi {
                            post_process_meg_local_subtraction(
                                mesh_ref,
                                adj_ref.expect("adj built"),
                                sig_ref,
                                tid,
                                pos,
                                mom,
                                cfg,
                                cg_ref,
                                row_out,
                            );
                        }
                        if !sec_only {
                            let prim = primary_biot_savart_channels(pos, mom, cg_ref, n_ch);
                            for c in 0..n_ch {
                                row_out[c] = prim[c] - row_out[c];
                            }
                        }
                    }
                });
            }
        });

        let out_path_str = if specs.len() == 1 {
            out_bin.clone()
        } else {
            let p = Path::new(out_bin);
            let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("meg_lf");
            let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("bin");
            match p.parent() {
                Some(par) if !par.as_os_str().is_empty() => {
                    format!("{}/{}_{}.{}", par.display(), stem, spec.name, ext)
                }
                _ => format!("{stem}_{}.{ext}", spec.name),
            }
        };
        let mut bytes = Vec::with_capacity(buf.len() * 8);
        for &v in buf.iter() {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        if let Err(e) = std::fs::write(&out_path_str, &bytes) {
            let _ = writeln!(io::stderr().lock(), "failed writing {out_path_str}: {e}");
            return ExitCode::FAILURE;
        }
        written_paths.push(out_path_str);
    }
    let postprocess_s = t_pp.elapsed().as_secs_f64();

    let _ = writeln!(
        out,
        "{{\"mode\":\"meg-leadfield-msh\",\"mesh\":\"{mesh_path}\",\"models\":\"{model_str}\",\"quad_order\":\"{quad_str}\",\"preset\":\"{solver_label}\",\"n_nodes\":{n_nodes},\"n_tets\":{},\"n_coil_groups\":{},\"n_ch\":{n_ch},\"n_dip\":{n_dip},\"load_s\":{load_s:.3},\"assemble_k_s\":{asm_s:.3},\"adj_s\":{adj_s:.3},\"dip_rhs_s\":{dip_rhs_s:.3},\"meg_rhs_asm_s\":{meg_rhs_asm_s:.3},\"amg_setup_s\":{setup_s:.4},\"transfer_gpu_s\":{gpu_s:.3},\"dot_s\":{dot_s:.3},\"postprocess_s\":{postprocess_s:.3},\"max_rhs_zero_sum_err\":{max_rhs_sum_err:.3e},\"max_transfer_true_rel\":{max_true_rel:.3e},\"outputs\":[\"{}\"]}}",
        mesh.tets.len(),
        coil_groups.len(),
        written_paths.join("\",\""),
    );
    ExitCode::SUCCESS
}

#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "zero-setup joint EEG+MEG discrete conductivity adjoint engine with paired eeg/meg variables"
)]
fn run_emeg_adjoint_sigma(args: &[String], out: &mut impl Write) -> ExitCode {
    // Usage: duneuro-amgx emeg-adjoint-sigma <mesh.msh> <tag=sigma,...> <elec_verts.txt|auto:N|none> <coils.txt|none> <dipoles.txt|none> <out_dir|none> [quad_order=2] [preset_or_json] [threads=16] [fd_tag]
    let (Some(mesh_path), Some(sigma_spec), Some(elec_arg), Some(coils_arg), Some(dip_arg), Some(out_dir_arg)) = (
        args.get(2),
        args.get(3),
        args.get(4),
        args.get(5),
        args.get(6),
        args.get(7),
    ) else {
        let _ = writeln!(
            out,
            "Usage: duneuro-amgx emeg-adjoint-sigma <mesh.msh> <tag=sigma,...> <elec_verts.txt|auto:N|none> <coils.txt|none> <dipoles.txt|none> <out_dir|none> [quad_order=2] [preset_or_json] [threads=16] [fd_tag]"
        );
        return ExitCode::from(2);
    };
    let quad_str = args.get(8).map_or("2", String::as_str);
    let preset_str = args.get(9).map_or("pcg_classical", String::as_str);
    let threads: usize = args.get(10).and_then(|s| s.parse().ok()).unwrap_or(16);
    let fd_tag_opt: Option<u16> = args.get(11).and_then(|s| s.parse().ok());
    let lib_path = env::var("AMGX_LIB_PATH").unwrap_or_else(|_| DEFAULT_AMGX_LIB.to_owned());

    let quad = match MegQuadOrder::parse(quad_str) {
        Ok(q) => q,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::from(2);
        }
    };
    let sigmas = match parse_sigma_map(sigma_spec) {
        Ok(m) => m,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let t0 = Instant::now();
    let mesh = match load_gmsh2_tets(Path::new(mesh_path)) {
        Ok(m) => m,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let load_s = t0.elapsed().as_secs_f64();

    // Parse optional electrodes
    let elecs: Vec<usize> = if elec_arg == "none" {
        Vec::new()
    } else if let Some(rest) = elec_arg.strip_prefix("auto:") {
        let n_el: usize = rest.parse().unwrap_or(64);
        select_scalp_cap_vertices(&mesh, n_el)
    } else {
        match std::fs::read_to_string(elec_arg) {
            Ok(txt) => txt
                .lines()
                .filter_map(|l| l.trim().parse::<usize>().ok())
                .collect(),
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "failed reading elec file: {e}");
                return ExitCode::FAILURE;
            }
        }
    };

    // Parse optional MEG coils
    let (coil_groups, n_meg_ch) = if coils_arg == "none" {
        (Vec::new(), 0_usize)
    } else {
        match parse_meg_coils_file(Path::new(coils_arg)) {
            Ok(p) => p,
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "error: {e}");
                return ExitCode::FAILURE;
            }
        }
    };

    // Parse optional dipoles (PI source model gives exact sigma-independent RHS for clean adjoint Jacobian!)
    let mut dipoles: Vec<(usize, [f64; 3], [f64; 3])> = Vec::new();
    if dip_arg != "none" {
        let dip_txt = match std::fs::read_to_string(dip_arg) {
            Ok(s) => s,
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "failed reading dipoles file: {e}");
                return ExitCode::FAILURE;
            }
        };
        for line in dip_txt.lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() < 7 {
                continue;
            }
            let Ok(tid) = parts[0].parse::<usize>() else { continue };
            let Ok(x) = parts[1].parse::<f64>() else { continue };
            let Ok(y) = parts[2].parse::<f64>() else { continue };
            let Ok(z) = parts[3].parse::<f64>() else { continue };
            let Ok(mx) = parts[4].parse::<f64>() else { continue };
            let Ok(my) = parts[5].parse::<f64>() else { continue };
            let Ok(mz) = parts[6].parse::<f64>() else { continue };
            dipoles.push((tid, [x, y, z], [mx, my, mz]));
        }
    }
    let n_dip = dipoles.len();
    let pi_rhs: Vec<[(u32, f64); 4]> = dipoles
        .iter()
        .map(|&(tid, _, mom)| assemble_partial_integration_rhs(&mesh, tid, mom))
        .collect();

    // 1. Assemble full K and build GPU AMGX hierarchy ONCE
    let t_asm = Instant::now();
    let csr_base = match assemble_p1_stiffness_csr(&mesh, &sigmas, threads) {
        Ok(c) => c,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "assemble error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let asm_s = t_asm.elapsed().as_secs_f64();
    let n_nodes = csr_base.n;
    let pinned_base = match pin_first_dof_csr(&csr_base.row_ptr, &csr_base.col_idx, &csr_base.values, 1.0) {
        Ok(v) => v,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "pin error: {e}");
            return ExitCode::FAILURE;
        }
    };
    drop(csr_base.values);
    let (mut solver, solver_label) = match build_solver_from_arg(
        csr_base.row_ptr,
        csr_base.col_idx,
        pinned_base,
        preset_str,
        1e-13,
        400,
        &lib_path,
    ) {
        Ok(p) => p,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "solver create error: {e}");
            return ExitCode::FAILURE;
        }
    };

    // Matrix-free per-tissue K^(k)*x eliminates O(n_tissues * nnz) CSR RAM (~11 GiB saved on 35M Ernie!)
    let tags_sorted: Vec<u16> = sigmas.keys().copied().collect();
    let n_tissues = tags_sorted.len();

    let mut amg_setup_s = 0.0_f64;
    let mut setup_recorded = false;
    let mut eeg_base_gpu_s = 0.0_f64;
    let mut eeg_adj_gpu_s = 0.0_f64;
    let mut meg_rhs_asm_s = 0.0_f64;
    let mut meg_base_gpu_s = 0.0_f64;
    let mut meg_adj_gpu_s = 0.0_f64;
    let mut max_eeg_euler_rel = -1.0_f64;
    let mut max_meg_euler_rel = -1.0_f64;
    let mut max_eeg_fd_rel = -1.0_f64;
    let mut max_meg_fd_rel = -1.0_f64;

    // Storage for exported leadfields and tissue Jacobians
    let n_elec = elecs.len();
    let mut lf_eeg = if n_dip > 0 && n_elec >= 2 {
        vec![0.0_f64; n_dip * n_elec]
    } else {
        Vec::new()
    };
    let mut dlf_eeg: Vec<Vec<f64>> = if n_dip > 0 && n_elec >= 2 {
        vec![vec![0.0_f64; n_dip * n_elec]; n_tissues]
    } else {
        Vec::new()
    };
    let mut lf_meg = if n_dip > 0 && n_meg_ch > 0 {
        vec![0.0_f64; n_dip * n_meg_ch]
    } else {
        Vec::new()
    };
    let mut dlf_meg: Vec<Vec<f64>> = if n_dip > 0 && n_meg_ch > 0 {
        vec![vec![0.0_f64; n_dip * n_meg_ch]; n_tissues]
    } else {
        Vec::new()
    };

    // Keep small FD verification subset from batch 0 if fd_tag_opt is requested
    let mut fd_eeg_rhs: Vec<f64> = Vec::new();
    let mut fd_eeg_adj: Vec<f64> = Vec::new();
    let mut fd_eeg_n = 0_usize;
    let mut fd_meg_groups: Vec<duneuro_amgx::MegCoilGroup> = Vec::new();
    let mut fd_meg_adj: Vec<f64> = Vec::new();
    let mut fd_meg_n = 0_usize;

    // 2. Batched EEG Base + Zero-Setup Adjoint
    if n_elec >= 2 {
        max_eeg_euler_rel = 0.0;
        let ref_v = elecs[0];
        let n_eeg_rhs = n_elec - 1;
        let batch_eeg = if n_nodes > 2_000_000 { 8_usize } else { 16_usize };
        let mut done = 0_usize;
        while done < n_eeg_rhs {
            let cur = (n_eeg_rhs - done).min(batch_eeg);
            let mut rhs_b = vec![0.0_f64; cur * n_nodes];
            for r in 0..cur {
                let ev = elecs[1 + done + r];
                let base = r * n_nodes;
                if ref_v != 0 {
                    rhs_b[base + ref_v] = -1.0;
                }
                if ev != 0 {
                    rhs_b[base + ev] = 1.0;
                }
            }
            let (t_b, rep_b) = match solver.solve_many(&rhs_b, None, true, 1e-11) {
                Ok(p) => p,
                Err(e) => {
                    let _ = writeln!(io::stderr().lock(), "EEG base solve error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            if !setup_recorded {
                amg_setup_s = rep_b.setup_seconds;
                setup_recorded = true;
            }
            eeg_base_gpu_s += rep_b.pure_gpu_seconds;

            if n_dip > 0 {
                for d in 0..n_dip {
                    let b4 = &pi_rhs[d];
                    for r in 0..cur {
                        let trow = &t_b[r * n_nodes..(r + 1) * n_nodes];
                        let mut acc = 0.0_f64;
                        for &(vi, bv) in b4 {
                            acc += trow[usize::try_from(vi).unwrap_or(0)] * bv;
                        }
                        lf_eeg[d * n_elec + 1 + done + r] = acc;
                    }
                }
            }

            let mut sum_dt = vec![0.0_f64; cur * n_nodes];
            let mut adj_rhs = vec![0.0_f64; cur * n_nodes];
            for (k_idx, &tag) in tags_sorted.iter().enumerate() {
                let sig_k = sigmas[&tag];
                for r in 0..cur {
                    let off = r * n_nodes;
                    let prod = spmv_p1_tissue_parallel(
                        &mesh,
                        tag,
                        &t_b[off..off + n_nodes],
                        -sig_k,
                        threads,
                    );
                    let dst = &mut adj_rhs[off..off + n_nodes];
                    dst.copy_from_slice(&prod);
                    dst[0] = 0.0;
                }
                let (dt_k, rep_k) = match solver.solve_many(&adj_rhs, None, true, 1e-9) {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = writeln!(io::stderr().lock(), "EEG adjoint solve err tag {tag}: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                eeg_adj_gpu_s += rep_k.pure_gpu_seconds;
                for (acc, &val) in sum_dt.iter_mut().zip(&dt_k) {
                    *acc += val;
                }
                if n_dip > 0 {
                    let dst_k = &mut dlf_eeg[k_idx];
                    for d in 0..n_dip {
                        let b4 = &pi_rhs[d];
                        for r in 0..cur {
                            let trow = &dt_k[r * n_nodes..(r + 1) * n_nodes];
                            let mut acc = 0.0_f64;
                            for &(vi, bv) in b4 {
                                acc += trow[usize::try_from(vi).unwrap_or(0)] * bv;
                            }
                            dst_k[d * n_elec + 1 + done + r] = acc;
                        }
                    }
                }
                if done == 0 && fd_tag_opt == Some(tag) {
                    let take = cur.min(4);
                    fd_eeg_n = take;
                    fd_eeg_rhs = rhs_b[..take * n_nodes].to_vec();
                    fd_eeg_adj = dt_k[..take * n_nodes].to_vec();
                }
            }
            // Degree -1 Euler homogeneity: sum_k dT_eeg/dln(sigma_k) == -T_eeg
            for r in 0..cur {
                let off = r * n_nodes;
                let mut diff_sq = 0.0_f64;
                let mut base_sq = 0.0_f64;
                for i in 0..n_nodes {
                    let d = sum_dt[off + i] + t_b[off + i];
                    diff_sq += d * d;
                    base_sq += t_b[off + i] * t_b[off + i];
                }
                max_eeg_euler_rel = max_eeg_euler_rel.max((diff_sq / base_sq.max(1e-30)).sqrt());
            }
            done += cur;
        }
    }

    // 3. Batched MEG/OPM Base + Zero-Setup Adjoint
    if n_meg_ch > 0 {
        max_meg_euler_rel = 0.0;
        let batch_coils = if n_nodes > 2_000_000 { 4_usize } else { 8_usize };
        let mut g_done = 0_usize;
        while g_done < coil_groups.len() {
            let g_end = (g_done + batch_coils).min(coil_groups.len());
            let batch_groups = &coil_groups[g_done..g_end];

            let t_ma = Instant::now();
            let base_pairs =
                assemble_meg_secondary_rhs_batch(&mesh, &sigmas, batch_groups, quad, None, threads);
            meg_rhs_asm_s += t_ma.elapsed().as_secs_f64();

            let cur = base_pairs.len();
            let mut ch_ids = Vec::with_capacity(cur);
            let mut rhs_b = vec![0.0_f64; cur * n_nodes];
            for (loc_r, (ch_idx, vec_s)) in base_pairs.into_iter().enumerate() {
                ch_ids.push(ch_idx);
                let dst = &mut rhs_b[loc_r * n_nodes..(loc_r + 1) * n_nodes];
                dst.copy_from_slice(&vec_s);
                dst[0] = 0.0;
            }
            let (t_b, rep_b) = match solver.solve_many(&rhs_b, None, true, 1e-11) {
                Ok(p) => p,
                Err(e) => {
                    let _ = writeln!(io::stderr().lock(), "MEG base solve error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            if !setup_recorded {
                amg_setup_s = rep_b.setup_seconds;
                setup_recorded = true;
            }
            meg_base_gpu_s += rep_b.pure_gpu_seconds;

            if n_dip > 0 {
                for d in 0..n_dip {
                    let b4 = &pi_rhs[d];
                    for (loc_r, &ch_idx) in ch_ids.iter().enumerate() {
                        let trow = &t_b[loc_r * n_nodes..(loc_r + 1) * n_nodes];
                        let mut sec = 0.0_f64;
                        for &(vi, bv) in b4 {
                            sec += trow[usize::try_from(vi).unwrap_or(0)] * bv;
                        }
                        lf_meg[d * n_meg_ch + ch_idx] = -sec; // add B_prim after batch loop
                    }
                }
            }

            let mut sum_dt = vec![0.0_f64; cur * n_nodes];
            let mut adj_rhs = vec![0.0_f64; cur * n_nodes];
            for (k_idx, &tag) in tags_sorted.iter().enumerate() {
                let sig_k = sigmas[&tag];
                let t_ua = Instant::now();
                let unit_s = assemble_meg_secondary_rhs_batch(
                    &mesh,
                    &sigmas,
                    batch_groups,
                    quad,
                    Some(tag),
                    threads,
                );
                meg_rhs_asm_s += t_ua.elapsed().as_secs_f64();

                for (loc_r, (_, sk_vec)) in unit_s.into_iter().enumerate() {
                    let off = loc_r * n_nodes;
                    // adj_rhs = sigma_k * (s^(k) - K^(k) * T_MEG)
                    let prod = spmv_p1_tissue_parallel(
                        &mesh,
                        tag,
                        &t_b[off..off + n_nodes],
                        -sig_k,
                        threads,
                    );
                    let dst = &mut adj_rhs[off..off + n_nodes];
                    for i in 0..n_nodes {
                        dst[i] = prod[i] + sig_k * sk_vec[i];
                    }
                    dst[0] = 0.0;
                }
                let (dt_k, rep_k) = match solver.solve_many(&adj_rhs, None, true, 1e-9) {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = writeln!(io::stderr().lock(), "MEG adjoint solve err tag {tag}: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                meg_adj_gpu_s += rep_k.pure_gpu_seconds;
                for (acc, &val) in sum_dt.iter_mut().zip(&dt_k) {
                    *acc += val;
                }
                if n_dip > 0 {
                    // Since B_total = B_prim - T_MEG * b_PI, dB_total/dln(sigma_k) = -dT_MEG/dln(sigma_k) * b_PI
                    let dst_k = &mut dlf_meg[k_idx];
                    for d in 0..n_dip {
                        let b4 = &pi_rhs[d];
                        for (loc_r, &ch_idx) in ch_ids.iter().enumerate() {
                            let trow = &dt_k[loc_r * n_nodes..(loc_r + 1) * n_nodes];
                            let mut acc = 0.0_f64;
                            for &(vi, bv) in b4 {
                                acc += trow[usize::try_from(vi).unwrap_or(0)] * bv;
                            }
                            dst_k[d * n_meg_ch + ch_idx] = -acc;
                        }
                    }
                }
                if g_done == 0 && fd_tag_opt == Some(tag) {
                    let take_groups = batch_groups.len().min(2);
                    fd_meg_groups = batch_groups[..take_groups].to_vec();
                    let take_ch: usize = fd_meg_groups.iter().map(|g| g.projections.len()).sum();
                    fd_meg_n = take_ch;
                    fd_meg_adj = dt_k[..take_ch * n_nodes].to_vec();
                }
            }
            // Degree 0 Euler homogeneity: sum_k dT_MEG/dln(sigma_k) == 0
            for r in 0..cur {
                let off = r * n_nodes;
                let mut diff_sq = 0.0_f64;
                let mut base_sq = 0.0_f64;
                for i in 0..n_nodes {
                    let d = sum_dt[off + i];
                    diff_sq += d * d;
                    base_sq += t_b[off + i] * t_b[off + i];
                }
                max_meg_euler_rel = max_meg_euler_rel.max((diff_sq / base_sq.max(1e-30)).sqrt());
            }
            g_done = g_end;
        }
        // Add primary Biot-Savart onto lf_meg so lf_meg stores exact B_total_unscaled = B_prim - B_sec
        if n_dip > 0 {
            for d in 0..n_dip {
                let (_, pos, mom) = dipoles[d];
                let prim = primary_biot_savart_channels(pos, mom, &coil_groups, n_meg_ch);
                for c in 0..n_meg_ch {
                    lf_meg[d * n_meg_ch + c] += prim[c];
                }
            }
        }
    }

    // 4. Optional Independent Centered Finite-Difference Cross-Check on fd_tag
    if let Some(fd_tag) = fd_tag_opt {
        let delta = 1e-5_f64;
        let base_sig = sigmas[&fd_tag];
        let mut s_plus = sigmas.clone();
        s_plus.insert(fd_tag, base_sig * delta.exp());
        let mut s_minus = sigmas;
        s_minus.insert(fd_tag, base_sig * (-delta).exp());

        let c_p = assemble_p1_stiffness_csr(&mesh, &s_plus, threads).expect("fd plus asm");
        let v_p = pin_first_dof_csr(&c_p.row_ptr, &c_p.col_idx, &c_p.values, 1.0).expect("fd plus pin");
        let _ = solver.update_values(v_p).expect("fd plus update");
        let eeg_p = if fd_eeg_n > 0 {
            Some(solver.solve_many(&fd_eeg_rhs, None, true, 1e-11).expect("fd eeg plus").0)
        } else {
            None
        };
        let meg_p = if fd_meg_n > 0 {
            let pairs = assemble_meg_secondary_rhs_batch(&mesh, &s_plus, &fd_meg_groups, quad, None, threads);
            let mut r_flat = vec![0.0_f64; fd_meg_n * n_nodes];
            for (loc_r, (_, sv)) in pairs.into_iter().enumerate() {
                let dst = &mut r_flat[loc_r * n_nodes..(loc_r + 1) * n_nodes];
                dst.copy_from_slice(&sv);
                dst[0] = 0.0;
            }
            Some(solver.solve_many(&r_flat, None, true, 1e-11).expect("fd meg plus").0)
        } else {
            None
        };

        let c_m = assemble_p1_stiffness_csr(&mesh, &s_minus, threads).expect("fd minus asm");
        let v_m = pin_first_dof_csr(&c_m.row_ptr, &c_m.col_idx, &c_m.values, 1.0).expect("fd minus pin");
        let _ = solver.update_values(v_m).expect("fd minus update");
        let eeg_m = if fd_eeg_n > 0 {
            Some(solver.solve_many(&fd_eeg_rhs, None, true, 1e-11).expect("fd eeg minus").0)
        } else {
            None
        };
        let meg_m = if fd_meg_n > 0 {
            let pairs = assemble_meg_secondary_rhs_batch(&mesh, &s_minus, &fd_meg_groups, quad, None, threads);
            let mut r_flat = vec![0.0_f64; fd_meg_n * n_nodes];
            for (loc_r, (_, sv)) in pairs.into_iter().enumerate() {
                let dst = &mut r_flat[loc_r * n_nodes..(loc_r + 1) * n_nodes];
                dst.copy_from_slice(&sv);
                dst[0] = 0.0;
            }
            Some(solver.solve_many(&r_flat, None, true, 1e-11).expect("fd meg minus").0)
        } else {
            None
        };

        if let (Some(tp), Some(tm)) = (eeg_p, eeg_m) {
            max_eeg_fd_rel = 0.0;
            for r in 0..fd_eeg_n {
                let off = r * n_nodes;
                let mut diff_sq = 0.0_f64;
                let mut ref_sq = 0.0_f64;
                for i in 0..n_nodes {
                    let fd_val = (tp[off + i] - tm[off + i]) / (2.0 * delta);
                    let d = fd_eeg_adj[off + i] - fd_val;
                    diff_sq += d * d;
                    ref_sq += fd_eeg_adj[off + i] * fd_eeg_adj[off + i];
                }
                max_eeg_fd_rel = max_eeg_fd_rel.max((diff_sq / ref_sq.max(1e-30)).sqrt());
            }
        }
        if let (Some(tp), Some(tm)) = (meg_p, meg_m) {
            max_meg_fd_rel = 0.0;
            for r in 0..fd_meg_n {
                let off = r * n_nodes;
                let mut diff_sq = 0.0_f64;
                let mut ref_sq = 0.0_f64;
                for i in 0..n_nodes {
                    let fd_val = (tp[off + i] - tm[off + i]) / (2.0 * delta);
                    let d = fd_meg_adj[off + i] - fd_val;
                    diff_sq += d * d;
                    ref_sq += fd_meg_adj[off + i] * fd_meg_adj[off + i];
                }
                max_meg_fd_rel = max_meg_fd_rel.max((diff_sq / ref_sq.max(1e-30)).sqrt());
            }
        }
    }

    // 5. Optional binary export of exact leadfields & log-sigma Jacobians
    if out_dir_arg != "none" && n_dip > 0 {
        let out_dir = Path::new(out_dir_arg);
        if let Err(e) = std::fs::create_dir_all(out_dir) {
            let _ = writeln!(io::stderr().lock(), "mkdir error: {e}");
            return ExitCode::FAILURE;
        }
        let write_f64s = |name: &str, data: &[f64]| -> Result<(), String> {
            let mut bytes = Vec::with_capacity(data.len() * 8);
            for &v in data {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            std::fs::write(out_dir.join(name), &bytes).map_err(|e| format!("write {name}: {e}"))
        };
        if !lf_eeg.is_empty() {
            if let Err(e) = write_f64s("L_eeg.bin", &lf_eeg) {
                let _ = writeln!(io::stderr().lock(), "{e}");
                return ExitCode::FAILURE;
            }
            for (k_idx, &tag) in tags_sorted.iter().enumerate() {
                if let Err(e) = write_f64s(&format!("dL_eeg_tag{tag}.bin"), &dlf_eeg[k_idx]) {
                    let _ = writeln!(io::stderr().lock(), "{e}");
                    return ExitCode::FAILURE;
                }
            }
        }
        if !lf_meg.is_empty() {
            if let Err(e) = write_f64s("L_meg.bin", &lf_meg) {
                let _ = writeln!(io::stderr().lock(), "{e}");
                return ExitCode::FAILURE;
            }
            for (k_idx, &tag) in tags_sorted.iter().enumerate() {
                if let Err(e) = write_f64s(&format!("dL_meg_tag{tag}.bin"), &dlf_meg[k_idx]) {
                    let _ = writeln!(io::stderr().lock(), "{e}");
                    return ExitCode::FAILURE;
                }
            }
        }
    }

    let tags_json: Vec<String> = tags_sorted.iter().map(u16::to_string).collect();
    let _ = writeln!(
        out,
        "{{\"mode\":\"emeg-adjoint-sigma\",\"mesh\":\"{mesh_path}\",\"preset\":\"{solver_label}\",\"quad_order\":\"{quad_str}\",\"n_nodes\":{n_nodes},\"n_tets\":{},\"n_tissues\":{n_tissues},\"tags\":[{}],\"n_elec\":{n_elec},\"n_meg_ch\":{n_meg_ch},\"n_dip\":{n_dip},\"load_s\":{load_s:.3},\"assemble_k_s\":{asm_s:.3},\"amg_setup_s\":{amg_setup_s:.4},\"adjoint_re_setup_s\":0.0,\"eeg_base_gpu_s\":{eeg_base_gpu_s:.3},\"eeg_adj_gpu_s\":{eeg_adj_gpu_s:.3},\"meg_rhs_asm_s\":{meg_rhs_asm_s:.3},\"meg_base_gpu_s\":{meg_base_gpu_s:.3},\"meg_adj_gpu_s\":{meg_adj_gpu_s:.3},\"max_eeg_euler_rel_err\":{max_eeg_euler_rel:.3e},\"max_meg_euler_rel_err\":{max_meg_euler_rel:.3e},\"fd_check_tag\":{},\"max_eeg_fd_rel_err\":{max_eeg_fd_rel:.3e},\"max_meg_fd_rel_err\":{max_meg_fd_rel:.3e}}}",
        mesh.tets.len(),
        tags_json.join(","),
        fd_tag_opt.map_or(-1_i32, i32::from),
    );
    let eeg_ok = max_eeg_euler_rel < 1e-10 && (max_eeg_fd_rel < 0.0 || max_eeg_fd_rel < 1e-5);
    let meg_ok = max_meg_euler_rel < 1e-10 && (max_meg_fd_rel < 0.0 || max_meg_fd_rel < 1e-4);
    if eeg_ok && meg_ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn build_fiber_dirs(mesh: &duneuro_amgx::TetMesh, spec: &str) -> Result<Vec<[f64; 3]>, String> {
    let n_tets = mesh.tets.len();
    if let Some(path) = spec.strip_prefix("file:") {
        let mut f = File::open(path).map_err(|e| format!("failed opening fiber file '{path}': {e}"))?;
        let mut raw = Vec::new();
        f.read_to_end(&mut raw).map_err(|e| format!("failed reading fiber file '{path}': {e}"))?;
        let expected = n_tets * 3 * 8;
        if raw.len() != expected {
            return Err(format!("fiber file size {} != expected {} (n_tets*3*8)", raw.len(), expected));
        }
        let mut dirs = Vec::with_capacity(n_tets);
        for ti in 0..n_tets {
            let off = ti * 24;
            let dx = f64::from_le_bytes(raw[off..off + 8].try_into().map_err(|_| "slice err")?);
            let dy = f64::from_le_bytes(raw[off + 8..off + 16].try_into().map_err(|_| "slice err")?);
            let dz = f64::from_le_bytes(raw[off + 16..off + 24].try_into().map_err(|_| "slice err")?);
            dirs.push([dx, dy, dz]);
        }
        return Ok(dirs);
    }
    let center = if let Some(coords) = spec.strip_prefix("radial:") {
        let p: Vec<f64> = coords
            .split(',')
            .map(|s| s.trim().parse::<f64>())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("invalid radial center '{coords}': {e}"))?;
        if p.len() != 3 {
            return Err(format!("expected 3 coords in '{spec}'"));
        }
        [p[0], p[1], p[2]]
    } else if spec == "radial" {
        let mut c = [0.0_f64; 3];
        for p in &mesh.nodes {
            c[0] += p[0];
            c[1] += p[1];
            c[2] += p[2];
        }
        let inv = 1.0 / f64::from(u32::try_from(mesh.nodes.len()).unwrap_or(1));
        [c[0] * inv, c[1] * inv, c[2] * inv]
    } else {
        return Err(format!("unknown fiber_spec '{spec}' (expected 'radial', 'radial:cx,cy,cz', or 'file:<path>')"));
    };
    let mut dirs = Vec::with_capacity(n_tets);
    for tet in &mesh.tets {
        let mut cx = 0.0;
        let mut cy = 0.0;
        let mut cz = 0.0;
        for &v in tet {
            let p = mesh.nodes[usize::try_from(v).unwrap_or(0)];
            cx += p[0];
            cy += p[1];
            cz += p[2];
        }
        dirs.push([0.25 * cx - center[0], 0.25 * cy - center[1], 0.25 * cz - center[2]]);
    }
    Ok(dirs)
}

fn build_aniso_tensors(
    mesh: &duneuro_amgx::TetMesh,
    sigmas: &BTreeMap<u16, f64>,
    aniso_tag: u16,
    lam_par: f64,
    lam_perp: f64,
    fiber_dirs: &[[f64; 3]],
) -> Result<Vec<SymTensor3>, String> {
    let max_tag = sigmas
        .keys()
        .copied()
        .chain(mesh.tags.iter().copied())
        .max()
        .unwrap_or(0);
    let mut lut = vec![f64::NAN; usize::from(max_tag) + 1];
    for (&tg, &sv) in sigmas {
        lut[usize::from(tg)] = sv;
    }
    let mut out = Vec::with_capacity(mesh.tets.len());
    for (ti, &tg) in mesh.tags.iter().enumerate() {
        if tg == aniso_tag {
            out.push(sym_tensor_uniaxial(fiber_dirs[ti], lam_par, lam_perp));
        } else {
            let s = lut[usize::from(tg)];
            if !s.is_finite() || s <= 0.0 {
                return Err(format!("missing/invalid conductivity for tag {tg}"));
            }
            out.push(sym_tensor_isotropic(s));
        }
    }
    Ok(out)
}

#[expect(clippy::too_many_lines, reason = "anisotropic transfer + zero-setup matrix-free adjoints + Euler/FD gatekeeps kept cohesive")]
fn run_aniso_adjoint_sigma(args: &[String], out: &mut io::StdoutLock<'_>) -> ExitCode {
    if args.len() < 8 {
        let _ = writeln!(
            io::stderr().lock(),
            "Usage: duneuro-amgx aniso-adjoint-sigma <mesh.msh> <tag=sigma,...> <aniso_tag> <lam_par> <lam_perp> <fiber_spec> [preset=pcg_aggregation] [threads=16] [elec_or_rhs=auto:64] [fd_check=1] [out_transfer_bin=-] [out_adj_prefix=-]"
        );
        return ExitCode::from(2);
    }
    let mesh_path = &args[2];
    let sigmas = match parse_sigma_map(&args[3]) {
        Ok(m) => m,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "sigma parse error: {e}");
            return ExitCode::from(2);
        }
    };
    let aniso_tag: u16 = match args[4].parse() {
        Ok(v) => v,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "invalid aniso_tag: {e}");
            return ExitCode::from(2);
        }
    };
    let lam_par: f64 = match args[5].parse() {
        Ok(v) => v,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "invalid lam_par: {e}");
            return ExitCode::from(2);
        }
    };
    let lam_perp: f64 = match args[6].parse() {
        Ok(v) => v,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "invalid lam_perp: {e}");
            return ExitCode::from(2);
        }
    };
    let fiber_spec = &args[7];
    let preset_str = args.get(8).map_or("pcg_aggregation", String::as_str);
    let threads: usize = args.get(9).and_then(|s| s.parse().ok()).unwrap_or(16);
    let elec_spec = args.get(10).map_or("auto:64", String::as_str);
    let do_fd: bool = args.get(11).and_then(|s| s.parse::<i32>().ok()).unwrap_or(1) != 0;
    let out_t_path = args.get(12).map(String::as_str).filter(|&s| s != "-");
    let out_adj_prefix = args.get(13).map(String::as_str).filter(|&s| s != "-");
    let lib_path = env::var("AMGX_LIB_PATH").unwrap_or_else(|_| DEFAULT_AMGX_LIB.to_owned());

    let t0 = Instant::now();
    let mesh = match load_gmsh2_tets(Path::new(mesh_path)) {
        Ok(m) => m,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "mesh load error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let load_s = t0.elapsed().as_secs_f64();
    let n_nodes = mesh.nodes.len();

    let fiber_dirs = match build_fiber_dirs(&mesh, fiber_spec) {
        Ok(d) => d,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "fiber build error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let tensors = match build_aniso_tensors(&mesh, &sigmas, aniso_tag, lam_par, lam_perp, &fiber_dirs) {
        Ok(t) => t,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "tensor build error: {e}");
            return ExitCode::FAILURE;
        }
    };

    // Build EEG transfer RHS: either pre-assembled binary (e.g. DUNEuro normal projection),
    // auto:N scalp cap, or vertex-index file.
    let (n_rhs, rhs_base): (usize, Vec<f64>) = if let Some(rhs_path) = elec_spec.strip_prefix("rhs:") {
        let mut f = match File::open(rhs_path) {
            Ok(f) => f,
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "failed opening rhs file '{rhs_path}': {e}");
                return ExitCode::FAILURE;
            }
        };
        let mut raw = Vec::new();
        if let Err(e) = f.read_to_end(&mut raw) {
            let _ = writeln!(io::stderr().lock(), "failed reading rhs file '{rhs_path}': {e}");
            return ExitCode::FAILURE;
        }
        let row_bytes = n_nodes * 8;
        if raw.is_empty() || raw.len() % row_bytes != 0 {
            let _ = writeln!(io::stderr().lock(), "rhs file bytes {} not a multiple of n_nodes*8 ({row_bytes})", raw.len());
            return ExitCode::FAILURE;
        }
        let nr = raw.len() / row_bytes;
        let mut vals = Vec::with_capacity(nr * n_nodes);
        for chunk in raw.chunks_exact(8) {
            vals.push(f64::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7]]));
        }
        for r in 0..nr {
            vals[r * n_nodes] = 0.0;
        }
        (nr, vals)
    } else {
        let elecs: Vec<usize> = if let Some(rest) = elec_spec.strip_prefix("auto:") {
            select_scalp_cap_vertices(&mesh, rest.parse().unwrap_or(64))
        } else {
            let txt = match std::fs::read_to_string(elec_spec) {
                Ok(s) => s,
                Err(e) => {
                    let _ = writeln!(io::stderr().lock(), "failed reading elec file '{elec_spec}': {e}");
                    return ExitCode::FAILURE;
                }
            };
            txt.lines().filter_map(|l| l.trim().parse::<usize>().ok()).collect()
        };
        if elecs.len() < 2 {
            let _ = writeln!(io::stderr().lock(), "need at least 2 electrodes");
            return ExitCode::FAILURE;
        }
        let nr = elecs.len() - 1;
        let mut vals = vec![0.0_f64; nr * n_nodes];
        let ref_v = elecs[0];
        for r in 0..nr {
            let off = r * n_nodes;
            if elecs[r + 1] != 0 {
                vals[off + elecs[r + 1]] = 1.0;
            }
            if ref_v != 0 {
                vals[off + ref_v] = -1.0;
            }
        }
        (nr, vals)
    };

    let t1 = Instant::now();
    let csr = match assemble_p1_anisotropic_stiffness_csr(&mesh, &tensors, threads) {
        Ok(c) => c,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "aniso assemble error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let asm_s = t1.elapsed().as_secs_f64();
    let pinned = match pin_first_dof_csr(&csr.row_ptr, &csr.col_idx, &csr.values, 1.0) {
        Ok(v) => v,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "pin error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let (mut solver, solver_label) = match build_solver_from_arg(
        csr.row_ptr,
        csr.col_idx,
        pinned,
        preset_str,
        1e-13,
        500,
        &lib_path,
    ) {
        Ok(p) => p,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "amgx build error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let (t_base, rep_base) = match solver.solve_many(&rhs_base, None, true, 1e-11) {
        Ok(p) => p,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "base solve error: {e}");
            return ExitCode::FAILURE;
        }
    };

    if let Some(path) = out_t_path {
        let mut f = match File::create(path) {
            Ok(f) => f,
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "failed creating '{path}': {e}");
                return ExitCode::FAILURE;
            }
        };
        let mut buf = Vec::with_capacity(t_base.len() * 8);
        for &v in &t_base {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        if let Err(e) = f.write_all(&buf) {
            let _ = writeln!(io::stderr().lock(), "failed writing '{path}': {e}");
            return ExitCode::FAILURE;
        }
    }

    // Zero-setup matrix-free discrete adjoints for ALL isotropic tissues + (lam_par, lam_perp)!
    let mut sum_dt = vec![0.0_f64; n_rhs * n_nodes];
    let mut adjoint_gpu_s = 0.0_f64;
    let mut adjoint_spmv_s = 0.0_f64;
    let mut max_adj_true_rel = rep_base.max_true_rel_residual;

    let mut iso_tags: Vec<u16> = sigmas.keys().copied().filter(|&k| k != aniso_tag).collect();
    iso_tags.sort_unstable();

    for &tag in &iso_tags {
        let sig = sigmas[&tag];
        let ts0 = Instant::now();
        let mut rhs_adj = vec![0.0_f64; n_rhs * n_nodes];
        for r in 0..n_rhs {
            let off = r * n_nodes;
            let mut f_col = spmv_p1_tissue_parallel(&mesh, tag, &t_base[off..off + n_nodes], -sig, threads);
            f_col[0] = 0.0;
            rhs_adj[off..off + n_nodes].copy_from_slice(&f_col);
        }
        adjoint_spmv_s += ts0.elapsed().as_secs_f64();
        let (dt_k, rep_k) = match solver.solve_many(&rhs_adj, None, true, 1e-11) {
            Ok(p) => p,
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "iso adjoint solve error for tag {tag}: {e}");
                return ExitCode::FAILURE;
            }
        };
        adjoint_gpu_s += rep_k.pure_gpu_seconds;
        max_adj_true_rel = max_adj_true_rel.max(rep_k.max_true_rel_residual);
        for (acc, &v) in sum_dt.iter_mut().zip(&dt_k) {
            *acc += v;
        }
    }

    let mut solve_aniso_mode = |mode: AnisoMode, lam: f64, suffix: &str| -> Result<Vec<f64>, String> {
        let ts0 = Instant::now();
        let mut rhs_adj = vec![0.0_f64; n_rhs * n_nodes];
        for r in 0..n_rhs {
            let off = r * n_nodes;
            let mut f_col = spmv_p1_anisotropic_mode_parallel(
                &mesh,
                aniso_tag,
                &fiber_dirs,
                mode,
                &t_base[off..off + n_nodes],
                -lam,
                threads,
            );
            f_col[0] = 0.0;
            rhs_adj[off..off + n_nodes].copy_from_slice(&f_col);
        }
        adjoint_spmv_s += ts0.elapsed().as_secs_f64();
        let (dt_k, rep_k) = solver
            .solve_many(&rhs_adj, None, true, 1e-11)
            .map_err(|e| format!("aniso {suffix} adjoint solve error: {e}"))?;
        adjoint_gpu_s += rep_k.pure_gpu_seconds;
        max_adj_true_rel = max_adj_true_rel.max(rep_k.max_true_rel_residual);
        for (acc, &v) in sum_dt.iter_mut().zip(&dt_k) {
            *acc += v;
        }
        if let Some(pref) = out_adj_prefix {
            let p = format!("{pref}_{suffix}.bin");
            let mut f = File::create(&p).map_err(|e| format!("create '{p}': {e}"))?;
            let mut buf = Vec::with_capacity(dt_k.len() * 8);
            for &v in &dt_k {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            f.write_all(&buf).map_err(|e| format!("write '{p}': {e}"))?;
        }
        Ok(dt_k)
    };

    let dt_par = match solve_aniso_mode(AnisoMode::Parallel, lam_par, "ln_lam_par") {
        Ok(v) => v,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "{e}");
            return ExitCode::FAILURE;
        }
    };
    let dt_perp = match solve_aniso_mode(AnisoMode::Transverse, lam_perp, "ln_lam_perp") {
        Ok(v) => v,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "{e}");
            return ExitCode::FAILURE;
        }
    };

    // Gatekeep 1: Exact Anisotropic Euler Homogeneity `sum_iso dT/dln(s) + dT/dln(lam_par) + dT/dln(lam_perp) = -T`
    let mut max_euler_rel = 0.0_f64;
    for r in 0..n_rhs {
        let off = r * n_nodes;
        let mut diff_sq = 0.0_f64;
        let mut base_sq = 0.0_f64;
        for i in 0..n_nodes {
            let d = sum_dt[off + i] + t_base[off + i];
            diff_sq += d * d;
            base_sq += t_base[off + i] * t_base[off + i];
        }
        max_euler_rel = max_euler_rel.max((diff_sq / base_sq.max(1e-30)).sqrt());
    }

    // Gatekeep 2: Optional independent centered FD cross-check on BOTH lam_par and lam_perp.
    // Optimal centered-FD step for 1e-12 solver tolerance on deep ~1%-sensitivity compartments
    // (such as white matter) is delta = 5e-4 (balances O(delta^2) ~ 2.5e-7 vs eps_sol/(2*delta*s)).
    let mut max_fd_par_rel = -1.0_f64;
    let mut max_fd_perp_rel = -1.0_f64;
    if do_fd {
        let delta = 5e-4_f64;
        let mut run_fd = |lp_p: f64, lt_p: f64, lp_m: f64, lt_m: f64, adj_ref: &[f64]| -> Result<f64, String> {
            let t_pos = build_aniso_tensors(&mesh, &sigmas, aniso_tag, lp_p, lt_p, &fiber_dirs)?;
            let c_p = assemble_p1_anisotropic_stiffness_csr(&mesh, &t_pos, threads)?;
            let v_p = pin_first_dof_csr(&c_p.row_ptr, &c_p.col_idx, &c_p.values, 1.0).map_err(|e| e.to_string())?;
            solver.update_values(v_p).map_err(|e| e.to_string())?;
            let (sol_p, _) = solver.solve_many(&rhs_base, None, true, 1e-11).map_err(|e| e.to_string())?;

            let t_neg = build_aniso_tensors(&mesh, &sigmas, aniso_tag, lp_m, lt_m, &fiber_dirs)?;
            let c_m = assemble_p1_anisotropic_stiffness_csr(&mesh, &t_neg, threads)?;
            let v_m = pin_first_dof_csr(&c_m.row_ptr, &c_m.col_idx, &c_m.values, 1.0).map_err(|e| e.to_string())?;
            solver.update_values(v_m).map_err(|e| e.to_string())?;
            let (sol_m, _) = solver.solve_many(&rhs_base, None, true, 1e-11).map_err(|e| e.to_string())?;

            let mut max_err = 0.0_f64;
            for r in 0..n_rhs {
                let off = r * n_nodes;
                let mut diff_sq = 0.0_f64;
                let mut ref_sq = 0.0_f64;
                for i in 0..n_nodes {
                    let fd_val = (sol_p[off + i] - sol_m[off + i]) / (2.0 * delta);
                    let d = adj_ref[off + i] - fd_val;
                    diff_sq += d * d;
                    ref_sq += adj_ref[off + i] * adj_ref[off + i];
                }
                max_err = max_err.max((diff_sq / ref_sq.max(1e-30)).sqrt());
            }
            Ok(max_err)
        };
        max_fd_par_rel = match run_fd(lam_par * delta.exp(), lam_perp, lam_par * (-delta).exp(), lam_perp, &dt_par) {
            Ok(v) => v,
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "FD lam_par error: {e}");
                return ExitCode::FAILURE;
            }
        };
        max_fd_perp_rel = match run_fd(lam_par, lam_perp * delta.exp(), lam_par, lam_perp * (-delta).exp(), &dt_perp) {
            Ok(v) => v,
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "FD lam_perp error: {e}");
                return ExitCode::FAILURE;
            }
        };
    }

    let _ = writeln!(
        out,
        "{{\"mode\":\"aniso-adjoint-sigma\",\"mesh\":\"{mesh_path}\",\"n_nodes\":{n_nodes},\"n_tets\":{},\"aniso_tag\":{aniso_tag},\"lam_par\":{lam_par:.6},\"lam_perp\":{lam_perp:.6},\"aniso_ratio\":{:.4},\"n_rhs\":{n_rhs},\"preset\":\"{solver_label}\",\"load_s\":{load_s:.3},\"assemble_s\":{asm_s:.3},\"amg_setup_s\":{:.4},\"adjoint_re_setup_s\":0.0,\"base_gpu_s\":{:.3},\"adjoint_all_modes_gpu_s\":{adjoint_gpu_s:.3},\"adjoint_spmv_s\":{adjoint_spmv_s:.3},\"max_true_rel\":{max_adj_true_rel:.3e},\"max_euler_rel_err\":{max_euler_rel:.3e},\"max_fd_lam_par_rel_err\":{max_fd_par_rel:.3e},\"max_fd_lam_perp_rel_err\":{max_fd_perp_rel:.3e}}}",
        mesh.tets.len(),
        lam_par / lam_perp,
        rep_base.setup_seconds,
        rep_base.pure_gpu_seconds,
    );
    if max_euler_rel < 1e-11
        && max_adj_true_rel < 1e-11
        && (max_fd_par_rel < 0.0 || max_fd_par_rel < 1e-5)
        && (max_fd_perp_rel < 0.0 || max_fd_perp_rel < 1e-5)
    {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

#[expect(clippy::too_many_lines, reason = "parallel dipole leadfield evaluation from precomputed Gmsh-order transfer matrix")]
fn run_eval_lsub_from_transfer(args: &[String], out: &mut io::StdoutLock<'_>) -> ExitCode {
    if args.len() < 8 {
        let _ = writeln!(
            io::stderr().lock(),
            "Usage: duneuro-amgx eval-lsub-from-transfer <mesh.msh> <tag=sigma,...> <transfer_nonref.bin> <dipoles.txt> <model> <out_lf.bin> [threads=16]"
        );
        return ExitCode::from(2);
    }
    let mesh_path = &args[2];
    let sigmas = match parse_sigma_map(&args[3]) {
        Ok(m) => m,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "sigma parse error: {e}");
            return ExitCode::from(2);
        }
    };
    let transfer_path = &args[4];
    let dip_path = &args[5];
    let mname = args[6].as_str();
    let out_bin = &args[7];
    let threads: usize = args.get(8).and_then(|s| s.parse().ok()).unwrap_or(16);

    let (is_pi, n_layers, restrict) = match mname {
        "pi" => (true, 0, true),
        "lsub0" => (false, 0, true),
        "lsub1" => (false, 1, true),
        "lsub2" => (false, 2, true),
        "lsub3" => (false, 3, true),
        "lsub1_unrest" => (false, 1, false),
        "lsub2_unrest" => (false, 2, false),
        other => {
            let _ = writeln!(io::stderr().lock(), "unknown model '{other}'");
            return ExitCode::from(2);
        }
    };

    let t0 = Instant::now();
    let mesh = match load_gmsh2_tets(Path::new(mesh_path)) {
        Ok(m) => m,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "mesh load error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let n_nodes = mesh.nodes.len();
    let raw_tm = match std::fs::read(transfer_path) {
        Ok(b) => b,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "failed reading transfer '{transfer_path}': {e}");
            return ExitCode::FAILURE;
        }
    };
    let row_bytes = n_nodes * 8;
    if raw_tm.is_empty() || raw_tm.len() % row_bytes != 0 {
        let _ = writeln!(io::stderr().lock(), "transfer bytes {} not multiple of n_nodes*8 ({row_bytes})", raw_tm.len());
        return ExitCode::FAILURE;
    }
    let n_rhs = raw_tm.len() / row_bytes;
    let n_elec = n_rhs + 1;
    let mut transfer_rows: Vec<Vec<f64>> = Vec::with_capacity(n_rhs);
    for r in 0..n_rhs {
        let off = r * row_bytes;
        let mut row = Vec::with_capacity(n_nodes);
        for chunk in raw_tm[off..off + row_bytes].chunks_exact(8) {
            row.push(f64::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7]]));
        }
        transfer_rows.push(row);
    }

    let dip_txt = match std::fs::read_to_string(dip_path) {
        Ok(s) => s,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "failed reading dipoles '{dip_path}': {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut dipoles: Vec<(usize, [f64; 3], [f64; 3])> = Vec::new();
    for line in dip_txt.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 7 {
            continue;
        }
        let Ok(tid) = parts[0].parse::<usize>() else { continue };
        let Ok(x) = parts[1].parse::<f64>() else { continue };
        let Ok(y) = parts[2].parse::<f64>() else { continue };
        let Ok(z) = parts[3].parse::<f64>() else { continue };
        let Ok(mx) = parts[4].parse::<f64>() else { continue };
        let Ok(my) = parts[5].parse::<f64>() else { continue };
        let Ok(mz) = parts[6].parse::<f64>() else { continue };
        dipoles.push((tid, [x, y, z], [mx, my, mz]));
    }
    if dipoles.is_empty() {
        let _ = writeln!(io::stderr().lock(), "no dipoles parsed from '{dip_path}'");
        return ExitCode::FAILURE;
    }

    let adj = MeshAdjacency::build(&mesh);
    let n_dip = dipoles.len();
    let n_threads = threads.clamp(1, n_dip);
    let chunk = n_dip.div_ceil(n_threads);
    let mut lf_flat = vec![0.0_f64; n_dip * n_elec];
    let mesh_ref = &mesh;
    let adj_ref = &adj;
    let sig_ref = &sigmas;
    let tr_ref = &transfer_rows;
    let dip_ref = &dipoles;

    let t_eval = Instant::now();
    std::thread::scope(|s| {
        for (tid_chunk, out_slice) in lf_flat.chunks_mut(chunk * n_elec).enumerate() {
            let d_start = tid_chunk * chunk;
            let d_count = out_slice.len() / n_elec;
            s.spawn(move || {
                for loc in 0..d_count {
                    let (tet_id, pos, mom) = dip_ref[d_start + loc];
                    let sparse_rhs: Vec<(u32, f64)> = if is_pi {
                        assemble_partial_integration_rhs(mesh_ref, tet_id, mom).to_vec()
                    } else {
                        assemble_local_subtraction_rhs(
                            mesh_ref,
                            adj_ref,
                            sig_ref,
                            tet_id,
                            pos,
                            mom,
                            LocalSubConfig { n_layers, restrict },
                        )
                    };
                    let dst = &mut out_slice[loc * n_elec..(loc + 1) * n_elec];
                    dst[0] = 0.0;
                    for e in 0..n_rhs {
                        let trow = &tr_ref[e];
                        let mut acc = 0.0_f64;
                        for &(v_idx, b_val) in &sparse_rhs {
                            acc += trow[usize::try_from(v_idx).unwrap_or(0)] * b_val;
                        }
                        dst[e + 1] = acc;
                    }
                }
            });
        }
    });
    let eval_s = t_eval.elapsed().as_secs_f64();

    let mut bytes = Vec::with_capacity(lf_flat.len() * 8);
    for &v in &lf_flat {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    if let Err(e) = std::fs::write(out_bin, &bytes) {
        let _ = writeln!(io::stderr().lock(), "failed writing '{out_bin}': {e}");
        return ExitCode::FAILURE;
    }
    let _ = writeln!(
        out,
        "{{\"mode\":\"eval-lsub-from-transfer\",\"model\":\"{mname}\",\"n_elec\":{n_elec},\"n_dip\":{n_dip},\"eval_s\":{eval_s:.3},\"total_s\":{:.3}}}",
        t0.elapsed().as_secs_f64()
    );
    ExitCode::SUCCESS
}

fn write_f64_le_file(path: &str, data: &[f64]) -> io::Result<()> {
    let mut f = File::create(path)?;
    let mut buf = Vec::with_capacity(1 << 20);
    for &v in data {
        buf.extend_from_slice(&v.to_le_bytes());
        if buf.len() >= (1 << 20) {
            f.write_all(&buf)?;
            buf.clear();
        }
    }
    if !buf.is_empty() {
        f.write_all(&buf)?;
    }
    Ok(())
}

struct CemBatchResult {
    sol: Vec<f64>,
    setup_s: f64,
    gpu_s: f64,
    verify_s: f64,
    max_iters: usize,
    max_true_rel: f64,
}

fn solve_cem_batched(
    solver: &AmgxSolver,
    rhs_all: &[f64],
    x0_all: Option<&[f64]>,
    total_n: usize,
    n_rhs: usize,
    batch: usize,
) -> Result<CemBatchResult, String> {
    let mut sol = vec![0.0_f64; n_rhs * total_n];
    let mut setup_s = 0.0_f64;
    let mut gpu_s = 0.0_f64;
    let mut verify_s = 0.0_f64;
    let mut max_iters = 0_usize;
    let mut max_true_rel = 0.0_f64;
    let mut done = 0_usize;
    while done < n_rhs {
        let cur = (n_rhs - done).min(batch.max(1));
        let start = done * total_n;
        let end = (done + cur) * total_n;
        let x0_slice = x0_all.map(|x| &x[start..end]);
        let (sol_b, rep) = solver
            .solve_many(&rhs_all[start..end], x0_slice, true, 1e-9)
            .map_err(|e| e.to_string())?;
        if done == 0 {
            setup_s = rep.setup_seconds;
        }
        gpu_s += rep.pure_gpu_seconds;
        verify_s += rep.verify_seconds;
        max_iters = max_iters.max(rep.max_iterations);
        max_true_rel = max_true_rel.max(rep.max_true_rel_residual);
        sol[start..end].copy_from_slice(&sol_b);
        done += cur;
    }
    Ok(CemBatchResult {
        sol,
        setup_s,
        gpu_s,
        verify_s,
        max_iters,
        max_true_rel,
    })
}

/// Solve the small `(m+1) × m` complex least-squares problem `min_y || A y - beta * e_0 ||_2`
/// for `A = I_{m+1,m} + i * omega_tau * H_{m+1,m}` using complex Givens QR (exact to `1e-15`).
/// Returns `(y, rel_res)` where `rel_res = |rhs[m]| / beta` is the exact GMRES preconditioned residual.
fn solve_complex_hessenberg_ls(
    h_cols: &[Vec<f64>],
    m: usize,
    omega_tau: f64,
    beta: f64,
) -> (Vec<(f64, f64)>, f64) {
    // Build (m+1) x m complex matrix `a` and rhs `rhs` of len m+1
    let rows = m + 1;
    let mut a = vec![vec![(0.0_f64, 0.0_f64); m]; rows];
    for j in 0..m {
        a[j][j].0 = 1.0;
        for i in 0..=(j + 1).min(m) {
            a[i][j].1 += omega_tau * h_cols[j][i];
        }
    }
    let mut rhs = vec![(0.0_f64, 0.0_f64); rows];
    rhs[0] = (beta, 0.0);

    // Complex Givens QR eliminating subdiagonal a[j+1][j] for j = 0..m
    for j in 0..m {
        let (ar, ai) = a[j][j];
        let (br, bi) = a[j + 1][j];
        let norm = (ar * ar + ai * ai + br * br + bi * bi).sqrt();
        if norm < 1e-30 {
            continue;
        }
        // Unitary 2x2 rotation G such that G * [a_jj; a_{j+1,j}] = [norm; 0]:
        // row 0: (conj(a_jj)/norm, conj(a_{j+1,j})/norm)
        // row 1: (-a_{j+1,j}/norm, a_jj/norm)
        let c0r = ar / norm;
        let c0i = -ai / norm;
        let s0r = br / norm;
        let s0i = -bi / norm;
        let c1r = -br / norm;
        let c1i = -bi / norm;
        let s1r = ar / norm;
        let s1i = ai / norm;

        let cmul = |(xr, xi): (f64, f64), (yr, yi): (f64, f64)| -> (f64, f64) {
            (xr * yr - xi * yi, xr * yi + xi * yr)
        };
        let cadd = |(xr, xi): (f64, f64), (yr, yi): (f64, f64)| -> (f64, f64) {
            (xr + yr, xi + yi)
        };

        let (top, bot) = a.split_at_mut(j + 1);
        for (u_slot, v_slot) in top[j][j..m].iter_mut().zip(&mut bot[0][j..m]) {
            let u = *u_slot;
            let v = *v_slot;
            *u_slot = cadd(cmul((c0r, c0i), u), cmul((s0r, s0i), v));
            *v_slot = cadd(cmul((c1r, c1i), u), cmul((s1r, s1i), v));
        }
        let ru = rhs[j];
        let rv = rhs[j + 1];
        rhs[j] = cadd(cmul((c0r, c0i), ru), cmul((s0r, s0i), rv));
        rhs[j + 1] = cadd(cmul((c1r, c1i), ru), cmul((s1r, s1i), rv));
    }

    // Back-substitution on upper-triangular m x m system
    let mut y = vec![(0.0_f64, 0.0_f64); m];
    for j in (0..m).rev() {
        let (mut sr, mut si) = rhs[j];
        for k in (j + 1)..m {
            let (ar, ai) = a[j][k];
            let (yr, yi) = y[k];
            sr -= ar * yr - ai * yi;
            si -= ar * yi + ai * yr;
        }
        let (dr, di) = a[j][j];
        let d2 = dr * dr + di * di;
        if d2 > 1e-30 {
            y[j] = ((sr * dr + si * di) / d2, (si * dr - sr * di) / d2);
        }
    }
    let rel_res = (rhs[m].0 * rhs[m].0 + rhs[m].1 * rhs[m].1).sqrt() / beta.max(1e-30);
    (y, rel_res)
}

fn complex_cem_max_rel_residual(
    solver: &AmgxSolver,
    patches: &[duneuro_amgx::CemPatch],
    n_nodes: usize,
    omega_tau: f64,
    u_real: &[f64],
    u_imag: &[f64],
    n_rhs: usize,
) -> Result<f64, String> {
    let total_n = solver.n();
    let rp = solver.row_ptr();
    let ci = solver.col_idx();
    let vals = solver.values();
    let mut max_rel = 0.0_f64;
    for r in 0..n_rhs {
        let off = r * total_n;
        let real_col = &u_real[off..off + total_n];
        let imag_col = &u_imag[off..off + total_n];
        let mut res_real =
            spmv_csr_parallel(rp, ci, vals, real_col, 1.0).map_err(|e| e.to_string())?;
        let mut res_imag =
            spmv_csr_parallel(rp, ci, vals, imag_col, 1.0).map_err(|e| e.to_string())?;
        spmv_cem_all_patches_add(patches, n_nodes, -omega_tau, imag_col, &mut res_real, true);
        res_real[n_nodes + 1 + r] -= 1.0;
        spmv_cem_all_patches_add(patches, n_nodes, omega_tau, real_col, &mut res_imag, true);
        let mut sq = 0.0_f64;
        for (&a, &b) in res_real.iter().zip(&res_imag) {
            sq += a * a + b * b;
        }
        max_rel = max_rel.max(sq.sqrt());
    }
    Ok(max_rel)
}

#[expect(
    clippy::too_many_lines,
    reason = "end-to-end Robin-CEM transfer, zero-setup (sigma, Z) adjoints with Generalized Euler gate, and exact complex capacitive CEM"
)]
fn run_cem_transfer(args: &[String], out: &mut impl Write) -> ExitCode {
    let (Some(mesh_path), Some(sigma_spec), Some(scalp_arg), Some(elec_path)) =
        (args.get(2), args.get(3), args.get(4), args.get(5))
    else {
        let _ = writeln!(
            out,
            "Usage: duneuro-amgx cem-transfer <mesh.msh> <tag=sigma,...> <scalp_tag|any> <elec_cem.txt> [preset=pcg_classical] [threads=16] [out_transfer.bin=-] [do_adjoints=1] [cap_omega_tau=0.0] [out_complex.bin=-] [out_adj_prefix=-] [dump_csr_prefix=-]"
        );
        return ExitCode::from(2);
    };
    let preset_str = args.get(6).map_or("pcg_classical", String::as_str);
    let threads: usize = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(16);
    let out_transfer = args.get(8).map_or("-", String::as_str);
    let do_adjoints: i32 = args.get(9).and_then(|s| s.parse().ok()).unwrap_or(1);
    let cap_omega_tau: f64 = args.get(10).and_then(|s| s.parse().ok()).unwrap_or(0.0);
    let out_complex = args.get(11).map_or("-", String::as_str);
    let out_adj_prefix = args.get(12).map_or("-", String::as_str);
    let dump_csr_prefix = args.get(13).map_or("-", String::as_str);
    let lib_path = env::var("AMGX_LIB_PATH").unwrap_or_else(|_| DEFAULT_AMGX_LIB.to_owned());

    let scalp_tag: Option<u16> = if scalp_arg == "any" || scalp_arg == "-" {
        None
    } else {
        match scalp_arg.parse::<u16>() {
            Ok(t) => Some(t),
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "error: invalid scalp_tag '{scalp_arg}': {e}");
                return ExitCode::FAILURE;
            }
        }
    };
    let sigmas = match parse_sigma_map(sigma_spec) {
        Ok(m) => m,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let specs = match parse_cem_electrodes_file(Path::new(elec_path)) {
        Ok(s) => s,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let t0 = Instant::now();
    let mesh = match load_gmsh2_tets(Path::new(mesh_path)) {
        Ok(m) => m,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let load_s = t0.elapsed().as_secs_f64();

    let t_patch = Instant::now();
    let patches = match extract_cem_patches(&mesh, scalp_tag, &specs) {
        Ok(p) => p,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let patch_extract_s = t_patch.elapsed().as_secs_f64();
    let n_nodes = mesh.nodes.len();
    let n_elec = patches.len();
    let total_n = n_nodes + n_elec;
    let n_rhs = n_elec - 1;

    let min_area = patches
        .iter()
        .map(|p| p.total_area_mm2)
        .fold(f64::INFINITY, f64::min);
    let max_area = patches
        .iter()
        .map(|p| p.total_area_mm2)
        .fold(0.0_f64, f64::max);
    let mean_area = patches.iter().map(|p| p.total_area_mm2).sum::<f64>()
        / f64::from(u32::try_from(n_elec).unwrap_or(1));
    let min_tris = patches.iter().map(|p| p.triangles.len()).min().unwrap_or(0);

    let t_asm = Instant::now();
    let (csr, pin_diag) = match assemble_cem_coupled_csr(&mesh, &sigmas, &patches, true, threads) {
        Ok(pair) => pair,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let asm_s = t_asm.elapsed().as_secs_f64();
    let nnz = csr.values.len();

    if dump_csr_prefix != "-" {
        let save_i32 = |suffix: &str, data: &[i32]| -> io::Result<()> {
            let mut f = File::create(format!("{dump_csr_prefix}.{suffix}"))?;
            let mut buf = Vec::with_capacity(data.len() * 4);
            for &v in data {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            f.write_all(&buf)
        };
        if let Err(e) = save_i32("rp.i32", &csr.row_ptr)
            .and_then(|()| save_i32("ci.i32", &csr.col_idx))
            .and_then(|()| write_f64_le_file(&format!("{dump_csr_prefix}.val.f64"), &csr.values))
        {
            let _ = writeln!(io::stderr().lock(), "error dumping CEM CSR: {e}");
            return ExitCode::FAILURE;
        }
        let mut pmeta = String::from("[");
        for (idx, p) in patches.iter().enumerate() {
            if idx > 0 {
                pmeta.push(',');
            }
            let _ = write!(
                pmeta,
                "{{\"elec_idx\":{},\"z_ohm_mm2\":{:.12e},\"area_mm2\":{:.12e},\"n_tris\":{}}}",
                p.elec_idx,
                p.z_ohm_mm2,
                p.total_area_mm2,
                p.triangles.len()
            );
        }
        pmeta.push(']');
        let meta_json = format!(
            "{{\"n_nodes\":{n_nodes},\"n_elec\":{n_elec},\"total_n\":{total_n},\"pin_diag\":{pin_diag:.12e},\"patches\":{pmeta}}}\n"
        );
        if let Err(e) = std::fs::write(format!("{dump_csr_prefix}.meta.json"), meta_json) {
            let _ = writeln!(io::stderr().lock(), "error writing CEM meta JSON: {e}");
            return ExitCode::FAILURE;
        }
    }

    let (solver, solver_label) = match build_solver_from_arg(
        csr.row_ptr,
        csr.col_idx,
        csr.values,
        preset_str,
        1e-14,
        1200,
        &lib_path,
    ) {
        Ok(pair) => pair,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error creating CEM AMGX solver: {e}");
            return ExitCode::FAILURE;
        }
    };

    // Build grounded unit-current CEM transfer RHS: e_{N + 1 + r} for r = 0..L-2 (U_0 = 0 ground)
    let mut rhs_dc = vec![0.0_f64; n_rhs * total_n];
    for r in 0..n_rhs {
        rhs_dc[r * total_n + n_nodes + 1 + r] = 1.0;
    }

    let batch = 8_usize.min(n_rhs.max(1));
    let dc_res = match solve_cem_batched(&solver, &rhs_dc, None, total_n, n_rhs, batch) {
        Ok(v) => v,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "CEM DC solve error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let t_dc = dc_res.sol;
    let setup_s = dc_res.setup_s;
    let dc_gpu_s = dc_res.gpu_s;
    let dc_verify_s = dc_res.verify_s;
    let dc_max_iters = dc_res.max_iters;
    let dc_max_true_rel = dc_res.max_true_rel;

    if out_transfer != "-"
        && let Err(e) = write_f64_le_file(out_transfer, &t_dc)
    {
        let _ = writeln!(io::stderr().lock(), "error writing transfer bin: {e}");
        return ExitCode::FAILURE;
    }

    // Zero-setup discrete adjoints for ALL tissue conductivities + total contact impedance
    let mut adj_gpu_s = 0.0_f64;
    let mut adj_spmv_s = 0.0_f64;
    let mut max_cem_euler_rel = -1.0_f64;
    let mut z_rel_rms = -1.0_f64;

    if do_adjoints != 0 {
        let mut sum_sigma_dt = vec![0.0_f64; n_rhs * total_n];
        for (&tag, &sig) in &sigmas {
            let ts = Instant::now();
            let mut rhs_k = vec![0.0_f64; n_rhs * total_n];
            for r in 0..n_rhs {
                let off = r * total_n;
                let f_vol =
                    spmv_p1_tissue_parallel(&mesh, tag, &t_dc[off..off + n_nodes], -sig, threads);
                rhs_k[off..off + n_nodes].copy_from_slice(&f_vol);
            }
            adj_spmv_s += ts.elapsed().as_secs_f64();

            let adj_k = match solve_cem_batched(&solver, &rhs_k, None, total_n, n_rhs, batch) {
                Ok(v) => v,
                Err(e) => {
                    let _ = writeln!(io::stderr().lock(), "CEM sigma adjoint tag {tag} error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            adj_gpu_s += adj_k.gpu_s;
            for (acc, &val) in sum_sigma_dt.iter_mut().zip(&adj_k.sol) {
                *acc += val;
            }
            if out_adj_prefix != "-"
                && let Err(e) =
                    write_f64_le_file(&format!("{out_adj_prefix}_tag{tag}.bin"), &adj_k.sol)
            {
                let _ = writeln!(io::stderr().lock(), "error writing sigma adjoint bin: {e}");
                return ExitCode::FAILURE;
            }
        }

        // Total contact-impedance adjoint: ∂u/∂(ln Z_all) = +M^{-1} (M_surf_pin u)
        let tz = Instant::now();
        let mut rhs_z = vec![0.0_f64; n_rhs * total_n];
        for r in 0..n_rhs {
            let off = r * total_n;
            spmv_cem_all_patches_add(
                &patches,
                n_nodes,
                1.0,
                &t_dc[off..off + total_n],
                &mut rhs_z[off..off + total_n],
                true,
            );
        }
        adj_spmv_s += tz.elapsed().as_secs_f64();

        let adj_z = match solve_cem_batched(&solver, &rhs_z, None, total_n, n_rhs, batch) {
            Ok(v) => v,
            Err(e) => {
                let _ = writeln!(io::stderr().lock(), "CEM impedance adjoint error: {e}");
                return ExitCode::FAILURE;
            }
        };
        adj_gpu_s += adj_z.gpu_s;
        let dt_z = adj_z.sol;
        if out_adj_prefix != "-"
            && let Err(e) = write_f64_le_file(&format!("{out_adj_prefix}_z_total.bin"), &dt_z)
        {
            let _ = writeln!(io::stderr().lock(), "error writing Z adjoint bin: {e}");
            return ExitCode::FAILURE;
        }

        // Verify Lean-proved Generalized CEM Euler Conservation Law:
        // || sum_k dT/dln(sigma_k) - dT/dln(Z) + T ||_2 / || T ||_2 < 1e-11
        max_cem_euler_rel = 0.0;
        let mut z_rel_sum = 0.0_f64;
        for r in 0..n_rhs {
            let off = r * total_n;
            let mut diff_sq = 0.0_f64;
            let mut base_sq = 0.0_f64;
            let mut z_sq = 0.0_f64;
            for i in 0..total_n {
                let d = sum_sigma_dt[off + i] - dt_z[off + i] + t_dc[off + i];
                diff_sq += d * d;
                base_sq += t_dc[off + i] * t_dc[off + i];
                z_sq += dt_z[off + i] * dt_z[off + i];
            }
            max_cem_euler_rel = max_cem_euler_rel.max((diff_sq / base_sq.max(1e-30)).sqrt());
            z_rel_sum += (z_sq / base_sq.max(1e-30)).sqrt();
        }
        z_rel_rms = z_rel_sum / f64::from(u32::try_from(n_rhs).unwrap_or(1));
    }

    // Optional Exact Complex Capacitive CEM: (M_DC + i * omega_tau * M_surf_pin)(u_R + i u_I) = b
    // Shift-Invariant Real-Arnoldi GMRES on M_DC^{-1} A = I + i * omega_tau * (M_DC^{-1} M_surf_pin):
    // 1 real GPU solve per Krylov step, 0.000 s re-setup, unconditionally convergent for ANY omega_tau > 0!
    let mut complex_gpu_s = 0.0_f64;
    let mut complex_iters = 0_usize;
    let mut soderholm_lin_rel = -1.0_f64;
    let mut exact_complex_rel = -1.0_f64;
    let mut lin_vs_exact_imag_rel = -1.0_f64;
    let mut lin_vs_exact_real_rel = -1.0_f64;

    if cap_omega_tau > 0.0 {
        let max_krylov = 28_usize;
        let mut betas = vec![0.0_f64; n_rhs];
        // Basis vectors v_basis[j] has len n_rhs * total_n (column-wise orthonormal per RHS r)
        let mut v_basis: Vec<Vec<f64>> = Vec::with_capacity(max_krylov + 1);
        let mut v0 = vec![0.0_f64; n_rhs * total_n];
        for (r, beta) in betas.iter_mut().enumerate() {
            let off = r * total_n;
            let norm = t_dc[off..off + total_n]
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt();
            *beta = norm;
            if norm > 1e-30 {
                let inv = 1.0 / norm;
                for i in 0..total_n {
                    v0[off + i] = t_dc[off + i] * inv;
                }
            }
        }
        v_basis.push(v0);

        // Per-RHS real upper Hessenberg columns h_per_rhs[r][j] has length j + 2
        let mut h_per_rhs: Vec<Vec<Vec<f64>>> = vec![Vec::with_capacity(max_krylov); n_rhs];
        let mut u_imag_lin = vec![0.0_f64; n_rhs * total_n];
        let mut u_real = vec![0.0_f64; n_rhs * total_n];
        let mut u_imag = vec![0.0_f64; n_rhs * total_n];

        for j in 0..max_krylov {
            let mut rhs_surf = vec![0.0_f64; n_rhs * total_n];
            for r in 0..n_rhs {
                let off = r * total_n;
                spmv_cem_all_patches_add(
                    &patches,
                    n_nodes,
                    1.0,
                    &v_basis[j][off..off + total_n],
                    &mut rhs_surf[off..off + total_n],
                    true,
                );
            }
            let step = match solve_cem_batched(&solver, &rhs_surf, None, total_n, n_rhs, batch) {
                Ok(v) => v,
                Err(e) => {
                    let _ = writeln!(io::stderr().lock(), "CEM Arnoldi step {j} error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            complex_gpu_s += step.gpu_s;
            let mut w_all = step.sol;

            // Step j = 0 yields Söderholm (2026) 1st-order linearized capacitive CEM for free!
            if j == 0 {
                for (r, &beta) in betas.iter().enumerate() {
                    let off = r * total_n;
                    let scale = -cap_omega_tau * beta;
                    for i in 0..total_n {
                        u_imag_lin[off + i] = scale * w_all[off + i];
                    }
                }
                soderholm_lin_rel = match complex_cem_max_rel_residual(
                    &solver,
                    &patches,
                    n_nodes,
                    cap_omega_tau,
                    &t_dc,
                    &u_imag_lin,
                    n_rhs,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = writeln!(io::stderr().lock(), "Soderholm lin residual error: {e}");
                        return ExitCode::FAILURE;
                    }
                };
            }

            // Double Modified Gram-Schmidt (MGS2) in parallel across RHS columns
            let mut v_next = vec![0.0_f64; n_rhs * total_n];
            let v_basis_ref: &[Vec<f64>] = &v_basis;
            let new_h_cols: Vec<Vec<f64>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(n_rhs);
                for (r, (w_slice, v_slice)) in w_all
                    .chunks_mut(total_n)
                    .zip(v_next.chunks_mut(total_n))
                    .enumerate()
                {
                    let off = r * total_n;
                    handles.push(scope.spawn(move || {
                        let mut h_col = vec![0.0_f64; j + 2];
                        for _pass in 0..2 {
                            for (i, vi_all) in v_basis_ref.iter().enumerate() {
                                let vi = &vi_all[off..off + total_n];
                                let dot: f64 = w_slice.iter().zip(vi).map(|(a, b)| a * b).sum();
                                h_col[i] += dot;
                                for (wk, &vik) in w_slice.iter_mut().zip(vi) {
                                    *wk -= dot * vik;
                                }
                            }
                        }
                        let h_sub = w_slice.iter().map(|v| v * v).sum::<f64>().sqrt();
                        h_col[j + 1] = h_sub;
                        if h_sub > 1e-15 {
                            let inv = 1.0 / h_sub;
                            for (dst, &val) in v_slice.iter_mut().zip(w_slice.iter()) {
                                *dst = val * inv;
                            }
                        }
                        h_col
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("MGS2 worker panicked"))
                    .collect()
            });
            for (h_rhs, h_col) in h_per_rhs.iter_mut().zip(new_h_cols) {
                h_rhs.push(h_col);
            }
            v_basis.push(v_next);

            // Free O(m^2) Givens-QR residual check (0.000001 s!) — only reconstruct on convergence!
            let m = j + 1;
            let mut max_gmres_rel = 0.0_f64;
            for (r, h_rhs) in h_per_rhs.iter().enumerate() {
                let (_, rel) = solve_complex_hessenberg_ls(h_rhs, m, cap_omega_tau, betas[r]);
                max_gmres_rel = max_gmres_rel.max(rel);
            }
            complex_iters = m;
            if max_gmres_rel < 1e-10 || m == max_krylov {
                let v_ref: &[Vec<f64>] = &v_basis;
                let h_ref: &[Vec<Vec<f64>>] = &h_per_rhs;
                let betas_ref: &[f64] = &betas;
                std::thread::scope(|scope| {
                    for (r, (ur_dst, ui_dst)) in u_real
                        .chunks_mut(total_n)
                        .zip(u_imag.chunks_mut(total_n))
                        .enumerate()
                    {
                        let off = r * total_n;
                        scope.spawn(move || {
                            let (y, _) = solve_complex_hessenberg_ls(
                                &h_ref[r],
                                m,
                                cap_omega_tau,
                                betas_ref[r],
                            );
                            ur_dst.fill(0.0);
                            ui_dst.fill(0.0);
                            for (k, &(yr, yi)) in y.iter().enumerate() {
                                let vk = &v_ref[k][off..off + total_n];
                                for ((dst_r, dst_i), &vval) in
                                    ur_dst.iter_mut().zip(ui_dst.iter_mut()).zip(vk)
                                {
                                    *dst_r += yr * vval;
                                    *dst_i += yi * vval;
                                }
                            }
                        });
                    }
                });

                exact_complex_rel = match complex_cem_max_rel_residual(
                    &solver,
                    &patches,
                    n_nodes,
                    cap_omega_tau,
                    &u_real,
                    &u_imag,
                    n_rhs,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = writeln!(io::stderr().lock(), "complex Arnoldi residual error: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                if exact_complex_rel < 5e-11 || m == max_krylov {
                    break;
                }
            }
        }

        // Quantify truncation error of Söderholm 2026 1st-order linearization vs exact complex CEM
        let mut real_diff_sq = 0.0_f64;
        let mut real_norm_sq = 0.0_f64;
        let mut imag_diff_sq = 0.0_f64;
        let mut imag_norm_sq = 0.0_f64;
        for idx in 0..u_real.len() {
            let d_real = u_real[idx] - t_dc[idx];
            real_diff_sq += d_real * d_real;
            real_norm_sq += u_real[idx] * u_real[idx];
            let d_imag = u_imag[idx] - u_imag_lin[idx];
            imag_diff_sq += d_imag * d_imag;
            imag_norm_sq += u_imag[idx] * u_imag[idx];
        }
        lin_vs_exact_real_rel = (real_diff_sq / real_norm_sq.max(1e-30)).sqrt();
        lin_vs_exact_imag_rel = (imag_diff_sq / imag_norm_sq.max(1e-30)).sqrt();

        if out_complex != "-" {
            let mut stacked = Vec::with_capacity(u_real.len() + u_imag.len());
            stacked.extend_from_slice(&u_real);
            stacked.extend_from_slice(&u_imag);
            if let Err(e) = write_f64_le_file(out_complex, &stacked) {
                let _ = writeln!(io::stderr().lock(), "error writing complex CEM bin: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    let ms_per_ch = dc_gpu_s * 1000.0 / f64::from(u32::try_from(n_rhs).unwrap_or(1));
    let _ = writeln!(
        out,
        "{{\"mode\":\"cem-transfer\",\"mesh\":\"{mesh_path}\",\"n_nodes\":{n_nodes},\"n_tets\":{},\"n_elec\":{n_elec},\"total_n\":{total_n},\"nnz\":{nnz},\"preset\":\"{solver_label}\",\"pin_diag\":{pin_diag:.6e},\"patch_area_min_mm2\":{min_area:.3},\"patch_area_mean_mm2\":{mean_area:.3},\"patch_area_max_mm2\":{max_area:.3},\"patch_min_tris\":{min_tris},\"load_s\":{load_s:.3},\"patch_s\":{patch_extract_s:.3},\"assemble_s\":{asm_s:.3},\"amg_setup_s\":{setup_s:.4},\"dc_gpu_s\":{dc_gpu_s:.3},\"dc_ms_per_ch\":{ms_per_ch:.2},\"dc_verify_s\":{dc_verify_s:.3},\"dc_max_iters\":{dc_max_iters},\"dc_max_true_rel\":{dc_max_true_rel:.3e},\"do_adjoints\":{do_adjoints},\"adjoint_re_setup_s\":0.0,\"adjoint_gpu_s\":{adj_gpu_s:.3},\"adjoint_spmv_s\":{adj_spmv_s:.3},\"max_cem_euler_rel_err\":{max_cem_euler_rel:.3e},\"z_rel_sensitivity_rms\":{z_rel_rms:.6e},\"cap_omega_tau\":{cap_omega_tau:.6},\"complex_re_setup_s\":0.0,\"complex_gpu_s\":{complex_gpu_s:.3},\"complex_iters\":{complex_iters},\"soderholm_lin_complex_rel_err\":{soderholm_lin_rel:.3e},\"exact_complex_rel_err\":{exact_complex_rel:.3e},\"lin_vs_exact_real_rel_diff\":{lin_vs_exact_real_rel:.6e},\"lin_vs_exact_imag_rel_diff\":{lin_vs_exact_imag_rel:.6e}}}",
        mesh.tets.len(),
    );
    let ok_dc = dc_max_true_rel < 1e-9;
    let ok_adj = do_adjoints == 0 || max_cem_euler_rel < 1e-9;
    let ok_cap = cap_omega_tau <= 0.0 || exact_complex_rel < 1e-9;
    if ok_dc && ok_adj && ok_cap {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map_or("selftest", String::as_str);
    let mut out = io::stdout().lock();

    match cmd {
        "solve-msh" => return run_solve_msh(&args, &mut out),
        "solve-msh-ir" => return run_solve_msh_ir(&args, &mut out),
        "adjoint-sigma" => return run_adjoint_sigma(&args, &mut out),
        "aniso-adjoint-sigma" => return run_aniso_adjoint_sigma(&args, &mut out),
        "eval-lsub-from-transfer" => return run_eval_lsub_from_transfer(&args, &mut out),
        "leadfield-msh" => return run_leadfield_msh(&args, &mut out),
        "meg-leadfield-msh" => return run_meg_leadfield_msh(&args, &mut out),
        "emeg-adjoint-sigma" => return run_emeg_adjoint_sigma(&args, &mut out),
        "cem-transfer" => return run_cem_transfer(&args, &mut out),
        "pod-rom" => return run_pod_rom(&args, &mut out),
        "dump-csr" => return run_dump_csr(&args, &mut out),
        "selftest" => {}
        _ => {
            let _ = writeln!(
                out,
                "Usage:\n  duneuro-amgx selftest [grid_m=32] [n_rhs=8] [preset=pcg_classical]\n  duneuro-amgx solve-msh <mesh.msh> <tag=sigma,...> [n_elec=64] [preset=pcg_aggregation] [threads=16] [batch=8]"
            );
            return ExitCode::from(2);
        }
    }

    let m: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(32);
    let n_rhs: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(8);
    let preset_str = args.get(4).map_or("pcg_classical", String::as_str);
    let lib_path = env::var("AMGX_LIB_PATH").unwrap_or_else(|_| DEFAULT_AMGX_LIB.to_owned());

    let ctx = ResourcedContext::from_env();
    let _ = ctx.write_heartbeat("build_matrix", 0, n_rhs);

    let (rp, ci, raw_vals) = build_3d_jump_laplacian(m);
    let n = rp.len() - 1;
    let vals = match pin_first_dof_csr(&rp, &ci, &raw_vals, 1.0) {
        Ok(v) => v,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let mut rhs = vec![0.0_f64; n_rhs * n];
    for r in 0..n_rhs {
        for i in 1..n {
            let fi = f64::from(u32::try_from(i).unwrap_or(0));
            let fr = f64::from(u32::try_from(r + 1).unwrap_or(1));
            rhs[r * n + i] = (fi * 0.013 * fr).sin() + 0.5 * (fi * 0.0037 * fr).cos();
        }
    }

    let (solver, solver_label) = match build_solver_from_arg(
        rp,
        ci,
        vals,
        preset_str,
        1e-13,
        300,
        &lib_path,
    ) {
        Ok(pair) => pair,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let _ = ctx.write_heartbeat("solve", 0, n_rhs);
    match solver.solve_many(&rhs, None, true, 1e-12) {
        Ok((_sol, rep)) => {
            let _ = ctx.write_heartbeat("done", n_rhs, n_rhs);
            let _ = writeln!(
                out,
                "RUST AMGX PASS | preset={} | N={} nnz={} | rhs={} | setup={:.3}s | pure_gpu={:.3}s ({:.1} ms/rhs) | cpu_verify={:.3}s | max_iters={} | max_true_rel={:.2e}",
                solver_label,
                n,
                raw_vals.len(),
                rep.n_rhs,
                rep.setup_seconds,
                rep.pure_gpu_seconds,
                rep.pure_gpu_seconds * 1000.0 / f64::from(u32::try_from(rep.n_rhs).unwrap_or(1)),
                rep.verify_seconds,
                rep.max_iterations,
                rep.max_true_rel_residual
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "error: {e}");
            ExitCode::FAILURE
        }
    }
}
