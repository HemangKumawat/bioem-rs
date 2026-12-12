//! AUTO-GENERATED FROM `specs/bioem_kernels.py` (SHA-256: `811ad88941160f509bf123bc1f0b77d6f04a4aba610f8858be6ad1791d044616`).
//!
//! DO NOT EDIT BY HAND — regenerate with:
//!   `.venv/bin/python3 scripts/compile_bioem_spec.py --write`
//!
//! Every algebraic formula and parameter-validity guard below is compiled from the
//! exact same symbolic SymPy AST as `EegOpenProblems.GeneratedKernels` (Lean 4),
//! `wolters_lab.duneuro_gpu.generated_laws` (Python), and `thesis/generated_equations.tex`.

#![allow(
    clippy::too_many_arguments,
    clippy::excessive_precision,
    clippy::unnecessary_cast,
    clippy::doc_markdown,
    clippy::similar_names,
    clippy::unreadable_literal,
    reason = "Machine-generated symbolic kernels compiled from specs/bioem_kernels.py"
)]

/// Consistent P1 Triangle-Mass Robin CEM Surface Element.
/// Exact consistent P1 surface-mass & electrode-coupling block for one scalp triangle of area A and contact impedance Z (Somersalo et al. 1992; cem.rs:325-337). Closes the lumped-vs-consistent Lean abstraction gap (LN-M4).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CemTriangleMassOut {
    /// Symbolic output `diag_v` compiled from `specs/bioem_kernels.py`.
    pub diag_v: f64,
    /// Symbolic output `off_v` compiled from `specs/bioem_kernels.py`.
    pub off_v: f64,
    /// Symbolic output `coup_v` compiled from `specs/bioem_kernels.py`.
    pub coup_v: f64,
    /// Symbolic output `edof_v` compiled from `specs/bioem_kernels.py`.
    pub edof_v: f64,
    /// Symbolic output `energy` compiled from `specs/bioem_kernels.py`.
    pub energy: f64,
}

/// Runtime domain & finiteness precondition guard for `cem_triangle_mass`.
#[inline]
#[must_use]
pub fn cem_triangle_mass_params_valid(area: f64, z_ohm: f64, u0: f64, u1: f64, u2: f64, u_e: f64) -> bool {
    area.is_finite() && z_ohm.is_finite() && u0.is_finite() && u1.is_finite() && u2.is_finite() && u_e.is_finite() && (area > 0.0_f64) && (z_ohm > 0.0_f64)
}

/// Evaluates `cem_triangle_mass` from the verified single-source symbolic AST.
#[inline]
#[must_use]
pub fn cem_triangle_mass(area: f64, z_ohm: f64, u0: f64, u1: f64, u2: f64, u_e: f64) -> CemTriangleMassOut {
    CemTriangleMassOut {
        diag_v: (area / (6.0_f64 * z_ohm)),
        off_v: (area / (12.0_f64 * z_ohm)),
        coup_v: (-(area / (3.0_f64 * z_ohm))),
        edof_v: (area / z_ohm),
        energy: (((area * (u_e * u_e)) / z_ohm) + ((area * ((u0 * u0) + (u1 * u1) + (u2 * u2))) / (6.0_f64 * z_ohm)) + ((area * ((u0 * u1) + (u0 * u2) + (u1 * u2))) / (6.0_f64 * z_ohm)) + (-((2.0_f64 * area * u_e * (u0 + u1 + u2)) / (3.0_f64 * z_ohm)))),
    }
}

/// Anisotropic 3x3 SPD Local Subtraction Transition RHS (Höltershinken 2025 Lemma 1).
/// Exact symmetric 3x3 tensor contraction Sigma_K * grad(phi_k) dotted with the transition face-flux sum F = sum_F eta_F int_F chi * u_inf dS (fixes FW-C1 / BT-C1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnisoLsubTransitionNodeOut {
    /// Symbolic output `sg_x` compiled from `specs/bioem_kernels.py`.
    pub sg_x: f64,
    /// Symbolic output `sg_y` compiled from `specs/bioem_kernels.py`.
    pub sg_y: f64,
    /// Symbolic output `sg_z` compiled from `specs/bioem_kernels.py`.
    pub sg_z: f64,
    /// Symbolic output `rhs_k` compiled from `specs/bioem_kernels.py`.
    pub rhs_k: f64,
}

/// Runtime domain & finiteness precondition guard for `aniso_lsub_transition_node`.
#[inline]
#[must_use]
pub fn aniso_lsub_transition_node_params_valid(txx: f64, txy: f64, txz: f64, tyy: f64, tyz: f64, tzz: f64, gx: f64, gy: f64, gz: f64, fx: f64, fy: f64, fz: f64, inv_4pi_sig: f64) -> bool {
    txx.is_finite() && txy.is_finite() && txz.is_finite() && tyy.is_finite() && tyz.is_finite() && tzz.is_finite() && gx.is_finite() && gy.is_finite() && gz.is_finite() && fx.is_finite() && fy.is_finite() && fz.is_finite() && inv_4pi_sig.is_finite() && (inv_4pi_sig > 0.0_f64)
}

/// Evaluates `aniso_lsub_transition_node` from the verified single-source symbolic AST.
#[inline]
#[must_use]
pub fn aniso_lsub_transition_node(txx: f64, txy: f64, txz: f64, tyy: f64, tyz: f64, tzz: f64, gx: f64, gy: f64, gz: f64, fx: f64, fy: f64, fz: f64, inv_4pi_sig: f64) -> AnisoLsubTransitionNodeOut {
    AnisoLsubTransitionNodeOut {
        sg_x: ((gx * txx) + (gy * txy) + (gz * txz)),
        sg_y: ((gx * txy) + (gy * tyy) + (gz * tyz)),
        sg_z: ((gx * txz) + (gy * tyz) + (gz * tzz)),
        rhs_k: (-(inv_4pi_sig * ((fx * ((gx * txx) + (gy * txy) + (gz * txz))) + (fy * ((gx * txy) + (gy * tyy) + (gz * tyz))) + (fz * ((gx * txz) + (gy * tyz) + (gz * tzz)))))),
    }
}

/// Exact Isotropic MEG Local Subtraction Gauss-Curl Surface Integrand.
/// Elementwise Gauss-curl face flux (sigma_K - sigma_inf) * chi * u_inf * (eta x K_c), reducing near-face 3D O(1/r^3) singularity to 2D O(1/r^2) (meg.rs).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MegGaussCurlFaceFluxOut {
    /// Symbolic output `jx` compiled from `specs/bioem_kernels.py`.
    pub jx: f64,
    /// Symbolic output `jy` compiled from `specs/bioem_kernels.py`.
    pub jy: f64,
    /// Symbolic output `jz` compiled from `specs/bioem_kernels.py`.
    pub jz: f64,
}

/// Runtime domain & finiteness precondition guard for `meg_gauss_curl_face_flux`.
#[inline]
#[must_use]
pub fn meg_gauss_curl_face_flux_params_valid(sig_k: f64, sig_inf: f64, chi: f64, u_inf: f64, etax: f64, etay: f64, etaz: f64, kx: f64, ky: f64, kz: f64) -> bool {
    sig_k.is_finite() && sig_inf.is_finite() && chi.is_finite() && u_inf.is_finite() && etax.is_finite() && etay.is_finite() && etaz.is_finite() && kx.is_finite() && ky.is_finite() && kz.is_finite() && (sig_k > 0.0_f64) && (sig_inf > 0.0_f64)
}

/// Evaluates `meg_gauss_curl_face_flux` from the verified single-source symbolic AST.
#[inline]
#[must_use]
pub fn meg_gauss_curl_face_flux(sig_k: f64, sig_inf: f64, chi: f64, u_inf: f64, etax: f64, etay: f64, etaz: f64, kx: f64, ky: f64, kz: f64) -> MegGaussCurlFaceFluxOut {
    MegGaussCurlFaceFluxOut {
        jx: (chi * u_inf * (sig_k + (-sig_inf)) * ((etay * kz) + (-(etaz * ky)))),
        jy: (chi * u_inf * (sig_k + (-sig_inf)) * ((etaz * kx) + (-(etax * kz)))),
        jz: (chi * u_inf * (sig_k + (-sig_inf)) * ((etax * ky) + (-(etay * kx)))),
    }
}

/// Parallel-RC Capacitive CEM Impedance & Gauge-Invariant Pairwise Compliance.
/// Exact squared impedance |Z(omega)|^2 = Z^2 / (1 + (omega*tau)^2) and ground-gauge-invariant pairwise compliance difference (u_a - u_b)^2 (fixes BT-C5 ground-referenced Vpp bug).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapacitiveRcComplianceOut {
    /// Symbolic output `z_abs_sq` compiled from `specs/bioem_kernels.py`.
    pub z_abs_sq: f64,
    /// Symbolic output `v_pair_sq` compiled from `specs/bioem_kernels.py`.
    pub v_pair_sq: f64,
}

/// Runtime domain & finiteness precondition guard for `capacitive_rc_compliance`.
#[inline]
#[must_use]
pub fn capacitive_rc_compliance_params_valid(z_ohm: f64, omega: f64, tau: f64, u_a: f64, u_b: f64) -> bool {
    z_ohm.is_finite() && omega.is_finite() && tau.is_finite() && u_a.is_finite() && u_b.is_finite() && (z_ohm > 0.0_f64)
}

/// Evaluates `capacitive_rc_compliance` from the verified single-source symbolic AST.
#[inline]
#[must_use]
pub fn capacitive_rc_compliance(z_ohm: f64, omega: f64, tau: f64, u_a: f64, u_b: f64) -> CapacitiveRcComplianceOut {
    CapacitiveRcComplianceOut {
        z_abs_sq: ((z_ohm * z_ohm) / (1.0_f64 + ((omega * omega) * (tau * tau)))),
        v_pair_sq: ((u_a + (-u_b)) * (u_a + (-u_b))),
    }
}

/// Conductivity S/m <-> S/mm Conversion & Physical EEG SI Invariance.
/// Locks S/m <-> S/mm conversion against millimeter-mesh EEG SI scaling (1e6 for S/m, 1e3 for S/mm) so physical potential is invariant under representation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DimensionalEegUnitsOut {
    /// Symbolic output `sm_to_smm` compiled from `specs/bioem_kernels.py`.
    pub sm_to_smm: f64,
    /// Symbolic output `smm_to_sm` compiled from `specs/bioem_kernels.py`.
    pub smm_to_sm: f64,
    /// Symbolic output `eeg_scale_sm` compiled from `specs/bioem_kernels.py`.
    pub eeg_scale_sm: f64,
    /// Symbolic output `eeg_scale_smm` compiled from `specs/bioem_kernels.py`.
    pub eeg_scale_smm: f64,
}

/// Runtime domain & finiteness precondition guard for `dimensional_eeg_units`.
#[inline]
#[must_use]
pub fn dimensional_eeg_units_params_valid(sigma_sm: f64, sigma_smm: f64) -> bool {
    sigma_sm.is_finite() && sigma_smm.is_finite() && (sigma_sm > 0.0_f64) && (sigma_smm > 0.0_f64)
}

/// Evaluates `dimensional_eeg_units` from the verified single-source symbolic AST.
#[inline]
#[must_use]
pub fn dimensional_eeg_units(sigma_sm: f64, sigma_smm: f64) -> DimensionalEegUnitsOut {
    DimensionalEegUnitsOut {
        sm_to_smm: (sigma_sm / 1000.0_f64),
        smm_to_sm: (1000.0_f64 * sigma_smm),
        eeg_scale_sm: (1000000.0_f64 / sigma_sm),
        eeg_scale_smm: (1000.0_f64 / sigma_smm),
    }
}

/// Shift-Invariant Owen/Jansen Sobol Estimators & Evoked 1/N_ave Covariance Scaling.
/// Locks shift-invariant Owen (2013) first-order Sobol numerator, Jansen (1999) total-effect term, and trial-averaged evoked noise variance scaling 1/N_ave (fixes BT-C3 and W-C1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UqSobolAndEvokedLawsOut {
    /// Symbolic output `owen_first_term` compiled from `specs/bioem_kernels.py`.
    pub owen_first_term: f64,
    /// Symbolic output `jansen_total_term` compiled from `specs/bioem_kernels.py`.
    pub jansen_total_term: f64,
    /// Symbolic output `evoked_var` compiled from `specs/bioem_kernels.py`.
    pub evoked_var: f64,
}

/// Runtime domain & finiteness precondition guard for `uq_sobol_and_evoked_laws`.
#[inline]
#[must_use]
pub fn uq_sobol_and_evoked_laws_params_valid(f_a: f64, f_b: f64, f_b_bar: f64, f_abi: f64, var_trial: f64, nave: f64) -> bool {
    f_a.is_finite() && f_b.is_finite() && f_b_bar.is_finite() && f_abi.is_finite() && var_trial.is_finite() && nave.is_finite() && (var_trial > 0.0_f64) && (nave >= 1.0_f64)
}

/// Evaluates `uq_sobol_and_evoked_laws` from the verified single-source symbolic AST.
#[inline]
#[must_use]
pub fn uq_sobol_and_evoked_laws(f_a: f64, f_b: f64, f_b_bar: f64, f_abi: f64, var_trial: f64, nave: f64) -> UqSobolAndEvokedLawsOut {
    UqSobolAndEvokedLawsOut {
        owen_first_term: ((f_abi + (-f_a)) * (f_b + (-f_b_bar))),
        jansen_total_term: (((f_a + (-f_abi)) * (f_a + (-f_abi))) / 2.0_f64),
        evoked_var: (var_trial / nave),
    }
}

/// Convenience wrapper returning `(diag_v, off_v, coup_v, edof_v)` for `cem.rs`
/// directly from the Lean-verified `cem_triangle_mass` kernel.
#[inline]
#[must_use]
pub fn cem_triangle_mass_entries(area: f64, z_ohm_mm2: f64) -> (f64, f64, f64, f64) {
    let out = cem_triangle_mass(area, z_ohm_mm2, 0.0, 0.0, 0.0, 0.0);
    (out.diag_v, out.off_v, out.coup_v, out.edof_v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_cem_triangle_conservation_and_spd() {
        assert!(cem_triangle_mass_params_valid(2.5, 1.2, 0.3, -0.4, 0.7, 0.1));
        assert!(!cem_triangle_mass_params_valid(2.5, 0.0, 0.0, 0.0, 0.0, 0.0));
        let r = cem_triangle_mass(2.5, 1.2, 0.3, -0.4, 0.7, 0.1);
        assert!((r.diag_v + 2.0 * r.off_v + r.coup_v).abs() < 1e-15);
        assert!((3.0 * r.coup_v + r.edof_v).abs() < 1e-15);
        assert!(r.energy > 0.0);
        let r_const = cem_triangle_mass(2.5, 1.2, 0.5, 0.5, 0.5, 0.5);
        assert!(r_const.energy.abs() < 1e-15);
    }

    #[test]
    fn generated_aniso_lsub_charge_neutrality_and_reciprocity() {
        let g0 = [0.2, -0.1, 0.4];
        let g1 = [-0.5, 0.3, -0.2];
        let g2 = [0.1, 0.2, -0.5];
        let g3 = [-(g0[0] + g1[0] + g2[0]), -(g0[1] + g1[1] + g2[1]), -(g0[2] + g1[2] + g2[2])];
        let mut sum_rhs = 0.0;
        for g in [g0, g1, g2, g3] {
            sum_rhs += aniso_lsub_transition_node(
                0.42, 0.05, -0.03, 0.14, 0.02, 0.11,
                g[0], g[1], g[2], 1.3, -0.7, 0.9, 0.241,
            ).rhs_k;
        }
        assert!(sum_rhs.abs() < 1e-14);
        let a = aniso_lsub_transition_node(0.42, 0.05, -0.03, 0.14, 0.02, 0.11, 0.2, -0.1, 0.4, 1.3, -0.7, 0.9, 0.241);
        let b = aniso_lsub_transition_node(0.42, 0.05, -0.03, 0.14, 0.02, 0.11, 1.3, -0.7, 0.9, 0.2, -0.1, 0.4, 0.241);
        assert!((a.rhs_k - b.rhs_k).abs() < 1e-15);
    }

    #[test]
    fn generated_meg_gauss_curl_antisymmetry_and_homogeneity() {
        let f1 = meg_gauss_curl_face_flux(1.79, 0.33, 0.5, 1.0 / 0.33, 0.0, 0.0, 1.0, 0.2, -0.3, 0.4);
        let f2 = meg_gauss_curl_face_flux(1.79, 0.33, 0.5, 1.0 / 0.33, 0.0, 0.0, -1.0, 0.2, -0.3, 0.4);
        assert!((f1.jx + f2.jx).abs() < 1e-15 && (f1.jy + f2.jy).abs() < 1e-15 && (f1.jz + f2.jz).abs() < 1e-15);
        let f_scaled = meg_gauss_curl_face_flux(7.0 * 1.79, 7.0 * 0.33, 0.5, 1.0 / (7.0 * 0.33), 0.0, 0.0, 1.0, 0.2, -0.3, 0.4);
        assert!((f1.jx - f_scaled.jx).abs() < 1e-14 && (f1.jy - f_scaled.jy).abs() < 1e-14);
    }

    #[test]
    fn generated_rc_units_and_sobol_shift_invariance() {
        let rc = capacitive_rc_compliance(10.0, 12566.37, 50e-6, 4.2, -3.1);
        let rc_shifted = capacitive_rc_compliance(10.0, 12566.37, 50e-6, 4.2 + 99.0, -3.1 + 99.0);
        assert!(rc.z_abs_sq < 100.0);
        assert!((rc.v_pair_sq - rc_shifted.v_pair_sq).abs() < 1e-12);
        let du = dimensional_eeg_units(0.33, 0.00033);
        assert!((du.eeg_scale_sm - du.eeg_scale_smm).abs() < 1e-9);
        let u1 = uq_sobol_and_evoked_laws(1.02, 0.99, 1.00, 1.05, 4.0, 100.0);
        let u2 = uq_sobol_and_evoked_laws(101.02, 100.99, 101.00, 101.05, 4.0, 100.0);
        assert!((u1.owen_first_term - u2.owen_first_term).abs() < 1e-11);
        assert!((u1.jansen_total_term - u2.jansen_total_term).abs() < 1e-11);
        assert!(u1.evoked_var <= 4.0);
    }
}
