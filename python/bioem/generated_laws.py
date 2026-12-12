"""AUTO-GENERATED FROM `specs/bioem_kernels.py` (SHA-256: `811ad88941160f509bf123bc1f0b77d6f04a4aba610f8858be6ad1791d044616`).

DO NOT EDIT BY HAND — regenerate with:
  .venv/bin/python3 scripts/compile_bioem_spec.py --write

Compiled from the exact same symbolic SymPy AST as:
  - Lean 4: `docs/open-problems/lean/EegOpenProblems/GeneratedKernels.lean`
  - Rust:   `workbench/crates/duneuro-amgx/src/generated_kernels.rs`
  - LaTeX:  `thesis/generated_equations.tex`
"""
from __future__ import annotations

from dataclasses import dataclass
import math

SPEC_SHA256 = "811ad88941160f509bf123bc1f0b77d6f04a4aba610f8858be6ad1791d044616"

@dataclass(frozen=True)
class CemTriangleMassOut:
    """Consistent P1 Triangle-Mass Robin CEM Surface Element."""

    diag_v: float
    off_v: float
    coup_v: float
    edof_v: float
    energy: float

def cem_triangle_mass_params_valid(area: float, z_ohm: float, u0: float, u1: float, u2: float, u_e: float) -> bool:
    """Runtime domain & finiteness precondition guard for `cem_triangle_mass`."""
    return bool(math.isfinite(area) and math.isfinite(z_ohm) and math.isfinite(u0) and math.isfinite(u1) and math.isfinite(u2) and math.isfinite(u_e) and (area > 0.0) and (z_ohm > 0.0))

def cem_triangle_mass(area: float, z_ohm: float, u0: float, u1: float, u2: float, u_e: float) -> CemTriangleMassOut:
    """Exact consistent P1 surface-mass & electrode-coupling block for one scalp triangle of area A and contact impedance Z (Somersalo et al. 1992; cem.rs:325-337). Closes the lumped-vs-consistent Lean abstraction gap (LN-M4)."""
    return CemTriangleMassOut(
        diag_v=(area / (6.0 * z_ohm)),
        off_v=(area / (12.0 * z_ohm)),
        coup_v=(-(area / (3.0 * z_ohm))),
        edof_v=(area / z_ohm),
        energy=(((area * (u_e ** 2)) / z_ohm) + ((area * ((u0 ** 2) + (u1 ** 2) + (u2 ** 2))) / (6.0 * z_ohm)) + ((area * ((u0 * u1) + (u0 * u2) + (u1 * u2))) / (6.0 * z_ohm)) + (-((2.0 * area * u_e * (u0 + u1 + u2)) / (3.0 * z_ohm)))),
    )

@dataclass(frozen=True)
class AnisoLsubTransitionNodeOut:
    """Anisotropic 3x3 SPD Local Subtraction Transition RHS (Höltershinken 2025 Lemma 1)."""

    sg_x: float
    sg_y: float
    sg_z: float
    rhs_k: float

def aniso_lsub_transition_node_params_valid(txx: float, txy: float, txz: float, tyy: float, tyz: float, tzz: float, gx: float, gy: float, gz: float, fx: float, fy: float, fz: float, inv_4pi_sig: float) -> bool:
    """Runtime domain & finiteness precondition guard for `aniso_lsub_transition_node`."""
    return bool(math.isfinite(txx) and math.isfinite(txy) and math.isfinite(txz) and math.isfinite(tyy) and math.isfinite(tyz) and math.isfinite(tzz) and math.isfinite(gx) and math.isfinite(gy) and math.isfinite(gz) and math.isfinite(fx) and math.isfinite(fy) and math.isfinite(fz) and math.isfinite(inv_4pi_sig) and (inv_4pi_sig > 0.0))

def aniso_lsub_transition_node(txx: float, txy: float, txz: float, tyy: float, tyz: float, tzz: float, gx: float, gy: float, gz: float, fx: float, fy: float, fz: float, inv_4pi_sig: float) -> AnisoLsubTransitionNodeOut:
    """Exact symmetric 3x3 tensor contraction Sigma_K * grad(phi_k) dotted with the transition face-flux sum F = sum_F eta_F int_F chi * u_inf dS (fixes FW-C1 / BT-C1)."""
    return AnisoLsubTransitionNodeOut(
        sg_x=((gx * txx) + (gy * txy) + (gz * txz)),
        sg_y=((gx * txy) + (gy * tyy) + (gz * tyz)),
        sg_z=((gx * txz) + (gy * tyz) + (gz * tzz)),
        rhs_k=(-(inv_4pi_sig * ((fx * ((gx * txx) + (gy * txy) + (gz * txz))) + (fy * ((gx * txy) + (gy * tyy) + (gz * tyz))) + (fz * ((gx * txz) + (gy * tyz) + (gz * tzz)))))),
    )

@dataclass(frozen=True)
class MegGaussCurlFaceFluxOut:
    """Exact Isotropic MEG Local Subtraction Gauss-Curl Surface Integrand."""

    jx: float
    jy: float
    jz: float

def meg_gauss_curl_face_flux_params_valid(sig_k: float, sig_inf: float, chi: float, u_inf: float, etax: float, etay: float, etaz: float, kx: float, ky: float, kz: float) -> bool:
    """Runtime domain & finiteness precondition guard for `meg_gauss_curl_face_flux`."""
    return bool(math.isfinite(sig_k) and math.isfinite(sig_inf) and math.isfinite(chi) and math.isfinite(u_inf) and math.isfinite(etax) and math.isfinite(etay) and math.isfinite(etaz) and math.isfinite(kx) and math.isfinite(ky) and math.isfinite(kz) and (sig_k > 0.0) and (sig_inf > 0.0))

def meg_gauss_curl_face_flux(sig_k: float, sig_inf: float, chi: float, u_inf: float, etax: float, etay: float, etaz: float, kx: float, ky: float, kz: float) -> MegGaussCurlFaceFluxOut:
    """Elementwise Gauss-curl face flux (sigma_K - sigma_inf) * chi * u_inf * (eta x K_c), reducing near-face 3D O(1/r^3) singularity to 2D O(1/r^2) (meg.rs)."""
    return MegGaussCurlFaceFluxOut(
        jx=(chi * u_inf * (sig_k + (-sig_inf)) * ((etay * kz) + (-(etaz * ky)))),
        jy=(chi * u_inf * (sig_k + (-sig_inf)) * ((etaz * kx) + (-(etax * kz)))),
        jz=(chi * u_inf * (sig_k + (-sig_inf)) * ((etax * ky) + (-(etay * kx)))),
    )

@dataclass(frozen=True)
class CapacitiveRcComplianceOut:
    """Parallel-RC Capacitive CEM Impedance & Gauge-Invariant Pairwise Compliance."""

    z_abs_sq: float
    v_pair_sq: float

def capacitive_rc_compliance_params_valid(z_ohm: float, omega: float, tau: float, u_a: float, u_b: float) -> bool:
    """Runtime domain & finiteness precondition guard for `capacitive_rc_compliance`."""
    return bool(math.isfinite(z_ohm) and math.isfinite(omega) and math.isfinite(tau) and math.isfinite(u_a) and math.isfinite(u_b) and (z_ohm > 0.0))

def capacitive_rc_compliance(z_ohm: float, omega: float, tau: float, u_a: float, u_b: float) -> CapacitiveRcComplianceOut:
    """Exact squared impedance |Z(omega)|^2 = Z^2 / (1 + (omega*tau)^2) and ground-gauge-invariant pairwise compliance difference (u_a - u_b)^2 (fixes BT-C5 ground-referenced Vpp bug)."""
    return CapacitiveRcComplianceOut(
        z_abs_sq=((z_ohm ** 2) / (1.0 + ((omega ** 2) * (tau ** 2)))),
        v_pair_sq=((u_a + (-u_b)) ** 2),
    )

@dataclass(frozen=True)
class DimensionalEegUnitsOut:
    """Conductivity S/m <-> S/mm Conversion & Physical EEG SI Invariance."""

    sm_to_smm: float
    smm_to_sm: float
    eeg_scale_sm: float
    eeg_scale_smm: float

def dimensional_eeg_units_params_valid(sigma_sm: float, sigma_smm: float) -> bool:
    """Runtime domain & finiteness precondition guard for `dimensional_eeg_units`."""
    return bool(math.isfinite(sigma_sm) and math.isfinite(sigma_smm) and (sigma_sm > 0.0) and (sigma_smm > 0.0))

def dimensional_eeg_units(sigma_sm: float, sigma_smm: float) -> DimensionalEegUnitsOut:
    """Locks S/m <-> S/mm conversion against millimeter-mesh EEG SI scaling (1e6 for S/m, 1e3 for S/mm) so physical potential is invariant under representation."""
    return DimensionalEegUnitsOut(
        sm_to_smm=(sigma_sm / 1000.0),
        smm_to_sm=(1000.0 * sigma_smm),
        eeg_scale_sm=(1000000.0 / sigma_sm),
        eeg_scale_smm=(1000.0 / sigma_smm),
    )

@dataclass(frozen=True)
class UqSobolAndEvokedLawsOut:
    """Shift-Invariant Owen/Jansen Sobol Estimators & Evoked 1/N_ave Covariance Scaling."""

    owen_first_term: float
    jansen_total_term: float
    evoked_var: float

def uq_sobol_and_evoked_laws_params_valid(f_a: float, f_b: float, f_b_bar: float, f_abi: float, var_trial: float, nave: float) -> bool:
    """Runtime domain & finiteness precondition guard for `uq_sobol_and_evoked_laws`."""
    return bool(math.isfinite(f_a) and math.isfinite(f_b) and math.isfinite(f_b_bar) and math.isfinite(f_abi) and math.isfinite(var_trial) and math.isfinite(nave) and (var_trial > 0.0) and (nave >= 1.0))

def uq_sobol_and_evoked_laws(f_a: float, f_b: float, f_b_bar: float, f_abi: float, var_trial: float, nave: float) -> UqSobolAndEvokedLawsOut:
    """Locks shift-invariant Owen (2013) first-order Sobol numerator, Jansen (1999) total-effect term, and trial-averaged evoked noise variance scaling 1/N_ave (fixes BT-C3 and W-C1)."""
    return UqSobolAndEvokedLawsOut(
        owen_first_term=((f_abi + (-f_a)) * (f_b + (-f_b_bar))),
        jansen_total_term=(((f_a + (-f_abi)) ** 2) / 2.0),
        evoked_var=(var_trial / nave),
    )
