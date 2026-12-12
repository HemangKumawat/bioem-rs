"""Single-Source Symbolic Specification for BioEM-RS Algebraic Kernels & Physical Laws.

Inspired by Lanyon AI's single-spec dual-emission architecture (github.com/lanyonai),
extended to FOUR locked compilation targets from ONE symbolic SymPy AST:

  1. Lean 4 + Mathlib (`GeneratedKernels.lean`)
  2. Pure Rust        (`generated_kernels.rs`)
  3. Python           (`generated_laws.py`)
  4. LaTeX            (`thesis/generated_equations.tex`)

Every formula below is defined ONCE as a SymPy expression (plus explicit domain
preconditions). `scripts/compile_bioem_spec.py` deterministically translates that
exact expression tree into all 4 languages and fails closed (`--check`) if any
generated target drifts by a single byte.
"""
from __future__ import annotations

from dataclasses import dataclass
import sympy as sp


@dataclass(frozen=True)
class Precondition:
    """Typed inequality precondition shared between runtime guards and Lean hypotheses."""

    name: str
    lhs: sp.Expr
    op: str  # ">", ">=", "<", "<=", "!="
    rhs: sp.Expr


@dataclass(frozen=True)
class FieldSpec:
    """Named output expression inside a kernel."""

    name: str
    expr: sp.Expr
    latex_lhs: str


@dataclass(frozen=True)
class KernelSpec:
    """Single symbolic kernel compiled simultaneously to Lean 4, Rust, Python, and LaTeX."""

    id: str
    title: str
    doc: str
    params: tuple[sp.Symbol, ...]
    preconditions: tuple[Precondition, ...]
    fields: tuple[FieldSpec, ...]
    latex_macro: str
    lean_theorems: tuple[str, ...]


# ---------------------------------------------------------------------------
# Symbolic Variables (all real-valued)
# ---------------------------------------------------------------------------
area, z_ohm, omega, tau = sp.symbols("area z_ohm omega tau", real=True)
u0, u1, u2, u_e = sp.symbols("u0 u1 u2 u_e", real=True)
txx, txy, txz, tyy, tyz, tzz = sp.symbols("txx txy txz tyy tyz tzz", real=True)
gx, gy, gz, fx, fy, fz = sp.symbols("gx gy gz fx fy fz", real=True)
inv_4pi_sig = sp.symbols("inv_4pi_sig", real=True)
sig_k, sig_inf, chi, u_inf = sp.symbols("sig_k sig_inf chi u_inf", real=True)
etax, etay, etaz, kx, ky, kz = sp.symbols("etax etay etaz kx ky kz", real=True)
u_a, u_b = sp.symbols("u_a u_b", real=True)
sigma_sm, sigma_smm = sp.symbols("sigma_sm sigma_smm", real=True)
var_trial, nave = sp.symbols("var_trial nave", real=True)
f_a, f_b, f_b_bar, f_abi = sp.symbols("f_a f_b f_b_bar f_abi", real=True)


# ---------------------------------------------------------------------------
# 1. Consistent P1 Triangle-Mass Robin-Boundary CEM Surface Element (cem.rs)
# ---------------------------------------------------------------------------
CEM_DIAG = area / (sp.Integer(6) * z_ohm)
CEM_OFF = area / (sp.Integer(12) * z_ohm)
CEM_COUP = -area / (sp.Integer(3) * z_ohm)
CEM_EDOF = area / z_ohm

# Exact 4-DOF quadratic energy x^T M_T x expanded from the exact same entries:
CEM_ENERGY = (
    CEM_DIAG * (u0**2 + u1**2 + u2**2)
    + sp.Integer(2) * CEM_OFF * (u0 * u1 + u1 * u2 + u2 * u0)
    + sp.Integer(2) * CEM_COUP * u_e * (u0 + u1 + u2)
    + CEM_EDOF * u_e**2
)

SPEC_CEM_TRIANGLE = KernelSpec(
    id="cem_triangle_mass",
    title="Consistent P1 Triangle-Mass Robin CEM Surface Element",
    doc=(
        "Exact consistent P1 surface-mass & electrode-coupling block for one scalp triangle "
        "of area A and contact impedance Z (Somersalo et al. 1992; cem.rs:325-337). "
        "Closes the lumped-vs-consistent Lean abstraction gap (LN-M4)."
    ),
    params=(area, z_ohm, u0, u1, u2, u_e),
    preconditions=(
        Precondition("hA", area, ">", sp.Integer(0)),
        Precondition("hZ", z_ohm, ">", sp.Integer(0)),
    ),
    fields=(
        FieldSpec("diag_v", CEM_DIAG, r"M_{ii}^{\mathrm{CEM}}"),
        FieldSpec("off_v", CEM_OFF, r"M_{ij}^{\mathrm{CEM}}"),
        FieldSpec("coup_v", CEM_COUP, r"M_{i,\ell}^{\mathrm{CEM}}"),
        FieldSpec("edof_v", CEM_EDOF, r"M_{\ell\ell}^{\mathrm{CEM}}"),
        FieldSpec("energy", CEM_ENERGY, r"\mathcal{E}_T(u, U_\ell)"),
    ),
    latex_macro="BioemEqCemTriMass",
    lean_theorems=(
        """theorem cem_triangle_mass_nodal_row_sum_zero (area z_ohm u0 u1 u2 u_e : ℝ) (hZ : z_ohm > 0) :
    let r := cem_triangle_mass area z_ohm u0 u1 u2 u_e
    r.diag_v + r.off_v + r.off_v + r.coup_v = 0 := by
  dsimp [cem_triangle_mass]
  have hZne : z_ohm ≠ 0 := ne_of_gt hZ
  field_simp [hZne]
  ring""",
        """theorem cem_triangle_mass_edof_row_sum_zero (area z_ohm u0 u1 u2 u_e : ℝ) (hZ : z_ohm > 0) :
    let r := cem_triangle_mass area z_ohm u0 u1 u2 u_e
    r.coup_v + r.coup_v + r.coup_v + r.edof_v = 0 := by
  dsimp [cem_triangle_mass]
  have hZne : z_ohm ≠ 0 := ne_of_gt hZ
  field_simp [hZne]
  ring""",
        """theorem cem_triangle_mass_energy_sos (area z_ohm u0 u1 u2 u_e : ℝ) (hZ : z_ohm > 0) :
    (cem_triangle_mass area z_ohm u0 u1 u2 u_e).energy =
      (area / (12 * z_ohm)) *
        ((u0 - u_e) ^ 2 + (u1 - u_e) ^ 2 + (u2 - u_e) ^ 2 + ((u0 - u_e) + (u1 - u_e) + (u2 - u_e)) ^ 2) := by
  dsimp [cem_triangle_mass]
  have hZne : z_ohm ≠ 0 := ne_of_gt hZ
  field_simp [hZne]
  ring""",
        """theorem cem_triangle_mass_energy_nonneg (area z_ohm u0 u1 u2 u_e : ℝ) (hA : area > 0) (hZ : z_ohm > 0) :
    0 ≤ (cem_triangle_mass area z_ohm u0 u1 u2 u_e).energy := by
  rw [cem_triangle_mass_energy_sos area z_ohm u0 u1 u2 u_e hZ]
  have hAZ : 0 ≤ area / (12 * z_ohm) := by positivity
  have hsq : 0 ≤ (u0 - u_e) ^ 2 + (u1 - u_e) ^ 2 + (u2 - u_e) ^ 2 + ((u0 - u_e) + (u1 - u_e) + (u2 - u_e)) ^ 2 := by
    positivity
  exact mul_nonneg hAZ hsq""",
        """theorem cem_triangle_mass_energy_zero_iff (area z_ohm u0 u1 u2 u_e : ℝ) (hA : area > 0) (hZ : z_ohm > 0) :
    (cem_triangle_mass area z_ohm u0 u1 u2 u_e).energy = 0 ↔ u0 = u_e ∧ u1 = u_e ∧ u2 = u_e := by
  rw [cem_triangle_mass_energy_sos area z_ohm u0 u1 u2 u_e hZ]
  have hAZ : area / (12 * z_ohm) ≠ 0 := ne_of_gt (by positivity)
  constructor
  · intro h
    have hsum : (u0 - u_e) ^ 2 + (u1 - u_e) ^ 2 + (u2 - u_e) ^ 2 + ((u0 - u_e) + (u1 - u_e) + (u2 - u_e)) ^ 2 = 0 :=
      (mul_eq_zero.mp h).resolve_left hAZ
    have h0 : u0 - u_e = 0 := by nlinarith [sq_nonneg (u0 - u_e), sq_nonneg (u1 - u_e), sq_nonneg (u2 - u_e), sq_nonneg ((u0 - u_e) + (u1 - u_e) + (u2 - u_e))]
    have h1 : u1 - u_e = 0 := by nlinarith [sq_nonneg (u0 - u_e), sq_nonneg (u1 - u_e), sq_nonneg (u2 - u_e), sq_nonneg ((u0 - u_e) + (u1 - u_e) + (u2 - u_e))]
    have h2 : u2 - u_e = 0 := by nlinarith [sq_nonneg (u0 - u_e), sq_nonneg (u1 - u_e), sq_nonneg (u2 - u_e), sq_nonneg ((u0 - u_e) + (u1 - u_e) + (u2 - u_e))]
    exact ⟨sub_eq_zero.mp h0, sub_eq_zero.mp h1, sub_eq_zero.mp h2⟩
  · rintro ⟨rfl, rfl, rfl⟩
    ring""",
    ),
)


# ---------------------------------------------------------------------------
# 2. Anisotropic Symmetric 3x3 Tensor Local Subtraction Transition RHS (source_models.rs)
# ---------------------------------------------------------------------------
SG_X = txx * gx + txy * gy + txz * gz
SG_Y = txy * gx + tyy * gy + tyz * gz
SG_Z = txz * gx + tyz * gy + tzz * gz
ANISO_RHS_NODE = -inv_4pi_sig * (SG_X * fx + SG_Y * fy + SG_Z * fz)

SPEC_ANISO_LSUB = KernelSpec(
    id="aniso_lsub_transition_node",
    title="Anisotropic 3x3 SPD Local Subtraction Transition RHS (Höltershinken 2025 Lemma 1)",
    doc=(
        "Exact symmetric 3x3 tensor contraction Sigma_K * grad(phi_k) dotted with the "
        "transition face-flux sum F = sum_F eta_F int_F chi * u_inf dS (fixes FW-C1 / BT-C1)."
    ),
    params=(txx, txy, txz, tyy, tyz, tzz, gx, gy, gz, fx, fy, fz, inv_4pi_sig),
    preconditions=(
        Precondition("hInv", inv_4pi_sig, ">", sp.Integer(0)),
    ),
    fields=(
        FieldSpec("sg_x", SG_X, r"(\mathbf{\Sigma}_K \nabla \varphi_k)_x"),
        FieldSpec("sg_y", SG_Y, r"(\mathbf{\Sigma}_K \nabla \varphi_k)_y"),
        FieldSpec("sg_z", SG_Z, r"(\mathbf{\Sigma}_K \nabla \varphi_k)_z"),
        FieldSpec("rhs_k", ANISO_RHS_NODE, r"b_{\mathrm{trans},k}"),
    ),
    latex_macro="BioemEqAnisoLsubNode",
    lean_theorems=(
        """theorem aniso_lsub_reduces_to_isotropic (s gx gy gz fx fy fz inv4 : ℝ) :
    (aniso_lsub_transition_node s 0 0 s 0 s gx gy gz fx fy fz inv4).rhs_k =
      -inv4 * s * (gx * fx + gy * fy + gz * fz) := by
  dsimp [aniso_lsub_transition_node]
  ring""",
        """theorem aniso_lsub_symmetry_adjoint (txx txy txz tyy tyz tzz ux uy uz vx vy vz inv4 : ℝ) :
    (aniso_lsub_transition_node txx txy txz tyy tyz tzz ux uy uz vx vy vz inv4).rhs_k =
    (aniso_lsub_transition_node txx txy txz tyy tyz tzz vx vy vz ux uy uz inv4).rhs_k := by
  dsimp [aniso_lsub_transition_node]
  ring""",
        """theorem aniso_lsub_charge_neutral (txx txy txz tyy tyz tzz
    g0x g0y g0z g1x g1y g1z g2x g2y g2z g3x g3y g3z fx fy fz inv4 : ℝ)
    (hx : g0x + g1x + g2x + g3x = 0)
    (hy : g0y + g1y + g2y + g3y = 0)
    (hz : g0z + g1z + g2z + g3z = 0) :
    (aniso_lsub_transition_node txx txy txz tyy tyz tzz g0x g0y g0z fx fy fz inv4).rhs_k +
    (aniso_lsub_transition_node txx txy txz tyy tyz tzz g1x g1y g1z fx fy fz inv4).rhs_k +
    (aniso_lsub_transition_node txx txy txz tyy tyz tzz g2x g2y g2z fx fy fz inv4).rhs_k +
    (aniso_lsub_transition_node txx txy txz tyy tyz tzz g3x g3y g3z fx fy fz inv4).rhs_k = 0 := by
  dsimp [aniso_lsub_transition_node]
  have h1 : g3x = -(g0x + g1x + g2x) := by linarith
  have h2 : g3y = -(g0y + g1y + g2y) := by linarith
  have h3 : g3z = -(g0z + g1z + g2z) := by linarith
  rw [h1, h2, h3]
  ring""",
    ),
)


# ---------------------------------------------------------------------------
# 3. MEG Gauss-Curl Surface Integrand (meg.rs: exact 1/r^3 -> 1/r^2 reduction)
# ---------------------------------------------------------------------------
MEG_SCALE = (sig_k - sig_inf) * chi * u_inf
MEG_CX = MEG_SCALE * (etay * kz - etaz * ky)
MEG_CY = MEG_SCALE * (etaz * kx - etax * kz)
MEG_CZ = MEG_SCALE * (etax * ky - etay * kx)

SPEC_MEG_GAUSS_CURL = KernelSpec(
    id="meg_gauss_curl_face_flux",
    title="Exact Isotropic MEG Local Subtraction Gauss-Curl Surface Integrand",
    doc=(
        "Elementwise Gauss-curl face flux (sigma_K - sigma_inf) * chi * u_inf * (eta x K_c), "
        "reducing near-face 3D O(1/r^3) singularity to 2D O(1/r^2) (meg.rs)."
    ),
    params=(sig_k, sig_inf, chi, u_inf, etax, etay, etaz, kx, ky, kz),
    preconditions=(
        Precondition("hSigK", sig_k, ">", sp.Integer(0)),
        Precondition("hSigInf", sig_inf, ">", sp.Integer(0)),
    ),
    fields=(
        FieldSpec("jx", MEG_CX, r"J_{\partial K, x}"),
        FieldSpec("jy", MEG_CY, r"J_{\partial K, y}"),
        FieldSpec("jz", MEG_CZ, r"J_{\partial K, z}"),
    ),
    latex_macro="BioemEqMegGaussCurl",
    lean_theorems=(
        """theorem meg_gauss_curl_antisymmetric_normal (sig_k sig_inf chi u_inf etax etay etaz kx ky kz : ℝ) :
    let f1 := meg_gauss_curl_face_flux sig_k sig_inf chi u_inf etax etay etaz kx ky kz
    let f2 := meg_gauss_curl_face_flux sig_k sig_inf chi u_inf (-etax) (-etay) (-etaz) kx ky kz
    f1.jx + f2.jx = 0 ∧ f1.jy + f2.jy = 0 ∧ f1.jz + f2.jz = 0 := by
  dsimp [meg_gauss_curl_face_flux]
  refine ⟨by ring, by ring, by ring⟩""",
        """theorem meg_gauss_curl_orthog_normal (sig_k sig_inf chi u_inf etax etay etaz kx ky kz : ℝ) :
    let f := meg_gauss_curl_face_flux sig_k sig_inf chi u_inf etax etay etaz kx ky kz
    f.jx * etax + f.jy * etay + f.jz * etaz = 0 := by
  dsimp [meg_gauss_curl_face_flux]
  ring""",
        """theorem meg_gauss_curl_homog_deg_zero (alpha sig_k sig_inf chi u_num etax etay etaz kx ky kz : ℝ)
    (hAlpha : alpha ≠ 0) (hSig : sig_inf ≠ 0) :
    meg_gauss_curl_face_flux (alpha * sig_k) (alpha * sig_inf) chi (u_num / (alpha * sig_inf)) etax etay etaz kx ky kz =
    meg_gauss_curl_face_flux sig_k sig_inf chi (u_num / sig_inf) etax etay etaz kx ky kz := by
  dsimp [meg_gauss_curl_face_flux]
  congr 1 <;> field_simp [hAlpha, hSig]""",
    ),
)


# ---------------------------------------------------------------------------
# 4. Capacitive Parallel-RC Impedance & Gauge-Invariant Pairwise Compliance (BT-C5)
# ---------------------------------------------------------------------------
RC_Z_SQ = z_ohm**2 / (sp.Integer(1) + (omega * tau) ** 2)
PAIR_DIFF_SQ = (u_a - u_b) ** 2

SPEC_RC_COMPLIANCE = KernelSpec(
    id="capacitive_rc_compliance",
    title="Parallel-RC Capacitive CEM Impedance & Gauge-Invariant Pairwise Compliance",
    doc=(
        "Exact squared impedance |Z(omega)|^2 = Z^2 / (1 + (omega*tau)^2) and ground-gauge-invariant "
        "pairwise compliance difference (u_a - u_b)^2 (fixes BT-C5 ground-referenced Vpp bug)."
    ),
    params=(z_ohm, omega, tau, u_a, u_b),
    preconditions=(
        Precondition("hZ", z_ohm, ">", sp.Integer(0)),
    ),
    fields=(
        FieldSpec("z_abs_sq", RC_Z_SQ, r"|Z(\omega)|^2"),
        FieldSpec("v_pair_sq", PAIR_DIFF_SQ, r"|U_a - U_b|^2"),
    ),
    latex_macro="BioemEqRcCompliance",
    lean_theorems=(
        """theorem rc_impedance_sq_le_dc (z_ohm omega tau u_a u_b : ℝ) :
    (capacitive_rc_compliance z_ohm omega tau u_a u_b).z_abs_sq ≤ z_ohm ^ 2 := by
  dsimp [capacitive_rc_compliance]
  have hsq : 0 ≤ omega ^ 2 * tau ^ 2 := by positivity
  have hpos : 0 < 1 + omega ^ 2 * tau ^ 2 := by linarith
  rw [div_le_iff₀ hpos]
  nlinarith [sq_nonneg z_ohm, hsq]""",
        """theorem pairwise_compliance_shift_invariant (z_ohm omega tau u_a u_b c : ℝ) :
    (capacitive_rc_compliance z_ohm omega tau (u_a + c) (u_b + c)).v_pair_sq =
    (capacitive_rc_compliance z_ohm omega tau u_a u_b).v_pair_sq := by
  dsimp [capacitive_rc_compliance]
  ring""",
    ),
)


# ---------------------------------------------------------------------------
# 5. Dimensional Conductivity Scaling & Physical EEG SI Invariance (Stage 0 fix!)
# ---------------------------------------------------------------------------
SM_TO_SMM = sigma_sm / sp.Integer(1000)
SMM_TO_SM = sigma_smm * sp.Integer(1000)
EEG_SI_FROM_SM = sp.Integer(1000000) / sigma_sm
EEG_SI_FROM_SMM = sp.Integer(1000) / sigma_smm

SPEC_DIMENSIONAL_UNITS = KernelSpec(
    id="dimensional_eeg_units",
    title="Conductivity S/m <-> S/mm Conversion & Physical EEG SI Invariance",
    doc=(
        "Locks S/m <-> S/mm conversion against millimeter-mesh EEG SI scaling "
        "(1e6 for S/m, 1e3 for S/mm) so physical potential is invariant under representation."
    ),
    params=(sigma_sm, sigma_smm),
    preconditions=(
        Precondition("hSigSm", sigma_sm, ">", sp.Integer(0)),
        Precondition("hSigSmm", sigma_smm, ">", sp.Integer(0)),
    ),
    fields=(
        FieldSpec("sm_to_smm", SM_TO_SMM, r"\sigma_{\mathrm{S/mm}}"),
        FieldSpec("smm_to_sm", SMM_TO_SM, r"\sigma_{\mathrm{S/m}}"),
        FieldSpec("eeg_scale_sm", EEG_SI_FROM_SM, r"\Phi_{\mathrm{SI}}(\sigma_{\mathrm{S/m}})"),
        FieldSpec("eeg_scale_smm", EEG_SI_FROM_SMM, r"\Phi_{\mathrm{SI}}(\sigma_{\mathrm{S/mm}})"),
    ),
    latex_macro="BioemEqDimensionalUnits",
    lean_theorems=(
        """theorem conductivity_unit_roundtrip (sigma_sm : ℝ) :
    (dimensional_eeg_units sigma_sm (dimensional_eeg_units sigma_sm 1).sm_to_smm).smm_to_sm = sigma_sm := by
  dsimp [dimensional_eeg_units]
  ring""",
        """theorem eeg_potential_unit_invariant (sigma_sm : ℝ) (hSig : sigma_sm ≠ 0) :
    (dimensional_eeg_units sigma_sm (dimensional_eeg_units sigma_sm 1).sm_to_smm).eeg_scale_smm =
    (dimensional_eeg_units sigma_sm 1).eeg_scale_sm := by
  dsimp [dimensional_eeg_units]
  field_simp [hSig]
  norm_num""",
    ),
)


# ---------------------------------------------------------------------------
# 6. Centered Owen/Jansen Sobol Estimators & Evoked 1/nave Variance Law (BT-C3, W-C1)
# ---------------------------------------------------------------------------
SOBOL_OWEN_S1 = (f_b - f_b_bar) * (f_abi - f_a)
SOBOL_JANSEN_ST = (f_a - f_abi) ** 2 / sp.Integer(2)
EVOKED_VAR = var_trial / nave

SPEC_UQ_LAWS = KernelSpec(
    id="uq_sobol_and_evoked_laws",
    title="Shift-Invariant Owen/Jansen Sobol Estimators & Evoked 1/N_ave Covariance Scaling",
    doc=(
        "Locks shift-invariant Owen (2013) first-order Sobol numerator, Jansen (1999) "
        "total-effect term, and trial-averaged evoked noise variance scaling 1/N_ave "
        "(fixes BT-C3 and W-C1)."
    ),
    params=(f_a, f_b, f_b_bar, f_abi, var_trial, nave),
    preconditions=(
        Precondition("hVar", var_trial, ">", sp.Integer(0)),
        Precondition("hNave", nave, ">=", sp.Integer(1)),
    ),
    fields=(
        FieldSpec("owen_first_term", SOBOL_OWEN_S1, r"S_1^{\mathrm{Owen}}"),
        FieldSpec("jansen_total_term", SOBOL_JANSEN_ST, r"S_T^{\mathrm{Jansen}}"),
        FieldSpec("evoked_var", EVOKED_VAR, r"\sigma_{\mathrm{evoked}}^2"),
    ),
    latex_macro="BioemEqUqLaws",
    lean_theorems=(
        """theorem sobol_owen_s1_shift_invariant (f_a f_b f_b_bar f_abi var_trial nave c : ℝ) :
    (uq_sobol_and_evoked_laws (f_a + c) (f_b + c) (f_b_bar + c) (f_abi + c) var_trial nave).owen_first_term =
    (uq_sobol_and_evoked_laws f_a f_b f_b_bar f_abi var_trial nave).owen_first_term := by
  dsimp [uq_sobol_and_evoked_laws]
  ring""",
        """theorem sobol_jansen_st_shift_invariant (f_a f_b f_b_bar f_abi var_trial nave c : ℝ) :
    (uq_sobol_and_evoked_laws (f_a + c) (f_b + c) (f_b_bar + c) (f_abi + c) var_trial nave).jansen_total_term =
    (uq_sobol_and_evoked_laws f_a f_b f_b_bar f_abi var_trial nave).jansen_total_term := by
  dsimp [uq_sobol_and_evoked_laws]
  ring""",
        """theorem sobol_jansen_st_nonneg (f_a f_b f_b_bar f_abi var_trial nave : ℝ) :
    0 ≤ (uq_sobol_and_evoked_laws f_a f_b f_b_bar f_abi var_trial nave).jansen_total_term := by
  dsimp [uq_sobol_and_evoked_laws]
  positivity""",
        """theorem evoked_var_le_single_trial (f_a f_b f_b_bar f_abi var_trial nave : ℝ)
    (hVar : 0 < var_trial) (hNave : 1 ≤ nave) :
    (uq_sobol_and_evoked_laws f_a f_b f_b_bar f_abi var_trial nave).evoked_var ≤ var_trial := by
  dsimp [uq_sobol_and_evoked_laws]
  have hPos : 0 < nave := by linarith
  rw [div_le_iff₀ hPos]
  nlinarith""",
    ),
)


ALL_SPECS: tuple[KernelSpec, ...] = (
    SPEC_CEM_TRIANGLE,
    SPEC_ANISO_LSUB,
    SPEC_MEG_GAUSS_CURL,
    SPEC_RC_COMPLIANCE,
    SPEC_DIMENSIONAL_UNITS,
    SPEC_UQ_LAWS,
)
