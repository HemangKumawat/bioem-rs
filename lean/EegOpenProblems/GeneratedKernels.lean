import Mathlib.Tactic

set_option linter.style.longLine false

/-!
# Auto-Generated BioEM-RS Algebraic Kernels & Machine-Checked Laws

AUTO-GENERATED FROM `specs/bioem_kernels.py` (SHA-256: `811ad88941160f509bf123bc1f0b77d6f04a4aba610f8858be6ad1791d044616`).
DO NOT EDIT BY HAND — run `python3 scripts/compile_bioem_spec.py --write`.

Lanyon-style single-source compilation: the exact same SymPy AST emits:
1. This Lean 4 + Mathlib module (`GeneratedKernels.lean`),
2. Pure Rust kernels (`workbench/crates/duneuro-amgx/src/generated_kernels.rs`),
3. Python laws (`src/wolters_lab/duneuro_gpu/generated_laws.py`), and
4. Thesis LaTeX equations (`thesis/generated_equations.tex`).
-/

namespace EegOpenProblems.GeneratedKernels

/-! ## Consistent P1 Triangle-Mass Robin CEM Surface Element -/

structure CemTriangleMassOut where
  diag_v : ℝ
  off_v : ℝ
  coup_v : ℝ
  edof_v : ℝ
  energy : ℝ

noncomputable def cem_triangle_mass (area : ℝ) (z_ohm : ℝ) (u0 : ℝ) (u1 : ℝ) (u2 : ℝ) (u_e : ℝ) : CemTriangleMassOut :=
  {
    diag_v := (area / ((6 : ℝ) * z_ohm))
    off_v := (area / ((12 : ℝ) * z_ohm))
    coup_v := (-(area / ((3 : ℝ) * z_ohm)))
    edof_v := (area / z_ohm)
    energy := (((area * (u_e ^ 2)) / z_ohm) + ((area * ((u0 ^ 2) + (u1 ^ 2) + (u2 ^ 2))) / ((6 : ℝ) * z_ohm)) + ((area * ((u0 * u1) + (u0 * u2) + (u1 * u2))) / ((6 : ℝ) * z_ohm)) + (-(((2 : ℝ) * area * u_e * (u0 + u1 + u2)) / ((3 : ℝ) * z_ohm))))
  }

theorem cem_triangle_mass_nodal_row_sum_zero (area z_ohm u0 u1 u2 u_e : ℝ) (hZ : z_ohm > 0) :
    let r := cem_triangle_mass area z_ohm u0 u1 u2 u_e
    r.diag_v + r.off_v + r.off_v + r.coup_v = 0 := by
  dsimp [cem_triangle_mass]
  have hZne : z_ohm ≠ 0 := ne_of_gt hZ
  field_simp [hZne]
  ring

theorem cem_triangle_mass_edof_row_sum_zero (area z_ohm u0 u1 u2 u_e : ℝ) (hZ : z_ohm > 0) :
    let r := cem_triangle_mass area z_ohm u0 u1 u2 u_e
    r.coup_v + r.coup_v + r.coup_v + r.edof_v = 0 := by
  dsimp [cem_triangle_mass]
  have hZne : z_ohm ≠ 0 := ne_of_gt hZ
  field_simp [hZne]
  ring

theorem cem_triangle_mass_energy_sos (area z_ohm u0 u1 u2 u_e : ℝ) (hZ : z_ohm > 0) :
    (cem_triangle_mass area z_ohm u0 u1 u2 u_e).energy =
      (area / (12 * z_ohm)) *
        ((u0 - u_e) ^ 2 + (u1 - u_e) ^ 2 + (u2 - u_e) ^ 2 + ((u0 - u_e) + (u1 - u_e) + (u2 - u_e)) ^ 2) := by
  dsimp [cem_triangle_mass]
  have hZne : z_ohm ≠ 0 := ne_of_gt hZ
  field_simp [hZne]
  ring

theorem cem_triangle_mass_energy_nonneg (area z_ohm u0 u1 u2 u_e : ℝ) (hA : area > 0) (hZ : z_ohm > 0) :
    0 ≤ (cem_triangle_mass area z_ohm u0 u1 u2 u_e).energy := by
  rw [cem_triangle_mass_energy_sos area z_ohm u0 u1 u2 u_e hZ]
  have hAZ : 0 ≤ area / (12 * z_ohm) := by positivity
  have hsq : 0 ≤ (u0 - u_e) ^ 2 + (u1 - u_e) ^ 2 + (u2 - u_e) ^ 2 + ((u0 - u_e) + (u1 - u_e) + (u2 - u_e)) ^ 2 := by
    positivity
  exact mul_nonneg hAZ hsq

theorem cem_triangle_mass_energy_zero_iff (area z_ohm u0 u1 u2 u_e : ℝ) (hA : area > 0) (hZ : z_ohm > 0) :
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
    ring

/-! ## Anisotropic 3x3 SPD Local Subtraction Transition RHS (Höltershinken 2025 Lemma 1) -/

structure AnisoLsubTransitionNodeOut where
  sg_x : ℝ
  sg_y : ℝ
  sg_z : ℝ
  rhs_k : ℝ

noncomputable def aniso_lsub_transition_node (txx : ℝ) (txy : ℝ) (txz : ℝ) (tyy : ℝ) (tyz : ℝ) (tzz : ℝ) (gx : ℝ) (gy : ℝ) (gz : ℝ) (fx : ℝ) (fy : ℝ) (fz : ℝ) (inv_4pi_sig : ℝ) : AnisoLsubTransitionNodeOut :=
  {
    sg_x := ((gx * txx) + (gy * txy) + (gz * txz))
    sg_y := ((gx * txy) + (gy * tyy) + (gz * tyz))
    sg_z := ((gx * txz) + (gy * tyz) + (gz * tzz))
    rhs_k := (-(inv_4pi_sig * ((fx * ((gx * txx) + (gy * txy) + (gz * txz))) + (fy * ((gx * txy) + (gy * tyy) + (gz * tyz))) + (fz * ((gx * txz) + (gy * tyz) + (gz * tzz))))))
  }

theorem aniso_lsub_reduces_to_isotropic (s gx gy gz fx fy fz inv4 : ℝ) :
    (aniso_lsub_transition_node s 0 0 s 0 s gx gy gz fx fy fz inv4).rhs_k =
      -inv4 * s * (gx * fx + gy * fy + gz * fz) := by
  dsimp [aniso_lsub_transition_node]
  ring

theorem aniso_lsub_symmetry_adjoint (txx txy txz tyy tyz tzz ux uy uz vx vy vz inv4 : ℝ) :
    (aniso_lsub_transition_node txx txy txz tyy tyz tzz ux uy uz vx vy vz inv4).rhs_k =
    (aniso_lsub_transition_node txx txy txz tyy tyz tzz vx vy vz ux uy uz inv4).rhs_k := by
  dsimp [aniso_lsub_transition_node]
  ring

theorem aniso_lsub_charge_neutral (txx txy txz tyy tyz tzz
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
  ring

/-! ## Exact Isotropic MEG Local Subtraction Gauss-Curl Surface Integrand -/

structure MegGaussCurlFaceFluxOut where
  jx : ℝ
  jy : ℝ
  jz : ℝ

noncomputable def meg_gauss_curl_face_flux (sig_k : ℝ) (sig_inf : ℝ) (chi : ℝ) (u_inf : ℝ) (etax : ℝ) (etay : ℝ) (etaz : ℝ) (kx : ℝ) (ky : ℝ) (kz : ℝ) : MegGaussCurlFaceFluxOut :=
  {
    jx := (chi * u_inf * (sig_k + (-sig_inf)) * ((etay * kz) + (-(etaz * ky))))
    jy := (chi * u_inf * (sig_k + (-sig_inf)) * ((etaz * kx) + (-(etax * kz))))
    jz := (chi * u_inf * (sig_k + (-sig_inf)) * ((etax * ky) + (-(etay * kx))))
  }

theorem meg_gauss_curl_antisymmetric_normal (sig_k sig_inf chi u_inf etax etay etaz kx ky kz : ℝ) :
    let f1 := meg_gauss_curl_face_flux sig_k sig_inf chi u_inf etax etay etaz kx ky kz
    let f2 := meg_gauss_curl_face_flux sig_k sig_inf chi u_inf (-etax) (-etay) (-etaz) kx ky kz
    f1.jx + f2.jx = 0 ∧ f1.jy + f2.jy = 0 ∧ f1.jz + f2.jz = 0 := by
  dsimp [meg_gauss_curl_face_flux]
  refine ⟨by ring, by ring, by ring⟩

theorem meg_gauss_curl_orthog_normal (sig_k sig_inf chi u_inf etax etay etaz kx ky kz : ℝ) :
    let f := meg_gauss_curl_face_flux sig_k sig_inf chi u_inf etax etay etaz kx ky kz
    f.jx * etax + f.jy * etay + f.jz * etaz = 0 := by
  dsimp [meg_gauss_curl_face_flux]
  ring

theorem meg_gauss_curl_homog_deg_zero (alpha sig_k sig_inf chi u_num etax etay etaz kx ky kz : ℝ)
    (hAlpha : alpha ≠ 0) (hSig : sig_inf ≠ 0) :
    meg_gauss_curl_face_flux (alpha * sig_k) (alpha * sig_inf) chi (u_num / (alpha * sig_inf)) etax etay etaz kx ky kz =
    meg_gauss_curl_face_flux sig_k sig_inf chi (u_num / sig_inf) etax etay etaz kx ky kz := by
  dsimp [meg_gauss_curl_face_flux]
  congr 1 <;> field_simp [hAlpha, hSig]

/-! ## Parallel-RC Capacitive CEM Impedance & Gauge-Invariant Pairwise Compliance -/

structure CapacitiveRcComplianceOut where
  z_abs_sq : ℝ
  v_pair_sq : ℝ

noncomputable def capacitive_rc_compliance (z_ohm : ℝ) (omega : ℝ) (tau : ℝ) (u_a : ℝ) (u_b : ℝ) : CapacitiveRcComplianceOut :=
  {
    z_abs_sq := ((z_ohm ^ 2) / ((1 : ℝ) + ((omega ^ 2) * (tau ^ 2))))
    v_pair_sq := ((u_a + (-u_b)) ^ 2)
  }

theorem rc_impedance_sq_le_dc (z_ohm omega tau u_a u_b : ℝ) :
    (capacitive_rc_compliance z_ohm omega tau u_a u_b).z_abs_sq ≤ z_ohm ^ 2 := by
  dsimp [capacitive_rc_compliance]
  have hsq : 0 ≤ omega ^ 2 * tau ^ 2 := by positivity
  have hpos : 0 < 1 + omega ^ 2 * tau ^ 2 := by linarith
  rw [div_le_iff₀ hpos]
  nlinarith [sq_nonneg z_ohm, hsq]

theorem pairwise_compliance_shift_invariant (z_ohm omega tau u_a u_b c : ℝ) :
    (capacitive_rc_compliance z_ohm omega tau (u_a + c) (u_b + c)).v_pair_sq =
    (capacitive_rc_compliance z_ohm omega tau u_a u_b).v_pair_sq := by
  dsimp [capacitive_rc_compliance]
  ring

/-! ## Conductivity S/m <-> S/mm Conversion & Physical EEG SI Invariance -/

structure DimensionalEegUnitsOut where
  sm_to_smm : ℝ
  smm_to_sm : ℝ
  eeg_scale_sm : ℝ
  eeg_scale_smm : ℝ

noncomputable def dimensional_eeg_units (sigma_sm : ℝ) (sigma_smm : ℝ) : DimensionalEegUnitsOut :=
  {
    sm_to_smm := (sigma_sm / (1000 : ℝ))
    smm_to_sm := ((1000 : ℝ) * sigma_smm)
    eeg_scale_sm := ((1000000 : ℝ) / sigma_sm)
    eeg_scale_smm := ((1000 : ℝ) / sigma_smm)
  }

theorem conductivity_unit_roundtrip (sigma_sm : ℝ) :
    (dimensional_eeg_units sigma_sm (dimensional_eeg_units sigma_sm 1).sm_to_smm).smm_to_sm = sigma_sm := by
  dsimp [dimensional_eeg_units]
  ring

theorem eeg_potential_unit_invariant (sigma_sm : ℝ) (hSig : sigma_sm ≠ 0) :
    (dimensional_eeg_units sigma_sm (dimensional_eeg_units sigma_sm 1).sm_to_smm).eeg_scale_smm =
    (dimensional_eeg_units sigma_sm 1).eeg_scale_sm := by
  dsimp [dimensional_eeg_units]
  field_simp [hSig]
  norm_num

/-! ## Shift-Invariant Owen/Jansen Sobol Estimators & Evoked 1/N_ave Covariance Scaling -/

structure UqSobolAndEvokedLawsOut where
  owen_first_term : ℝ
  jansen_total_term : ℝ
  evoked_var : ℝ

noncomputable def uq_sobol_and_evoked_laws (f_a : ℝ) (f_b : ℝ) (f_b_bar : ℝ) (f_abi : ℝ) (var_trial : ℝ) (nave : ℝ) : UqSobolAndEvokedLawsOut :=
  {
    owen_first_term := ((f_abi + (-f_a)) * (f_b + (-f_b_bar)))
    jansen_total_term := (((f_a + (-f_abi)) ^ 2) / (2 : ℝ))
    evoked_var := (var_trial / nave)
  }

theorem sobol_owen_s1_shift_invariant (f_a f_b f_b_bar f_abi var_trial nave c : ℝ) :
    (uq_sobol_and_evoked_laws (f_a + c) (f_b + c) (f_b_bar + c) (f_abi + c) var_trial nave).owen_first_term =
    (uq_sobol_and_evoked_laws f_a f_b f_b_bar f_abi var_trial nave).owen_first_term := by
  dsimp [uq_sobol_and_evoked_laws]
  ring

theorem sobol_jansen_st_shift_invariant (f_a f_b f_b_bar f_abi var_trial nave c : ℝ) :
    (uq_sobol_and_evoked_laws (f_a + c) (f_b + c) (f_b_bar + c) (f_abi + c) var_trial nave).jansen_total_term =
    (uq_sobol_and_evoked_laws f_a f_b f_b_bar f_abi var_trial nave).jansen_total_term := by
  dsimp [uq_sobol_and_evoked_laws]
  ring

theorem sobol_jansen_st_nonneg (f_a f_b f_b_bar f_abi var_trial nave : ℝ) :
    0 ≤ (uq_sobol_and_evoked_laws f_a f_b f_b_bar f_abi var_trial nave).jansen_total_term := by
  dsimp [uq_sobol_and_evoked_laws]
  positivity

theorem evoked_var_le_single_trial (f_a f_b f_b_bar f_abi var_trial nave : ℝ)
    (hVar : 0 < var_trial) (hNave : 1 ≤ nave) :
    (uq_sobol_and_evoked_laws f_a f_b f_b_bar f_abi var_trial nave).evoked_var ≤ var_trial := by
  dsimp [uq_sobol_and_evoked_laws]
  have hPos : 0 < nave := by linarith
  rw [div_le_iff₀ hPos]
  nlinarith

end EegOpenProblems.GeneratedKernels
