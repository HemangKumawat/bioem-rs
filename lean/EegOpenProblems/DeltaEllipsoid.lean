import Mathlib

/-!
# Variable-Projection & Delta-Method Calibrated Confidence Ellipsoids (`bioem.uq`)

Problem `calibration-uncertainty` and package `bioem.uq` (IBB, University of Münster).

In single-dipole EEG/MEG localization with an independently calibrated scalar conductivity
parameter (variance `v ≥ 0`), `bioem.uq.confidence_regions`:
1. Projects the whitened position Jacobian `J_p ∈ ℝ^{n × 3}` orthogonally out of the moment
   subspace spanned by orthonormal `U ∈ ℝ^{n × k}` (`1 ≤ k ≤ 3`, supporting rank-deficient
   radial spherical MEG moments): `J_⊥ = (I - U Uᵀ) J_p`.
2. Forms the plug-in covariance `C_plug = (J_⊥ᵀ J_⊥)⁻¹` and sensitivity `s = -C_plug J_⊥ᵀ j_κ`.
3. Inflates the covariance via the rank-1 delta rule `C_δ = C_plug + v (s sᵀ)`.

Machine-checked here (zero `sorry`):
* `varproj_orthogonal_complement` — `Uᵀ J_⊥ = 0` and `J_⊥ᵀ J_⊥ = J_pᵀ (I - U Uᵀ) J_p`.
* `varproj_info_le_known_moment` — profiling out the dipole moment never inflates position
  Fisher information (`J_⊥ᵀ J_⊥ ≤ J_pᵀ J_p` in the Loewner order).
* `delta_cov_posDef_of_posDef` — for SPD `C_plug` and `v ≥ 0`, `C_δ = C_plug + v (s sᵀ)` is
  symmetric positive definite (`PosDef`).
* `delta_cov_loewner_ge_plugin` — `C_plug ≤ C_δ` in the Loewner order, with strict increase along
  every direction `u` having `u ⬝ᵥ s ≠ 0` when `v > 0`.
* `delta_sherman_morrison_inv` — exact Sherman–Morrison inverse of `C_δ`:
  `C_δ⁻¹ = C_plug⁻¹ - (v / (1 + v sᵀ C_plug⁻¹ s)) (C_plug⁻¹ s)(C_plug⁻¹ s)ᵀ`.
* `delta_mahalanobis_le_plugin` — the calibrated Mahalanobis squared distance is everywhere
  bounded above by the plug-in distance: `d_δ²(x) ≤ d_plug²(x)`.
* `plugin_ellipsoid_subset_delta` — geometric set inclusion: for any χ² cutoff `c`,
  every point in the plug-in ellipsoid lies inside the delta-calibrated ellipsoid (`E_plug ⊆ E_δ`).

Not checked: finite-sample nonlinearity of the dipole forward map `L(p)` away from the fit.
-/

open Matrix
open scoped MatrixOrder

namespace EegOpenProblems.DeltaEllipsoid

variable {n k p : Type*} [Fintype n] [Fintype k] [Fintype p]
  [DecidableEq n] [DecidableEq k] [DecidableEq p]

/-- Rank-1 outer product `s sᵀ` as a matrix `vecMulVec s s`. -/
def rankOne (s : p → ℝ) : Matrix p p ℝ := Matrix.vecMulVec s s

omit [Fintype p] [DecidableEq p] in
lemma rankOne_transpose (s : p → ℝ) : (rankOne s)ᵀ = rankOne s := by
  ext i j
  simp [rankOne, Matrix.vecMulVec_apply, mul_comm]

omit [DecidableEq p] in
lemma rankOne_mulVec (s u : p → ℝ) : rankOne s *ᵥ u = (s ⬝ᵥ u) • s := by
  ext i
  simp only [rankOne, Matrix.mulVec, dotProduct, Matrix.vecMulVec_apply, Pi.smul_apply,
    smul_eq_mul, mul_assoc]
  rw [← Finset.mul_sum, mul_comm]

omit [DecidableEq p] in
lemma rankOne_qf (s u : p → ℝ) : u ⬝ᵥ (rankOne s *ᵥ u) = (s ⬝ᵥ u) ^ 2 := by
  rw [rankOne_mulVec, dotProduct_smul, smul_eq_mul, dotProduct_comm u s, sq]

omit [Fintype p] [DecidableEq p] in
lemma rankOne_posSemidef [Finite p] (s : p → ℝ) : (rankOne s).PosSemidef := by
  have : Fintype p := Fintype.ofFinite p
  rw [Matrix.posSemidef_iff_dotProduct_mulVec]
  refine ⟨?_, ?_⟩
  · simpa [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] using
      rankOne_transpose s
  · intro x
    simp only [star_trivial]
    rw [rankOne_qf]
    exact sq_nonneg (s ⬝ᵥ x)

omit [Fintype p] [DecidableEq p] in
/-- Variable-projection position Jacobian `J_⊥ = (I - U Uᵀ) J_p` is strictly orthogonal to `U`,
and its Gram matrix equals `J_pᵀ (I - U Uᵀ) J_p`. -/
theorem varproj_orthogonal_complement (U : Matrix n k ℝ) (hU : Uᵀ * U = 1)
    (Jp : Matrix n p ℝ) :
    let Jperp := ((1 : Matrix n n ℝ) - U * Uᵀ) * Jp
    Uᵀ * Jperp = 0 ∧ Jperpᵀ * Jperp = Jpᵀ * ((1 : Matrix n n ℝ) - U * Uᵀ) * Jp := by
  intro Jperp
  have hProj : ((1 : Matrix n n ℝ) - U * Uᵀ)ᵀ = (1 : Matrix n n ℝ) - U * Uᵀ := by
    simp only [transpose_sub, transpose_one, transpose_mul, transpose_transpose]
  have hIdem : ((1 : Matrix n n ℝ) - U * Uᵀ) * ((1 : Matrix n n ℝ) - U * Uᵀ) =
      (1 : Matrix n n ℝ) - U * Uᵀ := by
    have hUU : (U * Uᵀ) * (U * Uᵀ) = U * Uᵀ := by
      calc
        (U * Uᵀ) * (U * Uᵀ) = U * (Uᵀ * U) * Uᵀ := by simp only [Matrix.mul_assoc]
        _ = U * Uᵀ := by rw [hU, Matrix.mul_one]
    simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one, hUU]
    abel
  constructor
  · calc
      Uᵀ * (((1 : Matrix n n ℝ) - U * Uᵀ) * Jp)
        = (Uᵀ * ((1 : Matrix n n ℝ) - U * Uᵀ)) * Jp := (Matrix.mul_assoc _ _ _).symm
      _ = (Uᵀ - (Uᵀ * U) * Uᵀ) * Jp := by
          rw [Matrix.mul_sub, Matrix.mul_one, ← Matrix.mul_assoc]
      _ = 0 := by rw [hU, Matrix.one_mul, sub_self, Matrix.zero_mul]
  · calc
      Jperpᵀ * Jperp
        = Jpᵀ * (((1 : Matrix n n ℝ) - U * Uᵀ)ᵀ * ((1 : Matrix n n ℝ) - U * Uᵀ)) * Jp := by
          simp only [Jperp, transpose_mul, Matrix.mul_assoc]
      _ = Jpᵀ * ((1 : Matrix n n ℝ) - U * Uᵀ) * Jp := by
          rw [hProj, hIdem]

omit [Fintype p] [DecidableEq p] in
/-- Variable projection out of the moment subspace never increases position Fisher information:
`J_⊥ᵀ J_⊥ ≤ J_pᵀ J_p` in the Loewner order. -/
theorem varproj_info_le_known_moment [Finite p] (U : Matrix n k ℝ) (hU : Uᵀ * U = 1)
    (Jp : Matrix n p ℝ) :
    let Jperp := ((1 : Matrix n n ℝ) - U * Uᵀ) * Jp
    Jperpᵀ * Jperp ≤ Jpᵀ * Jp := by
  intro Jperp
  have hGram := (varproj_orthogonal_complement U hU Jp).2
  rw [Matrix.le_iff, hGram]
  have hdiff : Jpᵀ * Jp - Jpᵀ * ((1 : Matrix n n ℝ) - U * Uᵀ) * Jp =
      (Uᵀ * Jp)ᴴ * (Uᵀ * Jp) := by
    simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one,
      Matrix.conjTranspose_eq_transpose_of_trivial, transpose_mul, transpose_transpose,
      Matrix.mul_assoc]
    abel
  rw [hdiff]
  exact Matrix.posSemidef_conjTranspose_mul_self (Uᵀ * Jp)

/-- Delta-method inflated covariance `C_δ = C_plug + v • (s sᵀ)`. -/
def deltaCov (Cplug : Matrix p p ℝ) (v : ℝ) (s : p → ℝ) : Matrix p p ℝ :=
  Cplug + v • rankOne s

omit [Fintype n] [Fintype k] [Fintype p] [DecidableEq n] [DecidableEq k] [DecidableEq p] in
/-- For any SPD plug-in covariance `C_plug` and nonnegative calibration variance `v ≥ 0`,
the delta-inflated covariance `C_δ = C_plug + v (s sᵀ)` is strictly positive definite (`PosDef`). -/
theorem delta_cov_posDef_of_posDef [Finite p] {Cplug : Matrix p p ℝ} (hC : Cplug.PosDef)
    {v : ℝ} (hv : 0 ≤ v) (s : p → ℝ) :
    (deltaCov Cplug v s).PosDef := by
  have : Fintype p := Fintype.ofFinite p
  unfold deltaCov
  exact hC.add_posSemidef ((rankOne_posSemidef s).smul hv)

omit [Fintype n] [Fintype k] [DecidableEq n] [DecidableEq k] [DecidableEq p] in
/-- Loewner dominance of the delta-inflated covariance over the plug-in covariance, with strict
increase in variance along every direction `u` with `s ⬝ᵥ u ≠ 0` whenever `v > 0`. -/
theorem delta_cov_loewner_ge_plugin (Cplug : Matrix p p ℝ) {v : ℝ} (hv : 0 ≤ v) (s : p → ℝ) :
    Cplug ≤ deltaCov Cplug v s ∧
      (0 < v → ∀ u : p → ℝ, s ⬝ᵥ u ≠ 0 →
        u ⬝ᵥ (Cplug *ᵥ u) < u ⬝ᵥ (deltaCov Cplug v s *ᵥ u)) := by
  classical
  constructor
  · rw [Matrix.le_iff]
    simp only [deltaCov, add_sub_cancel_left]
    exact (rankOne_posSemidef s).smul hv
  · intro hvpos u hus
    simp only [deltaCov, Matrix.add_mulVec, Matrix.smul_mulVec, dotProduct_add, dotProduct_smul,
      smul_eq_mul, rankOne_qf]
    have hsq : 0 < (s ⬝ᵥ u) ^ 2 := sq_pos_of_ne_zero hus
    nlinarith

omit [Fintype n] [Fintype k] [DecidableEq n] [DecidableEq k] in
/-- Exact Sherman–Morrison inverse of the delta-calibrated covariance:
`(C_plug + v s sᵀ)⁻¹ = C_plug⁻¹ - (v / (1 + v sᵀ C_plug⁻¹ s)) (C_plug⁻¹ s)(C_plug⁻¹ s)ᵀ`. -/
theorem delta_sherman_morrison_inv {Cplug : Matrix p p ℝ} (hC : Cplug.PosDef)
    {v : ℝ} (hv : 0 ≤ v) (s : p → ℝ) :
    let w := Cplug⁻¹ *ᵥ s
    let denom := 1 + v * (s ⬝ᵥ w)
    0 < denom ∧
      (deltaCov Cplug v s)⁻¹ = Cplug⁻¹ - (v / denom) • rankOne w := by
  intro w denom
  have hInvPd : Cplug⁻¹.PosDef := hC.inv
  have hInvSym : (Cplug⁻¹)ᵀ = Cplug⁻¹ := by
    simpa [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] using
      hInvPd.isHermitian
  have hsw : 0 ≤ s ⬝ᵥ w := by
    simpa [w] using hInvPd.posSemidef.dotProduct_mulVec_nonneg s
  have hdenom : 0 < denom := by
    dsimp only [denom]
    nlinarith
  have hdenomNe : denom ≠ 0 := ne_of_gt hdenom
  set M : Matrix p p ℝ := Cplug⁻¹ - (v / denom) • rankOne w
  have hCunit : IsUnit Cplug.det := (Matrix.isUnit_iff_isUnit_det Cplug).mp hC.isUnit
  have hDeltaUnit : IsUnit (deltaCov Cplug v s).det :=
    (Matrix.isUnit_iff_isUnit_det (deltaCov Cplug v s)).mp
      (delta_cov_posDef_of_posDef hC hv s).isUnit
  have hSM : deltaCov Cplug v s * M = 1 := by
    have h1 : Cplug * Cplug⁻¹ = 1 := Matrix.mul_nonsing_inv Cplug hCunit
    have hCw : Cplug *ᵥ w = s := by
      dsimp only [w]
      rw [Matrix.mulVec_mulVec, h1, Matrix.one_mulVec]
    have h_rank_Cinv : rankOne s * Cplug⁻¹ = Matrix.vecMulVec s w := by
      ext i j
      simp only [rankOne, Matrix.mul_apply, Matrix.vecMulVec_apply, w, Matrix.mulVec, dotProduct]
      calc
        ∑ x, s i * s x * Cplug⁻¹ x j
          = s i * ∑ x, Cplug⁻¹ j x * s x := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl ?_
            intro x _
            have hEntry : Cplug⁻¹ x j = Cplug⁻¹ j x := by
              simpa [Matrix.transpose_apply] using congrFun (congrFun hInvSym j) x
            rw [hEntry]
            ring
        _ = s i * ∑ x, Cplug⁻¹ j x * s x := rfl
    have h_C_rankw : Cplug * rankOne w = Matrix.vecMulVec s w := by
      ext i j
      simp only [rankOne, Matrix.mul_apply, Matrix.vecMulVec_apply]
      have hi : ∑ x, Cplug i x * w x = s i := by
        simpa [Matrix.mulVec, dotProduct] using congrFun hCw i
      calc
        ∑ x, Cplug i x * (w x * w j)
          = (∑ x, Cplug i x * w x) * w j := by
            rw [Finset.sum_mul]
            refine Finset.sum_congr rfl ?_
            intro x _
            ring
        _ = s i * w j := by rw [hi]
    have h_ranks_rankw : rankOne s * rankOne w = (s ⬝ᵥ w) • Matrix.vecMulVec s w := by
      ext i j
      simp only [rankOne, Matrix.mul_apply, Matrix.smul_apply, smul_eq_mul,
        Matrix.vecMulVec_apply, dotProduct]
      calc
        ∑ x, s i * s x * (w x * w j)
          = (∑ x, s x * w x) * (s i * w j) := by
            rw [Finset.sum_mul]
            refine Finset.sum_congr rfl ?_
            intro x _
            ring
        _ = (∑ x, s x * w x) * (s i * w j) := rfl
    dsimp only [deltaCov, M]
    rw [Matrix.add_mul, Matrix.mul_sub, Matrix.mul_sub, Matrix.mul_smul, Matrix.smul_mul,
      Matrix.smul_mul, Matrix.mul_smul, smul_smul, h1, h_C_rankw, h_rank_Cinv, h_ranks_rankw,
      smul_smul]
    have hcoeff : v - (v / denom + v * (v / denom) * (s ⬝ᵥ w)) = 0 := by
      dsimp only [denom]
      field_simp [hdenomNe]
      ring
    ext i j
    simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
    have hEq := congrArg (· * (Matrix.vecMulVec s w i j)) hcoeff
    linarith
  refine ⟨hdenom, ?_⟩
  calc
    (deltaCov Cplug v s)⁻¹ = (deltaCov Cplug v s)⁻¹ * 1 := (Matrix.mul_one _).symm
    _ = (deltaCov Cplug v s)⁻¹ * (deltaCov Cplug v s * M) := by rw [hSM]
    _ = ((deltaCov Cplug v s)⁻¹ * deltaCov Cplug v s) * M := (Matrix.mul_assoc _ _ _).symm
    _ = M := by rw [Matrix.nonsing_inv_mul _ hDeltaUnit, Matrix.one_mul]

omit [Fintype n] [Fintype k] [DecidableEq n] [DecidableEq k] in
/-- Calibrated Mahalanobis squared distance is everywhere bounded above by the uncalibrated
plug-in distance: `(x - p̂)ᵀ C_δ⁻¹ (x - p̂) ≤ (x - p̂)ᵀ C_plug⁻¹ (x - p̂)`. -/
theorem delta_mahalanobis_le_plugin {Cplug : Matrix p p ℝ} (hC : Cplug.PosDef)
    {v : ℝ} (hv : 0 ≤ v) (s dx : p → ℝ) :
    dx ⬝ᵥ ((deltaCov Cplug v s)⁻¹ *ᵥ dx) ≤ dx ⬝ᵥ (Cplug⁻¹ *ᵥ dx) := by
  obtain ⟨hdenom, hinv⟩ := delta_sherman_morrison_inv hC hv s
  rw [hinv, Matrix.sub_mulVec, Matrix.smul_mulVec, dotProduct_sub, dotProduct_smul, smul_eq_mul,
    rankOne_qf]
  have hnonneg : 0 ≤ v / (1 + v * (s ⬝ᵥ (Cplug⁻¹ *ᵥ s))) * ((Cplug⁻¹ *ᵥ s) ⬝ᵥ dx) ^ 2 :=
    mul_nonneg (div_nonneg hv (le_of_lt hdenom)) (sq_nonneg _)
  linarith

omit [Fintype n] [Fintype k] [DecidableEq n] [DecidableEq k] in
/-- Geometric ellipsoid inclusion (`E_plug ⊆ E_δ`): for any χ² threshold `c`, every candidate
location contained in the noise-only plug-in ellipsoid lies inside the calibrated
delta-method ellipsoid. -/
theorem plugin_ellipsoid_subset_delta {Cplug : Matrix p p ℝ} (hC : Cplug.PosDef)
    {v : ℝ} (hv : 0 ≤ v) (s center x : p → ℝ) (c : ℝ)
    (hInPlug : (x - center) ⬝ᵥ (Cplug⁻¹ *ᵥ (x - center)) ≤ c) :
    (x - center) ⬝ᵥ ((deltaCov Cplug v s)⁻¹ *ᵥ (x - center)) ≤ c :=
  le_trans (delta_mahalanobis_le_plugin hC hv s (x - center)) hInPlug

end EegOpenProblems.DeltaEllipsoid
