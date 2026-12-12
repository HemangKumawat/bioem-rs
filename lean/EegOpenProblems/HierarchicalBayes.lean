import Mathlib

/-!
# Hierarchical Bayesian Source Imaging: IAS, RAMUS, and SHAL1R

Problems `depth-bias`, `hierarchical-priors`, and `multi-source` (Tampere University —
Zeffiro Interface / Calvetti, Somersalo, Lucka, Rezaei, Lahtinen & Pursiainen).

Establishes the load-bearing mathematical guarantees of the `bioem-hb` Rust crate:
1. **Well-posedness & exact Woodbury sensor-space duality** (`O(m³)` instead of `O(n³)`):
   For any noise variance `σ² > 0` and strictly positive source variance weights `θ_j > 0`,
   both the `n × n` source precision matrix `σ⁻² Lᵀ L + diag(θ)⁻¹` and the `m × m` sensor Gram
   matrix `S(θ) = L diag(θ) Lᵀ + σ² I` are strictly positive definite, and the fast `m × m`
   dual solution `x* = diag(θ) Lᵀ S(θ)⁻¹ y` solves the full `n × n` MAP normal equations exactly.
2. **Global quadratic optimality of the IAS `x`-step**:
   Holding `θ > 0` fixed, `x*` uniquely minimizes the MAP energy
   `J_x(x, θ) = (1 / (2 σ²)) ‖L x - y‖² + (1 / 2) ∑_j x_j² / θ_j`.
3. **Closed-form positivity & exact global optimality of Gamma and Inverse-Gamma `θ`-steps**:
   * **Inverse-Gamma hyperprior** (sparse / focal IAS & RAMUS):
     `θ* = (θ₀ + a) / c` with `a ≥ 0, θ₀ > 0, c > 0` is strictly positive and globally minimizes
     `g(θ) = (θ₀ + a) / θ + c · log θ` on `(0, ∞)`.
   * **Gamma hyperprior** (convex IAS):
     `θ* = (θ₀ / 2) (η + √(η² + 4 a / θ₀))` with `a ≥ 0, θ₀ > 0, η > 0` is strictly positive,
     satisfies the exact stationarity equation `t² / θ₀ - η t = a`, and globally minimizes
     `f(θ) = a / θ + θ / θ₀ - η · log θ` on `(0, ∞)`.
4. **Monotonic Gibbs-energy descent of IAS**:
   Every alternating `(x, θ)` sweep is non-increasing in total negative log-posterior
   energy for both Inverse-Gamma and Gamma hyperpriors.
5. **SHAL1R / standardized resolution normalization**:
   Normalizing by `1 / √d_j` for any `d_j > 0` yields unit standardized variance
   `(1 / √d_j)² d_j = 1`.
6. **RAMUS randomized multiresolution averaging (exact bias–variance identity)**:
   Averaging `M` randomized multiresolution estimates strictly lowers squared error whenever
   sub-grid estimates vary:
   `‖x̄ - x_true‖² = (1/M) ∑ ‖x_s - x_true‖² - (1/M) ∑ ‖x_s - x̄‖²`
   `≤ (1/M) ∑ ‖x_s - x_true‖²`.

Machine-checked here (zero `sorry`, standard Lean axioms only):
* `source_precision_posDef`
* `sensor_gram_posDef`
* `ias_woodbury_duality`
* `ias_x_step_global_min`
* `inv_gamma_update_pos`
* `inv_gamma_update_global_min`
* `gamma_update_pos`
* `gamma_update_stationary`
* `gamma_update_global_min`
* `ias_inv_gamma_monotone_descent`
* `ias_gamma_monotone_descent`
* `shal1r_unit_standardized_variance`
* `ramus_average_bias_variance`
* `ramus_average_le_mean_error`
* `active_set_gram_exact_split`
* `active_set_gram_posDef`
* `active_set_loewner_lower`
* `active_set_loewner_upper`
* `active_set_quad_form_error_bound`
* `depth_weighted_scale_pos`
* `champagne_update_pos`
* `champagne_aux_global_min`

Not checked: finite-sample floating-point rounding and non-convex local-minimum selection under
Inverse-Gamma hyperpriors.
-/

open Matrix BigOperators

noncomputable section

namespace EegOpenProblems.HierarchicalBayes

section MatrixDuality

/-- Diagonal source precision matrix `diag(θ⁻¹)`. -/
def diagInv {n : Type*} [DecidableEq n] (θ : n → ℝ) : Matrix n n ℝ :=
  Matrix.diagonal (fun j => (θ j)⁻¹)

/-- Sensor-space Gram matrix `S(θ) = L diag(θ) Lᵀ + σ² I`. -/
def sensorGram {m n : Type*} [Fintype n] [DecidableEq m] [DecidableEq n]
    (L : Matrix m n ℝ) (θ : n → ℝ) (σsq : ℝ) : Matrix m m ℝ :=
  L * Matrix.diagonal θ * Lᵀ + σsq • (1 : Matrix m m ℝ)

/-- Source-space normal matrix `A(θ) = σ⁻² Lᵀ L + diag(θ⁻¹)`. -/
def sourcePrecision {m n : Type*} [Fintype m] [DecidableEq n]
    (L : Matrix m n ℝ) (θ : n → ℝ) (σsq : ℝ) : Matrix n n ℝ :=
  σsq⁻¹ • (Lᵀ * L) + diagInv θ

/-- For `σ² > 0` and `θ_j > 0`, `A(θ) = σ⁻² Lᵀ L + diag(θ⁻¹)` is strictly positive definite. -/
theorem source_precision_posDef {m n : Type*} [Fintype m] [Finite n] [DecidableEq n]
    (L : Matrix m n ℝ) (θ : n → ℝ) {σsq : ℝ}
    (hσ : 0 < σsq) (hθ : ∀ j, 0 < θ j) :
    (sourcePrecision L θ σsq).PosDef := by
  have h1 : (σsq⁻¹ • (Lᵀ * L)).PosSemidef := by
    have hLL : (Lᵀ * L).PosSemidef := by
      simpa [conjTranspose_eq_transpose_of_trivial] using posSemidef_conjTranspose_mul_self L
    exact hLL.smul (inv_nonneg.mpr hσ.le)
  have h2 : (diagInv θ).PosDef := by
    unfold diagInv
    exact Matrix.posDef_diagonal_iff.mpr (fun j => inv_pos.mpr (hθ j))
  simpa [sourcePrecision, add_comm] using h2.add_posSemidef h1

/-- For `σ² > 0` and `θ_j > 0`, `S(θ) = L diag(θ) Lᵀ + σ² I` is strictly positive definite. -/
theorem sensor_gram_posDef {m n : Type*} [Finite m] [Fintype n] [DecidableEq m] [DecidableEq n]
    (L : Matrix m n ℝ) (θ : n → ℝ) {σsq : ℝ}
    (hσ : 0 < σsq) (hθ : ∀ j, 0 < θ j) :
    (sensorGram L θ σsq).PosDef := by
  have hD : (Matrix.diagonal θ).PosSemidef :=
    Matrix.posSemidef_diagonal_iff.mpr (fun j => (hθ j).le)
  have h1 : (L * Matrix.diagonal θ * Lᵀ).PosSemidef := by
    simpa [conjTranspose_eq_transpose_of_trivial, Matrix.mul_assoc] using
      hD.mul_mul_conjTranspose_same L
  have h2 : (σsq • (1 : Matrix m m ℝ)).PosDef := PosDef.one.smul hσ
  simpa [sensorGram, add_comm] using h2.add_posSemidef h1

variable {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]

/-- Exact Woodbury sensor-space duality: the `m × m` dual solve `x* = diag(θ) Lᵀ S(θ)⁻¹ y`
satisfies the full `n × n` source normal equations `A(θ) x* = σ⁻² Lᵀ y` identically. -/
theorem ias_woodbury_duality (L : Matrix m n ℝ) (θ : n → ℝ) (y : m → ℝ) {σsq : ℝ}
    (hσ : 0 < σsq) (hθ : ∀ j, 0 < θ j) :
    let S := sensorGram L θ σsq
    let xStar := (Matrix.diagonal θ * Lᵀ * S⁻¹) *ᵥ y
    sourcePrecision L θ σsq *ᵥ xStar = σsq⁻¹ • (Lᵀ *ᵥ y) := by
  intro S xStar
  have hS_pos : S.PosDef := sensor_gram_posDef L θ hσ hθ
  have hS_det : IsUnit S.det := (isUnit_iff_isUnit_det S).mp hS_pos.isUnit
  have hDinvD : diagInv θ * Matrix.diagonal θ = (1 : Matrix n n ℝ) := by
    unfold diagInv
    rw [Matrix.diagonal_mul_diagonal]
    ext i j
    by_cases h : i = j
    · subst h; simp [(hθ i).ne']
    · simp [h]
  have hTerm1 : (σsq⁻¹ • (Lᵀ * L)) * (Matrix.diagonal θ * Lᵀ) =
      σsq⁻¹ • (Lᵀ * (L * Matrix.diagonal θ * Lᵀ)) := by
    simp only [Matrix.smul_mul, Matrix.mul_assoc]
  have hTerm2 : diagInv θ * (Matrix.diagonal θ * Lᵀ) = Lᵀ := by
    rw [← Matrix.mul_assoc, hDinvD, Matrix.one_mul]
  have hTerm2' : σsq⁻¹ • (Lᵀ * (σsq • (1 : Matrix m m ℝ))) = Lᵀ := by
    rw [Matrix.mul_smul, Matrix.mul_one, smul_smul, inv_mul_cancel₀ hσ.ne', one_smul]
  have hMat : sourcePrecision L θ σsq * (Matrix.diagonal θ * Lᵀ) = σsq⁻¹ • (Lᵀ * S) := by
    calc
      sourcePrecision L θ σsq * (Matrix.diagonal θ * Lᵀ)
        = (σsq⁻¹ • (Lᵀ * L)) * (Matrix.diagonal θ * Lᵀ) + diagInv θ * (Matrix.diagonal θ * Lᵀ) :=
          Matrix.add_mul _ _ _
      _ = σsq⁻¹ • (Lᵀ * (L * Matrix.diagonal θ * Lᵀ)) + Lᵀ := by rw [hTerm1, hTerm2]
      _ = σsq⁻¹ • (Lᵀ * (L * Matrix.diagonal θ * Lᵀ)) +
          σsq⁻¹ • (Lᵀ * (σsq • (1 : Matrix m m ℝ))) := by rw [hTerm2']
      _ = σsq⁻¹ • (Lᵀ * (L * Matrix.diagonal θ * Lᵀ) + Lᵀ * (σsq • (1 : Matrix m m ℝ))) := by
          rw [smul_add]
      _ = σsq⁻¹ • (Lᵀ * S) := by rw [← Matrix.mul_add]; rfl
  calc
    sourcePrecision L θ σsq *ᵥ xStar
      = (sourcePrecision L θ σsq * (Matrix.diagonal θ * Lᵀ) * S⁻¹) *ᵥ y := by
        simp only [xStar, Matrix.mulVec_mulVec, Matrix.mul_assoc]
    _ = ((σsq⁻¹ • (Lᵀ * S)) * S⁻¹) *ᵥ y := by rw [hMat]
    _ = (σsq⁻¹ • (Lᵀ * (S * S⁻¹))) *ᵥ y := by
        simp only [Matrix.smul_mul, Matrix.mul_assoc]
    _ = (σsq⁻¹ • Lᵀ) *ᵥ y := by rw [Matrix.mul_nonsing_inv S hS_det, Matrix.mul_one]
    _ = σsq⁻¹ • (Lᵀ *ᵥ y) := by rw [Matrix.smul_mulVec]

/-- Quadratic MAP objective for fixed source variances `θ`:
`J_x(x, θ) = (1 / (2 σ²)) ∑_i (L x - y)_i² + (1 / 2) ∑_j x_j² / θ_j`. -/
def iasXEnergy (L : Matrix m n ℝ) (θ : n → ℝ) (y : m → ℝ) (σsq : ℝ) (x : n → ℝ) : ℝ :=
  (2 * σsq)⁻¹ * ∑ i, (L *ᵥ x - y) i ^ 2 + (2 : ℝ)⁻¹ * ∑ j, (x j) ^ 2 / θ j

omit [DecidableEq m] in
/-- Global quadratic optimality of the IAS `x`-step: for any solution `x*` of the normal
equations `A(θ) x* = σ⁻² Lᵀ y`, `J_x(x*, θ) ≤ J_x(x, θ)` for every `x ∈ ℝⁿ`. -/
theorem ias_x_step_global_min (L : Matrix m n ℝ) (θ : n → ℝ) (y : m → ℝ) {σsq : ℝ}
    (hσ : 0 < σsq) (hθ : ∀ j, 0 < θ j) {xStar : n → ℝ}
    (hOpt : sourcePrecision L θ σsq *ᵥ xStar = σsq⁻¹ • (Lᵀ *ᵥ y))
    (x : n → ℝ) :
    iasXEnergy L θ y σsq xStar ≤ iasXEnergy L θ y σsq x := by
  set d : n → ℝ := x - xStar
  have hx : x = xStar + d := by ext j; simp [d]
  have hDiff : iasXEnergy L θ y σsq x - iasXEnergy L θ y σsq xStar =
      (2 * σsq)⁻¹ * ∑ i, (L *ᵥ d) i ^ 2 + (2 : ℝ)⁻¹ * ∑ j, (d j) ^ 2 / θ j +
      dotProduct d (sourcePrecision L θ σsq *ᵥ xStar - σsq⁻¹ • (Lᵀ *ᵥ y)) := by
    have hL : L *ᵥ x - y = (L *ᵥ xStar - y) + L *ᵥ d := by
      rw [hx, Matrix.mulVec_add]; ext i; simp [add_sub_right_comm]
    have hCross1 : σsq⁻¹ * dotProduct (L *ᵥ d) (L *ᵥ xStar - y) =
        dotProduct d ((σsq⁻¹ • (Lᵀ * L)) *ᵥ xStar - σsq⁻¹ • (Lᵀ *ᵥ y)) := by
      rw [Matrix.smul_mulVec, dotProduct_sub, dotProduct_sub, dotProduct_smul, dotProduct_smul,
          smul_eq_mul, smul_eq_mul, mul_sub]
      congr 1
      · rw [← Matrix.mulVec_mulVec, dotProduct_comm (L *ᵥ d), dotProduct_mulVec,
            Matrix.mulVec_transpose, dotProduct_comm d]
      · rw [dotProduct_comm (L *ᵥ d), dotProduct_mulVec,
            Matrix.mulVec_transpose, dotProduct_comm d]
    have hCross2 : ∑ j, (d j * xStar j) / θ j = dotProduct d (diagInv θ *ᵥ xStar) := by
      simp only [dotProduct, diagInv, Matrix.mulVec_diagonal]
      refine Finset.sum_congr rfl fun j _ => ?_
      ring
    have hDotSplit : dotProduct d (sourcePrecision L θ σsq *ᵥ xStar - σsq⁻¹ • (Lᵀ *ᵥ y)) =
        dotProduct d ((σsq⁻¹ • (Lᵀ * L)) *ᵥ xStar - σsq⁻¹ • (Lᵀ *ᵥ y)) +
        dotProduct d (diagInv θ *ᵥ xStar) := by
      unfold sourcePrecision
      rw [Matrix.add_mulVec, add_sub_right_comm, dotProduct_add]
    rw [hDotSplit, ← hCross1, ← hCross2]
    unfold iasXEnergy
    rw [hL]
    have hSum1 : ∑ i, ((L *ᵥ xStar - y) i + (L *ᵥ d) i) ^ 2 - ∑ i, (L *ᵥ xStar - y) i ^ 2 =
        ∑ i, (L *ᵥ d) i ^ 2 + 2 * dotProduct (L *ᵥ d) (L *ᵥ xStar - y) := by
      rw [← Finset.sum_sub_distrib, dotProduct, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      ring
    have hSum2 : ∑ j, (x j) ^ 2 / θ j - ∑ j, (xStar j) ^ 2 / θ j =
        ∑ j, (d j) ^ 2 / θ j + 2 * ∑ j, (d j * xStar j) / θ j := by
      rw [hx, ← Finset.sum_sub_distrib, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      simp only [Pi.add_apply]
      ring
    have h1 : (2 * σsq)⁻¹ * ∑ i, ((L *ᵥ xStar - y) i + (L *ᵥ d) i) ^ 2 -
        (2 * σsq)⁻¹ * ∑ i, (L *ᵥ xStar - y) i ^ 2 =
        (2 * σsq)⁻¹ * ∑ i, (L *ᵥ d) i ^ 2 + σsq⁻¹ * dotProduct (L *ᵥ d) (L *ᵥ xStar - y) := by
      rw [← mul_sub, hSum1, mul_add]
      congr 1
      have h2σ : (2 * σsq)⁻¹ * 2 = σsq⁻¹ := by
        rw [mul_inv, mul_comm (2 : ℝ)⁻¹ σsq⁻¹, mul_assoc, inv_mul_cancel₀ (by norm_num), mul_one]
      rw [← mul_assoc, h2σ]
    have h2 : (2 : ℝ)⁻¹ * ∑ j, (x j) ^ 2 / θ j - (2 : ℝ)⁻¹ * ∑ j, (xStar j) ^ 2 / θ j =
        (2 : ℝ)⁻¹ * ∑ j, (d j) ^ 2 / θ j + ∑ j, (d j * xStar j) / θ j := by
      rw [← mul_sub, hSum2, mul_add, ← mul_assoc]
      norm_num
    have h1' : (2 * σsq)⁻¹ * ∑ i, ((L *ᵥ xStar - y + L *ᵥ d) i) ^ 2 -
        (2 * σsq)⁻¹ * ∑ i, (L *ᵥ xStar - y) i ^ 2 =
        (2 * σsq)⁻¹ * ∑ i, (L *ᵥ d) i ^ 2 + σsq⁻¹ * dotProduct (L *ᵥ d) (L *ᵥ xStar - y) := h1
    linarith
  rw [hOpt, sub_self, dotProduct_zero, add_zero] at hDiff
  have hNonneg1 : 0 ≤ (2 * σsq)⁻¹ * ∑ i, (L *ᵥ d) i ^ 2 :=
    mul_nonneg (inv_nonneg.mpr (by linarith)) (Finset.sum_nonneg fun i _ => sq_nonneg _)
  have hNonneg2 : 0 ≤ (2 : ℝ)⁻¹ * ∑ j, (d j) ^ 2 / θ j :=
    mul_nonneg (by norm_num) (Finset.sum_nonneg fun j _ => div_nonneg (sq_nonneg _) (hθ j).le)
  linarith

end MatrixDuality

section HyperpriorUpdates

/-! ### Closed-form 1D hyperprior updates (Inverse-Gamma & Gamma) -/

/-- Inverse-Gamma closed-form IAS variance update `θ* = (θ₀ + a) / c`
(where `a = (1/2) ‖x_j‖² ≥ 0`, `θ₀ > 0`, `c = β + d/2 + 1 > 0`). -/
def invGammaUpdate (θ₀ a c : ℝ) : ℝ := (θ₀ + a) / c

/-- Inverse-Gamma 1D Gibbs energy `g(θ) = (θ₀ + a) / θ + c · log θ`. -/
def invGammaEnergy1D (θ₀ a c θ : ℝ) : ℝ := (θ₀ + a) / θ + c * Real.log θ

theorem inv_gamma_update_pos {θ₀ a c : ℝ} (hθ₀ : 0 < θ₀) (ha : 0 ≤ a) (hc : 0 < c) :
    0 < invGammaUpdate θ₀ a c :=
  div_pos (by linarith) hc

/-- Global optimality of the Inverse-Gamma IAS update on `(0, ∞)`:
`g(θ*) ≤ g(θ)` for every `θ > 0`. Proved via `log(θ*/θ) ≤ θ*/θ - 1`. -/
theorem inv_gamma_update_global_min {θ₀ a c θ : ℝ}
    (hθ₀ : 0 < θ₀) (ha : 0 ≤ a) (hc : 0 < c) (hθ : 0 < θ) :
    invGammaEnergy1D θ₀ a c (invGammaUpdate θ₀ a c) ≤ invGammaEnergy1D θ₀ a c θ := by
  set t := invGammaUpdate θ₀ a c
  have ht : 0 < t := inv_gamma_update_pos hθ₀ ha hc
  have hta : θ₀ + a = c * t := by
    simp only [t, invGammaUpdate]
    field_simp [hc.ne']
  have hlog : Real.log (t / θ) ≤ t / θ - 1 := Real.log_le_sub_one_of_pos (div_pos ht hθ)
  have hlog_eq : Real.log (t / θ) = Real.log t - Real.log θ := Real.log_div ht.ne' hθ.ne'
  rw [hlog_eq] at hlog
  have hmul : c * (Real.log t - Real.log θ) ≤ c * (t / θ - 1) :=
    mul_le_mul_of_nonneg_left hlog hc.le
  unfold invGammaEnergy1D
  rw [hta, mul_div_cancel_right₀ c ht.ne']
  have hRewrite : c * t / θ = c * (t / θ) := by ring
  rw [hRewrite]
  linarith

/-- Gamma closed-form IAS variance update `θ* = (θ₀ / 2) · (η + √(η² + 4 a / θ₀))`
(where `a = (1/2) ‖x_j‖² ≥ 0`, `θ₀ > 0`, `η = β - d/2 - 1 > 0`). -/
def gammaUpdate (θ₀ a η : ℝ) : ℝ :=
  (θ₀ / 2) * (η + Real.sqrt (η ^ 2 + 4 * a / θ₀))

/-- Gamma 1D Gibbs energy `f(θ) = a / θ + θ / θ₀ - η · log θ`. -/
def gammaEnergy1D (θ₀ a η θ : ℝ) : ℝ := a / θ + θ / θ₀ - η * Real.log θ

theorem gamma_update_pos {θ₀ a η : ℝ} (hθ₀ : 0 < θ₀) (hη : 0 < η) :
    0 < gammaUpdate θ₀ a η := by
  unfold gammaUpdate
  have hrad : 0 ≤ Real.sqrt (η ^ 2 + 4 * a / θ₀) := Real.sqrt_nonneg _
  have hpos1 : 0 < θ₀ / 2 := half_pos hθ₀
  have hpos2 : 0 < η + Real.sqrt (η ^ 2 + 4 * a / θ₀) := by linarith
  exact mul_pos hpos1 hpos2

/-- Exact stationarity identity of the Gamma update: `t² / θ₀ - η t = a`,
equivalently `1 / θ₀ - η / t - a / t² = 0`. -/
theorem gamma_update_stationary {θ₀ a η : ℝ} (hθ₀ : 0 < θ₀) (ha : 0 ≤ a) :
    let t := gammaUpdate θ₀ a η
    t ^ 2 / θ₀ - η * t = a := by
  intro t
  set s := Real.sqrt (η ^ 2 + 4 * a / θ₀)
  have hrad_nonneg : 0 ≤ η ^ 2 + 4 * a / θ₀ :=
    add_nonneg (sq_nonneg η) (div_nonneg (by linarith) hθ₀.le)
  have hsq : s ^ 2 = η ^ 2 + 4 * a / θ₀ := Real.sq_sqrt hrad_nonneg
  have h1 : t ^ 2 / θ₀ - η * t = (θ₀ / 4) * (s ^ 2 - η ^ 2) := by
    have ht_eq : t = (θ₀ / 2) * (η + s) := rfl
    rw [ht_eq]
    field_simp [hθ₀.ne']
    ring
  rw [h1, hsq]
  field_simp [hθ₀.ne']
  ring

/-- Global optimality of the Gamma IAS update on `(0, ∞)`:
`f(θ*) ≤ f(θ)` for every `θ > 0`. Proved via the exact non-negative decomposition
`f(θ) - f(t) = a (θ - t)² / (θ t²) + η (θ/t - 1 - log(θ/t)) ≥ 0`. -/
theorem gamma_update_global_min {θ₀ a η θ : ℝ}
    (hθ₀ : 0 < θ₀) (ha : 0 ≤ a) (hη : 0 < η) (hθ : 0 < θ) :
    gammaEnergy1D θ₀ a η (gammaUpdate θ₀ a η) ≤ gammaEnergy1D θ₀ a η θ := by
  set t := gammaUpdate θ₀ a η
  have ht : 0 < t := gamma_update_pos hθ₀ hη
  have hstat : t ^ 2 / θ₀ - η * t = a := gamma_update_stationary hθ₀ ha
  have hlog : Real.log (θ / t) ≤ θ / t - 1 := Real.log_le_sub_one_of_pos (div_pos hθ ht)
  rw [Real.log_div hθ.ne' ht.ne'] at hlog
  have hTerm2 : 0 ≤ η * (θ / t - 1 - (Real.log θ - Real.log t)) :=
    mul_nonneg hη.le (by linarith)
  have hTerm1 : 0 ≤ a * (θ - t) ^ 2 / (θ * t ^ 2) :=
    div_nonneg (mul_nonneg ha (sq_nonneg _)) (mul_pos hθ (sq_pos_of_pos ht)).le
  have hAlg : a / θ - a / t + (θ - t) / θ₀ - η * (θ / t - 1) = a * (θ - t) ^ 2 / (θ * t ^ 2) := by
    have hθne : θ ≠ 0 := hθ.ne'
    have htne : t ≠ 0 := ht.ne'
    have hθ₀ne : θ₀ ≠ 0 := hθ₀.ne'
    have hmul_stat : t ^ 2 - η * t * θ₀ = a * θ₀ := by
      have := congrArg (· * θ₀) hstat
      field_simp [hθ₀ne] at this ⊢
      linarith
    field_simp [hθne, htne, hθ₀ne]
    have hkey : θ * (θ - t) * (t ^ 2 - η * t * θ₀) = θ * (θ - t) * (a * θ₀) :=
      congrArg (fun z => θ * (θ - t) * z) hmul_stat
    linarith
  have hsub : θ / θ₀ - t / θ₀ = (θ - t) / θ₀ := (sub_div θ t θ₀).symm
  unfold gammaEnergy1D
  linarith

end HyperpriorUpdates

section AlternatingDescent

variable {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]

/-- Total Inverse-Gamma IAS Gibbs energy across all `n` coordinates. -/
def iasInvGammaTotalEnergy (L : Matrix m n ℝ) (y : m → ℝ) (σsq θ₀ c : ℝ)
    (x : n → ℝ) (θ : n → ℝ) : ℝ :=
  (2 * σsq)⁻¹ * ∑ i, (L *ᵥ x - y) i ^ 2 +
    ∑ j, invGammaEnergy1D θ₀ ((2 : ℝ)⁻¹ * (x j) ^ 2) c (θ j)

/-- Total Gamma IAS Gibbs energy across all `n` coordinates. -/
def iasGammaTotalEnergy (L : Matrix m n ℝ) (y : m → ℝ) (σsq θ₀ η : ℝ)
    (x : n → ℝ) (θ : n → ℝ) : ℝ :=
  (2 * σsq)⁻¹ * ∑ i, (L *ᵥ x - y) i ^ 2 +
    ∑ j, gammaEnergy1D θ₀ ((2 : ℝ)⁻¹ * (x j) ^ 2) η (θ j)

/-- Exact monotonic descent of one full Inverse-Gamma IAS sweep `(x, θ) ↦ (x', θ')`. -/
theorem ias_inv_gamma_monotone_descent (L : Matrix m n ℝ) (y : m → ℝ)
    {σsq θ₀ c : ℝ} (hσ : 0 < σsq) (hθ₀ : 0 < θ₀) (hc : 0 < c)
    (x : n → ℝ) (θ : n → ℝ) (hθ : ∀ j, 0 < θ j) :
    let S := sensorGram L θ σsq
    let x' := (Matrix.diagonal θ * Lᵀ * S⁻¹) *ᵥ y
    let θ' := fun j => invGammaUpdate θ₀ ((2 : ℝ)⁻¹ * (x' j) ^ 2) c
    iasInvGammaTotalEnergy L y σsq θ₀ c x' θ' ≤
      iasInvGammaTotalEnergy L y σsq θ₀ c x θ := by
  intro S x' θ'
  have hOpt : sourcePrecision L θ σsq *ᵥ x' = σsq⁻¹ • (Lᵀ *ᵥ y) :=
    ias_woodbury_duality L θ y hσ hθ
  have hXStep : iasXEnergy L θ y σsq x' ≤ iasXEnergy L θ y σsq x :=
    ias_x_step_global_min L θ y hσ hθ hOpt x
  have hStep1 : iasInvGammaTotalEnergy L y σsq θ₀ c x' θ ≤
      iasInvGammaTotalEnergy L y σsq θ₀ c x θ := by
    unfold iasInvGammaTotalEnergy invGammaEnergy1D
    unfold iasXEnergy at hXStep
    have hRewrite : ∀ z : n → ℝ,
        ∑ j, ((θ₀ + (2 : ℝ)⁻¹ * (z j) ^ 2) / θ j + c * Real.log (θ j)) =
        (2 : ℝ)⁻¹ * ∑ j, (z j) ^ 2 / θ j + ∑ j, (θ₀ / θ j + c * Real.log (θ j)) := by
      intro z
      rw [Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      ring
    rw [hRewrite x', hRewrite x]
    linarith
  have hStep2 : iasInvGammaTotalEnergy L y σsq θ₀ c x' θ' ≤
      iasInvGammaTotalEnergy L y σsq θ₀ c x' θ := by
    unfold iasInvGammaTotalEnergy
    have hSum : ∑ j, invGammaEnergy1D θ₀ ((2 : ℝ)⁻¹ * (x' j) ^ 2) c (θ' j) ≤
        ∑ j, invGammaEnergy1D θ₀ ((2 : ℝ)⁻¹ * (x' j) ^ 2) c (θ j) :=
      Finset.sum_le_sum fun j _ =>
        inv_gamma_update_global_min hθ₀ (mul_nonneg (by norm_num) (sq_nonneg _)) hc (hθ j)
    linarith
  exact le_trans hStep2 hStep1

/-- Exact monotonic descent of one full Gamma IAS sweep `(x, θ) ↦ (x', θ')`. -/
theorem ias_gamma_monotone_descent (L : Matrix m n ℝ) (y : m → ℝ)
    {σsq θ₀ η : ℝ} (hσ : 0 < σsq) (hθ₀ : 0 < θ₀) (hη : 0 < η)
    (x : n → ℝ) (θ : n → ℝ) (hθ : ∀ j, 0 < θ j) :
    let S := sensorGram L θ σsq
    let x' := (Matrix.diagonal θ * Lᵀ * S⁻¹) *ᵥ y
    let θ' := fun j => gammaUpdate θ₀ ((2 : ℝ)⁻¹ * (x' j) ^ 2) η
    iasGammaTotalEnergy L y σsq θ₀ η x' θ' ≤
      iasGammaTotalEnergy L y σsq θ₀ η x θ := by
  intro S x' θ'
  have hOpt : sourcePrecision L θ σsq *ᵥ x' = σsq⁻¹ • (Lᵀ *ᵥ y) :=
    ias_woodbury_duality L θ y hσ hθ
  have hXStep : iasXEnergy L θ y σsq x' ≤ iasXEnergy L θ y σsq x :=
    ias_x_step_global_min L θ y hσ hθ hOpt x
  have hStep1 : iasGammaTotalEnergy L y σsq θ₀ η x' θ ≤
      iasGammaTotalEnergy L y σsq θ₀ η x θ := by
    unfold iasGammaTotalEnergy gammaEnergy1D
    unfold iasXEnergy at hXStep
    have hRewrite : ∀ z : n → ℝ,
        ∑ j, ((2 : ℝ)⁻¹ * (z j) ^ 2 / θ j + θ j / θ₀ - η * Real.log (θ j)) =
        (2 : ℝ)⁻¹ * ∑ j, (z j) ^ 2 / θ j + ∑ j, (θ j / θ₀ - η * Real.log (θ j)) := by
      intro z
      rw [Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      ring
    rw [hRewrite x', hRewrite x]
    linarith
  have hStep2 : iasGammaTotalEnergy L y σsq θ₀ η x' θ' ≤
      iasGammaTotalEnergy L y σsq θ₀ η x' θ := by
    unfold iasGammaTotalEnergy
    have hSum : ∑ j, gammaEnergy1D θ₀ ((2 : ℝ)⁻¹ * (x' j) ^ 2) η (θ' j) ≤
        ∑ j, gammaEnergy1D θ₀ ((2 : ℝ)⁻¹ * (x' j) ^ 2) η (θ j) :=
      Finset.sum_le_sum fun j _ =>
        gamma_update_global_min hθ₀ (mul_nonneg (by norm_num) (sq_nonneg _)) hη (hθ j)
    linarith
  exact le_trans hStep2 hStep1

end AlternatingDescent

section SHAL1RAndRAMUS

/-- SHAL1R / sLORETA standardization: for any positive resolution diagonal `d > 0`,
weighting by `1 / √d` yields exact unit variance `(1 / √d)² · d = 1`. -/
theorem shal1r_unit_standardized_variance {d : ℝ} (hd : 0 < d) :
    (1 / Real.sqrt d) ^ 2 * d = 1 := by
  rw [one_div, inv_pow, Real.sq_sqrt hd.le, inv_mul_cancel₀ hd.ne']

/-- Exact bias–variance decomposition of RAMUS multiresolution averaging across `M > 0`
randomized source decompositions `xs : Fin M → (n → ℝ)`. -/
theorem ramus_average_bias_variance {M : ℕ} (hM : 0 < M) {n : Type*} [Fintype n]
    (xs : Fin M → (n → ℝ)) (xTrue : n → ℝ) :
    let xBar : n → ℝ := fun j => (M : ℝ)⁻¹ * ∑ s : Fin M, xs s j
    ∑ j, (xBar j - xTrue j) ^ 2 =
      (M : ℝ)⁻¹ * ∑ s : Fin M, ∑ j, (xs s j - xTrue j) ^ 2 -
      (M : ℝ)⁻¹ * ∑ s : Fin M, ∑ j, (xs s j - xBar j) ^ 2 := by
  intro xBar
  have hMne : (M : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hM.ne'
  have hComm1 : ∑ s : Fin M, ∑ j : n, (xs s j - xTrue j) ^ 2 =
      ∑ j : n, ∑ s : Fin M, (xs s j - xTrue j) ^ 2 := Finset.sum_comm
  have hComm2 : ∑ s : Fin M, ∑ j : n, (xs s j - xBar j) ^ 2 =
      ∑ j : n, ∑ s : Fin M, (xs s j - xBar j) ^ 2 := Finset.sum_comm
  rw [hComm1, hComm2, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  have hZero : ∑ s : Fin M, (xs s j - xBar j) = 0 := by
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    simp only [xBar]
    field_simp [hMne]
    ring
  have hSplit : ∑ s : Fin M, (xs s j - xTrue j) ^ 2 =
      ∑ s : Fin M, (xs s j - xBar j) ^ 2 + (M : ℝ) * (xBar j - xTrue j) ^ 2 := by
    have hTerm : ∀ s : Fin M,
        (xs s j - xTrue j) ^ 2 =
        (xs s j - xBar j) ^ 2 + 2 * (xs s j - xBar j) * (xBar j - xTrue j) +
        (xBar j - xTrue j) ^ 2 := fun s => by ring
    simp_rw [hTerm, Finset.sum_add_distrib]
    have hCross : ∑ s : Fin M, 2 * (xs s j - xBar j) * (xBar j - xTrue j) = 0 := by
      have : ∀ s : Fin M, 2 * (xs s j - xBar j) * (xBar j - xTrue j) =
          (2 * (xBar j - xTrue j)) * (xs s j - xBar j) := fun s => by ring
      simp_rw [this, ← Finset.mul_sum, hZero, mul_zero]
    rw [hCross, add_zero, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  rw [hSplit, mul_add]
  field_simp [hMne]
  ring

/-- RAMUS randomized averaging never increases L2 reconstruction error over the mean individual
sub-grid error (and strictly decreases it whenever sub-grid reconstructions disagree). -/
theorem ramus_average_le_mean_error {M : ℕ} (hM : 0 < M) {n : Type*} [Fintype n]
    (xs : Fin M → (n → ℝ)) (xTrue : n → ℝ) :
    let xBar : n → ℝ := fun j => (M : ℝ)⁻¹ * ∑ s : Fin M, xs s j
    ∑ j, (xBar j - xTrue j) ^ 2 ≤
      (M : ℝ)⁻¹ * ∑ s : Fin M, ∑ j, (xs s j - xTrue j) ^ 2 := by
  intro xBar
  rw [ramus_average_bias_variance hM xs xTrue]
  have hVar : 0 ≤ (M : ℝ)⁻¹ * ∑ s : Fin M, ∑ j, (xs s j - xBar j) ^ 2 :=
    mul_nonneg (inv_nonneg.mpr (Nat.cast_nonneg M))
      (Finset.sum_nonneg fun s _ => Finset.sum_nonneg fun j _ => sq_nonneg _)
  linarith

end SHAL1RAndRAMUS

section ActiveSetAndChampagne

/-! ### Exact Active-Set Woodbury Splitting, Depth-Weighted Priors & Champagne SBL -/

variable {m n : Type*} [Fintype n] [DecidableEq m] [DecidableEq n]

/-- Truncated variance vector keeping full excess `θ_j - θ_floor` on an active set `A`
and clamping dormant coordinates `j ∉ A` to the floor `θ_floor`. -/
def activeVar (A : Finset n) (θ : n → ℝ) (θ_floor : ℝ) (j : n) : ℝ :=
  if j ∈ A then θ j else θ_floor

/-- Exact base-plus-excess decomposition of the sensor Gram matrix:
`S(θ) = (θ_floor · L Lᵀ + σ² I) + L diag(θ - θ_floor) Lᵀ`.
Allows `G₀ = L Lᵀ` to be precomputed once across all IAS, RAMUS, and Champagne sweeps. -/
theorem active_set_gram_exact_split (L : Matrix m n ℝ) (θ : n → ℝ) (θ_floor σsq : ℝ) :
    sensorGram L θ σsq =
      (θ_floor • (L * Lᵀ) + σsq • (1 : Matrix m m ℝ)) +
        L * Matrix.diagonal (fun j => θ j - θ_floor) * Lᵀ := by
  have hDiag : Matrix.diagonal θ =
      θ_floor • (1 : Matrix n n ℝ) + Matrix.diagonal (fun j => θ j - θ_floor) := by
    ext i j
    by_cases h : i = j
    · subst h; simp
    · simp [h]
  unfold sensorGram
  calc
    L * Matrix.diagonal θ * Lᵀ + σsq • 1
      = L * (θ_floor • (1 : Matrix n n ℝ) + Matrix.diagonal (fun j => θ j - θ_floor)) * Lᵀ +
          σsq • 1 := by rw [hDiag]
    _ = (θ_floor • (L * Lᵀ) + L * Matrix.diagonal (fun j => θ j - θ_floor) * Lᵀ) +
          σsq • 1 := by
        simp only [Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one]
    _ = (θ_floor • (L * Lᵀ) + σsq • 1) + L * Matrix.diagonal (fun j => θ j - θ_floor) * Lᵀ := by
        abel

/-- Active-set truncated Gram matrix `S_A(θ)` stays strictly positive definite whenever
`σ² > 0`, `θ_floor > 0`, and `θ_j ≥ θ_floor` for all `j`. -/
theorem active_set_gram_posDef [Finite m] (L : Matrix m n ℝ) (A : Finset n) (θ : n → ℝ)
    {θ_floor σsq : ℝ} (hf : 0 < θ_floor) (hσ : 0 < σsq) (hge : ∀ j, θ_floor ≤ θ j) :
    (sensorGram L (activeVar A θ θ_floor) σsq).PosDef := by
  refine sensor_gram_posDef L (activeVar A θ θ_floor) hσ (fun j => ?_)
  unfold activeVar
  split_ifs
  · exact lt_of_lt_of_le hf (hge j)
  · exact hf

/-- Exact difference of two sensor Gram matrices with common noise variance `σ²`. -/
private theorem sensor_gram_sub (L : Matrix m n ℝ) (θ₁ θ₂ : n → ℝ) (σsq : ℝ) :
    sensorGram L θ₁ σsq - sensorGram L θ₂ σsq =
      L * Matrix.diagonal (fun j => θ₁ j - θ₂ j) * Lᵀ := by
  have hD : Matrix.diagonal θ₁ - Matrix.diagonal θ₂ =
      Matrix.diagonal (fun j => θ₁ j - θ₂ j) := by
    ext i j
    by_cases h : i = j
    · subst h; simp
    · simp [h]
  unfold sensorGram
  rw [add_sub_add_right_eq_sub, ← Matrix.sub_mul, ← Matrix.mul_sub, hD]

/-- Exact Loewner lower bound: `S_A(θ) - S₀` is positive semidefinite. -/
theorem active_set_loewner_lower [Finite m] (L : Matrix m n ℝ) (A : Finset n) (θ : n → ℝ)
    {θ_floor σsq : ℝ} (hge : ∀ j, θ_floor ≤ θ j) :
    (sensorGram L (activeVar A θ θ_floor) σsq -
      sensorGram L (fun _ => θ_floor) σsq).PosSemidef := by
  rw [sensor_gram_sub]
  have hDpos : (Matrix.diagonal (fun j => activeVar A θ θ_floor j - θ_floor)).PosSemidef := by
    refine Matrix.posSemidef_diagonal_iff.mpr fun j => ?_
    unfold activeVar
    split_ifs
    · linarith [hge j]
    · linarith
  simpa [conjTranspose_eq_transpose_of_trivial, Matrix.mul_assoc] using
    hDpos.mul_mul_conjTranspose_same L

/-- Exact Loewner upper bound: `S(θ) - S_A(θ)` is positive semidefinite (pruning dormant
groups strictly preserves the Loewner sandwich `S₀ ⪯ S_A(θ) ⪯ S(θ)`). -/
theorem active_set_loewner_upper [Finite m] (L : Matrix m n ℝ) (A : Finset n) (θ : n → ℝ)
    {θ_floor σsq : ℝ} (hge : ∀ j, θ_floor ≤ θ j) :
    (sensorGram L θ σsq - sensorGram L (activeVar A θ θ_floor) σsq).PosSemidef := by
  rw [sensor_gram_sub]
  have hDpos : (Matrix.diagonal (fun j => θ j - activeVar A θ θ_floor j)).PosSemidef := by
    refine Matrix.posSemidef_diagonal_iff.mpr fun j => ?_
    unfold activeVar
    split_ifs
    · linarith
    · linarith [hge j]
  simpa [conjTranspose_eq_transpose_of_trivial, Matrix.mul_assoc] using
    hDpos.mul_mul_conjTranspose_same L

/-- Computable quadratic-form perturbation bound for active-set pruning:
for every `v ∈ ℝᵐ`,
`vᵀ (S(θ) - S_A(θ)) v ≤ (∑_{j ∉ A} (θ_j - θ_floor) ‖L_j‖₂²) · ‖v‖₂²`. -/
theorem active_set_quad_form_error_bound [Fintype m] (L : Matrix m n ℝ) (A : Finset n)
    (θ : n → ℝ) {θ_floor σsq : ℝ} (hge : ∀ j, θ_floor ≤ θ j) (v : m → ℝ) :
    dotProduct v ((sensorGram L θ σsq - sensorGram L (activeVar A θ θ_floor) σsq) *ᵥ v) ≤
      (∑ j ∈ Aᶜ, (θ j - θ_floor) * ∑ i, (L i j) ^ 2) * ∑ i, (v i) ^ 2 := by
  rw [sensor_gram_sub]
  set u : n → ℝ := Lᵀ *ᵥ v
  set d : n → ℝ := fun j => θ j - activeVar A θ θ_floor j
  have hQuad : dotProduct v ((L * Matrix.diagonal d * Lᵀ) *ᵥ v) =
      ∑ j ∈ Aᶜ, (θ j - θ_floor) * (u j) ^ 2 := by
    have h1 : dotProduct v ((L * Matrix.diagonal d * Lᵀ) *ᵥ v) =
        dotProduct u (Matrix.diagonal d *ᵥ u) := by
      rw [Matrix.mul_assoc, ← Matrix.mulVec_mulVec, dotProduct_mulVec,
          ← Matrix.mulVec_transpose, ← Matrix.mulVec_mulVec]
    rw [h1]
    simp only [dotProduct, Matrix.mulVec_diagonal]
    rw [← Finset.sum_subset (Finset.subset_univ Aᶜ)]
    · refine Finset.sum_congr rfl fun j hj => ?_
      have hnot : j ∉ A := Finset.mem_compl.mp hj
      simp only [d, activeVar, hnot, ite_false]
      ring
    · intro j _ hnotC
      have hmem : j ∈ A := by
        by_contra h
        exact hnotC (Finset.mem_compl.mpr h)
      simp [d, activeVar, hmem]
  rw [hQuad, Finset.sum_mul]
  refine Finset.sum_le_sum fun j _ => ?_
  rw [mul_assoc]
  refine mul_le_mul_of_nonneg_left ?_ (by linarith [hge j])
  -- Cauchy–Schwarz: `(Lᵀ *ᵥ v)_j² = (∑_i L_{ij} v_i)² ≤ (∑_i L_{ij}²) (∑_i v_i²)`.
  have hCS := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset m) (fun i => L i j) v
  simpa [u, Matrix.mulVec, dotProduct, Matrix.transpose_apply] using hCS

/-- Column-norm depth-weighted hyperprior scale `θ₀ / (normSq + ε)^γ` is strictly positive
whenever `θ₀ > 0`, `normSq ≥ 0`, and `ε > 0`. -/
theorem depth_weighted_scale_pos {θ₀ normSq eps gamma : ℝ}
    (hθ₀ : 0 < θ₀) (hn : 0 ≤ normSq) (he : 0 < eps) :
    0 < θ₀ / (normSq + eps) ^ gamma :=
  div_pos hθ₀ (Real.rpow_pos_of_pos (by linarith) gamma)

/-- Regularized Convex-Concave Champagne / SBL variance update `θ* = √((a + τ) / z)`
(where `a = (1/T) ∑_t ‖x_{g,t}‖² ≥ 0`, floor `τ > 0`, sensitivity `z = tr(L_gᵀ S⁻¹ L_g) > 0`). -/
def champagneUpdate (a τ z : ℝ) : ℝ := Real.sqrt ((a + τ) / z)

/-- 1D Champagne auxiliary majorizer `h(θ) = (a + τ) / θ + z · θ`. -/
def champagneAux1D (a τ z θ : ℝ) : ℝ := (a + τ) / θ + z * θ

theorem champagne_update_pos {a τ z : ℝ} (ha : 0 ≤ a) (hτ : 0 < τ) (hz : 0 < z) :
    0 < champagneUpdate a τ z :=
  Real.sqrt_pos.mpr (div_pos (by linarith) hz)

/-- Exact global optimality of the Champagne / MacKay SBL variance update on `(0, ∞)`:
`h(θ*) = 2 √((a + τ) z) ≤ (a + τ)/θ + z θ` for every `θ > 0` (exact AM–GM square). -/
theorem champagne_aux_global_min {a τ z θ : ℝ}
    (ha : 0 ≤ a) (hτ : 0 < τ) (hz : 0 < z) (hθ : 0 < θ) :
    champagneAux1D a τ z (champagneUpdate a τ z) ≤ champagneAux1D a τ z θ := by
  set t := champagneUpdate a τ z
  have ht : 0 < t := champagne_update_pos ha hτ hz
  have htsq : t ^ 2 = (a + τ) / z := Real.sq_sqrt (div_pos (by linarith) hz).le
  have hDiff : champagneAux1D a τ z θ - champagneAux1D a τ z t = z * (θ - t) ^ 2 / θ := by
    unfold champagneAux1D
    have ha_eq : a + τ = z * t ^ 2 := by
      have := congrArg (· * z) htsq
      field_simp [hz.ne'] at this ⊢
      linarith
    rw [ha_eq]
    field_simp [hθ.ne', ht.ne']
    ring
  have hNonneg : 0 ≤ z * (θ - t) ^ 2 / θ :=
    div_nonneg (mul_nonneg hz.le (sq_nonneg _)) hθ.le
  linarith

end ActiveSetAndChampagne

end EegOpenProblems.HierarchicalBayes

end
