import Mathlib

/-!
# Tikhonov / minimum-norm regularisation is well posed for every λ > 0

Machine-checked (no `sorry`):
* `normal_matrix_posDef` — `Lᵀ L + λ I` is positive definite for any lead field `L` and `λ > 0`.
* `tikhonov_unique` — so the normal equations `(Lᵀ L + λ I) x = Lᵀ y` have exactly one solution.

Not checked: which λ (or which hyperprior parameters in a hierarchical Bayesian model) gives the
best localisation; that choice is the open part and is decided by data and simulation.
-/

open Matrix

namespace EegOpenProblems.Regularisation

variable {m n : Type*} [Fintype m] [DecidableEq n]

theorem normal_matrix_posDef [Finite n] (L : Matrix m n ℝ) {lam : ℝ} (hlam : 0 < lam) :
    (Lᵀ * L + lam • (1 : Matrix n n ℝ)).PosDef := by
  have h1 : (Lᵀ * L).PosSemidef := by
    simpa [conjTranspose_eq_transpose_of_trivial] using posSemidef_conjTranspose_mul_self L
  have h2 : (lam • (1 : Matrix n n ℝ)).PosDef := PosDef.one.smul hlam
  simpa [add_comm] using h2.add_posSemidef h1

theorem tikhonov_unique [Fintype n] (L : Matrix m n ℝ) (y : m → ℝ) {lam : ℝ} (hlam : 0 < lam) :
    ∃! x : n → ℝ, (Lᵀ * L + lam • (1 : Matrix n n ℝ)) *ᵥ x = Lᵀ *ᵥ y := by
  set N := Lᵀ * L + lam • (1 : Matrix n n ℝ)
  have hu : IsUnit N := (normal_matrix_posDef L hlam).isUnit
  have hdet : IsUnit N.det := (isUnit_iff_isUnit_det N).mp hu
  refine ⟨N⁻¹ *ᵥ (Lᵀ *ᵥ y), ?_, ?_⟩
  · simp only [mulVec_mulVec, ← Matrix.mul_assoc, mul_nonsing_inv N hdet, Matrix.one_mul]
  · intro x hx
    rw [← hx, mulVec_mulVec, nonsing_inv_mul N hdet, one_mulVec]

end EegOpenProblems.Regularisation
