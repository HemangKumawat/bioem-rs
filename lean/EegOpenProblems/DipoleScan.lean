import Mathlib

/-!
# Single-dipole scanning and the sLORETA score (fixed orientation)

Setting: data `y ∈ ℝᵐ`, lead-field column `l ∈ ℝᵐ` of one candidate source with fixed orientation,
and a positive-definite weighting `M` (for sLORETA `M = (L Lᵀ + λ I)⁻¹`; for a whitened dipole
scan `M = C⁻¹` with `C` the noise-plus-regularisation covariance).

Machine-checked (no `sorry`):
* `scan_residual_isLeast` — the best single-dipole fit residual at a location,
  `min_a (y - a l)ᵀ M (y - a l)`, equals `yᵀ M y - (lᵀ M y)² / (lᵀ M l)`.
* `score_le_iff` — hence ranking locations by the sLORETA-type score `(lᵀ M y)² / (lᵀ M l)`
  is the same as ranking them by the single-dipole scan residual.

This is the fixed-orientation, single-time-point core of the published equivalence
(Höltershinken, Erdbrügger & Wolters, "sLORETA is equivalent to single dipole scanning",
arXiv 2409.07459). It is a machine check of a known result, not a new one. Free orientation and
noisy-data behaviour are outside what is proved here.

* `two_source_ghost` — with two simultaneous sources the global maximum of the score can sit at
  a third location, so the single-source equivalence does not extend naively to several sources.
-/

open Matrix

namespace EegOpenProblems.DipoleScan

variable {m : Type*} [Fintype m]

/-- Weighted residual of fitting amplitude `a` of the column `l` to the data `y`. -/
def resid (M : Matrix m m ℝ) (y l : m → ℝ) (a : ℝ) : ℝ := (y - a • l) ⬝ᵥ M *ᵥ (y - a • l)

/-- sLORETA-type standardised score of a location. -/
noncomputable def score (M : Matrix m m ℝ) (y l : m → ℝ) : ℝ :=
  (l ⬝ᵥ M *ᵥ y) ^ 2 / (l ⬝ᵥ M *ᵥ l)

lemma symm_dot {M : Matrix m m ℝ} (hM : M.IsHermitian) (u v : m → ℝ) :
    u ⬝ᵥ M *ᵥ v = v ⬝ᵥ M *ᵥ u := by
  have hT : Mᵀ = M := by
    rw [← conjTranspose_eq_transpose_of_trivial]; exact hM.eq
  rw [dotProduct_mulVec, ← hT, vecMul_transpose, dotProduct_comm, hT]

lemma resid_expand {M : Matrix m m ℝ} (hM : M.IsHermitian) (y l : m → ℝ) (a : ℝ) :
    resid M y l a = y ⬝ᵥ M *ᵥ y - 2 * a * (l ⬝ᵥ M *ᵥ y) + a ^ 2 * (l ⬝ᵥ M *ᵥ l) := by
  unfold resid
  have h := symm_dot hM y l
  simp only [mulVec_sub, mulVec_smul, dotProduct_sub, sub_dotProduct, dotProduct_smul,
    smul_dotProduct, smul_eq_mul] at *
  rw [h]
  ring

/-- The scan residual at the best amplitude is `yᵀMy - score`, and no amplitude does better. -/
theorem scan_residual_isLeast {M : Matrix m m ℝ} (hM : M.PosDef) (y l : m → ℝ) (hl : l ≠ 0) :
    IsLeast (Set.range (resid M y l)) (y ⬝ᵥ M *ᵥ y - score M y l) := by
  have hc : 0 < l ⬝ᵥ M *ᵥ l := by
    simpa using hM.re_dotProduct_pos hl
  refine ⟨⟨(l ⬝ᵥ M *ᵥ y) / (l ⬝ᵥ M *ᵥ l), ?_⟩, ?_⟩
  · rw [resid_expand hM.isHermitian]
    unfold score
    generalize l ⬝ᵥ M *ᵥ l = c at hc ⊢
    generalize l ⬝ᵥ M *ᵥ y = b
    field_simp
    ring
  · rintro _ ⟨a, rfl⟩
    rw [resid_expand hM.isHermitian]
    unfold score
    generalize l ⬝ᵥ M *ᵥ l = c at hc ⊢
    generalize l ⬝ᵥ M *ᵥ y = b
    have key : 0 ≤ (a * c - b) ^ 2 / c := div_nonneg (sq_nonneg _) hc.le
    have e : (a * c - b) ^ 2 / c = a ^ 2 * c - 2 * a * b + b ^ 2 / c := by
      field_simp
      ring
    linarith

/-- Ranking by score = ranking by best-fit residual (higher score ⇔ smaller residual). -/
theorem score_le_iff (M : Matrix m m ℝ) (y l₁ l₂ : m → ℝ) :
    score M y l₁ ≤ score M y l₂ ↔
      y ⬝ᵥ M *ᵥ y - score M y l₂ ≤ y ⬝ᵥ M *ᵥ y - score M y l₁ := by
  constructor <;> intro h <;> linarith

/-- Two simultaneous sources defeat a single-source score. With unit lead fields `e₀`, `e₁` and
data `d = e₀ + e₁`, a third location whose lead field is `e₀ + e₁` scores 2 while each true
location scores 1 (here `M = I`). So the global maximum of the sLORETA-type map need not sit at
either true source: the single-source equivalence does not extend naively to two sources. -/
theorem two_source_ghost :
    let e₀ : Fin 2 → ℝ := ![1, 0]
    let e₁ : Fin 2 → ℝ := ![0, 1]
    score 1 (e₀ + e₁) e₀ = 1 ∧ score 1 (e₀ + e₁) e₁ = 1 ∧ score 1 (e₀ + e₁) (e₀ + e₁) = 2 := by
  simp [score, dotProduct, Fin.sum_univ_two]
  norm_num

end EegOpenProblems.DipoleScan
