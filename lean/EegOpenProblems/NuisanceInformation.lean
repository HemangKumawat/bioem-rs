import Mathlib

/-!
# Skull conductivity as a nuisance parameter in a Fisher-information bound

Problem `skull-bound`. Let the joint Fisher information of (nuisance θₙ, source θₛ) be the block
matrix `J = [[Dn, B], [Bᵀ, A]]`, nuisance block first (skull conductivity and other tissue
conductivities). The information left for the source once the nuisance is unknown is the Schur
complement `S(J) = A - Bᵀ Dn⁻¹ B` ("efficient information"); the Cramér–Rao bound is `S(J)⁻¹`.

What is machine-checked here (all without `sorry`):
* `efficientInfo_le` — treating skull conductivity as unknown never adds information:
  `S(J) ≤ A` in the Loewner order.
* `crb_scalar_nuisance` — for one source coordinate, the CRB with the nuisance unknown is at least
  the CRB with the nuisance known.
* `efficientInfo_mono_add` — adding a second modality with independent noise (Fisher informations
  add, e.g. EEG + OPM) never lowers the efficient source information, even with the nuisance
  unknown.

What is NOT checked: how large the gain is on a realistic head. That is a numerical question
(converged FEM lead fields and their position/conductivity derivatives), not a theorem.
-/

open Matrix
open scoped MatrixOrder

namespace EegOpenProblems.Nuisance

variable {p q : Type*} [Fintype p] [Fintype q] [DecidableEq q]

/-- Efficient information for the source block when the nuisance block is unknown. -/
noncomputable def efficientInfo (Dn : Matrix q q ℝ) (B : Matrix q p ℝ) (A : Matrix p p ℝ) :
    Matrix p p ℝ :=
  A - Bᴴ * Dn⁻¹ * B

omit [Fintype p] in
/-- Unknown nuisance parameters never increase the information about the source. -/
theorem efficientInfo_le [Finite p] {Dn : Matrix q q ℝ} (hD : Dn.PosDef) (B : Matrix q p ℝ)
    (A : Matrix p p ℝ) : efficientInfo Dn B A ≤ A := by
  rw [Matrix.le_iff]
  simp only [efficientInfo, sub_sub_cancel]
  exact hD.inv.posSemidef.conjTranspose_mul_mul_same B

/-- One source coordinate, vector nuisance: the CRB with the nuisance unknown,
`1 / (a - bᵀ Dn⁻¹ b)`, is never smaller than the CRB with it known, `1 / a`. -/
theorem crb_scalar_nuisance (a : ℝ) (b : q → ℝ) {Dn : Matrix q q ℝ} (hD : Dn.PosDef)
    (hid : 0 < a - b ⬝ᵥ Dn⁻¹ *ᵥ b) : 1 / a ≤ 1 / (a - b ⬝ᵥ Dn⁻¹ *ᵥ b) := by
  have h0 : 0 ≤ b ⬝ᵥ Dn⁻¹ *ᵥ b := by
    simpa using hD.inv.posSemidef.dotProduct_mulVec_nonneg b
  exact one_div_le_one_div_of_le hid (by linarith)

/-- Quadratic form of a real matrix. -/
def qf {ι : Type*} [Fintype ι] (M : Matrix ι ι ℝ) (v : ι → ℝ) : ℝ := v ⬝ᵥ M *ᵥ v

/-- Variational characterisation: the efficient-information quadratic form at `y` is below the
full quadratic form at `(x, y)` for every nuisance direction `x`, with equality at the optimum. -/
theorem qf_efficientInfo_le {Dn : Matrix q q ℝ} (hD : Dn.PosDef) (B : Matrix q p ℝ)
    (A : Matrix p p ℝ) (x : q → ℝ) (y : p → ℝ) :
    qf (efficientInfo Dn B A) y ≤ qf (fromBlocks Dn B Bᴴ A) (Sum.elim x y) := by
  have : Invertible Dn := hD.isUnit.invertible
  have h := schur_complement_eq₁₁ (A := Dn) B A x y hD.isHermitian
  have hpsd := hD.posSemidef.dotProduct_mulVec_nonneg (x + (Dn⁻¹ * B) *ᵥ y)
  simp only [star_trivial] at h hpsd
  unfold qf efficientInfo
  rw [dotProduct_mulVec] at hpsd ⊢
  rw [dotProduct_mulVec (Sum.elim x y)]
  rw [h]
  linarith

theorem qf_efficientInfo_eq {Dn : Matrix q q ℝ} (hD : Dn.PosDef) (B : Matrix q p ℝ)
    (A : Matrix p p ℝ) (y : p → ℝ) :
    qf (fromBlocks Dn B Bᴴ A) (Sum.elim (-((Dn⁻¹ * B) *ᵥ y)) y) = qf (efficientInfo Dn B A) y := by
  have : Invertible Dn := hD.isUnit.invertible
  have h := schur_complement_eq₁₁ (A := Dn) B A (-((Dn⁻¹ * B) *ᵥ y)) y hD.isHermitian
  simp only [star_trivial, neg_add_cancel, zero_vecMul, zero_dotProduct, zero_add] at h
  unfold qf efficientInfo
  rw [dotProduct_mulVec, dotProduct_mulVec, h]

/-- Adding a modality with independent noise (its Fisher information `J₂` is PSD and adds to
`J₁`) never lowers the efficient information for the source, with the nuisance unknown. -/
theorem efficientInfo_mono_add
    {Dn₁ Dn₂ : Matrix q q ℝ} (hD₁ : Dn₁.PosDef) (hD₂ : Dn₂.PosSemidef)
    (B₁ B₂ : Matrix q p ℝ) (A₁ A₂ : Matrix p p ℝ)
    (hJ₂ : (fromBlocks Dn₂ B₂ B₂ᴴ A₂).PosSemidef) (y : p → ℝ) :
    qf (efficientInfo Dn₁ B₁ A₁) y ≤ qf (efficientInfo (Dn₁ + Dn₂) (B₁ + B₂) (A₁ + A₂)) y := by
  have hD : (Dn₁ + Dn₂).PosDef := hD₁.add_posSemidef hD₂
  set x := -(((Dn₁ + Dn₂)⁻¹ * (B₁ + B₂)) *ᵥ y)
  have h1 := qf_efficientInfo_le hD₁ B₁ A₁ x y
  have h2 : 0 ≤ qf (fromBlocks Dn₂ B₂ B₂ᴴ A₂) (Sum.elim x y) := by
    simpa [qf] using hJ₂.dotProduct_mulVec_nonneg (Sum.elim x y)
  have h3 := qf_efficientInfo_eq hD (B₁ + B₂) (A₁ + A₂) y
  have hadd : fromBlocks (Dn₁ + Dn₂) (B₁ + B₂) (B₁ + B₂)ᴴ (A₁ + A₂)
      = fromBlocks Dn₁ B₁ B₁ᴴ A₁ + fromBlocks Dn₂ B₂ B₂ᴴ A₂ := by
    rw [fromBlocks_add, conjTranspose_add]
  rw [hadd] at h3
  unfold qf at h1 h2 h3 ⊢
  rw [add_mulVec, dotProduct_add] at h3
  linarith

/-- Exact quadratic-form excess in Andô (1979) Schur-complement superadditivity:
pooling two blocks with shared nuisance space gains strictly the sum of the two
nuisance-mismatch energies `qf Dn₁ (x - x₁) + qf Dn₂ (x - x₂)`. -/
theorem efficientInfo_superadditive_excess_eq
    {Dn₁ Dn₂ : Matrix q q ℝ} (hD₁ : Dn₁.PosDef) (hD₂ : Dn₂.PosDef)
    (B₁ B₂ : Matrix q p ℝ) (A₁ A₂ : Matrix p p ℝ) (y : p → ℝ) :
    qf (efficientInfo (Dn₁ + Dn₂) (B₁ + B₂) (A₁ + A₂)) y
      - (qf (efficientInfo Dn₁ B₁ A₁) y + qf (efficientInfo Dn₂ B₂ A₂) y)
      = qf Dn₁ (-(((Dn₁ + Dn₂)⁻¹ * (B₁ + B₂)) *ᵥ y) + (Dn₁⁻¹ * B₁) *ᵥ y)
        + qf Dn₂ (-(((Dn₁ + Dn₂)⁻¹ * (B₁ + B₂)) *ᵥ y) + (Dn₂⁻¹ * B₂) *ᵥ y) := by
  have hD : (Dn₁ + Dn₂).PosDef := hD₁.add hD₂
  have : Invertible Dn₁ := hD₁.isUnit.invertible
  have : Invertible Dn₂ := hD₂.isUnit.invertible
  set x := -(((Dn₁ + Dn₂)⁻¹ * (B₁ + B₂)) *ᵥ y)
  have h1 := schur_complement_eq₁₁ (A := Dn₁) B₁ A₁ x y hD₁.isHermitian
  have h2 := schur_complement_eq₁₁ (A := Dn₂) B₂ A₂ x y hD₂.isHermitian
  have h3 := qf_efficientInfo_eq hD (B₁ + B₂) (A₁ + A₂) y
  have hadd : fromBlocks (Dn₁ + Dn₂) (B₁ + B₂) (B₁ + B₂)ᴴ (A₁ + A₂)
      = fromBlocks Dn₁ B₁ B₁ᴴ A₁ + fromBlocks Dn₂ B₂ B₂ᴴ A₂ := by
    rw [fromBlocks_add, conjTranspose_add]
  rw [hadd] at h3
  simp only [star_trivial] at h1 h2
  unfold qf efficientInfo at h3 ⊢
  rw [add_mulVec, dotProduct_add] at h3
  rw [dotProduct_mulVec (Sum.elim x y), h1] at h3
  rw [dotProduct_mulVec (Sum.elim x y), h2] at h3
  simp only [dotProduct_mulVec] at h3 ⊢
  linarith

/-- Quadratic-form form of Andô (1979) Schur-complement superadditivity: pooling two
sources (or experiments) with shared nuisance parameters never yields less efficient
information than the sum of their individual efficient informations. -/
theorem efficientInfo_superadditive_qf
    {Dn₁ Dn₂ : Matrix q q ℝ} (hD₁ : Dn₁.PosDef) (hD₂ : Dn₂.PosDef)
    (B₁ B₂ : Matrix q p ℝ) (A₁ A₂ : Matrix p p ℝ) (y : p → ℝ) :
    qf (efficientInfo Dn₁ B₁ A₁) y + qf (efficientInfo Dn₂ B₂ A₂) y
      ≤ qf (efficientInfo (Dn₁ + Dn₂) (B₁ + B₂) (A₁ + A₂)) y := by
  have hex := efficientInfo_superadditive_excess_eq hD₁ hD₂ B₁ B₂ A₁ A₂ y
  set u₁ := -(((Dn₁ + Dn₂)⁻¹ * (B₁ + B₂)) *ᵥ y) + (Dn₁⁻¹ * B₁) *ᵥ y
  set u₂ := -(((Dn₁ + Dn₂)⁻¹ * (B₁ + B₂)) *ᵥ y) + (Dn₂⁻¹ * B₂) *ᵥ y
  have h1 : 0 ≤ qf Dn₁ u₁ := by
    change 0 ≤ u₁ ⬝ᵥ Dn₁ *ᵥ u₁
    simpa [star_trivial] using hD₁.posSemidef.dotProduct_mulVec_nonneg u₁
  have h2 : 0 ≤ qf Dn₂ u₂ := by
    change 0 ≤ u₂ ⬝ᵥ Dn₂ *ᵥ u₂
    simpa [star_trivial] using hD₂.posSemidef.dotProduct_mulVec_nonneg u₂
  linarith

/-- Exact strictness criterion for Study 5 (multi-source pooling): pooling two sources yields
strictly greater efficient information along `y` if and only if their optimal nuisance-compensation
vectors `Dn₁⁻¹ B₁ y` and `Dn₂⁻¹ B₂ y` differ. -/
theorem efficientInfo_superadditive_strict_iff
    {Dn₁ Dn₂ : Matrix q q ℝ} (hD₁ : Dn₁.PosDef) (hD₂ : Dn₂.PosDef)
    (B₁ B₂ : Matrix q p ℝ) (A₁ A₂ : Matrix p p ℝ) (y : p → ℝ) :
    qf (efficientInfo Dn₁ B₁ A₁) y + qf (efficientInfo Dn₂ B₂ A₂) y
        < qf (efficientInfo (Dn₁ + Dn₂) (B₁ + B₂) (A₁ + A₂)) y
      ↔ (Dn₁⁻¹ * B₁) *ᵥ y ≠ (Dn₂⁻¹ * B₂) *ᵥ y := by
  have hD : (Dn₁ + Dn₂).PosDef := hD₁.add hD₂
  have hex := efficientInfo_superadditive_excess_eq hD₁ hD₂ B₁ B₂ A₁ A₂ y
  set x := -(((Dn₁ + Dn₂)⁻¹ * (B₁ + B₂)) *ᵥ y)
  set v₁ := (Dn₁⁻¹ * B₁) *ᵥ y
  set v₂ := (Dn₂⁻¹ * B₂) *ᵥ y
  have hge1 : 0 ≤ qf Dn₁ (x + v₁) := by
    change 0 ≤ (x + v₁) ⬝ᵥ Dn₁ *ᵥ (x + v₁)
    simpa [star_trivial] using hD₁.posSemidef.dotProduct_mulVec_nonneg (x + v₁)
  have hge2 : 0 ≤ qf Dn₂ (x + v₂) := by
    change 0 ≤ (x + v₂) ⬝ᵥ Dn₂ *ᵥ (x + v₂)
    simpa [star_trivial] using hD₂.posSemidef.dotProduct_mulVec_nonneg (x + v₂)
  constructor
  · intro hlt heq
    have hmul : (Dn₁ + Dn₂) *ᵥ v₁ = (B₁ + B₂) *ᵥ y := by
      rw [add_mulVec, add_mulVec]
      have h1 : Dn₁ *ᵥ v₁ = B₁ *ᵥ y := by
        dsimp [v₁]
        rw [mulVec_mulVec, ← Matrix.mul_assoc,
          Matrix.mul_nonsing_inv Dn₁ ((Matrix.isUnit_iff_isUnit_det Dn₁).mp hD₁.isUnit),
          Matrix.one_mul]
      have h2 : Dn₂ *ᵥ v₁ = B₂ *ᵥ y := by
        rw [heq]
        dsimp [v₂]
        rw [mulVec_mulVec, ← Matrix.mul_assoc,
          Matrix.mul_nonsing_inv Dn₂ ((Matrix.isUnit_iff_isUnit_det Dn₂).mp hD₂.isUnit),
          Matrix.one_mul]
      rw [h1, h2]
    have hx : x = -v₁ := by
      have hinv : (Dn₁ + Dn₂)⁻¹ *ᵥ ((B₁ + B₂) *ᵥ y) = v₁ := by
        have hdet := (Matrix.isUnit_iff_isUnit_det (Dn₁ + Dn₂)).mp hD.isUnit
        rw [← hmul, mulVec_mulVec, Matrix.nonsing_inv_mul (Dn₁ + Dn₂) hdet, one_mulVec]
      simpa [x, mulVec_mulVec] using congrArg Neg.neg hinv
    have hz1 : x + v₁ = 0 := by rw [hx, neg_add_cancel]
    have hz2 : x + v₂ = 0 := by rw [← heq, hx, neg_add_cancel]
    have hq1 : qf Dn₁ (x + v₁) = 0 := by simp [qf, hz1]
    have hq2 : qf Dn₂ (x + v₂) = 0 := by simp [qf, hz2]
    linarith
  · intro hne
    by_contra hnot
    have hq1 : qf Dn₁ (x + v₁) = 0 := by linarith
    have hq2 : qf Dn₂ (x + v₂) = 0 := by linarith
    have hz1 : x + v₁ = 0 := by
      by_contra h1
      have hpos : 0 < qf Dn₁ (x + v₁) := by
        change 0 < (x + v₁) ⬝ᵥ Dn₁ *ᵥ (x + v₁)
        simpa [star_trivial] using hD₁.dotProduct_mulVec_pos h1
      linarith
    have hz2 : x + v₂ = 0 := by
      by_contra h2
      have hpos : 0 < qf Dn₂ (x + v₂) := by
        change 0 < (x + v₂) ⬝ᵥ Dn₂ *ᵥ (x + v₂)
        simpa [star_trivial] using hD₂.dotProduct_mulVec_pos h2
      linarith
    apply hne
    have h1 : v₁ = -x := eq_neg_of_add_eq_zero_right hz1
    have h2 : v₂ = -x := eq_neg_of_add_eq_zero_right hz2
    rw [h1, h2]

end EegOpenProblems.Nuisance

namespace EegOpenProblems.Nuisance

private theorem posDef_finset_sum {ι q : Type*} (s : Finset ι) (hs : s.Nonempty)
    (Dn : ι → Matrix q q ℝ) (hD : ∀ k ∈ s, (Dn k).PosDef) :
    (∑ k ∈ s, Dn k).PosDef := by
  induction hs using Finset.Nonempty.cons_induction with
  | singleton a =>
    simpa using hD a (Finset.mem_singleton_self a)
  | cons a t ha ht ih =>
    rw [Finset.sum_cons]
    exact (hD a (Finset.mem_cons_self a t)).add
      (ih (fun k hk => hD k (Finset.mem_cons_of_mem hk)))

variable {p q : Type*} [Finite p] [Fintype q] [DecidableEq q]

/-- Matrix Loewner-order form of Andô (1979) Schur-complement superadditivity. -/
theorem efficientInfo_superadditive
    {Dn₁ Dn₂ : Matrix q q ℝ} (hD₁ : Dn₁.PosDef) (hD₂ : Dn₂.PosDef)
    (B₁ B₂ : Matrix q p ℝ) (A₁ A₂ : Matrix p p ℝ) :
    efficientInfo Dn₁ B₁ A₁ + efficientInfo Dn₂ B₂ A₂
      ≤ efficientInfo (Dn₁ + Dn₂) (B₁ + B₂) (A₁ + A₂) := by
  have : Fintype p := Fintype.ofFinite p
  have hD : (Dn₁ + Dn₂).PosDef := hD₁.add hD₂
  rw [Matrix.le_iff]
  have hdiff : efficientInfo (Dn₁ + Dn₂) (B₁ + B₂) (A₁ + A₂)
      - (efficientInfo Dn₁ B₁ A₁ + efficientInfo Dn₂ B₂ A₂)
      = B₁ᴴ * Dn₁⁻¹ * B₁ + B₂ᴴ * Dn₂⁻¹ * B₂ - (B₁ + B₂)ᴴ * (Dn₁ + Dn₂)⁻¹ * (B₁ + B₂) := by
    simp only [efficientInfo]
    abel
  have hHerm : (efficientInfo (Dn₁ + Dn₂) (B₁ + B₂) (A₁ + A₂)
      - (efficientInfo Dn₁ B₁ A₁ + efficientInfo Dn₂ B₂ A₂)).IsHermitian := by
    rw [hdiff]
    have h1 : (B₁ᴴ * Dn₁⁻¹ * B₁).IsHermitian :=
      (hD₁.inv.posSemidef.conjTranspose_mul_mul_same B₁).isHermitian
    have h2 : (B₂ᴴ * Dn₂⁻¹ * B₂).IsHermitian :=
      (hD₂.inv.posSemidef.conjTranspose_mul_mul_same B₂).isHermitian
    have h12 : ((B₁ + B₂)ᴴ * (Dn₁ + Dn₂)⁻¹ * (B₁ + B₂)).IsHermitian :=
      (hD.inv.posSemidef.conjTranspose_mul_mul_same (B₁ + B₂)).isHermitian
    exact (h1.add h2).sub h12
  refine Matrix.PosSemidef.of_dotProduct_mulVec_nonneg hHerm fun y => ?_
  have hqf := efficientInfo_superadditive_qf hD₁ hD₂ B₁ B₂ A₁ A₂ y
  unfold qf at hqf
  simp only [star_trivial, sub_mulVec, add_mulVec, dotProduct_sub, dotProduct_add]
  linarith

/-- Multi-source Andô superadditivity for pooling any finite nonempty set `s` of `K` sources
sharing a common nuisance parameter block (e.g. scalp/CSF/grey/white conductivities). -/
theorem efficientInfo_finset_sum_superadditive {ι : Type*}
    (s : Finset ι) (hs : s.Nonempty)
    (Dn : ι → Matrix q q ℝ) (B : ι → Matrix q p ℝ) (A : ι → Matrix p p ℝ)
    (hD : ∀ k ∈ s, (Dn k).PosDef) :
    ∑ k ∈ s, efficientInfo (Dn k) (B k) (A k)
      ≤ efficientInfo (∑ k ∈ s, Dn k) (∑ k ∈ s, B k) (∑ k ∈ s, A k) := by
  induction hs using Finset.Nonempty.cons_induction with
  | singleton a =>
    simp
  | cons a t ha ht ih =>
    have hDa : (Dn a).PosDef := hD a (Finset.mem_cons_self a t)
    have hDt : ∀ k ∈ t, (Dn k).PosDef := fun k hk => hD k (Finset.mem_cons_of_mem hk)
    have hSumDt : (∑ k ∈ t, Dn k).PosDef := posDef_finset_sum t ht Dn hDt
    rw [Finset.sum_cons, Finset.sum_cons, Finset.sum_cons, Finset.sum_cons]
    have hstep1 : efficientInfo (Dn a) (B a) (A a) + ∑ k ∈ t, efficientInfo (Dn k) (B k) (A k)
        ≤ efficientInfo (Dn a) (B a) (A a)
          + efficientInfo (∑ k ∈ t, Dn k) (∑ k ∈ t, B k) (∑ k ∈ t, A k) :=
      add_le_add_right (ih hDt) _
    exact hstep1.trans
      (efficientInfo_superadditive hDa hSumDt (B a) (∑ k ∈ t, B k) (A a) (∑ k ∈ t, A k))

end EegOpenProblems.Nuisance
