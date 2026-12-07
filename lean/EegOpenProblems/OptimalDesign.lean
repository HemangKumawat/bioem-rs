import Mathlib
import EegOpenProblems.NuisanceInformation

/-!
# Global Convex Bounds, Kiefer–Wolfowitz Equivalence, and Carathéodory Support
# for Optimal Triaxial OPM Sensor Placement

Machine-checked foundations (zero `sorry`, standard Lean axioms `[propext, Classical.choice,
Quot.sound]` only) for certifying discrete `k`-sensor triaxial OPM placement against the exact
global combinatorial optimum over all `C(N, k)` subsets, and bounding the number of distinct
support sites needed by continuous D-optimal designs:

* `designInfo_posSemidef` — weighted sensor Fisher information `M₀ + ∑ i, w i • M i` is PSD
  whenever baseline EEG `M₀` and each candidate OPM site block `M i` are PSD and `w i ≥ 0`.
* `triaxial_dominates_radial_info` — adding tangential OPM axes (`M_tri i = M_rad i + M_tan i`
  with `M_tan i` PSD) raises the design Fisher matrix in the Loewner PSD order for every weight
  vector `w ≥ 0`.
* `box_topK_linear_upper_bound` — exact linear maximization bound over the cardinality-`k` box
  polytope `{w ∈ [0, 1]^N : ∑ i, w i ≤ k}`: for nonnegative scores `g`, `∑ i, w i * g i` is
  bounded above by the sum of any top-`k` subset `S_top`.
* `schur_efficientInfo_concave` — exact concavity of Schur-complement nuisance-marginalized
  Fisher information `qf (efficientInfo Dn B A) y` along convex combinations of sensor arrays.
* `schur_efficientInfo_dual_linear_bound` — exact global linear upper bound on nuisance-marginalized
  efficient information from the optimal nuisance projection `x* = -(Dn(w)⁻¹ B(w)) y` at any
  reference design `w`.
* `box_log_efficientInfo_fw_gap` — global Frank–Wolfe duality certificate for multi-source
  log-efficient skull Fisher information over the discrete/relaxed `k`-sensor box polytope: every
  discrete `k`-site OPM subset `S` satisfies
  `∑ s, α s * log I_s(1_S) ≤ ∑ s, α s * log I_s(w) + ∑ i ∈ S_top, G i - ∑ i, w i * G i`.
* `logDet_sub_le_trace_inv_mul_sub` — first-order concavity inequality
  `log(det B) - log(det A) ≤ tr(A⁻¹ B) - p` for all real symmetric positive-definite `p × p`
  matrices `A, B`.
* `kiefer_wolfowitz_d_optimal_bound` — global Kiefer–Wolfowitz D-optimal upper bound on any
  simplex design `w'`, yielding global optimality `det M(w') ≤ det M(w*)` whenever
  `∀ i, tr(M(w*)⁻¹ M i) ≤ p`.
* `caratheodory_fisher_support_le` — Carathéodory support bound inside the `p(p + 1)/2`-dimensional
  space of real symmetric `p × p` Fisher matrices: every weighted Fisher matrix `∑ i, w i • M i`
  equals a convex combination supported on at most `p * (p + 1) / 2 + 1` distinct sensor sites
  (and on the Kiefer–Wolfowitz optimal hyperplane `tr(M*⁻¹ A) = p`, at most `p * (p + 1) / 2`
  sites, proved in `caratheodory_d_optimal_support_le`).
-/

open Matrix Finset
open scoped MatrixOrder BigOperators

namespace EegOpenProblems.OptimalDesign

section WeightedDesign

variable {ι d : Type*} [Fintype ι]

/-- Weighted Fisher information matrix combining baseline sensors `M₀` (e.g., fixed EEG cap)
with candidate sensor sites `M i` weighted by `w i`. -/
def designInfo (M₀ : Matrix d d ℝ) (M : ι → Matrix d d ℝ) (w : ι → ℝ) : Matrix d d ℝ :=
  M₀ + ∑ i : ι, w i • M i

/-- Nonnegative linear combinations of PSD baseline and per-site Fisher blocks are PSD. -/
theorem designInfo_posSemidef [Finite d]
    {M₀ : Matrix d d ℝ} (hM₀ : M₀.PosSemidef)
    {M : ι → Matrix d d ℝ} (hM : ∀ i, (M i).PosSemidef)
    {w : ι → ℝ} (hw : ∀ i, 0 ≤ w i) :
    (designInfo M₀ M w).PosSemidef := by
  unfold designInfo
  refine hM₀.add ?_
  classical
  have hsum : ∀ s : Finset ι, (∑ i ∈ s, w i • M i).PosSemidef := by
    intro s
    induction s using Finset.induction_on with
    | empty =>
      simpa using Matrix.PosSemidef.zero (n := d) (R := ℝ)
    | @insert a s ha ih =>
      rw [Finset.sum_insert ha]
      exact ((hM a).smul (hw a)).add ih
  exact hsum Finset.univ

/-- Adding tangential OPM axes (`M_tri i = M_rad i + M_tan i` with `M_tan i` PSD) raises the
design Fisher information matrix in the Loewner PSD order for every nonnegative weight vector. -/
theorem triaxial_dominates_radial_info [Finite d]
    (M₀ : Matrix d d ℝ) (M_rad M_tan : ι → Matrix d d ℝ)
    (hTan : ∀ i, (M_tan i).PosSemidef)
    {w : ι → ℝ} (hw : ∀ i, 0 ≤ w i) :
    designInfo M₀ M_rad w ≤ designInfo M₀ (fun i => M_rad i + M_tan i) w := by
  rw [Matrix.le_iff]
  have hdiff :
      designInfo M₀ (fun i => M_rad i + M_tan i) w - designInfo M₀ M_rad w =
        ∑ i : ι, w i • M_tan i := by
    unfold designInfo
    simp only [smul_add, Finset.sum_add_distrib]
    abel
  rw [hdiff]
  classical
  have hsum : ∀ s : Finset ι, (∑ i ∈ s, w i • M_tan i).PosSemidef := by
    intro s
    induction s using Finset.induction_on with
    | empty =>
      simpa using Matrix.PosSemidef.zero (n := d) (R := ℝ)
    | @insert a s ha ih =>
      rw [Finset.sum_insert ha]
      exact ((hTan a).smul (hw a)).add ih
  exact hsum Finset.univ

end WeightedDesign

section BoxLinearBound

variable {ι : Type*} [Fintype ι]

/-- Exact linear maximization upper bound over the cardinality-`k` box polytope
`B_k = {w ∈ [0, 1]^N : ∑ i, w i ≤ k}` (the convex relaxation of all discrete `k`-site sensor
subsets): for nonnegative site scores `g`, if `S_top` has cardinality `k` and every score in
`S_top` dominates every score outside `S_top`, then `∑ i, w i * g i ≤ ∑ i ∈ S_top, g i`. -/
theorem box_topK_linear_upper_bound
    (g : ι → ℝ) (hg : ∀ i, 0 ≤ g i)
    (S_top : Finset ι) (k : ℕ) (hcard : S_top.card = k)
    (htop : ∀ i ∈ S_top, ∀ j ∉ S_top, g j ≤ g i)
    (w : ι → ℝ) (hw0 : ∀ i, 0 ≤ w i) (hw1 : ∀ i, w i ≤ 1)
    (hsum : ∑ i : ι, w i ≤ (k : ℝ)) :
    ∑ i : ι, w i * g i ≤ ∑ i ∈ S_top, g i := by
  classical
  by_cases hne : S_top.Nonempty
  · -- Pick threshold τ = min_{i ∈ S_top} g i ≥ 0
    have himg : (S_top.image g).Nonempty := hne.image g
    set τ : ℝ := (S_top.image g).min' himg
    have hτ_in : ∃ i₀ ∈ S_top, g i₀ = τ := Finset.mem_image.mp (Finset.min'_mem _ himg)
    obtain ⟨i₀, hi₀, hgi₀⟩ := hτ_in
    have hτ_nonneg : 0 ≤ τ := hgi₀ ▸ hg i₀
    have hτ_le : ∀ i ∈ S_top, τ ≤ g i := fun i hi =>
      Finset.min'_le _ _ (Finset.mem_image_of_mem g hi)
    have hle_τ : ∀ j ∉ S_top, g j ≤ τ := fun j hj => by
      rw [← hgi₀]
      exact htop i₀ hi₀ j hj
    have hsplit_w :
        ∑ i : ι, w i * g i =
          (∑ i ∈ S_top, w i * g i) + ∑ j ∈ S_topᶜ, w j * g j := by
      rw [← Finset.sum_union disjoint_compl_right, Finset.union_compl]
    have hsplit_sum :
        ∑ i : ι, w i = (∑ i ∈ S_top, w i) + ∑ j ∈ S_topᶜ, w j := by
      rw [← Finset.sum_union disjoint_compl_right, Finset.union_compl]
    have hin : ∑ i ∈ S_top, (w i * g i - g i) ≤ ∑ i ∈ S_top, (w i - 1) * τ := by
      refine Finset.sum_le_sum fun i hi => ?_
      have h1 : 0 ≤ 1 - w i := sub_nonneg.mpr (hw1 i)
      have h2 : 0 ≤ g i - τ := sub_nonneg.mpr (hτ_le i hi)
      nlinarith
    have hout : ∑ j ∈ S_topᶜ, w j * g j ≤ ∑ j ∈ S_topᶜ, w j * τ := by
      refine Finset.sum_le_sum fun j hj => ?_
      have hj' : j ∉ S_top := Finset.mem_compl.mp hj
      exact mul_le_mul_of_nonneg_left (hle_τ j hj') (hw0 j)
    have hcard_r : (∑ _i ∈ S_top, (1 : ℝ)) = (k : ℝ) := by
      simp [hcard]
    have hcomb :
        (∑ i ∈ S_top, (w i - 1) * τ) + ∑ j ∈ S_topᶜ, w j * τ =
          ((∑ i : ι, w i) - (k : ℝ)) * τ := by
      have h1 : ∑ i ∈ S_top, (w i - 1) * τ = ((∑ i ∈ S_top, w i) - (k : ℝ)) * τ := by
        rw [← Finset.sum_mul, Finset.sum_sub_distrib, hcard_r]
      have h2 : ∑ j ∈ S_topᶜ, w j * τ = (∑ j ∈ S_topᶜ, w j) * τ := by
        rw [← Finset.sum_mul]
      rw [h1, h2, hsplit_sum]
      ring
    have hneg : ((∑ i : ι, w i) - (k : ℝ)) * τ ≤ 0 :=
      mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr hsum) hτ_nonneg
    have hsub : ∑ i ∈ S_top, (w i * g i - g i) = (∑ i ∈ S_top, w i * g i) - ∑ i ∈ S_top, g i :=
      Finset.sum_sub_distrib _ _
    linarith
  · -- Empty S_top ⇒ k = 0 ⇒ every w i = 0
    have hS : S_top = ∅ := Finset.not_nonempty_iff_eq_empty.mp hne
    have hk0 : k = 0 := by
      rw [← hcard, hS]
      simp
    have hsum0 : ∑ i : ι, w i = 0 :=
      le_antisymm (by simpa [hk0] using hsum) (Finset.sum_nonneg fun i _ => hw0 i)
    have hw_zero : ∀ i : ι, w i = 0 := fun i =>
      (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => hw0 j)).mp hsum0 i (Finset.mem_univ i)
    simp [hS, hw_zero]

end BoxLinearBound

section SchurConvexity

open EegOpenProblems.Nuisance

variable {p q ι : Type*} [Fintype p] [Fintype q] [DecidableEq q] [Fintype ι]

/-- Exact concavity of Schur-complement nuisance-marginalized Fisher information
`qf (efficientInfo Dn B A) y` along convex combinations of sensor configurations. -/
theorem schur_efficientInfo_concave
    {Dn₁ Dn₂ : Matrix q q ℝ} (hD₁ : Dn₁.PosDef) (hD₂ : Dn₂.PosDef)
    (B₁ B₂ : Matrix q p ℝ) (A₁ A₂ : Matrix p p ℝ)
    {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1)
    (hDt : ((1 - t) • Dn₁ + t • Dn₂).PosDef) (y : p → ℝ) :
    (1 - t) * qf (efficientInfo Dn₁ B₁ A₁) y + t * qf (efficientInfo Dn₂ B₂ A₂) y ≤
      qf (efficientInfo ((1 - t) • Dn₁ + t • Dn₂) ((1 - t) • B₁ + t • B₂)
        ((1 - t) • A₁ + t • A₂)) y := by
  set Dn_t := (1 - t) • Dn₁ + t • Dn₂
  set B_t := (1 - t) • B₁ + t • B₂
  set A_t := (1 - t) • A₁ + t • A₂
  set x := -((Dn_t⁻¹ * B_t) *ᵥ y)
  have h1 := qf_efficientInfo_le hD₁ B₁ A₁ x y
  have h2 := qf_efficientInfo_le hD₂ B₂ A₂ x y
  have h3 := qf_efficientInfo_eq hDt B_t A_t y
  have hblk :
      fromBlocks Dn_t B_t B_tᴴ A_t =
        (1 - t) • fromBlocks Dn₁ B₁ B₁ᴴ A₁ + t • fromBlocks Dn₂ B₂ B₂ᴴ A₂ := by
    simp only [Dn_t, B_t, A_t, conjTranspose_add, conjTranspose_smul, star_trivial,
      fromBlocks_add, fromBlocks_smul]
  rw [hblk] at h3
  have hlin :
      qf ((1 - t) • fromBlocks Dn₁ B₁ B₁ᴴ A₁ + t • fromBlocks Dn₂ B₂ B₂ᴴ A₂) (Sum.elim x y) =
        (1 - t) * qf (fromBlocks Dn₁ B₁ B₁ᴴ A₁) (Sum.elim x y) +
        t * qf (fromBlocks Dn₂ B₂ B₂ᴴ A₂) (Sum.elim x y) := by
    unfold qf
    simp only [add_mulVec, smul_mulVec, dotProduct_add, dotProduct_smul, smul_eq_mul]
  rw [hlin] at h3
  have h1m : (1 - t) * qf (efficientInfo Dn₁ B₁ A₁) y ≤
      (1 - t) * qf (fromBlocks Dn₁ B₁ B₁ᴴ A₁) (Sum.elim x y) :=
    mul_le_mul_of_nonneg_left h1 (sub_nonneg.mpr ht1)
  have h2m : t * qf (efficientInfo Dn₂ B₂ A₂) y ≤
      t * qf (fromBlocks Dn₂ B₂ B₂ᴴ A₂) (Sum.elim x y) :=
    mul_le_mul_of_nonneg_left h2 ht0
  linarith

/-- Global first-order linear upper bound on weighted Schur-complement efficient information from
the optimal nuisance regression vector `x* = -(Dn(w)⁻¹ B(w)) y` at any feasible reference `w`. -/
theorem schur_efficientInfo_dual_linear_bound
    (Dn₀ : Matrix q q ℝ) (B₀ : Matrix q p ℝ) (A₀ : Matrix p p ℝ)
    (Dn : ι → Matrix q q ℝ) (B : ι → Matrix q p ℝ) (A : ι → Matrix p p ℝ)
    (w w' : ι → ℝ)
    (hDw : (Dn₀ + ∑ i, w i • Dn i).PosDef)
    (hDw' : (Dn₀ + ∑ i, w' i • Dn i).PosDef)
    (y : p → ℝ) :
    let Dn_w := Dn₀ + ∑ i, w i • Dn i
    let B_w := B₀ + ∑ i, w i • B i
    let A_w := A₀ + ∑ i, w i • A i
    let Dn_w' := Dn₀ + ∑ i, w' i • Dn i
    let B_w' := B₀ + ∑ i, w' i • B i
    let A_w' := A₀ + ∑ i, w' i • A i
    let x_star := -((Dn_w⁻¹ * B_w) *ᵥ y)
    qf (efficientInfo Dn_w' B_w' A_w') y - qf (efficientInfo Dn_w B_w A_w) y ≤
      ∑ i : ι, (w' i - w i) * qf (fromBlocks (Dn i) (B i) (B i)ᴴ (A i)) (Sum.elim x_star y) := by
  intro Dn_w B_w A_w Dn_w' B_w' A_w' x_star
  have h_ub := qf_efficientInfo_le hDw' B_w' A_w' x_star y
  have h_eq := qf_efficientInfo_eq hDw B_w A_w y
  set v : q ⊕ p → ℝ := Sum.elim x_star y
  have hJ_expand : ∀ u : ι → ℝ,
      qf (fromBlocks (Dn₀ + ∑ i, u i • Dn i) (B₀ + ∑ i, u i • B i)
        (B₀ + ∑ i, u i • B i)ᴴ (A₀ + ∑ i, u i • A i)) v =
      qf (fromBlocks Dn₀ B₀ B₀ᴴ A₀) v +
        ∑ i : ι, u i * qf (fromBlocks (Dn i) (B i) (B i)ᴴ (A i)) v := by
    intro u
    have hblk :
        fromBlocks (Dn₀ + ∑ i, u i • Dn i) (B₀ + ∑ i, u i • B i)
          (B₀ + ∑ i, u i • B i)ᴴ (A₀ + ∑ i, u i • A i) =
        fromBlocks Dn₀ B₀ B₀ᴴ A₀ + ∑ i : ι, u i • fromBlocks (Dn i) (B i) (B i)ᴴ (A i) := by
      have hsum_blk :
          ∀ s : Finset ι,
            fromBlocks (∑ i ∈ s, u i • Dn i) (∑ i ∈ s, u i • B i)
              (∑ i ∈ s, u i • B i)ᴴ (∑ i ∈ s, u i • A i) =
            ∑ i ∈ s, u i • fromBlocks (Dn i) (B i) (B i)ᴴ (A i) := by
        intro s
        classical
        induction s using Finset.induction_on with
        | empty =>
          simp [fromBlocks_zero]
        | @insert a s ha ih =>
          rw [Finset.sum_insert ha, Finset.sum_insert ha, Finset.sum_insert ha,
            Finset.sum_insert ha, conjTranspose_add, conjTranspose_smul,
            star_trivial, ← ih, fromBlocks_smul, fromBlocks_add]
      rw [conjTranspose_add, ← hsum_blk Finset.univ, fromBlocks_add]
    rw [hblk]
    unfold qf
    rw [add_mulVec, dotProduct_add]
    congr 1
    have hmul :
        (∑ i : ι, u i • fromBlocks (Dn i) (B i) (B i)ᴴ (A i)) *ᵥ v =
          ∑ i : ι, u i • ((fromBlocks (Dn i) (B i) (B i)ᴴ (A i)) *ᵥ v) := by
      ext r
      simp only [Matrix.mulVec, dotProduct, Matrix.sum_apply, Finset.sum_apply, Pi.smul_apply,
        Matrix.smul_apply, smul_eq_mul, Finset.sum_mul, Finset.mul_sum, mul_assoc]
      exact Finset.sum_comm
    rw [hmul, dotProduct_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp [dotProduct_smul, smul_eq_mul]
  have h1 := hJ_expand w'
  have h2 := hJ_expand w
  have hdiff :
      qf (fromBlocks Dn_w' B_w' B_w'ᴴ A_w') v - qf (fromBlocks Dn_w B_w B_wᴴ A_w) v =
        ∑ i : ι, (w' i - w i) * qf (fromBlocks (Dn i) (B i) (B i)ᴴ (A i)) v := by
    rw [h1, h2]
    have hs :
        (∑ i : ι, w' i * qf (fromBlocks (Dn i) (B i) (B i)ᴴ (A i)) v) -
          ∑ i : ι, w i * qf (fromBlocks (Dn i) (B i) (B i)ᴴ (A i)) v =
        ∑ i : ι, (w' i - w i) * qf (fromBlocks (Dn i) (B i) (B i)ᴴ (A i)) v := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => by ring
    linarith
  linarith

/-- Main Global Convex Certificate for Discrete `k`-Site Triaxial OPM Sensor Placement:
for any finite set of cortical sources `s : σ` with nonnegative weights `α s`, any feasible
continuous iterate `w` in the box polytope `B_k` with positive efficient skull information
`I_s(w) > 0`, and any top-`k` subset `S_top` of the aggregate site gradient `G i ≥ 0`, EVERY
feasible sensor placement `w' ∈ B_k` (including EVERY discrete `k`-site subset out of `C(N, k)`)
satisfies the exact Frank–Wolfe duality upper bound:
`∑ s, α s * log I_s(w') ≤ ∑ s, α s * log I_s(w) + ∑ i ∈ S_top, G i - ∑ i, w i * G i`. -/
theorem box_log_efficientInfo_fw_gap
    {σ : Type*} [Fintype σ]
    (α : σ → ℝ) (hα : ∀ s, 0 ≤ α s)
    (Dn₀ : σ → Matrix q q ℝ) (B₀ : σ → Matrix q p ℝ) (A₀ : σ → Matrix p p ℝ)
    (Dn : σ → ι → Matrix q q ℝ) (B : σ → ι → Matrix q p ℝ) (A : σ → ι → Matrix p p ℝ)
    (hJ_psd : ∀ s i, (fromBlocks (Dn s i) (B s i) (B s i)ᴴ (A s i)).PosSemidef)
    (y : σ → p → ℝ)
    (w w' : ι → ℝ)
    (hDw : ∀ s, (Dn₀ s + ∑ i, w i • Dn s i).PosDef)
    (hDw' : ∀ s, (Dn₀ s + ∑ i, w' i • Dn s i).PosDef)
    (hIw : ∀ s, 0 < qf (efficientInfo (Dn₀ s + ∑ i, w i • Dn s i)
      (B₀ s + ∑ i, w i • B s i) (A₀ s + ∑ i, w i • A s i)) (y s))
    (hIw' : ∀ s, 0 < qf (efficientInfo (Dn₀ s + ∑ i, w' i • Dn s i)
      (B₀ s + ∑ i, w' i • B s i) (A₀ s + ∑ i, w' i • A s i)) (y s))
    (S_top : Finset ι) (k : ℕ) (hcard : S_top.card = k)
    (hw'0 : ∀ i, 0 ≤ w' i) (hw'1 : ∀ i, w' i ≤ 1) (hsum' : ∑ i : ι, w' i ≤ (k : ℝ))
    (htop :
      let G : ι → ℝ := fun i =>
        ∑ s : σ,
          let Dn_w := Dn₀ s + ∑ j, w j • Dn s j
          let B_w := B₀ s + ∑ j, w j • B s j
          let A_w := A₀ s + ∑ j, w j • A s j
          let x_s := -((Dn_w⁻¹ * B_w) *ᵥ y s)
          α s * (qf (fromBlocks (Dn s i) (B s i) (B s i)ᴴ (A s i)) (Sum.elim x_s (y s)) /
            qf (efficientInfo Dn_w B_w A_w) (y s))
      ∀ i ∈ S_top, ∀ j ∉ S_top, G j ≤ G i) :
    let I_w : σ → ℝ := fun s =>
      qf (efficientInfo (Dn₀ s + ∑ i, w i • Dn s i)
        (B₀ s + ∑ i, w i • B s i) (A₀ s + ∑ i, w i • A s i)) (y s)
    let I_w' : σ → ℝ := fun s =>
      qf (efficientInfo (Dn₀ s + ∑ i, w' i • Dn s i)
        (B₀ s + ∑ i, w' i • B s i) (A₀ s + ∑ i, w' i • A s i)) (y s)
    let G : ι → ℝ := fun i =>
      ∑ s : σ,
        let Dn_w := Dn₀ s + ∑ j, w j • Dn s j
        let B_w := B₀ s + ∑ j, w j • B s j
        let x_s := -((Dn_w⁻¹ * B_w) *ᵥ y s)
        α s * (qf (fromBlocks (Dn s i) (B s i) (B s i)ᴴ (A s i)) (Sum.elim x_s (y s)) / I_w s)
    ∑ s : σ, α s * Real.log (I_w' s) ≤
      (∑ s : σ, α s * Real.log (I_w s)) + (∑ i ∈ S_top, G i) - ∑ i : ι, w i * G i := by
  intro I_w I_w' G
  have hG_nonneg : ∀ i, 0 ≤ G i := by
    intro i
    refine Finset.sum_nonneg fun s _ => ?_
    refine mul_nonneg (hα s) (div_nonneg ?_ (hIw s).le)
    simpa [qf] using (hJ_psd s i).dotProduct_mulVec_nonneg _
  have hstep1 :
      (∑ s : σ, α s * Real.log (I_w' s)) - (∑ s : σ, α s * Real.log (I_w s)) ≤
        ∑ i : ι, (w' i - w i) * G i := by
    have hdiff_s :
        (∑ s : σ, α s * Real.log (I_w' s)) - (∑ s : σ, α s * Real.log (I_w s)) =
          ∑ s : σ, α s * (Real.log (I_w' s) - Real.log (I_w s)) := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun s _ => by ring
    rw [hdiff_s]
    have hper_s :
        ∀ s : σ,
          α s * (Real.log (I_w' s) - Real.log (I_w s)) ≤
            ∑ i : ι, (w' i - w i) *
              (α s *
                (qf (fromBlocks (Dn s i) (B s i) (B s i)ᴴ (A s i))
                  (Sum.elim (-(((Dn₀ s + ∑ j, w j • Dn s j)⁻¹ *
                    (B₀ s + ∑ j, w j • B s j)) *ᵥ y s)) (y s)) / I_w s)) := by
      intro s
      have hlog : Real.log (I_w' s) - Real.log (I_w s) ≤ (I_w' s - I_w s) / I_w s := by
        have hdiv : Real.log (I_w' s / I_w s) = Real.log (I_w' s) - Real.log (I_w s) :=
          Real.log_div (hIw' s).ne' (hIw s).ne'
        have hle := Real.log_le_sub_one_of_pos (div_pos (hIw' s) (hIw s))
        rw [hdiv] at hle
        have hrhs : I_w' s / I_w s - 1 = (I_w' s - I_w s) / I_w s := by
          rw [sub_div, div_self (hIw s).ne']
        linarith
      have hlin := schur_efficientInfo_dual_linear_bound
        (Dn₀ s) (B₀ s) (A₀ s) (Dn s) (B s) (A s) w w' (hDw s) (hDw' s) (y s)
      have hdiv_lin :
          (I_w' s - I_w s) / I_w s ≤
            (∑ i : ι, (w' i - w i) *
              qf (fromBlocks (Dn s i) (B s i) (B s i)ᴴ (A s i))
                (Sum.elim (-(((Dn₀ s + ∑ j, w j • Dn s j)⁻¹ *
                  (B₀ s + ∑ j, w j • B s j)) *ᵥ y s)) (y s))) / I_w s :=
        div_le_div_of_nonneg_right hlin (hIw s).le
      have hcomb :
          α s * (Real.log (I_w' s) - Real.log (I_w s)) ≤
            α s * ((∑ i : ι, (w' i - w i) *
              qf (fromBlocks (Dn s i) (B s i) (B s i)ᴴ (A s i))
                (Sum.elim (-(((Dn₀ s + ∑ j, w j • Dn s j)⁻¹ *
                  (B₀ s + ∑ j, w j • B s j)) *ᵥ y s)) (y s))) / I_w s) :=
        mul_le_mul_of_nonneg_left (hlog.trans hdiv_lin) (hα s)
      calc
        α s * (Real.log (I_w' s) - Real.log (I_w s))
            ≤ α s * ((∑ i : ι, (w' i - w i) *
                qf (fromBlocks (Dn s i) (B s i) (B s i)ᴴ (A s i))
                  (Sum.elim (-(((Dn₀ s + ∑ j, w j • Dn s j)⁻¹ *
                    (B₀ s + ∑ j, w j • B s j)) *ᵥ y s)) (y s))) / I_w s) := hcomb
        _ = ∑ i : ι, (w' i - w i) *
              (α s *
                (qf (fromBlocks (Dn s i) (B s i) (B s i)ᴴ (A s i))
                  (Sum.elim (-(((Dn₀ s + ∑ j, w j • Dn s j)⁻¹ *
                    (B₀ s + ∑ j, w j • B s j)) *ᵥ y s)) (y s)) / I_w s)) := by
            rw [Finset.sum_div, Finset.mul_sum]
            refine Finset.sum_congr rfl fun i _ => by ring
    calc
      ∑ s : σ, α s * (Real.log (I_w' s) - Real.log (I_w s))
          ≤ ∑ s : σ, ∑ i : ι, (w' i - w i) *
              (α s *
                (qf (fromBlocks (Dn s i) (B s i) (B s i)ᴴ (A s i))
                  (Sum.elim (-(((Dn₀ s + ∑ j, w j • Dn s j)⁻¹ *
                    (B₀ s + ∑ j, w j • B s j)) *ᵥ y s)) (y s)) / I_w s)) :=
            Finset.sum_le_sum fun s _ => hper_s s
      _ = ∑ i : ι, ∑ s : σ, (w' i - w i) *
              (α s *
                (qf (fromBlocks (Dn s i) (B s i) (B s i)ᴴ (A s i))
                  (Sum.elim (-(((Dn₀ s + ∑ j, w j • Dn s j)⁻¹ *
                    (B₀ s + ∑ j, w j • B s j)) *ᵥ y s)) (y s)) / I_w s)) :=
            Finset.sum_comm
      _ = ∑ i : ι, (w' i - w i) * G i := by
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [← Finset.mul_sum]
  have hbox := box_topK_linear_upper_bound G hG_nonneg S_top k hcard htop w' hw'0 hw'1 hsum'
  have hsplit : ∑ i : ι, (w' i - w i) * G i = (∑ i : ι, w' i * G i) - ∑ i : ι, w i * G i := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => by ring
  linarith

end SchurConvexity

section KieferWolfowitz

/-- First-order concavity inequality for `log det` on real symmetric positive-definite matrices:
for any `A, B : Matrix (Fin p) (Fin p) ℝ` with `A.PosDef` and `B.PosDef`,
`log (det B) - log (det A) ≤ tr (A⁻¹ * B) - p`. -/
theorem logDet_sub_le_trace_inv_mul_sub {p : ℕ}
    {A B : Matrix (Fin p) (Fin p) ℝ} (hA : A.PosDef) (hB : B.PosDef) :
    Real.log B.det - Real.log A.det ≤ (A⁻¹ * B).trace - (p : ℝ) := by
  -- Construct symmetric inverse square root S = U * diag(λ_i^{-1/2}) * Uᵀ of A
  let hAh := hA.isHermitian
  let U : Matrix (Fin p) (Fin p) ℝ := (hAh.eigenvectorUnitary : Matrix (Fin p) (Fin p) ℝ)
  have hU_mem : U ∈ Matrix.unitaryGroup (Fin p) ℝ := hAh.eigenvectorUnitary.property
  have hU_mul_star : U * star U = 1 := (Matrix.mem_unitaryGroup_iff).mp hU_mem
  have hstar_mul_U : star U * U = 1 := (Matrix.mem_unitaryGroup_iff').mp hU_mem
  have hU_mul_T : U * Uᵀ = 1 := by simpa [Matrix.star_eq_conjTranspose] using hU_mul_star
  have hT_mul_U : Uᵀ * U = 1 := by simpa [Matrix.star_eq_conjTranspose] using hstar_mul_U
  have hA_spec : A = U * Matrix.diagonal hAh.eigenvalues * Uᵀ := by
    have hs := hAh.spectral_theorem
    simpa [U, Unitary.conjStarAlgAut_apply, Matrix.star_eq_conjTranspose, Function.comp_def]
      using hs
  let d : Fin p → ℝ := fun i => (Real.sqrt (hAh.eigenvalues i))⁻¹
  have hd_pos : ∀ i, 0 < d i := fun i => inv_pos.mpr (Real.sqrt_pos.mpr (hA.eigenvalues_pos i))
  have hd_sq : ∀ i, d i * d i = (hAh.eigenvalues i)⁻¹ := fun i => by
    dsimp only [d]
    rw [← mul_inv, Real.mul_self_sqrt (hA.eigenvalues_pos i).le]
  let S : Matrix (Fin p) (Fin p) ℝ := U * Matrix.diagonal d * Uᵀ
  have hS_sym : Sᵀ = S := by
    simp only [S, Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.diagonal_transpose,
      Matrix.mul_assoc]
  have hS_sq_A : (S * S) * A = 1 := by
    have hSS : S * S = U * Matrix.diagonal (fun i => (hAh.eigenvalues i)⁻¹) * Uᵀ := by
      calc
        S * S = U * Matrix.diagonal d * (Uᵀ * U) * Matrix.diagonal d * Uᵀ := by
            simp only [S, Matrix.mul_assoc]
        _ = U * (Matrix.diagonal d * Matrix.diagonal d) * Uᵀ := by
            rw [hT_mul_U, Matrix.mul_one]
            simp only [Matrix.mul_assoc]
        _ = U * Matrix.diagonal (fun i => (hAh.eigenvalues i)⁻¹) * Uᵀ := by
            rw [Matrix.diagonal_mul_diagonal]
            congr 2
            congr 1
            ext i
            exact hd_sq i
    calc
      (S * S) * A
          = U * Matrix.diagonal (fun i => (hAh.eigenvalues i)⁻¹) * (Uᵀ * U) *
              Matrix.diagonal hAh.eigenvalues * Uᵀ := by
            conv_lhs => rw [hSS]; arg 2; rw [hA_spec]
            simp only [Matrix.mul_assoc]
      _ = U * (Matrix.diagonal (fun i => (hAh.eigenvalues i)⁻¹) *
              Matrix.diagonal hAh.eigenvalues) * Uᵀ := by
            rw [hT_mul_U, Matrix.mul_one]
            simp only [Matrix.mul_assoc]
      _ = U * (1 : Matrix (Fin p) (Fin p) ℝ) * Uᵀ := by
            rw [Matrix.diagonal_mul_diagonal]
            have h1 : Matrix.diagonal (fun i => (hAh.eigenvalues i)⁻¹ * hAh.eigenvalues i) = 1 := by
              rw [← Matrix.diagonal_one]
              congr 1
              ext i
              exact inv_mul_cancel₀ (hA.eigenvalues_pos i).ne'
            rw [h1]
      _ = 1 := by rw [Matrix.mul_one, hU_mul_T]
  have hSS_eq_Ainv : S * S = A⁻¹ := by
    have hA_unit : IsUnit A := hA.isUnit
    have hAAinv : A * A⁻¹ = 1 :=
      Matrix.mul_nonsing_inv A ((Matrix.isUnit_iff_isUnit_det A).mp hA_unit)
    calc
      S * S = (S * S) * (A * A⁻¹) := by rw [hAAinv, Matrix.mul_one]
      _ = ((S * S) * A) * A⁻¹ := by simp only [Matrix.mul_assoc]
      _ = A⁻¹ := by rw [hS_sq_A, Matrix.one_mul]
  -- S is invertible so M = S * B * S is PosDef
  have hS_inj : Function.Injective (fun v : Fin p → ℝ => Matrix.vecMul v S) := by
    intro v₁ v₂ hv
    have h1 : Matrix.vecMul (Matrix.vecMul v₁ S) (S * A) =
        Matrix.vecMul (Matrix.vecMul v₂ S) (S * A) := congrArg (fun u => Matrix.vecMul u (S * A)) hv
    rw [Matrix.vecMul_vecMul, Matrix.vecMul_vecMul, ← Matrix.mul_assoc, hS_sq_A,
      Matrix.vecMul_one, Matrix.vecMul_one] at h1
    exact h1
  let M : Matrix (Fin p) (Fin p) ℝ := S * B * S
  have hM_pd : M.PosDef := by
    have h1 := hB.mul_mul_conjTranspose_same hS_inj
    simpa [M, Matrix.conjTranspose_eq_transpose_of_trivial, hS_sym] using h1
  have hM_det : M.det = A.det⁻¹ * B.det := by
    have h1 : M.det = (S * S).det * B.det := by
      simp only [M, Matrix.det_mul]
      ring
    rw [h1, hSS_eq_Ainv, Matrix.det_nonsing_inv, Ring.inverse_eq_inv']
  have hM_trace : M.trace = (A⁻¹ * B).trace := by
    calc
      M.trace = (S * B * S).trace := rfl
      _ = (S * S * B).trace := by
          rw [Matrix.trace_mul_cycle, Matrix.mul_assoc]
      _ = (A⁻¹ * B).trace := by rw [hSS_eq_Ainv]
  -- Apply log x ≤ x - 1 to every positive eigenvalue of M
  let hMh := hM_pd.isHermitian
  have hdet_prod : M.det = ∏ i : Fin p, hMh.eigenvalues i := by
    simpa using hMh.det_eq_prod_eigenvalues
  have htr_sum : M.trace = ∑ i : Fin p, hMh.eigenvalues i := by
    simpa using hMh.trace_eq_sum_eigenvalues
  have hlog_det_M : Real.log M.det = Real.log B.det - Real.log A.det := by
    rw [hM_det, Real.log_mul (inv_ne_zero hA.det_pos.ne') hB.det_pos.ne', Real.log_inv]
    ring
  have hlog_prod : Real.log M.det = ∑ i : Fin p, Real.log (hMh.eigenvalues i) := by
    rw [hdet_prod, Real.log_prod (fun i _ => (hM_pd.eigenvalues_pos i).ne')]
  have hsum_le :
      ∑ i : Fin p, Real.log (hMh.eigenvalues i) ≤ ∑ i : Fin p, (hMh.eigenvalues i - 1) :=
    Finset.sum_le_sum fun i _ => Real.log_le_sub_one_of_pos (hM_pd.eigenvalues_pos i)
  have hsum_sub :
      ∑ i : Fin p, (hMh.eigenvalues i - 1) = M.trace - (p : ℝ) := by
    rw [Finset.sum_sub_distrib, ← htr_sum]
    simp
  linarith

/-- Kiefer–Wolfowitz Global D-Optimal Upper Bound and Sufficiency Theorem:
for any simplex design `w` with positive-definite Fisher matrix `M(w) = ∑ i, w i • M i` and any
competing simplex design `w'` with `M(w')` positive definite:
`log(det M(w')) - log(det M(w)) ≤ (∑ i, w' i * tr(M(w)⁻¹ * M i)) - p`.
In particular, if `∀ i, tr(M(w)⁻¹ * M i) ≤ D_max`, then
`log(det M(w')) - log(det M(w)) ≤ D_max - p`, and if `D_max = p` (the Kiefer–Wolfowitz
condition), then `det M(w') ≤ det M(w)` globally. -/
theorem kiefer_wolfowitz_d_optimal_bound {ι : Type*} [Fintype ι] {p : ℕ}
    (M : ι → Matrix (Fin p) (Fin p) ℝ)
    (w w' : ι → ℝ)
    (hw'0 : ∀ i, 0 ≤ w' i) (hw'1 : ∑ i : ι, w' i = 1)
    (hMw : (∑ i : ι, w i • M i).PosDef)
    (hMw' : (∑ i : ι, w' i • M i).PosDef)
    (D_max : ℝ) (hD : ∀ i : ι, ((∑ j : ι, w j • M j)⁻¹ * M i).trace ≤ D_max) :
    Real.log (∑ i : ι, w' i • M i).det - Real.log (∑ i : ι, w i • M i).det ≤ D_max - (p : ℝ) := by
  set A := ∑ i : ι, w i • M i
  set B := ∑ i : ι, w' i • M i
  have hbase := logDet_sub_le_trace_inv_mul_sub hMw hMw'
  have htr : (A⁻¹ * B).trace = ∑ i : ι, w' i * (A⁻¹ * M i).trace := by
    have hmul : A⁻¹ * B = ∑ i : ι, w' i • (A⁻¹ * M i) := by
      simp only [B, Matrix.mul_sum, Matrix.mul_smul]
    rw [hmul, Matrix.trace_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp [Matrix.trace_smul]
  have hle : ∑ i : ι, w' i * (A⁻¹ * M i).trace ≤ D_max := by
    calc
      ∑ i : ι, w' i * (A⁻¹ * M i).trace
          ≤ ∑ i : ι, w' i * D_max :=
            Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hD i) (hw'0 i)
      _ = (∑ i : ι, w' i) * D_max := (Finset.sum_mul _ _ _).symm
      _ = D_max := by rw [hw'1, one_mul]
  linarith

end KieferWolfowitz

section CaratheodorySupport

/-- Subspace of real symmetric `p × p` matrices. -/
def symMatSubmodule (p : ℕ) : Submodule ℝ (Matrix (Fin p) (Fin p) ℝ) where
  carrier := {A | Aᵀ = A}
  add_mem' {a b} ha hb := by
    change (a + b)ᵀ = a + b
    rw [Matrix.transpose_add, ha, hb]
  zero_mem' := by
    change (0 : Matrix (Fin p) (Fin p) ℝ)ᵀ = 0
    exact Matrix.transpose_zero
  smul_mem' c {a} ha := by
    change (c • a)ᵀ = c • a
    rw [Matrix.transpose_smul, ha]

private def upperTriIdx (p : ℕ) := {ij : Fin p × Fin p // ij.1 ≤ ij.2}

private instance (p : ℕ) : Fintype (upperTriIdx p) :=
  Subtype.fintype (fun ij : Fin p × Fin p => ij.1 ≤ ij.2)

private lemma card_upperTriIdx (p : ℕ) :
    Fintype.card (upperTriIdx p) = p * (p + 1) / 2 := by
  have hcard :
      Fintype.card (upperTriIdx p) =
        ((Finset.univ : Finset (Fin p)).sum fun i => p - i.val) := by
    classical
    unfold upperTriIdx
    rw [Fintype.card_subtype]
    have hfilt :
        (Finset.univ.filter fun ij : Fin p × Fin p => ij.1 ≤ ij.2).card =
          ∑ i : Fin p, (Finset.univ.filter fun j : Fin p => i ≤ j).card := by
      have hsig :
          (Finset.univ.filter fun ij : Fin p × Fin p => ij.1 ≤ ij.2).card =
            (Finset.univ.sigma fun i : Fin p =>
              Finset.univ.filter fun j : Fin p => i ≤ j).card := by
        refine Finset.card_bij (fun ij _ => ⟨ij.1, ij.2⟩) ?_ ?_ ?_
        · intro ⟨i, j⟩ hij
          simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hij
          simp [hij]
        · intro ⟨i₁, j₁⟩ _ ⟨i₂, j₂⟩ _ h
          cases h
          rfl
        · intro ⟨i, j⟩ hij
          simp only [Finset.mem_sigma, Finset.mem_univ, Finset.mem_filter, true_and] at hij
          exact ⟨(i, j), Finset.mem_filter.mpr ⟨Finset.mem_univ _, hij⟩, rfl⟩
      rw [hsig, Finset.card_sigma]
    rw [hfilt]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hbij :
        (Finset.univ.filter fun j : Fin p => i ≤ j).card =
          (Finset.Ico i.val p).card := by
      refine Finset.card_bij (fun j _ => j.val) ?_ ?_ ?_
      · intro j hj
        simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hj
        exact Finset.mem_Ico.mpr ⟨hj, j.isLt⟩
      · intro j₁ _ j₂ _ h
        exact Fin.ext h
      · intro m hm
        obtain ⟨hlo, hhi⟩ := Finset.mem_Ico.mp hm
        refine ⟨⟨m, hhi⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hlo⟩, rfl⟩
    rw [hbij, Nat.card_Ico]
  rw [hcard]
  have hsum : (∑ i : Fin p, (p - i.val)) = ∑ k ∈ Finset.range p, (k + 1) := by
    rw [Fin.sum_univ_eq_sum_range (fun m => p - m)]
    have hrev := Finset.sum_range_reflect (fun k => k + 1) p
    rw [← hrev]
    refine Finset.sum_congr rfl fun m hm => ?_
    have hlt : m < p := Finset.mem_range.mp hm
    omega
  rw [hsum]
  have htri : ∀ m : ℕ, (∑ k ∈ Finset.range m, (k + 1)) = m * (m + 1) / 2 := by
    intro m
    induction m with
    | zero => simp
    | succ n ih =>
      rw [Finset.sum_range_succ, ih]
      have hmul : (n + 1) * (n + 1 + 1) = n * (n + 1) + 2 * (n + 1) := by ring
      rw [hmul, Nat.add_mul_div_left _ _ (by norm_num : 0 < 2)]
  exact htri p

private def symMatEquivUpperTri (p : ℕ) :
    symMatSubmodule p ≃ₗ[ℝ] (upperTriIdx p → ℝ) where
  toFun A ij := A.1 ij.1.1 ij.1.2
  map_add' A B := rfl
  map_smul' c A := rfl
  invFun f :=
    ⟨Matrix.of fun i j => if h : i ≤ j then f ⟨(i, j), h⟩ else f ⟨(j, i), le_of_not_ge h⟩, by
      ext i j
      simp only [Matrix.transpose_apply, Matrix.of_apply]
      by_cases h1 : j ≤ i
      · by_cases h2 : i ≤ j
        · have heq : i = j := le_antisymm h2 h1
          subst heq
          simp
        · simp [h1, h2]
      · have h2 : i ≤ j := le_of_not_ge h1
        simp [h1, h2]⟩
  left_inv A := by
    ext i j
    simp only [Matrix.of_apply]
    split_ifs with h
    · rfl
    · have hsym : A.1 j i = A.1 i j := by
        have ht := congrFun (congrFun A.2 i) j
        simpa [Matrix.transpose_apply] using ht
      exact hsym
  right_inv f := by
    ext ⟨⟨i, j⟩, h⟩
    simp [h]

private lemma finrank_symMatSubmodule (p : ℕ) :
    Module.finrank ℝ (symMatSubmodule p) = p * (p + 1) / 2 := by
  rw [(symMatEquivUpperTri p).finrank_eq, Module.finrank_pi, card_upperTriIdx]

/-- Carathéodory Support Bound on Real Symmetric Fisher Information Matrices:
any convex combination `∑ i, w i • M i` of symmetric `p × p` per-site Fisher blocks `M i`
equals a convex combination supported on a subset `T` of at most `p * (p + 1) / 2 + 1` distinct
sensor sites. -/
theorem caratheodory_fisher_support_le {ι : Type*} [Fintype ι] {p : ℕ}
    (M : ι → Matrix (Fin p) (Fin p) ℝ) (hM_sym : ∀ i, (M i)ᵀ = M i)
    (w : ι → ℝ) (hw0 : ∀ i, 0 ≤ w i) (hw1 : ∑ i : ι, w i = 1) :
    ∃ (T : Finset ι) (u : ι → ℝ),
      T.card ≤ p * (p + 1) / 2 + 1 ∧
      (∀ i ∈ T, 0 ≤ u i) ∧
      (∑ i ∈ T, u i = 1) ∧
      ∑ i ∈ T, u i • M i = ∑ i : ι, w i • M i := by
  classical
  let M' : ι → symMatSubmodule p := fun i => ⟨M i, hM_sym i⟩
  let S : Set (symMatSubmodule p) := Set.range M'
  let target : symMatSubmodule p := ∑ i : ι, w i • M' i
  have hmem : target ∈ convexHull ℝ S := by
    have hsub : ∀ i ∈ (Finset.univ : Finset ι), M' i ∈ S := fun i _ => ⟨i, rfl⟩
    have hcm_eq : Finset.univ.centerMass w M' = target := by
      simp [target, Finset.centerMass, hw1]
    rw [← hcm_eq]
    exact Finset.centerMass_mem_convexHull Finset.univ
      (fun i _ => hw0 i) (by linarith) hsub
  rw [convexHull_eq_union] at hmem
  simp only [Set.mem_iUnion] at hmem
  obtain ⟨t, ht_sub, ht_ind, ht_mem⟩ := hmem
  have hcard_t : t.card ≤ p * (p + 1) / 2 + 1 := by
    have h1 := ht_ind.card_le_finrank_succ
    have h2 : Module.finrank ℝ (vectorSpan ℝ (Set.range (Subtype.val : t → symMatSubmodule p))) ≤
        Module.finrank ℝ (symMatSubmodule p) :=
      Submodule.finrank_le _
    rw [Fintype.card_coe] at h1
    rw [finrank_symMatSubmodule] at h2
    omega
  rw [Finset.convexHull_eq] at ht_mem
  obtain ⟨c, hc0, hc1, hcm⟩ := ht_mem
  have hex : ∀ a ∈ t, ∃ i : ι, M' i = a := fun a ha => ht_sub ha
  choose pick hpick using hex
  let T : Finset ι := t.attach.image (fun x => pick x.1 x.2)
  have hcard_T : T.card ≤ p * (p + 1) / 2 + 1 :=
    (Finset.card_image_le).trans (by simpa [Finset.card_attach] using hcard_t)
  have hpick_inj : Function.Injective (fun x : {a // a ∈ t} => pick x.1 x.2) := by
    intro x y hxy
    dsimp only at hxy
    apply Subtype.ext
    have hx := hpick x.1 x.2
    have hy := hpick y.1 y.2
    rw [← hx, ← hy, hxy]
  let u : ι → ℝ := fun i =>
    if h : ∃ x : {a // a ∈ t}, pick x.1 x.2 = i then c (Classical.choose h).1 else 0
  have hu_at : ∀ x : {a // a ∈ t}, u (pick x.1 x.2) = c x.1 := by
    intro x
    have hex_i : ∃ y : {a // a ∈ t}, pick y.1 y.2 = pick x.1 x.2 := ⟨x, rfl⟩
    simp only [u, dite_eq_left, hex_i]
    have heq : Classical.choose hex_i = x := hpick_inj (Classical.choose_spec hex_i)
    rw [heq]
  have hu0 : ∀ i ∈ T, 0 ≤ u i := by
    intro i hi
    rcases Finset.mem_image.mp hi with ⟨x, _, rfl⟩
    rw [hu_at x]
    exact hc0 x.1 x.2
  have hu1 : ∑ i ∈ T, u i = 1 := by
    rw [Finset.sum_image (fun x _ y _ h => hpick_inj h)]
    calc
      ∑ x ∈ t.attach, u (pick x.1 x.2)
          = ∑ x ∈ t.attach, c x.1 := Finset.sum_congr rfl fun x _ => hu_at x
      _ = ∑ a ∈ t, c a := Finset.sum_attach t c
      _ = 1 := hc1
  have husum : ∑ i ∈ T, u i • M i = ∑ i : ι, w i • M i := by
    have hsub_eq : ∑ i ∈ T, u i • M' i = target := by
      rw [Finset.sum_image (fun x _ y _ h => hpick_inj h)]
      calc
        ∑ x ∈ t.attach, u (pick x.1 x.2) • M' (pick x.1 x.2)
            = ∑ x ∈ t.attach, c x.1 • x.1 := by
                refine Finset.sum_congr rfl fun x _ => ?_
                rw [hu_at x, hpick x.1 x.2]
        _ = ∑ a ∈ t, c a • a := Finset.sum_attach t (fun a => c a • a)
        _ = target := by
            simpa [Finset.centerMass, hc1] using hcm
    have hval := congrArg (symMatSubmodule p).subtype hsub_eq
    simpa [target, M', map_sum] using hval
  exact ⟨T, u, hcard_T, hu0, hu1, husum⟩

/-- Supporting-Hyperplane Carathéodory Bound for Globally D-Optimal Designs:
when every active sensor block `M i` lies on the Kiefer–Wolfowitz supporting hyperplane
`tr(M*⁻¹ * M i) = p` (with `p ≥ 1` and `M*` positive definite), `vectorSpan` lies inside the
codimension-1 kernel `{A ∈ SymMat p : tr(M*⁻¹ * A) = 0}`, reducing the support bound by 1 to
at most `p * (p + 1) / 2` distinct sensor sites (e.g., `≤ 3` for `p = 2`, `≤ 10` for `p = 4`,
`≤ 15` for `p = 5`). -/
theorem caratheodory_d_optimal_support_le {ι : Type*} [Fintype ι] {p : ℕ}
    (hp : 1 ≤ p)
    (M_star : Matrix (Fin p) (Fin p) ℝ) (hMstar : M_star.PosDef)
    (M : ι → Matrix (Fin p) (Fin p) ℝ) (hM_sym : ∀ i, (M i)ᵀ = M i)
    (hhyper : ∀ i, (M_star⁻¹ * M i).trace = (p : ℝ))
    (w : ι → ℝ) (hw0 : ∀ i, 0 ≤ w i) (hw1 : ∑ i : ι, w i = 1) :
    ∃ (T : Finset ι) (u : ι → ℝ),
      T.card ≤ p * (p + 1) / 2 ∧
      (∀ i ∈ T, 0 ≤ u i) ∧
      (∑ i ∈ T, u i = 1) ∧
      ∑ i ∈ T, u i • M i = ∑ i : ι, w i • M i := by
  classical
  let M' : ι → symMatSubmodule p := fun i => ⟨M i, hM_sym i⟩
  let S : Set (symMatSubmodule p) := Set.range M'
  let target : symMatSubmodule p := ∑ i : ι, w i • M' i
  have hmem : target ∈ convexHull ℝ S := by
    have hsub : ∀ i ∈ (Finset.univ : Finset ι), M' i ∈ S := fun i _ => ⟨i, rfl⟩
    have hcm_eq : Finset.univ.centerMass w M' = target := by
      simp [target, Finset.centerMass, hw1]
    rw [← hcm_eq]
    exact Finset.centerMass_mem_convexHull Finset.univ
      (fun i _ => hw0 i) (by linarith) hsub
  rw [convexHull_eq_union] at hmem
  simp only [Set.mem_iUnion] at hmem
  obtain ⟨t, ht_sub, ht_ind, ht_mem⟩ := hmem
  -- Linear functional φ(A) = tr(M_star⁻¹ * A) on symMatSubmodule p
  let φ : symMatSubmodule p →ₗ[ℝ] ℝ :=
    { toFun := fun A => (M_star⁻¹ * A.1).trace
      map_add' := fun A B => by
        change (M_star⁻¹ * (A.1 + B.1)).trace = (M_star⁻¹ * A.1).trace + (M_star⁻¹ * B.1).trace
        rw [Matrix.mul_add, Matrix.trace_add]
      map_smul' := fun c A => by
        change (M_star⁻¹ * (c • A.1)).trace = c * (M_star⁻¹ * A.1).trace
        rw [Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul] }
  have hMstar_sym : M_starᵀ = M_star := hMstar.isHermitian.eq
  have hφ_Mstar : φ ⟨M_star, hMstar_sym⟩ = (p : ℝ) := by
    have hinv : M_star⁻¹ * M_star = 1 :=
      Matrix.nonsing_inv_mul M_star (Matrix.isUnit_iff_isUnit_det M_star |>.mp hMstar.isUnit)
    change (M_star⁻¹ * M_star).trace = (p : ℝ)
    rw [hinv, Matrix.trace_one, Fintype.card_fin]
  have hφ_ne : φ ≠ 0 := by
    intro h0
    have h1 : φ ⟨M_star, hMstar_sym⟩ = 0 := by simp [h0]
    rw [hφ_Mstar] at h1
    have hp_pos : (0 : ℝ) < (p : ℝ) := by exact_mod_cast hp
    linarith
  have hker_ne : LinearMap.ker φ ≠ ⊤ := by
    intro htop
    apply hφ_ne
    ext A
    have hmem_ker : A ∈ LinearMap.ker φ := by rw [htop]; trivial
    exact LinearMap.mem_ker.mp hmem_ker
  have hker_finrank : Module.finrank ℝ (LinearMap.ker φ) < p * (p + 1) / 2 := by
    rw [← finrank_symMatSubmodule p]
    exact Submodule.finrank_lt hker_ne
  have hvspan_le :
      vectorSpan ℝ (Set.range (Subtype.val : t → symMatSubmodule p)) ≤ LinearMap.ker φ := by
    rw [vectorSpan_def, Submodule.span_le]
    rintro v ⟨a, ha, b, hb, rfl⟩
    rcases ha with ⟨⟨a, ha_t⟩, rfl⟩
    rcases hb with ⟨⟨b, hb_t⟩, rfl⟩
    obtain ⟨ia, hia⟩ := ht_sub ha_t
    obtain ⟨ib, hib⟩ := ht_sub hb_t
    change φ (a - b) = 0
    rw [map_sub]
    have hfa : φ a = (p : ℝ) := by rw [← hia]; exact hhyper ia
    have hfb : φ b = (p : ℝ) := by rw [← hib]; exact hhyper ib
    linarith
  have hcard_t : t.card ≤ p * (p + 1) / 2 := by
    have h1 := ht_ind.card_le_finrank_succ
    have h2 := Submodule.finrank_mono hvspan_le
    rw [Fintype.card_coe] at h1
    omega
  rw [Finset.convexHull_eq] at ht_mem
  obtain ⟨c, hc0, hc1, hcm⟩ := ht_mem
  have hex : ∀ a ∈ t, ∃ i : ι, M' i = a := fun a ha => ht_sub ha
  choose pick hpick using hex
  let T : Finset ι := t.attach.image (fun x => pick x.1 x.2)
  have hcard_T : T.card ≤ p * (p + 1) / 2 :=
    (Finset.card_image_le).trans (by simpa [Finset.card_attach] using hcard_t)
  have hpick_inj : Function.Injective (fun x : {a // a ∈ t} => pick x.1 x.2) := by
    intro x y hxy
    dsimp only at hxy
    apply Subtype.ext
    have hx := hpick x.1 x.2
    have hy := hpick y.1 y.2
    rw [← hx, ← hy, hxy]
  let u : ι → ℝ := fun i =>
    if h : ∃ x : {a // a ∈ t}, pick x.1 x.2 = i then c (Classical.choose h).1 else 0
  have hu_at : ∀ x : {a // a ∈ t}, u (pick x.1 x.2) = c x.1 := by
    intro x
    have hex_i : ∃ y : {a // a ∈ t}, pick y.1 y.2 = pick x.1 x.2 := ⟨x, rfl⟩
    simp only [u, dite_eq_left, hex_i]
    have heq : Classical.choose hex_i = x := hpick_inj (Classical.choose_spec hex_i)
    rw [heq]
  have hu0 : ∀ i ∈ T, 0 ≤ u i := by
    intro i hi
    rcases Finset.mem_image.mp hi with ⟨x, _, rfl⟩
    rw [hu_at x]
    exact hc0 x.1 x.2
  have hu1 : ∑ i ∈ T, u i = 1 := by
    rw [Finset.sum_image (fun x _ y _ h => hpick_inj h)]
    calc
      ∑ x ∈ t.attach, u (pick x.1 x.2)
          = ∑ x ∈ t.attach, c x.1 := Finset.sum_congr rfl fun x _ => hu_at x
      _ = ∑ a ∈ t, c a := Finset.sum_attach t c
      _ = 1 := hc1
  have husum : ∑ i ∈ T, u i • M i = ∑ i : ι, w i • M i := by
    have hsub_eq : ∑ i ∈ T, u i • M' i = target := by
      rw [Finset.sum_image (fun x _ y _ h => hpick_inj h)]
      calc
        ∑ x ∈ t.attach, u (pick x.1 x.2) • M' (pick x.1 x.2)
            = ∑ x ∈ t.attach, c x.1 • x.1 := by
                refine Finset.sum_congr rfl fun x _ => ?_
                rw [hu_at x, hpick x.1 x.2]
        _ = ∑ a ∈ t, c a • a := Finset.sum_attach t (fun a => c a • a)
        _ = target := by
            simpa [Finset.centerMass, hc1] using hcm
    have hval := congrArg (symMatSubmodule p).subtype hsub_eq
    simpa [target, M', map_sum] using hval
  exact ⟨T, u, hcard_T, hu0, hu1, husum⟩

end CaratheodorySupport

end EegOpenProblems.OptimalDesign
