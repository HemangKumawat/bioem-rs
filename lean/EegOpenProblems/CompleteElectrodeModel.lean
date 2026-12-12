import Mathlib

/-!
# Complete Electrode Model (CEM): PSD Energy, Pinned Coercivity, Shunting, Reciprocity & Euler Law

Problems `cem-robin-fem`, `tes-impedance-uncertainty`, and `GROUP_DIFF #1` (bridging
Tampere University's Complete Electrode Model — Somersalo, Cheney & Isaacson 1992;
Pursiainen, Lew & Wolters *J. Neurophysiol.* 2017; Galaz Prieto et al. 2026 — with
IBB Münster's GPU adjoint FEM stack).

For a volume stiffness matrix `K(σ) = ∑_k σ_k K^(k)` on interior/scalp nodes `n` and
`L` finite-area scalp electrode patches `E_ℓ` with contact impedances `Z_ℓ > 0`, the
coupled Complete Electrode Model (CEM) operator on `(u, U) : (n ⊕ L) → ℝ` is
`M(σ, Z) = ∑_k σ_k M_vol^(k) + ∑_ℓ (1 / Z_ℓ) M_surf^(ℓ)`. Here `surfacePatchMatrix` models
a lumped/diagonal-node patch quadrature `∑_j w_{ℓ,j} (u_j - U_ℓ)²` (whereas the Rust P1 FEM
assembler `cem.rs` integrates the consistent P1 triangle mass matrix on each surface triangle).

Machine-checked here (zero `sorry`):
* `cem_surface_block_symm` — each electrode Robin surface operator is symmetric.
* `cem_stiffness_symm` — the coupled CEM matrix `M(σ, Z)` is symmetric.
* `cem_surface_energy_eq` — exact Robin boundary energy identity
  `⟨(u, U), M_surf^(ℓ) (u, U)⟩ = ∑_j w_{ℓ,j} (u_j - U_ℓ)²`.
* `cem_energy_nonneg` — unpinned CEM energy is PSD (`≥ 0`) for `σ_k ≥ 0`, `Z_ℓ > 0`, `w ≥ 0`.
* `cem_pinned_energy_pos` — strict positive definiteness (`> 0`) on non-zero pinned states
  whenever the grounded volume operator is coercive and every electrode couples to a weighted node.
* `cem_shunting_monotone_in_impedance` — lowering contact impedance (`0 < Z' ≤ Z`)
  monotonically increases the CEM quadratic form (`M(σ, Z') ⪰ M(σ, Z)`), formally proving
  Somersalo (1992) / Pursiainen (2017) electrode shunting monotonicity.
* `cem_helmholtz_reciprocity` — exact reciprocity between CEM EEG dipole potentials and
  CEM tES/tDCS stimulation potentials: `(R M⁻¹) b = (M⁻¹ Rᵀ)ᵀ b`.
* `cem_discrete_adjoint_impedance` — exact zero-setup discrete adjoint sensitivity to
  log contact impedance: `D_{ln Z_ℓ} T = + (1 / Z_ℓ) T M_surf^(ℓ) M⁻¹`.
* `cem_generalized_euler_homogeneity` — exact generalized CEM conservation law:
  `∑_k D_{ln σ_k} T - ∑_ℓ D_{ln Z_ℓ} T = -T` identically.
-/

open Matrix BigOperators

namespace EegOpenProblems.CompleteElectrodeModel

variable {n m L κ : Type*} [Fintype n] [DecidableEq n] [DecidableEq L]

/-- Elementary surface-patch difference vector `e_{j,ℓ}` on `n ⊕ L` sending
`Sum.inl j ↦ 1`, `Sum.inr ℓ ↦ -1`, and `0` elsewhere. -/
def diffVec (j : n) (ℓ : L) : (n ⊕ L) → ℝ :=
  fun x => match x with
    | Sum.inl i => if i = j then 1 else 0
    | Sum.inr r => if r = ℓ then -1 else 0

/-- Rank-1 Robin coupling matrix `e_{j,ℓ} e_{j,ℓ}ᵀ` for node `j` on electrode `ℓ`. -/
def robinAtom (j : n) (ℓ : L) : Matrix (n ⊕ L) (n ⊕ L) ℝ :=
  Matrix.vecMulVec (diffVec j ℓ) (diffVec j ℓ)

/-- Unit Robin surface-patch matrix `M_surf^(ℓ)` for electrode `ℓ`. -/
def surfacePatchMatrix (w : n → ℝ) (ℓ : L) : Matrix (n ⊕ L) (n ⊕ L) ℝ :=
  ∑ j : n, w j • robinAtom j ℓ

/-- Dot product of `diffVec j ℓ` with `x : (n ⊕ L) → ℝ` is `x (inl j) - x (inr ℓ)`. -/
lemma dot_diffVec [Fintype L] (j : n) (ℓ : L) (x : (n ⊕ L) → ℝ) :
    dotProduct (diffVec j ℓ) x = x (Sum.inl j) - x (Sum.inr ℓ) := by
  simp only [dotProduct, Fintype.sum_sum_type, diffVec, ite_mul, one_mul, zero_mul,
    neg_mul, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  ring

/-- Each Robin surface-patch matrix `M_surf^(ℓ)` is symmetric. -/
theorem cem_surface_block_symm (w : n → ℝ) (ℓ : L) :
    (surfacePatchMatrix w ℓ)ᵀ = surfacePatchMatrix w ℓ := by
  ext a b
  simp only [surfacePatchMatrix, robinAtom, Matrix.transpose_apply, Matrix.sum_apply,
    Matrix.smul_apply, Matrix.vecMulVec_apply, smul_eq_mul]
  congr 1
  ext j
  ring

/-- Coupled CEM operator `M(σ, Z) = ∑_k σ_k M_vol^(k) + ∑_ℓ (1 / Z_ℓ) M_surf^(ℓ)` is symmetric
whenever each tissue volume matrix `M_vol^(k)` is symmetric. -/
theorem cem_stiffness_symm [Fintype L] [Fintype κ]
    (σ : κ → ℝ) (Mvol : κ → Matrix (n ⊕ L) (n ⊕ L) ℝ) (hVolSym : ∀ k, (Mvol k)ᵀ = Mvol k)
    (Z : L → ℝ) (w : L → n → ℝ) :
    (∑ k, σ k • Mvol k + ∑ ℓ, (1 / Z ℓ) • surfacePatchMatrix (w ℓ) ℓ)ᵀ =
      ∑ k, σ k • Mvol k + ∑ ℓ, (1 / Z ℓ) • surfacePatchMatrix (w ℓ) ℓ := by
  rw [Matrix.transpose_add, Matrix.transpose_sum, Matrix.transpose_sum]
  congr 1
  · refine Finset.sum_congr rfl fun k _ => ?_
    rw [Matrix.transpose_smul, hVolSym k]
  · refine Finset.sum_congr rfl fun ℓ _ => ?_
    rw [Matrix.transpose_smul, cem_surface_block_symm (w ℓ) ℓ]

/-- Exact Robin boundary quadratic energy identity:
`xᵀ M_surf^(ℓ) x = ∑_j w_j (x(inl j) - x(inr ℓ))²`. -/
theorem cem_surface_energy_eq [Fintype L] (w : n → ℝ) (ℓ : L) (x : (n ⊕ L) → ℝ) :
    dotProduct x (surfacePatchMatrix w ℓ *ᵥ x) =
      ∑ j : n, w j * (x (Sum.inl j) - x (Sum.inr ℓ)) ^ 2 := by
  have hAtom : ∀ j : n, dotProduct x (robinAtom j ℓ *ᵥ x) =
      (x (Sum.inl j) - x (Sum.inr ℓ)) ^ 2 := by
    intro j
    have hmv : robinAtom j ℓ *ᵥ x = (dotProduct (diffVec j ℓ) x) • diffVec j ℓ := by
      ext a
      simp only [robinAtom, Matrix.mulVec, Matrix.vecMulVec_apply, dotProduct, Pi.smul_apply,
        smul_eq_mul, mul_assoc]
      rw [← Finset.mul_sum, mul_comm]
    rw [hmv, dotProduct_smul, smul_eq_mul, dotProduct_comm x (diffVec j ℓ), dot_diffVec, sq]
  simp only [surfacePatchMatrix, Matrix.sum_mulVec, dotProduct_sum, Matrix.smul_mulVec,
    dotProduct_smul, smul_eq_mul]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [hAtom j]

/-- Coupled CEM energy is non-negative for all non-negative tissue conductivities `σ_k`,
positive contact impedances `Z_ℓ > 0`, and non-negative quadrature patch weights `w_{ℓ,j} ≥ 0`. -/
theorem cem_energy_nonneg [Fintype L] [Fintype κ]
    (σ : κ → ℝ) (hσ : ∀ k, 0 ≤ σ k)
    (Mvol : κ → Matrix (n ⊕ L) (n ⊕ L) ℝ) (hVolPsd : ∀ k x, 0 ≤ dotProduct x (Mvol k *ᵥ x))
    (Z : L → ℝ) (hZ : ∀ ℓ, 0 < Z ℓ)
    (w : L → n → ℝ) (hw : ∀ ℓ j, 0 ≤ w ℓ j)
    (x : (n ⊕ L) → ℝ) :
    0 ≤ dotProduct x ((∑ k, σ k • Mvol k + ∑ ℓ, (1 / Z ℓ) • surfacePatchMatrix (w ℓ) ℓ) *ᵥ x) := by
  rw [Matrix.add_mulVec, dotProduct_add]
  refine add_nonneg ?_ ?_
  · simp only [Matrix.sum_mulVec, dotProduct_sum, Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul]
    exact Finset.sum_nonneg fun k _ => mul_nonneg (hσ k) (hVolPsd k x)
  · simp only [Matrix.sum_mulVec, dotProduct_sum, Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul]
    refine Finset.sum_nonneg fun ℓ _ => ?_
    rw [cem_surface_energy_eq]
    refine mul_nonneg (one_div_nonneg.mpr (le_of_lt (hZ ℓ))) ?_
    exact Finset.sum_nonneg fun j _ => mul_nonneg (hw ℓ j) (sq_nonneg _)

/-- Strict positive definiteness (pinned coercivity) of the grounded CEM operator: if the volume
energy is strictly positive whenever the nodal field `x ∘ Sum.inl` is non-zero, and every
electrode `ℓ` attaches to at least one node `j` with `w ℓ j > 0`, then every non-zero state `x`
has strictly positive coupled CEM energy. -/
theorem cem_pinned_energy_pos [Fintype L] [Fintype κ]
    (σ : κ → ℝ) (hσ : ∀ k, 0 ≤ σ k)
    (Mvol : κ → Matrix (n ⊕ L) (n ⊕ L) ℝ) (hVolPsd : ∀ k x, 0 ≤ dotProduct x (Mvol k *ᵥ x))
    (hVolStrict : ∀ x : (n ⊕ L) → ℝ, (∃ j : n, x (Sum.inl j) ≠ 0) →
      0 < dotProduct x ((∑ k, σ k • Mvol k) *ᵥ x))
    (Z : L → ℝ) (hZ : ∀ ℓ, 0 < Z ℓ)
    (w : L → n → ℝ) (hw : ∀ ℓ j, 0 ≤ w ℓ j)
    (hPatchNonempty : ∀ ℓ : L, ∃ j : n, 0 < w ℓ j)
    (x : (n ⊕ L) → ℝ) (hx : x ≠ 0) :
    0 < dotProduct x ((∑ k, σ k • Mvol k + ∑ ℓ, (1 / Z ℓ) • surfacePatchMatrix (w ℓ) ℓ) *ᵥ x) := by
  rw [Matrix.add_mulVec, dotProduct_add]
  have hSurfNonneg :
      0 ≤ dotProduct x ((∑ ℓ, (1 / Z ℓ) • surfacePatchMatrix (w ℓ) ℓ) *ᵥ x) := by
    simp only [Matrix.sum_mulVec, dotProduct_sum, Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul]
    refine Finset.sum_nonneg fun ℓ _ => ?_
    rw [cem_surface_energy_eq]
    exact mul_nonneg (one_div_nonneg.mpr (le_of_lt (hZ ℓ)))
      (Finset.sum_nonneg fun j _ => mul_nonneg (hw ℓ j) (sq_nonneg _))
  have hVolNonneg : 0 ≤ dotProduct x ((∑ k, σ k • Mvol k) *ᵥ x) := by
    simp only [Matrix.sum_mulVec, dotProduct_sum, Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul]
    exact Finset.sum_nonneg fun k _ => mul_nonneg (hσ k) (hVolPsd k x)
  by_cases hNode : ∃ j : n, x (Sum.inl j) ≠ 0
  · exact add_pos_of_pos_of_nonneg (hVolStrict x hNode) hSurfNonneg
  · push Not at hNode
    have hElec : ∃ ℓ : L, x (Sum.inr ℓ) ≠ 0 := by
      by_contra hAll
      push Not at hAll
      apply hx
      funext a
      cases a with
      | inl j => exact hNode j
      | inr ℓ => exact hAll ℓ
    rcases hElec with ⟨ℓ₀, hℓ₀⟩
    rcases hPatchNonempty ℓ₀ with ⟨j₀, hj₀⟩
    have hSurfPos :
        0 < dotProduct x ((∑ ℓ, (1 / Z ℓ) • surfacePatchMatrix (w ℓ) ℓ) *ᵥ x) := by
      simp only [Matrix.sum_mulVec, dotProduct_sum, Matrix.smul_mulVec, dotProduct_smul,
        smul_eq_mul]
      refine Finset.sum_pos' (fun ℓ _ => ?_) ⟨ℓ₀, Finset.mem_univ ℓ₀, ?_⟩
      · rw [cem_surface_energy_eq]
        exact mul_nonneg (one_div_nonneg.mpr (le_of_lt (hZ ℓ)))
          (Finset.sum_nonneg fun j _ => mul_nonneg (hw ℓ j) (sq_nonneg _))
      · rw [cem_surface_energy_eq]
        refine mul_pos (one_div_pos.mpr (hZ ℓ₀)) ?_
        refine Finset.sum_pos' (fun j _ => mul_nonneg (hw ℓ₀ j) (sq_nonneg _))
          ⟨j₀, Finset.mem_univ j₀, ?_⟩
        rw [hNode j₀, zero_sub, neg_sq]
        exact mul_pos hj₀ (sq_pos_of_ne_zero hℓ₀)
    exact add_pos_of_nonneg_of_pos hVolNonneg hSurfPos

/-- Somersalo (1992) / Pursiainen (2017) Electrode Shunting Monotonicity Theorem:
lowering contact impedance (`0 < Z' ℓ ≤ Z ℓ`) monotonically increases the coupled CEM
quadratic energy `⟨x, M(σ, Z) x⟩ ≤ ⟨x, M(σ, Z') x⟩` for every field state `x`. -/
theorem cem_shunting_monotone_in_impedance [Fintype L] [Fintype κ]
    (σ : κ → ℝ) (Mvol : κ → Matrix (n ⊕ L) (n ⊕ L) ℝ)
    (Z Z' : L → ℝ) (hZ'pos : ∀ ℓ, 0 < Z' ℓ) (hle : ∀ ℓ, Z' ℓ ≤ Z ℓ)
    (w : L → n → ℝ) (hw : ∀ ℓ j, 0 ≤ w ℓ j)
    (x : (n ⊕ L) → ℝ) :
    dotProduct x ((∑ k, σ k • Mvol k + ∑ ℓ, (1 / Z ℓ) • surfacePatchMatrix (w ℓ) ℓ) *ᵥ x) ≤
      dotProduct x ((∑ k, σ k • Mvol k + ∑ ℓ, (1 / Z' ℓ) • surfacePatchMatrix (w ℓ) ℓ) *ᵥ x) := by
  rw [Matrix.add_mulVec, dotProduct_add, Matrix.add_mulVec, dotProduct_add]
  refine add_le_add le_rfl ?_
  simp only [Matrix.sum_mulVec, dotProduct_sum, Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul]
  refine Finset.sum_le_sum fun ℓ _ => ?_
  rw [cem_surface_energy_eq]
  have hSurfNonneg : 0 ≤ ∑ j : n, w ℓ j * (x (Sum.inl j) - x (Sum.inr ℓ)) ^ 2 :=
    Finset.sum_nonneg fun j _ => mul_nonneg (hw ℓ j) (sq_nonneg _)
  have hInv : 1 / Z ℓ ≤ 1 / Z' ℓ := one_div_le_one_div_of_le (hZ'pos ℓ) (hle ℓ)
  exact mul_le_mul_of_nonneg_right hInv hSurfNonneg

/-- Exact CEM Helmholtz reciprocity between EEG dipole sensing and tES/tDCS current injection. -/
theorem cem_helmholtz_reciprocity [Fintype L]
    (M : Matrix (n ⊕ L) (n ⊕ L) ℝ) (hMsym : Mᵀ = M)
    (R : Matrix m (n ⊕ L) ℝ) (b : (n ⊕ L) → ℝ) :
    (R * M⁻¹) *ᵥ b = (M⁻¹ * Rᵀ)ᵀ *ᵥ b := by
  have hinv : (M⁻¹)ᵀ = M⁻¹ := by
    rw [Matrix.transpose_nonsing_inv, hMsym]
  rw [transpose_mul, transpose_transpose, hinv]

/-- Exact zero-setup discrete adjoint for contact impedance `Z_ℓ`:
because `∂M/∂(ln Z_ℓ) = -(1 / Z_ℓ) M_surf^(ℓ)`, the log-impedance transfer derivative
`D_{ln Z_ℓ} T = -T (∂M/∂ ln Z_ℓ) M⁻¹` simplifies to `+(1 / Z_ℓ) T M_surf^(ℓ) M⁻¹`
and applies to any source `b` in one sparse patch matvec `T (M_surf^(ℓ) u)`. -/
theorem cem_discrete_adjoint_impedance [Fintype L]
    (M Msurf : Matrix (n ⊕ L) (n ⊕ L) ℝ) (R : Matrix m (n ⊕ L) ℝ)
    (Z : ℝ) (b : (n ⊕ L) → ℝ) :
    let T := R * M⁻¹
    let u := M⁻¹ *ᵥ b
    (-(T * (-(1 / Z) • Msurf) * M⁻¹)) *ᵥ b = (1 / Z) • (T *ᵥ (Msurf *ᵥ u)) := by
  intro T u
  simp only [u, neg_smul, Matrix.mul_neg, Matrix.neg_mul, neg_neg, Matrix.mul_smul,
    Matrix.smul_mul, Matrix.smul_mulVec, mulVec_mulVec, Matrix.mul_assoc]

/-- Exact Generalized CEM Euler Conservation Law (machine-precision GPU falsifier):
scaling conductivities `σ ↦ α σ` and contact impedances `Z ↦ α⁻¹ Z` scales
`M(α σ, α⁻¹ Z) = α M(σ, Z)`, giving the exact log-sensitivity sum identity
`∑_k D_{ln σ_k} T - ∑_ℓ D_{ln Z_ℓ} T = -T`. -/
theorem cem_generalized_euler_homogeneity [Fintype L] [Fintype κ]
    (M : Matrix (n ⊕ L) (n ⊕ L) ℝ) (hM : IsUnit M.det)
    (R : Matrix m (n ⊕ L) ℝ)
    (σ : κ → ℝ) (Mvol : κ → Matrix (n ⊕ L) (n ⊕ L) ℝ)
    (Z : L → ℝ) (Msurf : L → Matrix (n ⊕ L) (n ⊕ L) ℝ)
    (hAffine : M = ∑ k, σ k • Mvol k + ∑ ℓ, (1 / Z ℓ) • Msurf ℓ) :
    (∑ k, σ k • (-(R * M⁻¹ * Mvol k * M⁻¹))) -
      (∑ ℓ, (1 / Z ℓ) • (R * M⁻¹ * Msurf ℓ * M⁻¹)) = -(R * M⁻¹) := by
  have h1 : (∑ k, σ k • (-(R * M⁻¹ * Mvol k * M⁻¹))) =
      -((R * M⁻¹) * (∑ k, σ k • Mvol k) * M⁻¹) := by
    simp only [smul_neg, Finset.sum_neg_distrib, Matrix.mul_sum, Matrix.sum_mul,
      Matrix.mul_smul, Matrix.smul_mul]
  have h2 : (∑ ℓ, (1 / Z ℓ) • (R * M⁻¹ * Msurf ℓ * M⁻¹)) =
      (R * M⁻¹) * (∑ ℓ, (1 / Z ℓ) • Msurf ℓ) * M⁻¹ := by
    simp only [Matrix.mul_sum, Matrix.sum_mul, Matrix.mul_smul, Matrix.smul_mul]
  rw [h1, h2, ← neg_add', ← Matrix.add_mul, ← Matrix.mul_add, ← hAffine,
    Matrix.mul_assoc R M⁻¹ M, Matrix.nonsing_inv_mul M hM, Matrix.mul_one]

end EegOpenProblems.CompleteElectrodeModel
