import Mathlib
import EegOpenProblems.AdjointSensitivity
import EegOpenProblems.PodGalerkinRom

/-!
# Anisotropic 3×3 SPD Conductivity Tensor FEM: Symmetry, Coercivity, Spectral Equivalence,
# Helmholtz Reciprocity, Affine POD–Galerkin Céa Optimality & Euler Scaling

Problems `dti-white-matter-anisotropy`, `skull-anisotropy`, and `parametric-aniso-rom`
(IBB, University of Münster & Tampere University).

In realistic anisotropic human head models (DTI white-matter tensors and tangential/radial skull
compartments), each mesh element `e` carries a symmetric positive-definite `d × d` conductivity
tensor `S e` (`d = 3`) and element gradient operator `G e : Matrix d n ℝ`, assembling to
`K(S) = ∑ e, (G e)ᵀ * S e * G e`.

Machine-checked here (zero `sorry`):
* `aniso_stiffness_symm` — elementwise symmetric `S e` gives global symmetry `K(S)ᵀ = K(S)`.
* `aniso_stiffness_posSemidef` — elementwise PSD `S e` gives global PSD energy `uᵀ K(S) u ≥ 0`.
* `aniso_stiffness_coercive_of_uniform_lower` — uniform lower ellipticity `λ_min I ≼ S e`
  lifts isotropic coercivity (`α ‖u‖² ≤ uᵀ K_iso u`) to strict anisotropic coercivity
  `(λ_min * α) ‖u‖² ≤ uᵀ K(S) u` (discrete Lax–Milgram for arbitrary SPD DTI/skull tensors).
* `aniso_stiffness_upper_bound` — uniform upper ellipticity `S e ≼ λ_max I` gives
  `uᵀ K(S) u ≤ λ_max (uᵀ K_iso u)` (spectral equivalence `λ_min K_iso ≼ K(S) ≼ λ_max K_iso`).
* `aniso_helmholtz_reciprocity` — exact EEG transfer reciprocity under symmetric anisotropic `K(S)`.
* `aniso_affine_pod_projection` — parametric tensor fields `S_e(θ) = ∑ j, θ_j S_{e,j}` yield
  exact offline-online affine POD–Galerkin stiffness projection `Vᵀ K(θ) V = ∑ j, θ_j (Vᵀ K_j V)`.
* `aniso_pod_cea_optimality` — exact anisotropic energy-norm Céa optimality for POD–Galerkin
  with nonnegative parameter weights and symmetric PSD basis tensors.
* `aniso_euler_scaling_homogeneity` — scaling the entire tensor field `S ↦ c S` (`c ≠ 0`) scales
  `K(c S) = c • K(S)` and the EEG transfer matrix as `T(c S) = c⁻¹ • T(S)`.

Not checked: continuum Sobolev Poincaré–Wirtinger coercivity and DTI tensor estimation noise.
-/

open Matrix EegOpenProblems.AdjointSensitivity EegOpenProblems.PodGalerkinRom

namespace EegOpenProblems.AnisotropicTensorFem

variable {m n d eι pι r : Type*} [Fintype m] [Fintype n] [Fintype d] [Fintype eι]
  [Fintype pι] [Fintype r]

/-- Global FEM stiffness matrix assembled from element gradient operators `G e : Matrix d n ℝ`
and element conductivity tensors `S e : Matrix d d ℝ`. -/
def anisoStiffness (G : eι → Matrix d n ℝ) (S : eι → Matrix d d ℝ) : Matrix n n ℝ :=
  ∑ e : eι, (G e)ᵀ * S e * G e

/-- Isotropic unit stiffness matrix `K_iso = ∑ e, G_eᵀ * G_e` (`S e = I_d`). -/
def isoUnitStiffness [DecidableEq d] (G : eι → Matrix d n ℝ) : Matrix n n ℝ :=
  anisoStiffness G (fun _ => (1 : Matrix d d ℝ))

omit [Fintype n] in
/-- Elementwise quadratic-form decomposition of `anisoStiffness`:
`u ⬝ᵥ K(S) *ᵥ u = ∑ e, (G_e *ᵥ u) ⬝ᵥ (S_e *ᵥ (G_e *ᵥ u))`. -/
lemma aniso_energy_eq_sum [Fintype n] (G : eι → Matrix d n ℝ) (S : eι → Matrix d d ℝ)
    (u : n → ℝ) :
    u ⬝ᵥ (anisoStiffness G S *ᵥ u) =
      ∑ e : eι, (G e *ᵥ u) ⬝ᵥ (S e *ᵥ (G e *ᵥ u)) := by
  unfold anisoStiffness
  rw [Matrix.sum_mulVec, dotProduct_sum]
  refine Finset.sum_congr rfl ?_
  intro e _
  calc
    u ⬝ᵥ (((G e)ᵀ * S e * G e) *ᵥ u)
      = u ⬝ᵥ ((G e)ᵀ *ᵥ (S e *ᵥ (G e *ᵥ u))) := by
        simp only [Matrix.mulVec_mulVec, Matrix.mul_assoc]
    _ = (u ᵥ* (G e)ᵀ) ⬝ᵥ (S e *ᵥ (G e *ᵥ u)) := by
        rw [Matrix.dotProduct_mulVec]
    _ = (G e *ᵥ u) ⬝ᵥ (S e *ᵥ (G e *ᵥ u)) := by
        rw [Matrix.vecMul_transpose]

omit [Fintype m] [Fintype n] [Fintype pι] [Fintype r] in
/-- Symmetry of the global anisotropic stiffness matrix whenever every element tensor is
symmetric. -/
theorem aniso_stiffness_symm (G : eι → Matrix d n ℝ) (S : eι → Matrix d d ℝ)
    (hSym : ∀ e : eι, (S e)ᵀ = S e) :
    (anisoStiffness G S)ᵀ = anisoStiffness G S := by
  unfold anisoStiffness
  rw [Matrix.transpose_sum]
  refine Finset.sum_congr rfl ?_
  intro e _
  simp only [transpose_mul, transpose_transpose, hSym e, Matrix.mul_assoc]

omit [Fintype m] [Fintype pι] [Fintype r] in
/-- Positive semidefiniteness of the anisotropic stiffness energy whenever every element tensor
is positive semidefinite. -/
theorem aniso_stiffness_posSemidef (G : eι → Matrix d n ℝ) (S : eι → Matrix d d ℝ)
    (hPsd : ∀ (e : eι) (g : d → ℝ), 0 ≤ g ⬝ᵥ (S e *ᵥ g)) (u : n → ℝ) :
    0 ≤ u ⬝ᵥ (anisoStiffness G S *ᵥ u) := by
  rw [aniso_energy_eq_sum]
  exact Finset.sum_nonneg (fun e _ => hPsd e (G e *ᵥ u))

omit [Fintype m] [Fintype pι] [Fintype r] in
/-- Uniform lower ellipticity (`λ_min (g ⬝ᵥ g) ≤ g ⬝ᵥ S_e *ᵥ g`) dominates the isotropic energy
and lifts isotropic coercivity (`α (u ⬝ᵥ u) ≤ u ⬝ᵥ K_iso *ᵥ u`) to strict anisotropic coercivity
`(λ_min * α) (u ⬝ᵥ u) ≤ u ⬝ᵥ K(S) *ᵥ u`. -/
theorem aniso_stiffness_coercive_of_uniform_lower [DecidableEq d]
    (G : eι → Matrix d n ℝ) (S : eι → Matrix d d ℝ)
    (lamMin α : ℝ) (hLam : 0 ≤ lamMin)
    (hLower : ∀ (e : eι) (g : d → ℝ), lamMin * (g ⬝ᵥ g) ≤ g ⬝ᵥ (S e *ᵥ g))
    (hIsoCoerc : ∀ u : n → ℝ, α * (u ⬝ᵥ u) ≤ u ⬝ᵥ (isoUnitStiffness G *ᵥ u))
    (u : n → ℝ) :
    lamMin * (u ⬝ᵥ (isoUnitStiffness G *ᵥ u)) ≤ u ⬝ᵥ (anisoStiffness G S *ᵥ u) ∧
      (lamMin * α) * (u ⬝ᵥ u) ≤ u ⬝ᵥ (anisoStiffness G S *ᵥ u) := by
  have hdom : lamMin * (u ⬝ᵥ (isoUnitStiffness G *ᵥ u)) ≤ u ⬝ᵥ (anisoStiffness G S *ᵥ u) := by
    rw [isoUnitStiffness, aniso_energy_eq_sum, aniso_energy_eq_sum, Finset.mul_sum]
    refine Finset.sum_le_sum ?_
    intro e _
    simpa [Matrix.one_mulVec] using hLower e (G e *ᵥ u)
  refine ⟨hdom, ?_⟩
  have h1 : lamMin * (α * (u ⬝ᵥ u)) ≤ lamMin * (u ⬝ᵥ (isoUnitStiffness G *ᵥ u)) :=
    mul_le_mul_of_nonneg_left (hIsoCoerc u) hLam
  linarith [mul_assoc lamMin α (u ⬝ᵥ u)]

omit [Fintype m] [Fintype pι] [Fintype r] in
/-- Uniform upper ellipticity (`g ⬝ᵥ S_e *ᵥ g ≤ λ_max (g ⬝ᵥ g)`) bounds the anisotropic energy
above by `λ_max` times the isotropic energy (spectral equivalence for AMG preconditioning). -/
theorem aniso_stiffness_upper_bound [DecidableEq d]
    (G : eι → Matrix d n ℝ) (S : eι → Matrix d d ℝ)
    (lamMax : ℝ)
    (hUpper : ∀ (e : eι) (g : d → ℝ), g ⬝ᵥ (S e *ᵥ g) ≤ lamMax * (g ⬝ᵥ g))
    (u : n → ℝ) :
    u ⬝ᵥ (anisoStiffness G S *ᵥ u) ≤ lamMax * (u ⬝ᵥ (isoUnitStiffness G *ᵥ u)) := by
  rw [isoUnitStiffness, aniso_energy_eq_sum, aniso_energy_eq_sum, Finset.mul_sum]
  refine Finset.sum_le_sum ?_
  intro e _
  simpa [Matrix.one_mulVec] using hUpper e (G e *ᵥ u)

omit [Fintype m] [Fintype pι] [Fintype r] in
/-- Exact Helmholtz reciprocity for anisotropic symmetric invertible FEM stiffness matrices. -/
theorem aniso_helmholtz_reciprocity [DecidableEq n]
    (G : eι → Matrix d n ℝ) (S : eι → Matrix d d ℝ)
    (hSym : ∀ e : eι, (S e)ᵀ = S e)
    (R : Matrix m n ℝ) (b : n → ℝ) :
    let K := anisoStiffness G S
    (R * K⁻¹) *ᵥ b = (K⁻¹ * Rᵀ)ᵀ *ᵥ b :=
  helmholtz_reciprocity (anisoStiffness G S) (aniso_stiffness_symm G S hSym) R b

omit [Fintype m] [Fintype r] in
/-- Exact offline-online affine stiffness decomposition and POD–Galerkin projection for parametric
anisotropic tensor fields `S_e(θ) = ∑ j, θ_j • S_{e,j}` (e.g. DTI axial/radial WM + skull). -/
theorem aniso_affine_pod_projection (G : eι → Matrix d n ℝ)
    (θ : pι → ℝ) (Sbasis : pι → eι → Matrix d d ℝ) (V : Matrix n r ℝ) :
    anisoStiffness G (fun e => ∑ j : pι, θ j • Sbasis j e) =
        ∑ j : pι, θ j • anisoStiffness G (Sbasis j) ∧
      Vᵀ * anisoStiffness G (fun e => ∑ j : pι, θ j • Sbasis j e) * V =
        ∑ j : pι, θ j • (Vᵀ * anisoStiffness G (Sbasis j) * V) := by
  have hAff : anisoStiffness G (fun e => ∑ j : pι, θ j • Sbasis j e) =
      ∑ j : pι, θ j • anisoStiffness G (Sbasis j) := by
    unfold anisoStiffness
    simp only [Matrix.mul_sum, Matrix.sum_mul, Matrix.mul_smul, Matrix.smul_mul, Finset.smul_sum]
    exact Finset.sum_comm
  refine ⟨hAff, ?_⟩
  rw [hAff]
  exact pod_affine_stiffness_proj V θ (fun j => anisoStiffness G (Sbasis j))

omit [Fintype m] in
/-- Exact Céa energy-norm optimality for the parametric anisotropic POD–Galerkin reduced model:
whenever `θ_j ≥ 0` and every basis tensor `S_{e,j}` is symmetric PSD, the reduced solution `V *ᵥ a`
minimizes the anisotropic energy error `(u - V w)ᵀ K(θ) (u - V w)` over all `w ∈ ℝ^r`. -/
theorem aniso_pod_cea_optimality (G : eι → Matrix d n ℝ)
    (θ : pι → ℝ) (hθ : ∀ j : pι, 0 ≤ θ j)
    (Sbasis : pι → eι → Matrix d d ℝ)
    (hSym : ∀ (j : pι) (e : eι), (Sbasis j e)ᵀ = Sbasis j e)
    (hPsd : ∀ (j : pι) (e : eι) (g : d → ℝ), 0 ≤ g ⬝ᵥ (Sbasis j e *ᵥ g))
    (V : Matrix n r ℝ) (u b : n → ℝ) (a w : r → ℝ)
    (hFull : anisoStiffness G (fun e => ∑ j : pι, θ j • Sbasis j e) *ᵥ u = b)
    (hRom : (Vᵀ * anisoStiffness G (fun e => ∑ j : pι, θ j • Sbasis j e) * V) *ᵥ a = Vᵀ *ᵥ b) :
    let K := anisoStiffness G (fun e => ∑ j : pι, θ j • Sbasis j e)
    (u - V *ᵥ a) ⬝ᵥ (K *ᵥ (u - V *ᵥ a)) ≤ (u - V *ᵥ w) ⬝ᵥ (K *ᵥ (u - V *ᵥ w)) := by
  have hSymSum : ∀ e : eι, (∑ j : pι, θ j • Sbasis j e)ᵀ = ∑ j : pι, θ j • Sbasis j e := by
    intro e
    rw [Matrix.transpose_sum]
    refine Finset.sum_congr rfl ?_
    intro j _
    rw [transpose_smul, hSym j e]
  have hPsdSum : ∀ (e : eι) (g : d → ℝ), 0 ≤ g ⬝ᵥ ((∑ j : pι, θ j • Sbasis j e) *ᵥ g) := by
    intro e g
    rw [Matrix.sum_mulVec, dotProduct_sum]
    refine Finset.sum_nonneg ?_
    intro j _
    rw [Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul]
    exact mul_nonneg (hθ j) (hPsd j e g)
  exact pod_cea_optimality
    (anisoStiffness G (fun e => ∑ j : pι, θ j • Sbasis j e))
    (aniso_stiffness_symm G _ hSymSum)
    (aniso_stiffness_posSemidef G _ hPsdSum)
    V u b a w hFull hRom

omit [Fintype m] [Fintype pι] [Fintype r] in
/-- Exact degree-`(-1)` Euler scaling homogeneity for full `3×3` anisotropic conductivity tensor
fields: scaling every tensor `S_e ↦ c • S_e` (`c ≠ 0`) scales `K(c S) = c • K(S)` and scales the
EEG transfer matrix `R * K(c S)⁻¹ = c⁻¹ • (R * K(S)⁻¹)`. -/
theorem aniso_euler_scaling_homogeneity [DecidableEq n]
    (G : eι → Matrix d n ℝ) (S : eι → Matrix d d ℝ)
    (hK : IsUnit (anisoStiffness G S).det)
    (R : Matrix m n ℝ) {c : ℝ} (hc : c ≠ 0) :
    anisoStiffness G (fun e => c • S e) = c • anisoStiffness G S ∧
      R * (anisoStiffness G (fun e => c • S e))⁻¹ = c⁻¹ • (R * (anisoStiffness G S)⁻¹) := by
  have hKscale : anisoStiffness G (fun e => c • S e) = c • anisoStiffness G S := by
    unfold anisoStiffness
    simp only [Matrix.mul_smul, Matrix.smul_mul, Finset.smul_sum]
  refine ⟨hKscale, ?_⟩
  rw [hKscale]
  set K := anisoStiffness G S
  have hinv : (c • K)⁻¹ = c⁻¹ • K⁻¹ := by
    have hmul : (c⁻¹ • K⁻¹) * (c • K) = (1 : Matrix n n ℝ) := by
      rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, inv_mul_cancel₀ hc, one_smul,
        Matrix.nonsing_inv_mul K hK]
    have hdet : IsUnit (c • K).det := by
      rw [Matrix.det_smul]
      exact (IsUnit.mk0 c hc).pow (Fintype.card n) |>.mul hK
    calc
      (c • K)⁻¹ = (1 : Matrix n n ℝ) * (c • K)⁻¹ := (Matrix.one_mul _).symm
      _ = ((c⁻¹ • K⁻¹) * (c • K)) * (c • K)⁻¹ := by rw [hmul]
      _ = (c⁻¹ • K⁻¹) * ((c • K) * (c • K)⁻¹) := Matrix.mul_assoc _ _ _
      _ = c⁻¹ • K⁻¹ := by rw [Matrix.mul_nonsing_inv (c • K) hdet, Matrix.mul_one]
  rw [hinv, Matrix.mul_smul]

end EegOpenProblems.AnisotropicTensorFem
