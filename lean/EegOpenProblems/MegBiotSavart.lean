import Mathlib

/-!
# MEG / OPM-MEG Biot-Savart Transfer, Global Scale Invariance, Discrete Adjoint & Sarvas Silence

Problems `fem-derivatives`, `opm-orientation`, `skull-bound`, and Axiom `A0.3`
(IBB, University of Münster & Tampere University).

For a symmetric invertible P1 FEM stiffness matrix `K(σ) = ∑_k σ_k K^(k)` and a Biot-Savart
secondary magnetic-field RHS matrix `S(σ) = ∑_k σ_k S^(k)` (piecewise-constant `σ ∇u` integrated
against `(x_c - y) / ‖x_c - y‖³`), the MEG transfer matrix is `T_MEG(σ) = S(σ) K(σ)⁻¹` and the
secondary magnetic field for dipole RHS `b` is `B_sec = T_MEG(σ) b`.

Machine-checked here (zero `sorry`):
* `meg_transfer_reciprocity` — for symmetric `K`, `(S K⁻¹) b = (K⁻¹ Sᵀ)ᵀ b`.
* `meg_global_scale_invariance` — exact degree-0 homogeneity under global conductivity scaling
  `σ ↦ c σ` (`c ≠ 0`): `(c • S) (c • K)⁻¹ = S K⁻¹` (unlike EEG's degree `(-1)` scaling).
* `meg_discrete_adjoint_perturbation` — exact finite-perturbation identity
  `S₁ K₁⁻¹ - S₀ K₀⁻¹ = ((S₁ - S₀) - (S₀ K₀⁻¹) (K₁ - K₀)) K₁⁻¹`, whose first-order limit is the
  zero-setup discrete adjoint `D_k T_MEG = (S^(k) - T_MEG K^(k)) K⁻¹`.
* `meg_euler_zero_homogeneity` — exact degree-0 Euler homogeneity falsifier for GPU MEG adjoints:
  `∑_k σ_k ((S^(k) - (S K⁻¹) K^(k)) K⁻¹) = 0`.
* `sarvas_radial_dipole_silent` — exact 3D cross-product identity proving both `(α r₀) × r₀ = 0`
  (Sarvas spherical MEG silence for radial dipoles) and `((α r₀) × (r_c - r₀)) · r_c = 0`
  (primary radial Biot-Savart silence).
-/

open Matrix

namespace EegOpenProblems.MegBiotSavart

variable {m n ι : Type*} [Fintype n] [Fintype ι] [DecidableEq n]

/-- Exact discrete Biot-Savart transfer reciprocity for symmetric invertible `K`. -/
theorem meg_transfer_reciprocity (K : Matrix n n ℝ) (hKsym : Kᵀ = K)
    (S : Matrix m n ℝ) (b : n → ℝ) :
    (S * K⁻¹) *ᵥ b = (K⁻¹ * Sᵀ)ᵀ *ᵥ b := by
  have hinv : (K⁻¹)ᵀ = K⁻¹ := by
    rw [Matrix.transpose_nonsing_inv, hKsym]
  rw [transpose_mul, transpose_transpose, hinv]

/-- Exact MEG global conductivity scale invariance (Axiom `A0.3`, degree-0 homogeneity):
scaling every tissue conductivity by `c ≠ 0` leaves `T_MEG = S K⁻¹` identically unchanged. -/
theorem meg_global_scale_invariance (K : Matrix n n ℝ) (hK : IsUnit K.det)
    (S : Matrix m n ℝ) (c : ℝ) (hc : c ≠ 0) :
    (c • S) * (c • K)⁻¹ = S * K⁻¹ := by
  have hInvSmul : (c • K)⁻¹ = c⁻¹ • K⁻¹ := by
    apply Matrix.inv_eq_right_inv
    rw [Matrix.mul_smul, Matrix.smul_mul, smul_smul, inv_mul_cancel₀ hc, one_smul,
      Matrix.mul_nonsing_inv K hK]
  rw [hInvSmul, Matrix.smul_mul, Matrix.mul_smul, smul_smul, mul_inv_cancel₀ hc, one_smul]

/-- Exact discrete MEG transfer perturbation identity yielding the zero-setup discrete adjoint
`D_k T_MEG = (S^(k) - T_MEG K^(k)) K⁻¹` in the first-order limit `K₁ → K₀, S₁ → S₀`. -/
theorem meg_discrete_adjoint_perturbation (K₀ K₁ : Matrix n n ℝ)
    (h0 : IsUnit K₀.det) (h1 : IsUnit K₁.det)
    (S₀ S₁ : Matrix m n ℝ) :
    S₁ * K₁⁻¹ - S₀ * K₀⁻¹ = ((S₁ - S₀) - (S₀ * K₀⁻¹) * (K₁ - K₀)) * K₁⁻¹ := by
  rw [Matrix.sub_mul, Matrix.sub_mul, Matrix.mul_sub, Matrix.sub_mul]
  rw [Matrix.mul_assoc (S₀ * K₀⁻¹) K₁ K₁⁻¹, Matrix.mul_nonsing_inv K₁ h1, Matrix.mul_one]
  rw [Matrix.mul_assoc S₀ K₀⁻¹ K₀, Matrix.nonsing_inv_mul K₀ h0, Matrix.mul_one]
  abel

/-- Exact degree-0 discrete Euler homogeneity identity for MEG transfer adjoints:
for affine `K = ∑ k, σ k • Kcomp k` and `S = ∑ k, σ k • Scomp k`, summing log-conductivity
MEG adjoint sensitivities `σ k • ((Scomp k - (S K⁻¹) Kcomp k) K⁻¹)` vanishes identically. -/
theorem meg_euler_zero_homogeneity (K : Matrix n n ℝ) (hK : IsUnit K.det)
    (S : Matrix m n ℝ) (σ : ι → ℝ) (Kcomp : ι → Matrix n n ℝ) (Scomp : ι → Matrix m n ℝ)
    (hKAffine : K = ∑ k, σ k • Kcomp k)
    (hSAffine : S = ∑ k, σ k • Scomp k) :
    (∑ k, σ k • ((Scomp k - (S * K⁻¹) * Kcomp k) * K⁻¹)) = 0 := by
  have hstep :
      (∑ k, σ k • ((Scomp k - (S * K⁻¹) * Kcomp k) * K⁻¹))
        = ((∑ k, σ k • Scomp k) - (S * K⁻¹) * (∑ k, σ k • Kcomp k)) * K⁻¹ := by
    simp only [Matrix.sub_mul, smul_sub, Finset.sum_sub_distrib, Matrix.sum_mul, Matrix.mul_sum,
      Matrix.smul_mul, Matrix.mul_smul]
  rw [hstep, ← hSAffine, ← hKAffine, Matrix.mul_assoc S K⁻¹ K, Matrix.nonsing_inv_mul K hK,
    Matrix.mul_one, sub_self, Matrix.zero_mul]

/-- Explicit 3D cross product on `Fin 3 → ℝ`. -/
def cross3 (a b : Fin 3 → ℝ) : Fin 3 → ℝ :=
  ![a 1 * b 2 - a 2 * b 1, a 2 * b 0 - a 0 * b 2, a 0 * b 1 - a 1 * b 0]

/-- Exact 3D Sarvas (1987) radial-dipole silence identities:
1. `(α r₀) × r₀ = 0` (so the entire Sarvas spherical MEG field vanishes everywhere), and
2. `((α r₀) × (r_c - r₀)) · r_c = 0` (primary Biot-Savart radial component also vanishes). -/
theorem sarvas_radial_dipole_silent (r₀ r_c : Fin 3 → ℝ) (α : ℝ) :
    cross3 (α • r₀) r₀ = 0 ∧ (cross3 (α • r₀) (r_c - r₀)) ⬝ᵥ r_c = 0 := by
  constructor
  · ext i
    fin_cases i <;> simp [cross3] <;> ring
  · simp [cross3, dotProduct, Fin.sum_univ_three]
    ring

end EegOpenProblems.MegBiotSavart
