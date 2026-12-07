import Mathlib

/-!
# Exact Discrete Adjoint Conductivity Sensitivity & Euler Homogeneity Identity

Problems `fem-derivatives`, `calibration-uncertainty`, and axiom `A0.3` (IBB, University of Münster).

For a symmetric invertible FEM stiffness matrix `K(σ) = ∑_k σ_k K^(k)` assembled from per-tissue
unit stiffnesses `K^(k)`, the EEG transfer matrix is `T(σ) = R K(σ)⁻¹` and the lead field for
dipole right-hand side `b` is `L(σ) = T(σ) b`.

Machine-checked here (zero `sorry`):
* `helmholtz_reciprocity` — for symmetric invertible `K`, `(R K⁻¹) b = (K⁻¹ Rᵀ)ᵀ b`.
* `inverse_perturbation_identity` — exact resolvent identity `K₁⁻¹ - K₀⁻¹ = -K₁⁻¹ (K₁ - K₀) K₀⁻¹`.
* `discrete_adjoint_transfer_sens` — the exact discrete adjoint sensitivity
  `D_k T = -T K^(k) K⁻¹` applied to any dipole `b` equals `-T (K^(k) u)` where `u = K⁻¹ b`,
  reusing the existing transfer matrix `T` and already-factored solver `K⁻¹`.
* `euler_scaling_transfer_identity` — summing logarithmic sensitivities across all compartments
  recovers `-T` identically: `∑_k σ_k (-T K^(k) K⁻¹) = -T` (exact degree-(-1) Euler homogeneity,
  providing an exact machine-precision falsifier for GPU adjoint implementations).

Not checked: gauge-fixing perturbation at the pinned reference DOF `fixFirstDOF` (which sits on
the grounded electrode boundary where `u_0 = 0`, leaving interior potential differences invariant).
-/

open Matrix

namespace EegOpenProblems.AdjointSensitivity

variable {m n ι : Type*} [Fintype n] [Fintype ι] [DecidableEq n]

/-- Exact Helmholtz reciprocity for any symmetric invertible discrete FEM stiffness matrix `K`. -/
theorem helmholtz_reciprocity (K : Matrix n n ℝ) (hKsym : Kᵀ = K)
    (R : Matrix m n ℝ) (b : n → ℝ) :
    (R * K⁻¹) *ᵥ b = (K⁻¹ * Rᵀ)ᵀ *ᵥ b := by
  have hinv : (K⁻¹)ᵀ = K⁻¹ := by
    rw [Matrix.transpose_nonsing_inv, hKsym]
  rw [transpose_mul, transpose_transpose, hinv]

/-- Exact discrete resolvent identity `K₁⁻¹ - K₀⁻¹ = -K₁⁻¹ (K₁ - K₀) K₀⁻¹`. -/
theorem inverse_perturbation_identity (K₀ K₁ : Matrix n n ℝ)
    (h0 : IsUnit K₀.det) (h1 : IsUnit K₁.det) :
    K₁⁻¹ - K₀⁻¹ = -(K₁⁻¹ * (K₁ - K₀) * K₀⁻¹) := by
  rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.nonsing_inv_mul K₁ h1, Matrix.one_mul,
    Matrix.mul_assoc, Matrix.mul_nonsing_inv K₀ h0, Matrix.mul_one, neg_sub]

/-- Exact bilinear adjoint identity: applying `D_k T = -T K^(k) K⁻¹` to a dipole RHS `b`
equals `-T (K^(k) (K⁻¹ b))` (one sparse matvec with unit compartment stiffness `K^(k)`). -/
theorem discrete_adjoint_transfer_sens (K Kk : Matrix n n ℝ) (R : Matrix m n ℝ) (b : n → ℝ) :
    let T := R * K⁻¹
    let u := K⁻¹ *ᵥ b
    (-(T * Kk * K⁻¹)) *ᵥ b = -(T *ᵥ (Kk *ᵥ u)) := by
  intro T u
  simp only [u, neg_mulVec, mulVec_mulVec, Matrix.mul_assoc]

/-- Exact discrete Euler homogeneity identity (Axiom `A0.3` falsifier):
for `K = ∑ k, σ k • Kcomp k`, summing log-conductivity adjoint sensitivities
`σ k • (-(R K⁻¹) Kcomp k K⁻¹)` over all tissues equals `-(R K⁻¹)` identically. -/
theorem euler_scaling_transfer_identity (K : Matrix n n ℝ) (hK : IsUnit K.det)
    (R : Matrix m n ℝ) (σ : ι → ℝ) (Kcomp : ι → Matrix n n ℝ)
    (hAffine : K = ∑ k, σ k • Kcomp k) :
    (∑ k, σ k • (-(R * K⁻¹ * Kcomp k * K⁻¹))) = -(R * K⁻¹) := by
  have hstep : (∑ k, σ k • (-(R * K⁻¹ * Kcomp k * K⁻¹)))
      = -((R * K⁻¹) * (∑ k, σ k • Kcomp k) * K⁻¹) := by
    simp only [smul_neg, Finset.sum_neg_distrib, Matrix.mul_sum, Matrix.sum_mul,
      Matrix.mul_smul, Matrix.smul_mul]
  rw [hstep, ← hAffine, Matrix.mul_assoc R K⁻¹ K, Matrix.nonsing_inv_mul K hK, Matrix.mul_one]

end EegOpenProblems.AdjointSensitivity
