import Mathlib
import EegOpenProblems.NuisanceInformation

/-!
# Linear-Gaussian Fisher Information & Cramér-Rao Lower Bound (Slepian-Bangs / Gauss-Markov)

Bridges `EegOpenProblems.NuisanceInformation` (Schur-complement nuisance superadditivity) to
exact finite-sample estimation bounds for simultaneous EEG + Triaxial OPM-MEG conductivity
calibration (`Campaign F` & `Wave 3A`).

Machine-checked here (zero `sorry`):
* `linear_gaussian_fisher_psd` — for `Ω = Cᵀ C`, the Fisher matrix `F = Jᵀ Ω J` is symmetric PSD
  with `vᵀ F v = ‖C J v‖² ≥ 0`.
* `linear_gaussian_joint_fisher_additive` — stacking independent modalities `(J₁, Ω₁)` and
  `(J₂, Ω₂)` yields exact additive Fisher information `J₁ᵀ Ω₁ J₁ + J₂ᵀ Ω₂ J₂`.
* `gauss_markov_crlb_loewner` — for ANY linear unbiased estimator `T` (`T J = 1`) under SPD noise
  covariance `Σ = Aᵀ A` (`Σ * Ω = 1`, `Finv * (Jᵀ Ω J) = 1`), `vᵀ F⁻¹ v ≤ vᵀ (T Σ Tᵀ) v` for all
  `v ∈ ℝ^p`.
* `crlb_joint_emeg_scalar_tighter` — direct bridge to `Nuisance.efficientInfo_superadditive_qf`:
  joint simultaneous EMEG strictly tightens (never degrades) the Cramér-Rao variance floor
  relative to the sum of single-modality EEG and MEG efficient informations.
-/

open Matrix

namespace EegOpenProblems.GaussianCrlb

variable {m m₁ m₂ p q : Type*} [Fintype m] [Fintype m₁] [Fintype m₂] [Fintype p] [Fintype q]

/-- For a factored precision matrix `Ω = Cᵀ C`, the linear-Gaussian Fisher matrix `F = Jᵀ Ω J`
has nonnegative quadratic form `vᵀ F v = (C J v) ⬝ᵥ (C J v) ≥ 0`. -/
theorem linear_gaussian_fisher_psd
    (J : Matrix m p ℝ) (C : Matrix m m ℝ) (v : p → ℝ) :
    0 ≤ dotProduct v ((Jᵀ * (Cᵀ * C) * J) *ᵥ v) := by
  have h : dotProduct v ((Jᵀ * (Cᵀ * C) * J) *ᵥ v) =
      dotProduct ((C * J) *ᵥ v) ((C * J) *ᵥ v) := by
    have hmul : Jᵀ * (Cᵀ * C) * J = (C * J)ᵀ * (C * J) := by
      simp only [Matrix.transpose_mul, Matrix.mul_assoc]
    rw [hmul, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]
  rw [h]
  exact Finset.sum_nonneg (fun i _ => mul_self_nonneg (((C * J) *ᵥ v) i))

omit [Fintype p] in
/-- Stacking two independent Gaussian modalities `y₁ = J₁ θ + ε₁` (precision `Ω₁`) and
`y₂ = J₂ θ + ε₂` (precision `Ω₂`) produces exact additive Fisher information
`Jᵀ Ω J = J₁ᵀ Ω₁ J₁ + J₂ᵀ Ω₂ J₂`. -/
theorem linear_gaussian_joint_fisher_additive
    (J₁ : Matrix m₁ p ℝ) (J₂ : Matrix m₂ p ℝ)
    (Ω₁ : Matrix m₁ m₁ ℝ) (Ω₂ : Matrix m₂ m₂ ℝ) :
    (Matrix.fromBlocks J₁ (0 : Matrix m₁ Empty ℝ) J₂ (0 : Matrix m₂ Empty ℝ))ᵀ *
      Matrix.fromBlocks Ω₁ 0 0 Ω₂ *
      Matrix.fromBlocks J₁ (0 : Matrix m₁ Empty ℝ) J₂ (0 : Matrix m₂ Empty ℝ) =
    Matrix.fromBlocks (J₁ᵀ * Ω₁ * J₁ + J₂ᵀ * Ω₂ * J₂) 0 0 0 := by
  ext i j
  cases i <;> cases j <;>
    simp [Matrix.fromBlocks_transpose, Matrix.fromBlocks_multiply, Matrix.mul_assoc]

/-- Exact Finite-Sample Cramér-Rao / Gauss-Markov Matrix Lower Bound:
for any linear unbiased estimator `T : Matrix p m ℝ` (`T * J = 1`) under noise covariance
`Σ = Aᵀ * A` with symmetric inverse `Ω` (`Σ * Ω = 1`, `Ωᵀ = Ω`) and symmetric inverse Fisher
`Finv` (`Finv * (Jᵀ * Ω * J) = 1`, `Finvᵀ = Finv`), the estimator covariance dominates `Finv`
in the Loewner PSD order: `vᵀ F⁻¹ v ≤ vᵀ (T Σ Tᵀ) v` for every direction `v ∈ ℝ^p`. -/
theorem gauss_markov_crlb_loewner
    [DecidableEq m] [DecidableEq p]
    (J : Matrix m p ℝ) (A Ω : Matrix m m ℝ) (Finv : Matrix p p ℝ) (T : Matrix p m ℝ)
    (hΩ_sym : Ωᵀ = Ω) (hSigΩ : (Aᵀ * A) * Ω = 1)
    (hFinv_sym : Finvᵀ = Finv) (hFinv : Finv * (Jᵀ * Ω * J) = 1)
    (hUnbiased : T * J = 1) (v : p → ℝ) :
    dotProduct v (Finv *ᵥ v) ≤ dotProduct v ((T * (Aᵀ * A) * Tᵀ) *ᵥ v) := by
  set Sig : Matrix m m ℝ := Aᵀ * A
  set G : Matrix p m ℝ := Finv * Jᵀ * Ω
  set D : Matrix p m ℝ := T - G
  have hSig_sym : Sigᵀ = Sig := by
    simp only [Sig, Matrix.transpose_mul, Matrix.transpose_transpose]
  have hΩSig : Ω * Sig = 1 := by
    have ht := congrArg Matrix.transpose hSigΩ
    simpa only [Matrix.transpose_mul, Matrix.transpose_one, hΩ_sym, hSig_sym] using ht
  have hGJ : G * J = 1 := by
    unfold G
    simpa only [Matrix.mul_assoc] using hFinv
  have hDJ : D * J = 0 := by
    unfold D
    rw [Matrix.sub_mul, hUnbiased, hGJ, sub_self]
  have hGSigGt : G * Sig * Gᵀ = Finv := by
    unfold G
    calc
      (Finv * Jᵀ * Ω) * Sig * (Finv * Jᵀ * Ω)ᵀ
        = Finv * Jᵀ * (Ω * Sig) * (Ωᵀ * J * Finvᵀ) := by
          simp only [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
      _ = (Finv * (Jᵀ * Ω * J)) * Finv := by
          rw [hΩSig, Matrix.mul_one, hΩ_sym, hFinv_sym]
          simp only [Matrix.mul_assoc]
      _ = Finv := by rw [hFinv, Matrix.one_mul]
  have hDSigGt : D * Sig * Gᵀ = 0 := by
    unfold G
    calc
      D * Sig * (Finv * Jᵀ * Ω)ᵀ
        = D * (Sig * Ω) * J * Finv := by
          simp only [Matrix.transpose_mul, Matrix.transpose_transpose, hΩ_sym, hFinv_sym,
            Matrix.mul_assoc]
      _ = (D * J) * Finv := by rw [hSigΩ, Matrix.mul_one]
      _ = 0 := by rw [hDJ, Matrix.zero_mul]
  have hGSigDt : G * Sig * Dᵀ = 0 := by
    have ht := congrArg Matrix.transpose hDSigGt
    simpa only [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.transpose_zero,
      hSig_sym, Matrix.mul_assoc] using ht
  have hT_eq : T = G + D := by
    unfold D
    abel
  have hDecomp : T * Sig * Tᵀ = Finv + (A * Dᵀ)ᵀ * (A * Dᵀ) := by
    conv_lhs => rw [hT_eq]
    rw [Matrix.transpose_add, Matrix.add_mul, Matrix.mul_add, Matrix.add_mul, Matrix.add_mul,
      hGSigGt, hDSigGt, hGSigDt, add_zero, zero_add]
    have hDSigDt : D * Sig * Dᵀ = (A * Dᵀ)ᵀ * (A * Dᵀ) := by
      simp only [Sig, Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
    rw [hDSigDt]
  have hQuad_nonneg : 0 ≤ dotProduct v (((A * Dᵀ)ᵀ * (A * Dᵀ)) *ᵥ v) := by
    have hq : dotProduct v (((A * Dᵀ)ᵀ * (A * Dᵀ)) *ᵥ v) =
        dotProduct ((A * Dᵀ) *ᵥ v) ((A * Dᵀ) *ᵥ v) := by
      rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]
    rw [hq]
    exact Finset.sum_nonneg (fun i _ => mul_self_nonneg (((A * Dᵀ) *ᵥ v) i))
  rw [hDecomp, Matrix.add_mulVec, dotProduct_add]
  linarith

/-- Direct Cramér-Rao bridge to `EegOpenProblems.Nuisance.efficientInfo_superadditive_qf`:
pooling two independent modalities (e.g., simultaneous EEG + Triaxial OPM-MEG) yields a
Cramér-Rao variance lower bound strictly tighter than or equal to the reciprocal of the sum of
individual efficient informations whenever the combined information is positive. -/
theorem crlb_joint_emeg_scalar_tighter
    [DecidableEq q]
    {Dn₁ Dn₂ : Matrix q q ℝ} (hD₁ : Dn₁.PosDef) (hD₂ : Dn₂.PosDef)
    (B₁ B₂ : Matrix q p ℝ) (A₁ A₂ : Matrix p p ℝ) (y : p → ℝ)
    (hpos : 0 < EegOpenProblems.Nuisance.qf (EegOpenProblems.Nuisance.efficientInfo Dn₁ B₁ A₁) y +
      EegOpenProblems.Nuisance.qf (EegOpenProblems.Nuisance.efficientInfo Dn₂ B₂ A₂) y) :
    1 / EegOpenProblems.Nuisance.qf
        (EegOpenProblems.Nuisance.efficientInfo (Dn₁ + Dn₂) (B₁ + B₂) (A₁ + A₂)) y ≤
      1 / (EegOpenProblems.Nuisance.qf (EegOpenProblems.Nuisance.efficientInfo Dn₁ B₁ A₁) y +
        EegOpenProblems.Nuisance.qf (EegOpenProblems.Nuisance.efficientInfo Dn₂ B₂ A₂) y) :=
  one_div_le_one_div_of_le hpos
    (EegOpenProblems.Nuisance.efficientInfo_superadditive_qf hD₁ hD₂ B₁ B₂ A₁ A₂ y)

end EegOpenProblems.GaussianCrlb
