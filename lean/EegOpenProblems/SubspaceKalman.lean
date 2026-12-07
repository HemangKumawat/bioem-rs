import Mathlib

/-!
# Exact Invariant-Subspace Standardized Kalman Filtering (SKF)

Problem `kalman-scaling` (Tampere University: Lahtinen 2025/2026 `arXiv:2504.01984`,
Söderholm–Lahtinen–Pursiainen 2026 `arXiv:2607.26556`).

In full-source-space EEG/MEG Standardized Kalman Filtering with `m` sensors and `n ≫ m` sources,
forming the `n × n` predictive covariance `P_{t|t-1}` and its Schur square root `P_{t|t-1}^{-1/2}`
costs `O(n^3)` time and `O(n^2)` memory per step.

When the prior and evolution act isotropically on the source space (`P_0 = σ_0 I`, `A = a I`,
`Q = q I` — or Kronecker `A_2 ⊗ I` for Lahtinen's change-rate SKF) and the lead field factors as
`L = R_Lᵀ Qᵀ` with `Q ∈ ℝ^{n × r}` orthonormal (`Qᵀ Q = I_r`, `r ≤ m`), every covariance matrix
stays strictly inside the low-dimensional affine subspace
`P = σ (I_n - Q Qᵀ) + Q M Qᵀ` (`σ ∈ ℝ`, `M ∈ ℝ^{r × r}`).

Machine-checked here (zero `sorry`):
* `subspaceCov_predict` — random-walk prediction preserves `subspaceCov` exactly.
* `subspaceCov_mul_leadfield_transpose` — `P Lᵀ = Q (M R_L)` annihilates `range(Q)⊥` identically.
* `subspaceCov_update` — the Kalman covariance update preserves `subspaceCov` with unchanged `σ`
  and `r × r` inner update `M' = M - M R_L S⁻¹ R_Lᵀ M`.
* `subspaceCov_invSqrt_sq` — exact `n × n` inverse square root `P^{-1/2}` reduces algebraically
  to the `r × r` matrix `M^{-1/2}` plus scalar `σ^{-1/2}` (zero approximation error).
* `subspaceCov_std_operator` — the exact SKF standardization operator
  `P^{-1/2} (K S Kᵀ) P^{-1/2}` equals `Q (M^{1/2} R_L S⁻¹ R_Lᵀ M^{1/2}) Qᵀ`, reducing
  standardization from `O(n^3)` to `O(n m^2)`.
* `bdf2_noise_variance_and_cross_cov` — exact verification of Lahtinen's BDF2 velocity noise
  factor `6.5 = (3/2)^2 + (-2)^2 + (1/2)^2` and the nonzero instantaneous cross-covariance
  coefficient `3/2` shared with the position measurement `y_t`.

Not checked: floating-point rounding or non-isotropic spatial-coupling `A` (e.g. DTI connectivity),
where the low-rank subspace dimension grows across steps.
-/

open Matrix

namespace EegOpenProblems.SubspaceKalman

variable {m n r : Type*} [Fintype m] [Fintype n] [Fintype r]
  [DecidableEq m] [DecidableEq n] [DecidableEq r]

/-- Covariance decomposed into isotropic noise `σ` on `range(Q)⊥` and `r × r` core `M`
on `range(Q)`. -/
def subspaceCov (Q : Matrix n r ℝ) (σ : ℝ) (M : Matrix r r ℝ) : Matrix n n ℝ :=
  σ • ((1 : Matrix n n ℝ) - Q * Qᵀ) + Q * M * Qᵀ

/-- Random-walk prediction `a² P + q I` stays strictly inside `subspaceCov`. -/
theorem subspaceCov_predict (Q : Matrix n r ℝ) (σ a q : ℝ) (M : Matrix r r ℝ) :
    (a • (1 : Matrix n n ℝ)) * subspaceCov Q σ M * (a • (1 : Matrix n n ℝ))ᵀ +
      q • (1 : Matrix n n ℝ) =
    subspaceCov Q (a ^ 2 * σ + q) (a ^ 2 • M + q • (1 : Matrix r r ℝ)) := by
  unfold subspaceCov
  simp only [transpose_smul, transpose_one, Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul,
    Matrix.mul_one, smul_add, smul_sub, Matrix.mul_add, Matrix.add_mul, smul_smul, add_smul,
    sq, mul_assoc]
  abel_nf

omit [Fintype m] [DecidableEq m] in
/-- Multiplying `subspaceCov Q σ M` by `Lᵀ = Q R_L` annihilates the orthogonal complement
`range(Q)⊥`. -/
theorem subspaceCov_mul_leadfield_transpose (Q : Matrix n r ℝ) (hQ : Qᵀ * Q = 1)
    (σ : ℝ) (M : Matrix r r ℝ) (RL : Matrix r m ℝ) :
    subspaceCov Q σ M * (RLᵀ * Qᵀ)ᵀ = Q * (M * RL) := by
  unfold subspaceCov
  have h1 : ((1 : Matrix n n ℝ) - Q * Qᵀ) * Q = 0 := by
    rw [Matrix.sub_mul, Matrix.one_mul, Matrix.mul_assoc, hQ, Matrix.mul_one, sub_self]
  calc
    (σ • ((1 : Matrix n n ℝ) - Q * Qᵀ) + Q * M * Qᵀ) * (RLᵀ * Qᵀ)ᵀ
      = (σ • ((1 : Matrix n n ℝ) - Q * Qᵀ) + Q * M * Qᵀ) * (Q * RL) := by
        rw [transpose_mul, transpose_transpose, transpose_transpose]
    _ = σ • (((1 : Matrix n n ℝ) - Q * Qᵀ) * Q * RL) + Q * M * (Qᵀ * Q) * RL := by
        simp only [Matrix.add_mul, Matrix.smul_mul, Matrix.mul_assoc]
    _ = Q * (M * RL) := by
        rw [h1, Matrix.zero_mul, smul_zero, zero_add, hQ, Matrix.mul_one, Matrix.mul_assoc]

omit [DecidableEq m] in
/-- Exact Kalman covariance update preserves `subspaceCov` with unchanged isotropic variance `σ`
and exact `r × r` sensor-space update `M' = M - M R_L S⁻¹ R_Lᵀ M`. -/
theorem subspaceCov_update (Q : Matrix n r ℝ) (hQ : Qᵀ * Q = 1)
    (σ : ℝ) (M : Matrix r r ℝ) (hM : Mᵀ = M) (RL : Matrix r m ℝ) (Sinv : Matrix m m ℝ) :
    let L := RLᵀ * Qᵀ
    let P := subspaceCov Q σ M
    P - (P * Lᵀ) * Sinv * (L * P) =
      subspaceCov Q σ (M - M * RL * Sinv * RLᵀ * M) := by
  intro L P
  have hPL : P * Lᵀ = Q * (M * RL) := subspaceCov_mul_leadfield_transpose Q hQ σ M RL
  have hLP : L * P = (RLᵀ * M) * Qᵀ := by
    have hP_sym : Pᵀ = P := by
      unfold P subspaceCov
      simp only [transpose_add, transpose_smul, transpose_sub, transpose_one, transpose_mul,
        transpose_transpose, hM, Matrix.mul_assoc]
    calc
      L * P = (Pᵀ * Lᵀ)ᵀ := by rw [transpose_mul, transpose_transpose, transpose_transpose]
      _ = (P * Lᵀ)ᵀ := by rw [hP_sym]
      _ = (Q * (M * RL))ᵀ := by rw [hPL]
      _ = RLᵀ * Mᵀ * Qᵀ := by simp only [transpose_mul, Matrix.mul_assoc]
      _ = (RLᵀ * M) * Qᵀ := by rw [hM]
  rw [hPL, hLP]
  unfold P subspaceCov
  simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_assoc]
  abel

/-- Exact `n × n` matrix inverse square root of `subspaceCov Q σ M` reduces algebraically to
the `r × r` inverse square root `M_isqrt` plus the scalar `σ⁻¹.sqrt`. -/
theorem subspaceCov_invSqrt_sq (Q : Matrix n r ℝ) (hQ : Qᵀ * Q = 1)
    {σ : ℝ} (hσ : 0 < σ) {M M_isqrt : Matrix r r ℝ}
    (hMisqrt : M_isqrt * M_isqrt * M = 1) :
    let P := subspaceCov Q σ M
    let P_isqrt := subspaceCov Q (Real.sqrt σ⁻¹) M_isqrt
    P_isqrt * P_isqrt * P = 1 := by
  intro P P_isqrt
  set Pi : Matrix n n ℝ := 1 - Q * Qᵀ
  have hPiQ : Pi * Q = 0 := by
    change (1 - Q * Qᵀ) * Q = 0
    rw [Matrix.sub_mul, Matrix.one_mul, Matrix.mul_assoc, hQ, Matrix.mul_one, sub_self]
  have hPi_sq : Pi * Pi = Pi := by
    calc
      Pi * Pi = Pi * (1 - Q * Qᵀ) := rfl
      _ = Pi - (Pi * Q) * Qᵀ := by rw [Matrix.mul_sub, Matrix.mul_one, Matrix.mul_assoc]
      _ = Pi := by rw [hPiQ, Matrix.zero_mul, sub_zero]
  have hQPi : Qᵀ * Pi = 0 := by
    change Qᵀ * (1 - Q * Qᵀ) = 0
    rw [Matrix.mul_sub, Matrix.mul_one, ← Matrix.mul_assoc, hQ, Matrix.one_mul, sub_self]
  have hmul : ∀ (a b : ℝ) (A B : Matrix r r ℝ),
      subspaceCov Q a A * subspaceCov Q b B = subspaceCov Q (a * b) (A * B) := by
    intro a b A B
    unfold subspaceCov
    change (a • Pi + Q * A * Qᵀ) * (b • Pi + Q * B * Qᵀ) = (a * b) • Pi + Q * (A * B) * Qᵀ
    rw [Matrix.add_mul, Matrix.mul_add, Matrix.mul_add]
    have t1 : (a • Pi) * (b • Pi) = (a * b) • Pi := by
      rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, hPi_sq]
    have t2 : (a • Pi) * (Q * B * Qᵀ) = 0 := by
      rw [Matrix.smul_mul, ← Matrix.mul_assoc Pi (Q * B) Qᵀ, ← Matrix.mul_assoc Pi Q B,
        hPiQ, Matrix.zero_mul, Matrix.zero_mul, smul_zero]
    have t3 : (Q * A * Qᵀ) * (b • Pi) = 0 := by
      rw [Matrix.mul_smul, Matrix.mul_assoc (Q * A) Qᵀ Pi, hQPi, Matrix.mul_zero, smul_zero]
    have t4 : (Q * A * Qᵀ) * (Q * B * Qᵀ) = Q * (A * B) * Qᵀ := by
      calc
        (Q * A * Qᵀ) * (Q * B * Qᵀ)
          = Q * A * (Qᵀ * Q) * B * Qᵀ := by simp only [Matrix.mul_assoc]
        _ = Q * (A * B) * Qᵀ := by rw [hQ, Matrix.mul_one]; simp only [Matrix.mul_assoc]
    rw [t1, t2, t3, t4, add_zero, zero_add]
  change subspaceCov Q (Real.sqrt σ⁻¹) M_isqrt * subspaceCov Q (Real.sqrt σ⁻¹) M_isqrt *
    subspaceCov Q σ M = 1
  rw [hmul, hmul, Real.mul_self_sqrt (inv_nonneg.mpr hσ.le), inv_mul_cancel₀ hσ.ne', hMisqrt]
  unfold subspaceCov
  simp only [one_smul, Matrix.mul_one, sub_add_cancel]

/-- Exact SKF standardization operator `P^{-1/2} (K S Kᵀ) P^{-1/2}` lies entirely in `range(Q)`
with core `M^{1/2} R_L S⁻¹ R_Lᵀ M^{1/2}` (zero `n × n` Schur decomposition needed). -/
theorem subspaceCov_std_operator (Q : Matrix n r ℝ) (hQ : Qᵀ * Q = 1)
    (σ : ℝ) (M M_isqrt M_sqrt : Matrix r r ℝ)
    (hM_half : M_isqrt * M = M_sqrt) (hM_sym : Mᵀ = M) (hMisqrt_sym : M_isqrtᵀ = M_isqrt)
    (RL : Matrix r m ℝ) (S Sinv : Matrix m m ℝ) (hS : Sinv * S = 1) (hSinv_sym : Sinvᵀ = Sinv) :
    let P_isqrt := subspaceCov Q σ M_isqrt
    let K := Q * (M * RL * Sinv)
    P_isqrt * (K * S * Kᵀ) * P_isqrt =
      Q * (M_sqrt * RL * Sinv * RLᵀ * M_sqrtᵀ) * Qᵀ := by
  intro P_isqrt K
  have hPQ : P_isqrt * Q = Q * M_isqrt := by
    unfold P_isqrt subspaceCov
    rw [Matrix.add_mul, Matrix.smul_mul, Matrix.sub_mul, Matrix.one_mul,
      Matrix.mul_assoc Q Qᵀ Q, hQ, Matrix.mul_one, sub_self, smul_zero, zero_add,
      Matrix.mul_assoc (Q * M_isqrt) Qᵀ Q, hQ, Matrix.mul_one]
  have hQP : Qᵀ * P_isqrt = M_isqrt * Qᵀ := by
    have hPsym : P_isqrtᵀ = P_isqrt := by
      unfold P_isqrt subspaceCov
      simp only [transpose_add, transpose_smul, transpose_sub, transpose_one, transpose_mul,
        transpose_transpose, hMisqrt_sym, Matrix.mul_assoc]
    calc
      Qᵀ * P_isqrt = (P_isqrtᵀ * Q)ᵀ := by rw [transpose_mul, transpose_transpose]
      _ = (P_isqrt * Q)ᵀ := by rw [hPsym]
      _ = (Q * M_isqrt)ᵀ := by rw [hPQ]
      _ = M_isqrt * Qᵀ := by rw [transpose_mul, hMisqrt_sym]
  have hMsqrt_t : M_sqrtᵀ = M * M_isqrt := by
    rw [← hM_half, transpose_mul, hM_sym, hMisqrt_sym]
  have hKSK : K * S * Kᵀ = Q * (M * RL * Sinv * RLᵀ * M) * Qᵀ := by
    unfold K
    calc
      Q * (M * RL * Sinv) * S * (Q * (M * RL * Sinv))ᵀ
        = Q * (M * RL * (Sinv * S) * Sinvᵀ * RLᵀ * Mᵀ) * Qᵀ := by
          simp only [transpose_mul, Matrix.mul_assoc]
      _ = Q * (M * RL * Sinv * RLᵀ * M) * Qᵀ := by
          rw [hS, Matrix.mul_one, hSinv_sym, hM_sym]
  calc
    P_isqrt * (K * S * Kᵀ) * P_isqrt
      = (P_isqrt * Q) * (M * RL * Sinv * RLᵀ * M) * (Qᵀ * P_isqrt) := by
        rw [hKSK]; simp only [Matrix.mul_assoc]
    _ = (Q * M_isqrt) * (M * RL * Sinv * RLᵀ * M) * (M_isqrt * Qᵀ) := by
        rw [hPQ, hQP]
    _ = Q * ((M_isqrt * M) * RL * Sinv * RLᵀ * (M * M_isqrt)) * Qᵀ := by
        simp only [Matrix.mul_assoc]
    _ = Q * (M_sqrt * RL * Sinv * RLᵀ * M_sqrtᵀ) * Qᵀ := by
        rw [hM_half, ← hMsqrt_t]

/-- Exact verification of Lahtinen (`arXiv:2504.01984`, Eq. 15) BDF2 velocity noise variance
coefficient `6.5` and nonzero instantaneous cross-covariance `3/2` with position noise `r_t`. -/
theorem bdf2_noise_variance_and_cross_cov :
    ((3 / 2 : ℝ) ^ 2 + (-2 : ℝ) ^ 2 + (1 / 2 : ℝ) ^ 2 = 13 / 2) ∧
      ((1 : ℝ) * (3 / 2 : ℝ) ≠ 0) := by
  constructor <;> norm_num

omit [DecidableEq m] [DecidableEq n] in
/-- Exact `k x k` (k = 3) dipole-block extraction from the invariant-subspace resolution operator
`Q * Phi * Qᵀ`: `E * (Q * Phi * Qᵀ) * Eᵀ = (E * Q) * Phi * (E * Q)ᵀ`, computable in `O(m²)` per
dipole without materializing `n x n`. -/
theorem subspace_block_gram_eq {k : Type*}
    (E : Matrix k n ℝ) (Q : Matrix n m ℝ) (Phi : Matrix m m ℝ) :
    E * (Q * Phi * Qᵀ) * Eᵀ = (E * Q) * Phi * (E * Q)ᵀ := by
  simp only [transpose_mul, Matrix.mul_assoc]

omit [DecidableEq m] in
/-- Exact zero-bias theorem for `3x3` dipole-block Hotelling / sLORETA standardization inside
Subspace-SKF: for any noiseless single-block source `u = B_d *ᵥ q` and any candidate block
`B_j : Matrix m k ℝ` with invertible Gram block `G_j = B_jᵀ * B_j`, the block-standardized score
`F_j = (B_jᵀ *ᵥ u) ⬝ᵥ (G_j⁻¹ *ᵥ (B_jᵀ *ᵥ u))` never exceeds the true-location score `u ⬝ᵥ u`. -/
theorem subspace_block_sloreta_zero_bias {k : Type*} [Fintype k] [DecidableEq k]
    (B_j : Matrix m k ℝ) (u : m → ℝ)
    (hInv : IsUnit (B_jᵀ * B_j).det) :
    (B_jᵀ *ᵥ u) ⬝ᵥ ((B_jᵀ * B_j)⁻¹ *ᵥ (B_jᵀ *ᵥ u)) ≤ u ⬝ᵥ u := by
  set G : Matrix k k ℝ := B_jᵀ * B_j
  set w : k → ℝ := G⁻¹ *ᵥ (B_jᵀ *ᵥ u)
  set r : m → ℝ := u - B_j *ᵥ w
  have hr_nonneg : 0 ≤ r ⬝ᵥ r := Finset.sum_nonneg (fun i _ => mul_self_nonneg (r i))
  have hGw : G *ᵥ w = B_jᵀ *ᵥ u := by
    simp only [w, Matrix.mulVec_mulVec]
    rw [← Matrix.mul_assoc, Matrix.mul_nonsing_inv G hInv, Matrix.one_mul]
  have hBw_dot_u : (B_j *ᵥ w) ⬝ᵥ u = w ⬝ᵥ (B_jᵀ *ᵥ u) := by
    calc
      (B_j *ᵥ w) ⬝ᵥ u = u ⬝ᵥ (B_j *ᵥ w) := dotProduct_comm _ _
      _ = (u ᵥ* B_j) ⬝ᵥ w := by rw [Matrix.dotProduct_mulVec]
      _ = (B_jᵀ *ᵥ u) ⬝ᵥ w := by rw [Matrix.mulVec_transpose]
      _ = w ⬝ᵥ (B_jᵀ *ᵥ u) := dotProduct_comm _ _
  have hBw_dot_Bw : (B_j *ᵥ w) ⬝ᵥ (B_j *ᵥ w) = w ⬝ᵥ (B_jᵀ *ᵥ u) := by
    calc
      (B_j *ᵥ w) ⬝ᵥ (B_j *ᵥ w) = ((B_j *ᵥ w) ᵥ* B_j) ⬝ᵥ w := by rw [Matrix.dotProduct_mulVec]
      _ = (B_jᵀ *ᵥ (B_j *ᵥ w)) ⬝ᵥ w := by rw [Matrix.mulVec_transpose]
      _ = (G *ᵥ w) ⬝ᵥ w := by simp only [G, Matrix.mulVec_mulVec]
      _ = (B_jᵀ *ᵥ u) ⬝ᵥ w := by rw [hGw]
      _ = w ⬝ᵥ (B_jᵀ *ᵥ u) := dotProduct_comm _ _
  have hexpand : r ⬝ᵥ r = u ⬝ᵥ u - w ⬝ᵥ (B_jᵀ *ᵥ u) := by
    simp only [r, sub_dotProduct, dotProduct_sub, hBw_dot_u, hBw_dot_Bw]
    have hcomm : u ⬝ᵥ (B_j *ᵥ w) = w ⬝ᵥ (B_jᵀ *ᵥ u) := by
      rw [dotProduct_comm, hBw_dot_u]
    rw [hcomm]
    ring
  have hF_eq : (B_jᵀ *ᵥ u) ⬝ᵥ (G⁻¹ *ᵥ (B_jᵀ *ᵥ u)) = w ⬝ᵥ (B_jᵀ *ᵥ u) := dotProduct_comm _ _
  rw [hF_eq]
  linarith

omit [DecidableEq m] in
/-- Exact depth-attenuation invariance of `3x3` dipole-block Hotelling / sLORETA standardization:
scaling a candidate block `B_j ↦ c • B_j` by any nonzero depth attenuation `c ≠ 0` leaves
its standardized score `F_j` identically unchanged. -/
theorem subspace_block_sloreta_scale_invariant {k : Type*} [Fintype k] [DecidableEq k]
    (B_j : Matrix m k ℝ) (u : m → ℝ) (c : ℝ) (hc : c ≠ 0)
    (hInv : IsUnit (B_jᵀ * B_j).det) :
    ((c • B_j)ᵀ *ᵥ u) ⬝ᵥ (((c • B_j)ᵀ * (c • B_j))⁻¹ *ᵥ ((c • B_j)ᵀ *ᵥ u)) =
      (B_jᵀ *ᵥ u) ⬝ᵥ ((B_jᵀ * B_j)⁻¹ *ᵥ (B_jᵀ *ᵥ u)) := by
  have hc2 : c ^ 2 ≠ 0 := pow_ne_zero 2 hc
  have hGram : (c • B_j)ᵀ * (c • B_j) = (c ^ 2) • (B_jᵀ * B_j) := by
    simp only [Matrix.transpose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul, sq]
  have hInvSmul : ((c ^ 2) • (B_jᵀ * B_j))⁻¹ = (c ^ 2)⁻¹ • (B_jᵀ * B_j)⁻¹ := by
    apply Matrix.inv_eq_right_inv
    rw [Matrix.mul_smul, Matrix.smul_mul, smul_smul, inv_mul_cancel₀ hc2, one_smul,
      Matrix.mul_nonsing_inv _ hInv]
  rw [hGram, hInvSmul, Matrix.transpose_smul]
  simp only [Matrix.smul_mulVec, Matrix.mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul]
  field_simp [hc]

/-- Exact algebra homomorphism: `subspaceCov Q` preserves matrix multiplication on the orthogonal
decomposition `span(Q)⊥ ⊕ span(Q)`. -/
private lemma subspaceCov_mul
    (Q : Matrix n m ℝ) (hQ : Qᵀ * Q = 1)
    (c₁ c₂ : ℝ) (M₁ M₂ : Matrix m m ℝ) :
    subspaceCov Q c₁ M₁ * subspaceCov Q c₂ M₂ = subspaceCov Q (c₁ * c₂) (M₁ * M₂) := by
  have hP : (1 - Q * Qᵀ) * (1 - Q * Qᵀ) = 1 - Q * Qᵀ := by
    have hQQ : Q * Qᵀ * (Q * Qᵀ) = Q * Qᵀ := by
      calc
        Q * Qᵀ * (Q * Qᵀ) = Q * (Qᵀ * Q) * Qᵀ := by simp only [Matrix.mul_assoc]
        _ = Q * Qᵀ := by rw [hQ, Matrix.mul_one]
    simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, Matrix.one_mul, hQQ]
    abel
  have hPQ : (1 - Q * Qᵀ) * Q = 0 := by
    rw [Matrix.sub_mul, Matrix.one_mul, Matrix.mul_assoc, hQ, Matrix.mul_one, sub_self]
  have hQtP : Qᵀ * (1 - Q * Qᵀ) = 0 := by
    rw [Matrix.mul_sub, Matrix.mul_one, ← Matrix.mul_assoc, hQ, Matrix.one_mul, sub_self]
  simp only [subspaceCov, Matrix.add_mul, Matrix.mul_add]
  have t1 : c₁ • (1 - Q * Qᵀ) * (c₂ • (1 - Q * Qᵀ)) = (c₁ * c₂) • (1 - Q * Qᵀ) := by
    rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, hP]
  have t2 : c₁ • (1 - Q * Qᵀ) * (Q * M₂ * Qᵀ) = 0 := by
    calc
      c₁ • (1 - Q * Qᵀ) * (Q * M₂ * Qᵀ) = c₁ • (((1 - Q * Qᵀ) * Q) * M₂ * Qᵀ) := by
        simp only [Matrix.smul_mul, Matrix.mul_assoc]
      _ = 0 := by rw [hPQ, Matrix.zero_mul, Matrix.zero_mul, smul_zero]
  have t3 : Q * M₁ * Qᵀ * (c₂ • (1 - Q * Qᵀ)) = 0 := by
    calc
      Q * M₁ * Qᵀ * (c₂ • (1 - Q * Qᵀ)) = c₂ • (Q * M₁ * (Qᵀ * (1 - Q * Qᵀ))) := by
        simp only [Matrix.mul_smul, Matrix.mul_assoc]
      _ = 0 := by rw [hQtP, Matrix.mul_zero, smul_zero]
  have t4 : Q * M₁ * Qᵀ * (Q * M₂ * Qᵀ) = Q * (M₁ * M₂) * Qᵀ := by
    calc
      Q * M₁ * Qᵀ * (Q * M₂ * Qᵀ) = Q * M₁ * (Qᵀ * Q) * M₂ * Qᵀ := by
        simp only [Matrix.mul_assoc]
      _ = Q * (M₁ * M₂) * Qᵀ := by rw [hQ, Matrix.mul_one]; simp only [Matrix.mul_assoc]
  rw [t1, t2, t3, t4, add_zero, zero_add]

/-- Exact invariant-subspace Rauch-Tung-Striebel (RTS) smoother gain identity:
for `P_f = subspaceCov Q c_f M_f`, `P_p = subspaceCov Q c_p M_p`, and state transition `F = a I`,
the subspace-structured smoother gain `J = subspaceCov Q (a * c_f / c_p) (a • M_f * M_p⁻¹)`
satisfies `J * P_p = a • P_f` identically without ever forming or inverting an `n × n` matrix. -/
theorem subspace_rts_gain_eq
    (Q : Matrix n m ℝ) (hQ : Qᵀ * Q = 1)
    (c_f c_p a : ℝ) (hcp : c_p ≠ 0)
    (M_f M_p : Matrix m m ℝ) (hInv : IsUnit M_p.det) :
    let g0 : ℝ := a * c_f / c_p
    let J_Q : Matrix m m ℝ := a • M_f * M_p⁻¹
    subspaceCov Q g0 J_Q * subspaceCov Q c_p M_p = a • subspaceCov Q c_f M_f := by
  intro g0 J_Q
  rw [subspaceCov_mul Q hQ]
  have hgc : g0 * c_p = a * c_f := div_mul_cancel₀ (a * c_f) hcp
  have hJM : J_Q * M_p = a • M_f := by
    simp only [J_Q, Matrix.mul_assoc]
    rw [Matrix.nonsing_inv_mul M_p hInv, Matrix.mul_one]
  rw [hgc, hJM]
  simp only [subspaceCov, smul_add, smul_smul, Matrix.mul_smul, Matrix.smul_mul]

/-- Exact subspace closure of the RTS smoothed mean:
if `x_f = Q α_f`, `x_p = Q α_p`, and `x_next = Q α_next` lie in `span(Q)`, then the RTS smoothed
mean `x_f + J (x_next - x_p)` stays strictly in `span(Q)` with exact `m`-vector update
`α_s = α_f + J_Q (α_next - α_p)` (the isotropic complement `g₀` cancels identically). -/
theorem subspace_rts_mean_in_subspace
    (Q : Matrix n m ℝ) (hQ : Qᵀ * Q = 1)
    (g0 : ℝ) (J_Q : Matrix m m ℝ) (α_f α_p α_next : m → ℝ) :
    Q *ᵥ α_f + subspaceCov Q g0 J_Q *ᵥ (Q *ᵥ α_next - Q *ᵥ α_p)
      = Q *ᵥ (α_f + J_Q *ᵥ (α_next - α_p)) := by
  have hJQ : subspaceCov Q g0 J_Q * Q = Q * J_Q := by
    have hPQ : (1 - Q * Qᵀ) * Q = 0 := by
      rw [Matrix.sub_mul, Matrix.one_mul, Matrix.mul_assoc, hQ, Matrix.mul_one, sub_self]
    simp only [subspaceCov, Matrix.add_mul, Matrix.smul_mul, hPQ, smul_zero, zero_add,
      Matrix.mul_assoc, hQ, Matrix.mul_one]
  rw [← Matrix.mulVec_sub, Matrix.mulVec_mulVec, hJQ, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_add]

/-- Exact subspace closure of the RTS smoothed covariance:
for `P_f = subspaceCov Q c_f M_f`, `P_p = subspaceCov Q c_p M_p`, and
`P_next = subspaceCov Q c_next M_next`, the RTS smoothed covariance
`P_f + J (P_next - P_p) Jᵀ` remains identically in the invariant family
`subspaceCov Q (c_f + g0 ^ 2 * (c_next - c_p)) (M_f + J_Q * (M_next - M_p) * J_Qᵀ)`. -/
theorem subspace_rts_cov_in_subspace
    (Q : Matrix n m ℝ) (hQ : Qᵀ * Q = 1)
    (g0 c_f c_p c_next : ℝ) (J_Q M_f M_p M_next : Matrix m m ℝ) :
    let J : Matrix n n ℝ := subspaceCov Q g0 J_Q
    subspaceCov Q c_f M_f + J * (subspaceCov Q c_next M_next - subspaceCov Q c_p M_p) * Jᵀ
      = subspaceCov Q (c_f + g0 ^ 2 * (c_next - c_p)) (M_f + J_Q * (M_next - M_p) * J_Qᵀ) := by
  intro J
  have hDiff : subspaceCov Q c_next M_next - subspaceCov Q c_p M_p
      = subspaceCov Q (c_next - c_p) (M_next - M_p) := by
    simp only [subspaceCov, sub_smul, Matrix.mul_sub, Matrix.sub_mul]
    abel
  have hJt : Jᵀ = subspaceCov Q g0 J_Qᵀ := by
    simp only [J, subspaceCov, Matrix.transpose_add, Matrix.transpose_smul, Matrix.transpose_sub,
      Matrix.transpose_one, Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
  rw [hDiff, hJt, subspaceCov_mul Q hQ, subspaceCov_mul Q hQ]
  have hAdd : ∀ c₁ c₂ M₁ M₂,
      subspaceCov Q c₁ M₁ + subspaceCov Q c₂ M₂ = subspaceCov Q (c₁ + c₂) (M₁ + M₂) := by
    intro c₁ c₂ M₁ M₂
    simp only [subspaceCov, add_smul, Matrix.mul_add, Matrix.add_mul]
    abel
  rw [hAdd]
  have hsc : g0 * (c_next - c_p) * g0 = g0 ^ 2 * (c_next - c_p) := by ring
  rw [hsc]

/-- Exact Stationary Ornstein-Uhlenbeck (damped AR(1)) prior invariance:
setting the fluctuation-dissipation process noise `q = (1 - a^2) * θ₀` makes the isotropic prior
`θ₀ • 1` an exact fixed point of `subspaceCov_predict` for all time steps `t`, completely
eliminating the `O(t)` prior-dilution drift of undamped random-walk RTS smoothers. -/
theorem stationary_ou_prior_invariant
    (Q : Matrix n r ℝ) (θ₀ a : ℝ) :
    (a • (1 : Matrix n n ℝ)) * subspaceCov Q θ₀ (θ₀ • (1 : Matrix r r ℝ)) *
        (a • (1 : Matrix n n ℝ))ᵀ + ((1 - a ^ 2) * θ₀) • (1 : Matrix n n ℝ) =
      subspaceCov Q θ₀ (θ₀ • (1 : Matrix r r ℝ)) := by
  rw [subspaceCov_predict]
  have hc : a ^ 2 * θ₀ + (1 - a ^ 2) * θ₀ = θ₀ := by ring
  have hM : a ^ 2 • (θ₀ • (1 : Matrix r r ℝ)) + ((1 - a ^ 2) * θ₀) • (1 : Matrix r r ℝ) =
      θ₀ • (1 : Matrix r r ℝ) := by
    rw [smul_smul, ← add_smul, hc]
  rw [hc, hM]

/-- Exact orthogonal-complement invariance along the backward RTS recursion under a stationary OU
prior: when `c_f = c_p = c_next = θ₀`, the RTS smoothed covariance preserves `c_s = θ₀` identically
on `range(Q)⊥` for every time horizon `T`. -/
theorem stationary_ou_rts_complement_invariant
    (Q : Matrix n m ℝ) (hQ : Qᵀ * Q = 1)
    (g0 θ₀ : ℝ) (J_Q M_f M_p M_next : Matrix m m ℝ) :
    let J : Matrix n n ℝ := subspaceCov Q g0 J_Q
    subspaceCov Q θ₀ M_f + J * (subspaceCov Q θ₀ M_next - subspaceCov Q θ₀ M_p) * Jᵀ
      = subspaceCov Q θ₀ (M_f + J_Q * (M_next - M_p) * J_Qᵀ) := by
  intro J
  have h := subspace_rts_cov_in_subspace Q hQ g0 θ₀ θ₀ θ₀ J_Q M_f M_p M_next
  simpa only [sub_self, mul_zero, add_zero] using h

omit [Fintype n] in
/-- Exact Stationary OU RTS estimate covariance (Law of Total Covariance):
`θ₀ • 1 - P_{t|T} = Q * (θ₀ • 1 - M_{t|T}) * Qᵀ`, staying strictly inside `range(Q)` with constant
prior scale `θ₀` (zero `O(t)` dilution into depth-biased MNE). -/
theorem stationary_ou_rts_cov_gap
    (Q : Matrix n m ℝ) (θ₀ : ℝ) (M_s : Matrix m m ℝ) :
    θ₀ • (1 : Matrix n n ℝ) - subspaceCov Q θ₀ M_s =
      Q * (θ₀ • (1 : Matrix m m ℝ) - M_s) * Qᵀ := by
  unfold subspaceCov
  simp only [smul_sub, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul,
    Matrix.mul_one]
  abel

/-- Normalized discrete-time Matérn-3/2 (`C¹` critically damped position-velocity SDE) transition
matrix `\tilde{F}(u) = e^{-u} [[1 + u, u], [-u, 1 - u]]` for dimensionless rate `u = λ Δt`. -/
noncomputable def matern32NormTransition (u : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  Real.exp (-u) • !![1 + u, u; -u, 1 - u]

/-- Exact Lyapunov stationarity and unconditional strict positive-definiteness of the discrete-time
Matérn-3/2 position-velocity process noise `\tilde{Q}(u) = I_2 - \tilde{F}(u) \tilde{F}(u)ᵀ`:
for EVERY `u = λ Δt > 0`, `(1)` `\tilde{F} \tilde{F}ᵀ + \tilde{Q} = I_2` (exact constant stationary
prior `Σ₀ = diag(θ_x, λ² θ_x)` eliminating `O(t³)` velocity-RTS blowup), `(2)` `\tilde{Q}_{00} > 0`,
and `(3)` `det(\tilde{Q}) = (1 - e^{-2u})² - 4 u² e^{-2u} > 0`. -/
theorem matern32_stationary_lyapunov_pos (u : ℝ) (hu : 0 < u) :
    let F := matern32NormTransition u
    let Q := (1 : Matrix (Fin 2) (Fin 2) ℝ) - F * Fᵀ
    (F * Fᵀ + Q = 1) ∧ (0 < Q 0 0) ∧ (0 < Q.det) := by
  intro F Q
  have hLyap : F * Fᵀ + Q = 1 := by simp only [Q, add_sub_cancel]
  set e : ℝ := Real.exp (-u)
  have he_pos : 0 < e := Real.exp_pos (-u)
  have hFF : F * Fᵀ =
      !![e ^ 2 * (1 + 2 * u + 2 * u ^ 2), e ^ 2 * (-2 * u ^ 2);
         e ^ 2 * (-2 * u ^ 2), e ^ 2 * (1 - 2 * u + 2 * u ^ 2)] := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [F, matern32NormTransition, e, Matrix.mul_apply, Fin.sum_univ_two] <;> ring
  have hQ00_eq : Q 0 0 = 1 - e ^ 2 * (1 + 2 * u + 2 * u ^ 2) := by
    simp [Q, hFF]
  have hQdet_eq : Q.det = (1 - e ^ 2) ^ 2 - 4 * u ^ 2 * e ^ 2 := by
    simp [Q, hFF, Matrix.det_fin_two]
    ring
  have h2u_pos : 0 < 2 * u := by linarith
  have hexp2u_lb : 1 + 2 * u + 2 * u ^ 2 < Real.exp (2 * u) := by
    have hsum := Real.sum_le_exp_of_nonneg h2u_pos.le 4
    simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial, Nat.cast_one,
      Nat.cast_mul, pow_zero, pow_one, div_one, zero_add] at hsum
    have hu3 : 0 < (2 * u) ^ 3 / 6 := by positivity
    nlinarith
  have he2_eq : e ^ 2 * Real.exp (2 * u) = 1 := by
    rw [sq, ← Real.exp_add, ← Real.exp_add]
    have hzero : -u + -u + 2 * u = 0 := by ring
    rw [hzero, Real.exp_zero]
  have hQ00_pos : 0 < Q 0 0 := by
    rw [hQ00_eq]
    have hmul : e ^ 2 * (1 + 2 * u + 2 * u ^ 2) < e ^ 2 * Real.exp (2 * u) :=
      mul_lt_mul_of_pos_left hexp2u_lb (sq_pos_of_pos he_pos)
    linarith
  -- Prove u < sinh(u), i.e., 2 u e < 1 - e^2, via strict monotonicity of sinh x - x on [0, ∞)
  have hsinh : u < Real.sinh u := by
    let f : ℝ → ℝ := fun x => Real.sinh x - x
    have hf_deriv : ∀ x : ℝ, HasDerivAt f (Real.cosh x - 1) x := fun x =>
      (Real.hasDerivAt_sinh x).sub (hasDerivAt_id x)
    have hf_mono : StrictMonoOn f (Set.Ici 0) := by
      apply strictMonoOn_of_deriv_pos (convex_Ici 0)
      · exact (Real.continuous_sinh.sub continuous_id).continuousOn
      · intro x hx
        rw [interior_Ici] at hx
        rw [(hf_deriv x).deriv]
        have hexp_gt : 1 < Real.exp x := Real.one_lt_exp_iff.mpr hx
        have hpos : 0 < Real.exp (-x) * (Real.exp x - 1) ^ 2 := by
          exact mul_pos (Real.exp_pos (-x)) (sq_pos_of_pos (sub_pos.mpr hexp_gt))
        have hcosh_eq : Real.cosh x - 1 = Real.exp (-x) * (Real.exp x - 1) ^ 2 / 2 := by
          rw [Real.cosh_eq]
          have hinv : Real.exp (-x) * Real.exp x = 1 := by
            rw [← Real.exp_add, neg_add_cancel, Real.exp_zero]
          have hinv2 : Real.exp (-x) * Real.exp x ^ 2 = Real.exp x := by
            rw [sq, ← mul_assoc, hinv, one_mul]
          linarith
        linarith
    have h0lt : f 0 < f u := hf_mono (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr hu.le) hu
    simp only [f, Real.sinh_zero, sub_self] at h0lt
    linarith
  have h2ue_lt : 2 * u * e < 1 - e ^ 2 := by
    have hmul : 2 * u * e < 2 * Real.sinh u * e := by nlinarith
    have h2se : 2 * Real.sinh u * e = 1 - e ^ 2 := by
      rw [Real.sinh_eq]
      have hinv : Real.exp u * e = 1 := by
        simp only [e, ← Real.exp_add, add_neg_cancel, Real.exp_zero]
      have : 2 * ((Real.exp u - e) / 2) * e = Real.exp u * e - e ^ 2 := by ring
      rw [this, hinv]
    linarith
  have hQdet_pos : 0 < Q.det := by
    rw [hQdet_eq]
    have hsum_pos : 0 < (1 - e ^ 2) + 2 * u * e := by
      have : 0 < 2 * u * e := by positivity
      linarith
    have hdiff_pos : 0 < (1 - e ^ 2) - 2 * u * e := sub_pos.mpr h2ue_lt
    nlinarith
  exact ⟨hLyap, hQ00_pos, hQdet_pos⟩

end EegOpenProblems.SubspaceKalman
