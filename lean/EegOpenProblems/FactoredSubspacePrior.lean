import Mathlib
import EegOpenProblems.SubspaceKalman

/-!
# Factored Anatomical Priors, Gavish–Donoho Truncated Subspaces, RW/CR Variance Growth,
# and Exact Characterization of the Zeffiro sLORETA Weight Defect

Problems `kalman-scaling`, `opm-skf-drift`, and `anatomical-priors` (Tampere University &
IBB Münster).

Extends `EegOpenProblems.SubspaceKalman` to cover four load-bearing properties of `subspace-skf`:
1. **Factored spatial priors (`P₀ = B Bᵀ`)**: whitening the source space by `B` (`L̃ = L B`)
   preserves innovation covariances and exact invariant-subspace Kalman updates with zero
   approximation error on any orthonormal basis `Q ∈ ℝ^{p × r}` (`Qᵀ Q = I_r`).
2. **Truncated-SVD / Gavish–Donoho subspaces**: any truncated orthonormal basis `Q_r` with
   `Q_rᵀ Q_r = I_r` (including `--sv-tol auto`) induces symmetric, idempotent, mutually orthogonal
   projectors `Π_r = Q_r Q_rᵀ` and `I - Π_r`, so every theorem in `SubspaceKalman` applies verbatim.
3. **Unbounded random-walk / CR-SKF variance growth vs stationary OU invariance**: iterating
   `P_{k+1} = P_k + Q` grows linearly without bound (`P_k = P_0 + k Q`), whereas iterating the
   stationary OU step `P_{k+1} = a² P_k + (1 - a²) P_0` keeps `P_k = P_0` for all `k : ℕ`.
4. **Zeffiro `kf_sL_update.m:18` defect**: for any positive resolution diagonal `d > 0`,
   the exact sLORETA weight `1 / √d` yields unit standardized variance (`(1 / √d)² * d = 1`),
   whereas omitting `√` (`1 / d`) yields variance `1 / d`, which equals `1` if and only if `d = 1`.

Machine-checked here (zero `sorry`):
* `factored_prior_innovation_eq`
* `factored_subspace_cov_update`
* `factored_subspace_mean_in_range`
* `truncated_svd_projection_idempotent`
* `random_walk_cov_unbounded_growth`
* `stationary_ou_cov_iterated_invariant`
* `zeffiro_sloreta_sqrt_vs_omitted_sqrt`

Not checked: Marchenko–Pastur asymptotic distribution of singular values (Gavish & Donoho 2014)
and floating-point rounding.
-/

open Matrix EegOpenProblems.SubspaceKalman

namespace EegOpenProblems.FactoredSubspacePrior

variable {m n p r : Type*} [Fintype m] [Fintype n] [Fintype p] [Fintype r]
  [DecidableEq m] [DecidableEq n] [DecidableEq p] [DecidableEq r]

omit [Fintype m] [DecidableEq m] [DecidableEq n] [DecidableEq p] in
/-- For a factored spatial prior `P = B * P̃ * Bᵀ` and whitened lead field `L̃ = L * B`,
the sensor innovation covariance `L P Lᵀ + R` equals `L̃ P̃ L̃ᵀ + R` identically, and the
source-sensor cross-covariance factors as `P Lᵀ = B * (P̃ * L̃ᵀ)`. -/
theorem factored_prior_innovation_eq (L : Matrix m n ℝ) (B : Matrix n p ℝ)
    (Ptilde : Matrix p p ℝ) (R : Matrix m m ℝ) :
    let P := B * Ptilde * Bᵀ
    let Ltilde := L * B
    L * P * Lᵀ + R = Ltilde * Ptilde * Ltildeᵀ + R ∧
      P * Lᵀ = B * (Ptilde * Ltildeᵀ) := by
  intro P Ltilde
  constructor
  · simp only [P, Ltilde, transpose_mul, Matrix.mul_assoc]
  · simp only [P, Ltilde, transpose_mul, Matrix.mul_assoc]

omit [DecidableEq m] [DecidableEq n] in
/-- Exact Kalman covariance update under a factored prior `P = B * subspaceCov Q σ M * Bᵀ`
when the whitened lead field factors as `L * B = RLᵀ * Qᵀ` with `Qᵀ * Q = 1`:
the full `n × n` covariance update stays strictly inside `B * subspaceCov Q σ (·) * Bᵀ`
with unchanged complement scale `σ` and exact `r × r` inner update `M - M RL S⁻¹ RLᵀ M`. -/
theorem factored_subspace_cov_update (L : Matrix m n ℝ) (B : Matrix n p ℝ)
    (Q : Matrix p r ℝ) (hQ : Qᵀ * Q = 1)
    (σ : ℝ) (M : Matrix r r ℝ) (hM : Mᵀ = M)
    (RL : Matrix r m ℝ) (hFact : L * B = RLᵀ * Qᵀ) (Sinv : Matrix m m ℝ) :
    let P := B * subspaceCov Q σ M * Bᵀ
    P - (P * Lᵀ) * Sinv * (L * P) =
      B * subspaceCov Q σ (M - M * RL * Sinv * RLᵀ * M) * Bᵀ := by
  intro P
  have hSub := subspaceCov_update Q hQ σ M hM RL Sinv
  have hLtilde : (L * B)ᵀ = (RLᵀ * Qᵀ)ᵀ := congrArg transpose hFact
  have hPL : P * Lᵀ = B * (subspaceCov Q σ M * (RLᵀ * Qᵀ)ᵀ) := by
    calc
      P * Lᵀ = B * subspaceCov Q σ M * (Bᵀ * Lᵀ) := by simp only [P, Matrix.mul_assoc]
      _ = B * subspaceCov Q σ M * (L * B)ᵀ := by rw [← transpose_mul]
      _ = B * (subspaceCov Q σ M * (RLᵀ * Qᵀ)ᵀ) := by rw [hLtilde, Matrix.mul_assoc]
  have hLP : L * P = ((RLᵀ * Qᵀ) * subspaceCov Q σ M) * Bᵀ := by
    calc
      L * P = (L * B) * subspaceCov Q σ M * Bᵀ := by simp only [P, Matrix.mul_assoc]
      _ = ((RLᵀ * Qᵀ) * subspaceCov Q σ M) * Bᵀ := by rw [hFact]
  rw [hPL, hLP]
  calc
    B * subspaceCov Q σ M * Bᵀ -
        B * (subspaceCov Q σ M * (RLᵀ * Qᵀ)ᵀ) * Sinv *
          ((RLᵀ * Qᵀ) * subspaceCov Q σ M * Bᵀ)
      = B * (subspaceCov Q σ M -
          subspaceCov Q σ M * (RLᵀ * Qᵀ)ᵀ * Sinv * ((RLᵀ * Qᵀ) * subspaceCov Q σ M)) * Bᵀ := by
        simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_assoc]
    _ = B * subspaceCov Q σ (M - M * RL * Sinv * RLᵀ * M) * Bᵀ := by
        rw [hSub]

omit [DecidableEq m] [DecidableEq n] in
/-- Every Kalman innovation correction `K *ᵥ y = (P * Lᵀ * S⁻¹) *ᵥ y` under a factored prior
`P = B * subspaceCov Q σ M * Bᵀ` lies strictly inside `range(B * Q)`. -/
theorem factored_subspace_mean_in_range (L : Matrix m n ℝ) (B : Matrix n p ℝ)
    (Q : Matrix p r ℝ) (hQ : Qᵀ * Q = 1)
    (σ : ℝ) (M : Matrix r r ℝ)
    (RL : Matrix r m ℝ) (hFact : L * B = RLᵀ * Qᵀ)
    (Sinv : Matrix m m ℝ) (y : m → ℝ) :
    let P := B * subspaceCov Q σ M * Bᵀ
    (P * Lᵀ * Sinv) *ᵥ y = (B * Q) *ᵥ ((M * RL * Sinv) *ᵥ y) := by
  intro P
  have hLtilde : (L * B)ᵀ = (RLᵀ * Qᵀ)ᵀ := congrArg transpose hFact
  have hMul := subspaceCov_mul_leadfield_transpose Q hQ σ M RL
  have hPL : P * Lᵀ = (B * Q) * (M * RL) := by
    calc
      P * Lᵀ = B * subspaceCov Q σ M * (Bᵀ * Lᵀ) := by simp only [P, Matrix.mul_assoc]
      _ = B * (subspaceCov Q σ M * (L * B)ᵀ) := by rw [← transpose_mul, Matrix.mul_assoc]
      _ = B * (subspaceCov Q σ M * (RLᵀ * Qᵀ)ᵀ) := by rw [hLtilde]
      _ = B * (Q * (M * RL)) := by rw [hMul]
      _ = (B * Q) * (M * RL) := by rw [Matrix.mul_assoc]
  rw [hPL]
  simp only [Matrix.mulVec_mulVec, Matrix.mul_assoc]

omit [Fintype m] [Fintype p] [DecidableEq m] [DecidableEq p] in
/-- Any truncated orthonormal singular basis `Q : Matrix n r ℝ` (`Qᵀ * Q = 1`, e.g. selected by
Gavish–Donoho optimal singular-value hard thresholding) induces symmetric, idempotent, mutually
orthogonal projectors `Π = Q * Qᵀ` and `Π⊥ = 1 - Q * Qᵀ`. -/
theorem truncated_svd_projection_idempotent (Q : Matrix n r ℝ) (hQ : Qᵀ * Q = 1) :
    let Pi := Q * Qᵀ
    let PiPerp := (1 : Matrix n n ℝ) - Q * Qᵀ
    Piᵀ = Pi ∧ Pi * Pi = Pi ∧ PiPerpᵀ = PiPerp ∧ PiPerp * PiPerp = PiPerp ∧ Pi * PiPerp = 0 := by
  intro Pi PiPerp
  have hPiSym : Piᵀ = Pi := by
    simp only [Pi, transpose_mul, transpose_transpose]
  have hPiIdem : Pi * Pi = Pi := by
    calc
      (Q * Qᵀ) * (Q * Qᵀ) = Q * (Qᵀ * Q) * Qᵀ := by simp only [Matrix.mul_assoc]
      _ = Q * Qᵀ := by rw [hQ, Matrix.mul_one]
  have hPerpSym : PiPerpᵀ = PiPerp := by
    simp only [PiPerp, transpose_sub, transpose_one, transpose_mul, transpose_transpose]
  have hProd : Pi * PiPerp = 0 := by
    change Pi * (1 - Pi) = 0
    rw [Matrix.mul_sub, Matrix.mul_one, hPiIdem, sub_self]
  have hPerpIdem : PiPerp * PiPerp = PiPerp := by
    change (1 - Pi) * (1 - Pi) = 1 - Pi
    simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one, hPiIdem]
    abel
  exact ⟨hPiSym, hPiIdem, hPerpSym, hPerpIdem, hProd⟩

/-- Iterating unconstrained random-walk prediction `P_{k+1} = P_k + Q` `k` times yields
`P_0 + (k : ℝ) • Q`, so for any direction `v` with `v ⬝ᵥ Q *ᵥ v > 0` the prior variance grows
strictly without bound (explaining random-walk / unconstrained CR-SKF variance drift). -/
def rwPredictStep (Q : Matrix n n ℝ) (P : Matrix n n ℝ) : Matrix n n ℝ := P + Q

omit [Fintype m] [Fintype p] [Fintype r] [DecidableEq m] [DecidableEq n] [DecidableEq p]
  [DecidableEq r] in
theorem random_walk_cov_unbounded_growth (P₀ Q : Matrix n n ℝ) :
    (∀ k : ℕ, (rwPredictStep Q)^[k] P₀ = P₀ + (k : ℝ) • Q) ∧
      (∀ (v : n → ℝ), 0 < v ⬝ᵥ (Q *ᵥ v) → ∀ C : ℝ, ∃ k : ℕ,
        C < v ⬝ᵥ (((rwPredictStep Q)^[k] P₀) *ᵥ v)) := by
  have hclosed : ∀ k : ℕ, (rwPredictStep Q)^[k] P₀ = P₀ + (k : ℝ) • Q := by
    intro k
    induction k with
    | zero =>
      simp
    | succ k ih =>
      rw [Function.iterate_succ_apply', ih, rwPredictStep, Nat.cast_succ, add_smul, one_smul,
        add_assoc]
  refine ⟨hclosed, ?_⟩
  intro v hv C
  obtain ⟨k, hk⟩ := exists_nat_gt ((C - v ⬝ᵥ (P₀ *ᵥ v)) / (v ⬝ᵥ (Q *ᵥ v)))
  refine ⟨k, ?_⟩
  rw [hclosed k, Matrix.add_mulVec, Matrix.smul_mulVec, dotProduct_add, dotProduct_smul,
    smul_eq_mul]
  have hmul : C - v ⬝ᵥ (P₀ *ᵥ v) < (k : ℝ) * (v ⬝ᵥ (Q *ᵥ v)) := (div_lt_iff₀ hv).mp hk
  linarith

/-- Stationary Ornstein–Uhlenbeck prediction step `P ↦ a² • P + (1 - a²) • P₀`. -/
def ouPredictStep (a : ℝ) (P₀ : Matrix n n ℝ) (P : Matrix n n ℝ) : Matrix n n ℝ :=
  (a ^ 2) • P + (1 - a ^ 2) • P₀

omit [Fintype m] [Fintype n] [Fintype p] [Fintype r]
  [DecidableEq m] [DecidableEq n] [DecidableEq p] [DecidableEq r] in
/-- Iterating stationary OU prediction preserves `P₀` identically at every horizon `k : ℕ`,
eliminating the unbounded random-walk variance growth proved in
`random_walk_cov_unbounded_growth`. -/
theorem stationary_ou_cov_iterated_invariant (a : ℝ) (P₀ : Matrix n n ℝ) (k : ℕ) :
    (ouPredictStep a P₀)^[k] P₀ = P₀ := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Function.iterate_succ_apply', ih, ouPredictStep, ← add_smul]
    simp

/-- Exact algebraic characterization of the upstream Zeffiro `kf_sL_update.m:18` bug
(`method == '2'` writes `w_t = 1 ./ sum(G.' .* B, 1)'` instead of `1 ./ sqrt(...)`):
for any positive resolution diagonal `d > 0`, the exact weight `1 / √d` normalizes the
standardized variance to `1`, whereas omitting `√` (`1 / d`) yields variance `1 / d`,
which equals `1` if and only if `d = 1`. -/
theorem zeffiro_sloreta_sqrt_vs_omitted_sqrt {d : ℝ} (hd : 0 < d) :
    let wExact := 1 / Real.sqrt d
    let wBug := 1 / d
    wExact ^ 2 * d = 1 ∧ wBug ^ 2 * d = 1 / d ∧ (wBug ^ 2 * d = 1 ↔ d = 1) := by
  intro wExact wBug
  have hdne : d ≠ 0 := ne_of_gt hd
  have hsq : Real.sqrt d ^ 2 = d := Real.sq_sqrt (le_of_lt hd)
  have hExact : wExact ^ 2 * d = 1 := by
    simp only [wExact, div_pow, one_pow, hsq]
    field_simp [hdne]
  have hBug : wBug ^ 2 * d = 1 / d := by
    simp only [wBug]
    field_simp [hdne]
  have hIff : wBug ^ 2 * d = 1 ↔ d = 1 := by
    rw [hBug, one_div, inv_eq_one]
  exact ⟨hExact, hBug, hIff⟩

end EegOpenProblems.FactoredSubspacePrior
