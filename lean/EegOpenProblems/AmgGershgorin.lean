import Mathlib

/-!
# Exact L1-Jacobi Operator Bound (`-D_L1 ⪯ A ⪯ D_L1`) for GPU AMG Chebyshev Smoothers

Certifies the mathematical smoother bound behind our Blackwell RTX 5070 Ti `duneuro-amgx`
`pcg_classical_cheb.json` fix: NVIDIA AMGX's `cheb_solver.cu` (`mode=2`) hardcoded `λ_max = 0.9`,
which fails on high-contrast bioelectromagnetic FEM stiffness matrices (e.g. `207×` skull-CSF jump),
whereas the L1-lumped Jacobi diagonal `D_L1 = diag(∑_j |A_ij|)` unconditionally bounds the
preconditioned spectrum inside `[-1, 1]` (and `(0, 1]` for SPD stiffness matrices) for ANY mesh
and ANY conductivity contrast, with zero power iterations.

Machine-checked here (zero `sorry`) via the symmetric Schur test:
* `l1_jacobi_abs_qf_le` — `|vᵀ A v| ≤ vᵀ D_L1 v` for every symmetric `A` and every vector `v`.
* `l1_jacobi_upper_bound` — `vᵀ A v ≤ vᵀ D_L1 v` (i.e. `A ⪯ D_L1` in Loewner order).
* `l1_jacobi_eigenvalue_le_one` — every real eigenpair `A v = λ (D_L1 v)` with `vᵀ D_L1 v > 0`
  satisfies `|λ| ≤ 1`.

Not checked: the two-grid AMG approximation property or floating-point rounding inside CUDA kernels.
-/

open Matrix Finset

namespace EegOpenProblems.AmgGershgorin

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- L1-lumped Jacobi diagonal `D_L1 = diag(∑_j |A_ij|)`. -/
def l1Diag (A : Matrix n n ℝ) : Matrix n n ℝ :=
  Matrix.diagonal (fun i => ∑ j, |A i j|)

/-- Symmetric Schur-test inequality: `|vᵀ A v| ≤ vᵀ D_L1 v` for any symmetric real matrix `A`. -/
theorem l1_jacobi_abs_qf_le (A : Matrix n n ℝ) (hA : Aᵀ = A) (v : n → ℝ) :
    |v ⬝ᵥ (A *ᵥ v)| ≤ v ⬝ᵥ (l1Diag A *ᵥ v) := by
  have h1 : v ⬝ᵥ (A *ᵥ v) = ∑ i, ∑ j, A i j * (v i * v j) := by
    simp only [dotProduct, mulVec, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    ring
  have h2 : v ⬝ᵥ (l1Diag A *ᵥ v) = ∑ i, ∑ j, |A i j| * (v i ^ 2) := by
    simp only [l1Diag, dotProduct, mulVec_diagonal]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  have hsym : (∑ i, ∑ j, |A i j| * (v j ^ 2)) = ∑ i, ∑ j, |A i j| * (v i ^ 2) := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    have hij : A j i = A i j := by
      have := congrFun (congrFun hA i) j
      simpa [transpose_apply] using this
    rw [hij]
  have hbound : |∑ i, ∑ j, A i j * (v i * v j)|
      ≤ ∑ i, ∑ j, |A i j| * ((v i ^ 2 + v j ^ 2) / 2) := by
    calc
      |∑ i, ∑ j, A i j * (v i * v j)|
        ≤ ∑ i, |∑ j, A i j * (v i * v j)| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ i, ∑ j, |A i j * (v i * v j)| :=
        Finset.sum_le_sum fun i _ => Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ i, ∑ j, |A i j| * ((v i ^ 2 + v j ^ 2) / 2) := by
        refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_
        rw [abs_mul, abs_mul]
        have hab : |v i| * |v j| ≤ (v i ^ 2 + v j ^ 2) / 2 := by
          have hsq : 0 ≤ (|v i| - |v j|) ^ 2 := sq_nonneg _
          have : |v i| ^ 2 = v i ^ 2 := sq_abs (v i)
          have : |v j| ^ 2 = v j ^ 2 := sq_abs (v j)
          nlinarith
        exact mul_le_mul_of_nonneg_left hab (abs_nonneg _)
  have hsplit : (∑ i, ∑ j, |A i j| * ((v i ^ 2 + v j ^ 2) / 2))
      = ∑ i, ∑ j, |A i j| * (v i ^ 2) := by
    have hterm : ∀ i j : n,
        |A i j| * ((v i ^ 2 + v j ^ 2) / 2) =
          (|A i j| * v i ^ 2) / 2 + (|A i j| * v j ^ 2) / 2 := fun i j => by ring
    simp_rw [hterm, Finset.sum_add_distrib, ← Finset.sum_div]
    rw [hsym]
    ring
  rw [h1, h2]
  exact hbound.trans_eq hsplit

/-- Loewner-order upper bound `vᵀ A v ≤ vᵀ D_L1 v` for any symmetric real matrix `A`. -/
theorem l1_jacobi_upper_bound (A : Matrix n n ℝ) (hA : Aᵀ = A) (v : n → ℝ) :
    v ⬝ᵥ (A *ᵥ v) ≤ v ⬝ᵥ (l1Diag A *ᵥ v) :=
  (le_abs_self _).trans (l1_jacobi_abs_qf_le A hA v)

/-- Every generalized real eigenpair `A v = λ (D_L1 v)` with `vᵀ D_L1 v > 0` satisfies `|λ| ≤ 1`,
certifying `λ_max(D_L1⁻¹ A) ≤ 1` for Chebyshev smoothers on arbitrary conductivity contrasts. -/
theorem l1_jacobi_eigenvalue_le_one (A : Matrix n n ℝ) (hA : Aᵀ = A)
    (v : n → ℝ) (lam : ℝ) (heig : A *ᵥ v = lam • (l1Diag A *ᵥ v))
    (hpos : 0 < v ⬝ᵥ (l1Diag A *ᵥ v)) :
    |lam| ≤ 1 := by
  have hqf := l1_jacobi_abs_qf_le A hA v
  rw [heig, dotProduct_smul, smul_eq_mul, abs_mul, abs_of_pos hpos] at hqf
  nlinarith

end EegOpenProblems.AmgGershgorin
