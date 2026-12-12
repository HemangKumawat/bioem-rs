import Mathlib

/-!
# Algebraic Two-Grid Multigrid (AMG) Energy-Norm Contraction

Machine-checked algebraic two-grid Galerkin energy-norm contraction bounds (given a smoother
energy contraction factor `ρ`, without asserting mesh-independence of `ρ` itself):

* `galerkin_coarse_proj_idempotent` — for Galerkin coarse matrix `K_c = Pᵀ K P` with inverse
  `KcInv`, `Π_c = P K_c⁻¹ Pᵀ K` satisfies `Π_c * Π_c = Π_c` and `K * Π_c = Π_cᵀ * K`.
* `galerkin_coarse_error_k_orthogonal` — the coarse-grid error propagator `C = 1 - Π_c` satisfies
  `Cᵀ * K * C = K * C`, `Cᵀ * K * Π_c = 0`, and the exact Pythagorean `K`-energy decomposition
  `eᵀ K e = (C e)ᵀ K (C e) + (Π_c e)ᵀ K (Π_c e)`.
* `galerkin_coarse_energy_nonincreasing` — for any SPD/PSD stiffness `K = Bᵀ B`, coarse-grid
  correction NEVER increases `K`-energy: `(C e)ᵀ K (C e) ≤ eᵀ K e`.
* `two_grid_energy_contraction` — if the smoother `S` satisfies `(S e)ᵀ K (S e) ≤ ρ² (eᵀ K e)`
  for `K = Bᵀ B`, then the two-grid AMG operator `E_TG = C * S` contracts `K`-energy by at least
  `ρ²`, and `k` cycles contract geometrically by `(ρ²) ^ k`.
-/

open Matrix

namespace EegOpenProblems.TwoGridAmg

variable {n c : Type*} [Fintype n] [Fintype c] [DecidableEq n] [DecidableEq c]

/-- Galerkin coarse-grid projection `Π_c = P * KcInv * Pᵀ * K`. -/
def coarseProj (K : Matrix n n ℝ) (P : Matrix n c ℝ) (KcInv : Matrix c c ℝ) : Matrix n n ℝ :=
  P * KcInv * Pᵀ * K

omit [DecidableEq n] in
/-- Coarse-grid projection `Π_c = P K_c⁻¹ Pᵀ K` is idempotent (`Π_c² = Π_c`) and `K`-symmetric
(`K Π_c = Π_cᵀ K`) whenever `K` and `K_c⁻¹` are symmetric and `K_c⁻¹ (Pᵀ K P) = 1`. -/
theorem galerkin_coarse_proj_idempotent
    (K : Matrix n n ℝ) (P : Matrix n c ℝ) (KcInv : Matrix c c ℝ)
    (hK_sym : Kᵀ = K) (hKc_sym : KcInvᵀ = KcInv)
    (hKc_inv : KcInv * (Pᵀ * K * P) = 1) :
    let Pc := coarseProj K P KcInv
    (Pc * Pc = Pc) ∧ (K * Pc = Pcᵀ * K) := by
  intro Pc
  constructor
  · unfold Pc coarseProj
    calc
      (P * KcInv * Pᵀ * K) * (P * KcInv * Pᵀ * K)
        = P * (KcInv * (Pᵀ * K * P)) * KcInv * Pᵀ * K := by simp only [Matrix.mul_assoc]
      _ = P * KcInv * Pᵀ * K := by rw [hKc_inv, Matrix.mul_one]
  · unfold Pc coarseProj
    simp only [Matrix.transpose_mul, Matrix.transpose_transpose, hK_sym, hKc_sym, Matrix.mul_assoc]

/-- Exact `K`-orthogonality and Pythagorean `K`-energy decomposition of the Galerkin coarse-grid
error propagator `C = 1 - Π_c`:
`(1)` `Cᵀ K C = K C`, `(2)` `Cᵀ K Π_c = 0`, and
`(3)` `eᵀ K e = (C e)ᵀ K (C e) + (Π_c e)ᵀ K (Π_c e)`. -/
theorem galerkin_coarse_error_k_orthogonal
    (K : Matrix n n ℝ) (P : Matrix n c ℝ) (KcInv : Matrix c c ℝ)
    (hK_sym : Kᵀ = K) (hKc_sym : KcInvᵀ = KcInv)
    (hKc_inv : KcInv * (Pᵀ * K * P) = 1) (e : n → ℝ) :
    let Pc := coarseProj K P KcInv
    let C := (1 : Matrix n n ℝ) - Pc
    (Cᵀ * K * C = K * C) ∧
    (Cᵀ * K * Pc = 0) ∧
    (dotProduct e (K *ᵥ e) =
      dotProduct (C *ᵥ e) (K *ᵥ (C *ᵥ e)) + dotProduct (Pc *ᵥ e) (K *ᵥ (Pc *ᵥ e))) := by
  intro Pc C
  obtain ⟨hIdem, hKsym⟩ := galerkin_coarse_proj_idempotent K P KcInv hK_sym hKc_sym hKc_inv
  have hCK : Cᵀ * K = K * C := by
    unfold C
    rw [Matrix.transpose_sub, Matrix.transpose_one, Matrix.sub_mul, Matrix.one_mul,
      Matrix.mul_sub, Matrix.mul_one, hKsym]
  have hCKPc : Cᵀ * K * Pc = 0 := by
    rw [hCK]
    unfold C
    rw [Matrix.mul_assoc, Matrix.sub_mul, Matrix.one_mul, hIdem, sub_self, Matrix.mul_zero]
  have hCKC : Cᵀ * K * C = K * C := by
    rw [hCK]
    calc
      K * C * C = K * (C * C) := Matrix.mul_assoc K C C
      _ = K * C := by
        have hCC : C * C = C := by
          unfold C
          rw [Matrix.sub_mul, Matrix.one_mul, Matrix.mul_sub, Matrix.mul_one, hIdem, sub_self,
            sub_zero]
        rw [hCC]
  have hPcKPc : Pcᵀ * K * Pc = K * Pc := by
    rw [← hKsym, Matrix.mul_assoc, hIdem]
  have hPyth : dotProduct e (K *ᵥ e) =
      dotProduct (C *ᵥ e) (K *ᵥ (C *ᵥ e)) + dotProduct (Pc *ᵥ e) (K *ᵥ (Pc *ᵥ e)) := by
    have h1 : dotProduct (C *ᵥ e) (K *ᵥ (C *ᵥ e)) = dotProduct e ((K * C) *ᵥ e) := by
      calc
        dotProduct (C *ᵥ e) (K *ᵥ (C *ᵥ e))
          = dotProduct (K *ᵥ (C *ᵥ e)) (C *ᵥ e) := dotProduct_comm _ _
        _ = dotProduct ((K *ᵥ (C *ᵥ e)) ᵥ* C) e := by rw [Matrix.dotProduct_mulVec]
        _ = dotProduct (Cᵀ *ᵥ (K *ᵥ (C *ᵥ e))) e := by rw [Matrix.mulVec_transpose]
        _ = dotProduct e ((Cᵀ * K * C) *ᵥ e) := by
          rw [dotProduct_comm, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, Matrix.mul_assoc]
        _ = dotProduct e ((K * C) *ᵥ e) := by rw [hCKC]
    have h2 : dotProduct (Pc *ᵥ e) (K *ᵥ (Pc *ᵥ e)) = dotProduct e ((K * Pc) *ᵥ e) := by
      calc
        dotProduct (Pc *ᵥ e) (K *ᵥ (Pc *ᵥ e))
          = dotProduct (K *ᵥ (Pc *ᵥ e)) (Pc *ᵥ e) := dotProduct_comm _ _
        _ = dotProduct ((K *ᵥ (Pc *ᵥ e)) ᵥ* Pc) e := by rw [Matrix.dotProduct_mulVec]
        _ = dotProduct (Pcᵀ *ᵥ (K *ᵥ (Pc *ᵥ e))) e := by rw [Matrix.mulVec_transpose]
        _ = dotProduct e ((Pcᵀ * K * Pc) *ᵥ e) := by
          rw [dotProduct_comm, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, Matrix.mul_assoc]
        _ = dotProduct e ((K * Pc) *ᵥ e) := by rw [hPcKPc]
    have hsum : K * C + K * Pc = K := by
      unfold C
      rw [Matrix.mul_sub, Matrix.mul_one, sub_add_cancel]
    rw [h1, h2, ← dotProduct_add, ← Matrix.add_mulVec, hsum]
  exact ⟨hCKC, hCKPc, hPyth⟩

/-- Coarse-grid Galerkin correction NEVER increases `K`-energy for any PSD stiffness `K = Bᵀ B`:
`(C e)ᵀ K (C e) ≤ eᵀ K e`. -/
theorem galerkin_coarse_energy_nonincreasing
    (B : Matrix n n ℝ) (P : Matrix n c ℝ) (KcInv : Matrix c c ℝ)
    (hKc_sym : KcInvᵀ = KcInv)
    (hKc_inv : KcInv * (Pᵀ * (Bᵀ * B) * P) = 1) (e : n → ℝ) :
    let K := Bᵀ * B
    let C := (1 : Matrix n n ℝ) - coarseProj K P KcInv
    dotProduct (C *ᵥ e) (K *ᵥ (C *ᵥ e)) ≤ dotProduct e (K *ᵥ e) := by
  intro K C
  have hK_sym : Kᵀ = K := by
    unfold K
    rw [Matrix.transpose_mul, Matrix.transpose_transpose]
  obtain ⟨_, _, hPyth⟩ :=
    galerkin_coarse_error_k_orthogonal K P KcInv hK_sym hKc_sym hKc_inv e
  set Pc := coarseProj K P KcInv
  have hPc_nonneg : 0 ≤ dotProduct (Pc *ᵥ e) (K *ᵥ (Pc *ᵥ e)) := by
    have h : dotProduct (Pc *ᵥ e) (K *ᵥ (Pc *ᵥ e)) =
        dotProduct (B *ᵥ (Pc *ᵥ e)) (B *ᵥ (Pc *ᵥ e)) := by
      unfold K
      rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]
    rw [h]
    exact Finset.sum_nonneg (fun i _ => mul_self_nonneg ((B *ᵥ (Pc *ᵥ e)) i))
  linarith

/-- Galerkin Coarse-Grid Preservation of a Smoother Energy Contraction Bound:
given ANY operator `S` satisfying the global `K`-energy contraction hypothesis
`(S v)ᵀ K (S v) ≤ ρ² (vᵀ K v)` for `K = Bᵀ B`, composing with the Galerkin coarse-grid
error projector `C = I - P_K` cannot increase `K`-energy, so `E = C * S` inherits the same
geometric factor `(ρ²)^k`.

**Scope note:** Local smoothers (Jacobi, Gauss–Seidel, `ℓ₁`-Jacobi) satisfy a uniform `ρ < 1`
only on high-frequency modes (on smooth modes `ρ → 1 - O(h²)` as `h → 0`). Proving mesh-independent
two-grid convergence (`ρ` independent of `h`) additionally requires the smoothing property combined
with the weak approximation property (Hackbusch 1985; Falgout & Vassilevski 2004 Theorem 4.3),
which is NOT formalized in this algebraic lemma. -/
theorem two_grid_energy_contraction
    (B : Matrix n n ℝ) (P : Matrix n c ℝ) (KcInv : Matrix c c ℝ) (S : Matrix n n ℝ) (ρ : ℝ)
    (hKc_sym : KcInvᵀ = KcInv)
    (hKc_inv : KcInv * (Pᵀ * (Bᵀ * B) * P) = 1)
    (hSmooth : ∀ v : n → ℝ,
      dotProduct (S *ᵥ v) ((Bᵀ * B) *ᵥ (S *ᵥ v)) ≤ ρ ^ 2 * dotProduct v ((Bᵀ * B) *ᵥ v))
    (k : ℕ) (e : n → ℝ) :
    let K := Bᵀ * B
    let E := ((1 : Matrix n n ℝ) - coarseProj K P KcInv) * S
    dotProduct ((E ^ k) *ᵥ e) (K *ᵥ ((E ^ k) *ᵥ e)) ≤ (ρ ^ 2) ^ k * dotProduct e (K *ᵥ e) := by
  intro K E
  have hStep : ∀ v : n → ℝ,
      dotProduct (E *ᵥ v) (K *ᵥ (E *ᵥ v)) ≤ ρ ^ 2 * dotProduct v (K *ᵥ v) := by
    intro v
    have h1 : dotProduct (E *ᵥ v) (K *ᵥ (E *ᵥ v)) ≤ dotProduct (S *ᵥ v) (K *ᵥ (S *ᵥ v)) := by
      have hEv : E *ᵥ v = ((1 : Matrix n n ℝ) - coarseProj K P KcInv) *ᵥ (S *ᵥ v) := by
        unfold E
        rw [Matrix.mulVec_mulVec]
      rw [hEv]
      exact galerkin_coarse_energy_nonincreasing B P KcInv hKc_sym hKc_inv (S *ᵥ v)
    exact le_trans h1 (hSmooth v)
  induction k with
  | zero =>
    simp [Matrix.one_mulVec]
  | succ k ih =>
    have hPow : E ^ (k + 1) *ᵥ e = E *ᵥ ((E ^ k) *ᵥ e) := by
      rw [pow_succ', Matrix.mulVec_mulVec]
    rw [hPow, pow_succ']
    have hstep_k := hStep ((E ^ k) *ᵥ e)
    have hmul : ρ ^ 2 * dotProduct ((E ^ k) *ᵥ e) (K *ᵥ ((E ^ k) *ᵥ e)) ≤
        ρ ^ 2 * ((ρ ^ 2) ^ k * dotProduct e (K *ᵥ e)) :=
      mul_le_mul_of_nonneg_left ih (sq_nonneg ρ)
    simpa only [mul_assoc] using le_trans hstep_k hmul

end EegOpenProblems.TwoGridAmg
