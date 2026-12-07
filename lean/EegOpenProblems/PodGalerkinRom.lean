import Mathlib

/-!
# Parametric POD-Galerkin Reduced-Order Forward Model: Offline-Online Exactness,
# Céa Energy Optimality & Certified A-Posteriori Residual Bound

Problems `calibration-uncertainty`, `model-error-bae`, `tes-robust`, and realistic-head UQ
(IBB, University of Münster & Tampere University).

For a multi-compartment tetrahedral FEM stiffness matrix `K(σ) = ∑ c, σ c • Kcomp c`
and a reduced POD basis `V : Matrix n r ℝ` (`r ≪ n`, e.g. `r = 24` vs `n = 885,214` on WWU-6c):
the reduced Galerkin solution `u_r = V *ᵥ a` solves `(Vᵀ K(σ) V) a = Vᵀ b`.

Machine-checked here (zero `sorry`):
* `pod_affine_stiffness_proj` — exact offline-online decomposition:
  `Vᵀ (∑ c, σ c • Kcomp c) V = ∑ c, σ c • (Vᵀ Kcomp c V)`.
* `pod_galerkin_orthogonality` — for `K u = b` and `(Vᵀ K V) a = Vᵀ b`, every test vector `V w`
  satisfies `(V w) ⬝ᵥ K (u - V a) = 0`.
* `pod_energy_pythagoras` — for symmetric `K`, the energy-norm error splits orthogonally:
  `e(w)ᵀ K e(w) = e(a)ᵀ K e(a) + (V a - V w)ᵀ K (V a - V w)`.
* `pod_cea_optimality` — for symmetric PSD `K`, the POD-Galerkin approximation `V a` is the
  global minimizer of energy-norm error over all `w ∈ ℝ^r`.
* `pod_aposteriori_energy_bound` — if `K` is symmetric coercive (`xᵀ K x ≥ α ‖x‖₂²`, `α > 0`)
  and `res = b - K (V a)` is the true full-mesh residual, then
  `α * ((u - V a)ᵀ K (u - V a)) ≤ res ⬝ᵥ res` (certified, computable online error bound!).
* `pod_exact_reproduction_in_span` — if the true solution `u = V c` lies in the POD subspace
  and `Vᵀ K V` is invertible, then `V a = u` identically.

Not checked: snapshot selection optimality (greedy vs LHS-POD) and floating-point rounding.
-/

open Matrix

namespace EegOpenProblems.PodGalerkinRom

variable {n r ι : Type*} [Fintype n] [Fintype ι]

/-- Exact offline-online affine stiffness projection:
`Vᵀ (∑ c, σ c • Kcomp c) V = ∑ c, σ c • (Vᵀ Kcomp c V)`. -/
theorem pod_affine_stiffness_proj (V : Matrix n r ℝ) (σ : ι → ℝ)
    (Kcomp : ι → Matrix n n ℝ) :
    Vᵀ * (∑ c, σ c • Kcomp c) * V = ∑ c, σ c • (Vᵀ * Kcomp c * V) := by
  simp only [Matrix.mul_sum, Matrix.sum_mul, Matrix.mul_smul, Matrix.smul_mul]

/-- Exact Galerkin orthogonality in the `K`-energy bilinear form:
if `K u = b` and `(Vᵀ K V) a = Vᵀ b`, then `(V w) ⬝ᵥ K (u - V a) = 0` for all `w`. -/
theorem pod_galerkin_orthogonality [Fintype r] (K : Matrix n n ℝ) (V : Matrix n r ℝ)
    (u b : n → ℝ) (a w : r → ℝ)
    (hFull : K *ᵥ u = b) (hRom : (Vᵀ * K * V) *ᵥ a = Vᵀ *ᵥ b) :
    (V *ᵥ w) ⬝ᵥ (K *ᵥ (u - V *ᵥ a)) = 0 := by
  set y : n → ℝ := K *ᵥ (u - V *ᵥ a)
  have h1 : (V *ᵥ w) ⬝ᵥ y = w ⬝ᵥ (Vᵀ *ᵥ y) := by
    calc
      (V *ᵥ w) ⬝ᵥ y = y ⬝ᵥ (V *ᵥ w) := dotProduct_comm _ _
      _ = (y ᵥ* V) ⬝ᵥ w := by rw [Matrix.dotProduct_mulVec]
      _ = (Vᵀ *ᵥ y) ⬝ᵥ w := by rw [Matrix.mulVec_transpose]
      _ = w ⬝ᵥ (Vᵀ *ᵥ y) := dotProduct_comm _ _
  rw [h1]
  simp only [y, Matrix.mulVec_sub, hFull]
  have h2 : Vᵀ *ᵥ (K *ᵥ (V *ᵥ a)) = (Vᵀ * K * V) *ᵥ a := by
    simp only [Matrix.mulVec_mulVec, Matrix.mul_assoc]
  rw [h2, hRom, sub_self, dotProduct_zero]

/-- Exact energy-norm Pythagorean identity for any symmetric stiffness `K` and any `w ∈ ℝ^r`:
`(u - V w)ᵀ K (u - V w) = (u - V a)ᵀ K (u - V a) + (V a - V w)ᵀ K (V a - V w)`. -/
theorem pod_energy_pythagoras [Fintype r] (K : Matrix n n ℝ) (hKsym : Kᵀ = K)
    (V : Matrix n r ℝ) (u b : n → ℝ) (a w : r → ℝ)
    (hFull : K *ᵥ u = b) (hRom : (Vᵀ * K * V) *ᵥ a = Vᵀ *ᵥ b) :
    (u - V *ᵥ w) ⬝ᵥ (K *ᵥ (u - V *ᵥ w)) =
      (u - V *ᵥ a) ⬝ᵥ (K *ᵥ (u - V *ᵥ a)) +
      (V *ᵥ (a - w)) ⬝ᵥ (K *ᵥ (V *ᵥ (a - w))) := by
  set e : n → ℝ := u - V *ᵥ a
  set d : n → ℝ := V *ᵥ (a - w)
  have hsplit : u - V *ᵥ w = e + d := by
    ext i
    simp [e, d, Matrix.mulVec_sub]
  have horth : d ⬝ᵥ (K *ᵥ e) = 0 :=
    pod_galerkin_orthogonality K V u b a (a - w) hFull hRom
  have horth_sym : e ⬝ᵥ (K *ᵥ d) = 0 := by
    have hswap : e ⬝ᵥ (K *ᵥ d) = d ⬝ᵥ (K *ᵥ e) := by
      calc
        e ⬝ᵥ (K *ᵥ d) = (e ᵥ* K) ⬝ᵥ d := by rw [Matrix.dotProduct_mulVec]
        _ = (Kᵀ *ᵥ e) ⬝ᵥ d := by rw [Matrix.mulVec_transpose]
        _ = (K *ᵥ e) ⬝ᵥ d := by rw [hKsym]
        _ = d ⬝ᵥ (K *ᵥ e) := dotProduct_comm _ _
    rw [hswap, horth]
  rw [hsplit, Matrix.mulVec_add, add_dotProduct, dotProduct_add, dotProduct_add,
    horth, horth_sym]
  ring

/-- Céa quasi-optimality (exact optimality in the `K`-energy norm) for symmetric PSD `K`:
the POD-Galerkin solution `V a` minimizes `(u - V w)ᵀ K (u - V w)` over all `w ∈ ℝ^r`. -/
theorem pod_cea_optimality [Fintype r] (K : Matrix n n ℝ) (hKsym : Kᵀ = K)
    (hKpsd : ∀ x : n → ℝ, 0 ≤ x ⬝ᵥ (K *ᵥ x))
    (V : Matrix n r ℝ) (u b : n → ℝ) (a w : r → ℝ)
    (hFull : K *ᵥ u = b) (hRom : (Vᵀ * K * V) *ᵥ a = Vᵀ *ᵥ b) :
    (u - V *ᵥ a) ⬝ᵥ (K *ᵥ (u - V *ᵥ a)) ≤ (u - V *ᵥ w) ⬝ᵥ (K *ᵥ (u - V *ᵥ w)) := by
  rw [pod_energy_pythagoras K hKsym V u b a w hFull hRom]
  linarith [hKpsd (V *ᵥ (a - w))]

/-- Certified a-posteriori residual bound: if `K` is symmetric and coercive
(`α * (x ⬝ᵥ x) ≤ x ⬝ᵥ (K *ᵥ x)` with `α > 0`), and `res = b - K (V a)` is the true residual,
then `α * ((u - V a) ⬝ᵥ (K *ᵥ (u - V a))) ≤ res ⬝ᵥ res`. -/
theorem pod_aposteriori_energy_bound [Fintype r] (K : Matrix n n ℝ) (α : ℝ) (hα : 0 < α)
    (hCoerc : ∀ x : n → ℝ, α * (x ⬝ᵥ x) ≤ x ⬝ᵥ (K *ᵥ x))
    (V : Matrix n r ℝ) (u b : n → ℝ) (a : r → ℝ)
    (hFull : K *ᵥ u = b) :
    let e := u - V *ᵥ a
    let res := b - K *ᵥ (V *ᵥ a)
    α * (e ⬝ᵥ (K *ᵥ e)) ≤ res ⬝ᵥ res := by
  intro e res
  have hKe : K *ᵥ e = res := by
    simp only [e, res, Matrix.mulVec_sub, hFull]
  have hcs : (e ⬝ᵥ res) ^ 2 ≤ (e ⬝ᵥ e) * (res ⬝ᵥ res) := by
    have hsum := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ e res
    simpa [dotProduct, sq] using hsum
  have hE_eq : e ⬝ᵥ (K *ᵥ e) = e ⬝ᵥ res := by rw [hKe]
  have hco := hCoerc e
  rw [hE_eq] at hco ⊢
  have hE_nonneg : 0 ≤ e ⬝ᵥ res := by
    have hee : 0 ≤ e ⬝ᵥ e := Finset.sum_nonneg (fun i _ => mul_self_nonneg (e i))
    nlinarith
  have hmul : α * (e ⬝ᵥ res) ^ 2 ≤ (e ⬝ᵥ res) * (res ⬝ᵥ res) := by
    have hrr : 0 ≤ res ⬝ᵥ res := Finset.sum_nonneg (fun i _ => mul_self_nonneg (res i))
    nlinarith
  by_cases hzero : e ⬝ᵥ res = 0
  · rw [hzero, mul_zero]
    exact Finset.sum_nonneg (fun i _ => mul_self_nonneg (res i))
  · have hpos : 0 < e ⬝ᵥ res := lt_of_le_of_ne hE_nonneg (Ne.symm hzero)
    nlinarith

/-- Exact reproduction theorem: if the true solution `u = V *ᵥ c` lies in the POD subspace
and the reduced stiffness `Vᵀ K V` is invertible, then `V a = u` identically. -/
theorem pod_exact_reproduction_in_span [Fintype r] [DecidableEq r] (K : Matrix n n ℝ)
    (V : Matrix n r ℝ) (u b : n → ℝ) (a c : r → ℝ)
    (hFull : K *ᵥ u = b) (hRom : (Vᵀ * K * V) *ᵥ a = Vᵀ *ᵥ b)
    (hSpan : u = V *ᵥ c) (hInv : IsUnit (Vᵀ * K * V).det) :
    V *ᵥ a = u := by
  have hEq : (Vᵀ * K * V) *ᵥ a = (Vᵀ * K * V) *ᵥ c := by
    rw [hRom, ← hFull, hSpan]
    simp only [Matrix.mulVec_mulVec, Matrix.mul_assoc]
  have hac : a = c := by
    have h1 := congrArg ((Vᵀ * K * V)⁻¹ *ᵥ ·) hEq
    simpa [Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul _ hInv] using h1
  rw [hac, hSpan]

end EegOpenProblems.PodGalerkinRom
