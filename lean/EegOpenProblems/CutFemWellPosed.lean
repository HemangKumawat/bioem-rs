import Mathlib

/-!
# CutFEM Ghost-Penalty Well-Posedness & Continuous Dipole Sensitivity (`M2` + `M5`)

Machine-checked foundations for two core IBB Münster / Tampere BioEM software moats:

1. **Unfitted CutFEM Ghost-Penalty Stabilization (`M2`)** (Burman 2010; Engwer, Vorwerk,
   Ludewig & Wolters 2017 *SIAM J. Sci. Comput.*; Schrader et al. 2021 *NeuroImage*):
   - Unstabilized unfitted FEM suffers `O(1/ε)` condition-number blowup as the cut volume
     fraction `ε → 0⁺` (`unfitted_sliver_cond_blowup`).
   - Adding a symmetric positive-semidefinite ghost-penalty face-jump form `γ · j_h(u, v)`
     recovers **strictly positive, cut-independent coercivity** valid down to `ε = 0`
     (`ghost_penalty_uniform_coercivity`), **uniform condition-number bounds**
     (`ghost_penalty_uniform_cond_bound`), **strict matrix positive-definiteness**
     (`cutfem_matrix_posDef`), and **cut-independent Céa quasi-optimality**
     (`cutfem_cea_quasi_optimality`).

2. **Exact Continuous Dipole Position Sensitivity `∂L/∂r` (`M5`)**:
   - In transfer-matrix FEM (`L_i(r) = ∑_v T_{i,v} b_v(r)`), the transfer matrix `T` is
     independent of the dipole position `r`, so `∂L/∂r = T · ∂b/∂r` requires **zero extra
     FEM solves** (`transfer_matrix_pos_deriv`).
   - Exact directional Fréchet derivative of the 3D infinite-domain EEG dipole potential
     `u_∞(d) = ⟨q, d⟩ / ‖d‖³` (`d = x - r`) used in Local-Subtraction (`lsub`) FEM
     (`dipole_potential_hasDerivAt`), certifying analytical continuous position gradients
     for sub-millimeter nonlinear dipole localization and continuous UQ.

   - **Scope note:** Part 1 formalizes the finite-dimensional algebraic energy coercivity and
     condition-number reduction given abstract extension/trace constants `(c_p, c_j)`;
     PDE-level discrete trace inequalities on cut polyhedra enter via those constants and are
     verified numerically in `workbench/crates/bioem-cutfem`.

Zero `sorry`, zero custom axioms (`[propext, Classical.choice, Quot.sound]`).
-/

noncomputable section

open scoped Matrix BigOperators

namespace EegOpenProblems.CutFemWellPosed

section GhostPenaltyCutFEM

/-! ### Part 1: Sliver-Cut Condition Blowup & Ghost-Penalty Uniform Coercivity -/

/-- Elementary algebraic core of Burman's ghost-penalty coercivity:
for every `x, y : ℝ`, `y² ≤ 2 x² + 2 (y - x)²` (difference is the exact square `(y - 2x)²`). -/
theorem sq_le_two_sq_add_two_sub_sq (x y : ℝ) :
    y ^ 2 ≤ 2 * x ^ 2 + 2 * (y - x) ^ 2 := by
  have h : 0 ≤ (y - 2 * x) ^ 2 := sq_nonneg (y - 2 * x)
  linarith

/-- Vector version over any finite index set `ι`:
`∑_i y_i² ≤ 2 ∑_i x_i² + 2 ∑_i (y_i - x_i)²`. -/
theorem sum_sq_le_two_sum_sq_add_two_sum_sub_sq {ι : Type*} [Fintype ι] (x y : ι → ℝ) :
    ∑ i, (y i) ^ 2 ≤ 2 * ∑ i, (x i) ^ 2 + 2 * ∑ i, (y i - x i) ^ 2 := by
  calc
    ∑ i, (y i) ^ 2
      ≤ ∑ i, (2 * (x i) ^ 2 + 2 * (y i - x i) ^ 2) :=
        Finset.sum_le_sum fun i _ => sq_le_two_sq_add_two_sub_sq (x i) (y i)
    _ = 2 * ∑ i, (x i) ^ 2 + 2 * ∑ i, (y i - x i) ^ 2 := by
        rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]

/-- Without ghost-penalty stabilization (`γ = 0`), a sliver element of cut fraction `ε > 0`
has Rayleigh-quotient ratio at least `α_int / (ε · α_cut)`, blowing up as `O(1/ε)` when `ε → 0⁺`. -/
theorem unfitted_sliver_cond_blowup {α_int α_cut eps : ℝ}
    (h_int : 0 < α_int) (h_cut : 0 < α_cut) (h_eps : 0 < eps)
    {ray_max ray_min : ℝ} (h_hi : α_int ≤ ray_max) (h_lo_pos : 0 < ray_min)
    (h_lo : ray_min ≤ eps * α_cut) :
    α_int / (eps * α_cut) ≤ ray_max / ray_min := by
  have hden : 0 < eps * α_cut := mul_pos h_eps h_cut
  calc
    α_int / (eps * α_cut) ≤ ray_max / (eps * α_cut) :=
      div_le_div_of_nonneg_right h_hi hden.le
    _ ≤ ray_max / ray_min :=
      div_le_div_of_nonneg_left (le_trans h_int.le h_hi) h_lo_pos h_lo

/-- Ghost-penalty uniform coercivity (cut-fraction independent, valid down to `ε = 0`!):
if an unfitted cut energy `E_cut ≥ α_int ‖u_int‖² + ε · α_cut ‖u_cut‖²` is stabilized with
ghost penalty `γ · j(u) ≥ γ · c_j ‖u_cut - P(u_int)‖²` where `‖P(u_int)‖² ≤ C_P² ‖u_int‖²`,
then for ALL `ε ≥ 0`,
`E_cut + γ · j(u) ≥ c_unif · (‖u_int‖² + ‖u_cut‖²)`
with `c_unif = min (α_int / (1 + 2 C_P²)) (γ · c_j / 2) > 0` independent of `ε`. -/
theorem ghost_penalty_uniform_coercivity {ι₁ ι₂ : Type*} [Fintype ι₁] [Fintype ι₂]
    (u_int : ι₁ → ℝ) (u_cut p_int : ι₂ → ℝ)
    {α_int α_cut eps γ c_j c_p : ℝ}
    (h_int : 0 < α_int) (h_cut : 0 ≤ α_cut) (h_eps : 0 ≤ eps)
    (h_γ : 0 < γ) (h_cj : 0 < c_j)
    (hP : ∑ j, (p_int j) ^ 2 ≤ c_p ^ 2 * ∑ i, (u_int i) ^ 2) :
    let c_unif := min (α_int / (1 + 2 * c_p ^ 2)) (γ * c_j / 2)
    0 < c_unif ∧
      c_unif * (∑ i, (u_int i) ^ 2 + ∑ j, (u_cut j) ^ 2) ≤
        (α_int * ∑ i, (u_int i) ^ 2 + eps * α_cut * ∑ j, (u_cut j) ^ 2) +
          γ * c_j * ∑ j, (u_cut j - p_int j) ^ 2 := by
  intro c_unif
  have h12p : 0 < 1 + 2 * c_p ^ 2 := by positivity
  have hc_pos : 0 < c_unif := lt_min (div_pos h_int h12p) (by positivity)
  refine ⟨hc_pos, ?_⟩
  have hc1 : c_unif * (1 + 2 * c_p ^ 2) ≤ α_int := by
    have hle : c_unif ≤ α_int / (1 + 2 * c_p ^ 2) := min_le_left _ _
    exact (le_div_iff₀ h12p).mp hle
  have hc2 : 2 * c_unif ≤ γ * c_j := by
    have hle : c_unif ≤ γ * c_j / 2 := min_le_right _ _
    linarith
  have hIntNonneg : 0 ≤ ∑ i, (u_int i) ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg _
  have hCutNonneg : 0 ≤ ∑ j, (u_cut j) ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
  have hJumpNonneg : 0 ≤ ∑ j, (u_cut j - p_int j) ^ 2 :=
    Finset.sum_nonneg fun j _ => sq_nonneg _
  have hEpsTerm : 0 ≤ eps * α_cut * ∑ j, (u_cut j) ^ 2 := by positivity
  have hVec := sum_sq_le_two_sum_sq_add_two_sum_sub_sq p_int u_cut
  have hStep1 : c_unif * ∑ j, (u_cut j) ^ 2 ≤
      2 * c_unif * (c_p ^ 2 * ∑ i, (u_int i) ^ 2) +
        2 * c_unif * ∑ j, (u_cut j - p_int j) ^ 2 := by
    calc
      c_unif * ∑ j, (u_cut j) ^ 2
        ≤ c_unif * (2 * ∑ j, (p_int j) ^ 2 + 2 * ∑ j, (u_cut j - p_int j) ^ 2) :=
          mul_le_mul_of_nonneg_left hVec hc_pos.le
      _ = 2 * c_unif * ∑ j, (p_int j) ^ 2 + 2 * c_unif * ∑ j, (u_cut j - p_int j) ^ 2 := by
          ring
      _ ≤ 2 * c_unif * (c_p ^ 2 * ∑ i, (u_int i) ^ 2) +
            2 * c_unif * ∑ j, (u_cut j - p_int j) ^ 2 := by
          gcongr
  have hIntBound :
      c_unif * ∑ i, (u_int i) ^ 2 + 2 * c_unif * (c_p ^ 2 * ∑ i, (u_int i) ^ 2) ≤
        α_int * ∑ i, (u_int i) ^ 2 := by
    have hfac : c_unif * (1 + 2 * c_p ^ 2) * ∑ i, (u_int i) ^ 2 ≤
        α_int * ∑ i, (u_int i) ^ 2 :=
      mul_le_mul_of_nonneg_right hc1 hIntNonneg
    linarith
  have hJumpBound :
      2 * c_unif * ∑ j, (u_cut j - p_int j) ^ 2 ≤
        γ * c_j * ∑ j, (u_cut j - p_int j) ^ 2 :=
    mul_le_mul_of_nonneg_right hc2 hJumpNonneg
  linarith

/-- Uniform Rayleigh-quotient condition-number bound for ghost-penalty CutFEM:
for any nonzero `u, v`, if `c_low ‖w‖² ≤ a_h(w, w) ≤ c_high ‖w‖²` with `c_low, c_high`
independent of the cut fraction `ε`, then `κ(a_h) ≤ c_high / c_low` uniformly in `ε ∈ [0, 1]`. -/
theorem ghost_penalty_uniform_cond_bound {V : Type*} (normSq : V → ℝ) (energy : V → ℝ)
    {c_low c_high : ℝ} (h_low : 0 < c_low)
    (h_coerc : ∀ w, c_low * normSq w ≤ energy w)
    (h_cont : ∀ w, energy w ≤ c_high * normSq w)
    {u v : V} (hu : 0 < normSq u) (hv : 0 < normSq v) :
    (energy u / normSq u) / (energy v / normSq v) ≤ c_high / c_low := by
  have hnum : energy u / normSq u ≤ c_high := (div_le_iff₀ hu).mpr (h_cont u)
  have hden : c_low ≤ energy v / normSq v := (le_div_iff₀ hv).mpr (h_coerc v)
  have hden_pos : 0 < energy v / normSq v := lt_of_lt_of_le h_low hden
  have hhigh_nonneg : 0 ≤ c_high := by
    have := le_trans (h_coerc u) (h_cont u)
    have hcl : 0 ≤ c_low * normSq u := mul_nonneg h_low.le hu.le
    nlinarith
  calc
    (energy u / normSq u) / (energy v / normSq v)
      ≤ c_high / (energy v / normSq v) := div_le_div_of_nonneg_right hnum hden_pos.le
    _ ≤ c_high / c_low := div_le_div_of_nonneg_left hhigh_nonneg h_low hden

/-- CutFEM stiffness matrix `K_cut + γ J` is strictly positive definite whenever it is
Hermitian/symmetric and uniformly coercive (`c ‖v‖² ≤ vᵀ (K_cut + γ J) v`, `c > 0`),
guaranteeing unconditional CG / Cholesky / AMGX convergence on arbitrary sliver cuts. -/
theorem cutfem_matrix_posDef {n : Type*} [Fintype n]
    (A : Matrix n n ℝ) (hSym : A.IsHermitian) {c : ℝ} (hc : 0 < c)
    (hCoerc : ∀ v : n → ℝ, c * ∑ i, (v i) ^ 2 ≤ dotProduct v (A *ᵥ v)) :
    A.PosDef := by
  refine Matrix.PosDef.of_dotProduct_mulVec_pos hSym fun v hv => ?_
  have hsum_pos : 0 < ∑ i, (v i) ^ 2 := by
    have hne : ∃ i, v i ≠ 0 := by
      by_contra h
      push Not at h
      exact hv (funext h)
    rcases hne with ⟨i₀, hi₀⟩
    exact Finset.sum_pos' (fun i _ => sq_nonneg (v i))
      ⟨i₀, Finset.mem_univ i₀, sq_pos_of_ne_zero hi₀⟩
  have hpos : 0 < c * ∑ i, (v i) ^ 2 := mul_pos hc hsum_pos
  have hle := hCoerc v
  simpa [star_trivial] using lt_of_lt_of_le hpos hle

/-- Strang's First Lemma for non-consistent Ghost-Penalty CutFEM: if `a` is `c`-coercive and
`M`-continuous (with cut-independent constants by `ghost_penalty_uniform_coercivity`) and the
ghost-penalty consistency defect satisfies `a (u_h - u) (u_h - v_h) ≤ δ ‖u_h - v_h‖`, then
`‖u - u_h‖ ≤ (1 + M / c) ‖u - v_h‖ + δ / c` for every `v_h ∈ V_h`. -/
theorem cutfem_strang_quasi_optimality {V : Type*} [AddCommGroup V]
    (norm : V → ℝ) (a : V → V → ℝ)
    (h_norm_nonneg : ∀ w, 0 ≤ norm w)
    (h_norm_neg : ∀ w, norm (-w) = norm w)
    (h_tri : ∀ x y, norm (x + y) ≤ norm x + norm y)
    (h_add_left : ∀ x y z, a (x + y) z = a x z + a y z)
    {c M δ : ℝ} (hc : 0 < c) (hM : 0 ≤ M) (hδ : 0 ≤ δ)
    (h_coerc : ∀ w, c * (norm w) ^ 2 ≤ a w w)
    (h_cont : ∀ x y, a x y ≤ M * norm x * norm y)
    {u u_h v_h : V}
    (h_consist : a (u_h - u) (u_h - v_h) ≤ δ * norm (u_h - v_h)) :
    norm (u - u_h) ≤ (1 + M / c) * norm (u - v_h) + δ / c := by
  have h_diff_split : u_h - v_h = (u_h - u) + (u - v_h) := by abel
  have h_a_bound :
      c * (norm (u_h - v_h)) ^ 2 ≤ (M * norm (u - v_h) + δ) * norm (u_h - v_h) := by
    calc
      c * (norm (u_h - v_h)) ^ 2 ≤ a (u_h - v_h) (u_h - v_h) := h_coerc (u_h - v_h)
      _ = a (u_h - u) (u_h - v_h) + a (u - v_h) (u_h - v_h) := by
            conv_lhs => arg 1; rw [h_diff_split]
            exact h_add_left (u_h - u) (u - v_h) (u_h - v_h)
      _ ≤ δ * norm (u_h - v_h) + M * norm (u - v_h) * norm (u_h - v_h) :=
            add_le_add h_consist (h_cont (u - v_h) (u_h - v_h))
      _ = (M * norm (u - v_h) + δ) * norm (u_h - v_h) := by ring
  have h_uh_vh : norm (u_h - v_h) ≤ (M / c) * norm (u - v_h) + δ / c := by
    by_cases h0 : norm (u_h - v_h) = 0
    · rw [h0]
      exact add_nonneg (mul_nonneg (div_nonneg hM hc.le) (h_norm_nonneg _)) (div_nonneg hδ hc.le)
    · have hpos : 0 < norm (u_h - v_h) := lt_of_le_of_ne (h_norm_nonneg _) (Ne.symm h0)
      have hcancel : c * norm (u_h - v_h) ≤ M * norm (u - v_h) + δ := by nlinarith
      have hdiv : norm (u_h - v_h) ≤ (M * norm (u - v_h) + δ) / c :=
        (le_div_iff₀ hc).mpr (by linarith)
      linarith [show (M * norm (u - v_h) + δ) / c = (M / c) * norm (u - v_h) + δ / c by ring]
  have h_err_split : u - u_h = (u - v_h) + -(u_h - v_h) := by abel
  have h_tri_step : norm (u - u_h) ≤ norm (u - v_h) + norm (u_h - v_h) := by
    rw [h_err_split]
    calc
      norm ((u - v_h) + -(u_h - v_h)) ≤ norm (u - v_h) + norm (-(u_h - v_h)) :=
        h_tri (u - v_h) (-(u_h - v_h))
      _ = norm (u - v_h) + norm (u_h - v_h) := by rw [h_norm_neg]
  linarith

/-- Consistent Galerkin corollary (`δ = 0`, Céa's Lemma): when `a(u - u_h, v_h - u_h) = 0`,
`‖u - u_h‖ ≤ (M / c) ‖u - v_h‖` for every `v_h ∈ V_h` (sharper factor when consistency defect
vanishes; for non-consistent ghost-penalty CutFEM, see `cutfem_strang_quasi_optimality`). -/
theorem cutfem_cea_quasi_optimality {V : Type*} [AddCommGroup V]
    (norm : V → ℝ) (a : V → V → ℝ)
    (h_norm_nonneg : ∀ w, 0 ≤ norm w)
    (h_add_right : ∀ x y z, a x (y + z) = a x y + a x z)
    {c M : ℝ} (hc : 0 < c)
    (h_coerc : ∀ w, c * (norm w) ^ 2 ≤ a w w)
    (h_cont : ∀ x y, a x y ≤ M * norm x * norm y)
    {u u_h v_h : V}
    (h_galerkin : a (u - u_h) (v_h - u_h) = 0) :
    norm (u - u_h) ≤ (M / c) * norm (u - v_h) := by
  have h_split : u - u_h = (u - v_h) + (v_h - u_h) := by abel
  have h_err_eq : a (u - u_h) (u - u_h) = a (u - u_h) (u - v_h) := by
    conv_lhs => arg 2; rw [h_split]
    rw [h_add_right, h_galerkin, add_zero]
  have h_chain : c * (norm (u - u_h)) ^ 2 ≤ M * norm (u - u_h) * norm (u - v_h) := by
    calc
      c * (norm (u - u_h)) ^ 2 ≤ a (u - u_h) (u - u_h) := h_coerc (u - u_h)
      _ = a (u - u_h) (u - v_h) := h_err_eq
      _ ≤ M * norm (u - u_h) * norm (u - v_h) := h_cont (u - u_h) (u - v_h)
  by_cases h0 : norm (u - u_h) = 0
  · rw [h0]
    by_cases hv0 : norm (u - v_h) = 0
    · simp [hv0]
    · have hM : 0 ≤ M := by
        have h1 := h_coerc (u - v_h)
        have h2 := h_cont (u - v_h) (u - v_h)
        have hpos : 0 < (norm (u - v_h)) ^ 2 := sq_pos_of_ne_zero hv0
        nlinarith
      exact mul_nonneg (div_nonneg hM hc.le) (h_norm_nonneg (u - v_h))
  · have hpos : 0 < norm (u - u_h) := lt_of_le_of_ne (h_norm_nonneg _) (Ne.symm h0)
    have hcancel : c * norm (u - u_h) ≤ M * norm (u - v_h) := by nlinarith
    rw [div_mul_eq_mul_div, le_div_iff₀ hc]
    linarith

end GhostPenaltyCutFEM

section ContinuousDipoleSensitivity

/-! ### Part 2: Exact Continuous Dipole Position Derivative `∂L/∂r` (`M5`) -/

/-- Exact adjoint transfer-matrix position derivative: because the FEM transfer matrix `T`
depends only on the head mesh and sensor positions (NOT on dipole position `r`), the derivative
of the leadfield `L_i(r) = ∑_v T_{i,v} b_v(r)` along any direction is `∑_v T_{i,v} b_v'(r)` —
requiring **zero additional FEM linear solves**. -/
theorem transfer_matrix_pos_deriv {n : Type*} [Fintype n]
    (tRow : n → ℝ) (b b' : n → ℝ → ℝ) (s : ℝ)
    (hb : ∀ v, HasDerivAt (b v) (b' v s) s) :
    HasDerivAt (fun τ => ∑ v, tRow v * b v τ) (∑ v, tRow v * b' v s) s := by
  have hterm : ∀ v ∈ (Finset.univ : Finset n),
      HasDerivAt (fun τ => tRow v * b v τ) (tRow v * b' v s) s := fun v _ =>
    (hb v).const_mul (tRow v)
  simpa using HasDerivAt.fun_sum hterm

/-- Exact directional derivative of the 3D infinite-domain EEG dipole potential
`u_∞(d - τ h) = ⟨q, d - τ h⟩ / ‖d - τ h‖³` at `τ = 0` (`d = x - r ≠ 0`):
```
d/dτ [⟨q, d - τ h⟩ / (‖d - τ h‖²)^(3/2)] |_{τ=0}
  = (-⟨q, h⟩ · ‖d‖² + 3 ⟨q, d⟩ ⟨d, h⟩) / (‖d‖²)^(5/2).
```
Certifies the analytical continuous spatial gradient `∂u_∞/∂r` used in Local-Subtraction (`lsub`)
FEM continuous dipole fitting and gradient-based inverse solvers. -/
theorem dipole_potential_hasDerivAt {ι : Type*} [Fintype ι]
    (d q h : ι → ℝ) (hd : 0 < ∑ i, (d i) ^ 2) :
    let normSq : ℝ → ℝ := fun τ => ∑ i, (d i - τ * h i) ^ 2
    let num : ℝ → ℝ := fun τ => ∑ i, q i * (d i - τ * h i)
    let r2 : ℝ := ∑ i, (d i) ^ 2
    let qd : ℝ := ∑ i, q i * d i
    let qh : ℝ := ∑ i, q i * h i
    let dh : ℝ := ∑ i, d i * h i
    HasDerivAt (fun τ => num τ / (normSq τ) ^ ((3 : ℝ) / 2))
      ((-qh * r2 + 3 * qd * dh) / r2 ^ ((5 : ℝ) / 2)) 0 := by
  intro normSq num r2 qd qh dh
  have hLin : ∀ i, HasDerivAt (fun τ : ℝ => d i - τ * h i) (-h i) 0 := by
    intro i
    have hmul : HasDerivAt (fun τ : ℝ => τ * h i) (h i) 0 := by
      simpa using (hasDerivAt_id (0 : ℝ)).mul_const (h i)
    simpa using (hasDerivAt_const (0 : ℝ) (d i)).fun_sub hmul
  have hNumDeriv : HasDerivAt num (-qh) 0 := by
    have h1 : ∀ i ∈ (Finset.univ : Finset ι),
        HasDerivAt (fun τ => q i * (d i - τ * h i)) (-(q i * h i)) 0 := fun i _ => by
      simpa [mul_neg] using (hLin i).const_mul (q i)
    simpa [num, qh, Finset.sum_neg_distrib] using HasDerivAt.fun_sum h1
  have hNormSqDeriv : HasDerivAt normSq (-2 * dh) 0 := by
    have h1 : ∀ i ∈ (Finset.univ : Finset ι),
        HasDerivAt (fun τ => (d i - τ * h i) ^ 2) (-2 * (d i * h i)) 0 := fun i _ => by
      convert (hLin i).pow 2 using 1
      ring
    simpa [normSq, dh, ← Finset.mul_sum] using HasDerivAt.fun_sum h1
  have hNormSq0 : normSq 0 = r2 := by simp [normSq, r2]
  have hNum0 : num 0 = qd := by simp [num, qd]
  have hDenDeriv : HasDerivAt (fun τ => (normSq τ) ^ ((3 : ℝ) / 2))
      (((3 : ℝ) / 2) * r2 ^ ((3 : ℝ) / 2 - 1) * (-2 * dh)) 0 := by
    have hrpow := HasDerivAt.rpow_const hNormSqDeriv (p := (3 : ℝ) / 2)
      (Or.inl (by rw [hNormSq0]; exact hd.ne'))
    convert hrpow using 1
    rw [hNormSq0]
    ring
  have hDenNe : (normSq 0) ^ ((3 : ℝ) / 2) ≠ 0 := by
    rw [hNormSq0]
    exact (Real.rpow_pos_of_pos hd _).ne'
  have hQuot := hNumDeriv.div hDenDeriv hDenNe
  convert hQuot using 1
  rw [hNum0, hNormSq0]
  have hr_pos : 0 < r2 := hd
  have h_half : r2 ^ ((3 : ℝ) / 2 - 1) = r2 ^ ((1 : ℝ) / 2) := by norm_num
  have h_r32_sq : (r2 ^ ((3 : ℝ) / 2)) ^ 2 = r2 ^ (3 : ℝ) := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hr_pos.le]
    norm_num
  have h_r12_mul : r2 ^ ((1 : ℝ) / 2) * r2 = r2 ^ ((3 : ℝ) / 2) := by
    conv_lhs => rhs; rw [← Real.rpow_one r2]
    rw [← Real.rpow_add hr_pos]
    norm_num
  have h_r52_mul : r2 ^ ((1 : ℝ) / 2) * r2 ^ ((5 : ℝ) / 2) = r2 ^ (3 : ℝ) := by
    rw [← Real.rpow_add hr_pos]
    norm_num
  have h_r52_ne : r2 ^ ((5 : ℝ) / 2) ≠ 0 := (Real.rpow_pos_of_pos hr_pos _).ne'
  rw [h_half, h_r32_sq]
  rw [div_eq_div_iff h_r52_ne (by exact (Real.rpow_pos_of_pos hr_pos _).ne')]
  calc
    (-qh * r2 + 3 * qd * dh) * r2 ^ (3 : ℝ)
      = (-qh * r2 + 3 * qd * dh) * (r2 ^ ((1 : ℝ) / 2) * r2 ^ ((5 : ℝ) / 2)) := by
          rw [h_r52_mul]
    _ = (-qh * (r2 ^ ((1 : ℝ) / 2) * r2) + 3 * qd * dh * r2 ^ ((1 : ℝ) / 2)) *
          r2 ^ ((5 : ℝ) / 2) := by ring
    _ = (-qh * r2 ^ ((3 : ℝ) / 2) - qd * (3 / 2 * r2 ^ ((1 : ℝ) / 2) * (-2 * dh))) *
          r2 ^ ((5 : ℝ) / 2) := by rw [h_r12_mul]; ring

end ContinuousDipoleSensitivity

end EegOpenProblems.CutFemWellPosed

end
