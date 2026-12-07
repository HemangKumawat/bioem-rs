import Mathlib

/-!
# Identifiability of discretised EEG/MEG sources

A discretised lead field is a linear map `L : ℝⁿ → ℝᵐ` from `n` source unknowns to `m` sensors,
with `m < n` in every realistic head model.

Machine-checked (no `sorry`):
* `exists_silent_source` — (discrete Helmholtz 1853) there is a non-zero source pattern that
  produces exactly zero data, so data alone never determine a distributed source.
* `indistinguishable` — adding that silent pattern to any source leaves the data unchanged.
* `sparse_unique` — if every set of at most `2k` lead-field columns is linearly independent,
  a source with at most `k` active locations is determined by noiseless data. This is the
  algebraic condition that focal (sparsity-promoting) priors implicitly rely on.

Not checked: whether a realistic FEM lead field satisfies the `2k`-column condition for useful
`k`, or how stable the recovery is under noise. Neighbouring columns of real lead fields are
nearly parallel, so this is a numerical question about specific heads.
-/

namespace EegOpenProblems.Identifiability

/-- Discrete Helmholtz non-uniqueness: fewer sensors than source unknowns ⇒ a silent source. -/
theorem exists_silent_source {m n : ℕ} (L : (Fin n → ℝ) →ₗ[ℝ] (Fin m → ℝ)) (h : m < n) :
    ∃ x : Fin n → ℝ, x ≠ 0 ∧ L x = 0 := by
  have hk : LinearMap.ker L ≠ ⊥ :=
    LinearMap.ker_ne_bot_of_finrank_lt (by simpa using h)
  obtain ⟨x, hx, hx0⟩ := Submodule.exists_mem_ne_zero_of_ne_bot hk
  exact ⟨x, hx0, hx⟩

/-- Any source and the same source plus a silent pattern give identical data. -/
theorem indistinguishable {m n : ℕ} (L : (Fin n → ℝ) →ₗ[ℝ] (Fin m → ℝ)) (h : m < n)
    (s : Fin n → ℝ) : ∃ s' : Fin n → ℝ, s' ≠ s ∧ L s' = L s := by
  obtain ⟨x, hx0, hx⟩ := exists_silent_source L h
  refine ⟨s + x, ?_, by simp [hx]⟩
  intro hs
  exact hx0 (by simpa using congrArg (· - s) hs)

/-- Number of active (non-zero) source locations. -/
noncomputable def nActive {n : ℕ} (x : Fin n → ℝ) : ℕ := (Finset.univ.filter fun i => x i ≠ 0).card

lemma nActive_sub_le {n : ℕ} (x y : Fin n → ℝ) : nActive (x - y) ≤ nActive x + nActive y := by
  unfold nActive
  refine le_trans (Finset.card_le_card ?_) (Finset.card_union_le _ _)
  intro i hi
  simp only [Finset.mem_filter, Finset.mem_univ, true_and, Pi.sub_apply, Finset.mem_union] at hi ⊢
  by_contra hc
  push Not at hc
  exact hi (by rw [hc.1, hc.2, sub_zero])

/-- Uniqueness of focal sources: if no non-zero source with at most `2k` active locations is
silent, then two sources with at most `k` active locations and equal data coincide. -/
theorem sparse_unique {m n : ℕ} (L : Matrix (Fin m) (Fin n) ℝ) (k : ℕ)
    (hspark : ∀ z : Fin n → ℝ, nActive z ≤ 2 * k → L.mulVec z = 0 → z = 0)
    (x y : Fin n → ℝ) (hx : nActive x ≤ k) (hy : nActive y ≤ k)
    (h : L.mulVec x = L.mulVec y) : x = y := by
  have hz := hspark (x - y) (by have := nActive_sub_le x y; omega)
    (by rw [Matrix.mulVec_sub, h, sub_self])
  exact sub_eq_zero.mp hz

end EegOpenProblems.Identifiability
