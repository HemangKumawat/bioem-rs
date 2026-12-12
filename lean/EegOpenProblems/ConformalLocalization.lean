import Mathlib

/-!
# Deterministic Finite-Sample Order-Statistic Lemma for Split-Conformal Coverage

Problems `calibration-uncertainty` and `model-error-bae` (upgrading asymptotic delta regions
in `honest_regions`, which drop to `28.6%` plug-in / `81.2%` nonlinear Wald coverage, to
finite-sample split-conformal coverage bounds).

Given any `n + 1` real nonconformity scores `s : Fin (n + 1) → ℝ`, choosing the rank-`k` order
statistic `q = s (Tuple.sort s k)` covers at least `k + 1` of the `n + 1` indices regardless of
the head-model nonlinearity or score distribution.

Machine-checked here (zero `sorry`):
* `conformal_count_ge` — at least `k + 1` indices satisfy `s i ≤ s (Tuple.sort s k)`.
* `conformal_coverage_ge` — the empirical fraction of covered indices is at least
  `(k + 1) / (n + 1)` (hence `≥ 1 - α` whenever `k + 1 ≥ (n + 1)(1 - α)`).
* `conformal_count_eq_of_injective` — without ties (`Function.Injective s`), the count is
  EXACTLY `k + 1` (giving the sharp upper bound `< 1 - α + 1/(n + 1)`).

Not checked: the measure-theoretic / probabilistic bridge from this deterministic finite-sample
order-statistic inequality to marginal probability `P(s_{n+1} ≤ q̂) ≥ 1 - α` under exchangeable
draws (uniform permutation invariance over `Equiv.Perm (Fin (n + 1))` and equivalence to the
calibration-only split quantile), nor whether clinical subjects are exchangeable with a chosen
calibration cohort (an empirical assumption validated on real SEF / Localize-MI data).
-/

open Finset

namespace EegOpenProblems.ConformalLocalization

/-- At least `k + 1` of the `n + 1` scores are `≤` the rank-`k` order statistic. -/
theorem conformal_count_ge {n : ℕ} (s : Fin (n + 1) → ℝ) (k : Fin (n + 1)) :
    k.val + 1 ≤ (Finset.univ.filter fun i : Fin (n + 1) => s i ≤ s (Tuple.sort s k)).card := by
  let σ := Tuple.sort s
  let S : Finset (Fin (n + 1)) := Finset.univ.filter fun j : Fin (n + 1) => j ≤ k
  have hsub : S.image σ ⊆ Finset.univ.filter fun i : Fin (n + 1) => s i ≤ s (σ k) := by
    intro i hi
    rcases Finset.mem_image.mp hi with ⟨j, hj, rfl⟩
    simp only [S, Finset.mem_filter, Finset.mem_univ, true_and] at hj ⊢
    exact Tuple.monotone_sort s hj
  have hcard_img : (S.image σ).card = S.card := Finset.card_image_of_injective S σ.injective
  have hcard_S : S.card = k.val + 1 := by
    have : S = Finset.Iic k := by
      ext j
      simp [S]
    rw [this, Fin.card_Iic]
  calc
    k.val + 1 = (S.image σ).card := by rw [hcard_img, hcard_S]
    _ ≤ (Finset.univ.filter fun i : Fin (n + 1) => s i ≤ s (σ k)).card :=
      Finset.card_le_card hsub

/-- Deterministic order-statistic coverage fraction: for any target `1 - α ≤ (k + 1) / (n + 1)`,
at least a `1 - α` fraction of the `n + 1` scores satisfy `s i ≤ s (Tuple.sort s k)`. -/
theorem conformal_coverage_ge {n : ℕ} (s : Fin (n + 1) → ℝ) (k : Fin (n + 1))
    {α : ℝ} (hα : 1 - α ≤ ((k.val + 1 : ℕ) : ℝ) / ((n + 1 : ℕ) : ℝ)) :
    1 - α ≤
      ((Finset.univ.filter fun i : Fin (n + 1) => s i ≤ s (Tuple.sort s k)).card : ℝ) /
        ((n + 1 : ℕ) : ℝ) := by
  have hpos : (0 : ℝ) < ((n + 1 : ℕ) : ℝ) := by positivity
  have hle : ((k.val + 1 : ℕ) : ℝ) ≤
      ((Finset.univ.filter fun i : Fin (n + 1) => s i ≤ s (Tuple.sort s k)).card : ℝ) := by
    exact_mod_cast conformal_count_ge s k
  exact hα.trans (div_le_div_of_nonneg_right hle hpos.le)

/-- Sharp tie-free equality: when scores have no ties (`Function.Injective s`), exactly `k + 1`
indices satisfy `s i ≤ s (Tuple.sort s k)`, certifying the upper bound `< 1 - α + 1/(n+1)`. -/
theorem conformal_count_eq_of_injective {n : ℕ} (s : Fin (n + 1) → ℝ) (hs : Function.Injective s)
    (k : Fin (n + 1)) :
    (Finset.univ.filter fun i : Fin (n + 1) => s i ≤ s (Tuple.sort s k)).card = k.val + 1 := by
  let σ := Tuple.sort s
  let S : Finset (Fin (n + 1)) := Finset.Iic k
  have hset : (Finset.univ.filter fun i : Fin (n + 1) => s i ≤ s (σ k)) = S.image σ := by
    ext i
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_image, S, Finset.mem_Iic]
    constructor
    · intro hi
      refine ⟨σ.symm i, ?_, σ.apply_symm_apply i⟩
      by_contra hlt
      push Not at hlt
      have hge : s (σ k) ≤ s (σ (σ.symm i)) := Tuple.monotone_sort s hlt.le
      rw [σ.apply_symm_apply] at hge
      have heq : s i = s (σ k) := le_antisymm hi hge
      have hidx : i = σ k := hs heq
      have : σ.symm i = k := by rw [hidx, Equiv.symm_apply_apply]
      omega
    · rintro ⟨j, hj, rfl⟩
      exact Tuple.monotone_sort s hj
  rw [hset, Finset.card_image_of_injective S σ.injective, Fin.card_Iic]

end EegOpenProblems.ConformalLocalization
