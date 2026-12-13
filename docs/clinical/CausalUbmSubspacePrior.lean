/-!
# CausalUbmSubspacePrior

Machine-checked Lanyon-style specification invariants (`Init`-only, zero imports,
zero `sorry`) for the Schizophrenia BioEM + Meta UBM hybrid inverse pipeline.

Covers five load-bearing correctness contracts:
1. **Causal window disjointness (zero Bayesian double-dipping):** A strictly past
   8-second UBM context window `[t0 - W - Δ, t0 - Δ)` (`Δ > 0`) is disjoint from
   the observation likelihood epoch `[t0, t1)`, whereas a bidirectional MAE window
   covering `t0` provably overlaps `t0`. Also proves `Localize-MI` (`0.26 s = 52`
   samples at `200 Hz`) is strictly shorter than a single `0.5 s` (`100`-sample)
   UBM patch.
2. **UBM-modulated factored spatial prior `P₀(z) = U diag(g(z)) Uᵀ`:** Proves
   positive semidefiniteness, strict positivity on nonzero modes, exact Loewner
   sandwich `gMin · ‖v‖² ≤ Q_g(v) ≤ gMax · ‖v‖²` under bounded UBM gains, and
   bit-for-bit recovery of the non-UBM stationary baseline when `g ≡ 1` (`φ = 0`).
3. **Coupled 370-ch EMEG Fisher dominance (`ds004837`):** Appending simultaneous
   63–64-ch EEG observations to 306-ch MEG weakly dominates MEG-only information
   and strictly dominates whenever EEG carries positive radial/skull information.
4. **UBM pretraining contamination gate:** Formalizes `leakFreeZeroShot` and proves
   `ds004837` (`meg.yaml:145`, zero NeuralBench holdout) cannot be evaluated
   zero-shot, whereas `ds003944`, `ds003947`, `ds004000`, and `aszed153` pass.
5. **Kill-switch ablation gate:** Proves that UBM-in-inverse promotion is blocked
   if localization error fails to improve or split-conformal coverage drops below
   the target floor.
-/

set_option autoImplicit false

namespace CausalUbmSubspacePrior

/-! ## 1. Causal Window Disjointness & UBM Patch Compatibility -/

/-- Half-open sample index interval `[start, stop)`. -/
structure SampleWindow where
  start : Nat
  stop  : Nat
  valid : start < stop

def SampleWindow.mem (w : SampleWindow) (k : Nat) : Prop :=
  w.start ≤ k ∧ k < w.stop

/-- Strictly causal past UBM context window `[t0 - W - Δ, t0 - Δ)`. -/
def causalUbmWindow (t0 W delta : Nat) (hW : 0 < W) (hFit : W + delta ≤ t0) : SampleWindow where
  start := t0 - W - delta
  stop  := t0 - delta
  valid := by omega

/-- Likelihood epoch window `[t0, t1)`. -/
def epochWindow (t0 t1 : Nat) (h : t0 < t1) : SampleWindow where
  start := t0
  stop  := t1
  valid := h

/-- Theorem 1a: Strictly causal UBM window (`Δ > 0`) has zero sample overlap with the likelihood epoch. -/
theorem causal_window_disjoint
    (t0 t1 W delta : Nat) (hW : 0 < W) (hDelta : 0 < delta)
    (hFit : W + delta ≤ t0) (hEp : t0 < t1) (k : Nat) :
    (causalUbmWindow t0 W delta hW hFit).mem k →
    ¬ (epochWindow t0 t1 hEp).mem k := by
  intro hUbm hEpoch
  simp only [SampleWindow.mem, causalUbmWindow, epochWindow] at hUbm hEpoch
  omega

/-- Theorem 1b: Any bidirectional MAE window spanning `t0` violates sample disjointness at `t0`. -/
theorem bidirectional_mae_overlaps_epoch
    (ubm : SampleWindow) (t0 t1 : Nat) (hEp : t0 < t1)
    (hSpanStart : ubm.start ≤ t0) (hSpanStop : t0 < ubm.stop) :
    ubm.mem t0 ∧ (epochWindow t0 t1 hEp).mem t0 := by
  refine ⟨⟨hSpanStart, hSpanStop⟩, ?_⟩
  simp only [SampleWindow.mem, epochWindow]
  exact ⟨Nat.le_refl t0, hEp⟩

/-- Theorem 1c: `Localize-MI` (`0.26 s = 52` samples at `200 Hz`) holds zero full `0.5 s` (`100`-sample) UBM patches. -/
theorem localize_mi_zero_full_ubm_patches :
    let localizeMiSamples200Hz : Nat := 52
    let ubmPatchSamples200Hz   : Nat := 100
    localizeMiSamples200Hz < ubmPatchSamples200Hz ∧
    localizeMiSamples200Hz / ubmPatchSamples200Hz = 0 := by
  decide

/-! ## 2. UBM-Modulated Factored Prior `P₀(z) = U diag(g(z)) Uᵀ` Invariants -/

/-- Exact integer quadratic form `Q_g(v) = ∑_{i < r} g_i * v_i²` on cortical mode coordinates. -/
def factoredQuad : List (Int × Int) → Int
  | []             => 0
  | (g, v) :: rest => g * (v * v) + factoredQuad rest

/-- Unweighted baseline quadratic form `‖v‖² = ∑_{i < r} v_i²` (`φ = 0`, `g ≡ 1`). -/
def baselineQuad : List (Int × Int) → Int
  | []             => 0
  | (_, v) :: rest => v * v + baselineQuad rest

private theorem sq_nonneg_int (v : Int) : 0 ≤ v * v := by
  rcases Int.le_total 0 v with h | h
  · exact Int.mul_nonneg h h
  · have h' : 0 ≤ -v := by omega
    have hmul : 0 ≤ (-v) * (-v) := Int.mul_nonneg h' h'
    have heq : (-v) * (-v) = v * v := Int.neg_mul_neg v v
    omega

private theorem sq_pos_of_ne_zero (v : Int) (hv : v ≠ 0) : 0 < v * v := by
  rcases Int.lt_trichotomy v 0 with hneg | hzero | hpos
  · have h' : 0 < -v := by omega
    have hmul : 0 < (-v) * (-v) := Int.mul_pos h' h'
    have heq : (-v) * (-v) = v * v := Int.neg_mul_neg v v
    omega
  · exact absurd hzero hv
  · exact Int.mul_pos hpos hpos

/-- Theorem 2a: Positive semidefiniteness — `0 ≤ Q_g(v)` whenever all UBM gains `g_i ≥ 0`. -/
theorem factored_quad_nonneg (modes : List (Int × Int))
    (hNonneg : ∀ p ∈ modes, 0 ≤ p.1) :
    0 ≤ factoredQuad modes := by
  induction modes with
  | nil => simp [factoredQuad]
  | cons hd tl ih =>
    rcases hd with ⟨g, v⟩
    simp only [factoredQuad]
    have hg : 0 ≤ g := hNonneg (g, v) (List.Mem.head tl)
    have htl : 0 ≤ factoredQuad tl := ih (fun p hp => hNonneg p (List.Mem.tail (g, v) hp))
    have hterm : 0 ≤ g * (v * v) := Int.mul_nonneg hg (sq_nonneg_int v)
    omega

/-- Theorem 2b: Strict positive definiteness on any nonzero projected mode when all gains `g_i > 0`. -/
theorem factored_quad_pos_of_nonzero (modes : List (Int × Int))
    (hPos : ∀ p ∈ modes, 0 < p.1)
    (hNz  : ∃ p ∈ modes, p.2 ≠ 0) :
    0 < factoredQuad modes := by
  induction modes with
  | nil =>
    rcases hNz with ⟨_, hmem, _⟩
    cases hmem
  | cons hd tl ih =>
    rcases hd with ⟨g, v⟩
    simp only [factoredQuad]
    have hg : 0 < g := hPos (g, v) (List.Mem.head tl)
    have htlNonneg : 0 ≤ factoredQuad tl :=
      factored_quad_nonneg tl (fun p hp => Int.le_of_lt (hPos p (List.Mem.tail (g, v) hp)))
    by_cases hv : v ≠ 0
    · have hterm : 0 < g * (v * v) := Int.mul_pos hg (sq_pos_of_ne_zero v hv)
      omega
    · have htermNonneg : 0 ≤ g * (v * v) := Int.mul_nonneg (Int.le_of_lt hg) (sq_nonneg_int v)
      have hNzTl : ∃ p ∈ tl, p.2 ≠ 0 := by
        rcases hNz with ⟨p, hmem, hp⟩
        cases hmem with
        | head => exact absurd hp hv
        | tail _ hmemTl => exact ⟨p, hmemTl, hp⟩
      have htlPos : 0 < factoredQuad tl := ih (fun p hp => hPos p (List.Mem.tail (g, v) hp)) hNzTl
      omega

/-- Theorem 2c: Exact Loewner sandwich `gMin · ‖v‖² ≤ Q_g(v) ≤ gMax · ‖v‖²` under bounded UBM gains. -/
theorem factored_quad_loewner_sandwich (modes : List (Int × Int)) (gMin gMax : Int)
    (hBounds : ∀ p ∈ modes, gMin ≤ p.1 ∧ p.1 ≤ gMax) :
    gMin * baselineQuad modes ≤ factoredQuad modes ∧
    factoredQuad modes ≤ gMax * baselineQuad modes := by
  induction modes with
  | nil => simp [factoredQuad, baselineQuad]
  | cons hd tl ih =>
    rcases hd with ⟨g, v⟩
    have ⟨hLo, hHi⟩ := hBounds (g, v) (List.Mem.head tl)
    have ⟨ihLo, ihHi⟩ := ih (fun p hp => hBounds p (List.Mem.tail (g, v) hp))
    have hsq : 0 ≤ v * v := sq_nonneg_int v
    have hMulLo : gMin * (v * v) ≤ g * (v * v) := Int.mul_le_mul_of_nonneg_right hLo hsq
    have hMulHi : g * (v * v) ≤ gMax * (v * v) := Int.mul_le_mul_of_nonneg_right hHi hsq
    simp only [factoredQuad, baselineQuad]
    rw [Int.mul_add, Int.mul_add]
    exact ⟨Int.add_le_add hMulLo ihLo, Int.add_le_add hMulHi ihHi⟩

/-- Theorem 2d: Exact ablation recovery — unit UBM gains (`g ≡ 1`, i.e., `φ = 0`) recover the baseline identically. -/
theorem ablation_identity (modes : List (Int × Int))
    (hUnit : ∀ p ∈ modes, p.1 = 1) :
    factoredQuad modes = baselineQuad modes := by
  induction modes with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨g, v⟩
    have hg : g = 1 := hUnit (g, v) (List.Mem.head tl)
    have htl : factoredQuad tl = baselineQuad tl := ih (fun p hp => hUnit p (List.Mem.tail (g, v) hp))
    simp [factoredQuad, baselineQuad, hg, htl]

/-! ## 3. Coupled 370-ch EMEG Information Dominance (`ds004837`) -/

/-- Additive Fisher information quadratic form for independent sensor blocks (MEG + simultaneous EEG). -/
def coupledEmegInfo (infoMeg infoEeg : Nat) : Nat := infoMeg + infoEeg

theorem coupled_emeg_dominates_meg (infoMeg infoEeg : Nat) :
    infoMeg ≤ coupledEmegInfo infoMeg infoEeg :=
  Nat.le_add_right infoMeg infoEeg

theorem coupled_emeg_strictly_dominates_meg (infoMeg infoEeg : Nat) (hEeg : 0 < infoEeg) :
    infoMeg < coupledEmegInfo infoMeg infoEeg := by
  unfold coupledEmegInfo
  omega

/-! ## 4. UBM Pretraining Contamination Gate -/

structure DatasetExposure where
  name                   : String
  inUbmPretrain          : Bool
  hasNeuralBenchHoldout  : Bool

/-- A dataset is valid for zero-shot UBM claims iff absent from UBM pretraining or strictly held out. -/
def leakFreeZeroShot (d : DatasetExposure) : Prop :=
  d.inUbmPretrain = false ∨ d.hasNeuralBenchHoldout = true

def ds004837Exposure : DatasetExposure := ⟨"ds004837", true, false⟩
def ds003944Exposure : DatasetExposure := ⟨"ds003944", false, false⟩
def ds003947Exposure : DatasetExposure := ⟨"ds003947", false, false⟩
def ds004000Exposure : DatasetExposure := ⟨"ds004000", false, false⟩
def aszed153Exposure : DatasetExposure := ⟨"ASZED-153", false, false⟩

theorem ds004837_fails_zero_shot_gate : ¬ leakFreeZeroShot ds004837Exposure := by
  unfold leakFreeZeroShot ds004837Exposure
  decide

theorem track_b_cohorts_pass_zero_shot_gate :
    leakFreeZeroShot ds003944Exposure ∧
    leakFreeZeroShot ds003947Exposure ∧
    leakFreeZeroShot ds004000Exposure ∧
    leakFreeZeroShot aszed153Exposure := by
  unfold leakFreeZeroShot ds003944Exposure ds003947Exposure ds004000Exposure aszed153Exposure
  decide

/-! ## 5. Kill-Switch Ablation Promotion Gate -/

/-- UBM-in-inverse promotion requires strict localization improvement AND coverage at or above floor. -/
def promoteUbmToInverse (baseErrUm ubmErrUm covFloorBp ubmCovBp : Nat) : Bool :=
  decide (ubmErrUm < baseErrUm ∧ covFloorBp ≤ ubmCovBp)

theorem kill_rule_blocks_non_improving_error (baseErrUm ubmErrUm covFloorBp ubmCovBp : Nat)
    (hNoGain : baseErrUm ≤ ubmErrUm) :
    promoteUbmToInverse baseErrUm ubmErrUm covFloorBp ubmCovBp = false := by
  unfold promoteUbmToInverse
  simp only [decide_eq_false_iff_not]
  omega

theorem kill_rule_blocks_undercoverage (baseErrUm ubmErrUm covFloorBp ubmCovBp : Nat)
    (hUnder : ubmCovBp < covFloorBp) :
    promoteUbmToInverse baseErrUm ubmErrUm covFloorBp ubmCovBp = false := by
  unfold promoteUbmToInverse
  simp only [decide_eq_false_iff_not]
  omega

/-! ## Axiom Audit -/
#print axioms causal_window_disjoint
#print axioms bidirectional_mae_overlaps_epoch
#print axioms localize_mi_zero_full_ubm_patches
#print axioms factored_quad_nonneg
#print axioms factored_quad_pos_of_nonzero
#print axioms factored_quad_loewner_sandwich
#print axioms ablation_identity
#print axioms coupled_emeg_dominates_meg
#print axioms coupled_emeg_strictly_dominates_meg
#print axioms ds004837_fails_zero_shot_gate
#print axioms track_b_cohorts_pass_zero_shot_gate
#print axioms kill_rule_blocks_non_improving_error
#print axioms kill_rule_blocks_undercoverage

end CausalUbmSubspacePrior
