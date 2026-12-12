import Mathlib

/-!
# Temporal Interference Stimulation (tTIS) & Parallel-RC Contact Admittance

Formalizes directional modulation-envelope geometry (Grossman et al. *Cell* 2017) and an
elementary parallel-RC contact-admittance inequality (`|Y(ω)|² = (1/R)² + (ω C)² ≥ (1/R)²`).

Machine-checked here (zero `sorry`):
* `ti_directional_envelope_nonneg` — `E_AM(e₁, e₂) = 2 min(|e₁|, |e₂|) ≥ 0`.
* `ti_directional_envelope_scale_homog` — positive 1-homogeneity for `α ≥ 0`.
* `ti_directional_envelope_le_sum` — `E_AM(e₁, e₂) ≤ |e₁| + |e₂|`.
* `ti_equal_amplitude_iff_tight` — `E_AM(e₁, e₂) = |e₁| + |e₂|` iff `|e₁| = |e₂|`.
* `ti_directional_envelope_concave_on_nonneg` — concavity of `2 min(|e₁|, |e₂|)` restricted to
  the non-negative orthant `e₁ ≥ 0, e₂ ≥ 0` (note: globally on `ℝ²`, `2 min(|e₁|, |e₂|)` is
  non-concave because of the sign-change creases; LP convexity holds per fixed-sign quadrant).
* `ti_capacitive_admittance_ge_dc` — elementary non-strict inequality `(1/R)² ≤ (1/R)² + (ω C)²`
  for a pure parallel-RC contact admittance `Y(ω) = 1/R + i ω C` (no bulk permittivity `i ω ε`
  and no series contact resistance `R_c`; distinct from Söderholm, Samavaki & Pursiainen 2026's
  full volume-admittivity Randles model).
-/

namespace EegOpenProblems.TemporalInterference

/-- Directional Temporal Interference modulation envelope amplitude `2 min(|e₁|, |e₂|)`. -/
def dirEnvelope (e₁ e₂ : ℝ) : ℝ :=
  2 * min |e₁| |e₂|

/-- Directional TI modulation envelope is always non-negative. -/
theorem ti_directional_envelope_nonneg (e₁ e₂ : ℝ) :
    0 ≤ dirEnvelope e₁ e₂ := by
  unfold dirEnvelope
  have h : 0 ≤ min |e₁| |e₂| := le_min (abs_nonneg e₁) (abs_nonneg e₂)
  linarith

/-- Positive 1-homogeneity of the directional TI envelope under joint current scaling `α ≥ 0`. -/
theorem ti_directional_envelope_scale_homog {α : ℝ} (hα : 0 ≤ α) (e₁ e₂ : ℝ) :
    dirEnvelope (α * e₁) (α * e₂) = α * dirEnvelope e₁ e₂ := by
  unfold dirEnvelope
  rw [abs_mul, abs_mul, abs_of_nonneg hα, ← mul_min_of_nonneg _ _ hα]
  ring

/-- Universal upper bound: `2 min(|e₁|, |e₂|) ≤ |e₁| + |e₂|`. -/
theorem ti_directional_envelope_le_sum (e₁ e₂ : ℝ) :
    dirEnvelope e₁ e₂ ≤ |e₁| + |e₂| := by
  unfold dirEnvelope
  have h1 : min |e₁| |e₂| ≤ |e₁| := min_le_left _ _
  have h2 : min |e₁| |e₂| ≤ |e₂| := min_le_right _ _
  linarith

/-- Balanced-Carrier Optimality: the modulation bound `2 min(|e₁|, |e₂|) = |e₁| + |e₂|` is
attained if and only if the two carrier amplitudes match exactly (`|e₁| = |e₂|`). -/
theorem ti_equal_amplitude_iff_tight (e₁ e₂ : ℝ) :
    dirEnvelope e₁ e₂ = |e₁| + |e₂| ↔ |e₁| = |e₂| := by
  unfold dirEnvelope
  constructor
  · intro h
    have h1 : min |e₁| |e₂| ≤ |e₁| := min_le_left _ _
    have h2 : min |e₁| |e₂| ≤ |e₂| := min_le_right _ _
    linarith
  · intro h
    rw [h, min_self]
    ring

/-- Concavity of the directional TI envelope restricted to the non-negative orthant
`a₁, a₂, b₁, b₂ ≥ 0` (certifying LP concavity `max t s.t. t ≤ 2 e₁, t ≤ 2 e₂` within a fixed-sign
orthant; globally on `ℝ²`, `2 min(|e₁|, |e₂|)` is non-concave across sign flips). -/
theorem ti_directional_envelope_concave_on_nonneg
    {a₁ a₂ b₁ b₂ t : ℝ} (ha₁ : 0 ≤ a₁) (ha₂ : 0 ≤ a₂) (hb₁ : 0 ≤ b₁) (hb₂ : 0 ≤ b₂)
    (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    t * dirEnvelope a₁ a₂ + (1 - t) * dirEnvelope b₁ b₂ ≤
      dirEnvelope (t * a₁ + (1 - t) * b₁) (t * a₂ + (1 - t) * b₂) := by
  have h1t : 0 ≤ 1 - t := sub_nonneg.mpr ht1
  have hca : 0 ≤ t * a₁ + (1 - t) * b₁ := add_nonneg (mul_nonneg ht0 ha₁) (mul_nonneg h1t hb₁)
  have hcb : 0 ≤ t * a₂ + (1 - t) * b₂ := add_nonneg (mul_nonneg ht0 ha₂) (mul_nonneg h1t hb₂)
  unfold dirEnvelope
  rw [abs_of_nonneg ha₁, abs_of_nonneg ha₂, abs_of_nonneg hb₁, abs_of_nonneg hb₂,
    abs_of_nonneg hca, abs_of_nonneg hcb]
  have hL : t * min a₁ a₂ + (1 - t) * min b₁ b₂ ≤ t * a₁ + (1 - t) * b₁ :=
    add_le_add (mul_le_mul_of_nonneg_left (min_le_left _ _) ht0)
               (mul_le_mul_of_nonneg_left (min_le_left _ _) h1t)
  have hR : t * min a₁ a₂ + (1 - t) * min b₁ b₂ ≤ t * a₂ + (1 - t) * b₂ :=
    add_le_add (mul_le_mul_of_nonneg_left (min_le_right _ _) ht0)
               (mul_le_mul_of_nonneg_left (min_le_right _ _) h1t)
  have hMin : t * min a₁ a₂ + (1 - t) * min b₁ b₂ ≤
      min (t * a₁ + (1 - t) * b₁) (t * a₂ + (1 - t) * b₂) := le_min hL hR
  linarith

/-- Parallel-RC Contact Admittance Lower Bound: for pure parallel-RC admittance
`Y(ω) = 1/R + i ω C` (without series resistance `R_c` or bulk permittivity), the squared
admittance magnitude satisfies `(1/R)² ≤ (1/R)² + (ω C)²` (non-strict; strict when `ω C ≠ 0`). -/
theorem ti_capacitive_admittance_ge_dc (R ω C : ℝ) :
    (1 / R) ^ 2 ≤ (1 / R) ^ 2 + (ω * C) ^ 2 := by
  linarith [sq_nonneg (ω * C)]

end EegOpenProblems.TemporalInterference
