import Mathlib

/-!
# Decision criteria for the empirical problems

These problems are settled by converged simulations or data, not by proof. Lean is used only to
fix what is being measured, so that two groups computing the number compute the same number.
Everything here compiles; the only theorem is elementary and fully proved.

* `logSensitivity` — relative change of a sensor reading per unit change of log-conductivity
  (`opm-orientation`, `skull-bound`, `calibration-uncertainty`).
* `TangentialMoreSensitive` — the `opm-orientation` claim at one source, as a proposition.
* `transfer_residual_le` — `transfer-test`: if the forward-model error vector `e` is
  `K`-Lipschitz in source position, correcting a source at `t` with the error measured by
  stimulating at `s` leaves at most `K · dist s t`. The open question is the size of `K` across
  tissue boundaries on a realistic head, which only simulation or recordings can give.
* `Covers` — `calibration-uncertainty`: a confidence region covers the true source.
-/

namespace EegOpenProblems.Empirical

/-- Relative sensitivity `σ · B'(σ) / B(σ)` of a reading `B` to conductivity `σ`. -/
noncomputable def logSensitivity (B : ℝ → ℝ) (σ : ℝ) : ℝ := σ * deriv B σ / B σ

/-- At one source: the tangential OPM component reacts more strongly to skull conductivity. -/
def TangentialMoreSensitive (Btan Brad : ℝ → ℝ) (σ : ℝ) : Prop :=
  |logSensitivity Brad σ| < |logSensitivity Btan σ|

/-- Error-vector transfer residual bound. -/
theorem transfer_residual_le {P V : Type*} [PseudoMetricSpace P] [SeminormedAddCommGroup V]
    {K : NNReal} {e : P → V} (he : LipschitzWith K e) (s t : P) :
    ‖e s - e t‖ ≤ K * dist s t := by
  simpa [dist_eq_norm] using he.dist_le_mul s t

/-- A region `R` (a set of source positions) covers the true position `x₀`. -/
def Covers {P : Type*} (R : Set P) (x₀ : P) : Prop := x₀ ∈ R

end EegOpenProblems.Empirical
