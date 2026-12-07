import Mathlib

/-!
# Conductivity-robust multi-channel tES optimisation is a convex problem

Setting: electrode currents `I ∈ ℝᴱ`. For each of finitely many conductivity scenarios `k`
(e.g. skull conductivity samples) a linear map `A k` gives the field in the target/avoid region.
The robust design minimises the worst-case misfit `max_k ‖A k I - t‖` over the feasible set
{Kirchhoff: currents sum to zero; total injected current `Σ|Iₑ| ≤ 2·Imax`}.

Machine-checked (no `sorry`):
* `feasible_convex` — the feasible current set is convex.
* `worstCase_convex` — the worst-case misfit is a convex function of the currents.

So the robust problem is a convex programme: every local optimum is global, and standard
LP/SOCP/ADMM solvers apply. Not checked: how much robustness costs in focality or intensity on
a realistic head; that is numerical.
-/

namespace EegOpenProblems.RobustStimulation

variable {E F K : Type*} [Fintype E] [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- Feasible electrode currents: zero net current and a total-current budget. -/
def feasible (Imax : ℝ) : Set (E → ℝ) :=
  {I | ∑ e, I e = 0 ∧ ∑ e, |I e| ≤ 2 * Imax}

theorem feasible_convex (Imax : ℝ) : Convex ℝ (feasible (E := E) Imax) := by
  intro I hI J hJ a b ha hb hab
  obtain ⟨hI0, hI1⟩ := hI
  obtain ⟨hJ0, hJ1⟩ := hJ
  refine ⟨?_, ?_⟩
  · simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, Finset.sum_add_distrib,
      ← Finset.mul_sum, hI0, hJ0, mul_zero, add_zero]
  · calc ∑ e, |(a • I + b • J) e| ≤ ∑ e, (a * |I e| + b * |J e|) := by
          apply Finset.sum_le_sum
          intro e _
          simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
          calc |a * I e + b * J e| ≤ |a * I e| + |b * J e| := abs_add_le _ _
            _ = a * |I e| + b * |J e| := by
              rw [abs_mul, abs_mul, abs_of_nonneg ha, abs_of_nonneg hb]
      _ = a * ∑ e, |I e| + b * ∑ e, |J e| := by
          rw [Finset.sum_add_distrib, Finset.mul_sum, Finset.mul_sum]
      _ ≤ a * (2 * Imax) + b * (2 * Imax) := by gcongr
      _ = 2 * Imax := by rw [← add_mul, hab, one_mul]

/-- Worst-case misfit over a non-empty finite set of conductivity scenarios. -/
noncomputable def worstCase (S : Finset K) (hS : S.Nonempty) (A : K → (E → ℝ) →ₗ[ℝ] F) (t : F)
    (I : E → ℝ) : ℝ :=
  S.sup' hS fun k => ‖A k I - t‖

theorem worstCase_convex (S : Finset K) (hS : S.Nonempty) (A : K → (E → ℝ) →ₗ[ℝ] F) (t : F)
    (Imax : ℝ) : ConvexOn ℝ (feasible Imax) (worstCase S hS A t) := by
  refine ⟨feasible_convex Imax, ?_⟩
  intro I _ J _ a b ha hb hab
  unfold worstCase
  rw [Finset.sup'_le_iff]
  intro k hk
  have hI : ‖A k I - t‖ ≤ S.sup' hS fun k => ‖A k I - t‖ :=
    Finset.le_sup' (fun k => ‖A k I - t‖) hk
  have hJ : ‖A k J - t‖ ≤ S.sup' hS fun k => ‖A k J - t‖ :=
    Finset.le_sup' (fun k => ‖A k J - t‖) hk
  have hsplit : A k (a • I + b • J) - t = a • (A k I - t) + b • (A k J - t) := by
    rw [map_add, map_smul, map_smul, smul_sub, smul_sub]
    have : t = a • t + b • t := by rw [← add_smul, hab, one_smul]
    conv_lhs => rw [this]
    abel
  calc ‖A k (a • I + b • J) - t‖ = ‖a • (A k I - t) + b • (A k J - t)‖ := by rw [hsplit]
    _ ≤ a * ‖A k I - t‖ + b * ‖A k J - t‖ := by
        refine (norm_add_le _ _).trans ?_
        rw [norm_smul, norm_smul, Real.norm_of_nonneg ha, Real.norm_of_nonneg hb]
    _ ≤ a • (S.sup' hS fun k => ‖A k I - t‖) + b • (S.sup' hS fun k => ‖A k J - t‖) := by
        simp only [smul_eq_mul]
        gcongr

end EegOpenProblems.RobustStimulation
