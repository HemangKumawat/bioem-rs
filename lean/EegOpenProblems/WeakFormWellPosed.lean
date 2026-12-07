import Mathlib

/-!
# Abstract well-posedness of a coercive weak form (Lax–Milgram)

Subtraction-type FEM source models (full, local, CutFEM variants) reduce the EEG forward problem
to a weak form `a(u, v) = f(v)` for a correction potential, where `a(u, v) = ∫ σ ∇u · ∇v`.

Machine-checked (no `sorry`), from Mathlib's `IsCoercive.continuousLinearEquivOfBilin`:
* `weak_form_exists_unique` — on any real Hilbert space, a bounded coercive bilinear form and
  a bounded linear right-hand side give exactly one solution.

Not checked (Mathlib lacks the pieces): that the EEG bilinear form is coercive on `H¹(Ω)/ℝ`
(needs a Poincaré–Wirtinger inequality on Sobolev spaces), that the local-subtraction right-hand
side is bounded, and any FEM convergence rate near conductivity interfaces.
-/

namespace EegOpenProblems.WeakForm

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] [CompleteSpace V]

theorem weak_form_exists_unique {B : V →L[ℝ] V →L[ℝ] ℝ} (hB : IsCoercive B)
    (f : StrongDual ℝ V) : ∃! u : V, ∀ v : V, B u v = f v := by
  set T := hB.continuousLinearEquivOfBilin
  set w := (InnerProductSpace.toDual ℝ V).symm f
  refine ⟨T.symm w, ?_, ?_⟩
  · intro v
    rw [← IsCoercive.continuousLinearEquivOfBilin_apply hB, ContinuousLinearEquiv.apply_symm_apply,
      InnerProductSpace.toDual_symm_apply]
  · intro u hu
    apply T.injective
    rw [ContinuousLinearEquiv.apply_symm_apply]
    apply ext_inner_right ℝ
    intro v
    rw [IsCoercive.continuousLinearEquivOfBilin_apply hB, hu v, InnerProductSpace.toDual_symm_apply]

end EegOpenProblems.WeakForm
