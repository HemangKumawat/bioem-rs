import Mathlib

/-!
# Exact source-position derivatives through the transfer matrix

Problems `fem-derivatives` and `skull-bound`. With a transfer matrix `T` (one linear solve per
sensor, done once), a subtraction-type FEM lead field is `L(x) = T (b x)`, where `b x` is the
right-hand side assembled for a dipole at position `x`.

Machine-checked (no `sorry`):
* `leadfield_hasFDerivAt` — if the right-hand side is differentiable in the source position,
  the discrete lead field is differentiable with derivative `T ∘ b'(x)`: differentiate the
  right-hand side, apply the same transfer matrix, and no finite-difference step is needed.

Not checked: whether `b` is differentiable (or even continuous) as the source crosses element
faces for a given source model. Patch-based right-hand sides change their support when the
source moves between elements, so this is a property of each source model and mesh, decided
numerically.
-/

namespace EegOpenProblems.ForwardDerivatives

variable {X R S : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
  [NormedAddCommGroup R] [NormedSpace ℝ R] [NormedAddCommGroup S] [NormedSpace ℝ S]

theorem leadfield_hasFDerivAt (T : R →L[ℝ] S) {b : X → R} {b' : X →L[ℝ] R} {x : X}
    (hb : HasFDerivAt b b' x) : HasFDerivAt (fun y => T (b y)) (T.comp b') x :=
  T.hasFDerivAt.comp x hb

end EegOpenProblems.ForwardDerivatives
