import Mathlib

/-!
# Unbiased dipole scanning when lead fields have different ranks

Problem `mixed-rank-unbiased`. Höltershinken et al. (Inverse Problems 42 (2026) 095009,
doi:10.1088/1361-6420/ae9f8d, Theorem 5) prove for full-rank (rank-3) lead fields that the
expected C-weighted residual variance of a single-dipole fit is minimised at the true lead field
for every lead-field configuration iff `C = ρ N⁻¹` (pre-whitening). On pp. 23–24 they note the
proof does not carry over when lead fields of different ranks occur (MEG; quasi-radial sources)
because the noise-distortion term `Tr(C L (Lᵀ C L)⁺ Lᵀ C N)` jumps discontinuously with rank,
and write: "We expect that it is possible to prove a result similar to theorem 5 in this general
case."

Machine-checked here (all zero `sorry`):
* `rv_le_of_range_le` — if the range of one lead field contains the range of another, its
  best-fit residual is no larger for EVERY data vector.
* `integral_rv_prewhitened` — exact closed-form expectation under `C = ρ N⁻¹` for ANY rank:
  `E[rv_{ρ N⁻¹}(d, L)] = E[s²] · rv_{ρ N⁻¹}(L₀ M, L) + ρ · (m - rank(L))`.
* `equal_rank_unbiased` — closes the equal-rank `if` direction of Theorem 5 for arbitrary
  (possibly deficient) rank `0 ≤ r ≤ 3`.
* `mixed_rank_dof_unbiased` — **scale-free mixed-rank Theorem 5 (`if`)**: dividing by residual
  degrees of freedom `m - rank(L)` makes `dofRv C d L = rv C d L / (m - rank(L))` unbiased
  across ALL mixed ranks `< m` simultaneously, without knowing `ρ`.
* `mixed_rank_additive_unbiased` — **additive rank-penalised form (`if`)**:
  `rv_{ρ N⁻¹}(d, L) + ρ · rank(L)` is unbiased across all mixed ranks.
* `mixed_rank_only_if` — **necessity (`only if`) for every rank `1 ≤ r ≤ 3 < m`**: if `C.PosDef`
  is not a positive scalar multiple of `N⁻¹`, then there exist equal-rank lead fields `L₀, L`
  of rank `r`, a nonzero moment `M`, and a strictly positive source amplitude `c > 0` where BOTH
  `E[rv_C(d, L)] < E[rv_C(d, L₀)]` and `E[dofRv_C(d, L)] < E[dofRv_C(d, L₀)]`.
* `raw_rv_strictly_biased_across_ranks` — under `C = ρ N⁻¹`, raw `rv` strictly prefers a larger
  containing rank (rank 3 strictly beats a true rank-2 source).
* `naive_score_div_rank_biased` — dividing explained variance (sLORETA score) by rank strictly
  prefers a smaller aligned rank (rank 1 strictly beats a true rank-3 source).
-/

open Matrix MeasureTheory
open scoped MatrixOrder BigOperators

namespace EegOpenProblems.MixedRank

variable {m : ℕ}

/-- C-weighted residual variance of the best single-dipole fit with lead field `L` (any rank). -/
noncomputable def rv (C : Matrix (Fin m) (Fin m) ℝ) (d : Fin m → ℝ)
    (L : Matrix (Fin m) (Fin 3) ℝ) : ℝ :=
  sInf (Set.range fun μ : Fin 3 → ℝ => (d - L *ᵥ μ) ⬝ᵥ C *ᵥ (d - L *ᵥ μ))

/-- Degrees-of-freedom-adjusted (reduced) residual variance for mixed-rank dipole scanning. -/
noncomputable def dofRv (C : Matrix (Fin m) (Fin m) ℝ) (d : Fin m → ℝ)
    (L : Matrix (Fin m) (Fin 3) ℝ) : ℝ :=
  rv C d L / ((m : ℝ) - (L.rank : ℝ))

/-- Nested lead-field ranges: the larger range never fits worse, for every data vector. -/
theorem rv_le_of_range_le {C : Matrix (Fin m) (Fin m) ℝ} (hC : C.PosSemidef) (d : Fin m → ℝ)
    (L₀ L : Matrix (Fin m) (Fin 3) ℝ) (hsub : ∀ μ₀, ∃ μ, L *ᵥ μ = L₀ *ᵥ μ₀) :
    rv C d L ≤ rv C d L₀ := by
  unfold rv
  apply csInf_le_csInf
  · refine ⟨0, ?_⟩
    rintro _ ⟨μ, rfl⟩
    simpa using hC.dotProduct_mulVec_nonneg (d - L *ᵥ μ)
  · exact Set.range_nonempty _
  · rintro _ ⟨μ₀, rfl⟩
    obtain ⟨μ, hμ⟩ := hsub μ₀
    exact ⟨μ, by simp only [hμ]⟩

lemma rv_nonneg {C : Matrix (Fin m) (Fin m) ℝ} (hC : C.PosSemidef) (d : Fin m → ℝ)
    (L : Matrix (Fin m) (Fin 3) ℝ) : 0 ≤ rv C d L := by
  unfold rv
  apply le_csInf (Set.range_nonempty _)
  rintro _ ⟨μ, rfl⟩
  simpa using hC.dotProduct_mulVec_nonneg (d - L *ᵥ μ)

lemma rv_self_eq_zero {C : Matrix (Fin m) (Fin m) ℝ} (hC : C.PosSemidef)
    (L₀ : Matrix (Fin m) (Fin 3) ℝ) (M : Fin 3 → ℝ) :
    rv C (L₀ *ᵥ M) L₀ = 0 := by
  apply le_antisymm _ (rv_nonneg hC _ _)
  unfold rv
  have hbdd : BddBelow (Set.range fun μ : Fin 3 → ℝ =>
      (L₀ *ᵥ M - L₀ *ᵥ μ) ⬝ᵥ C *ᵥ (L₀ *ᵥ M - L₀ *ᵥ μ)) := by
    refine ⟨0, ?_⟩
    rintro _ ⟨μ, rfl⟩
    simpa using hC.dotProduct_mulVec_nonneg (L₀ *ᵥ M - L₀ *ᵥ μ)
  calc
    sInf _ ≤ (L₀ *ᵥ M - L₀ *ᵥ M) ⬝ᵥ C *ᵥ (L₀ *ᵥ M - L₀ *ᵥ M) :=
      csInf_le hbdd ⟨M, rfl⟩
    _ = 0 := by simp

/-! ### Elementary finite-sum integrability helpers -/

private lemma integrable_sum' {Ω ι : Type*} [MeasureSpace Ω] (s : Finset ι) (f : ι → Ω → ℝ)
    (hf : ∀ i ∈ s, Integrable (f i)) : Integrable (fun ω => ∑ i ∈ s, f i ω) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih =>
    have h1 : Integrable (f a) := hf a (Finset.mem_insert_self a s)
    have h2 : Integrable (fun ω => ∑ i ∈ s, f i ω) :=
      ih (fun i hi => hf i (Finset.mem_insert_of_mem hi))
    have heq : (fun ω => ∑ i ∈ insert a s, f i ω) = (fun ω => f a ω + ∑ i ∈ s, f i ω) := by
      ext ω; exact Finset.sum_insert ha
    rw [heq]
    exact h1.add h2

private lemma integral_sum' {Ω ι : Type*} [MeasureSpace Ω] (s : Finset ι) (f : ι → Ω → ℝ)
    (hf : ∀ i ∈ s, Integrable (f i)) :
    ∫ ω, ∑ i ∈ s, f i ω = ∑ i ∈ s, ∫ ω, f i ω := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih =>
    have h1 : Integrable (f a) := hf a (Finset.mem_insert_self a s)
    have h2 : Integrable (fun ω => ∑ i ∈ s, f i ω) :=
      integrable_sum' s f (fun i hi => hf i (Finset.mem_insert_of_mem hi))
    have heq : (fun ω => ∑ i ∈ insert a s, f i ω) = (fun ω => f a ω + ∑ i ∈ s, f i ω) := by
      ext ω; exact Finset.sum_insert ha
    rw [heq, integral_add h1 h2, Finset.sum_insert ha,
        ih (fun i hi => hf i (Finset.mem_insert_of_mem hi))]

/-! ### Symmetric positive-definite square root via the spectral theorem -/

private lemma exists_posDef_sqrt {C : Matrix (Fin m) (Fin m) ℝ} (hC : C.PosDef) :
    ∃ S : Matrix (Fin m) (Fin m) ℝ, Sᵀ = S ∧ S.PosDef ∧ S * S = C := by
  let U : Matrix (Fin m) (Fin m) ℝ := hC.isHermitian.eigenvectorUnitary
  have hU_mem := hC.isHermitian.eigenvectorUnitary.2
  have hU_left : Uᵀ * U = 1 := by
    simpa [U, star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial] using hU_mem.1
  have hU_right : U * Uᵀ = 1 := by
    simpa [U, star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial] using hU_mem.2
  let d : Fin m → ℝ := fun i => Real.sqrt (hC.isHermitian.eigenvalues i)
  have hd_pos : ∀ i, 0 < d i := fun i => Real.sqrt_pos.mpr (hC.eigenvalues_pos i)
  let S : Matrix (Fin m) (Fin m) ℝ := U * diagonal d * Uᵀ
  have hS_symm : Sᵀ = S := by
    simp [S, Matrix.mul_assoc, transpose_mul, diagonal_transpose]
  have hS_sq : S * S = C := by
    have hspec := hC.isHermitian.spectral_theorem
    have hC_eq : C = U * diagonal hC.isHermitian.eigenvalues * Uᵀ := by
      simpa [U, Unitary.conjStarAlgAut_apply, star_eq_conjTranspose,
        conjTranspose_eq_transpose_of_trivial, Function.comp_def] using hspec
    calc
      S * S = U * diagonal d * (Uᵀ * U) * diagonal d * Uᵀ := by simp [S, Matrix.mul_assoc]
      _ = U * (diagonal d * diagonal d) * Uᵀ := by rw [hU_left]; simp [Matrix.mul_assoc]
      _ = U * diagonal hC.isHermitian.eigenvalues * Uᵀ := by
        congr 2
        rw [diagonal_mul_diagonal]
        congr 1
        ext i
        exact Real.mul_self_sqrt (hC.eigenvalues_pos i).le
      _ = C := hC_eq.symm
  have hS_pd : S.PosDef := by
    have hD_pd : (diagonal d).PosDef := Matrix.posDef_diagonal_iff.mpr hd_pos
    have hU_inj : Function.Injective (mulVec Uᵀ) := by
      intro x y hxy
      have := congrArg (mulVec U) hxy
      simpa [mulVec_mulVec, hU_right] using this
    have hpd := hD_pd.conjTranspose_mul_mul_same hU_inj
    simpa [S, conjTranspose_eq_transpose_of_trivial, transpose_transpose] using hpd
  exact ⟨S, hS_symm, hS_pd, hS_sq⟩

/-! ### Orthogonal-projection matrix representation of `rv C d L` -/

private noncomputable def orthProjMatrix (W : Submodule ℝ (EuclideanSpace ℝ (Fin m))) :
    Matrix (Fin m) (Fin m) ℝ :=
  LinearMap.toMatrix (EuclideanSpace.basisFun (Fin m) ℝ).toBasis
    (EuclideanSpace.basisFun (Fin m) ℝ).toBasis Wᗮ.starProjection.toLinearMap

private lemma orthProjMatrix_mulVec (W : Submodule ℝ (EuclideanSpace ℝ (Fin m)))
    (v : Fin m → ℝ) :
    orthProjMatrix W *ᵥ v =
      (Wᗮ.starProjection (WithLp.toLp 2 v)).ofLp := by
  let b := (EuclideanSpace.basisFun (Fin m) ℝ).toBasis
  have h := LinearMap.toMatrix_mulVec_repr b b Wᗮ.starProjection.toLinearMap (WithLp.toLp 2 v)
  have hrepr : (b.repr (WithLp.toLp 2 v) : Fin m → ℝ) = v := by
    ext i
    simp [b, EuclideanSpace.basisFun_repr]
  ext i
  have hi := congrFun h i
  rw [hrepr] at hi
  simpa [orthProjMatrix, b, EuclideanSpace.basisFun_repr] using hi

private lemma orthProjMatrix_trace (W : Submodule ℝ (EuclideanSpace ℝ (Fin m))) :
    (orthProjMatrix W).trace = (m : ℝ) - (Module.finrank ℝ W : ℝ) := by
  let b := (EuclideanSpace.basisFun (Fin m) ℝ).toBasis
  have h1 : (orthProjMatrix W).trace =
      LinearMap.trace ℝ (EuclideanSpace ℝ (Fin m)) Wᗮ.starProjection.toLinearMap :=
    (LinearMap.trace_eq_matrix_trace ℝ b Wᗮ.starProjection.toLinearMap).symm
  have hcomp : Wᗮ.starProjection.toLinearMap =
      Wᗮ.subtype.comp Wᗮ.orthogonalProjectionOnto.toLinearMap := by
    ext x
    rfl
  have hid : Wᗮ.orthogonalProjectionOnto.toLinearMap.comp Wᗮ.subtype = LinearMap.id :=
    LinearMap.ext fun x => Submodule.orthogonalProjectionOnto_mem_subspace_eq_self x
  rw [h1, hcomp, LinearMap.trace_comp_comm' Wᗮ.orthogonalProjectionOnto.toLinearMap Wᗮ.subtype,
      hid, LinearMap.trace_id]
  have hdim := Submodule.finrank_add_finrank_orthogonal W
  have hE : Module.finrank ℝ (EuclideanSpace ℝ (Fin m)) = m := by
    simp
  rw [hE] at hdim
  have hcast : (Module.finrank ℝ W : ℝ) + (Module.finrank ℝ Wᗮ : ℝ) = (m : ℝ) := by
    exact_mod_cast hdim
  linarith

private lemma rv_eq_qf_orthProj {C S : Matrix (Fin m) (Fin m) ℝ}
    (hS_symm : Sᵀ = S) (hS_sq : S * S = C)
    (L : Matrix (Fin m) (Fin 3) ℝ) (d : Fin m → ℝ) :
    let W : Submodule ℝ (EuclideanSpace ℝ (Fin m)) :=
      LinearMap.range ((EuclideanSpace.equiv (Fin m) ℝ).symm.toLinearMap.comp
        ((S * L).mulVecLin))
    rv C d L = d ⬝ᵥ (S * orthProjMatrix W * S) *ᵥ d := by
  intro W
  set u : EuclideanSpace ℝ (Fin m) := WithLp.toLp 2 (S *ᵥ d)
  have hquad : ∀ μ : Fin 3 → ℝ,
      (d - L *ᵥ μ) ⬝ᵥ C *ᵥ (d - L *ᵥ μ) =
        ‖u - WithLp.toLp 2 ((S * L) *ᵥ μ)‖ ^ 2 := by
    intro μ
    have h1 : (d - L *ᵥ μ) ⬝ᵥ C *ᵥ (d - L *ᵥ μ) =
        (S *ᵥ (d - L *ᵥ μ)) ⬝ᵥ (S *ᵥ (d - L *ᵥ μ)) := by
      rw [← hS_sq, ← mulVec_mulVec, dotProduct_mulVec]
      conv_lhs => rw [← hS_symm]
      rw [vecMul_transpose, hS_symm]
    have h2 : S *ᵥ (d - L *ᵥ μ) = (u - WithLp.toLp 2 ((S * L) *ᵥ μ)).ofLp := by
      ext i
      simp [u, mulVec_sub, mulVec_mulVec]
    rw [h1, h2, EuclideanSpace.norm_sq_eq]
    simp [dotProduct, Real.norm_eq_abs, sq]
  have hmin : IsLeast
      (Set.range fun μ : Fin 3 → ℝ => (d - L *ᵥ μ) ⬝ᵥ C *ᵥ (d - L *ᵥ μ))
      (‖Wᗮ.starProjection u‖ ^ 2) := by
    constructor
    · have hmem : W.starProjection u ∈ W := Submodule.starProjection_apply_mem W u
      rcases hmem with ⟨μ, hμ⟩
      refine ⟨μ, ?_⟩
      dsimp only
      rw [hquad μ]
      have hsub : u - WithLp.toLp 2 ((S * L) *ᵥ μ) = Wᗮ.starProjection u := by
        have hμ' : WithLp.toLp 2 ((S * L) *ᵥ μ) = W.starProjection u := hμ
        rw [hμ']
        have hsum := Submodule.starProjection_add_starProjection_orthogonal (K := W) u
        exact (eq_sub_of_add_eq' hsum).symm
      rw [hsub]
    · rintro _ ⟨μ, rfl⟩
      dsimp only
      rw [hquad μ]
      have hw : WithLp.toLp 2 ((S * L) *ᵥ μ) ∈ W := ⟨μ, rfl⟩
      have hpyth := Submodule.norm_sq_eq_add_norm_sq_projection
        (u - WithLp.toLp 2 ((S * L) *ᵥ μ)) W
      have horth : Wᗮ.starProjection (u - WithLp.toLp 2 ((S * L) *ᵥ μ)) = Wᗮ.starProjection u := by
        rw [map_sub]
        have h0 : Wᗮ.starProjection (WithLp.toLp 2 ((S * L) *ᵥ μ)) = 0 :=
          (Submodule.starProjection_apply_eq_zero_iff Wᗮ).mpr (by simpa using hw)
        rw [h0, sub_zero]
      have hnorm : ‖Wᗮ.orthogonalProjectionOnto (u - WithLp.toLp 2 ((S * L) *ᵥ μ))‖ =
          ‖Wᗮ.starProjection u‖ := by
        rw [← horth]
        rfl
      rw [hnorm] at hpyth
      nlinarith [sq_nonneg ‖W.orthogonalProjectionOnto (u - WithLp.toLp 2 ((S * L) *ᵥ μ))‖]
  have hrv_norm : rv C d L = ‖Wᗮ.starProjection u‖ ^ 2 := IsLeast.csInf_eq hmin
  rw [hrv_norm]
  have hinner : ‖Wᗮ.starProjection u‖ ^ 2 = @inner ℝ _ _ u (Wᗮ.starProjection u) := by
    rw [← real_inner_self_eq_norm_sq]
    have hsum := Submodule.starProjection_add_starProjection_orthogonal (K := W) u
    have horth : @inner ℝ _ _ (W.starProjection u) (Wᗮ.starProjection u) = 0 :=
      Submodule.inner_right_of_mem_orthogonal
        (Submodule.starProjection_apply_mem W u)
        (Submodule.starProjection_apply_mem Wᗮ u)
    calc
      @inner ℝ _ _ (Wᗮ.starProjection u) (Wᗮ.starProjection u)
          = @inner ℝ _ _ (W.starProjection u + Wᗮ.starProjection u) (Wᗮ.starProjection u) := by
            rw [inner_add_left, horth, zero_add]
      _ = @inner ℝ _ _ u (Wᗮ.starProjection u) := by rw [hsum]
  rw [hinner, EuclideanSpace.inner_eq_star_dotProduct]
  have hmv := orthProjMatrix_mulVec W (S *ᵥ d)
  simp only [star_trivial]
  rw [dotProduct_comm]
  change (S *ᵥ d) ⬝ᵥ (Wᗮ.starProjection u).ofLp = _
  rw [← hmv]
  calc
    (S *ᵥ d) ⬝ᵥ orthProjMatrix W *ᵥ (S *ᵥ d)
        = (d ᵥ* Sᵀ) ⬝ᵥ orthProjMatrix W *ᵥ (S *ᵥ d) := by rw [vecMul_transpose]
    _ = (d ᵥ* S) ⬝ᵥ orthProjMatrix W *ᵥ (S *ᵥ d) := by rw [hS_symm]
    _ = d ⬝ᵥ (S * orthProjMatrix W * S) *ᵥ d := by
        simp only [Matrix.mul_assoc, ← mulVec_mulVec, dotProduct_mulVec]

private lemma finrank_image_eq_rank {S : Matrix (Fin m) (Fin m) ℝ} (hS : S.PosDef)
    (L : Matrix (Fin m) (Fin 3) ℝ) :
    Module.finrank ℝ
      (LinearMap.range ((EuclideanSpace.equiv (Fin m) ℝ).symm.toLinearMap.comp
        ((S * L).mulVecLin))) = L.rank := by
  rw [LinearMap.range_comp]
  have h1 : Module.finrank ℝ
      (Submodule.map (EuclideanSpace.equiv (Fin m) ℝ).symm.toLinearMap
        (LinearMap.range (S * L).mulVecLin)) =
      Module.finrank ℝ (LinearMap.range (S * L).mulVecLin) :=
    LinearEquiv.finrank_map_eq (EuclideanSpace.equiv (Fin m) ℝ).symm.toLinearEquiv _
  rw [h1]
  have hdet : IsUnit S.det := hS.det_pos.ne'.isUnit
  have hrank : (S * L).rank = L.rank := Matrix.rank_mul_eq_right_of_isUnit_det S L hdet
  simpa [Matrix.rank] using hrank

/-! ### Expectation of quadratic forms under uncorrelated signal and noise -/

private lemma integral_qf_signal_noise {Ω : Type*} [MeasureSpace Ω]
    (A N : Matrix (Fin m) (Fin m) ℝ) (v : Fin m → ℝ)
    (s : Ω → ℝ) (n : Ω → Fin m → ℝ)
    (hs : MemLp s 2) (hn : ∀ i, MemLp (fun ω => n ω i) 2)
    (hcov : ∀ i j, ∫ ω, n ω i * n ω j = N i j)
    (hsn : ∀ i, ∫ ω, s ω * n ω i = 0) :
    ∫ ω, (s ω • v + n ω) ⬝ᵥ A *ᵥ (s ω • v + n ω) =
      (∫ ω, s ω ^ 2) * (v ⬝ᵥ A *ᵥ v) + (A * N).trace := by
  have hexpand : ∀ ω, (s ω • v + n ω) ⬝ᵥ A *ᵥ (s ω • v + n ω) =
      ∑ i : Fin m, ∑ j : Fin m,
        ((A i j * v i * v j) * (s ω ^ 2) +
         (A i j * v i) * (s ω * n ω j) +
         (A i j * v j) * (s ω * n ω i) +
         (A i j) * (n ω i * n ω j)) := by
    intro ω
    simp only [dotProduct, mulVec, Pi.add_apply, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    ring
  simp_rw [hexpand]
  have hint_ss : Integrable (fun ω => s ω ^ 2) := by
    have h := hs.integrable_mul hs
    have heq : (s * s : Ω → ℝ) = fun ω => s ω ^ 2 := by ext ω; simp [sq]
    rwa [heq] at h
  have hint_sn : ∀ j, Integrable (fun ω => s ω * n ω j) := fun j => hs.integrable_mul (hn j)
  have hint_nn : ∀ i j, Integrable (fun ω => n ω i * n ω j) :=
    fun i j => (hn i).integrable_mul (hn j)
  have hint_term : ∀ i j, Integrable (fun ω =>
      (A i j * v i * v j) * (s ω ^ 2) +
      (A i j * v i) * (s ω * n ω j) +
      (A i j * v j) * (s ω * n ω i) +
      (A i j) * (n ω i * n ω j)) := fun i j =>
    (((hint_ss.const_mul _).add ((hint_sn j).const_mul _)).add
      ((hint_sn i).const_mul _)).add ((hint_nn i j).const_mul _)
  rw [integral_sum' Finset.univ _ fun i _ => integrable_sum' Finset.univ _ fun j _ => hint_term i j]
  have hinner : ∀ i : Fin m,
      ∫ ω, ∑ j : Fin m,
        ((A i j * v i * v j) * (s ω ^ 2) +
         (A i j * v i) * (s ω * n ω j) +
         (A i j * v j) * (s ω * n ω i) +
         (A i j) * (n ω i * n ω j)) =
      ∑ j : Fin m, ((A i j * v i * v j) * (∫ ω, s ω ^ 2) + A i j * N i j) := by
    intro i
    rw [integral_sum' Finset.univ _ fun j _ => hint_term i j]
    refine Finset.sum_congr rfl fun j _ => ?_
    have hi1 : Integrable (fun ω => (A i j * v i * v j) * (s ω ^ 2)) := hint_ss.const_mul _
    have hi2 : Integrable (fun ω => (A i j * v i) * (s ω * n ω j)) := (hint_sn j).const_mul _
    have hi3 : Integrable (fun ω => (A i j * v j) * (s ω * n ω i)) := (hint_sn i).const_mul _
    have hi4 : Integrable (fun ω => (A i j) * (n ω i * n ω j)) := (hint_nn i j).const_mul _
    have hi12 : Integrable (fun ω => (A i j * v i * v j) * (s ω ^ 2) +
        (A i j * v i) * (s ω * n ω j)) := hi1.add hi2
    have hi123 : Integrable (fun ω => ((A i j * v i * v j) * (s ω ^ 2) +
        (A i j * v i) * (s ω * n ω j)) + (A i j * v j) * (s ω * n ω i)) := hi12.add hi3
    rw [integral_add hi123 hi4, integral_add hi12 hi3, integral_add hi1 hi2]
    simp only [integral_const_mul, hsn, hcov, mul_zero, add_zero]
  simp_rw [hinner, Finset.sum_add_distrib]
  congr 1
  · simp only [dotProduct, mulVec, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    ring
  · have hN_symm : ∀ i j, N i j = N j i := by
      intro i j
      rw [← hcov i j, ← hcov j i]
      congr 1
      ext ω
      ring
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    rw [hN_symm i j]

/-! ### Exact closed-form expected residual variance -/

/-- Exact expectation of `rv C (s • L₀ M + n) L` for general positive-definite `C`, any rank. -/
theorem integral_rv_eq_general {Ω : Type*} [MeasureSpace Ω]
    {C N : Matrix (Fin m) (Fin m) ℝ} (hC : C.PosDef)
    (L₀ L : Matrix (Fin m) (Fin 3) ℝ) (M : Fin 3 → ℝ)
    (s : Ω → ℝ) (n : Ω → Fin m → ℝ)
    (hs : MemLp s 2) (hn : ∀ i, MemLp (fun ω => n ω i) 2)
    (hcov : ∀ i j, ∫ ω, n ω i * n ω j = N i j)
    (hsn : ∀ i, ∫ ω, s ω * n ω i = 0) :
    ∃ S : Matrix (Fin m) (Fin m) ℝ, Sᵀ = S ∧ S.PosDef ∧ S * S = C ∧
      let W : Submodule ℝ (EuclideanSpace ℝ (Fin m)) :=
        LinearMap.range ((EuclideanSpace.equiv (Fin m) ℝ).symm.toLinearMap.comp
          ((S * L).mulVecLin))
      ∫ ω, rv C (s ω • (L₀ *ᵥ M) + n ω) L =
        (∫ ω, s ω ^ 2) * rv C (L₀ *ᵥ M) L + ((S * orthProjMatrix W * S) * N).trace := by
  obtain ⟨S, hS_symm, hS_pd, hS_sq⟩ := exists_posDef_sqrt hC
  refine ⟨S, hS_symm, hS_pd, hS_sq, ?_⟩
  intro W
  have hrv : ∀ d, rv C d L = d ⬝ᵥ (S * orthProjMatrix W * S) *ᵥ d :=
    fun d => rv_eq_qf_orthProj hS_symm hS_sq L d
  simp_rw [hrv]
  exact integral_qf_signal_noise (S * orthProjMatrix W * S) N (L₀ *ᵥ M) s n hs hn hcov hsn

/-- Exact closed-form expectation of pre-whitened residual variance for ANY lead-field rank:
`E[rv_{ρ N⁻¹}(s L₀ M + n, L)] = E[s²] · rv_{ρ N⁻¹}(L₀ M, L) + ρ · (m - rank(L))`. -/
theorem integral_rv_prewhitened {Ω : Type*} [MeasureSpace Ω]
    {N : Matrix (Fin m) (Fin m) ℝ} (hN : N.PosDef) {ρ : ℝ} (hρ : 0 < ρ)
    (L₀ L : Matrix (Fin m) (Fin 3) ℝ) (M : Fin 3 → ℝ)
    (s : Ω → ℝ) (n : Ω → Fin m → ℝ)
    (hs : MemLp s 2) (hn : ∀ i, MemLp (fun ω => n ω i) 2)
    (hcov : ∀ i j, ∫ ω, n ω i * n ω j = N i j)
    (hsn : ∀ i, ∫ ω, s ω * n ω i = 0) :
    ∫ ω, rv (ρ • N⁻¹) (s ω • (L₀ *ᵥ M) + n ω) L =
      (∫ ω, s ω ^ 2) * rv (ρ • N⁻¹) (L₀ *ᵥ M) L + ρ * ((m : ℝ) - (L.rank : ℝ)) := by
  have hC : (ρ • N⁻¹).PosDef := hN.inv.smul hρ
  obtain ⟨S, hS_symm, hS_pd, hS_sq, hgen⟩ :=
    integral_rv_eq_general hC L₀ L M s n hs hn hcov hsn
  dsimp only at hgen
  rw [hgen]
  congr 1
  have hN_unit : IsUnit N.det := hN.det_pos.ne'.isUnit
  have hS_unit : IsUnit S.det := hS_pd.det_pos.ne'.isUnit
  have hSN : S * S * N = ρ • (1 : Matrix (Fin m) (Fin m) ℝ) := by
    rw [hS_sq, Matrix.smul_mul, Matrix.nonsing_inv_mul N hN_unit]
  have hSNS : S * N * S = ρ • (1 : Matrix (Fin m) (Fin m) ℝ) := by
    calc
      S * N * S = S⁻¹ * (S * S * N) * S := by
        have h1 : S⁻¹ * (S * S * N) = S * N := by
          rw [← Matrix.mul_assoc S⁻¹ (S * S) N, ← Matrix.mul_assoc S⁻¹ S S,
              Matrix.nonsing_inv_mul S hS_unit, Matrix.one_mul]
        rw [h1]
      _ = S⁻¹ * (ρ • (1 : Matrix (Fin m) (Fin m) ℝ)) * S := by rw [hSN]
      _ = ρ • (S⁻¹ * S) := by simp
      _ = ρ • 1 := by rw [Matrix.nonsing_inv_mul S hS_unit]
  set W : Submodule ℝ (EuclideanSpace ℝ (Fin m)) :=
    LinearMap.range ((EuclideanSpace.equiv (Fin m) ℝ).symm.toLinearMap.comp
      ((S * L).mulVecLin))
  calc
    ((S * orthProjMatrix W * S) * N).trace
        = (S * (orthProjMatrix W * S * N)).trace := by simp [Matrix.mul_assoc]
    _ = ((orthProjMatrix W * S * N) * S).trace := Matrix.trace_mul_comm _ _
    _ = (orthProjMatrix W * (S * N * S)).trace := by simp [Matrix.mul_assoc]
    _ = (orthProjMatrix W * (ρ • (1 : Matrix (Fin m) (Fin m) ℝ))).trace := by rw [hSNS]
    _ = ρ * (orthProjMatrix W).trace := by
        rw [Matrix.mul_smul, Matrix.mul_one, Matrix.trace_smul, smul_eq_mul]
    _ = ρ * ((m : ℝ) - (L.rank : ℝ)) := by
        rw [orthProjMatrix_trace W, finrank_image_eq_rank hS_pd L]

/-! ### Main unbiasedness theorems (equal rank and mixed rank) -/

/-- Equal-rank analogue of Theorem 5 (`if` direction), for lead fields of any rank. -/
theorem equal_rank_unbiased {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (N : Matrix (Fin m) (Fin m) ℝ) (hN : N.PosDef) (ρ : ℝ) (hρ : 0 < ρ)
    (L₀ : Matrix (Fin m) (Fin 3) ℝ) (M : Fin 3 → ℝ) (s : Ω → ℝ) (n : Ω → Fin m → ℝ)
    (hs : MemLp s 2) (hn : ∀ i, MemLp (fun ω => n ω i) 2)
    (_hn0 : ∀ i, ∫ ω, n ω i = 0) (hcov : ∀ i j, ∫ ω, n ω i * n ω j = N i j)
    (hsn : ∀ i, ∫ ω, s ω * n ω i = 0)
    (L : Matrix (Fin m) (Fin 3) ℝ) (hrank : L.rank = L₀.rank) :
    ∫ ω, rv (ρ • N⁻¹) (s ω • (L₀ *ᵥ M) + n ω) L₀ ≤
      ∫ ω, rv (ρ • N⁻¹) (s ω • (L₀ *ᵥ M) + n ω) L := by
  have hC : (ρ • N⁻¹).PosSemidef := (hN.inv.smul hρ).posSemidef
  rw [integral_rv_prewhitened hN hρ L₀ L₀ M s n hs hn hcov hsn,
      integral_rv_prewhitened hN hρ L₀ L M s n hs hn hcov hsn,
      rv_self_eq_zero hC, mul_zero, zero_add, hrank]
  have hs2 : 0 ≤ ∫ ω, s ω ^ 2 := integral_nonneg fun ω => sq_nonneg (s ω)
  have hrv0 : 0 ≤ rv (ρ • N⁻¹) (L₀ *ᵥ M) L := rv_nonneg hC _ _
  linarith [mul_nonneg hs2 hrv0]

/-- **Mixed-rank Theorem 5 (`if` direction, scale-free DOF-normalised form):**
Dividing residual variance by the residual degrees of freedom `m - rank(L)` restores
unbiasedness across arbitrary mixed ranks `< m`, without knowing the scale factor `ρ`. -/
theorem mixed_rank_dof_unbiased {Ω : Type*} [MeasureSpace Ω]
    {N : Matrix (Fin m) (Fin m) ℝ} (hN : N.PosDef) {ρ : ℝ} (hρ : 0 < ρ)
    (L₀ L : Matrix (Fin m) (Fin 3) ℝ) (M : Fin 3 → ℝ)
    (hL₀ : L₀.rank < m) (hL : L.rank < m)
    (s : Ω → ℝ) (n : Ω → Fin m → ℝ)
    (hs : MemLp s 2) (hn : ∀ i, MemLp (fun ω => n ω i) 2)
    (hcov : ∀ i j, ∫ ω, n ω i * n ω j = N i j)
    (hsn : ∀ i, ∫ ω, s ω * n ω i = 0) :
    ∫ ω, dofRv (ρ • N⁻¹) (s ω • (L₀ *ᵥ M) + n ω) L₀ ≤
      ∫ ω, dofRv (ρ • N⁻¹) (s ω • (L₀ *ᵥ M) + n ω) L := by
  have hC : (ρ • N⁻¹).PosSemidef := (hN.inv.smul hρ).posSemidef
  have hpos₀ : (0 : ℝ) < (m : ℝ) - (L₀.rank : ℝ) := by
    have : (L₀.rank : ℝ) < (m : ℝ) := by exact_mod_cast hL₀
    linarith
  have hpos : (0 : ℝ) < (m : ℝ) - (L.rank : ℝ) := by
    have : (L.rank : ℝ) < (m : ℝ) := by exact_mod_cast hL
    linarith
  simp only [dofRv, integral_div]
  rw [integral_rv_prewhitened hN hρ L₀ L₀ M s n hs hn hcov hsn,
      integral_rv_prewhitened hN hρ L₀ L M s n hs hn hcov hsn,
      rv_self_eq_zero hC, mul_zero, zero_add]
  rw [mul_div_cancel_right₀ _ hpos₀.ne']
  have hs2 : 0 ≤ ∫ ω, s ω ^ 2 := integral_nonneg fun ω => sq_nonneg (s ω)
  have hrv0 : 0 ≤ rv (ρ • N⁻¹) (L₀ *ᵥ M) L := rv_nonneg hC _ _
  have hnum : ρ * ((m : ℝ) - (L.rank : ℝ)) ≤
      (∫ ω, s ω ^ 2) * rv (ρ • N⁻¹) (L₀ *ᵥ M) L + ρ * ((m : ℝ) - (L.rank : ℝ)) := by
    linarith [mul_nonneg hs2 hrv0]
  exact (le_div_iff₀ hpos).mpr hnum

/-- **Mixed-rank Theorem 5 (`if` direction, additive rank-penalised / Mallows-Cp form):**
Adding `ρ · rank(L)` to the pre-whitened residual variance cancels the rank jump exactly. -/
theorem mixed_rank_additive_unbiased {Ω : Type*} [MeasureSpace Ω]
    {N : Matrix (Fin m) (Fin m) ℝ} (hN : N.PosDef) {ρ : ℝ} (hρ : 0 < ρ)
    (L₀ L : Matrix (Fin m) (Fin 3) ℝ) (M : Fin 3 → ℝ)
    (s : Ω → ℝ) (n : Ω → Fin m → ℝ)
    (hs : MemLp s 2) (hn : ∀ i, MemLp (fun ω => n ω i) 2)
    (hcov : ∀ i j, ∫ ω, n ω i * n ω j = N i j)
    (hsn : ∀ i, ∫ ω, s ω * n ω i = 0) :
    (∫ ω, rv (ρ • N⁻¹) (s ω • (L₀ *ᵥ M) + n ω) L₀) + ρ * (L₀.rank : ℝ) ≤
      (∫ ω, rv (ρ • N⁻¹) (s ω • (L₀ *ᵥ M) + n ω) L) + ρ * (L.rank : ℝ) := by
  have hC : (ρ • N⁻¹).PosSemidef := (hN.inv.smul hρ).posSemidef
  rw [integral_rv_prewhitened hN hρ L₀ L₀ M s n hs hn hcov hsn,
      integral_rv_prewhitened hN hρ L₀ L M s n hs hn hcov hsn,
      rv_self_eq_zero hC, mul_zero, zero_add]
  have hs2 : 0 ≤ ∫ ω, s ω ^ 2 := integral_nonneg fun ω => sq_nonneg (s ω)
  have hrv0 : 0 ≤ rv (ρ • N⁻¹) (L₀ *ᵥ M) L := rv_nonneg hC _ _
  nlinarith [mul_nonneg hs2 hrv0]

/-! ### Necessity (`only if`) for every rank `1 ≤ r ≤ 3 < m`, without differentiation -/

/-- **Necessity (`only if`) of pre-whitening `C = ρ N⁻¹` for ANY rank `1 ≤ r ≤ 3 < m`:**
If `C.PosDef` is NOT a positive scalar multiple of `N⁻¹`, then for every rank `r` with
`1 ≤ r ≤ 3` and `r < m`, there exist rank-`r` lead fields `L₀, L`, a nonzero moment `M`,
and a strictly positive constant source amplitude `c > 0` such that `L` strictly beats the
true source `L₀` under BOTH `rv C` and `dofRv C`. -/
theorem mixed_rank_only_if {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    {C N : Matrix (Fin m) (Fin m) ℝ} (hC : C.PosDef) (hN : N.PosDef)
    (hnot : ¬ ∃ ρ : ℝ, 0 < ρ ∧ C = ρ • N⁻¹)
    {r : ℕ} (hr1 : 1 ≤ r) (hr3 : r ≤ 3) (hrm : r < m)
    (n : Ω → Fin m → ℝ)
    (hn : ∀ i, MemLp (fun ω => n ω i) 2)
    (hn0 : ∀ i, ∫ ω, n ω i = 0)
    (hcov : ∀ i j, ∫ ω, n ω i * n ω j = N i j) :
    ∃ (L₀ L : Matrix (Fin m) (Fin 3) ℝ) (M : Fin 3 → ℝ) (c : ℝ),
      L₀.rank = r ∧ L.rank = r ∧ M ≠ 0 ∧ 0 < c ∧
      (∫ ω, rv C (c • (L₀ *ᵥ M) + n ω) L < ∫ ω, rv C (c • (L₀ *ᵥ M) + n ω) L₀) ∧
      (∫ ω, dofRv C (c • (L₀ *ᵥ M) + n ω) L < ∫ ω, dofRv C (c • (L₀ *ᵥ M) + n ω) L₀) := by
  obtain ⟨S, hS_symm, hS_pd, hS_sq⟩ := exists_posDef_sqrt hC
  have hS_unit : IsUnit S.det := hS_pd.det_pos.ne'.isUnit
  have hS_inj : Function.Injective S.mulVec := by
    intro x y hxy
    have := congrArg (mulVec S⁻¹) hxy
    simpa [mulVec_mulVec, Matrix.nonsing_inv_mul S hS_unit] using this
  let B : Matrix (Fin m) (Fin m) ℝ := S * N * S
  have hB_pd : B.PosDef := by
    have hpd := hN.conjTranspose_mul_mul_same hS_inj
    simpa [B, conjTranspose_eq_transpose_of_trivial, hS_symm] using hpd
  let ev : Fin m → ℝ := hB_pd.isHermitian.eigenvalues
  have hex_neq : ∃ a b : Fin m, ev a < ev b := by
    by_contra hall
    push Not at hall
    have h0m : 0 < m := lt_of_lt_of_le (Nat.zero_lt_of_lt hr1) (le_of_lt hrm)
    let i0 : Fin m := ⟨0, h0m⟩
    have heq : ∀ i : Fin m, ev i = ev i0 := fun i => le_antisymm (hall i0 i) (hall i i0)
    have hB_scalar : B = ev i0 • (1 : Matrix (Fin m) (Fin m) ℝ) := by
      have hspec := hB_pd.isHermitian.spectral_theorem
      let U : Matrix (Fin m) (Fin m) ℝ := hB_pd.isHermitian.eigenvectorUnitary
      have hU_right : U * Uᵀ = 1 := by
        simpa [U, star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial] using
          hB_pd.isHermitian.eigenvectorUnitary.2.2
      have hB_eq : B = U * diagonal ev * Uᵀ := by
        simpa [U, ev, Unitary.conjStarAlgAut_apply, star_eq_conjTranspose,
          conjTranspose_eq_transpose_of_trivial, Function.comp_def] using hspec
      have hdiag : diagonal ev = ev i0 • (1 : Matrix (Fin m) (Fin m) ℝ) := by
        ext i j
        by_cases hij : i = j
        · subst hij; simp [heq i]
        · simp [hij]
      rw [hB_eq, hdiag, Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul, hU_right]
    have hev_pos : 0 < ev i0 := hB_pd.eigenvalues_pos i0
    have hC_eq : C = (ev i0) • N⁻¹ := by
      have hN_unit : IsUnit N.det := hN.det_pos.ne'.isUnit
      have hCN : C * N = ev i0 • (1 : Matrix (Fin m) (Fin m) ℝ) := by
        calc
          C * N = S * (S * N) := by rw [← hS_sq, Matrix.mul_assoc]
          _ = S * (B * S⁻¹) := by
            have h1 : B * S⁻¹ = S * N := by
              change S * N * S * S⁻¹ = S * N
              rw [Matrix.mul_assoc (S * N) S S⁻¹, Matrix.mul_nonsing_inv S hS_unit, Matrix.mul_one]
            rw [h1]
          _ = S * ((ev i0 • (1 : Matrix (Fin m) (Fin m) ℝ)) * S⁻¹) := by rw [hB_scalar]
          _ = ev i0 • (S * S⁻¹) := by simp
          _ = ev i0 • 1 := by rw [Matrix.mul_nonsing_inv S hS_unit]
      calc
        C = C * N * N⁻¹ := by
          rw [Matrix.mul_assoc, Matrix.mul_nonsing_inv N hN_unit, Matrix.mul_one]
        _ = (ev i0 • (1 : Matrix (Fin m) (Fin m) ℝ)) * N⁻¹ := by rw [hCN]
        _ = ev i0 • N⁻¹ := by rw [Matrix.smul_mul, Matrix.one_mul]
    exact hnot ⟨ev i0, hev_pos, hC_eq⟩
  obtain ⟨a, b, hab_ev⟩ := hex_neq
  have hab : a ≠ b := fun h => (h ▸ hab_ev).false
  have hcard_compl : r - 1 ≤ (Finset.univ.erase a |>.erase b).card := by
    have ha_mem : a ∈ (Finset.univ : Finset (Fin m)) := Finset.mem_univ a
    have hb_mem : b ∈ (Finset.univ : Finset (Fin m)).erase a :=
      Finset.mem_erase.mpr ⟨hab.symm, Finset.mem_univ b⟩
    rw [Finset.card_erase_of_mem hb_mem, Finset.card_erase_of_mem ha_mem, Finset.card_univ,
        Fintype.card_fin]
    omega
  obtain ⟨rest, hrest_sub, hrest_card⟩ := Finset.exists_subset_card_eq hcard_compl
  have ha_not_rest : a ∉ rest := fun h =>
    (Finset.mem_erase.mp (Finset.mem_erase.mp (hrest_sub h)).2).1 rfl
  have hb_not_rest : b ∉ rest := fun h =>
    (Finset.mem_erase.mp (hrest_sub h)).1 rfl
  let uB : OrthonormalBasis (Fin m) ℝ (EuclideanSpace ℝ (Fin m)) :=
    hB_pd.isHermitian.eigenvectorBasis
  let restList := rest.toList
  have hrest_len : restList.length = r - 1 := by
    simp [restList, hrest_card]
  let idxOf (head : Fin m) : Fin 3 → Option (Fin m) := fun k =>
    if hk0 : k.1 = 0 then some head
    else if hk2 : k.1 < r then some (restList.get ⟨k.1 - 1, by omega⟩)
    else none
  let colVec (opt : Option (Fin m)) : Fin m → ℝ :=
    match opt with
    | some j => S⁻¹ *ᵥ (uB j).ofLp
    | none => 0
  let LOf (head : Fin m) : Matrix (Fin m) (Fin 3) ℝ :=
    Matrix.of fun i k => colVec (idxOf head k) i
  let L₀ : Matrix (Fin m) (Fin 3) ℝ := LOf a
  let L : Matrix (Fin m) (Fin 3) ℝ := LOf b
  have hSL_col : ∀ (head : Fin m) (k : Fin 3),
      (S * LOf head) *ᵥ Pi.single k 1 =
        match idxOf head k with
        | some j => (uB j).ofLp
        | none => 0 := by
    intro head k
    have hmul : LOf head *ᵥ Pi.single k 1 = colVec (idxOf head k) := by
      ext i
      simp [LOf, mulVec, dotProduct, Pi.single_apply]
    rw [← mulVec_mulVec, hmul]
    cases h : idxOf head k with
    | none => simp [colVec]
    | some j =>
      simp only [colVec]
      rw [mulVec_mulVec, Matrix.mul_nonsing_inv S hS_unit, Matrix.one_mulVec]
  let S0 : Finset (Fin m) := insert a rest
  let S1 : Finset (Fin m) := insert b rest
  have hS0_card : S0.card = r := by
    rw [Finset.card_insert_of_notMem ha_not_rest, hrest_card]; omega
  have hS1_card : S1.card = r := by
    rw [Finset.card_insert_of_notMem hb_not_rest, hrest_card]; omega
  let W0 : Submodule ℝ (EuclideanSpace ℝ (Fin m)) :=
    LinearMap.range ((EuclideanSpace.equiv (Fin m) ℝ).symm.toLinearMap.comp ((S * L₀).mulVecLin))
  let W1 : Submodule ℝ (EuclideanSpace ℝ (Fin m)) :=
    LinearMap.range ((EuclideanSpace.equiv (Fin m) ℝ).symm.toLinearMap.comp ((S * L).mulVecLin))
  have hW_head_span : ∀ (head : Fin m),
      LinearMap.range ((EuclideanSpace.equiv (Fin m) ℝ).symm.toLinearMap.comp
        ((S * LOf head).mulVecLin)) =
      Submodule.span ℝ (uB '' ((insert head rest : Finset (Fin m)) : Set (Fin m))) := by
    intro head
    apply le_antisymm
    · rintro _ ⟨μ, rfl⟩
      have hdecomp : μ = ∑ k : Fin 3, μ k • Pi.single k (1 : ℝ) := by
        ext k; simp [Finset.sum_apply, Pi.single_apply]
      rw [hdecomp, map_sum]
      refine Submodule.sum_mem _ fun k _ => ?_
      rw [map_smul]
      refine Submodule.smul_mem _ _ ?_
      change WithLp.toLp 2 ((S * LOf head) *ᵥ Pi.single k 1) ∈ _
      rw [hSL_col head k]
      cases hk : idxOf head k with
      | none => exact Submodule.zero_mem _
      | some j =>
        refine Submodule.subset_span ⟨j, ?_, rfl⟩
        change j ∈ insert head rest
        dsimp only [idxOf] at hk
        split_ifs at hk with h0 hlt
        · have hj : head = j := Option.some.inj hk
          exact hj ▸ Finset.mem_insert_self head rest
        · have hj : restList.get ⟨k.1 - 1, by omega⟩ = j := Option.some.inj hk
          exact Finset.mem_insert_of_mem (hj ▸ Finset.mem_toList.mp (List.get_mem _ _))
    · rw [Submodule.span_le]
      rintro _ ⟨j, hj, rfl⟩
      have hex : ∃ k : Fin 3, idxOf head k = some j := by
        rcases Finset.mem_insert.mp hj with rfl | hjr
        · exact ⟨⟨0, by omega⟩, by simp [idxOf]⟩
        · have hj_list : j ∈ restList := Finset.mem_toList.mpr hjr
          obtain ⟨⟨p, hp⟩, hget⟩ := List.mem_iff_get.mp hj_list
          refine ⟨⟨p + 1, by omega⟩, ?_⟩
          have hp0 : p + 1 ≠ 0 := by omega
          have hpr : p + 1 < r := by omega
          dsimp only [idxOf]
          rw [dite_eq_right hp0, dite_eq_left hpr]
          exact congrArg some hget
      obtain ⟨k, hk⟩ := hex
      refine ⟨Pi.single k 1, ?_⟩
      change WithLp.toLp 2 ((S * LOf head) *ᵥ Pi.single k 1) = uB j
      rw [hSL_col head k, hk]
  have hW0_span : W0 = Submodule.span ℝ (uB '' (S0 : Set (Fin m))) := hW_head_span a
  have hW1_span : W1 = Submodule.span ℝ (uB '' (S1 : Set (Fin m))) := hW_head_span b
  have hfinrank_span : ∀ T : Finset (Fin m),
      Module.finrank ℝ (Submodule.span ℝ (uB '' (T : Set (Fin m)))) = T.card := by
    intro T
    have hli : LinearIndependent ℝ (fun x : T => uB x.1) :=
      uB.toBasis.linearIndependent.comp (fun x : T => x.1) Subtype.val_injective
    have hrange : Set.range (fun x : T => uB x.1) = uB '' (T : Set (Fin m)) := by
      ext y; simp
    rw [← hrange, finrank_span_eq_card hli, Fintype.card_coe]
  have hL0_rank : L₀.rank = r := by
    rw [← finrank_image_eq_rank hS_pd L₀]
    change Module.finrank ℝ W0 = r
    rw [hW0_span, hfinrank_span, hS0_card]
  have hL1_rank : L.rank = r := by
    rw [← finrank_image_eq_rank hS_pd L]
    change Module.finrank ℝ W1 = r
    rw [hW1_span, hfinrank_span, hS1_card]
  have htrace_B : ∀ (W : Submodule ℝ (EuclideanSpace ℝ (Fin m))) (T : Finset (Fin m)),
      W = Submodule.span ℝ (uB '' (T : Set (Fin m))) →
      ((S * orthProjMatrix W * S) * N).trace = ∑ i ∈ Finset.univ \ T, ev i := by
    intro W T hWT
    have hcomm : ((S * orthProjMatrix W * S) * N).trace = (orthProjMatrix W * B).trace := by
      calc
        ((S * orthProjMatrix W * S) * N).trace
            = (S * (orthProjMatrix W * S * N)).trace := by simp [Matrix.mul_assoc]
        _ = ((orthProjMatrix W * S * N) * S).trace := Matrix.trace_mul_comm _ _
        _ = (orthProjMatrix W * B).trace := by simp [B, Matrix.mul_assoc]
    rw [hcomm]
    let eFun := (EuclideanSpace.basisFun (Fin m) ℝ).toBasis
    let fB : EuclideanSpace ℝ (Fin m) →ₗ[ℝ] EuclideanSpace ℝ (Fin m) :=
      (EuclideanSpace.equiv (Fin m) ℝ).symm.toLinearMap.comp
        (B.mulVecLin.comp (EuclideanSpace.equiv (Fin m) ℝ).toLinearMap)
    have hmat_B : LinearMap.toMatrix eFun eFun fB = B := by
      ext i j
      simp [LinearMap.toMatrix_apply, eFun, fB, EuclideanSpace.basisFun_apply,
        EuclideanSpace.basisFun_repr, mulVec, dotProduct]
    have hmat_comp : orthProjMatrix W * B =
        LinearMap.toMatrix eFun eFun (Wᗮ.starProjection.toLinearMap.comp fB) := by
      rw [LinearMap.toMatrix_comp eFun eFun eFun, hmat_B]
      rfl
    rw [hmat_comp, ← LinearMap.trace_eq_matrix_trace ℝ eFun,
        LinearMap.trace_eq_matrix_trace ℝ uB.toBasis]
    simp only [Matrix.trace, Matrix.diag, LinearMap.toMatrix_apply]
    have hfB_eig : ∀ i : Fin m, fB (uB i) = ev i • uB i := by
      intro i
      have heig := hB_pd.isHermitian.mulVec_eigenvectorBasis i
      apply WithLp.ofLp_injective 2
      change B *ᵥ (uB i).ofLp = ev i • (uB i).ofLp
      exact heig
    have hproj_eig : ∀ i : Fin m,
        Wᗮ.starProjection (uB i) = if i ∈ T then 0 else uB i := by
      intro i
      by_cases hi : i ∈ T
      · simp only [hi, ↓reduceIte]
        have hmem : uB i ∈ W := by rw [hWT]; exact Submodule.subset_span ⟨i, hi, rfl⟩
        exact (Submodule.starProjection_apply_eq_zero_iff Wᗮ).mpr (by simpa using hmem)
      · simp only [hi, ↓reduceIte]
        have hmem : uB i ∈ Wᗮ := by
          rw [hWT, Submodule.mem_orthogonal]
          intro w hw
          refine Submodule.span_induction ?_ ?_ ?_ ?_ hw
          · rintro _ ⟨j, hj, rfl⟩
            have hji : j ≠ i := fun h => hi (h ▸ hj)
            exact uB.orthonormal.2 hji
          · simp
          · intro x y _ _ hx hy; rw [inner_add_left, hx, hy, add_zero]
          · intro r x _ hx; rw [inner_smul_left, hx, mul_zero]
        exact (Submodule.starProjection_eq_self_iff (K := Wᗮ)).mpr hmem
    have hterm : ∀ i : Fin m,
        uB.toBasis.repr ((Wᗮ.starProjection.toLinearMap.comp fB) (uB.toBasis i)) i =
          if i ∉ T then ev i else 0 := by
      intro i
      change uB.toBasis.repr ((Wᗮ.starProjection.toLinearMap.comp fB) (uB i)) i = _
      simp only [LinearMap.comp_apply, ContinuousLinearMap.coe_coe, hfB_eig i, map_smul,
        hproj_eig i]
      by_cases hi : i ∈ T
      · simp [hi]
      · have hrepr : (uB.toBasis.repr (uB i)) i = 1 := by
          change (uB.toBasis.repr (uB.toBasis i)) i = 1
          simp
        simp only [hi, not_false_eq_true, ↓reduceIte, Finsupp.smul_apply, smul_eq_mul, hrepr,
          mul_one]
    simp_rw [hterm]
    rw [← Finset.sum_filter]
    refine Finset.sum_congr ?_ fun _ _ => rfl
    ext i
    simp [Finset.mem_filter, Finset.mem_sdiff]
  have htr0 := htrace_B W0 S0 hW0_span
  have htr1 := htrace_B W1 S1 hW1_span
  have htr_diff : ((S * orthProjMatrix W1 * S) * N).trace + (ev b - ev a) =
      ((S * orthProjMatrix W0 * S) * N).trace := by
    rw [htr0, htr1]
    have ha_in : a ∈ Finset.univ \ S1 := by
      simp [S1, hab, ha_not_rest]
    have hb_in : b ∈ Finset.univ \ S0 := by
      simp [S0, hab.symm, hb_not_rest]
    have hsdiff_eq : (Finset.univ \ S1).erase a = (Finset.univ \ S0).erase b := by
      ext i
      simp only [Finset.mem_erase, Finset.mem_sdiff, Finset.mem_univ, true_and,
        S0, S1, Finset.mem_insert, not_or]
      tauto
    have hsum1 := Finset.add_sum_erase (Finset.univ \ S1) ev ha_in
    have hsum0 := Finset.add_sum_erase (Finset.univ \ S0) ev hb_in
    rw [hsdiff_eq] at hsum1
    linarith
  let M : Fin 3 → ℝ := ![1, 0, 0]
  have hM_ne : M ≠ 0 := by
    intro h0
    have := congrFun h0 0
    norm_num [M] at this
  let gap : ℝ := ev b - ev a
  have hgap : 0 < gap := sub_pos.mpr hab_ev
  let sig : ℝ := rv C (L₀ *ᵥ M) L
  have hsig : 0 ≤ sig := rv_nonneg hC.posSemidef _ _
  let c : ℝ := Real.sqrt (gap / (2 * (sig + 1)))
  have hc_pos : 0 < c := Real.sqrt_pos.mpr (div_pos hgap (by linarith))
  have hc_sq : c ^ 2 = gap / (2 * (sig + 1)) := Real.sq_sqrt (div_pos hgap (by linarith)).le
  have hc_sig_lt : c ^ 2 * sig < gap := by
    rw [hc_sq]
    have hden : 0 < 2 * (sig + 1) := by linarith
    rw [div_mul_eq_mul_div, div_lt_iff₀ hden]
    nlinarith
  have hs_mem : MemLp (fun _ : Ω => c) 2 := memLp_const c
  have hsn_c : ∀ i, ∫ ω, c * n ω i = 0 := fun i => by
    rw [integral_const_mul, hn0 i, mul_zero]
  have hr0_int : ∫ ω, rv C (c • (L₀ *ᵥ M) + n ω) L₀ =
      ((S * orthProjMatrix W0 * S) * N).trace := by
    have hrv_eq : ∀ d, rv C d L₀ = d ⬝ᵥ (S * orthProjMatrix W0 * S) *ᵥ d :=
      fun d => rv_eq_qf_orthProj hS_symm hS_sq L₀ d
    simp_rw [hrv_eq]
    rw [integral_qf_signal_noise (S * orthProjMatrix W0 * S) N (L₀ *ᵥ M)
        (fun _ => c) n hs_mem hn hcov hsn_c]
    rw [← hrv_eq (L₀ *ᵥ M), rv_self_eq_zero hC.posSemidef, mul_zero, zero_add]
  have hr1_int : ∫ ω, rv C (c • (L₀ *ᵥ M) + n ω) L =
      c ^ 2 * sig + ((S * orthProjMatrix W1 * S) * N).trace := by
    have hrv_eq : ∀ d, rv C d L = d ⬝ᵥ (S * orthProjMatrix W1 * S) *ᵥ d :=
      fun d => rv_eq_qf_orthProj hS_symm hS_sq L d
    simp_rw [hrv_eq]
    rw [integral_qf_signal_noise (S * orthProjMatrix W1 * S) N (L₀ *ᵥ M)
        (fun _ => c) n hs_mem hn hcov hsn_c]
    rw [← hrv_eq (L₀ *ᵥ M)]
    simp [sig, integral_const]
  have hlt_rv : ∫ ω, rv C (c • (L₀ *ᵥ M) + n ω) L < ∫ ω, rv C (c • (L₀ *ᵥ M) + n ω) L₀ := by
    rw [hr0_int, hr1_int]
    linarith [htr_diff, hc_sig_lt]
  have hlt_dof : ∫ ω, dofRv C (c • (L₀ *ᵥ M) + n ω) L <
      ∫ ω, dofRv C (c • (L₀ *ᵥ M) + n ω) L₀ := by
    simp only [dofRv, integral_div, hL0_rank, hL1_rank]
    have hpos_den : (0 : ℝ) < (m : ℝ) - (r : ℝ) := by
      have : (r : ℝ) < (m : ℝ) := by exact_mod_cast hrm
      linarith
    exact div_lt_div_of_pos_right hlt_rv hpos_den
  exact ⟨L₀, L, M, c, hL0_rank, hL1_rank, hM_ne, hc_pos, hlt_rv, hlt_dof⟩

/-! ### Sharp counterexamples: why raw `rv` and naive `score / rank` fail across ranks -/

/-- Under exact pre-whitening `C = ρ N⁻¹`, unnormalised `rv` is strictly biased toward higher rank:
a rank-3 candidate containing a true rank-2 lead field strictly beats the true source. -/
theorem raw_rv_strictly_biased_across_ranks {Ω : Type*} [MeasureSpace Ω]
    {N : Matrix (Fin m) (Fin m) ℝ} (hN : N.PosDef) {ρ : ℝ} (hρ : 0 < ρ)
    (L₀ L : Matrix (Fin m) (Fin 3) ℝ) (M : Fin 3 → ℝ)
    (hsub : ∀ μ₀, ∃ μ, L *ᵥ μ = L₀ *ᵥ μ₀) (hrank : L₀.rank < L.rank)
    (s : Ω → ℝ) (n : Ω → Fin m → ℝ)
    (hs : MemLp s 2) (hn : ∀ i, MemLp (fun ω => n ω i) 2)
    (hcov : ∀ i j, ∫ ω, n ω i * n ω j = N i j)
    (hsn : ∀ i, ∫ ω, s ω * n ω i = 0) :
    ∫ ω, rv (ρ • N⁻¹) (s ω • (L₀ *ᵥ M) + n ω) L <
      ∫ ω, rv (ρ • N⁻¹) (s ω • (L₀ *ᵥ M) + n ω) L₀ := by
  have hC : (ρ • N⁻¹).PosSemidef := (hN.inv.smul hρ).posSemidef
  have hrv_zero : rv (ρ • N⁻¹) (L₀ *ᵥ M) L = 0 := by
    apply le_antisymm _ (rv_nonneg hC _ _)
    calc
      rv (ρ • N⁻¹) (L₀ *ᵥ M) L ≤ rv (ρ • N⁻¹) (L₀ *ᵥ M) L₀ :=
        rv_le_of_range_le hC _ L₀ L hsub
      _ = 0 := rv_self_eq_zero hC _ _
  rw [integral_rv_prewhitened hN hρ L₀ L M s n hs hn hcov hsn,
      integral_rv_prewhitened hN hρ L₀ L₀ M s n hs hn hcov hsn,
      hrv_zero, rv_self_eq_zero hC]
  simp only [mul_zero, zero_add]
  have hcast : (L₀.rank : ℝ) < (L.rank : ℝ) := by exact_mod_cast hrank
  nlinarith

/-- Naive rank-normalised explained variance (`(‖d‖²_C - rv C d L) / rank(L)`) is strictly
biased toward LOWER rank: for a rank-3 true lead field `L₀ = I₃` with `N = C = I₃`, `s = 1`,
`M = (1, 0, 0)`, a rank-1 candidate aligned with `L₀ M` strictly beats the true rank-3 source
(`2 > 4/3`). -/
theorem naive_score_div_rank_biased {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (n : Ω → Fin 3 → ℝ)
    (hn : ∀ i, MemLp (fun ω => n ω i) 2)
    (hn0 : ∀ i, ∫ ω, n ω i = 0)
    (hcov : ∀ i j, ∫ ω, n ω i * n ω j = (1 : Matrix (Fin 3) (Fin 3) ℝ) i j) :
    let L₀ : Matrix (Fin 3) (Fin 3) ℝ := 1
    let L₁ : Matrix (Fin 3) (Fin 3) ℝ := Matrix.of ![![1, 0, 0], ![0, 0, 0], ![0, 0, 0]]
    let M : Fin 3 → ℝ := ![1, 0, 0]
    let scoreOf (L : Matrix (Fin 3) (Fin 3) ℝ) :=
      (∫ ω, (L₀ *ᵥ M + n ω) ⬝ᵥ (L₀ *ᵥ M + n ω) - rv 1 (L₀ *ᵥ M + n ω) L) / (L.rank : ℝ)
    L₀.rank = 3 ∧ L₁.rank = 1 ∧ scoreOf L₀ < scoreOf L₁ := by
  intro L₀ L₁ M scoreOf
  have hN : (1 : Matrix (Fin 3) (Fin 3) ℝ).PosDef := Matrix.PosDef.one
  have hs1 : MemLp (fun _ : Ω => (1 : ℝ)) 2 := memLp_const 1
  have hsn1 : ∀ i, ∫ ω, (1 : ℝ) * n ω i = 0 := fun i => by simpa using hn0 i
  have hL0_rank : L₀.rank = 3 := by
    have : L₀.rank = Fintype.card (Fin 3) := by
      simp [L₀]
    simpa using this
  have hL1_rank : L₁.rank = 1 := by
    have hrange : LinearMap.range L₁.mulVecLin =
        Submodule.span ℝ {Pi.single (0 : Fin 3) (1 : ℝ)} := by
      apply le_antisymm
      · rintro _ ⟨v, rfl⟩
        change L₁ *ᵥ v ∈ _
        have hv : L₁ *ᵥ v = v 0 • Pi.single (0 : Fin 3) (1 : ℝ) := by
          ext i
          fin_cases i <;> simp [L₁, mulVec, dotProduct, Fin.sum_univ_three]
        rw [hv]
        exact Submodule.smul_mem _ _ (Submodule.subset_span rfl)
      · rw [Submodule.span_le]
        rintro _ rfl
        refine ⟨![1, 0, 0], ?_⟩
        change L₁ *ᵥ ![1, 0, 0] = Pi.single 0 1
        ext i
        fin_cases i <;> simp [L₁, mulVec, dotProduct, Fin.sum_univ_three]
    change Module.finrank ℝ (LinearMap.range L₁.mulVecLin) = 1
    rw [hrange, finrank_span_singleton]
    intro h0
    have := congrFun h0 0
    norm_num at this
  have hdata : ∫ ω, (L₀ *ᵥ M + n ω) ⬝ᵥ (L₀ *ᵥ M + n ω) = 4 := by
    have h := integral_qf_signal_noise (1 : Matrix (Fin 3) (Fin 3) ℝ) 1 (L₀ *ᵥ M)
      (fun _ => 1) n hs1 hn hcov hsn1
    have hv : (L₀ *ᵥ M) ⬝ᵥ (1 : Matrix (Fin 3) (Fin 3) ℝ) *ᵥ (L₀ *ᵥ M) = 1 := by
      simp [L₀, M, dotProduct, Fin.sum_univ_three]
    have htr : ((1 : Matrix (Fin 3) (Fin 3) ℝ) * 1).trace = 3 := by
      simp [Matrix.trace]
    rw [hv, htr] at h
    have h1 : (∫ _ : Ω, (1 : ℝ) ^ 2) = 1 := by simp [integral_const]
    rw [h1] at h
    have hlhs : (fun ω => ((1 : ℝ) • (L₀ *ᵥ M) + n ω) ⬝ᵥ
        (1 : Matrix (Fin 3) (Fin 3) ℝ) *ᵥ ((1 : ℝ) • (L₀ *ᵥ M) + n ω)) =
        fun ω => (L₀ *ᵥ M + n ω) ⬝ᵥ (L₀ *ᵥ M + n ω) := by
      ext ω; simp
    rw [hlhs] at h
    linarith
  have hrv0 : ∫ ω, rv 1 (L₀ *ᵥ M + n ω) L₀ = 0 := by
    have h := integral_rv_prewhitened hN one_pos L₀ L₀ M (fun _ => 1) n hs1 hn hcov hsn1
    have h1 : ((1 : ℝ) • (1 : Matrix (Fin 3) (Fin 3) ℝ)⁻¹) = 1 := by simp
    simp only [h1, one_smul] at h
    rw [rv_self_eq_zero hN.posSemidef, hL0_rank] at h
    simpa [L₀] using h
  have hrv1 : ∫ ω, rv 1 (L₀ *ᵥ M + n ω) L₁ = 2 := by
    have h := integral_rv_prewhitened hN one_pos L₀ L₁ M (fun _ => 1) n hs1 hn hcov hsn1
    have h1 : ((1 : ℝ) • (1 : Matrix (Fin 3) (Fin 3) ℝ)⁻¹) = 1 := by simp
    simp only [h1, one_smul] at h
    have hfit : rv 1 (L₀ *ᵥ M) L₁ = 0 := by
      apply le_antisymm _ (rv_nonneg hN.posSemidef _ _)
      have hbdd : BddBelow (Set.range fun μ : Fin 3 → ℝ =>
          (L₀ *ᵥ M - L₁ *ᵥ μ) ⬝ᵥ (1 : Matrix (Fin 3) (Fin 3) ℝ) *ᵥ (L₀ *ᵥ M - L₁ *ᵥ μ)) := by
        refine ⟨0, ?_⟩
        rintro _ ⟨μ, rfl⟩
        exact hN.posSemidef.dotProduct_mulVec_nonneg (L₀ *ᵥ M - L₁ *ᵥ μ)
      have heq : L₁ *ᵥ M = L₀ *ᵥ M := by
        ext i; fin_cases i <;> simp [L₀, L₁, M, mulVec, dotProduct, Fin.sum_univ_three]
      calc
        rv 1 (L₀ *ᵥ M) L₁ ≤ (L₀ *ᵥ M - L₁ *ᵥ M) ⬝ᵥ (1 : Matrix (Fin 3) (Fin 3) ℝ) *ᵥ
            (L₀ *ᵥ M - L₁ *ᵥ M) := csInf_le hbdd ⟨M, rfl⟩
        _ = 0 := by simp [heq]
    rw [hfit, hL1_rank] at h
    have h3 : (1 : ℝ) * ((3 : ℝ) - (1 : ℝ)) = 2 := by norm_num
    rw [mul_zero, zero_add] at h
    simpa [L₀, h3] using h
  have hint_d : Integrable (fun ω => (L₀ *ᵥ M + n ω) ⬝ᵥ (L₀ *ᵥ M + n ω)) := by
    have : ∀ ω, (L₀ *ᵥ M + n ω) ⬝ᵥ (L₀ *ᵥ M + n ω) =
        ∑ i : Fin 3, ((L₀ *ᵥ M) i + n ω i) * ((L₀ *ᵥ M) i + n ω i) := fun ω => by
      simp [dotProduct]
    simp_rw [this]
    refine integrable_sum' Finset.univ _ fun i _ => ?_
    have hi : MemLp (fun ω => (L₀ *ᵥ M) i + n ω i) 2 := (memLp_const _).add (hn i)
    exact hi.integrable_mul hi
  have hint_rv : ∀ L : Matrix (Fin 3) (Fin 3) ℝ, Integrable (fun ω => rv 1 (L₀ *ᵥ M + n ω) L) := by
    intro L
    let W : Submodule ℝ (EuclideanSpace ℝ (Fin 3)) :=
      LinearMap.range ((EuclideanSpace.equiv (Fin 3) ℝ).symm.toLinearMap.comp
        (((1 : Matrix (Fin 3) (Fin 3) ℝ) * L).mulVecLin))
    have hrv_eq : ∀ ω, rv 1 (L₀ *ᵥ M + n ω) L =
        (L₀ *ᵥ M + n ω) ⬝ᵥ (1 * orthProjMatrix W * 1) *ᵥ (L₀ *ᵥ M + n ω) := fun ω =>
      rv_eq_qf_orthProj (S := 1) Matrix.transpose_one (Matrix.one_mul 1) L _
    simp_rw [hrv_eq]
    have hexp : ∀ ω, (L₀ *ᵥ M + n ω) ⬝ᵥ (1 * orthProjMatrix W * 1) *ᵥ (L₀ *ᵥ M + n ω) =
        ∑ i : Fin 3, ∑ j : Fin 3,
          (orthProjMatrix W i j) * (((L₀ *ᵥ M) i + n ω i) * ((L₀ *ᵥ M) j + n ω j)) := by
      intro ω
      simp only [Matrix.one_mul, Matrix.mul_one, dotProduct, mulVec, Pi.add_apply, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      ring
    simp_rw [hexp]
    refine integrable_sum' Finset.univ _ fun i _ => integrable_sum' Finset.univ _ fun j _ => ?_
    have hi : MemLp (fun ω => (L₀ *ᵥ M) i + n ω i) 2 := (memLp_const _).add (hn i)
    have hj : MemLp (fun ω => (L₀ *ᵥ M) j + n ω j) 2 := (memLp_const _).add (hn j)
    exact (hi.integrable_mul hj).const_mul _
  refine ⟨hL0_rank, hL1_rank, ?_⟩
  simp only [scoreOf]
  rw [integral_sub hint_d (hint_rv L₀), integral_sub hint_d (hint_rv L₁),
      hdata, hrv0, hrv1, hL0_rank, hL1_rank]
  norm_num

end EegOpenProblems.MixedRank
