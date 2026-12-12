# EEG/MEG/OPM Bioelectromagnetism Open Problems — Lean 4 Formalization (`186 / 186` Theorems & Lemmas)

Standalone **Lean 4** + **Mathlib** formalization supporting `bioem-rs`, the BioEM Open-Problems Ontology, and the IBB Münster / Tampere University verification suite.

- **Verified Declarations:** **`186 / 186`** across **26 modules** (100% axiom-checked in [`AxiomCheck.lean`](AxiomCheck.lean); includes `19` auto-generated kernel theorems in `GeneratedKernels.lean` byte-locked to `specs/bioem_kernels.py` alongside `generated_kernels.rs`, `generated_laws.py`, and `thesis/generated_equations.tex`)
- **Axioms Used:** Strictly standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`) — **zero `sorry`**, **zero custom axioms**, **zero unproved megatheorems**
- **Build Policy:** `warn.sorry = true`, `warningAsError = true`, `autoImplicit = false`, `relaxedAutoImplicit = false` in [`lakefile.toml`](lakefile.toml)
- **Metadata:** Mathlib Initiative [`formalization.yaml`](formalization.yaml) (`v0.4` schema compliant)
- **Toolchain:** `leanprover/lean4:v4.36.0-rc2` + Mathlib pinned in [`lake-manifest.json`](lake-manifest.json)

---

## Build & Verification Quickstart

```bash
# Install elan if needed:
# curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain none

lake exe cache get              # download prebuilt Mathlib oleans
lake build                      # strict build (warn.sorry = true, warningAsError = true)
lake env lean AxiomCheck.lean   # audit all 186 declarations: strictly [propext, Classical.choice, Quot.sound]
```

---

## Module Overview (`26` Modules · `186` Audited Declarations)

| Module | Theorems | Research Layer / Problems | Core Verified Content |
|---|---:|---|---|
| [`WeakFormWellPosed.lean`](EegOpenProblems/WeakFormWellPosed.lean) | 1 | L0–L1 (`lsub-patch`, `thin-compartments`, `interface-sources`) | Abstract coercive Lax–Milgram existence & uniqueness |
| [`ForwardDerivatives.lean`](EegOpenProblems/ForwardDerivatives.lean) | 1 | L1 (`fem-derivatives`) | Fréchet derivative of the transfer-matrix leadfield |
| [`AdjointSensitivity.lean`](EegOpenProblems/AdjointSensitivity.lean) | 4 | L1 (`fem-derivatives`, `calibration-uncertainty`) | Helmholtz reciprocity, resolvent identity, discrete EEG adjoint & degree-`-1` Euler homogeneity |
| [`MegBiotSavart.lean`](EegOpenProblems/MegBiotSavart.lean) | 5 | L0–L1 (`opm-orientation`, `fem-derivatives`) | MEG transfer reciprocity, degree-`0` global scale invariance, discrete MEG adjoint, Euler zero-homogeneity & Sarvas radial silence |
| [`AmgGershgorin.lean`](EegOpenProblems/AmgGershgorin.lean) | 3 | L1 (GPU AMGX `l1`-Jacobi smoother) | Symmetric Schur-test spectral upper bound `λ_max ≤ 1` for `ℓ₁`-Jacobi smoothing |
| [`TwoGridAmg.lean`](EegOpenProblems/TwoGridAmg.lean) | 4 | L1 (GPU AMGX two-grid convergence) | Galerkin coarse projection idempotency & `K`-symmetry, Pythagorean `K`-energy orthogonality, coarse-correction energy non-increase, and geometric `k`-cycle energy contraction |
| [`PodGalerkinRom.lean`](EegOpenProblems/PodGalerkinRom.lean) | 6 | L1–L2 (`calibration-uncertainty`, `tes-robust`) | Affine stiffness projection, Galerkin orthogonality, energy Pythagoras, Céa optimality, computable a-posteriori residual bound & exact span reproduction |
| [`EmpiricalCriteria.lean`](EegOpenProblems/EmpiricalCriteria.lean) | 1 | L1–L2 (`opm-orientation`, `transfer-test`) | Transfer-matrix Lipschitz residual bound + empirical predicate definitions |
| [`NuisanceInformation.lean`](EegOpenProblems/NuisanceInformation.lean) | 10 | L2 (`skull-bound`, `opm-orientation`, `model-error-bae`) | Schur-complement efficient Fisher info, scalar CRB, monotonicity, exact superadditivity excess formula, strictness iff, and finite-sum superadditivity |
| [`GaussianCrlb.lean`](EegOpenProblems/GaussianCrlb.lean) | 4 | L2 (`skull-bound`, `opm-orientation`) | Linear-Gaussian Slepian–Bangs Fisher PSD, multimodal block-additive Fisher info, exact finite-sample Gauss–Markov / Cramér–Rao Loewner lower bound & joint EMEG CRLB tightening bridge |
| [`OptimalDesign.lean`](EegOpenProblems/OptimalDesign.lean) | 10 | L2 (`skull-bound`, `opm-orientation`) | Weighted Fisher PSD & triaxial Loewner dominance, cardinality-`k` box top-`k` LMO bound, Schur concavity & dual linear bound, global Frank–Wolfe duality certificate for discrete `k`-site OPM placement, matrix `log det` concavity, Kiefer–Wolfowitz D-optimal equivalence bound, and Carathéodory `p(p+1)/2` support bounds |
| [`MixedRank.lean`](EegOpenProblems/MixedRank.lean) | 11 | L3 (`mixed-rank-unbiased`) | Complete if-and-only-if theory of mixed-rank dipole scan unbiasedness (DOF-normalized & additive) + strict bias counterexamples for raw RV and naive `score / rank` |
| [`DipoleScan.lean`](EegOpenProblems/DipoleScan.lean) | 5 | L3 (`multi-source`) | Single-dipole scan least-squares residual & sLORETA score equivalence + two-source ghost counterexample |
| [`InverseIdentifiability.lean`](EegOpenProblems/InverseIdentifiability.lean) | 4 | L3 (`depth-bias`, `extended-source-uncertainty`) | Silent source existence, observational indistinguishability, and `2k`-spark sparse uniqueness |
| [`Regularisation.lean`](EegOpenProblems/Regularisation.lean) | 2 | L3 (`hierarchical-priors`) | Positive-definiteness of Tikhonov normal matrix & unique solvability for `λ > 0` |
| [`SubspaceKalman.lean`](EegOpenProblems/SubspaceKalman.lean) | 16 | L3 (`kalman-scaling`, `depth-bias`) | Exact invariant-subspace SKF predict/update/invSqrt/standardization, BDF2 velocity noise & cross-cov, `3×3` Block-sLORETA zero-bias & scale-invariance, exact RTS smoother (`gain`, `mean`, `cov`), plus Stationary OU & Matérn-3/2 Lyapunov prior invariance |
| [`ConformalLocalization.lean`](EegOpenProblems/ConformalLocalization.lean) | 3 | L3 (`calibration-uncertainty`, `bioem.uq`) | Finite-sample distribution-free split-conformal coverage lower bound `≥ 1 - α` & injective equality |
| [`RobustStimulation.lean`](EegOpenProblems/RobustStimulation.lean) | 2 | L4 (`tes-robust`, `tes-solvers`) | Convexity of tES current constraints & convexity of worst-case robust misfit |
| [`FactoredSubspacePrior.lean`](EegOpenProblems/FactoredSubspacePrior.lean) | 7 | L3 (`kalman-scaling`, `anatomical-priors`, `opm-skf-drift`) | Factored spatial priors `P_0 = B Bᵀ`, Gavish–Donoho truncated-SVD projectors, unbounded RW/CR variance growth vs stationary OU invariance & exact Zeffiro `kf_sL_update.m:18` omitted-`sqrt` defect |
| [`AnisotropicTensorFem.lean`](EegOpenProblems/AnisotropicTensorFem.lean) | 9 | L0–L2 (`dti-white-matter-anisotropy`, `skull-anisotropy`) | Full `3×3` SPD tensor FEM symmetry, PSD, uniform ellipticity coercivity & AMG spectral equivalence, Helmholtz reciprocity, affine POD–Galerkin Céa optimality & degree-`-1` tensor Euler scaling |
| [`DeltaEllipsoid.lean`](EegOpenProblems/DeltaEllipsoid.lean) | 11 | L3 (`calibration-uncertainty`, `bioem.uq`) | Variable-projection orthogonality & Loewner Fisher monotonicity, rank-1 delta covariance SPD & Loewner inflation, exact Sherman–Morrison inverse, Mahalanobis monotonicity & geometric ellipsoid containment `E_plug ⊆ E_δ` |
| [`CompleteElectrodeModel.lean`](EegOpenProblems/CompleteElectrodeModel.lean) | 10 | L1–L4 (`cem-robin-fem`, `tes-impedance-uncertainty`) | Coupled CEM symmetry, Robin energy identity, PSD & pinned coercivity, Somersalo shunting monotonicity, Helmholtz reciprocity, discrete impedance adjoint & generalized CEM Euler conservation |
| [`TemporalInterference.lean`](EegOpenProblems/TemporalInterference.lean) | 6 | L4 (`tes-ti`, `cem-robin-fem`) | Directional TI envelope non-negativity, homogeneity, subadditivity, equal-amplitude tightness, non-negative-quadrant concavity & parallel-RC admittance magnitude bound |
| [`CutFemWellPosed.lean`](EegOpenProblems/CutFemWellPosed.lean) | 10 | L1–L3 (`cutfem-ghost-penalty`, `continuous-dipole-sens`) | Unfitted sliver conditioning blowup, ghost-penalty uniform coercivity/conditioning, SPD stiffness, Strang's First Lemma & Céa corollary, exact transfer-matrix dipole derivative |
| [`HierarchicalBayes.lean`](EegOpenProblems/HierarchicalBayes.lean) | 22 | L3 (`hierarchical-priors`, `ramus`, `champagne-sbl`) | Woodbury IAS duality & monotonic Gibbs descent (Gamma & Inv-Gamma), SHAL1R unit variance, RAMUS bias-variance identity, active-set Loewner pruning bounds, depth-weighted scale & Champagne SBL global min |
| [`GeneratedKernels.lean`](EegOpenProblems/GeneratedKernels.lean) | 19 | L0–L4 (`bioem-spec` 4-target compiler) | Auto-generated single-AST proofs byte-locked to Rust (`generated_kernels.rs`), Python (`generated_laws.py`), and LaTeX (`thesis/generated_equations.tex`): consistent P1 CEM triangle mass SPD/conservation, anisotropic LSUB transition charge neutrality & reciprocity, MEG Gauss–curl face antisymmetry & degree-`0` homogeneity, capacitive RC compliance, EEG `S/m ↔ S/mm` dimensional invariance, Owen/Jansen Sobol shift invariance & evoked variance reduction |

---

## Item-to-Lean Correspondence (Core Index; All `186 / 186` Declarations Audited in `AxiomCheck.lean`)

### Paper A — Forward Physics, GPU Adjoints, Two-Grid AMG & POD-Galerkin Model Reduction (`25` Theorems)

| Manuscript / Monograph Item | Lean Declaration (`EegOpenProblems.*`) | Source Anchor |
|---|---|---|
| Weak-form elliptic PDE well-posedness (Lax–Milgram) | `WeakForm.weak_form_exists_unique` | [`WeakFormWellPosed.lean:22`](EegOpenProblems/WeakFormWellPosed.lean#L22) |
| Leadfield transfer Fréchet differentiability | `ForwardDerivatives.leadfield_hasFDerivAt` | [`ForwardDerivatives.lean:26`](EegOpenProblems/ForwardDerivatives.lean#L26) |
| Transfer-matrix Lipschitz residual bound | `Empirical.transfer_residual_le` | [`EmpiricalCriteria.lean:30`](EegOpenProblems/EmpiricalCriteria.lean#L30) |
| EEG/tES Helmholtz reciprocity (`Kᵀ = K ⇒ Tᵀ b = u`) | `AdjointSensitivity.helmholtz_reciprocity` | [`AdjointSensitivity.lean:34`](EegOpenProblems/AdjointSensitivity.lean#L34) |
| Discrete resolvent perturbation identity | `AdjointSensitivity.inverse_perturbation_identity` | [`AdjointSensitivity.lean:42`](EegOpenProblems/AdjointSensitivity.lean#L42) |
| Zero-setup discrete EEG adjoint `∂T_E / ∂ln σ_k` | `AdjointSensitivity.discrete_adjoint_transfer_sens` | [`AdjointSensitivity.lean:50`](EegOpenProblems/AdjointSensitivity.lean#L50) |
| EEG degree-`(-1)` Euler homogeneity falsifier (`∑_k ∂T_E/∂ln σ_k = -T_E`) | `AdjointSensitivity.euler_scaling_transfer_identity` | [`AdjointSensitivity.lean:60`](EegOpenProblems/AdjointSensitivity.lean#L60) |
| MEG Biot–Savart secondary transfer reciprocity | `MegBiotSavart.meg_transfer_reciprocity` | [`MegBiotSavart.lean:36`](EegOpenProblems/MegBiotSavart.lean#L36) |
| MEG degree-`0` global conductivity scale invariance | `MegBiotSavart.meg_global_scale_invariance` | [`MegBiotSavart.lean:45`](EegOpenProblems/MegBiotSavart.lean#L45) |
| Zero-setup discrete MEG adjoint `∂T_M / ∂ln σ_k` | `MegBiotSavart.meg_discrete_adjoint_perturbation` | [`MegBiotSavart.lean:56`](EegOpenProblems/MegBiotSavart.lean#L56) |
| MEG degree-`0` Euler homogeneity falsifier (`∑_k ∂T_M/∂ln σ_k = 0`) | `MegBiotSavart.meg_euler_zero_homogeneity` | [`MegBiotSavart.lean:68`](EegOpenProblems/MegBiotSavart.lean#L68) |
| Sarvas (1987) radial-dipole primary magnetic silence | `MegBiotSavart.sarvas_radial_dipole_silent` | [`MegBiotSavart.lean:88`](EegOpenProblems/MegBiotSavart.lean#L88) |
| `ℓ₁`-Jacobi quadratic form domination (`|xᵀ A x| ≤ xᵀ D_{ℓ₁} x`) | `AmgGershgorin.l1_jacobi_abs_qf_le` | [`AmgGershgorin.lean:33`](EegOpenProblems/AmgGershgorin.lean#L33) |
| `ℓ₁`-Jacobi upper spectral bound | `AmgGershgorin.l1_jacobi_upper_bound` | [`AmgGershgorin.lean:80`](EegOpenProblems/AmgGershgorin.lean#L80) |
| `ℓ₁`-Jacobi AMG smoother eigenvalue bound `λ ≤ 1` | `AmgGershgorin.l1_jacobi_eigenvalue_le_one` | [`AmgGershgorin.lean:86`](EegOpenProblems/AmgGershgorin.lean#L86) |
| Galerkin coarse projection idempotency & `K`-symmetry | `TwoGridAmg.galerkin_coarse_proj_idempotent` | [`TwoGridAmg.lean:33`](EegOpenProblems/TwoGridAmg.lean#L33) |
| Coarse-grid error `K`-orthogonality & Pythagorean energy split | `TwoGridAmg.galerkin_coarse_error_k_orthogonal` | [`TwoGridAmg.lean:53`](EegOpenProblems/TwoGridAmg.lean#L53) |
| Coarse-grid correction never increases `K`-energy | `TwoGridAmg.galerkin_coarse_energy_nonincreasing` | [`TwoGridAmg.lean:105`](EegOpenProblems/TwoGridAmg.lean#L105) |
| Two-grid AMG geometric `k`-cycle energy contraction `(ρ²)^k` | `TwoGridAmg.two_grid_energy_contraction` | [`TwoGridAmg.lean:133`](EegOpenProblems/TwoGridAmg.lean#L133) |
| Affine stiffness projection `Vᵀ (∑ σ_k K^(k)) V = ∑ σ_k K_r^(k)` | `PodGalerkinRom.pod_affine_stiffness_proj` | [`PodGalerkinRom.lean:40`](EegOpenProblems/PodGalerkinRom.lean#L40) |
| POD-Galerkin orthogonality in energy inner product | `PodGalerkinRom.pod_galerkin_orthogonality` | [`PodGalerkinRom.lean:47`](EegOpenProblems/PodGalerkinRom.lean#L47) |
| POD energy Pythagoras identity | `PodGalerkinRom.pod_energy_pythagoras` | [`PodGalerkinRom.lean:66`](EegOpenProblems/PodGalerkinRom.lean#L66) |
| POD-Galerkin Céa energy optimality | `PodGalerkinRom.pod_cea_optimality` | [`PodGalerkinRom.lean:93`](EegOpenProblems/PodGalerkinRom.lean#L93) |
| Computable a-posteriori POD-ROM energy residual bound | `PodGalerkinRom.pod_aposteriori_energy_bound` | [`PodGalerkinRom.lean:104`](EegOpenProblems/PodGalerkinRom.lean#L104) |
| Exact POD reproduction inside training span | `PodGalerkinRom.pod_exact_reproduction_in_span` | [`PodGalerkinRom.lean:134`](EegOpenProblems/PodGalerkinRom.lean#L134) |

### Information Geometry, Gaussian CRLB, Mixed-Rank Scans, Subspace SKF/RTS, Conformal UQ & Robust tES (`50` Theorems)

| Manuscript / Monograph Item | Lean Declaration (`EegOpenProblems.*`) | Source Anchor |
|---|---|---|
| Nuisance parameters never increase efficient Fisher information | `Nuisance.efficientInfo_le` | [`NuisanceInformation.lean:37`](EegOpenProblems/NuisanceInformation.lean#L37) |
| Scalar-nuisance Cramér–Rao bound inflation | `Nuisance.crb_scalar_nuisance` | [`NuisanceInformation.lean:45`](EegOpenProblems/NuisanceInformation.lean#L45) |
| Quadratic-form efficient Fisher upper bound | `Nuisance.qf_efficientInfo_le` | [`NuisanceInformation.lean:56`](EegOpenProblems/NuisanceInformation.lean#L56) |
| Modality-addition monotonicity of efficient information | `Nuisance.efficientInfo_mono_add` | [`NuisanceInformation.lean:80`](EegOpenProblems/NuisanceInformation.lean#L80) |
| Exact Schur-complement superadditivity excess formula | `Nuisance.efficientInfo_superadditive_excess_eq` | [`NuisanceInformation.lean:102`](EegOpenProblems/NuisanceInformation.lean#L102) |
| Quadratic-form Schur superadditivity (`I_eff(A+B) ≥ I_eff(A) + I_eff(B)`) | `Nuisance.efficientInfo_superadditive_qf` | [`NuisanceInformation.lean:131`](EegOpenProblems/NuisanceInformation.lean#L131) |
| Exact necessary & sufficient condition for strict multimodal superadditivity | `Nuisance.efficientInfo_superadditive_strict_iff` | [`NuisanceInformation.lean:150`](EegOpenProblems/NuisanceInformation.lean#L150) |
| Matrix Loewner-order Schur superadditivity (EEG + OPM-MEG) | `Nuisance.efficientInfo_superadditive` | [`NuisanceInformation.lean:232`](EegOpenProblems/NuisanceInformation.lean#L232) |
| Multi-source / finite-sum Schur superadditivity | `Nuisance.efficientInfo_finset_sum_superadditive` | [`NuisanceInformation.lean:263`](EegOpenProblems/NuisanceInformation.lean#L263) |
| Linear-Gaussian Fisher information matrix PSD (`vᵀ F v = ‖C J v‖² ≥ 0`) | `GaussianCrlb.linear_gaussian_fisher_psd` | [`GaussianCrlb.lean:31`](EegOpenProblems/GaussianCrlb.lean#L31) |
| Independent multimodal stacked Fisher additivity (`F_1 + F_2`) | `GaussianCrlb.linear_gaussian_joint_fisher_additive` | [`GaussianCrlb.lean:47`](EegOpenProblems/GaussianCrlb.lean#L47) |
| Exact finite-sample Gauss–Markov / Cramér–Rao Loewner lower bound | `GaussianCrlb.gauss_markov_crlb_loewner` | [`GaussianCrlb.lean:64`](EegOpenProblems/GaussianCrlb.lean#L64) |
| Joint simultaneous EMEG Cramér–Rao variance tightening bridge | `GaussianCrlb.crlb_joint_emeg_scalar_tighter` | [`GaussianCrlb.lean:128`](EegOpenProblems/GaussianCrlb.lean#L128) |
| Nested-range residual variance monotonicity | `MixedRank.rv_le_of_range_le` | [`MixedRank.lean:55`](EegOpenProblems/MixedRank.lean#L55) |
| Exact pre-whitened expected residual variance | `MixedRank.integral_rv_prewhitened` | [`MixedRank.lean:399`](EegOpenProblems/MixedRank.lean#L399) |
| Equal-rank dipole scan unbiasedness (Theorem 5, equal rank) | `MixedRank.equal_rank_unbiased` | [`MixedRank.lean:445`](EegOpenProblems/MixedRank.lean#L445) |
| Scale-free DOF-normalized mixed-rank unbiasedness (Theorem 5 `if`) | `MixedRank.mixed_rank_dof_unbiased` | [`MixedRank.lean:465`](EegOpenProblems/MixedRank.lean#L465) |
| Additive rank-penalized mixed-rank unbiasedness | `MixedRank.mixed_rank_additive_unbiased` | [`MixedRank.lean:496`](EegOpenProblems/MixedRank.lean#L496) |
| Necessity of exact unbiasedness for all `1 ≤ r ≤ 3 < m` (`only if`) | `MixedRank.mixed_rank_only_if` | [`MixedRank.lean:520`](EegOpenProblems/MixedRank.lean#L520) |
| Strict bias counterexample for raw residual variance across ranks | `MixedRank.raw_rv_strictly_biased_across_ranks` | [`MixedRank.lean:843`](EegOpenProblems/MixedRank.lean#L843) |
| Strict bias counterexample for naive `score / rank` | `MixedRank.naive_score_div_rank_biased` | [`MixedRank.lean:871`](EegOpenProblems/MixedRank.lean#L871) |
| Single-dipole scan least-squares optimality | `DipoleScan.scan_residual_isLeast` | [`DipoleScan.lean:54`](EegOpenProblems/DipoleScan.lean#L54) |
| Fixed-orientation dipole scan ↔ sLORETA score equivalence | `DipoleScan.score_le_iff` | [`DipoleScan.lean:77`](EegOpenProblems/DipoleScan.lean#L77) |
| Two-source ghost localization counterexample | `DipoleScan.two_source_ghost` | [`DipoleScan.lean:86`](EegOpenProblems/DipoleScan.lean#L86) |
| Non-trivial silent source existence (`m < n`) | `Identifiability.exists_silent_source` | [`InverseIdentifiability.lean:25`](EegOpenProblems/InverseIdentifiability.lean#L25) |
| Observational indistinguishability under silent perturbation | `Identifiability.indistinguishable` | [`InverseIdentifiability.lean:33`](EegOpenProblems/InverseIdentifiability.lean#L33) |
| Sparse `k`-dipole uniqueness under `2k`-column spark condition | `Identifiability.sparse_unique` | [`InverseIdentifiability.lean:54`](EegOpenProblems/InverseIdentifiability.lean#L54) |
| Positive-definiteness of Tikhonov normal matrix (`λ > 0`) | `Regularisation.normal_matrix_posDef` | [`Regularisation.lean:20`](EegOpenProblems/Regularisation.lean#L20) |
| Existence & uniqueness of Tikhonov inverse solution | `Regularisation.tikhonov_unique` | [`Regularisation.lean:27`](EegOpenProblems/Regularisation.lean#L27) |
| Invariant-subspace preservation under Kalman prediction | `SubspaceKalman.subspaceCov_predict` | [`SubspaceKalman.lean:49`](EegOpenProblems/SubspaceKalman.lean#L49) |
| Exact leadfield-transpose contraction `P Lᵀ = Q M R_L` | `SubspaceKalman.subspaceCov_mul_leadfield_transpose` | [`SubspaceKalman.lean:60`](EegOpenProblems/SubspaceKalman.lean#L60) |
| Invariant-subspace preservation under Kalman measurement update | `SubspaceKalman.subspaceCov_update` | [`SubspaceKalman.lean:77`](EegOpenProblems/SubspaceKalman.lean#L77) |
| Exact subspace inverse square root `P^{-1/2}` identity | `SubspaceKalman.subspaceCov_invSqrt_sq` | [`SubspaceKalman.lean:103`](EegOpenProblems/SubspaceKalman.lean#L103) |
| Exact subspace SKF standardization operator equivalence | `SubspaceKalman.subspaceCov_std_operator` | [`SubspaceKalman.lean:149`](EegOpenProblems/SubspaceKalman.lean#L149) |
| BDF2 finite-difference velocity noise variance & cross-covariance | `SubspaceKalman.bdf2_noise_variance_and_cross_cov` | [`SubspaceKalman.lean:196`](EegOpenProblems/SubspaceKalman.lean#L196) |
| `3×3` dipole-block Gram matrix factorization in `r`-dim subspace | `SubspaceKalman.subspace_block_gram_eq` | [`SubspaceKalman.lean:204`](EegOpenProblems/SubspaceKalman.lean#L204) |
| Exact `0.00 mm` single-dipole zero-bias of `3×3` Block-sLORETA-SKF | `SubspaceKalman.subspace_block_sloreta_zero_bias` | [`SubspaceKalman.lean:213`](EegOpenProblems/SubspaceKalman.lean#L213) |
| Exact depth-attenuation scale invariance of `3×3` Block-sLORETA-SKF | `SubspaceKalman.subspace_block_sloreta_scale_invariant` | [`SubspaceKalman.lean:250`](EegOpenProblems/SubspaceKalman.lean#L250) |
| Exact RTS backward smoother gain factorization `J_t` in `r`-dim subspace | `SubspaceKalman.subspace_rts_gain_eq` | [`SubspaceKalman.lean:307`](EegOpenProblems/SubspaceKalman.lean#L307) |
| Exact RTS smoothed posterior mean invariance `x_{t\|T} ∈ range(Q)` | `SubspaceKalman.subspace_rts_mean_in_subspace` | [`SubspaceKalman.lean:327`](EegOpenProblems/SubspaceKalman.lean#L327) |
| Exact RTS smoothed covariance invariance `P_{t\|T} = subspaceCov(Q, c, M_{t\|T})` | `SubspaceKalman.subspace_rts_cov_in_subspace` | [`SubspaceKalman.lean:351`](EegOpenProblems/SubspaceKalman.lean#L351) |
| Stationary OU (`q = (1 - a²) θ₀`) exact constant-prior invariance | `SubspaceKalman.stationary_ou_prior_invariant` | [`SubspaceKalman.lean:380`](EegOpenProblems/SubspaceKalman.lean#L380) |
| Stationary OU backward RTS orthogonal-complement invariance (`c_s ≡ θ₀`) | `SubspaceKalman.stationary_ou_rts_complement_invariant` | [`SubspaceKalman.lean:395`](EegOpenProblems/SubspaceKalman.lean#L395) |
| Stationary OU RTS estimate covariance gap (`θ₀ I - P_{t\|T} = Q (θ₀ I - M_{t\|T}) Qᵀ`) | `SubspaceKalman.stationary_ou_rts_cov_gap` | [`SubspaceKalman.lean:409`](EegOpenProblems/SubspaceKalman.lean#L409) |
| Continuous-time Matérn-3/2 `C¹` exact Lyapunov stationarity & strict SPD (`∀ u > 0`) | `SubspaceKalman.matern32_stationary_lyapunov_pos` | [`SubspaceKalman.lean:427`](EegOpenProblems/SubspaceKalman.lean#L427) |
| Finite-sample conformal quantile rank lower bound | `ConformalLocalization.conformal_count_ge` | [`ConformalLocalization.lean:31`](EegOpenProblems/ConformalLocalization.lean#L31) |
| Distribution-free split-conformal coverage guarantee `≥ 1 - α` | `ConformalLocalization.conformal_coverage_ge` | [`ConformalLocalization.lean:53`](EegOpenProblems/ConformalLocalization.lean#L53) |
| Exact conformal rank equality under injective scores | `ConformalLocalization.conformal_count_eq_of_injective` | [`ConformalLocalization.lean:66`](EegOpenProblems/ConformalLocalization.lean#L66) |
| Convexity of tES feasible electrode current set | `RobustStimulation.feasible_convex` | [`RobustStimulation.lean:28`](EegOpenProblems/RobustStimulation.lean#L28) |
| Convexity of worst-case robust tES misfit objective | `RobustStimulation.worstCase_convex` | [`RobustStimulation.lean:52`](EegOpenProblems/RobustStimulation.lean#L52) |

### Extended Moat Verification — Factored Priors, Anisotropic SPD Tensor FEM & Delta-Calibrated Confidence Ellipsoids (`22` Theorems)

| Result / Moat | Lean Declaration (`EegOpenProblems.*`) | Source Anchor |
|---|---|---|
| Factored prior `P_0 = B Bᵀ` innovation & cross-covariance factorization | `FactoredSubspacePrior.factored_prior_innovation_eq` | [`FactoredSubspacePrior.lean:52`](EegOpenProblems/FactoredSubspacePrior.lean#L52) |
| Exact subspace Kalman covariance update under factored prior `B Bᵀ` | `FactoredSubspacePrior.factored_subspace_cov_update` | [`FactoredSubspacePrior.lean:67`](EegOpenProblems/FactoredSubspacePrior.lean#L67) |
| Filtered innovation mean invariance in `range(B Q)` | `FactoredSubspacePrior.factored_subspace_mean_in_range` | [`FactoredSubspacePrior.lean:97`](EegOpenProblems/FactoredSubspacePrior.lean#L97) |
| Truncated-SVD / Gavish–Donoho projector symmetry, idempotence & orthogonality | `FactoredSubspacePrior.truncated_svd_projection_idempotent` | [`FactoredSubspacePrior.lean:119`](EegOpenProblems/FactoredSubspacePrior.lean#L119) |
| Unbounded random-walk / CR-SKF variance growth (`P_k = P_0 + k Q`) | `FactoredSubspacePrior.random_walk_cov_unbounded_growth` | [`FactoredSubspacePrior.lean:149`](EegOpenProblems/FactoredSubspacePrior.lean#L149) |
| Iterated stationary OU prior invariance (`∀ k, P_k = P_0`) | `FactoredSubspacePrior.stationary_ou_cov_iterated_invariant` | [`FactoredSubspacePrior.lean:177`](EegOpenProblems/FactoredSubspacePrior.lean#L177) |
| Zeffiro `kf_sL_update.m:18` omitted-`sqrt` standardization defect iff `d ≠ 1` | `FactoredSubspacePrior.zeffiro_sloreta_sqrt_vs_omitted_sqrt` | [`FactoredSubspacePrior.lean:191`](EegOpenProblems/FactoredSubspacePrior.lean#L191) |
| Anisotropic `3×3` tensor FEM global stiffness symmetry | `AnisotropicTensorFem.aniso_stiffness_symm` | [`AnisotropicTensorFem.lean:77`](EegOpenProblems/AnisotropicTensorFem.lean#L77) |
| Anisotropic `3×3` tensor FEM positive semidefiniteness | `AnisotropicTensorFem.aniso_stiffness_posSemidef` | [`AnisotropicTensorFem.lean:89`](EegOpenProblems/AnisotropicTensorFem.lean#L89) |
| Uniform lower ellipticity coercivity lift (anisotropic discrete Lax–Milgram) | `AnisotropicTensorFem.aniso_stiffness_coercive_of_uniform_lower` | [`AnisotropicTensorFem.lean:100`](EegOpenProblems/AnisotropicTensorFem.lean#L100) |
| Uniform upper ellipticity spectral equivalence bound for AMG | `AnisotropicTensorFem.aniso_stiffness_upper_bound` | [`AnisotropicTensorFem.lean:121`](EegOpenProblems/AnisotropicTensorFem.lean#L121) |
| Anisotropic EEG Helmholtz reciprocity | `AnisotropicTensorFem.aniso_helmholtz_reciprocity` | [`AnisotropicTensorFem.lean:135`](EegOpenProblems/AnisotropicTensorFem.lean#L135) |
| Parametric anisotropic affine POD–Galerkin offline-online decomposition | `AnisotropicTensorFem.aniso_affine_pod_projection` | [`AnisotropicTensorFem.lean:146`](EegOpenProblems/AnisotropicTensorFem.lean#L146) |
| Anisotropic POD–Galerkin Céa energy-norm optimality | `AnisotropicTensorFem.aniso_pod_cea_optimality` | [`AnisotropicTensorFem.lean:166`](EegOpenProblems/AnisotropicTensorFem.lean#L166) |
| Full `3×3` tensor field degree-`(-1)` Euler scaling homogeneity | `AnisotropicTensorFem.aniso_euler_scaling_homogeneity` | [`AnisotropicTensorFem.lean:198`](EegOpenProblems/AnisotropicTensorFem.lean#L198) |
| Variable-projection moment orthogonality & Gram identity (`bioem.uq`) | `DeltaEllipsoid.varproj_orthogonal_complement` | [`DeltaEllipsoid.lean:78`](EegOpenProblems/DeltaEllipsoid.lean#L78) |
| Variable-projection Fisher information Loewner monotonicity | `DeltaEllipsoid.varproj_info_le_known_moment` | [`DeltaEllipsoid.lean:108`](EegOpenProblems/DeltaEllipsoid.lean#L108) |
| Rank-1 delta-inflated covariance strict positive definiteness | `DeltaEllipsoid.delta_cov_posDef_of_posDef` | [`DeltaEllipsoid.lean:131`](EegOpenProblems/DeltaEllipsoid.lean#L131) |
| Delta covariance Loewner dominance & strict directional inflation | `DeltaEllipsoid.delta_cov_loewner_ge_plugin` | [`DeltaEllipsoid.lean:142`](EegOpenProblems/DeltaEllipsoid.lean#L142) |
| Exact Sherman–Morrison inverse of calibrated delta covariance | `DeltaEllipsoid.delta_sherman_morrison_inv` | [`DeltaEllipsoid.lean:160`](EegOpenProblems/DeltaEllipsoid.lean#L160) |
| Calibrated Mahalanobis distance monotonicity (`d_δ²(x) ≤ d_plug²(x)`) | `DeltaEllipsoid.delta_mahalanobis_le_plugin` | [`DeltaEllipsoid.lean:248`](EegOpenProblems/DeltaEllipsoid.lean#L248) |
| Geometric confidence ellipsoid containment (`E_plug ⊆ E_δ`) | `DeltaEllipsoid.plugin_ellipsoid_subset_delta` | [`DeltaEllipsoid.lean:262`](EegOpenProblems/DeltaEllipsoid.lean#L262) |

---

## Formalization Notes

Transparent documentation of modeling boundaries between informal continuum PDEs/statistics and the formal Lean 4 statements (following `google-deepmind/formal-papers` conventions):

1. **Finite-Dimensional Discrete Operators vs Continuum Sobolev Spaces:** `AdjointSensitivity.lean`, `MegBiotSavart.lean`, `PodGalerkinRom.lean`, `AmgGershgorin.lean`, and `SubspaceKalman.lean` formalize the exact discretized finite-element / linear-algebraic operator identities (`K(σ) u = b`, Biot–Savart secondary transfer `T_M`, POD Galerkin projection `Vᵀ K V`, and `n`-DOF Kalman/RTS recursions) directly matching our pure-Rust GPU/CPU solvers (`duneuro-amgx`, `subspace-skf`). `WeakFormWellPosed.lean` proves abstract Hilbert-space Lax–Milgram well-posedness without constructing a specific tetrahedral `H¹(Ω)` Sobolev triangulation (a natural future bridge to `PaperLib/NumericalAnalysis/FiniteElement/SimplicialSobolevEstimate.lean`).
2. **Sarvas Radial Silence (`MegBiotSavart.lean`):** `sarvas_radial_dipole_silent` formalizes the exact primary Biot–Savart vanishing `⟨p × (x_c - r_0), x_c⟩ = 0` for any radial dipole `p = α r_0` and radial magnetometer `v ∥ x_c`, together with global conductivity scale invariance (`meg_global_scale_invariance`) and degree-`0` Euler homogeneity (`meg_euler_zero_homogeneity`). The full spherical-harmonic volume-current cancellation is independently verified numerically to `< 1e-14` against `LFPykit` in `gatekeep_rust_meg_vs_duneuro.json`.
3. **Non-Stationary Velocity RTS Standardization Boundary (`SubspaceKalman.lean`):** `subspace_rts_gain_eq`, `subspace_rts_mean_in_subspace`, and `subspace_rts_cov_in_subspace` prove exact algebraic invariance of the RTS smoother mean and posterior covariance in the `r`-dimensional leadfield subspace for any positive prior/process scalars. As documented empirically in the monograph (§3.1), when standardizing non-stationary constant-velocity (`BDF2-CR`) RTS trajectories over long horizons, the unconditional prior variance `P_xx(t)` grows as `O(t³)`, diluting `P_{t|T}` inside `P_prior(t) - P_{t|T}`; stationary damped AR(1)/OU priors or one-step innovation standardization avoid this dilution.
4. **Zero Megatheorems / Zero Custom Axioms:** Unlike large-scale AI formalizations that rely on unproved `@[megatheorem]` axioms, every declaration listed in [`AxiomCheck.lean`](AxiomCheck.lean) is proved completely from Mathlib and depends exclusively on `propext`, `Classical.choice`, and `Quot.sound`.
