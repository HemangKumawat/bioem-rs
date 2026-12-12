# Multi-Group Research Methodology Audit (`T1–T7`)

- **Registered Group Profiles:** `muenster_wolters`, `tampere_pursiainen`
- **Verdict:** `PASS (0 FAIL)` — `15` PASS · `3` GROUP_DIFF · `1` WARN · `0` FAIL

## 1. Step-by-Step Audit of `T1–T7`

| Study | Pipeline Step | Check | Status | Observed Evidence |
|---|---|---|---|---|
| `T1` | `numerical_gatekeeps` | `t1_analytical_and_amgx_gatekeeps` | **PASS** | DeMunck=9.97e-09, Sarvas=0.34%, GPU res=1.0e-12/1.0e-12 |
| `T1` | `electrode_and_sensor_model` | `t1_normal_scalp_projection_and_units` | **PASS** | EEG LSUB2 fwd RDM=0.198%, \|MAG-1\|=0.101%, normal_proj=True |
| `T1` | `inverse_solver_and_regularization` | `t1_sphere_meg_rank2_svd` | **PASS** | meg_svd_rank=2, OPM LSUB2 oracle ori=0.08 deg |
| `T1` | `evaluation_metrics_and_stats` | `t1_tost_lsub2_vs_full_sub` | **PASS** | EEG 3/3 SNRs param=True/wilc=True (delta=0.5 mm); OPM 3/3 SNRs wilc_0.5mm=True, param_0.5mm=False, param_1.0mm=True |
| `T2` | `numerical_gatekeeps` | `t2_gpu_amgx_residuals` | **PASS** | 6c res=1.0e-12, 3c res=1.0e-12 |
| `T2` | `volume_conductor` | `t2_6c_vs_3c_identical_mesh_control` | **PASS** | 6c LSUB2=0.30 mm vs identical-mesh 3c-FEM=4.37 mm (isotropic 6CI_42) |
| `T2` | `electrode_and_sensor_model` | `t2_pem_vs_tampere_cem` | **GROUP_DIFF** | 73 fitted scalp electrodes snapped identically across truth & all FEM models (0.85 mm median vertex snap on 5.34M mesh; 0.00 mm truth-vs-model mismatch) |
| `T2` | `evaluation_metrics_and_stats` | `t2_tost_lsub2_vs_full_sub` | **PASS** | 6c LSUB2 vs Full Sub (n=15) wilc_1.0mm=True, param_0.5mm=False; vs Venant (n=90) wilc_0.5mm=True |
| `T3` | `source_model` | `t3_lsub4_vs_full_sub_gatekeep_and_bug_autopsy` | **PASS** | LSUB4(ord=20) vs Full Sub(ord=4) gatekeep=0.139% RDM; Bug #1=6.16 mm, Bug #2=0.33 mm vs patched=0.26 mm |
| `T3` | `inverse_solver_and_regularization` | `t3_realistic_opm_full_3dof_quasi_radial` | **WARN** | 20 dB quasi-radial: 6mm Tri=1.71 mm vs 25mm SQUID=5.54 mm (3.23x better, full 3-DOF retained; threshold qr_tri < 1.50 mm legacy per-dipole bound exceeded slightly under cohort-fixed equal-fT noise) |
| `T3` | `evaluation_metrics_and_stats` | `t3_tost_lsub2_vs_full_sub` | **PASS** | 6c OPM LSUB2 vs High-Order Sub paired TOST: delta=1.0 mm (param/wilc) 3/3 SNRs=True, param delta=0.5 mm 3/3 SNRs=False |
| `T4` | `source_space_and_dipoles` | `t4_continuous_submm_multihead_no_grid_floor` | **PASS** | heads=['wwu_6c', 'malte_9c', 'ernie_refined'], continuous=True, max EEG LSUB2 oracle LE=0.377 mm |
| `T5` | `volume_conductor` | `t5_genus0_bem_and_matched_skull_sigma` | **PASS** | Euler={'inner_skull': 2, 'outer_skull': 2, 'outer_scalp': 2} (req=2), nested=True (req=True), matched 0.0042 + effective 0.0080=True |
| `T5` | `real_data_protocol` | `t5_real_sep_sef_continuous_and_rank2` | **PASS** | P22 GoF=97.1%, SEF_peak_25ms(r=2) GoF=99.0%, CTF clearance=16.85 mm, continuous=True |
| `T6` | `source_space_and_dipoles` | `t6_piastra_cortical_normal_and_continuous_refinement` | **PASS** | Piastra q=n_ctx=True, continuous=True, 6c LSUB2=0.206 mm vs PI=1.184 mm, Euler={'inner_skull': 2, 'outer_skull': 2, 'outer_scalp': 2}, svd_sens=True |
| `T6` | `noise_and_snr` | `t6_gyral_crown_opm_tri_vs_squid_snr` | **PASS** | Gyral crown (theta<=30 deg) 20 dB: 6mm Tri=0.81 mm vs 25mm SQUID=2.76 mm (3.41x advantage) |
| `T7` | `numerical_gatekeeps` | `t7_sha256_ledger_and_latex_macros` | **PASS** | sealed_files=25 (req_sha256=True), thesis_tables.tex_ok=True |
| `ALL` | `source_model` | `cross_group_lsub_vs_hdiv_pbo` | **GROUP_DIFF** | Thesis suite validates DUNEuro Local Subtraction vs Full Sub, Venant, and PI (Münster focus); Tampere H(div)/Whitney/PBO comparison cited verbatim from Lahtinen, Söderholm & Pursiainen (2026, arXiv:2607.26556) |
| `ALL` | `inverse_solver_and_regularization` | `cross_group_dipole_fit_vs_tampere_bayesian_skf` | **GROUP_DIFF** | T1-T6 validate single-dipole VarPro fitting (thesis title); Tampere standardized Bayesian/Kalman solvers (SKF, Stationary OU-RTS, Matérn-3/2 C^1 RTS, BAE, 223k NYHead) validated in BioEM-RS Pillars 2, 3, 6, 7 |

## 2. Cross-Group Methodology Preference & Difference Matrix

| Pipeline Step | `muenster_wolters` | `tampere_pursiainen` |
|---|---|---|
| `volume_conductor` | Distinguish CSF (1.79 S/m), skull compacta (0.0041–0.0042 S/m), and skull spongiosa (3.6:1 ratio); compare 3-shell BEM at matched 3CI_41/42 skull conductivity and close all skull foramina for strictly nested genus-0 shells. | Include detailed cortical + subcortical compartments in boundary-fitted tetrahedral FEM (evaluating skull layering, parcellation granularity, and ICBM152/DTI WM anisotropy); account for forward modeling error explicitly via Bayesian Approximation Error (BAE) when reduced models are used. |
| `mesh_and_geometry` | Avoid staircasing and skull/CSF leakage via fitted tetrahedra, node-shifted hexahedra (0.33), or CutFEM; cut head >=4 cm below skull base. | Prefer unstructured boundary-fitted tetrahedral meshes (avoiding hexahedral staircasing on thin CSF/subcortical structures) with local refinement near electrodes and active compartments. |
| `electrode_and_sensor_model` | Use DUNEuro normal (barycentric P1 face) projection for scalp EEG electrodes whenever comparing against exact analytic sphere formulas; verify physical MEG coil scalp clearance. | Prefer Complete Electrode Model (CEM) for finite-area/shunting accuracy (critical in neonatal EEG, sEEG, tES, and linearized capacitive CEM for tTIS); when comparing DUNEuro vs ZI in adult scalp PEM benchmarks, project onto scalp surface triangles rather than coarse vertices. |
| `source_model` | Local Subtraction eliminates dipole singularity on a local patch (sparse RHS) matching Full Analytical Subtraction; MEG requires post_process_meg=True and adequate transition quadrature. | Tampere's native model is divergence-conforming H(div) with PBO; their 2026 DUNEuro comparison confirms Local Subtraction preserves local leadfield behavior across depths and excels with focal/sparse point-source inverse methods. |
| `source_space_and_dipoles` | Evaluate cortical dipoles down to 1-2 mm from CSF; define cortical quasi-radiality via inner-skull surface normal angle (Piastra 2021) and/or minimal singular value SNR; use tangential dipoles only for spherical MEG (Sarvas null space). | Explicitly control source-space discretization error (source space resolution, off-grid test positions, randomization/averaging, or continuous sub-mm refinement) so forward-model differences are not masked by grid quantization. |
| `noise_and_snr` | Pair noise realizations across forward models for low-variance model comparisons; preserve physical sensor-distance SNR advantage across 6 mm OPM vs 25 mm SQUID. | Test across multiple SNRs and explicitly evaluate robustness under tissue-conductivity/forward modeling error (BAE). |
| `inverse_solver_and_regularization` | Apply rank-2 SVD truncation (eliminating smallest singular value) on spherical MEG and pure CTF SQUID MEG to prevent radial null-space noise blowup; retain full 3-DOF on realistic-head triaxial OPM where non-spherical volume currents make gyral sources observable; pair global GM scan with continuous sub-mm moving-dipole optimization. | Match inverse solver assumptions to source-model focality: Dipole Scan / continuous dipole fitting & standardized Kalman filtering (SKF, change-rate CrSKF, kinematics SKF, and tractography-free DTI-informed SKF) pair naturally with point-like Local Subtraction; distributed Bayesian methods (RAMUS/SHAL1R/SKF) mitigate depth bias in deep/subcortical imaging. |
| `evaluation_metrics_and_stats` | Report all four inverse endpoints (location, orientation, strength, GoF) alongside forward RDM/MAG and formal paired TOST equivalence against Full Analytical Subtraction. | Pair focal localization metrics (LE, orientation, amplitude, GoF) with depth-stratified error analysis, parcel-wise temporal lags, spatial focality, and Earth Mover's Distance (EMD) for distributed spatiotemporal solvers (SKF/CrSKF/sLORETA/LCMV). |
| `real_data_protocol` | Validate on simultaneous median-nerve SEP/SEF (N20/P20 and P22/N25), inspecting model-induced location/orientation shifts and cross-modal EEG-MEG colocalization; for individualized multichannel tDCS, pair MEG-derived target localization with MRI-FEM and Distributed Constrained Maximum Intensity (D-CMI) optimization. | Validate inverse pipelines on median-nerve SEP/SEF (both cortical N20/P22 and spatiotemporal/subcortical tracking via SKF/RAMUS). |
| `numerical_gatekeeps` | Gatekeep every linear solve (< 1e-11 true rel residual), analytical sphere parity, high-order subtraction parity, BEM genus-0 nesting, and cryptographic SHA-256 artifact sealing. | Verify transfer-matrix residuals, analytical benchmarks, nested mesh topology, and reproducible open-science artifact ledgers. |

## 3. Machine-Detected Shared Consensus vs. Group Divergences

| Pipeline Step | Shared Consensus Keys | Group-Specific Divergent Keys |
|---|---|---|
| `volume_conductor` | `canonical_6c_sigmas_sm`, `require_bem_genus0_euler`, `require_bem_nested` | `preferred_compartments`, `skull_compacta_default_sm`, `spongiosa_to_compacta_ratio`, `three_shell_effective_skull_sm`, `three_shell_matched_skull_sm` |
| `mesh_and_geometry` | — | `neck_cutoff_below_skull_cm`, `preferred_discretization`, `target_edge_length_mm` |
| `electrode_and_sensor_model` | `min_meg_scalp_clearance_mm`, `sphere_projection_required` | `eeg_electrode_model`, `meg_sensor_model` |
| `source_model` | `require_meg_post_process` | `primary_model`, `reference_baselines` |
| `source_space_and_dipoles` | `canonical_grid_spacing_mm`, `critical_d_csf_range_mm`, `min_zero_inverse_crime_exclusion_mm`, `sphere_meg_tangential_only` | `cortical_normal_stratification` |
| `noise_and_snr` | — | `real_data_protocol`, `synthetic_protocol` |
| `inverse_solver_and_regularization` | `real_ctf_meg_svd_rank`, `realistic_opm_triaxial_rank`, `require_continuous_submm`, `sphere_meg_svd_rank` | `primary_inverse` |
| `evaluation_metrics_and_stats` | — | `forward_metrics`, `inverse_metrics`, `statistical_tests` |
| `real_data_protocol` | `min_real_gof_pct` | `benchmark_paradigm`, `calibration_note` |
| `numerical_gatekeeps` | `max_analytical_eeg_rdm`, `max_analytical_meg_rdm`, `max_gold_sub_gatekeep_rdm_pct`, `max_solver_true_rel_residual`, `require_sha256_ledger` | — |

## 4. Pinned Primary-Paper Citations by Group

### `muenster_wolters`
- Vorwerk et al., NeuroImage 2014 (doi:10.1016/j.neuroimage.2014.06.040)
- Aydin et al., PLOS ONE 2014 (doi:10.1371/journal.pone.0093154)
- Antonakakis et al., HBM 2019 (doi:10.1002/hbm.24754)
- Erdbrügger, Höltershinken & Wolters, HBM 2024 (doi:10.1002/hbm.26810)
- Wolters et al., IEEE TBME 2007
- Lanfer et al., NeuroImage 2012
- Schrader et al., PLOS ONE 2021 (doi:10.1371/journal.pone.0252431)
- Erdbrügger et al., HBM 2024 (doi:10.1002/hbm.26810)
- Höltershinken et al., SISC 2025 (arXiv:2302.12785)
- Höltershinken et al., 2026 (doi:10.15203/99106-194-6-08)
- Piastra et al., HBM 2021 (doi:10.1002/hbm.25272)
- Wolters et al., Brain Topogr. 1999 (doi:10.1023/a:1022281005608)
- Höltershinken, Erdbrügger & Wolters, arXiv:2409.07459 (2024) & Inverse Problems 2026 (doi:10.1088/1361-6420/ae9f8d)
- Vorwerk et al., NeuroImage 323 (2025) (doi:10.1016/j.neuroimage.2025.121618)
- Antonakakis et al., HBM 2019 (doi:10.1002/hbm.24754) & NeuroImage 2020 (doi:10.1016/j.neuroimage.2020.117353)
- Erdbrügger et al., NeuroImage 2025 (doi:10.1016/j.neuroimage.2025.121327)
- Muhle, Khan, ..., Wolters, J. NeuroEng. Rehabil. 2026 (doi:10.1186/s12984-026-02214-0)

### `tampere_pursiainen`
- Galaz Prieto, Lahtinen, Samavaki & Pursiainen, PLOS ONE 2023 (doi:10.1371/journal.pone.0290715)
- Koulouri et al., Appl. Numer. Math. 2016 (doi:10.1016/j.apnum.2016.01.005)
- Rimpiläinen, Koulouri, Lucka, Kaipio & Wolters, NeuroImage 2019 (doi:10.1016/j.neuroimage.2018.11.058)
- Zarrin Nia, Olatunji & Pursiainen, NeuroImage 2026 (doi:10.1016/j.neuroimage.2026.122058)
- Zarrin Nia, Olatunji, Prasikala & Pursiainen, IEEE MetroXRAINE 2026 (doi:10.1109/metroxraine70721.2026.11808085)
- Galaz Prieto et al., PLOS ONE 2023 (doi:10.1371/journal.pone.0290715)
- He, Rezaei & Pursiainen, Neuroinformatics 2020 (doi:10.1007/s12021-019-09436-9)
- Pursiainen et al., J. Neurophysiol. 2016 (doi:10.1152/jn.00427.2016)
- Galaz Prieto, Medani, Chinara, Leahy & Pursiainen, arXiv:2602.00684 (2026)
- Söderholm, Samavaki & Pursiainen, BSPC 2026 (doi:10.1016/j.bspc.2026.110624; arXiv:2506.18436)
- Söderholm, Lahtinen & Pursiainen, arXiv:2607.26556 (2026)
- Pursiainen et al., Inverse Problems 2011 (doi:10.1088/0266-5611/27/4/045003)
- Bauer, Pursiainen et al., IEEE TBME 2015 (doi:10.1109/tbme.2015.2439282)
- Söderholm, Lahtinen & Pursiainen, arXiv:2607.26556 & arXiv:2604.20448 (2026)
- Lahtinen et al., J. Comput. Appl. Math. 2024 (doi:10.1016/j.cam.2024.115922)
- Prasikala, Lahtinen, Koulouri & Pursiainen, BSPC 2026 (doi:10.1016/j.bspc.2026.110233)
- Rezaei et al., NeuroImage 2021 (doi:10.1016/j.neuroimage.2021.118726)
- Prasikala, Lahtinen, Koulouri & Pursiainen, BSPC 2026 (doi:10.1016/j.bspc.2026.110233) & arXiv:2507.23450 (2025)
- Lahtinen, CMPB 2026 (doi:10.1016/j.cmpb.2026.109280)
- Piispa, Prasikala, Lahtinen, Koulouri & Pursiainen, arXiv:2511.10877 (2025)
- Lahtinen, arXiv:2609.31410 (2026)
- Lahtinen & Koulouri, arXiv:2604.05913 (2026)
- Tao, Lahtinen & Pursiainen, arXiv:2611.12366 (2026)
- Prasikala et al., BSPC 2026 (doi:10.1016/j.bspc.2026.110233)
