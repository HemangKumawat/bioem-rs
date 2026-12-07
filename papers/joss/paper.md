---
title: 'BioEM-RS: Pure-Rust GPU Local Subtraction, Vulkan Ray-Traced Geometry, and Exact Invariant-Subspace Kalman Smoothing with Lean 4 Verification'
tags:
  - Rust
  - CUDA
  - Vulkan
  - Lean 4
  - EEG
  - MEG
  - OPM-MEG
  - finite element method
  - Kalman smoothing
authors:
  - name: Hemang Kumawat
    affiliation: 1
affiliations:
  - name: Institute for Biomagnetism and Biosignalanalysis (IBB), University of Münster
    index: 1
date: 7 December 2026
bibliography: paper.bib
---

# Summary

`BioEM-RS` is a modular, pure-Rust and Lean 4 software suite for forward and inverse modeling in electroencephalography (EEG), magnetoencephalography (MEG), and optically pumped magnetometer (OPM-MEG) neuroimaging. It comprises five interoperable crates—`duneuro-amgx`, `bioem-rt`, `subspace-skf`, `bioem-cal`, and `bioem-view`—governed by a declarative TOML/JSON configuration registry (`registry/`), a 107-theorem Lean 4 formal verification library (`EegOpenProblems`), a calibrated dipole uncertainty module (`bioem.uq`), an agent-drivable CLI (`bioem`), and a 4 Hz hardware telemetry harness (`hw_telemetry.py`). The suite interoperates with existing `DUNEuro` [@schrader2021; @hoeltershinken2025] and `Zeffiro` [@he2019zeffiro; @lahtinen2024] workflows while targeting single-workstation GPU execution, low host memory usage, and verifiable numerical reproducibility.

# Statement of need

Realistic multi-compartment finite element head models with 5M to 35M tetrahedra are increasingly used to resolve thin skull compartments and cortical folding in EEG, MEG, and wearable OPM-MEG [@vorwerk2014; @boto2018; @hoeltershinken2025]. Three operational barriers remain in routine research pipelines:

1. **Forward and adjoint bottlenecks:** Computing transfer matrices, Local Subtraction dipole right-hand sides, Biot--Savart MEG post-processing, and conductivity derivatives across high-resolution meshes typically requires multi-hour CPU cluster runs or repeated finite-difference re-assemblies [@vorwerk2024; @vorwerk2025meg].
2. **Dense inverse scaling:** Standardized Kalman Filtering (SKF) and Rauch--Tung--Striebel (RTS) smoothing [@rauch1965; @lahtinen2025cr] require $\mathcal{O}(Tn^3)$ operations and $\mathcal{O}(Tn^2)$ memory in dense formulations, making full-resolution cortical smoothing ($n > 200{,}000$ DOFs) infeasible in RAM.
3. **Configuration drift and opaque provenance:** Hardcoded mesh paths, unlogged hardware spillover, and unverified algebraic simplifications complicate cross-lab reproducibility.

`BioEM-RS` addresses these needs with compact native binaries checked against C++ `duneuropy`, analytical 4-sphere and Sarvas [@sarvas1987] solutions, dense LAPACK references, and machine-checked Lean 4 proofs.

# Architecture and features

- **`duneuro-amgx`:** Assembles linear $P_1$ tetrahedral stiffness matrices, solves FP64 EEG and MEG/OPM transfer matrices via NVIDIA AMGX 2.5 PCG--AMG, implements analytical Local Subtraction (`PI`, `lsub0`--`lsub3`, `restrict=true/false`) with second-order element-local MEG multipole decoupling, computes setup-reusing matrix-free discrete adjoints ($\partial T/\partial \ln\sigma_c$) reusing the existing GPU AMG hierarchy, and constructs streaming matrix-free POD--Galerkin reduced-order models [@hesthaven2016] within `< 5 GiB` process RSS on 34.66M-tetrahedron meshes.
- **`bioem-rt`:** Uses Vulkan 1.4 hardware ray-query acceleration (`VK_KHR_ray_query`) for cortical-to-CSF boundary distance evaluation ($0.808\,\mathrm{ms}$ GPU dispatch for 5,000 cortical positions on 34.66M-tet `SimNIBS Ernie`; $0.78\,\mathrm{ms}$ for 10,000 positions on 5.34M-tet `WWU-6c`).
- **`subspace-skf`:** Implements `#![forbid(unsafe_code)]` exact invariant-subspace RW-SKF, BDF2-CR-SKF, backward RTS smoothing, stationary Ornstein--Uhlenbeck RTS, and continuous-time stationary Mat\'ern-3/2 $C^1$ RTS [@sarkka2019] with $3\times 3$ dipole-block sLORETA [@pascualmarqui2002], $\mathcal{O}(r^2)$ block-scalar parallel empirical-Bayes evidence grids, and automatic parameter-free Gavish--Donoho SNR-matched SVD subspace selection [@gavish2014optimal] (`from_leadfield_gavish_donoho`, `--sv-tol auto`) alongside fixed Eckart--Young truncation. On the 223,146-DOF New York Head [@huang2016], RTS state storage drops from $14.49\,\mathrm{TiB}$ to $5.0\,\mathrm{MiB}$.
- **`bioem-cal` & `bioem-view`:** `#![forbid(unsafe_code)]` calibration, localization-ellipsoid, mixed-rank, and convex optimal sensor-placement library (`opm_design_bounds` CLI implementing Barzilai--Borwein projected gradient ascent over $\mathcal{B}_k$ with Frank--Wolfe global upper-bound certificates and Kiefer--Wolfowitz $D$-optimal designs) plus a lightweight HTTP inspection server for OPM-EEG calibration, 3D SEP/dipole results, 4 Hz hardware telemetry plots, and sealed summary reports.
- **Declarative `registry/`:** TOML/JSON schema separating host paths, head meshes, solver configs, and 27 validated study manifests (`registry validate`).

# Verification, formal proofs, and telemetry

Core algebraic and statistical properties are formalized in Lean 4 (`v4.36.0-rc2` + Mathlib, `lean/`, 107 theorems across 21 modules, zero `sorryAx`, `formalization.yaml v0.4` compliant), covering Lax--Milgram well-posedness, anisotropic $3\times 3$ SPD conductivity tensor FEM (coercivity, AMG spectral equivalence, Helmholtz reciprocity, affine POD--Galerkin Céa optimality, and degree-$-1$ Euler scaling), EEG/MEG adjoints and Euler scaling laws, Sarvas radial silence, $\ell_1$-Jacobi and conditional two-grid AMG contraction, POD--Galerkin Céa optimality and a-posteriori residual bounds, Schur-complement nuisance Fisher superadditivity, linear-Gaussian Cram\'er--Rao bounds, variable-projection and Sherman--Morrison rank-1 delta confidence ellipsoid containment (`bioem.uq`), global convex Frank--Wolfe duality / Kiefer--Wolfowitz $D$-optimal / Carath\'eodory support bounds for triaxial OPM placement, mixed-rank dipole-scan unbiasedness, invariant-subspace SKF/RTS (including factored priors $P_0 = B B^\top$, truncated-SVD projectors, unbounded random-walk growth vs stationary OU invariance, Mat\'ern-3/2 Lyapunov stationarity, and exact characterization of the omitted-$\sqrt{\cdot}$ standardization defect), split-conformal coverage [@lei2018], and convex minimax stimulation.

Numerical validation includes 41 Rust unit tests across `subspace-skf` (11 tests asserting $<10^{-9}$ to $<10^{-12}$ parity vs dense references, exact Marchenko--Pastur Gavish--Donoho verification, and SI-scale invariance), `duneuro-amgx` (14 tests), `bioem-cal` (13 tests including exhaustive combinatorial verification over $\binom{10}{3}=120$ subsets and Carath\'eodory support bounds), and `bioem-view` (3 tests), plus 393 collected Python BioEM verification tests. Forward checks against C++ `duneuropy` and analytical 4-sphere/Sarvas solutions match to $1.90\times 10^{-8}$ (EEG `lsub2`) and $4.14\times 10^{-7}$ (MEG PI secondary; $7.22\times 10^{-6}$ total) on 5.34M-tet `WWU-6c` at $17.0\times$ and $22.8\times$ GPU transfer speedups, and population validation across six age- and sex-stratified 9-compartment `TetMesHeads` anatomies [@fontchastagner2026tetmesheads] (`24.82M` tetrahedra combined, 9 anatomies total) verifies Euler homogeneity ($\le 6.5\times 10^{-12}$), zero convex-bound violations, and `0.25%`--`0.36%` held-out POD--ROM error. Inverse and UQ pipelines are evaluated on coupled 344-channel human SEP/SEF and 86-channel wearable OPM-MEG recordings, external Zenodo 22042624 Hybrid-vs-FEM Bayesian Approximation Error [@kaipio2006] lead fields, and experimental 4D/BTi SQUID and Kernel Flux OPM physical hardware phantoms. Campaigns are wrapped by `hw_telemetry.py` (4 Hz VRAM, idle-subtracted GPU energy, RSS, and swap logging) and hashed into a SHA-256 provenance ledger.

# Acknowledgements

This work builds directly on open head models, methods, and reference implementations from the Institute for Biomagnetism and Biosignalanalysis (IBB, University of Münster; DUNEuro and Local Subtraction) and the Computing Sciences Unit at Tampere University (Zeffiro Interface and Standardized Kalman Filtering).

# References
