# BioEM-RS

Pure-Rust GPU Local Subtraction FEM, Vulkan ray-traced cortical geometry, exact invariant-subspace Kalman smoothing, delta-calibrated confidence ellipsoids, and a 107-theorem Lean 4 verification suite for EEG, MEG, and OPM-MEG bioelectromagnetism.

**Interactive Showcase:** `https://hemang.science/bioem-rs/` (built from [`docs/index.html`](docs/index.html))

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/fig10_population_tetmesheads_9c_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="results/figures/fig10_population_tetmesheads_9c_pub.svg">
  <img alt="Adult lifespan 9-compartment EEG/OPM-MEG validation across 6 TetMesHeads anatomies" src="results/figures/fig10_population_tetmesheads_9c_pub.svg" width="100%">
</picture>

## Quickstart

```bash
git clone https://github.com/HemangKumawat/bioem-rs.git
cd bioem-rs

./bin/build              # compile all 5 Rust crates (release)
./bin/test               # run CLI contract, bioem.uq, registry, and Rust tests
./bin/bioem doctor       # inspect toolchains, binaries, Lean 4, and optional GPU runtimes
./bin/install            # optional: install bioem, binaries, icon, and .desktop into ~/.local
```

Every `bioem` subcommand runs headlessly without a display, supports `--json`, and exits `0` or `1` with diagnostics on `stderr`:

```bash
bioem doctor --json
bioem audit --json       # 5-check scientific integrity audit (Lean, UQ/registry, DOIs, alignment, 0 leaks)
bioem verify --python --rust --json
bioem regime --anatomy adult --source superficial --modality eeg_opm_tri --json
bioem ellipsoid --input dipole_fit.json --json
bioem skill install      # install bundled SKILL.md for coding agents
bioem open               # launch local bioem-view explorer on 127.0.0.1:10480
```

## Components

| Component | Path | Purpose |
|---|---|---|
| `duneuro-amgx` | `workbench/crates/duneuro-amgx` | Linear $P_1$ tetrahedral stiffness assembly, FP64 NVIDIA AMGX 2.5 EEG/MEG transfer matrices, analytical Local Subtraction (`PI`, `lsub0`–`lsub3`) with 2nd-order MEG multipole decoupling, setup-reusing discrete adjoints, and streaming POD–Galerkin ROMs (`< 5 GiB` RSS on 34.66M tets). |
| `bioem-rt` | `workbench/crates/bioem-rt` | Vulkan 1.4 hardware ray-query (`VK_KHR_ray_query`) cortical-to-CSF distance evaluation (`0.808 ms` for 5,000 dipoles on 34.66M-tet `SimNIBS Ernie`). |
| `subspace-skf` | `workbench/crates/subspace-skf` | `#![forbid(unsafe_code)]` exact invariant-subspace RW-SKF, BDF2-CR-SKF, stationary OU-RTS, continuous-time Matérn-3/2 $C^1$ RTS, $3\times 3$ block-sLORETA, and parameter-free Gavish–Donoho SVD selection (`--sv-tol auto`). Isolated 223k-DOF NYHead RTS runs in `19.9 s` and `654 MiB` net RSS (`0 swap`; OpenBLAS 8t: `8.39 s` / `1.16 GiB`), with same-backend OpenBLAS 8t `499×` RW / `264×` CR speedup (`48.9×` / `46.8×` zero-dep Rust; `<=3.7e-10` rel L2 parity; dense OOMs `12 GiB` at `n=6,600` RW / `3,300` CR). |
| `bioem-cal` | `workbench/crates/bioem-cal` | `#![forbid(unsafe_code)]` calibration, localization-ellipsoid, mixed-rank scan, and convex OPM array design solver (`opm_design_bounds`: Barzilai–Borwein projected ascent + Frank–Wolfe global upper bounds + Kiefer–Wolfowitz $D$-optimal designs). |
| `bioem-view` | `workbench/crates/bioem-view` | Lightweight HTTP dashboard serving sealed JSON reports, dual-theme vector figures, and 4 Hz hardware telemetry traces. |
| `EegOpenProblems` | `lean/` | **107 machine-checked Lean 4 theorems across 21 modules** (`v4.36.0-rc2` + Mathlib, zero `sorryAx`, strictly `[propext, Classical.choice, Quot.sound]`). |
| `bioem.uq` | `python/bioem/uq` | NumPy/SciPy delta-method calibrated dipole confidence ellipsoids, MNE Forward adapter, and executable L5 regime-to-method decision engine. |
| `registry/` | `registry/` | Declarative TOML/JSON host, head-model, solver, and study manifests (`27` validated studies, zero hardcoded paths). |
| Upstream patches | `patches/upstream/` | SPDX-separated bugfix and GPU export patches for `duneuro`, `duneuro-py`, and `zeffiro_interface`. |

## Lean 4 Formal Verification (`107 / 107` Theorems)

All 21 modules compile under `warn.sorry = true`, `warningAsError = true`, and `autoImplicit = false`:

```bash
cd lean
lake exe cache get
lake build
lake env lean AxiomCheck.lean
```

Or through the CLI once cached:

```bash
./bin/bioem verify --lean --json
```

Key verified domains (full table in [`lean/README.md`](lean/README.md)):

- **Forward FEM & Anisotropic Tensors:** `WeakFormWellPosed`, `AnisotropicTensorFem` (3×3 SPD tensor coercivity, AMG spectral equivalence, Helmholtz reciprocity, affine POD–Galerkin Céa optimality, degree-`-1` Euler scaling), `AdjointSensitivity`, `MegBiotSavart` (Sarvas radial silence, degree-`0` Euler homogeneity), `AmgGershgorin`, `TwoGridAmg`, `PodGalerkinRom`.
- **Inverse & Kalman Filtering:** `SubspaceKalman` (16 theorems: exact invariant-subspace SKF, $3\times 3$ block-sLORETA zero-bias/scale-invariance, backward RTS, stationary OU & Matérn-3/2 Lyapunov stationarity), `FactoredSubspacePrior` (7 theorems: factored spatial priors $P_0 = B B^\top$, truncated-SVD / Gavish–Donoho projectors, unbounded random-walk growth vs stationary OU invariance, exact characterization of Zeffiro `kf_sL_update.m:18` omitted `sqrt`), `MixedRank`, `DipoleScan`, `InverseIdentifiability`, `Regularisation`.
- **Calibration, Optimal Design & UQ:** `NuisanceInformation` (Schur-complement superadditivity), `GaussianCrlb`, `OptimalDesign` (10 theorems: global convex Frank–Wolfe duality upper bound over $\mathcal{B}_k$, Kiefer–Wolfowitz $D$-optimal equivalence, Carathéodory support bounds), `DeltaEllipsoid` (7 theorems: variable projection, rank-1 delta SPD & Loewner dominance, exact Sherman–Morrison inverse, Mahalanobis monotonicity, geometric ellipsoid inclusion $E_{\mathrm{plug}} \subseteq E_\delta$), `ConformalLocalization`, `RobustStimulation`.

## Packaging (Linux / Arch / Omarchy)

- **User-local install:** `./bin/install` installs `bioem`, compiled Rust binaries, desktop entry (`packaging/bioem.desktop`), and SVG icon into `~/.local` and writes an exact `install_manifest.txt` for clean removal (`xargs rm -f < ~/.local/share/bioem/install_manifest.txt`).
- **Arch / Omarchy PKGBUILD:** `packaging/arch/PKGBUILD` defines `depends`, `makedepends`, `checkdepends`, `optdepends`, and offscreen `check()` using `./bin/test`.
- **Agent skill:** `./bin/bioem skill install` installs `skills/bioem/SKILL.md` into `~/.agents/skills/bioem/SKILL.md`.

## Licensing

- Rust crates, Lean 4 formalization, Python package (`bioem`: `uq`, `registry`, `hw_telemetry`, `amgx_backend`), CLI, and scripts are dual-licensed under `MIT OR Apache-2.0` ([`LICENSE-MIT`](LICENSE-MIT), [`LICENSE-APACHE`](LICENSE-APACHE)).
- Upstream patch files under [`patches/upstream/`](patches/upstream/README.md) retain the SPDX license headers of their target projects (`duneuro`, `duneuro-py`, `zeffiro_interface`).

## Citation

See [`CITATION.cff`](CITATION.cff) and [`papers/joss/paper.md`](papers/joss/paper.md).
