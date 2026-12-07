# Upstream Patches (`duneuro`, `duneuro-py`, `zeffiro_interface`)

Standalone, ready-to-apply patch series separated from the `MIT OR Apache-2.0` Rust/Lean/Python codebase so upstream licensing remains clean and explicit.

## 1. `duneuro` (`https://gitlab.dune-project.org/duneuro/duneuro`)

License: `LicenseRef-GPL-2.0-only-with-duneuro-exception OR LGPL-3.0-or-later OR GPL-3.0-or-later` (matching upstream DUNEuro).

| Patch | Files | Purpose |
|---|---|---|
| `duneuro/0001-fix-meg-subtraction-quadrature-and-patch-volume.patch` | `duneuro/eeg/fitted_subtraction_source_model.hh`, `duneuro/eeg/local_subtraction_source_model.hh` | Fixes inverted `(a/d)^2` adaptive quadrature ratio in `local_subtraction_source_model.hh:284` and restores the omitted heterogeneous patch-volume integral (`fluxFromPatchVolume`) in `fitted_subtraction_source_model.hh:150` when `restrict=false`. Paired regression test: `duneuro/test_meg_subtraction_bugfixes.cc`. |
| `duneuro/0002-configurable-initial-vector-cg-dg-solver.patch` | `duneuro/common/cg_solver.hh`, `duneuro/common/dg_solver.hh` | Allows `solver.initialization.type=constant` (zero start) in direct fitted CG/DG solves while keeping random `[-1, 1]` as the default when omitted, eliminating `~1e-3` solver jitter on small SI dipole moments. |
| `duneuro/0003-gpu-csr-rhs-export-hook.patch` | `duneuro/driver/{driver_interface,fitted_volume_conductor,volume_conductor_interface}.hh` | Adds `exportStiffnessCSR`, `exportEEGRHS`, and `exportMEGRHS` hooks so external GPU AMG solvers (`duneuro-amgx` + `amgx_backend.py`) can solve DUNEuro's assembled CG degree-1 linear systems at machine precision without altering the CPU path. |

```bash
cd /path/to/duneuro
git apply /path/to/bioem-rs/patches/upstream/duneuro/0001-*.patch
git apply /path/to/bioem-rs/patches/upstream/duneuro/0002-*.patch
# Optional GPU CSR/RHS export hook:
git apply /path/to/bioem-rs/patches/upstream/duneuro/0003-*.patch
```

## 2. `duneuro-py` (`https://gitlab.dune-project.org/duneuro/duneuro-py`)

License: `LicenseRef-GPL-2.0-only-with-duneuro-py-exception OR LGPL-3.0-or-later OR GPL-3.0-or-later`.

| Patch | Files | Purpose |
|---|---|---|
| `duneuro-py/0001-python310-collections-abc-and-gcc16-cstring.patch` | `src/metadict.py`, `src/duneuro-py.cc` | Fixes `from collections import Iterable` (broken on Python 3.10+) and adds explicit `#include <cstring>` for GCC 15/16. |
| `duneuro-py/0002-gpu-export-python-bindings.patch` | `src/duneuro-py.cc` | Exposes `exportStiffnessCSR`, `exportEEGRHS`, and `exportMEGRHS` via pybind11 (requires `duneuro/0003-*`). |

```bash
cd /path/to/duneuro-py
git apply /path/to/bioem-rs/patches/upstream/duneuro-py/0001-*.patch
# Optional GPU export bindings:
git apply /path/to/bioem-rs/patches/upstream/duneuro-py/0002-*.patch
```

## 3. `zeffiro_interface` (`https://github.com/sampsapursiainen/zeffiro_interface`)

License: upstream `zeffiro_interface` license (`GPL-3.0`).

| Patch | Files | Purpose |
|---|---|---|
| `zeffiro/0001-fix-kf-sl-update-missing-sqrt.patch` | `+plugins/+ClassKF/kf_sL_update.m` | Restores missing `sqrt(...)` in `method == '2'` line 18 (`w_t = 1 ./ sqrt(sum(G.' .* B, 1))';`), matching line 8 (`method == '1'`) and Lean theorem `FactoredSubspacePrior.zeffiro_sloreta_sqrt_vs_omitted_sqrt`. |

```bash
cd /path/to/zeffiro_interface
git apply /path/to/bioem-rs/patches/upstream/zeffiro/0001-*.patch
```
