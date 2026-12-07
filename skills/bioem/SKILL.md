---
name: bioem
description: >
  Drive BioEM-RS headlessly from the command line: audit toolchains, validate
  the declarative EEG/MEG/OPM study registry, run L5 clinical/experimental method
  selection, compute delta-calibrated dipole confidence ellipsoids, run
  invariant-subspace Kalman smoothing (subspace-skf), and audit the 107-theorem
  Lean 4 verification suite.
---

# BioEM-RS Agent Skill (`bioem`)

Every `bioem` subcommand runs headlessly without a display, supports `--json`,
exits `0` on success or `1` on failure, and prints diagnostics to `stderr`.

## Core Commands

```bash
# Inspect Python, Rust crates, Lean 4 toolchain, and GPU availability
bioem doctor --json

# Verify declarative study registry (27/27) and bioem.uq delta ellipsoids
bioem verify --python --json

# Run the 5-check scientific integrity audit (Lean, registry/UQ, citations, alignment, leaks)
bioem audit --json

# Run full Rust workspace tests + 107-theorem Lean 4 AxiomCheck
bioem verify --rust --lean --json

# Query the L5 clinical/experimental regime -> valid method engine
bioem regime --anatomy adult --source superficial --modality eeg_opm_tri \
  --calibration independent --snr-db 20 --json

# Compute plug-in vs delta-calibrated dipole confidence ellipsoids
bioem ellipsoid --input dipole_fit.json --json

# Delegate to native Rust solvers
bioem skf --help
bioem opm-design --help

# Inspect local explorer launch command (no browser/display required)
bioem open --dry-run --json
```

## Verification Contract

- Always inspect `ok` in `--json` output and check exit status.
- Missing optional accelerators (`nvidia-smi`, `lake`, `amgx`) are reported
  explicitly in `bioem doctor --json` and never silently ignored.
- Run `bin/test` after any code or registry edit (`bin/test --require-lean` to
  enforce the full 107-theorem Lean 4 kernel check).
