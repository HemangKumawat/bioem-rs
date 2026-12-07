# BioEM Modular Registry — Omarchy-Style Zero-Hardcode Architecture

## Design Rule (Convention Over Hardcoding)
Engine code (`workbench/crates/duneuro-amgx`, `src/bioem`, `workbench/crates/bioem-view`) MUST NEVER hardcode:
- machine paths (`/mnt/...`, `/srv/...`, Tailscale IPs)
- head meshes, tissue tag maps, or conductivities (`WWU_6C_SPEC`, `MALTE_9C_SPEC`, `0.43`, `0.126`, ...)
- solver preconditioner parameters (JSON strings compiled into binaries)
- study/benchmark combinations

Instead, **everything declarative lives in `registry/`** and is discovered by folder convention:

| Folder | What One File Defines | How Engines Consume It |
|---|---|---|
| `registry/hosts/<host>.toml` | Machine-local paths (`amgx_lib`, `duneuro_so`, `data_root`, `telemetry_root`, `threads`) | Auto-selected by `BIOEM_HOST` or lowercase `hostname`, falling back to `default.toml` + env vars |
| `registry/heads/<head>.toml` | Mesh format & path, length/conductivity units, tissue tag→name→$\sigma$ table, BEM 3-shell grouping, optional reference dipole/analytical benchmark | Consumed by `registry.py`, `certify_suite.py`, `duneuro-amgx`, and `bioem-view` |
| `registry/solvers/<solver>.json` | Exact AMGX / linear solver configuration + tolerance + SPD/memory metadata | Loaded dynamically at runtime via `AmgxSolver::from_config_json` (without Rust recompilation) |
| `registry/studies/<study>.toml` | Composes `[head + solvers + source_models + verification_gates + telemetry]` | Executed end-to-end by one generic runner with 4 Hz raw telemetry & verification gates |

## Adding New Capabilities (Zero Core Edits)
- **New published head (e.g., `mni_152`, `icbm_6c`, `pediatric_7c`):** drop `registry/heads/<name>.toml`.
- **New AMGX preconditioner / smoother:** drop `registry/solvers/<name>.json`.
- **New machine / reviewer laptop / HPC node:** drop `registry/hosts/<hostname>.toml` or set env vars (`AMGX_LIB_PATH`, `BIOEM_DATA_ROOT`).
- **New verification study:** drop `registry/studies/<name>.toml`.
