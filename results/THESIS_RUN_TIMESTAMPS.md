# Priority #1 M.Sc. Thesis Validation Suite (Post-Round-4 Audit Fixes) — Timestamped Run Log

- **Updated (Berlin):** `2026-12-12 18:59:44 CET` (`2026-12-12T17:59:44Z`)
- **Pinned Binaries (SHA-256):**
  - `duneuro-amgx`: `b1ced5bd8de84dd747dc38b16c251887c1c8caec4b94505f4402047074759101`
  - `libduneuro_amgx.so`: `cf52052f75d939c292fa6e6d11744e801d26b425be6952d6c479a581202bf101`
  - `bioem-rt`: `22bdc16dd86416cecbfa8f435f0610e5dd98f1554c05b85834fbba34a5e01ee2`
  - `subspace-skf`: `beb09e60a7d7e2d11ce5f55f1ffe8babf5cacc342aba2cb046cde4e41b4f398e`

| Run | Status | Started (Berlin) | Finished (Berlin) | Wall (s) | Exit | Output SHA-256 (prefix) | Note |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| `GATEKEEP_EEG` | **PASS** | 2026-12-11 23:00:12 CET | 2026-12-11 23:04:29 CET | 257.00 | 0 | `7bb73eac28a77cac` | — |
| `GATEKEEP_MEG` | **PASS** | 2026-12-11 23:12:23 CET | 2026-12-11 23:17:24 CET | 301.13 | 0 | `987ea94ea8d77f87` | — |
| `T0` | **PASS** | 2026-12-11 23:17:24 CET | 2026-12-12 01:22:53 CET | 7528.74 | 0 | `eb7204381f7ec0c1` | — |
| `T1` | **PASS** | 2026-12-12 01:22:53 CET | 2026-12-12 08:49:51 CET | 26818.02 | 0 | `ea4ab00fd9e843e5` | — |
| `T2` | **PASS** | 2026-12-12 08:49:51 CET | 2026-12-12 11:20:54 CET | 9063.17 | 0 | `b253f6cff05b136c` | — |
| `T3` | **SUPERSEDED** | 2026-12-12 11:20:54 CET | 2026-12-12 12:03:59 CET | 2584.58 | 0 | `f5dd142f4ffc2037` | Coarse 9.5/12.5 mm LSUB scan grid and restrict=True MEG truncation fixed (uniform 5.5 mm grid, exact restrict=False LSUB2/4, re-evaluated top-2 continuous seeds). |
| `T4` | **PASS** | 2026-12-12 12:03:59 CET | 2026-12-12 13:06:15 CET | 3736.34 | 0 | `439e3773fa84a45e` | — |
| `T5` | **SUPERSEDED** | 2026-12-12 13:06:15 CET | 2026-12-12 13:07:34 CET | 79.13 | 1 | — | 1.5 mm OpenMEEG BEM failed genus-0 gatekeep (outer_skull Euler=-28); restored verified 3.0 mm genus-0 Euler=(2,2,2) nested shells. |
| `T3` | **PASS** | 2026-12-12 14:09:12 CET | 2026-12-12 16:00:18 CET | 6665.31 | 0 | `0b04cbcf51ab0576` | — |
| `T5` | **PASS** | 2026-12-12 16:00:18 CET | 2026-12-12 17:28:41 CET | 5303.45 | 0 | `f1c302ef83b4817c` | — |
| `T6` | **PASS** | 2026-12-12 17:28:41 CET | 2026-12-12 18:10:32 CET | 2510.86 | 0 | `7994dc30dd0bfbb1` | — |
| `T7` | **PASS** | 2026-12-12 18:59:44 CET | 2026-12-12 18:59:44 CET | 0.40 | 0 | `adec0335426c42a6` | Re-sealed after Dec 12 R0 + figure refresh |
| `R0` | **PASS** | 2026-12-12 18:10:33 CET | 2026-12-12 18:28:39 CET | 1086.07 | 0 | `0f857b7e57c5846e` | — |
