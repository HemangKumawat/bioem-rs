"""Omarchy-style zero-hardcode declarative registry loader & validator.

Discovers hosts, published head models, solver JSON configs, and study manifests
strictly from `registry/` by directory convention (zero external deps — Python 3.12+
stdlib `tomllib` only). Adding a new head, solver, host, or study means dropping
one declarative TOML/JSON file into `registry/` without touching engine code.

CLI:
    python3 -m bioem.registry list
    python3 -m bioem.registry validate
    python3 -m bioem.registry plan cert_ernie35m --host rogbeast
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import socket
import tomllib
from typing import Any

_VAR_RE = re.compile(r"\$\{([A-Za-z0-9_]+)(?::-(.*?))?\}")


@dataclass(frozen=True)
class CompartmentSpec:
    """Physical entity tag mapping for a tetrahedral head mesh."""

    scalp_tags: tuple[int, ...]
    skull_tags: tuple[int, ...]
    csf_tags: tuple[int, ...]
    gm_tags: tuple[int, ...]
    wm_tags: tuple[int, ...]

    @property
    def inner_skull_tags(self) -> tuple[int, ...]:
        return self.csf_tags + self.gm_tags + self.wm_tags

    @property
    def outer_skull_tags(self) -> tuple[int, ...]:
        return self.inner_skull_tags + self.skull_tags


def default_registry_root() -> Path:
    """Resolve `registry/` from `BIOEM_REGISTRY_ROOT` env or repo root relative to this module."""
    env = os.environ.get("BIOEM_REGISTRY_ROOT")
    if env:
        return Path(env)
    # src/bioem/registry.py -> parents[3] == repo root
    return Path(__file__).resolve().parents[2] / "registry"


def expand_vars(text: str, mapping: dict[str, str]) -> str:
    """Expand `${KEY}` and `${KEY:-default}` against host paths + `os.environ`."""
    def _sub(match: re.Match[str]) -> str:
        key = match.group(1)
        default = match.group(2)
        if key in os.environ and os.environ[key]:
            return os.environ[key]
        if key in mapping and mapping[key]:
            return mapping[key]
        if default is not None:
            return default
        raise KeyError(f"Unresolved registry variable '${{{key}}}' in '{text}'")

    return _VAR_RE.sub(_sub, text)


@dataclass(frozen=True)
class HostProfile:
    """Resolved machine-local paths and concurrency limits from `registry/hosts/<host>.toml`."""

    name: str
    default_threads: int
    openmeeg_omp_threads: int
    paths: dict[str, str]


@dataclass(frozen=True)
class HeadManifest:
    """Declarative volume conductor head model loaded from `registry/heads/<id>.toml`."""

    id: str
    title: str
    citation: str
    format: str
    mesh_path: str
    length_unit: str
    conductivity_unit: str
    tissues: dict[int, tuple[str, float]]  # tag -> (name, sigma)
    compartments: CompartmentSpec
    default_n_electrodes: int
    bem_3c: dict[str, Any] | None
    reference_dipole: dict[str, Any] | None
    extra_paths: dict[str, str]

    def sigma_cli_spec(self) -> str:
        """Render deterministic `tag=sigma,...` string for `duneuro-amgx solve-msh`."""
        return ",".join(f"{tag}={sigma}" for tag, (_, sigma) in sorted(self.tissues.items()))


@dataclass(frozen=True)
class StudyManifest:
    """Composable study recipe loaded from `registry/studies/<id>.toml`."""

    id: str
    title: str
    head_id: str
    runner: str
    solvers: tuple[str, ...]
    gates: dict[str, Any]
    telemetry: dict[str, Any]
    raw: dict[str, Any]


def load_host(host_name: str | None = None, root: Path | None = None) -> HostProfile:
    """Load `registry/hosts/<host>.toml` (auto-detected from `BIOEM_HOST` or hostname, fallback `default`)."""
    reg = root or default_registry_root()
    hosts_dir = reg / "hosts"
    candidate = (host_name or os.environ.get("BIOEM_HOST") or socket.gethostname()).strip().lower()
    path = hosts_dir / f"{candidate}.toml"
    if not path.is_file():
        path = hosts_dir / "default.toml"
    if not path.is_file():
        raise FileNotFoundError(f"No host profile found in '{hosts_dir}'")

    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    h = raw.get("host", {})
    raw_paths = raw.get("paths", {})
    resolved: dict[str, str] = {}
    for k, v in raw_paths.items():
        resolved[k] = expand_vars(str(v), resolved)
    return HostProfile(
        name=str(h.get("name", path.stem)),
        default_threads=int(h.get("default_threads", 8)),
        openmeeg_omp_threads=int(h.get("openmeeg_omp_threads", 8)),
        paths=resolved,
    )


def load_head(head_id: str, host: HostProfile | None = None, root: Path | None = None) -> HeadManifest:
    """Load a head manifest from `registry/heads/<head_id>.toml` and resolve host paths."""
    reg = root or default_registry_root()
    hp = host or load_host(root=reg)
    path = reg / "heads" / f"{head_id}.toml"
    if not path.is_file():
        raise FileNotFoundError(f"Unknown head '{head_id}' (expected '{path}')")
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    hd = raw["head"]
    tissues_raw = raw["tissues"]
    tissues: dict[int, tuple[str, float]] = {}
    for k_str, spec in tissues_raw.items():
        tag = int(k_str)
        sigma = float(spec["sigma"])
        if sigma <= 0.0:
            raise ValueError(f"Head '{head_id}' tag {tag} has non-positive conductivity {sigma}")
        tissues[tag] = (str(spec["name"]), sigma)

    comp = raw["compartments"]
    spec_obj = CompartmentSpec(
        scalp_tags=tuple(int(x) for x in comp.get("scalp_tags", [])),
        skull_tags=tuple(int(x) for x in comp.get("skull_tags", [])),
        csf_tags=tuple(int(x) for x in comp.get("csf_tags", [])),
        gm_tags=tuple(int(x) for x in comp.get("gm_tags", [])),
        wm_tags=tuple(int(x) for x in comp.get("wm_tags", [])),
    )

    # Verify every compartment tag exists in `[tissues]`
    all_comp_tags = set(spec_obj.scalp_tags + spec_obj.skull_tags + spec_obj.csf_tags + spec_obj.gm_tags + spec_obj.wm_tags)
    missing = sorted(all_comp_tags - set(tissues.keys()))
    if missing:
        raise ValueError(f"Head '{head_id}' references unknown tissue tags in [compartments]: {missing}")

    extra_paths: dict[str, str] = {}
    for key in ("cond_file", "electrodes", "dipoles", "analytical_eeg", "evoked_fif"):
        if key in hd:
            extra_paths[key] = expand_vars(str(hd[key]), hp.paths)

    return HeadManifest(
        id=str(hd["id"]),
        title=str(hd["title"]),
        citation=str(hd.get("citation", "")),
        format=str(hd["format"]),
        mesh_path=expand_vars(str(hd["mesh"]), hp.paths),
        length_unit=str(hd.get("length_unit", "mm")),
        conductivity_unit=str(hd.get("conductivity_unit", "S/m")),
        tissues=tissues,
        compartments=spec_obj,
        default_n_electrodes=int(hd.get("default_n_electrodes", 64)),
        bem_3c=raw.get("bem_3c"),
        reference_dipole=raw.get("reference_dipole"),
        extra_paths=extra_paths,
    )


def load_solver_path(solver_id: str, root: Path | None = None) -> Path:
    """Resolve and JSON-validate `registry/solvers/<solver_id>.json`."""
    reg = root or default_registry_root()
    path = reg / "solvers" / f"{solver_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Unknown solver '{solver_id}' (expected '{path}')")
    parsed = json.loads(path.read_text(encoding="utf-8"))
    if "solver" not in parsed or "config_version" not in parsed:
        raise ValueError(f"Solver config '{path}' missing required AMGX fields ('config_version', 'solver')")
    return path


def load_study(study_id: str, root: Path | None = None) -> StudyManifest:
    """Load a study manifest from `registry/studies/<study_id>.toml`."""
    reg = root or default_registry_root()
    path = reg / "studies" / f"{study_id}.toml"
    if not path.is_file():
        raise FileNotFoundError(f"Unknown study '{study_id}' (expected '{path}')")
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    st = raw["study"]
    return StudyManifest(
        id=str(st["id"]),
        title=str(st["title"]),
        head_id=str(st["head"]),
        runner=str(st["runner"]),
        solvers=tuple(str(s) for s in st.get("solvers", [])),
        gates=dict(raw.get("gates", {})),
        telemetry=dict(raw.get("telemetry", {})),
        raw=raw,
    )


def list_registry(root: Path | None = None) -> dict[str, list[str]]:
    """Enumerate all discovered hosts, heads, solvers, and studies by folder convention."""
    reg = root or default_registry_root()
    return {
        "hosts": sorted(p.stem for p in (reg / "hosts").glob("*.toml")),
        "heads": sorted(p.stem for p in (reg / "heads").glob("*.toml")),
        "solvers": sorted(p.stem for p in (reg / "solvers").glob("*.json")),
        "studies": sorted(p.stem for p in (reg / "studies").glob("*.toml")),
    }


def validate_registry(root: Path | None = None) -> dict[str, Any]:
    """Validate every host, head, solver, and study cross-reference in `registry/`."""
    reg = root or default_registry_root()
    inv = list_registry(reg)
    errors: list[str] = []

    hosts: dict[str, HostProfile] = {}
    for h in inv["hosts"]:
        try:
            hosts[h] = load_host(h, root=reg)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"host/{h}: {exc}")

    ref_host = hosts.get("default") or (next(iter(hosts.values())) if hosts else None)
    for hid in inv["heads"]:
        try:
            load_head(hid, host=ref_host, root=reg)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"head/{hid}: {exc}")

    for sid in inv["solvers"]:
        try:
            load_solver_path(sid, root=reg)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"solver/{sid}: {exc}")

    for stid in inv["studies"]:
        try:
            st = load_study(stid, root=reg)
            if st.head_id not in inv["heads"]:
                errors.append(f"study/{stid}: references unknown head '{st.head_id}'")
            for s in st.solvers:
                if s not in inv["solvers"]:
                    errors.append(f"study/{stid}: references unknown solver '{s}'")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"study/{stid}: {exc}")

    return {"ok": len(errors) == 0, "inventory": inv, "errors": errors}


def build_rust_solve_command(study_id: str, solver_id: str, host_name: str | None = None, root: Path | None = None) -> list[str]:
    """Compose a zero-hardcode CLI invocation for `duneuro-amgx solve-msh` from `registry/`."""
    reg = root or default_registry_root()
    host = load_host(host_name, root=reg)
    study = load_study(study_id, root=reg)
    head = load_head(study.head_id, host=host, root=reg)
    solver_json = load_solver_path(solver_id, root=reg)
    n_elec = int(study.raw["study"].get("n_electrodes", head.default_n_electrodes))
    batch = int(study.raw["study"].get("batch_rhs", 8))
    return [
        host.paths["rust_amgx_bin"],
        "solve-msh",
        head.mesh_path,
        head.sigma_cli_spec(),
        str(n_elec),
        str(solver_json),
        str(host.default_threads),
        str(batch),
    ]


def _cli(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="BioEM declarative registry inspector & planner.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="List all hosts, heads, solvers, and studies.")
    sub.add_parser("validate", help="Validate every manifest and cross-reference in registry/.")
    p_plan = sub.add_parser("plan", help="Print resolved zero-hardcode command for a study.")
    p_plan.add_argument("study", help="Study ID from registry/studies/.")
    p_plan.add_argument("--solver", default=None, help="Solver ID (defaults to study's first solver).")
    p_plan.add_argument("--host", default=None, help="Host profile name (default: auto-detect).")
    args = ap.parse_args(argv)

    if args.cmd == "list":
        print(json.dumps(list_registry(), indent=2))
        return 0
    if args.cmd == "validate":
        res = validate_registry()
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    if args.cmd == "plan":
        st = load_study(args.study)
        sid = args.solver or st.solvers[0]
        cmd = build_rust_solve_command(args.study, sid, host_name=args.host)
        print(json.dumps({"study": st.id, "solver": sid, "command": cmd}, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(_cli())
