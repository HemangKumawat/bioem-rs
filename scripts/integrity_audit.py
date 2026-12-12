#!/usr/bin/env python3
"""5-Check Scientific Integrity Auditor for BioEM-RS.

Mechanically audits every claim against its repository artifacts (inspired by the
ScientistTwo CoE Integrity Audit, extended with Lean 4 kernel verification):
  1. lean_kernel             — 26 modules, 186 audited declarations, 0 `sorry` tokens
                               (+ live `lake env lean AxiomCheck.lean` when cached/requested)
  2. registry_and_uq         — 28 declarative studies validate with 0 errors, bioem.uq
                               delta ellipsoid dominance holds (+ optional `cargo test --release`)
  3. citation_grounding      — every `@key` in papers/joss/paper.md resolves in paper.bib,
                               0 duplicate keys, every entry carries a DOI/PMID/URL/eprint
  4. method_code_alignment   — every shipped Rust crate, upstream patch, CLI binary, skill,
                               and figure referenced in docs/index.html & README.md exists
  5. sanitization_provenance — 0 secret/IP/workstation-path leaks + valid SHA-256 ledger JSON
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

EXPECTED_LEAN_MODULES = 26
EXPECTED_LEAN_THEOREMS = 186
EXPECTED_SHIPPED_CRATES = (
    "duneuro-amgx",
    "bioem-rt",
    "subspace-skf",
    "bioem-cal",
    "bioem-view",
)
FORBIDDEN_REGEXES = (
    (r"(?<![A-Za-z0-9_])\.env(?![A-Za-z0-9_])", ".env"),
    (r"id_rsa|id_ed25519", "ssh_key"),
    (r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b", "tailscale_cgnat_ip"),
    (r"/(?:home|Users)/[A-Za-z0-9_.-]+/|/mnt/[A-Za-z0-9_.-]+/|/srv/[A-Za-z0-9_.-]+/", "local_workstation_path"),
    (r"\.ts\.net\b", "tailscale_hostname"),
    (r"anomalyco/rune", "dead_rune_git_dep"),
    (r"<author placeholder", "placeholder_author"),
)


def _find_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for extra in (Path.home() / ".elan" / "bin", Path.home() / ".cargo" / "bin", Path.home() / ".local" / "bin"):
        cand = extra / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def audit_lean_kernel(root: Path, run_kernel: bool = False) -> dict[str, Any]:
    lean_dir = root / "lean" if (root / "lean").is_dir() else root / "docs" / "open-problems" / "lean"
    if not lean_dir.is_dir():
        return {"ok": False, "error": f"Lean directory missing under {root}"}

    root_file = lean_dir / "EegOpenProblems.lean"
    axiom_file = lean_dir / "AxiomCheck.lean"
    mod_dir = lean_dir / "EegOpenProblems"

    imports = re.findall(r"^import\s+(EegOpenProblems\.\w+)", root_file.read_text(encoding="utf-8"), re.M)
    decls = re.findall(r"^#print\s+axioms\s+([A-Za-z0-9_.]+)", axiom_file.read_text(encoding="utf-8"), re.M)

    sorry_hits: list[str] = []
    lean_files = sorted(mod_dir.glob("*.lean"))
    for lf in lean_files:
        raw = lf.read_text(encoding="utf-8")
        # Strip Lean block comments `/- ... -/` (including `/-! ... -/` and `/-- ... -/`)
        # while preserving line count so line numbers remain accurate.
        no_blocks = re.sub(r"/-.*?-/", lambda m: "\n" * m.group(0).count("\n"), raw, flags=re.S)
        for lineno, line in enumerate(no_blocks.splitlines(), 1):
            stripped = line.split("--", 1)[0]
            if re.search(r"\bsorry\b", stripped):
                sorry_hits.append(f"{lf.name}:{lineno}")

    static_ok = (
        len(lean_files) == EXPECTED_LEAN_MODULES
        and len(imports) == EXPECTED_LEAN_MODULES
        and len(decls) == EXPECTED_LEAN_THEOREMS
        and len(sorry_hits) == 0
    )

    kernel_ran = False
    kernel_ok = True
    kernel_verified = 0
    nonstandard: list[dict[str, str]] = []
    kernel_note = "static audit passed (pass --lean with cached Mathlib to re-run kernel)"

    if run_kernel or (lean_dir / ".lake" / "packages" / "mathlib").is_dir():
        lake = _find_tool("lake")
        if lake is None:
            kernel_ok = False
            kernel_note = "lake binary not found"
        else:
            kernel_ran = True
            proc = subprocess.run(
                [lake, "env", "lean", "AxiomCheck.lean"],
                cwd=lean_dir,
                capture_output=True,
                text=True,
            )
            combined = proc.stdout + "\n" + proc.stderr
            matches = re.findall(r"'(EegOpenProblems\.[^']+)' depends on axioms: \[([^\]]+)\]", combined)
            allowed = {"propext", "Classical.choice", "Quot.sound"}
            nonstandard = [
                {"theorem": t, "axioms": ax}
                for t, ax in matches
                if "sorry" in ax.lower() or not {a.strip() for a in ax.split(",")}.issubset(allowed)
            ]
            kernel_verified = len(matches)
            kernel_ok = proc.returncode == 0 and kernel_verified == EXPECTED_LEAN_THEOREMS and not nonstandard
            kernel_note = f"live kernel verified {kernel_verified}/{EXPECTED_LEAN_THEOREMS}"

    return {
        "ok": static_ok and kernel_ok,
        "modules": len(lean_files),
        "imports": len(imports),
        "audited_declarations": len(decls),
        "sorry_hits": sorry_hits,
        "kernel_ran": kernel_ran,
        "kernel_verified": kernel_verified,
        "nonstandard_axioms": nonstandard,
        "note": kernel_note,
    }


def audit_registry_and_uq(root: Path, run_rust: bool = False) -> dict[str, Any]:
    for rel in ("python", "src"):
        cand = root / rel
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))

    from bioem.registry import validate_registry
    from bioem.uq import confidence_regions, select_method, RegimeSpec
    import numpy as np

    reg_report = validate_registry(root / "registry")
    inv = reg_report["inventory"]

    rng = np.random.default_rng(20261207)
    jp = rng.normal(size=(32, 3))
    jm = rng.normal(size=(32, 2))
    jk = rng.normal(size=(32,))
    reg = confidence_regions(
        position=[0.01, -0.02, 0.04],
        position_jacobian=jp,
        conductivity_derivative=jk,
        conductivity_variance=0.04,
        moment_jacobian=jm,
    )
    probe = np.array([0.012, -0.018, 0.041])
    uq_ok = bool(
        reg.delta.distance_squared(probe) <= reg.plugin.distance_squared(probe) + 1e-12
        and reg.delta.volume >= reg.plugin.volume
        and select_method(RegimeSpec()).evidence_status in {"proved_lean4", "verified_1head"}
    )

    rust_ran = False
    rust_ok = True
    if run_rust:
        cargo = _find_tool("cargo")
        if cargo is None:
            rust_ok = False
        else:
            rust_ran = True
            proc = subprocess.run(
                [cargo, "test", "--workspace", "--release"],
                cwd=root / "workbench",
                capture_output=True,
                text=True,
            )
            rust_ok = proc.returncode == 0

    return {
        "ok": bool(reg_report["ok"]) and len(inv["studies"]) > 0 and uq_ok and rust_ok,
        "studies": len(inv["studies"]),
        "heads": len(inv["heads"]),
        "solvers": len(inv["solvers"]),
        "registry_errors": reg_report["errors"],
        "bioem_uq_ok": uq_ok,
        "rust_ran": rust_ran,
        "rust_ok": rust_ok,
    }


def audit_citations(root: Path) -> dict[str, Any]:
    paper_md = root / "papers" / "joss" / "paper.md"
    paper_bib = root / "papers" / "joss" / "paper.bib"
    if not paper_md.is_file() or not paper_bib.is_file():
        return {"ok": False, "error": "papers/joss/paper.{md,bib} missing"}

    bib_txt = paper_bib.read_text(encoding="utf-8")
    raw_entries = re.split(r"(?m)^(?=@\w+\s*\{)", bib_txt)
    keys: list[str] = []
    ungrounded: list[str] = []
    for chunk in raw_entries:
        m = re.match(r"@\w+\s*\{\s*([^,\s]+)\s*,", chunk)
        if not m:
            continue
        key = m.group(1)
        keys.append(key)
        has_id = bool(
            re.search(r"\b(doi|url|eprint)\s*=\s*\{[^}]+\}", chunk, re.I)
            or re.search(r"PMID:\s*\d+", chunk)
        )
        if not has_id:
            ungrounded.append(key)

    dup_keys = sorted({k for k in keys if keys.count(k) > 1})
    md_txt = paper_md.read_text(encoding="utf-8")
    cited = sorted(set(re.findall(r"@([A-Za-z][A-Za-z0-9_:-]*)", md_txt)))
    key_set = set(keys)
    unresolved = [c for c in cited if c not in key_set]

    return {
        "ok": len(unresolved) == 0 and len(dup_keys) == 0 and len(ungrounded) == 0 and len(keys) > 0,
        "bib_entries": len(keys),
        "cited_keys": len(cited),
        "unresolved_citations": unresolved,
        "duplicate_keys": dup_keys,
        "entries_without_identifier": ungrounded,
    }


def audit_method_code_alignment(root: Path) -> dict[str, Any]:
    missing: list[str] = []

    # 1. Shipped crates match workbench/Cargo.toml
    cargo_toml = root / "workbench" / "Cargo.toml"
    if not cargo_toml.is_file():
        missing.append("workbench/Cargo.toml")
    else:
        ct = cargo_toml.read_text(encoding="utf-8")
        for crate in EXPECTED_SHIPPED_CRATES:
            if f"crates/{crate}" not in ct or not (root / "workbench" / "crates" / crate / "Cargo.toml").is_file():
                missing.append(f"workbench/crates/{crate}")

    # 2. Core Omarchy CLI, skill, packaging, and upstream patches
    required_paths = [
        "bin/bioem",
        "bin/build",
        "bin/test",
        "bin/install",
        "skills/bioem/SKILL.md",
        "packaging/arch/PKGBUILD",
        "packaging/bioem.desktop",
        "packaging/bioem.svg",
        "LICENSE-MIT",
        "LICENSE-APACHE",
        "CITATION.cff",
        "README.md",
        "patches/upstream/README.md",
        "patches/upstream/duneuro/0001-fix-meg-subtraction-quadrature-and-patch-volume.patch",
        "patches/upstream/duneuro/0002-configurable-initial-vector-cg-dg-solver.patch",
        "patches/upstream/duneuro/0003-gpu-csr-rhs-export-hook.patch",
        "patches/upstream/duneuro/test_meg_subtraction_bugfixes.cc",
        "patches/upstream/duneuro-py/0001-python310-collections-abc-and-gcc16-cstring.patch",
        "patches/upstream/duneuro-py/0002-gpu-export-python-bindings.patch",
        "patches/upstream/zeffiro/0001-fix-kf-sl-update-missing-sqrt.patch",
    ]
    for rel in required_paths:
        if not (root / rel).is_file():
            missing.append(rel)

    # 3. Verify figures and docs/index.html asset links
    fig_dir = root / "results" / "figures"
    svgs = sorted(fig_dir.glob("*.svg")) if fig_dir.is_dir() else []
    if len(svgs) < 20:
        missing.append(f"results/figures (expected >=20 SVGs, found {len(svgs)})")

    docs_index = root / "docs" / "index.html"
    docs_checked = False
    if docs_index.is_file():
        docs_checked = True
        html = docs_index.read_text(encoding="utf-8")
        for ref in sorted(set(re.findall(r"(?:figures|results)/[A-Za-z0-9_./-]+\.(?:svg|json)", html))):
            # Asset paths in docs/index.html live under docs/assets/ or ../results/
            c1 = root / "docs" / ref
            c2 = root / ref
            c3 = root / "results" / ref
            if not (c1.is_file() or c2.is_file() or c3.is_file()):
                missing.append(f"docs/index.html missing asset: {ref}")

    return {
        "ok": len(missing) == 0,
        "shipped_crates": len(EXPECTED_SHIPPED_CRATES),
        "figures_svg_count": len(svgs),
        "docs_index_checked": docs_checked,
        "missing": missing,
    }


def audit_sanitization_and_provenance(root: Path) -> dict[str, Any]:
    skip_dirs = {".git", ".lake", "target", "build", "__pycache__", ".venv"}
    leaks: list[dict[str, str]] = []
    scanned = 0
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in skip_dirs for part in rel.parts):
            continue
        if p.name in {".gitignore", "integrity_audit.py", "stage_public_release.py"}:
            continue
        if p.suffix in {".pdf", ".png", ".bin", ".so", ".o"}:
            continue
        scanned += 1
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for rx, label in FORBIDDEN_REGEXES:
            if re.search(rx, txt, flags=re.IGNORECASE):
                leaks.append({"file": str(rel), "pattern": label})

    ledger_path = root / "results" / "WEEKEND_SHA256_LEDGER.json"
    ledger_ok = False
    ledger_entries = 0
    if ledger_path.is_file():
        data = json.loads(ledger_path.read_text(encoding="utf-8"))
        raw_art = data.get("artifacts") or data.get("files") or data.get("entries") or []
        entries: list[Any] = []
        if isinstance(raw_art, dict):
            for val in raw_art.values():
                if isinstance(val, list):
                    entries.extend(val)
                else:
                    entries.append(val)
        elif isinstance(raw_art, list):
            entries = raw_art
        hex_re = re.compile(r"^[0-9a-f]{64}$")
        valid_hashes = 0
        for item in entries:
            h = item.get("sha256", "") if isinstance(item, dict) else str(item)
            if hex_re.match(h):
                valid_hashes += 1
        ledger_entries = len(entries)
        ledger_ok = ledger_entries > 0 and valid_hashes == ledger_entries

    return {
        "ok": len(leaks) == 0 and ledger_ok,
        "files_scanned": scanned,
        "leaks": leaks,
        "ledger_entries": ledger_entries,
        "ledger_ok": ledger_ok,
    }


def run_audit(root: Path, check_lean: bool = False, check_rust: bool = False) -> dict[str, Any]:
    checks = {
        "lean_kernel": audit_lean_kernel(root, run_kernel=check_lean),
        "registry_and_uq": audit_registry_and_uq(root, run_rust=check_rust),
        "citation_grounding": audit_citations(root),
        "method_code_alignment": audit_method_code_alignment(root),
        "sanitization_provenance": audit_sanitization_and_provenance(root),
    }
    passed = sum(1 for c in checks.values() if c.get("ok"))
    return {
        "ok": passed == len(checks),
        "score": f"{passed}/{len(checks)}",
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="5-Check Scientific Integrity Auditor for BioEM-RS")
    parser.add_argument("--root", default=None, help="Repository root (defaults to script parent)")
    parser.add_argument("--lean", action="store_true", help="Force live Lean 4 AxiomCheck kernel run")
    parser.add_argument("--rust", action="store_true", help="Also run cargo test --workspace --release")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON report")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parents[1]
    report = run_audit(root, check_lean=args.lean, check_rust=args.rust)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"BioEM-RS Integrity Audit: {report['score']} ({'PASS' if report['ok'] else 'FAIL'})")
        for name, res in report["checks"].items():
            tag = "PASS" if res.get("ok") else "FAIL"
            print(f"  [{tag}] {name}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
