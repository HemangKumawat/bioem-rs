#!/usr/bin/env python3
"""BioEM-RS 4-Target Symbolic Spec Compiler (Lanyon-style correctness-by-construction).

Compiles `specs/bioem_kernels.py` (ONE single SymPy symbolic AST) deterministically into
FOUR byte-locked targets:

  1. Lean 4 + Mathlib  -> docs/open-problems/lean/EegOpenProblems/GeneratedKernels.lean
  2. Pure Rust         -> workbench/crates/duneuro-amgx/src/generated_kernels.rs
  3. Python            -> src/wolters_lab/duneuro_gpu/generated_laws.py
  4. LaTeX             -> thesis/generated_equations.tex

Usage:
  .venv/bin/python3 scripts/compile_bioem_spec.py --write
  .venv/bin/python3 scripts/compile_bioem_spec.py --check   # exits 1 on ANY drift
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import sympy as sp

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from specs.bioem_kernels import ALL_SPECS, KernelSpec, Precondition  # noqa: E402

SPEC_PATH = REPO_ROOT / "specs" / "bioem_kernels.py"
_IS_PUBLIC_RELEASE = (REPO_ROOT / "lean" / "EegOpenProblems").is_dir() and (REPO_ROOT / "python" / "bioem").is_dir()
OUT_LEAN = (
    REPO_ROOT / "lean" / "EegOpenProblems" / "GeneratedKernels.lean"
    if _IS_PUBLIC_RELEASE
    else REPO_ROOT / "docs" / "open-problems" / "lean" / "EegOpenProblems" / "GeneratedKernels.lean"
)
OUT_RUST = REPO_ROOT / "workbench" / "crates" / "duneuro-amgx" / "src" / "generated_kernels.rs"
OUT_PY = (
    REPO_ROOT / "python" / "bioem" / "generated_laws.py"
    if _IS_PUBLIC_RELEASE
    else REPO_ROOT / "src" / "wolters_lab" / "duneuro_gpu" / "generated_laws.py"
)
OUT_TEX = REPO_ROOT / "thesis" / "generated_equations.tex"


def _spec_sha256() -> str:
    return hashlib.sha256(SPEC_PATH.read_bytes()).hexdigest()


def _pascal(snake: str) -> str:
    return "".join(part.capitalize() for part in snake.split("_"))


# ---------------------------------------------------------------------------
# Recursive SymPy AST -> Target Language Emitters (Zero Regex Hacking)
# ---------------------------------------------------------------------------
def _emit_expr(expr: sp.Expr, lang: str) -> str:
    """Deterministically compile a SymPy real-arithmetic expression to `lean`, `rust`, or `python`."""
    if isinstance(expr, sp.Symbol):
        return expr.name
    if isinstance(expr, sp.Integer):
        val = int(expr)
        if lang == "rust":
            return f"({val}.0_f64)" if val < 0 else f"{val}.0_f64"
        if lang == "python":
            return f"({val}.0)" if val < 0 else f"{val}.0"
        return f"({val} : ℝ)" if val < 0 else f"({val} : ℝ)"
    if isinstance(expr, sp.Rational):
        p, q = int(expr.p), int(expr.q)
        if lang == "rust":
            return f"({p}.0_f64 / {q}.0_f64)"
        if lang == "python":
            return f"({p}.0 / {q}.0)"
        return f"(({p} : ℝ) / ({q} : ℝ))"
    if isinstance(expr, sp.Float):
        s = repr(float(expr))
        return f"{s}_f64" if lang == "rust" else s
    if isinstance(expr, sp.Add):
        parts = [_emit_expr(a, lang) for a in expr.args]
        return "(" + " + ".join(parts) + ")"
    if isinstance(expr, sp.Mul):
        num_factors: list[sp.Expr] = []
        den_factors: list[sp.Expr] = []
        sign = 1
        for a in expr.args:
            if a == sp.Integer(-1):
                sign = -sign
            elif isinstance(a, sp.Rational) and not isinstance(a, sp.Integer):
                p, q = int(a.p), int(a.q)
                if p < 0:
                    sign = -sign
                    p = -p
                if p != 1:
                    num_factors.append(sp.Integer(p))
                if q != 1:
                    den_factors.append(sp.Integer(q))
            elif isinstance(a, sp.Pow) and isinstance(a.exp, sp.Integer) and int(a.exp) < 0:
                pos_exp = -int(a.exp)
                den_factors.append(a.base if pos_exp == 1 else sp.Pow(a.base, sp.Integer(pos_exp)))
            else:
                num_factors.append(a)
        if not num_factors:
            num_s = _emit_expr(sp.Integer(1), lang)
        elif len(num_factors) == 1:
            num_s = _emit_expr(num_factors[0], lang)
        else:
            num_s = "(" + " * ".join(_emit_expr(f, lang) for f in num_factors) + ")"
        if den_factors:
            if len(den_factors) == 1:
                den_s = _emit_expr(den_factors[0], lang)
            else:
                den_s = "(" + " * ".join(_emit_expr(f, lang) for f in den_factors) + ")"
            body = f"({num_s} / {den_s})"
        else:
            body = num_s
        return f"(-{body})" if sign < 0 else body
    if isinstance(expr, sp.Pow):
        base, exp = expr.args
        if isinstance(exp, sp.Integer):
            e = int(exp)
            if e == 0:
                return _emit_expr(sp.Integer(1), lang)
            if e == 1:
                return _emit_expr(base, lang)
            if e < 0:
                pos = _emit_expr(sp.Pow(base, sp.Integer(-e)), lang)
                one = _emit_expr(sp.Integer(1), lang)
                return f"({one} / {pos})"
            b = _emit_expr(base, lang)
            if lang == "rust":
                if e == 2:
                    return f"({b} * {b})"
                return f"({b}).powi({e})"
            if lang == "python":
                return f"({b} ** {e})"
            return f"({b} ^ {e})"
        raise ValueError(f"Unsupported non-integer exponent in symbolic kernel: {expr}")
    raise ValueError(f"Unsupported SymPy AST node {type(expr).__name__}: {expr}")


def _emit_precond(pc: Precondition, lang: str) -> str:
    lhs = _emit_expr(pc.lhs, lang)
    rhs = _emit_expr(pc.rhs, lang)
    return f"({lhs} {pc.op} {rhs})"


# ---------------------------------------------------------------------------
# Target 1: Lean 4 + Mathlib (`GeneratedKernels.lean`)
# ---------------------------------------------------------------------------
def render_lean(spec_sha: str) -> str:
    lines: list[str] = [
        "import Mathlib.Tactic",
        "",
        "set_option linter.style.longLine false",
        "",
        "/-!",
        "# Auto-Generated BioEM-RS Algebraic Kernels & Machine-Checked Laws",
        "",
        f"AUTO-GENERATED FROM `specs/bioem_kernels.py` (SHA-256: `{spec_sha}`).",
        "DO NOT EDIT BY HAND — run `python3 scripts/compile_bioem_spec.py --write`.",
        "",
        "Lanyon-style single-source compilation: the exact same SymPy AST emits:",
        "1. This Lean 4 + Mathlib module (`GeneratedKernels.lean`),",
        "2. Pure Rust kernels (`workbench/crates/duneuro-amgx/src/generated_kernels.rs`),",
        "3. Python laws (`src/wolters_lab/duneuro_gpu/generated_laws.py`), and",
        "4. Thesis LaTeX equations (`thesis/generated_equations.tex`).",
        "-/",
        "",
        "namespace EegOpenProblems.GeneratedKernels",
        "",
    ]
    for spec in ALL_SPECS:
        sname = _pascal(spec.id) + "Out"
        params_sig = " ".join(f"({p.name} : ℝ)" for p in spec.params)
        lines.append(f"/-! ## {spec.title} -/")
        lines.append("")
        lines.append(f"structure {sname} where")
        for fld in spec.fields:
            lines.append(f"  {fld.name} : ℝ")
        lines.append("")
        lines.append(f"noncomputable def {spec.id} {params_sig} : {sname} :=")
        lines.append("  {")
        for fld in spec.fields:
            expr_s = _emit_expr(fld.expr, "lean")
            lines.append(f"    {fld.name} := {expr_s}")
        lines.append("  }")
        lines.append("")
        for thm in spec.lean_theorems:
            lines.append(thm.strip())
            lines.append("")
    lines.append("end EegOpenProblems.GeneratedKernels")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Target 2: Pure Rust (`workbench/crates/duneuro-amgx/src/generated_kernels.rs`)
# ---------------------------------------------------------------------------
def render_rust(spec_sha: str) -> str:
    lines: list[str] = [
        f"//! AUTO-GENERATED FROM `specs/bioem_kernels.py` (SHA-256: `{spec_sha}`).",
        "//!",
        "//! DO NOT EDIT BY HAND — regenerate with:",
        "//!   `.venv/bin/python3 scripts/compile_bioem_spec.py --write`",
        "//!",
        "//! Every algebraic formula and parameter-validity guard below is compiled from the",
        "//! exact same symbolic SymPy AST as `EegOpenProblems.GeneratedKernels` (Lean 4),",
        "//! `wolters_lab.duneuro_gpu.generated_laws` (Python), and `thesis/generated_equations.tex`.",
        "",
        "#![allow(",
        "    clippy::too_many_arguments,",
        "    clippy::excessive_precision,",
        "    clippy::unnecessary_cast,",
        "    clippy::doc_markdown,",
        "    clippy::similar_names,",
        "    clippy::unreadable_literal,",
        '    reason = "Machine-generated symbolic kernels compiled from specs/bioem_kernels.py"',
        ")]",
        "",
    ]
    for spec in ALL_SPECS:
        sname = _pascal(spec.id) + "Out"
        params_sig = ", ".join(f"{p.name}: f64" for p in spec.params)
        lines.append(f"/// {spec.title}.")
        lines.append(f"/// {spec.doc}")
        lines.append("#[derive(Debug, Clone, Copy, PartialEq)]")
        lines.append(f"pub struct {sname} {{")
        for fld in spec.fields:
            lines.append(f"    /// Symbolic output `{fld.name}` compiled from `specs/bioem_kernels.py`.")
            lines.append(f"    pub {fld.name}: f64,")
        lines.append("}")
        lines.append("")
        # Runtime precondition validator (matches Lean hypotheses + finiteness)
        finite_terms = [f"{p.name}.is_finite()" for p in spec.params]
        cond_terms = finite_terms + [_emit_precond(pc, "rust") for pc in spec.preconditions]
        lines.append(f"/// Runtime domain & finiteness precondition guard for `{spec.id}`.")
        lines.append("#[inline]")
        lines.append("#[must_use]")
        lines.append(f"pub fn {spec.id}_params_valid({params_sig}) -> bool {{")
        lines.append("    " + " && ".join(cond_terms))
        lines.append("}")
        lines.append("")
        lines.append(f"/// Evaluates `{spec.id}` from the verified single-source symbolic AST.")
        lines.append("#[inline]")
        lines.append("#[must_use]")
        lines.append(f"pub fn {spec.id}({params_sig}) -> {sname} {{")
        lines.append(f"    {sname} {{")
        for fld in spec.fields:
            expr_s = _emit_expr(fld.expr, "rust")
            lines.append(f"        {fld.name}: {expr_s},")
        lines.append("    }")
        lines.append("}")
        lines.append("")

    # Focused convenience helper for cem.rs (uses the exact generated kernel!)
    lines.extend([
        "/// Convenience wrapper returning `(diag_v, off_v, coup_v, edof_v)` for `cem.rs`",
        "/// directly from the Lean-verified `cem_triangle_mass` kernel.",
        "#[inline]",
        "#[must_use]",
        "pub fn cem_triangle_mass_entries(area: f64, z_ohm_mm2: f64) -> (f64, f64, f64, f64) {",
        "    let out = cem_triangle_mass(area, z_ohm_mm2, 0.0, 0.0, 0.0, 0.0);",
        "    (out.diag_v, out.off_v, out.coup_v, out.edof_v)",
        "}",
        "",
        "#[cfg(test)]",
        "mod tests {",
        "    use super::*;",
        "",
        "    #[test]",
        "    fn generated_cem_triangle_conservation_and_spd() {",
        "        assert!(cem_triangle_mass_params_valid(2.5, 1.2, 0.3, -0.4, 0.7, 0.1));",
        "        assert!(!cem_triangle_mass_params_valid(2.5, 0.0, 0.0, 0.0, 0.0, 0.0));",
        "        let r = cem_triangle_mass(2.5, 1.2, 0.3, -0.4, 0.7, 0.1);",
        "        assert!((r.diag_v + 2.0 * r.off_v + r.coup_v).abs() < 1e-15);",
        "        assert!((3.0 * r.coup_v + r.edof_v).abs() < 1e-15);",
        "        assert!(r.energy > 0.0);",
        "        let r_const = cem_triangle_mass(2.5, 1.2, 0.5, 0.5, 0.5, 0.5);",
        "        assert!(r_const.energy.abs() < 1e-15);",
        "    }",
        "",
        "    #[test]",
        "    fn generated_aniso_lsub_charge_neutrality_and_reciprocity() {",
        "        let g0 = [0.2, -0.1, 0.4];",
        "        let g1 = [-0.5, 0.3, -0.2];",
        "        let g2 = [0.1, 0.2, -0.5];",
        "        let g3 = [-(g0[0] + g1[0] + g2[0]), -(g0[1] + g1[1] + g2[1]), -(g0[2] + g1[2] + g2[2])];",
        "        let mut sum_rhs = 0.0;",
        "        for g in [g0, g1, g2, g3] {",
        "            sum_rhs += aniso_lsub_transition_node(",
        "                0.42, 0.05, -0.03, 0.14, 0.02, 0.11,",
        "                g[0], g[1], g[2], 1.3, -0.7, 0.9, 0.241,",
        "            ).rhs_k;",
        "        }",
        "        assert!(sum_rhs.abs() < 1e-14);",
        "        let a = aniso_lsub_transition_node(0.42, 0.05, -0.03, 0.14, 0.02, 0.11, 0.2, -0.1, 0.4, 1.3, -0.7, 0.9, 0.241);",
        "        let b = aniso_lsub_transition_node(0.42, 0.05, -0.03, 0.14, 0.02, 0.11, 1.3, -0.7, 0.9, 0.2, -0.1, 0.4, 0.241);",
        "        assert!((a.rhs_k - b.rhs_k).abs() < 1e-15);",
        "    }",
        "",
        "    #[test]",
        "    fn generated_meg_gauss_curl_antisymmetry_and_homogeneity() {",
        "        let f1 = meg_gauss_curl_face_flux(1.79, 0.33, 0.5, 1.0 / 0.33, 0.0, 0.0, 1.0, 0.2, -0.3, 0.4);",
        "        let f2 = meg_gauss_curl_face_flux(1.79, 0.33, 0.5, 1.0 / 0.33, 0.0, 0.0, -1.0, 0.2, -0.3, 0.4);",
        "        assert!((f1.jx + f2.jx).abs() < 1e-15 && (f1.jy + f2.jy).abs() < 1e-15 && (f1.jz + f2.jz).abs() < 1e-15);",
        "        let f_scaled = meg_gauss_curl_face_flux(7.0 * 1.79, 7.0 * 0.33, 0.5, 1.0 / (7.0 * 0.33), 0.0, 0.0, 1.0, 0.2, -0.3, 0.4);",
        "        assert!((f1.jx - f_scaled.jx).abs() < 1e-14 && (f1.jy - f_scaled.jy).abs() < 1e-14);",
        "    }",
        "",
        "    #[test]",
        "    fn generated_rc_units_and_sobol_shift_invariance() {",
        "        let rc = capacitive_rc_compliance(10.0, 12566.37, 50e-6, 4.2, -3.1);",
        "        let rc_shifted = capacitive_rc_compliance(10.0, 12566.37, 50e-6, 4.2 + 99.0, -3.1 + 99.0);",
        "        assert!(rc.z_abs_sq < 100.0);",
        "        assert!((rc.v_pair_sq - rc_shifted.v_pair_sq).abs() < 1e-12);",
        "        let du = dimensional_eeg_units(0.33, 0.00033);",
        "        assert!((du.eeg_scale_sm - du.eeg_scale_smm).abs() < 1e-9);",
        "        let u1 = uq_sobol_and_evoked_laws(1.02, 0.99, 1.00, 1.05, 4.0, 100.0);",
        "        let u2 = uq_sobol_and_evoked_laws(101.02, 100.99, 101.00, 101.05, 4.0, 100.0);",
        "        assert!((u1.owen_first_term - u2.owen_first_term).abs() < 1e-11);",
        "        assert!((u1.jansen_total_term - u2.jansen_total_term).abs() < 1e-11);",
        "        assert!(u1.evoked_var <= 4.0);",
        "    }",
        "}",
        "",
    ])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Target 3: Python (`src/wolters_lab/duneuro_gpu/generated_laws.py`)
# ---------------------------------------------------------------------------
def render_python(spec_sha: str) -> str:
    lines: list[str] = [
        f'"""AUTO-GENERATED FROM `specs/bioem_kernels.py` (SHA-256: `{spec_sha}`).',
        "",
        "DO NOT EDIT BY HAND — regenerate with:",
        "  .venv/bin/python3 scripts/compile_bioem_spec.py --write",
        "",
        "Compiled from the exact same symbolic SymPy AST as:",
        "  - Lean 4: `docs/open-problems/lean/EegOpenProblems/GeneratedKernels.lean`",
        "  - Rust:   `workbench/crates/duneuro-amgx/src/generated_kernels.rs`",
        "  - LaTeX:  `thesis/generated_equations.tex`",
        '"""',
        "from __future__ import annotations",
        "",
        "from dataclasses import dataclass",
        "import math",
        "",
        f'SPEC_SHA256 = "{spec_sha}"',
        "",
    ]
    for spec in ALL_SPECS:
        sname = _pascal(spec.id) + "Out"
        params_sig = ", ".join(f"{p.name}: float" for p in spec.params)
        lines.append("@dataclass(frozen=True)")
        lines.append(f"class {sname}:")
        lines.append(f'    """{spec.title}."""')
        lines.append("")
        for fld in spec.fields:
            lines.append(f"    {fld.name}: float")
        lines.append("")
        finite_terms = [f"math.isfinite({p.name})" for p in spec.params]
        cond_terms = finite_terms + [_emit_precond(pc, "python") for pc in spec.preconditions]
        lines.append(f"def {spec.id}_params_valid({params_sig}) -> bool:")
        lines.append(f'    """Runtime domain & finiteness precondition guard for `{spec.id}`."""')
        lines.append("    return bool(" + " and ".join(cond_terms) + ")")
        lines.append("")
        lines.append(f"def {spec.id}({params_sig}) -> {sname}:")
        lines.append(f'    """{spec.doc}"""')
        lines.append(f"    return {sname}(")
        for fld in spec.fields:
            expr_s = _emit_expr(fld.expr, "python")
            lines.append(f"        {fld.name}={expr_s},")
        lines.append("    )")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Target 4: LaTeX (`thesis/generated_equations.tex`)
# ---------------------------------------------------------------------------
LATEX_NAME_BY_SYM: dict[str, str] = {
    "area": r"A_T",
    "z_ohm": r"z_\ell",
    "omega": r"\omega",
    "tau": r"\tau",
    "u0": r"u_0",
    "u1": r"u_1",
    "u2": r"u_2",
    "u_e": r"U_\ell",
    "txx": r"\Sigma_{xx}",
    "txy": r"\Sigma_{xy}",
    "txz": r"\Sigma_{xz}",
    "tyy": r"\Sigma_{yy}",
    "tyz": r"\Sigma_{yz}",
    "tzz": r"\Sigma_{zz}",
    "gx": r"g_{k,x}",
    "gy": r"g_{k,y}",
    "gz": r"g_{k,z}",
    "fx": r"F_x",
    "fy": r"F_y",
    "fz": r"F_z",
    "inv_4pi_sig": r"\frac{1}{4\pi\sigma^\infty}",
    "sig_k": r"\sigma_K",
    "sig_inf": r"\sigma^\infty",
    "chi": r"\chi",
    "u_inf": r"u^\infty",
    "etax": r"\eta_x",
    "etay": r"\eta_y",
    "etaz": r"\eta_z",
    "kx": r"K_{c,x}",
    "ky": r"K_{c,y}",
    "kz": r"K_{c,z}",
    "u_a": r"U_a",
    "u_b": r"U_b",
    "sigma_sm": r"\sigma_{\mathrm{S/m}}",
    "sigma_smm": r"\sigma_{\mathrm{S/mm}}",
    "var_trial": r"\sigma_{\mathrm{trial}}^2",
    "nave": r"N_{\mathrm{ave}}",
    "f_a": r"f_A",
    "f_b": r"f_B",
    "f_b_bar": r"\bar{f}_B",
    "f_abi": r"f_{AB}^{(i)}",
}


def render_latex(spec_sha: str) -> str:
    sym_map = {sp.Symbol(k, real=True): v for k, v in LATEX_NAME_BY_SYM.items()}
    lines: list[str] = [
        f"% AUTO-GENERATED FROM specs/bioem_kernels.py (SHA-256: {spec_sha})",
        "% DO NOT EDIT BY HAND — regenerate with:",
        "%   .venv/bin/python3 scripts/compile_bioem_spec.py --write",
        "% Every macro below is emitted directly from the exact same symbolic SymPy AST",
        "% that compiles to Lean 4 (GeneratedKernels.lean), Rust (generated_kernels.rs),",
        "% and Python (generated_laws.py).",
        "",
        f"\\newcommand{{\\BioemSpecShaShort}}{{{spec_sha[:12]}}}",
        f"\\newcommand{{\\BioemSpecKernelCount}}{{{len(ALL_SPECS)}}}",
        f"\\newcommand{{\\BioemSpecTheoremCount}}{{{sum(len(s.lean_theorems) for s in ALL_SPECS)}}}",
        "",
    ]
    for spec in ALL_SPECS:
        lines.append(f"% --- {spec.title} ---")
        for fld in spec.fields:
            suffix = _pascal(fld.name)
            if not suffix.isalpha():
                raise ValueError(f"LaTeX macro suffix must be letters-only (no digits): {spec.id}.{fld.name}")
            macro = f"\\{spec.latex_macro}{suffix}"
            rhs_tex = sp.latex(fld.expr, symbol_names=sym_map)
            lines.append(f"\\newcommand{{{macro}}}{{{fld.latex_lhs} = {rhs_tex}}}")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Compile BioEM symbolic specs to Lean 4, Rust, Python, and LaTeX.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="Write all 4 generated targets to disk.")
    mode.add_argument("--check", action="store_true", help="Fail closed (exit 1) if any generated target drifted.")
    args = ap.parse_args()

    spec_sha = _spec_sha256()
    outputs: list[tuple[Path, str]] = [
        (OUT_LEAN, render_lean(spec_sha)),
        (OUT_RUST, render_rust(spec_sha)),
        (OUT_PY, render_python(spec_sha)),
    ]
    if not _IS_PUBLIC_RELEASE or OUT_TEX.is_file():
        outputs.append((OUT_TEX, render_latex(spec_sha)))

    if args.write:
        for path, text in outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            print(f"[write] {path.relative_to(REPO_ROOT)} ({len(text)} bytes)")
        n_thms = sum(len(s.lean_theorems) for s in ALL_SPECS)
        print(f"COMPILED {len(ALL_SPECS)} kernels / {n_thms} Lean 4 theorems (spec sha256={spec_sha[:12]})")
        return 0

    drifted: list[str] = []
    for path, expected in outputs:
        if not path.is_file():
            drifted.append(f"MISSING: {path.relative_to(REPO_ROOT)}")
        else:
            actual = path.read_text(encoding="utf-8")
            if actual != expected:
                drifted.append(f"DRIFTED: {path.relative_to(REPO_ROOT)}")
    if drifted:
        for msg in drifted:
            print(f"[FAIL] {msg}", file=sys.stderr)
        print("Run `.venv/bin/python3 scripts/compile_bioem_spec.py --write` to re-sync all 4 targets.", file=sys.stderr)
        return 1

    n_thms = sum(len(s.lean_theorems) for s in ALL_SPECS)
    print(f"[PASS] All {len(outputs)} generated targets byte-locked to specs/bioem_kernels.py ({len(ALL_SPECS)} kernels, {n_thms} theorems, sha256={spec_sha[:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
