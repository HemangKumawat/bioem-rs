"""Offscreen CLI and scientific invariant contract tests for `bioem`."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BIOEM = ROOT / "bin" / "bioem"


def _run_bioem(*args: str, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["BIOEM_ROOT"] = str(ROOT)
    env["PYTHONPATH"] = str(ROOT / "python")
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, str(BIOEM), *args],
        capture_output=True,
        text=True,
        env=env,
    )


class TestBioemCli(unittest.TestCase):
    def test_version_json(self) -> None:
        proc = _run_bioem("version", "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["name"], "bioem")
        self.assertEqual(data["version"], "0.1.0")

    def test_doctor_json(self) -> None:
        proc = _run_bioem("doctor", "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["ok"])
        self.assertTrue(data["python"]["modules"]["bioem.uq"])
        self.assertTrue(data["python"]["modules"]["bioem.registry"])
        self.assertIsNotNone(data["paths"]["registry"])
        self.assertIsNotNone(data["paths"]["lean"])

    def test_verify_python_json(self) -> None:
        proc = _run_bioem("verify", "--python", "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["ok"])
        self.assertEqual(data["checks"]["registry"]["errors"], [])
        self.assertGreaterEqual(data["checks"]["registry"]["studies"], 20)
        self.assertTrue(data["checks"]["bioem_uq"]["d_delta_le_d_plugin"])

    def test_audit_json(self) -> None:
        proc = _run_bioem("audit", "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["ok"], json.dumps(data, indent=2))
        self.assertEqual(data["score"], "5/5")
        self.assertEqual(data["checks"]["lean_kernel"]["audited_declarations"], 121)
        self.assertEqual(data["checks"]["citation_grounding"]["unresolved_citations"], [])
        self.assertEqual(data["checks"]["sanitization_provenance"]["leaks"], [])

    def test_regime_json(self) -> None:
        proc = _run_bioem(
            "regime",
            "--anatomy", "adult",
            "--source", "superficial",
            "--modality", "eeg_opm_tri",
            "--calibration", "independent",
            "--snr-db", "20",
            "--json",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["ok"])
        rec = data["recommendation"]
        self.assertIn(rec["evidence_status"], {"proved_lean4", "verified_1head"})
        self.assertGreaterEqual(len(rec["lean_theorems"]), 3)

    def test_ellipsoid_happy_and_adversarial(self) -> None:
        # Deterministic well-conditioned 24x3 position Jacobian, rank-2 moment Jacobian,
        # and conductivity derivative (zero external dependency in test harness itself).
        jp = [
            [math.sin(0.31 * i + 0.1), math.cos(0.47 * i + 0.2), math.sin(0.73 * i + 0.5)]
            for i in range(24)
        ]
        jm = [
            [math.cos(0.19 * i + 0.3), math.sin(0.59 * i + 0.7)]
            for i in range(24)
        ]
        jk = [math.sin(0.41 * i + 0.9) + 0.5 * math.cos(0.23 * i) for i in range(24)]
        payload = {
            "position": [0.01, -0.02, 0.05],
            "position_jacobian": jp,
            "moment_jacobian": jm,
            "conductivity_derivative": jk,
            "conductivity_variance": 0.09,
            "confidence": 0.95,
        }
        with tempfile.TemporaryDirectory() as td:
            in_file = Path(td) / "fit.json"
            in_file.write_text(json.dumps(payload), encoding="utf-8")
            proc = _run_bioem("ellipsoid", "--input", str(in_file), "--json")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out = json.loads(proc.stdout)
            self.assertTrue(out["ok"])
            self.assertGreater(out["volume_ratio"], 1.0)
            self.assertEqual(len(out["delta"]["radii"]), 3)

            # Adversarial: negative conductivity variance must fail cleanly with exit 1 on stderr.
            bad_payload = dict(payload)
            bad_payload["conductivity_variance"] = -0.1
            bad_file = Path(td) / "bad.json"
            bad_file.write_text(json.dumps(bad_payload), encoding="utf-8")
            bad_proc = _run_bioem("ellipsoid", "--input", str(bad_file), "--json")
            self.assertEqual(bad_proc.returncode, 1)
            self.assertIn("error:", bad_proc.stderr)

    def test_ellipsoid_missing_file_fails_nonzero(self) -> None:
        proc = _run_bioem("ellipsoid", "--input", "/nonexistent/bioem_missing.json", "--json")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("error:", proc.stderr)

    def test_skill_install_into_tempdir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "bioem-skill"
            proc = _run_bioem("skill", "install", "--dest", str(dest), "--json")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads(proc.stdout)
            installed = Path(data["installed"])
            self.assertTrue(installed.is_file())
            self.assertIn("name: bioem", installed.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
