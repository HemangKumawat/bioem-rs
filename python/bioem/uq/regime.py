"""Executable L5 Clinical & Experimental Regime -> Valid Method Decision Engine.

Compiles the verified L0-L5 research ontology (Lean 4 theorems + patched DUNEuro
MEG FEM + wwu_clean64 OPM/EEG calibration + bioem.uq UQ) into a zero-dependency
callable API and CLI.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from typing import Literal

Anatomy = Literal["adult", "pediatric", "skull_defect", "post_surgical"]
SourceRegime = Literal["superficial", "sulcal", "near_interface", "deep", "extended"]
Modality = Literal["eeg", "eeg_squid", "eeg_opm_rad", "eeg_opm_tan", "eeg_opm_tri"]
RankRegime = Literal["equal", "mixed"]
CalibrationMode = Literal["fixed", "independent", "joint"]

_VALID_ANATOMY = {"adult", "pediatric", "skull_defect", "post_surgical"}
_VALID_SOURCE = {"superficial", "sulcal", "near_interface", "deep", "extended"}
_VALID_MODALITY = {"eeg", "eeg_squid", "eeg_opm_rad", "eeg_opm_tan", "eeg_opm_tri"}
_VALID_RANK = {"equal", "mixed"}
_VALID_CALIBRATION = {"fixed", "independent", "joint"}


@dataclass(frozen=True)
class RegimeSpec:
    """Validated clinical/experimental regime input for L5 method selection."""

    anatomy: Anatomy = "adult"
    source: SourceRegime = "superficial"
    modality: Modality = "eeg_opm_tri"
    rank_regime: RankRegime = "equal"
    calibration: CalibrationMode = "independent"
    snr_db: float = 20.0

    def __post_init__(self) -> None:
        if self.anatomy not in _VALID_ANATOMY:
            raise ValueError(f"anatomy: expected one of {sorted(_VALID_ANATOMY)}")
        if self.source not in _VALID_SOURCE:
            raise ValueError(f"source: expected one of {sorted(_VALID_SOURCE)}")
        if self.modality not in _VALID_MODALITY:
            raise ValueError(f"modality: expected one of {sorted(_VALID_MODALITY)}")
        if self.rank_regime not in _VALID_RANK:
            raise ValueError(f"rank_regime: expected one of {sorted(_VALID_RANK)}")
        if self.calibration not in _VALID_CALIBRATION:
            raise ValueError(f"calibration: expected one of {sorted(_VALID_CALIBRATION)}")
        if isinstance(self.snr_db, bool) or not isinstance(self.snr_db, (int, float)):
            raise ValueError("snr_db: finite real number required")
        if not math.isfinite(float(self.snr_db)) or float(self.snr_db) <= 0:
            raise ValueError("snr_db: finite positive SNR in dB required")


@dataclass(frozen=True)
class MethodRecommendation:
    """Minimal valid method stack with quantified failure bounds and Lean provenance."""

    forward_model: str
    calibration_rule: str
    inverse_rule: str
    uq_rule: str
    downgrade_warnings: tuple[str, ...]
    lean_theorems: tuple[str, ...]
    evidence_status: str

    def to_dict(self) -> dict:
        d = asdict(self)
        d["downgrade_warnings"] = list(self.downgrade_warnings)
        d["lean_theorems"] = list(self.lean_theorems)
        return d


def select_method(spec: RegimeSpec) -> MethodRecommendation:
    """Return the minimal valid forward/calibration/inverse/UQ stack for ``spec``."""
    warnings: list[str] = []
    theorems: list[str] = ["WeakForm.weak_form_exists_unique"]
    statuses: list[str] = []

    # 1. Forward model (L1)
    needs_6c_fem = (
        spec.anatomy in {"pediatric", "skull_defect", "post_surgical"}
        or spec.source in {"near_interface", "deep"}
        or spec.modality in {"eeg_opm_tan", "eeg_opm_tri"}
    )
    if spec.source == "near_interface" and spec.modality != "eeg":
        forward_model = (
            "6-compartment FEM with patched MEG subtraction (fluxFromPatchVolume) "
            "or local subtraction lsub_ext4 with fixed intorder_meg_patch=20"
        )
        warnings.append(
            "Unpatched DUNEuro MEG restrict=false reaches 15%-882% error near CSF/GM; "
            "unpatched inverted (a/d)^2 quadrature reaches up to 73.7% on tangential OPM."
        )
        theorems.append("ForwardDerivatives.leadfield_hasFDerivAt")
        statuses.append("verified_1head")
    elif needs_6c_fem:
        forward_model = "6-compartment realistic FEM (CSF + compacta/spongiosa skull + scalp)"
        if spec.anatomy in {"pediatric", "skull_defect", "post_surgical"}:
            warnings.append(
                "3-shell BEM breaks on thin/pediatric skulls, burr holes, and post-surgical defects; "
                "multi-head FEM validation is still queued (open_multihead)."
            )
            statuses.append("open_multihead")
        else:
            statuses.append("verified_1head")
    else:
        forward_model = "3-shell BEM acceptable for superficial adult EEG/radial-MEG; verify with 6c FEM near interfaces"
        statuses.append("verified_1head")

    # 2. Calibration & sensor geometry (L2)
    if spec.modality == "eeg_opm_tri":
        calibration_rule = (
            "Joint EEG + triaxial OPM (~34 sites for k90) with multi-source pooling "
            "(superadditive whenever Dn1^-1 B1 != Dn2^-1 B2)"
        )
        warnings.append(
            "Downgrading to EEG-only requires ~10x more calibration trials (10-17.8x chair time); "
            "tangential OPM carries 1.51x outer-shell skull sensitivity (1.76x for deep sources)."
        )
        theorems.extend([
            "Nuisance.efficientInfo_superadditive",
            "Nuisance.efficientInfo_finset_sum_superadditive",
        ])
    elif spec.modality == "eeg_opm_tan":
        calibration_rule = (
            "Model tangential OPM outer-shell skull sensitivity explicitly in 6c FEM; "
            "prefer triaxial OPM + EEG for full-array calibration"
        )
        warnings.append(
            "Treating tangential OPM as skull-invariant misses 1.51x-1.76x outer-shell skull "
            "sensitivity (up to ~10%-14% fractional field shift on deep sources)."
        )
        theorems.append("Nuisance.efficientInfo_superadditive")
    elif spec.modality == "eeg_opm_rad":
        calibration_rule = "Joint EEG + radial OPM; upgrade to triaxial OPM for +1.35x median Fisher gain (64/64 sources)"
        theorems.append("Nuisance.efficientInfo_superadditive")
    elif spec.modality == "eeg_squid":
        calibration_rule = "Joint EEG + cryogenic SQUID (~148x Fisher gain over EEG-only in wwu_clean64)"
        theorems.append("Nuisance.efficientInfo_superadditive")
    else:
        calibration_rule = "EEG-only skull calibration (high nuisance coupling; ~10x more trials than EEG+OPM)"
        warnings.append("EEG-only skull calibration incurs ~10x trial overhead vs combined EEG+OPM.")
        theorems.append("Nuisance.crb_scalar_nuisance")

    # 3. Inverse rule (L3)
    if spec.rank_regime == "mixed":
        inverse_rule = "Pre-whiten C = rho * N^-1 and score with dofRv = rv / (m - rank(L))"
        warnings.append(
            "Raw rv or naive rv/rank(L) is provably biased toward higher-rank sites across mixed-rank scans."
        )
        theorems.extend([
            "MixedRank.mixed_rank_dof_unbiased",
            "MixedRank.mixed_rank_only_if",
            "MixedRank.raw_rv_strictly_biased_across_ranks",
        ])
        statuses.append("proved_lean4")
    elif spec.source == "extended":
        inverse_rule = "Extended-patch / distributed solver (do not collapse an extended patch to a single-dipole scan)"
        warnings.append("Single-dipole localization bias and coverage bounds do not cover extended cortical patches.")
        statuses.append("open_multihead")
    else:
        inverse_rule = "Pre-whitened dipole scan (equal-rank unbiased under C = rho * N^-1)"
        theorems.append("MixedRank.equal_rank_unbiased")
        statuses.append("proved_lean4")

    # 4. Uncertainty quantification (L3 / bioem.uq)
    if spec.calibration == "independent":
        uq_rule = "bioem.uq.confidence_regions delta-method ellipsoid (first-order independent scalar propagation)"
        warnings.append(
            "Noise-only plug-in ellipsoids collapse to ~28.6% coverage (vs 95.0% delta on registered spherical EEG)."
        )
        if spec.snr_db < 15.0:
            warnings.append(
                "Low SNR (<15 dB): linearized Wald/delta propagation can under-cover nonlinear posteriors; "
                "validate with conformal/bootstrap UQ."
            )
    elif spec.calibration == "joint":
        uq_rule = "Cross-covariance-aware / conformal UQ required (rank-one independent delta is insufficient)"
        warnings.append(
            "Joint/reused calibration-target data violates independence; independent delta drops as low as 81.2% coverage."
        )
    else:
        uq_rule = "Fixed-conductivity plug-in ellipsoid ONLY if skull uncertainty is negligible; otherwise calibrate"
        warnings.append(
            "Fixing an uncertain skull conductivity makes nominal 95% dipole ellipsoids severely anti-conservative (~28.6%)."
        )

    if "open_multihead" in statuses:
        overall = "open_multihead"
    elif statuses and all(s == "proved_lean4" for s in statuses):
        overall = "proved_lean4"
    else:
        overall = "verified_1head"

    return MethodRecommendation(
        forward_model=forward_model,
        calibration_rule=calibration_rule,
        inverse_rule=inverse_rule,
        uq_rule=uq_rule,
        downgrade_warnings=tuple(warnings),
        lean_theorems=tuple(dict.fromkeys(theorems)),
        evidence_status=overall,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="L5 EEG/MEG/OPM Regime -> Valid Method Engine")
    parser.add_argument("--anatomy", default="adult", choices=sorted(_VALID_ANATOMY))
    parser.add_argument("--source", default="superficial", choices=sorted(_VALID_SOURCE))
    parser.add_argument("--modality", default="eeg_opm_tri", choices=sorted(_VALID_MODALITY))
    parser.add_argument("--rank-regime", default="equal", choices=sorted(_VALID_RANK))
    parser.add_argument("--calibration", default="independent", choices=sorted(_VALID_CALIBRATION))
    parser.add_argument("--snr-db", type=float, default=20.0)
    args = parser.parse_args(argv)
    spec = RegimeSpec(
        anatomy=args.anatomy,
        source=args.source,
        modality=args.modality,
        rank_regime=args.rank_regime,
        calibration=args.calibration,
        snr_db=args.snr_db,
    )
    print(json.dumps(select_method(spec).to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
