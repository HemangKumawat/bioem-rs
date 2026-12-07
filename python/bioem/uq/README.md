# bioem-uq

After calibrating skull conductivity, fixing its fitted value in a dipole
localization can make a nominal 95% region much too small. This standalone
research package returns a noise-only plug-in ellipsoid and a delta-method
ellipsoid carrying uncertainty from an **independent** calibration.
It does not fit the calibration or dipole. BSD-3; NumPy and SciPy are the only
runtime dependencies. Python is used instead of Rust because the consumer
ecosystem is MNE-Python; MNE itself is optional and is not installed by this package.

Plis et al. argued that “the uncertainties in the conductivity values should
be reflected in uncertainty in the source location estimates”
([2007, DOI 10.1088/0031-9155/52/17/014](https://doi.org/10.1088/0031-9155/52/17/014)).
Separate-calibration dipole regions were **not found in the sources checked**
in the lab's prior-art search; this is not a priority claim.

## Method

At the fitted position and moment, whiten the position signal Jacobian J,
moment lead A, and conductivity signal derivative k by the known sensor noise.
Profile the fitted moment out with P = I − A A⁺, giving C = (Jᵀ P J)⁻¹ and
s = −C Jᵀ P k. Return C for plug-in and C + s Var(c) sᵀ for delta; both have
the fitted centre and a χ²₃(confidence) threshold. This is first-order Gaussian
propagation of one independent calibration scalar, related to the linearized
noise regions of [Fuchs et al. 2004, DOI 10.1016/j.clinph.2004.01.019](https://doi.org/10.1016/j.clinph.2004.01.019)
and the conductivity-uncertainty question of Plis (above). It matches the
frozen benchmark's `model.fisher` / `arms.evaluate` equations. The replay
imports the original `arms.conditional`, `calibrate.fit`, and `model.derivatives`;
the standalone runtime has the direct Jacobian form and no benchmark dependency.
No GPL source or MNE private confidence implementation is copied or imported.

## Install and use

From anywhere, using the desired Python environment:

```bash
python -m pip install ./python/bioem/uq
```

With a fitted Cartesian dipole `position`, an n×3 position signal Jacobian,
an n-vector conductivity signal derivative, and n×3 moment leads:

```python
from bioem.uq import confidence_regions

regions = confidence_regions(
    position, position_jacobian, conductivity_signal_derivative,
    conductivity_variance=log_skull_sd**2,
    moment_jacobian=lead, noise_covariance=sensor_noise_covariance,
)
print(regions.plugin.volume, regions.delta.volume)
print(regions.delta.center, regions.delta.axes, regions.delta.radii)
print(regions.delta.contains(candidate_position))
```

The scalar can be conductivity in S/m or log conductivity: **the derivative
and variance must use the same parameterization**. Supply **variance**, not
standard deviation. If k is a derivative with respect to log conductivity,
use Var(log conductivity); do not substitute Var(conductivity). Calibration
uncertainty is a post-calibration estimate, not a population spread. Position,
Jacobian, moment and lead must use consistent units, frame and sensor order.
Positions may use metres or millimetres; radii use the same unit, volumes its
cube. MNE positions use metres and Cartesian moments use A·m.

`moment_jacobian` profiles a freely fitted moment; omit it only when the
moment is known/fixed or the supplied columns are already profiled.
Missing `noise_covariance` means **already whitened, unit-noise** inputs.
A supplied covariance must be symmetric positive definite. For EEG
reference/projector rank loss, apply the same rank-reducing whitener to every
input first, then omit noise covariance. No eigenvalue clipping or hidden
regularization rescues unidentifiable position information: it raises ValueError.

For a function `lead(position)` returning n×3 leads:

```python
from bioem.uq import from_forward

regions = from_forward(
    lead_function, position, moment, conductivity_lead_derivative,
    conductivity_variance=log_skull_sd**2,
    position_jacobian=position_signal_columns, whitener=whitener,
)
```

`conductivity_lead_derivative` is n×3 or a function returning that matrix at
the fit. For smooth lead functions, an explicit positive `position_step`
can replace `position_jacobian` to request central differences. The package
cannot validate that a chosen step, mesh or model is accurate.

For MNE input, pass a **single-location, free Cartesian-orientation** MNE
Forward as the first argument and provide position signal columns. Use
`mne.pick_channels_forward` / `mne.restrict_forward_to_stc` as appropriate
to retain the fitted source and channels, and `mne.convert_forward_solution`
with `surf_ori=False, force_fixed=False`. The source coordinate must match
the fit in the forward's frame; a whole source grid or fixed/surface-oriented
forward is refused. Column selection and whitening remain the caller's job.
The API consumes the fitted position and moment vectors, including vectors
extracted from a single time point of an MNE Dipole.

## MNE sample example (no notebook)

`examples/mne_sample_sphere.py` uses the cached public sample's auditory EEG
evoked data, a four-shell spherical model, and a single fitted dipole. It
computes log-skull and position differences and prints both regions. Its
illustrative skull estimate/uncertainty are **assumptions, not a calibration
of that subject**. It is a workflow example, not a coverage experiment.
It never downloads the multi-gigabyte sample automatically.

```bash
python ./python/bioem/uq/examples/mne_sample_sphere.py \
  --sample $BIOEM_DATA_ROOT/bioem-results/data/MNE-sample-data
```

[MNE Forward documentation](https://mne.tools/stable/generated/mne.make_forward_solution.html)
and [sample dataset API](https://mne.tools/stable/generated/mne.datasets.sample.data_path.html).

## Acceptance and reproduction

```bash
cd $BIOEM_REPO_ROOT
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_bioem.uq.py
.venv/bin/python scripts/check_bioem.uq_package.py
```

The acceptance gate replays **all 500 subjects** of registered EEG e3/s3
(eccentricity .85, SNR 30). Delta was **475/500 = 95.0%**, Wilson interval
**[.9272318388284524, .9659062547561506]**; plug-in was **143/500 = 28.6%**.
A small fixture contains fitted positions/moments and calibration log-skull
variance, not precomputed package covariances. Every subject's Jacobian is
recomputed by importing the frozen benchmark, and both regions are evaluated
through this package's public API. Distances, volumes and aggregate coverage
are checked against the original cell. The fixture receipt hashes inputs,
frozen code and fixture; no failed subjects are dropped.

Regenerate the fixture on ROG after copying this script into a dedicated
`$BIOEM_DATA_ROOT/bioem-results/bioem.uq/scripts/` directory. Use the original
coverage tree as PYTHONPATH; keep its sources and run unchanged:

```bash
df -h /srv
source $BIOEM_DATA_ROOT/bioem-results/bioem.uq/config/timeouts.env
# timeout-policy: T_EVAL — numerical replay is untimed, one BLAS thread.
export T_EVAL OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$BIOEM_DATA_ROOT/bioem-results/coverage_check/src
PY=$BIOEM_DATA_ROOT/bioem-results/reference_check/.venv/bin/python
PYBASE=$("$PY" -c 'import sys; print(sys.base_prefix)')
export LD_LIBRARY_PATH="$BIOEM_DATA_ROOT/opt/suitesparse-7.14.0/usr/lib:$PYBASE/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
systemd-run --user --scope -p MemoryMax=1G nice -n 19 \
  "$PY" \
  $BIOEM_DATA_ROOT/bioem-results/bioem.uq/scripts/bioem.uq_replay.py \
  --run $BIOEM_DATA_ROOT/bioem-results/coverage_check/runs/20261018-coverage-registered-v2 \
  --out $BIOEM_DATA_ROOT/bioem-results/bioem.uq/eeg_e3_s3.npz
```

The task-local `config/timeouts.env` is a copy of the harness policy at
`$HOME/.claude/lib/timeouts.env` on Hetzner; that home path is absent
on ROG. Copy it with the script before replay. Choose a fresh output name;
the script refuses to overwrite existing evidence. Fixture/code hashes and
exact commands are also in the handoff.

## Limits and derivative warning

**The region is only as honest as the Jacobian.** The lab's local-subtraction
FEM position columns jump when their patches rebind across element faces:
[doc 14](../../docs/bioem-results/14-jump-scan-result.md). Agreement between h
and h/2 is a stability diagnostic, **not an accuracy proof**: both can share
mesh bias. [Doc 20](../../docs/bioem-results/20-frozen-patch-result.md) shows
smooth frozen-patch/full-subtraction columns, but smoothness does not imply
accuracy. Fine-sphere MEG/EEG derivative-error p95 is local 9.50/2.42%,
primary frozen patch 2.43/1.15%, full subtraction 1.43/.29%; all methods'
coarse-sphere MEG fail the 5% accuracy gate. Respect validity masks, boundary
and tissue-interface exclusions, units and independent accuracy checks.
No validator in this package certifies the physical derivative.

Coverage validation is **spherical only**, **Gaussian/linearized**, and for
**one dipole and one independent skull-calibration scalar**. Calibration
and target data correlated or reused requires cross-covariance terms not
implemented here. Bias, scalp/CSF uncertainty, geometry/model error,
multimodal posteriors, multiple dipoles and boundary fits are not repaired
by rank-one inflation. [Doc 06](../../docs/bioem-results/06-coverage-result.md)
reports joint-data delta coverage as low as 81.2%; the method does not
restore nominal coverage everywhere. One successful cell is not a universal
guarantee. Spherical MEG conductivity independence must not be transferred
to realistic heads: [doc 17](../../docs/bioem-results/17-bem-skull-sensitivity-result.md)
finds head-dependent BEM sensitivity. No clinical validation or priority claim.

## Related work (the lab's checked sources)

1. **Plis et al. 2007**, [10.1088/0031-9155/52/17/014](https://doi.org/10.1088/0031-9155/52/17/014):
   probabilistic uncertain-conductivity forward models and Cramér–Rao bounds;
   recommends independent conductivity information, without a separate-calibration
   coverage test in the sources checked.
2. **Vorwerk et al. 2019**, [10.3389/fnins.2019.00531](https://doi.org/10.3389/fnins.2019.00531):
   polynomial-chaos propagation of literature conductivity ranges to P20/N20
   location spread, rather than coverage after calibration.
3. **Rimpiläinen et al. 2019**, [10.1016/j.neuroimage.2018.11.058](https://doi.org/10.1016/j.neuroimage.2018.11.058),
   and [2020, 10.1007/978-3-030-64610-3_114](https://doi.org/10.1007/978-3-030-64610-3_114):
   Bayesian approximation error over skull conductivity, reporting localization
   accuracy rather than calibrated regions.
4. **Fuchs et al. 2004**, [10.1016/j.clinph.2004.01.019](https://doi.org/10.1016/j.clinph.2004.01.019):
   linearized noise confidence ellipsoids with a fixed true head model (CURRY;
   patent US7840039).
5. **Software checked:** MNE-Python's private `_fit_confidence` is noise-only
   with conductivity fixed (BSD-3). Brainstorm displays imported Xfit confidence
   volumes ([tutorial](https://neuroimage.usc.edu/brainstorm/Tutorials/TutDipScan));
   the checked FieldTrip `ft_dipolefitting.m` whitens sensor noise. Both are GPL-3;
   neither is copied or vendored. Other functions and BESA were not exhaustively
   checked. These are scoped search findings, not absence proofs.

Local review only: no upload, posting or distribution has been performed.
