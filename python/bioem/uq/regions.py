"""Jacobian ellipsoids with variable-projection and scalar delta propagation.

Same equations as bioem.coverage_check.model.fisher / arms.evaluate.
The standalone implementation needs no benchmark or MNE installation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import solve_triangular
from scipy.stats import chi2

FloatArray = NDArray[np.float64]


def _array(value: ArrayLike, name: str) -> FloatArray:
    if np.iscomplexobj(value):
        raise ValueError(f"{name}: real finite values required")
    try:
        array = np.array(value, dtype=float, copy=True)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name}: real finite values required") from error
    if not np.isfinite(array).all():
        raise ValueError(f"{name}: real finite values required")
    return array


def _vector(value: ArrayLike, name: str, size: int) -> FloatArray:
    array = _array(value, name)
    if array.shape != (size,):
        raise ValueError(f"{name}: expected shape ({size},)")
    return array


def _scalar(value: ArrayLike, name: str) -> float:
    array = _array(value, name)
    if array.shape != ():
        raise ValueError(f"{name}: expected a finite scalar")
    return float(array)


def _positive(value: ArrayLike, name: str, size: int) -> FloatArray:
    array = _array(value, name)
    if array.shape != (size, size):
        raise ValueError(f"{name}: expected shape ({size}, {size})")
    scale = float(np.max(np.abs(array)))
    if not np.allclose(array, array.T, rtol=1e-12, atol=scale*1e-12):
        raise ValueError(f"{name}: symmetric matrix required")
    array = (array+array.T)/2
    eigenvalues = np.linalg.eigvalsh(array)
    if eigenvalues[0] <= eigenvalues[-1]*1e-12:
        raise ValueError(f"{name}: nonpositive or unidentifiable matrix")
    return array


@dataclass(frozen=True, init=False)
class Ellipsoid:
    """Position ellipsoid. Length/volume use the caller's coordinate units.

    ``axes`` are unit eigenvectors in columns; ``radii`` are semi-axis lengths.
    Covariance is a position covariance, before multiplication by chi-square.
    """

    center: FloatArray
    covariance: FloatArray
    confidence: float

    def __init__(self, center: ArrayLike, covariance: ArrayLike,
                 confidence: float = .95) -> None:
        center_array = _vector(center, "center", 3)
        covariance_array = _positive(covariance, "covariance", 3)
        confidence = _scalar(confidence, "confidence")
        if not 0 < confidence < 1:
            raise ValueError("confidence: expected a finite probability strictly between 0 and 1")
        center_array.setflags(write=False)
        covariance_array.setflags(write=False)
        object.__setattr__(self, "center", center_array)
        object.__setattr__(self, "covariance", covariance_array)
        object.__setattr__(self, "confidence", float(confidence))

    @property
    def cutoff(self) -> float:
        return float(chi2.ppf(self.confidence, 3))

    @property
    def axes(self) -> FloatArray:
        return np.linalg.eigh(self.covariance)[1]

    @property
    def radii(self) -> FloatArray:
        return np.sqrt(self.cutoff*np.linalg.eigvalsh(self.covariance))

    @property
    def volume(self) -> float:
        return float(4*np.pi/3*np.prod(self.radii))

    def distance_squared(self, position: ArrayLike) -> float:
        difference = _vector(position, "position", 3)-self.center
        return float(difference @ np.linalg.solve(self.covariance, difference))

    def contains(self, position: ArrayLike) -> bool:
        return self.distance_squared(position) <= self.cutoff


@dataclass(frozen=True)
class Regions:
    """Noise-only plug-in and inflated delta regions sharing a fitted centre."""

    plugin: Ellipsoid
    delta: Ellipsoid
    sensitivity: FloatArray


def confidence_regions(
    position: ArrayLike,
    position_jacobian: ArrayLike,
    conductivity_derivative: ArrayLike,
    conductivity_variance: float,
    *,
    moment_jacobian: ArrayLike | None = None,
    noise_covariance: ArrayLike | None = None,
    confidence: float = .95,
) -> Regions:
    """Propagate independent scalar calibration uncertainty at a dipole fit.

    Inputs are real sensor-signal derivatives evaluated at the same fit:
    ``position_jacobian`` is (n, 3), ``conductivity_derivative`` is (n,), and
    optional ``moment_jacobian`` is (n, k), 1 <= k <= 3. The latter profiles
    out the fitted moment (including rank-deficient spherical MEG moments).
    Without it the moment is treated as known. Noise covariance must be SPD;
    omission means inputs are already whitened with unit noise variance.
    Remove reference/projector null directions before calling this function.

    The scalar may be conductivity or log conductivity: derivative and
    variance MUST use the same parameterization. Position units are caller
    defined; sensitivity has position units per scalar-parameter unit.
    """
    position_array = _vector(position, "position", 3)
    jp = _array(position_jacobian, "position_jacobian")
    if jp.ndim != 2 or jp.shape[1] != 3 or jp.shape[0] < 3:
        raise ValueError("position_jacobian: expected shape (n >= 3, 3)")
    n = jp.shape[0]
    jk = _vector(conductivity_derivative, "conductivity_derivative", n)
    conductivity_variance = _scalar(conductivity_variance, "conductivity_variance")
    if conductivity_variance < 0:
        raise ValueError("conductivity_variance: finite nonnegative variance required")
    moment = None
    if moment_jacobian is not None:
        moment = _array(moment_jacobian, "moment_jacobian")
        if moment.ndim != 2 or moment.shape[0] != n or not 1 <= moment.shape[1] <= 3:
            raise ValueError("moment_jacobian: expected shape (n, 1..3)")
        if not np.any(moment):
            raise ValueError("moment_jacobian: no identifiable moment direction")
    if noise_covariance is not None:
        covariance = _positive(noise_covariance, "noise_covariance", n)
        lower = np.linalg.cholesky(covariance)
        jp = solve_triangular(lower, jp, lower=True)
        jk = solve_triangular(lower, jk, lower=True)
        if moment is not None:
            moment = solve_triangular(lower, moment, lower=True)
    if moment is not None:
        # Match the frozen benchmark's variable projection, not a full-rank
        # inverse of a moment block (radial spherical MEG can have rank two).
        u, singular, _ = np.linalg.svd(moment, full_matrices=False)
        u = u[:, singular > singular[0]*1e-10]
        jp = jp-u @ (u.T @ jp)
    information = _positive(jp.T @ jp, "position information", 3)
    covariance = np.linalg.inv(information)
    sensitivity = -covariance @ jp.T @ jk
    with np.errstate(over="raise", invalid="raise"):
        try:
            inflated = covariance+np.outer(sensitivity, sensitivity)*conductivity_variance
        except FloatingPointError as error:
            raise ValueError("calibration inflation overflow; rescale inputs") from error
    sensitivity.setflags(write=False)
    return Regions(Ellipsoid(position_array, covariance, confidence),
                   Ellipsoid(position_array, inflated, confidence), sensitivity)
