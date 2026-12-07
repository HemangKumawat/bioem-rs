"""Forward-function and single-location Cartesian MNE Forward adapter."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .regions import FloatArray, Regions, _array, _scalar, _vector, confidence_regions

LeadFunction = Callable[[FloatArray], ArrayLike]


def from_forward(
    forward: LeadFunction | Mapping[str, Any],
    position: ArrayLike,
    moment: ArrayLike,
    conductivity_derivative: ArrayLike | LeadFunction,
    conductivity_variance: float,
    *,
    position_jacobian: ArrayLike | None = None,
    position_step: float | None = None,
    whitener: ArrayLike | None = None,
    confidence: float = .95,
) -> Regions:
    """Use a lead function ``L(position)`` or an MNE Forward at ONE location.

    Leads and conductivity lead derivatives have shape (n, 3); moment is a
    Cartesian 3-vector in matching units. A conductivity derivative function
    is evaluated at ``position``. Supply signal position columns (n, 3), or
    explicitly choose a positive central-difference step for a callable lead.
    A static MNE Forward always requires user-supplied position columns.
    MNE input must have free Cartesian orientation, source_rr matching the
    fit, and only one location. Extract/convert it using MNE public APIs.

    ``whitener`` may be rectangular to remove reference/projector null
    directions; it acts on ALL leads/columns in their input channel order.
    Without it the inputs must already be noise whitened. No MNE import is
    needed. This adapter fits neither the dipole nor the calibration.
    """
    p = _vector(position, "position", 3)
    q = _vector(moment, "moment", 3)
    if not np.any(q):
        raise ValueError("moment: a nonzero fitted moment is required")
    if callable(forward):
        lead = _array(forward(p.copy()), "forward")
    elif isinstance(forward, Mapping):
        try:
            if forward['nsource'] != 1 or forward['surf_ori']:
                raise ValueError("MNE Forward: one location and Cartesian free orientation required")
            source = _array(forward['source_rr'], "MNE source_rr")
            if source.shape != (1, 3) or not np.allclose(source[0], p, rtol=0, atol=1e-9):
                raise ValueError("MNE Forward: source_rr must match the fit in metres")
            lead = _array(forward['sol']['data'], "MNE forward")
        except KeyError as error:
            raise ValueError(f"MNE Forward: missing field {error}") from error
    else:
        raise ValueError("forward: expected a lead function or MNE Forward mapping")
    if lead.ndim != 2 or lead.shape[1] != 3 or lead.shape[0] < 3:
        raise ValueError("forward: expected a free-orientation (n >= 3, 3) lead matrix")
    if position_jacobian is None:
        if not callable(forward) or position_step is None:
            raise ValueError("supply position_jacobian, or a callable forward and positive position_step")
        position_step = _scalar(position_step, "position_step")
        if position_step <= 0:
            raise ValueError("position_step: expected a positive step")
        columns = []
        for step in np.eye(3)*position_step:
            plus = _array(forward(p+step), "forward(position+step)")
            minus = _array(forward(p-step), "forward(position-step)")
            if plus.shape != lead.shape or minus.shape != lead.shape:
                raise ValueError("forward: channel/orientation shape changed across position steps")
            columns.append((plus-minus) @ q/(2*position_step))
        jp = np.column_stack(columns)
    else:
        if position_step is not None:
            raise ValueError("choose position_jacobian or position_step, not both")
        jp = _array(position_jacobian, "position_jacobian")
        if jp.shape != lead.shape:
            raise ValueError("position_jacobian: expected signal columns of shape (n, 3)")
    derivative = conductivity_derivative(p.copy()) if callable(conductivity_derivative) else conductivity_derivative
    dk = _array(derivative, "conductivity lead derivative")
    if dk.shape != lead.shape:
        raise ValueError("conductivity lead derivative: expected shape (n, 3)")
    jk = dk @ q
    if whitener is not None:
        w = _array(whitener, "whitener")
        if w.ndim != 2 or w.shape[1] != lead.shape[0] or w.shape[0] < 3:
            raise ValueError("whitener: expected shape (retained channels >= 3, input channels)")
        jp, jk, lead = w @ jp, w @ jk, w @ lead
    return confidence_regions(p, jp, jk, conductivity_variance,
                              moment_jacobian=lead, confidence=confidence)
