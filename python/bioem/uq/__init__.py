"""Calibrated single-dipole regions & L5 regime selection; NumPy/SciPy only, optional MNE."""
from .regions import Ellipsoid, Regions, confidence_regions
from .forward import from_forward
from .regime import MethodRecommendation, RegimeSpec, select_method

__all__ = [
    "Ellipsoid",
    "MethodRecommendation",
    "RegimeSpec",
    "Regions",
    "confidence_regions",
    "from_forward",
    "select_method",
]
__version__ = "0.1.0"
