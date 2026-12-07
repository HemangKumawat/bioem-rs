"""Thin Python bridge to the pure-Rust `libduneuro_amgx.so` GPU solver and declarative registry."""
from __future__ import annotations

from typing import Any

__all__ = ["AmgxSolver", "DEFAULT_AMGX_LIB", "DEFAULT_RUST_LIB", "SolveReport"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import amgx_backend

        return getattr(amgx_backend, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
