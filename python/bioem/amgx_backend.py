"""Thin Python shim around the pure-Rust `libduneuro_amgx.so` GPU solver library.

All heavy work — NVIDIA AMGX FFI (`AMGX_mode_dDDI` FP64), `fixFirstDOF` CSR pinning,
parallel affine compartment assembly `K(sigma) = sum_c sigma_c K^(c)`, multi-threaded
FP64 CPU true-residual verification, and ROG `resourced` cooperative-yield/heartbeat
handling — runs natively in pure Rust (`workbench/crates/duneuro-amgx`).
"""
from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

def _resolve_default_lib(env_var: str, host_key: str, fallback_soname: str) -> str:
    """Resolve library path: explicit env var -> host registry -> portable soname."""
    override = os.environ.get(env_var)
    if override:
        return override
    try:
        from .registry import load_host

        host = load_host()
        candidate = host.paths.get(host_key)
        if candidate:
            return candidate
    except FileNotFoundError:
        return fallback_soname
    except (KeyError, ValueError) as exc:
        print(
            f"[amgx_backend] registry host lookup failed for '{host_key}': {exc}; falling back to {fallback_soname}",
            file=sys.stderr,
        )
    return fallback_soname


DEFAULT_RUST_LIB = _resolve_default_lib(
    "DUNEURO_AMGX_RUST_LIB", "rust_amgx_lib", "libduneuro_amgx.so"
)
DEFAULT_AMGX_LIB = _resolve_default_lib(
    "AMGX_LIB_PATH", "amgx_lib", "libamgxsh.so"
)
RESOURCED_YIELD_EXIT_CODE = 75


class _CAmgxOptions(ctypes.Structure):
    _fields_ = [
        ("tol", ctypes.c_double),
        ("max_true_rel", ctypes.c_double),
        ("max_iters", ctypes.c_int32),
        ("pin_first_dof", ctypes.c_int32),
        ("check_true_residual", ctypes.c_int32),
        ("preset_cstr", ctypes.c_char_p),
        ("lib_path_cstr", ctypes.c_char_p),
    ]


class _CAmgxReport(ctypes.Structure):
    _fields_ = [
        ("setup_seconds", ctypes.c_double),
        ("pure_gpu_seconds", ctypes.c_double),
        ("verify_seconds", ctypes.c_double),
        ("max_true_rel_residual", ctypes.c_double),
        ("max_iterations", ctypes.c_int32),
        ("total_iterations", ctypes.c_int32),
    ]


@dataclass
class SolveReport:
    n_rhs: int
    setup_seconds: float
    solve_seconds: float
    verify_seconds: float
    total_iterations: int
    max_iterations: int
    max_true_rel_residual: float
    preset: str


_RUST_LIB: Optional[ctypes.CDLL] = None


def _load_rust_lib(rust_lib_path: str = DEFAULT_RUST_LIB) -> ctypes.CDLL:
    global _RUST_LIB
    if _RUST_LIB is None:
        if ("/" in rust_lib_path or os.sep in rust_lib_path) and not Path(rust_lib_path).is_file():
            raise FileNotFoundError(f"Rust libduneuro_amgx.so not found: {rust_lib_path}")
        lib = ctypes.CDLL(rust_lib_path)
        vp = ctypes.c_void_p
        sz = ctypes.c_size_t
        pi32 = ctypes.POINTER(ctypes.c_int32)
        pf64 = ctypes.POINTER(ctypes.c_double)
        ppf64 = ctypes.POINTER(pf64)

        lib.duneuro_amgx_create.argtypes = [
            sz, sz, pi32, pi32, pf64, ctypes.POINTER(_CAmgxOptions)
        ]
        lib.duneuro_amgx_create.restype = vp

        lib.duneuro_amgx_update_values.argtypes = [vp, sz, pf64, pf64]
        lib.duneuro_amgx_update_values.restype = ctypes.c_int

        lib.duneuro_amgx_update_affine.argtypes = [vp, sz, pf64, ppf64, pf64]
        lib.duneuro_amgx_update_affine.restype = ctypes.c_int

        lib.duneuro_amgx_solve.argtypes = [
            vp, sz, pf64, pf64, pf64, ctypes.POINTER(_CAmgxReport)
        ]
        lib.duneuro_amgx_solve.restype = ctypes.c_int

        lib.duneuro_amgx_destroy.argtypes = [vp]
        lib.duneuro_amgx_destroy.restype = None
        _RUST_LIB = lib
    return _RUST_LIB


class AmgxSolver:
    """Reusable handle backed directly by pure-Rust `libduneuro_amgx.so`."""

    def __init__(
        self,
        row_ptr: np.ndarray,
        col_idx: np.ndarray,
        values: np.ndarray,
        *,
        preset: str = "pcg_classical",
        tol: float = 1e-13,
        max_true_rel: float = 1e-11,
        max_iters: int = 500,
        pin_first_dof: bool = False,
        check_true_residual: bool = True,
        verbose: bool = False,
        lib_path: str = DEFAULT_AMGX_LIB,
        rust_lib_path: str = DEFAULT_RUST_LIB,
    ) -> None:
        del verbose
        self._lib = _load_rust_lib(rust_lib_path)
        self.preset = preset
        self.tol = float(tol)

        rp = np.ascontiguousarray(row_ptr, dtype=np.int32)
        ci = np.ascontiguousarray(col_idx, dtype=np.int32)
        vals = np.ascontiguousarray(values, dtype=np.float64)
        self.n = int(rp.size - 1)
        self.nnz = int(vals.size)

        opts = _CAmgxOptions(
            tol=float(tol),
            max_true_rel=float(max_true_rel),
            max_iters=int(max_iters),
            pin_first_dof=1 if pin_first_dof else 0,
            check_true_residual=1 if check_true_residual else 0,
            preset_cstr=preset.encode("utf-8"),
            lib_path_cstr=lib_path.encode("utf-8"),
        )
        handle = self._lib.duneuro_amgx_create(
            self.n,
            self.nnz,
            rp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ci.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            vals.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(opts),
        )
        if not handle:
            raise RuntimeError(
                f"Rust duneuro_amgx_create failed (preset={preset}, n={self.n}, nnz={self.nnz})"
            )
        self._handle = handle
        self._closed = False
        self.last_setup_seconds = 0.0

    def update_values(self, values: np.ndarray) -> float:
        arr = np.ascontiguousarray(values, dtype=np.float64)
        sec = ctypes.c_double(0.0)
        rc = self._lib.duneuro_amgx_update_values(
            self._handle,
            arr.size,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(sec),
        )
        if rc != 0:
            raise RuntimeError(f"Rust duneuro_amgx_update_values failed (rc={rc})")
        self.last_setup_seconds = float(sec.value)
        return self.last_setup_seconds

    def update_affine(self, sigmas: Sequence[float], unit_arrays: Sequence[np.ndarray]) -> float:
        sig = np.ascontiguousarray(sigmas, dtype=np.float64)
        units = [np.ascontiguousarray(u, dtype=np.float64) for u in unit_arrays]
        ptr_arr = (ctypes.POINTER(ctypes.c_double) * len(units))(
            *(u.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) for u in units)
        )
        sec = ctypes.c_double(0.0)
        rc = self._lib.duneuro_amgx_update_affine(
            self._handle,
            len(units),
            sig.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ptr_arr,
            ctypes.byref(sec),
        )
        if rc != 0:
            raise RuntimeError(f"Rust duneuro_amgx_update_affine failed (rc={rc})")
        self.last_setup_seconds = float(sec.value)
        return self.last_setup_seconds

    def solve_many(
        self,
        rhs_matrix: np.ndarray,
        *,
        x0: Optional[np.ndarray] = None,
        check_true_residual: bool = True,
        max_true_rel: float = 1e-11,
        progress_callback=None,
    ) -> tuple[np.ndarray, SolveReport]:
        del check_true_residual, max_true_rel, progress_callback
        rhs = np.ascontiguousarray(rhs_matrix, dtype=np.float64)
        if rhs.ndim != 2 or rhs.shape[1] != self.n:
            raise ValueError(f"Expected rhs_matrix shape (M, {self.n}), got {rhs.shape}")
        x0_ptr = None
        if x0 is not None:
            x0_arr = np.ascontiguousarray(x0, dtype=np.float64)
            if x0_arr.shape != rhs.shape:
                raise ValueError(f"Expected x0 shape {rhs.shape}, got {x0_arr.shape}")
            x0_ptr = x0_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        m = rhs.shape[0]
        out = np.empty((m, self.n), dtype=np.float64)
        rep = _CAmgxReport()
        rc = self._lib.duneuro_amgx_solve(
            self._handle,
            m,
            rhs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            x0_ptr,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(rep),
        )
        if rc == RESOURCED_YIELD_EXIT_CODE:
            sys.exit(RESOURCED_YIELD_EXIT_CODE)
        if rc != 0:
            raise RuntimeError(f"Rust duneuro_amgx_solve failed (rc={rc})")
        self.last_setup_seconds = float(rep.setup_seconds)
        return out, SolveReport(
            n_rhs=m,
            setup_seconds=float(rep.setup_seconds),
            solve_seconds=float(rep.pure_gpu_seconds),
            verify_seconds=float(rep.verify_seconds),
            total_iterations=int(rep.total_iterations),
            max_iterations=int(rep.max_iterations),
            max_true_rel_residual=float(rep.max_true_rel_residual),
            preset=self.preset,
        )

    def close(self) -> None:
        if not self._closed and self._handle:
            self._closed = True
            self._lib.duneuro_amgx_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "AmgxSolver":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
