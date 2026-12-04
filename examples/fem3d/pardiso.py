"""Sparse direct solver for the complex-symmetric FEM systems: Intel MKL PARDISO (mtype 6) through ctypes.

The FEM matrix A = S - k0^2 M + B is complex SYMMETRIC (A = A^T, not Hermitian), so one factorisation serves
the forward solve A x = b and the adjoint solve A^T l = g (= A l = g). pypardiso (pip) ships libmkl_rt but only
wraps real matrices; this module calls the same library for complex ones. Falls back to scipy's SuperLU when MKL
is not available (much slower in 3-D).

    F = Factor(A)        # A: scipy.sparse, complex128, symmetric (only the upper triangle is used)
    x = F.solve(b)       # b: (n,) or (n, nrhs)
"""
from __future__ import annotations

import ctypes
import glob
import os
import sys
from ctypes.util import find_library

import numpy as np
import scipy.sparse as sp

_lib = None


def _mkl():
    global _lib
    if _lib is not None:
        return _lib or None
    path = os.environ.get("PYPARDISO_MKL_RT") or find_library("mkl_rt")
    cands = [path] if path else []
    cands += sorted(glob.glob(f"{sys.prefix}/lib*/**/*mkl_rt*", recursive=True), key=len)
    for c in cands:
        try:
            lib = ctypes.CDLL(c)
            f = lib.pardiso
            f.argtypes = [ctypes.POINTER(ctypes.c_int64)] + [ctypes.POINTER(ctypes.c_int32)] * 5 + \
                         [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
                          ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
                          ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
                          ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)]
            f.restype = None
            _lib = lib
            return lib
        except (OSError, AttributeError):
            continue
    _lib = False
    return None


def _i32(v):
    return ctypes.byref(ctypes.c_int32(v))


class Factor:
    """LU-type factorisation of a complex-symmetric sparse matrix (PARDISO mtype 6, Bunch-Kaufman pivoting with
    perturbation, matching + scaling, 2 steps of iterative refinement)."""

    def __init__(self, A, backend: str | None = None):
        A = sp.csr_matrix(A, dtype=np.complex128)
        self.n = A.shape[0]
        self.backend = backend or ("pardiso" if _mkl() else "superlu")
        if self.backend == "superlu":
            from scipy.sparse.linalg import splu
            self._lu = splu(A.tocsc())
            return
        U = sp.triu(A, format="csr")
        U.sort_indices()
        self._a = np.ascontiguousarray(U.data)
        self._ia = np.ascontiguousarray(U.indptr, dtype=np.int32)
        self._ja = np.ascontiguousarray(U.indices, dtype=np.int32)
        self._pt = np.zeros(64, dtype=np.int64)
        self._iparm = np.zeros(64, dtype=np.int32)
        ip = self._iparm
        ip[0] = 1      # no solver defaults
        ip[1] = 3      # parallel nested-dissection ordering (METIS)
        ip[7] = 2      # iterative refinement steps
        ip[9] = 8      # pivot perturbation 1e-8
        ip[10] = 1     # scaling   (recommended for symmetric indefinite)
        ip[12] = 1     # weighted matching
        ip[17] = -1    # report nnz(L)
        ip[34] = 1     # zero-based indexing
        self._call(12, None, None, 1)                        # analysis + numerical factorisation
        self.nnz_factor = int(ip[17])

    def _call(self, phase, b, x, nrhs):
        err = ctypes.c_int32(0)
        lib = _mkl()
        lib.pardiso(self._pt.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), _i32(1), _i32(1), _i32(6), _i32(phase),
                    _i32(self.n), self._a.ctypes.data,
                    self._ia.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    self._ja.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ctypes.POINTER(ctypes.c_int32)(), _i32(nrhs),
                    self._iparm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), _i32(0),
                    None if b is None else b.ctypes.data, None if x is None else x.ctypes.data, ctypes.byref(err))
        if err.value != 0:
            raise RuntimeError(f"PARDISO phase {phase} failed with error {err.value}")

    def solve(self, b):
        b = np.asarray(b, dtype=np.complex128)
        if self.backend == "superlu":
            return self._lu.solve(b)
        nrhs = 1 if b.ndim == 1 else b.shape[1]
        bf = np.asfortranarray(b.reshape(self.n, nrhs))
        x = np.zeros_like(bf, order="F")
        self._call(33, bf, x, nrhs)
        return x.reshape(b.shape)

    def free(self):
        if self.backend == "pardiso" and self._pt.any():
            self._call(-1, None, None, 1)

    def __del__(self):
        try:
            self.free()
        except Exception:   # noqa: BLE001  (interpreter shutdown)
            pass
