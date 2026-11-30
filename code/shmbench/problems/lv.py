"""Luksan-Vlcek nonsmooth test problems (Technical report V-798, ICS AS CR, 2000), taken from the authors' Fortran
sources test06.for (unconstrained minimax, 25 problems) and test19.for (general nonsmooth, 25 problems) through the
transpiler in tools/fortran2py.py.  Problem definitions and starting points are those of the sources.

Smoothing functions
  lv06: max of the partial functions (or of their absolute values, IEXT = 0) -> recursive plus-function smoothing
        (Proposition 7.2 of the manuscript, +-F_i for absolute values).  Covered by the theory.
  lv19: absolute values -> Huber function, maxima -> plus-function recursion, sqrt(u) -> sqrt(u + mu^2),
        branch-coded kinks of the form IF (T.GT.0) F=F+c*T -> plus function.  The gradient of f~ is computed
        exactly by forward-mode differentiation of the transpiled code.  Compositions of these operations with
        nonlinear arguments are NOT all covered by the theory; this is stated in the manuscript.

Not run (recorded in the registry with the reason):
  lv06 #6   the Fortran source is internally inconsistent: the partial functions and their gradients differ
            (finite-difference check, relative error 0.17); the report is needed to decide which one is right.
  lv19 #10  Wolfe's function is defined by branches on the variables, no smoothing is available.
  lv19 #21  needs the data file TEST19.DAT (min over indices), not available.
  lv19 #13  Colville 1: exact-penalty form whose cubic term sum d_j x_j^3 (d_j > 0) outgrows the penalty, so f is
            unbounded below (assumption (S1) fails); excluded after the first full run, in which several solvers
            diverged on it and none solved it.
  lv19 #14  HS78: the product x1 x2 x3 x4 x5 outgrows the penalty, f unbounded below; excluded as #13.
"""
import importlib

import numpy as np

from ..smoothing import smooth_max
from .fruntime import Dual, set_mu


class _Generated:
    """Lazy access to a generated module (lv_gen06 / lv_gen19).  These translations of the Luksan-Vlcek Fortran
    sources are not distributed; the module is imported on first use, so that the other problem families work
    without it."""

    def __init__(self, name):
        self._name, self._mod = name, None

    def __getattr__(self, attr):
        if self._mod is None:
            try:
                self._mod = importlib.import_module("." + self._name, __package__)
            except ImportError as err:
                raise ImportError("shmbench/problems/%s.py is not distributed with this repository; regenerate it "
                                  "from the Luksan-Vlcek Fortran sources (README, section 'Test problems')"
                                  % self._name) from err
        return getattr(self._mod, attr)


G06 = _Generated("lv_gen06")
G19 = _Generated("lv_gen19")

NOT_RUN = {("lv06", 6): "source inconsistent: partial function and gradient disagree",
           ("lv19", 10): "defined by branches on the variables, no smoothing available",
           ("lv19", 21): "needs data file TEST19.DAT",
           ("lv19", 13): "Colville 1: f unbounded below (cubic term outgrows the exact penalty); excluded after the first full run",
           ("lv19", 14): "HS78: f unbounded below (product term outgrows the exact penalty); excluded after the first full run"}


def available(family):
    nums = range(1, 26)
    return [k for k in nums if (family, k) not in NOT_RUN]


class _KeyCache:
    def __init__(self):
        self.key = None
        self.val = None

    def get(self, key):
        return self.val if self.key == key else None

    def put(self, key, val):
        self.key, self.val = key, val


class LV06:
    family = "lv06"

    def __init__(self, nx):
        X = np.zeros(64)
        N, NA, _, _, _, IEXT, IERR = G06.TIUD06(60, 200, X, 0.0, 0.0, nx, 0, 0)
        if IERR:
            raise ValueError("TIUD06 failed for problem %d" % nx)
        self.nx, self.n, self.na, self.iext = nx, N, NA, IEXT
        self.x0 = X[:N].copy()
        self.name = "LV06-%02d" % nx
        self._ycopy = G06._COMMON["Y"].copy()
        self._cache = _KeyCache()

    def _restore(self):
        G06._COMMON["Y"][:] = self._ycopy

    def partials(self, x):
        key = x.tobytes()
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        self._restore()
        n, na = self.n, self.na
        F = np.empty(na)
        J = np.empty((na, n))
        xx = np.array(x, dtype=float)
        for k in range(1, na + 1):
            F[k - 1] = G06.TAFU06(n, k, xx, 0.0, self.nx)[2]
            Gk = np.zeros(n + 1)
            G06.TAGU06(n, k, xx, Gk, self.nx)
            J[k - 1] = Gk[:n]
        if self.iext == 0:                     # maximum of absolute values = maximum of +-F_i
            F, J = np.concatenate([F, -F]), np.vstack([J, -J])
        self._cache.put(key, (F, J))
        return F, J

    def f(self, x):
        return float(np.max(self.partials(x)[0]))

    def ft(self, x, mu):
        F, J = self.partials(x)
        return smooth_max(F, J, mu, need_grad=False)[0]

    def gt(self, x, mu):
        F, J = self.partials(x)
        return smooth_max(F, J, mu, need_grad=True)[1]


class LV19:
    family = "lv19"

    def __init__(self, nx, ntry=50):
        X = np.zeros(max(ntry, 64) + 8)
        r = G19.TIUD19(ntry, X, 0.0, 0.0, nx, 0)
        N, IERR = r[0], r[-1]
        if IERR:
            raise ValueError("TIUD19 failed for problem %d" % nx)
        self.nx, self.n = nx, N
        self.x0 = X[:N].copy()
        self.name = "LV19-%02d" % nx
        self._ycopy = G19._COMMON["Y"].copy()
        self._cache = {}

    def _restore(self):
        G19._COMMON["Y"][:] = self._ycopy

    def f(self, x):
        self._restore()
        return float(G19.TFFU19(self.n, np.array(x, dtype=float), 0.0, self.nx)[1])

    def _dual(self, x, mu):
        key = (x.tobytes(), mu)
        if key in self._cache:
            return self._cache[key]
        self._restore()
        set_mu(mu)
        eye = np.eye(self.n)
        dx = [Dual(x[i], eye[i]) for i in range(self.n)]
        out = G19.TFFU19(self.n, dx, 0.0, self.nx)[1]
        if not isinstance(out, Dual):
            out = Dual(out, np.zeros(self.n))
        if len(self._cache) > 4:
            self._cache.clear()
        self._cache[key] = out
        return out

    def ft(self, x, mu):
        return self._dual(x, mu).v

    def gt(self, x, mu):
        return self._dual(x, mu).g
