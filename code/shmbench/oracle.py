"""Counting oracle.  Every evaluation of the smoothed function f~ and of its gradient goes through one object,
counted separately; a budget makes the oracle refuse further calls (the solver reports max_evaluations)."""
import numpy as np


class BudgetExceeded(Exception):
    pass


class NonFiniteGradient(Exception):
    pass


class Oracle:
    def __init__(self, problem, max_nf=None, max_ng=None):
        self.p = problem
        self.max_nf, self.max_ng = max_nf, max_ng
        self.nf = self.ng = self.invalid_f = 0

    def ft(self, x, mu):
        if self.max_nf is not None and self.nf >= self.max_nf:
            raise BudgetExceeded("function evaluations")
        self.nf += 1
        try:
            with np.errstate(all="ignore"):
                v = self.p.ft(x, mu)
        except (OverflowError, ZeroDivisionError, FloatingPointError, ValueError):
            v = np.inf
        if not np.isfinite(v):
            self.invalid_f += 1
            return np.inf          # a non-finite value is a violation of sufficient decrease
        return float(v)

    def ft_trial(self, x, xs, mu):
        """Value at the trial point xs and, if the problem provides ft_diff (sp family), the accurate difference
        f~(xs, mu) - f~(x, mu).  Returns (value, difference), or (value, None) without ft_diff.  Counted as ONE
        evaluation of f~.  Without ft_diff it is exactly ft(xs, mu), so the other families are unchanged bit for bit."""
        if not hasattr(self.p, "ft_diff"):
            return self.ft(xs, mu), None
        if self.max_nf is not None and self.nf >= self.max_nf:
            raise BudgetExceeded("function evaluations")
        self.nf += 1
        try:
            with np.errstate(all="ignore"):
                v, dv = self.p.ft_diff(x, xs, mu)
        except (OverflowError, ZeroDivisionError, FloatingPointError, ValueError):
            v, dv = np.inf, np.nan
        if not (np.isfinite(v) and np.isfinite(dv)):
            self.invalid_f += 1
            return np.inf, None    # a non-finite value is a violation of sufficient decrease
        return float(v), float(dv)

    def gt(self, x, mu):
        if self.max_ng is not None and self.ng >= self.max_ng:
            raise BudgetExceeded("gradient evaluations")
        self.ng += 1
        try:
            with np.errstate(all="ignore"):
                g = self.p.gt(x, mu)
        except (OverflowError, ZeroDivisionError, FloatingPointError, ValueError):
            raise NonFiniteGradient("arithmetic error in the gradient")
        if not np.all(np.isfinite(g)):
            raise NonFiniteGradient("non-finite gradient")
        return g
