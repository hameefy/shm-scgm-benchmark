"""Line searches on f~(., mu): weak Wolfe (doubling then bisection from the trial step a0) and Armijo
backtracking.  A non-finite trial value counts as a violation of sufficient decrease.

Sufficient decrease (W1) is tested on the difference f~(x + a d) - f~(x).  When the problem provides ft_diff (sp
family; Oracle.ft_trial) the difference is computed termwise without cancellation; otherwise the test is
fa <= f0 + delta a g'd, exactly as before.

When the trial limit is reached the search FAILS (ok=False) and no step is proposed: the caller ends the run with
status 'line_search_failure' (manuscript, Remark 3.2).  An unverified last trial step is never accepted.
Every function returns (alpha, ok, g_at_alpha, f_at_alpha, trials), trials = number of trial points evaluated.

Diagnostics: if a dict is passed as `info`, the first and last trial steps, the last computed difference
f~(x + a d) - f~(x) (termwise on sp, else fa - f0) and the right-hand side delta a g'd of the last trial are stored
in it.  This uses only values the search computes anyway: no extra evaluation, no change of any decision."""
import numpy as np


def _note(info, a_first, a, fa, df, f0, rhs):
    if info is not None:
        info.update(a_first=a_first, a_last=a, diff_last=(df if df is not None else fa - f0), rhs_last=rhs,
                    diff_kind=("termwise" if df is not None else "computed"))


def weak_wolfe(oracle, x, d, mu, f0, gd0, delta, sigma, a0=1.0, max_trials=150, info=None):
    """g_at_alpha is grad f~(x + alpha d, mu), computed for the curvature test (the caller does not pay twice)."""
    lo, hi, a = 0.0, None, a0
    for t in range(1, max_trials + 1):
        xa = x + a * d
        fa, df = oracle.ft_trial(x, xa, mu)
        w1 = (df <= delta * a * gd0) if df is not None else (fa <= f0 + delta * a * gd0)
        _note(info, a0, a, fa, df, f0, delta * a * gd0)
        if not w1:
            hi = a
        else:
            ga = oracle.gt(xa, mu)
            if float(ga @ d) < sigma * gd0:
                lo = a
            else:
                return a, True, ga, fa, t
        a = 2.0 * lo if hi is None else 0.5 * (lo + hi)
        if a <= 0.0 or not np.isfinite(a):
            return None, False, None, None, t
    return None, False, None, None, max_trials


def armijo(oracle, x, d, mu, f0, gd0, delta, tau, max_trials=60, a0=1.0, info=None):
    """Backtracking from a0: the first a = a0 tau^m with f~(x + a d) <= f0 + delta a gd0."""
    a = a0
    for t in range(1, max_trials + 1):
        fa, df = oracle.ft_trial(x, x + a * d, mu)
        _note(info, a0, a, fa, df, f0, delta * a * gd0)
        if (df <= delta * a * gd0) if df is not None else (fa <= f0 + delta * a * gd0):
            return a, True, None, fa, t
        a *= tau
    return None, False, None, None, max_trials
