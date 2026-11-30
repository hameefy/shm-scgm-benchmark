"""Numerical checks of the smoothing function against the assumptions of the manuscript (a software check on tiny
problems, not an experiment):
  C1  approximation:  |f~(x,mu) - f(x)| <= xi mu                       (S2)
  C2  monotonicity:   f~(x,mu') <= f~(x,mu) for mu' <= mu              (S3, case mon)
  C3  gradient:       grad f~ against central finite differences of f~  (C^1 and correct gradient)
  C4  consistency:    dist(grad f~(z,mu), subdifferential of f at xbar) -> 0 as mu -> 0 and z -> xbar   (S6)
run_checks returns a dict with one entry per check and a boolean 'pass' for each.
"""
import numpy as np


def run_checks(f, ft, gt, n, dist_subdiff=None, xbars=(), xi=None, mus=(1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6),
               n_samples=100, scale=2.0, seed=0, check_monotone=True):
    rng = np.random.default_rng(seed)
    out = {}
    pts = [scale * rng.standard_normal(n) for _ in range(n_samples)]
    # C1
    ratios = {}
    for mu in mus:
        ratios[str(mu)] = float(max(abs(ft(x, mu) - f(x)) for x in pts) / mu)
    out["C1_error_over_mu"] = ratios
    out["C1_max_ratio"] = max(ratios.values())
    out["C1_pass"] = bool(xi is None or out["C1_max_ratio"] <= xi * (1 + 1e-9))
    # C2
    viol, trials = 0, 0
    if check_monotone:
        for x in pts:
            for a, b in zip(mus[1:], mus[:-1]):
                trials += 1
                if ft(x, a) > ft(x, b) + 1e-10 * (1 + abs(ft(x, b))):
                    viol += 1
    out["C2_violations"] = [viol, trials]
    out["C2_pass"] = bool(viol == 0)
    # C3
    err = 0.0
    for x in pts[:20]:
        for mu in (1.0, 1e-2):
            g = gt(x, mu)
            fd = np.empty(n)
            for i in range(n):
                h = 1e-6 * max(1.0, abs(x[i]))
                e = np.zeros(n)
                e[i] = h
                fd[i] = (ft(x + e, mu) - ft(x - e, mu)) / (2 * h)
            err = max(err, float(np.max(np.abs(g - fd)) / (1 + np.max(np.abs(g)))))
    out["C3_max_fd_error"] = err
    out["C3_pass"] = bool(err < 1e-5)
    # C4
    c4, ok = [], True
    if dist_subdiff is not None:
        for xbar in xbars:
            dist = {}
            for mu in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
                dmax = 0.0
                for _ in range(20):
                    z = xbar + mu * rng.uniform(-1, 1, n)
                    dmax = max(dmax, dist_subdiff(gt(z, mu), xbar))
                dist[str(mu)] = float(dmax)
            vals = list(dist.values())
            passed = bool(vals[-1] < vals[0] and vals[-1] < 1e-1)
            ok = ok and passed
            c4.append(dict(xbar=[float(v) for v in xbar], dist_per_mu=dist, passed=passed))
    out["C4"] = c4
    out["C4_pass"] = ok
    out["pass"] = bool(out["C1_pass"] and out["C2_pass"] and out["C3_pass"] and out["C4_pass"])
    return out
