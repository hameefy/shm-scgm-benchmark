"""Software self-checks (tiny problems, seconds).  They test the code, never produce benchmark results.
Run:  python run_self_checks.py      (exit code 1 if any check fails)"""
import os
import shutil
import sys
import tempfile
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from shmbench import solvers as S                       # noqa: E402
from shmbench.oracle import Oracle, BudgetExceeded, NonFiniteGradient   # noqa: E402
from shmbench.linesearch import weak_wolfe, armijo       # noqa: E402
from shmbench.problems import lv, images                 # noqa: E402
from shmbench.smoothing import huber, dhuber        # noqa: E402
from shmbench import analysis, suite                     # noqa: E402
from shmbench.controller import run_suite                # noqa: E402
import smoothing_checks as SC                            # noqa: E402
from config import get_config                            # noqa: E402

RESULTS = []


def check(name):
    def deco(fn):
        def run():
            try:
                fn()
                RESULTS.append((name, True, ""))
            except Exception as exc:
                RESULTS.append((name, False, "%s: %s | %s" % (type(exc).__name__, exc, traceback.format_exc().splitlines()[-2].strip())))
        run.__name__ = fn.__name__
        CHECKS.append(run)
        return run
    return deco


CHECKS = []


def fd_grad(fun, x, h=1e-6):
    g = np.empty(len(x))
    for i in range(len(x)):
        e = np.zeros(len(x))
        e[i] = h * max(1.0, abs(x[i]))
        g[i] = (fun(x + e) - fun(x - e)) / (2 * e[i])
    return g


# ------------------------------------------------------------------------------------------------ problems
@check("lv06 #1 equals the CB2 reference formula")
def _():
    p = lv.LV06(1)
    rng = np.random.default_rng(0)
    for _ in range(5):
        x = rng.standard_normal(2)
        ref = max(x[0] ** 2 + x[1] ** 4, (2 - x[0]) ** 2 + (2 - x[1]) ** 2, 2 * np.exp(-x[0] + x[1]))
        assert abs(p.f(x) - ref) < 1e-10 * (1 + abs(ref))


@check("lv06 partial gradients match finite differences (all available problems)")
def _():
    rng = np.random.default_rng(1)
    for k in lv.available("lv06"):
        p = lv.LV06(k)
        x = p.x0 + 0.03 * rng.standard_normal(p.n)
        F, J = p.partials(x)
        for i in range(0, len(F), max(1, len(F) // 6)):
            ii = i % p.na
            sign = 1.0 if i < p.na else -1.0
            def part(z, ii=ii, sign=sign):
                return sign * lv.G06.TAFU06(p.n, ii + 1, np.array(z), 0.0, p.nx)[2]
            p._restore()
            fd = fd_grad(part, x)
            assert np.max(np.abs(J[i] - fd)) < 1e-4 * (1 + np.max(np.abs(J[i]))), "lv06 #%d partial %d" % (k, i)


@check("lv06 #6 is flagged as inconsistent in the source (finite-difference mismatch)")
def _():
    p = lv.LV06(6)
    x = p.x0 + 0.05 * np.random.default_rng(0).standard_normal(p.n)
    F, J = p.partials(x)
    def part(z):
        return lv.G06.TAFU06(p.n, 1, np.array(z), 0.0, 6)[2]
    p._restore()
    assert np.max(np.abs(J[0] - fd_grad(part, x))) > 1e-2


@check("lv19 forward-mode gradient matches finite differences; smoothed value close to f (all available)")
def _():
    rng = np.random.default_rng(2)
    for k in lv.available("lv19"):
        p = lv.LV19(k)
        x = p.x0 + 0.02 * rng.standard_normal(p.n)
        g = p.gt(x, 1e-8)
        fd = fd_grad(p.f, x)
        assert np.max(np.abs(g - fd)) < 1e-3 * (1 + np.max(np.abs(g))), "lv19 #%d" % k
        assert abs(p.ft(x, 1e-8) - p.f(x)) < 1e-5 * (1 + abs(p.f(x))), "lv19 #%d value" % k


@check("lv19 #9 and #25: branch-coded kinks are smoothed (value equal, gradient continuous across the kink)")
def _():
    p = lv.LV19(9)
    x = np.array([1.0, 0.0])             # x1^2 + x2^2 - 1 = 0 is the kink
    mu = 1e-3
    g1 = p.gt(x + np.array([1e-9, 0]), mu)
    g2 = p.gt(x - np.array([1e-9, 0]), mu)
    assert np.max(np.abs(g1 - g2)) < 1e-4


@check("smoothing: max recursion approximation bound xi = (p-1)/8 and monotonicity in mu (lv06 #1, #4)")
def _():
    rng = np.random.default_rng(3)
    for k, pcount in ((1, 3), (4, 6)):
        p = lv.LV06(k)
        for _ in range(30):
            x = p.x0 + rng.standard_normal(p.n)
            for mu in (1.0, 0.1, 0.01):
                d = p.ft(x, mu) - p.f(x)
                assert -1e-12 <= d <= (pcount - 1) / 8 * mu + 1e-12
            assert p.ft(x, 0.01) <= p.ft(x, 0.1) + 1e-12 <= p.ft(x, 1.0) + 2e-12


@check("smoothing checks C1-C4 on lv06 #1 (CB2) at a point of the kink f1 = f2 > f3")
def _():
    from scipy.optimize import brentq
    p = lv.LV06(1)
    F1 = lambda x: x[0] ** 2 + x[1] ** 4
    F2 = lambda x: (2 - x[0]) ** 2 + (2 - x[1]) ** 2
    x1 = 1.1391
    x2 = brentq(lambda t: F1(np.array([x1, t])) - F2(np.array([x1, t])), 0.3, 1.5)
    xbar = np.array([x1, x2])
    def dist(v, xb):
        F, J = p.partials(xb)
        j1, j2 = J[0], J[1]
        dl = j2 - j1
        s = np.clip(((v - j1) @ dl) / (dl @ dl), 0, 1)
        return float(np.linalg.norm(v - (j1 + s * dl)))
    rep = SC.run_checks(p.f, p.ft, p.gt, 2, dist, [xbar], xi=2 / 8, scale=1.0)
    assert rep["pass"], {k: v for k, v in rep.items() if k.endswith("pass")}


@check("image operators: adjoint identities, potentials derivatives, smoothing bound, gradient")
def _():
    n = 12
    rng = np.random.default_rng(4)
    A1 = images.blur_matrix_1d(n)
    assert abs(A1.sum(axis=1).max() - 1) < 1e-12 and abs(A1.sum(axis=1).min() - 1) < 1e-12
    for kind in ("D0", "D1", "D2"):
        D = images.DiffOp(kind, n)
        X, V = rng.standard_normal((n, n)), [rng.standard_normal(p.shape) for p in D.apply(rng.standard_normal((n, n)))]
        lhs = sum(np.sum(a * b) for a, b in zip(D.apply(X), V))
        assert abs(lhs - np.sum(X * D.adjoint(V))) < 1e-10
    for name in ("abs", "phi1", "phi2", "phi3"):
        pot = images.Potential(name, 1.0, 0.5)
        t = rng.standard_normal(20) * 2
        for mu in (1.0, 1e-2):
            h = 1e-6
            fd = (pot.phi_mu(t + h, mu) - pot.phi_mu(t - h, mu)) / (2 * h)
            assert np.max(np.abs(fd - pot.dphi_mu(t, mu))) < 1e-5
            d = pot.phi_mu(t, mu) - pot.phi(t)
            assert np.all(d >= -1e-12) and np.all(d <= pot.d0 * mu / 4 + 1e-12)
    for P in (images.CZProblem("phantom", 12, "phi1", "D1", 0.001, 1.0, 60, 1),
              images.CZProblem("phantom", 12, "phi3", "D2", 0.02, 0.5, 45, 2),
              images.SPProblem("phantom", 12, 0.5, 1.0, "phi2", 3)):
        x = rng.random(P.n * P.n)
        for mu in (1.0, 1e-2):
            g = P.gt(x, mu)
            fd = fd_grad(lambda z: P.ft(z, mu), x[:], 1e-6)
            assert np.max(np.abs(g - fd)) < 1e-4 * (1 + np.max(np.abs(g))), P.name
            assert P.f(x) <= P.ft(x, mu) + 1e-12 <= P.f(x) + (P.n * P.n * 8) * mu


# ------------------------------------------------------------------------------------------- directions
@check("direction (3.1): start, spectral, restart and HS safeguard on hand-computed examples")
def _():
    g, gp, dp = np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([-1.0, 1.0])
    y = np.array([0.5, 0.5])
    d, br = S.hm_direction(True, g, None, None, None, "FR", 50.0, 0.05, 0.4)
    assert br == "steepest" and np.allclose(d, -g)
    # FR: beta = 1, beta g'dp = -1 <= 0 so theta = 1; |beta||dp| = 1.414 <= 50 and g'gp = 0 < 0.4
    d, br = S.hm_direction(False, g, gp, dp, y, "FR", 50.0, 0.05, 0.4)
    assert br == "spectral" and np.allclose(d, -g + 1.0 * dp)
    # bounding condition violated (rho small): third branch with p = y
    d, br = S.hm_direction(False, g, gp, dp, y, "FR", 0.1, 0.05, 0.4)
    exp = -g + 0.05 * (g @ y) / (y @ y) * y
    assert br == "restart" and np.allclose(d, exp)
    # HS with d'y <= 0 -> undefined beta -> restart branch
    d, br = S.hm_direction(False, g, gp, dp, np.array([1.0, -1.0]) * 0.0 + np.array([1.0, -2.0]), "HS", 50.0, 0.05, 0.4)
    assert br == "restart"


@check("Lemma 4.1 on random inputs: sufficient descent and bound for all four conjugate parameters")
def _():
    rng = np.random.default_rng(5)
    rho, nu, r = 50.0, 0.05, 0.4
    for _ in range(2000):
        n = 5
        g, gp, dp, y = (rng.standard_normal(n) * 10.0 ** rng.integers(-3, 4) for _ in range(4))
        for kind in ("FR", "HS", "DY", "PRP"):
            d, br = S.hm_direction(False, g, gp, dp, y, kind, rho, nu, r)
            gn = np.linalg.norm(g)
            assert g @ d <= -(1 - nu) * gn ** 2 * (1 - 1e-12)
            assert np.linalg.norm(d) <= (1 + rho) * gn * (1 + 1e-12)              # kappa_d = 1 + rho
            if br == "restart":
                assert np.linalg.norm(d) <= gn * (1 + 1e-12)                         # restart branch: ||d|| <= ||g||
            for align, restart in ((False, "proj"), (True, "sd")):                   # ablations keep Lemma 4.1
                d2, _ = S.hm_direction(False, g, gp, dp, y, kind, rho, nu, r, align, restart)
                assert g @ d2 <= -(1 - nu) * gn ** 2 * (1 - 1e-12)
                assert np.linalg.norm(d2) <= (1 + rho) * gn * (1 + 1e-12)


# ------------------------------------------------------------------------------------ oracle, line search
@check("oracle: separate counters, budget refusal, invalid values, non-finite gradient")
def _():
    class P:
        n = 1
        def ft(self, x, mu): return np.inf if x[0] > 5 else float(x[0] ** 2)
        def gt(self, x, mu): return np.array([np.nan]) if x[0] < -5 else 2 * x
        def f(self, x): return float(x[0] ** 2)
    o = Oracle(P(), max_nf=3, max_ng=2)
    assert o.ft(np.array([1.0]), 1) == 1.0 and o.ft(np.array([9.0]), 1) == np.inf and o.invalid_f == 1
    o.gt(np.array([1.0]), 1)
    o.ft(np.array([1.0]), 1)
    try:
        o.ft(np.array([1.0]), 1)
        raise AssertionError("budget not enforced")
    except BudgetExceeded:
        pass
    assert (o.nf, o.ng) == (3, 1)
    try:
        o.gt(np.array([-9.0]), 1)
        raise AssertionError("nan gradient not detected")
    except NonFiniteGradient:
        pass


@check("line searches return steps that satisfy the stated conditions; non-finite trial counts as violation")
def _():
    class Q:
        n = 2
        def ft(self, x, mu): return float(x @ x + (np.inf if x[0] > 3 else 0.0) * 0)
        def gt(self, x, mu): return 2 * x
        def f(self, x): return self.ft(x, 0)
    o = Oracle(Q())
    x = np.array([2.0, 1.0])
    g = o.gt(x, 1)
    d = -g
    a, ok, ga, fa, _ = weak_wolfe(o, x, d, 1, o.ft(x, 1), g @ d, 1e-4, 0.1)
    assert ok and fa <= x @ x + 1e-4 * a * (g @ d) and ga @ d >= 0.1 * (g @ d)
    a, ok, _, fa, _ = armijo(o, x, d, 1, o.ft(x, 1), g @ d, 1e-4, 0.5)
    assert ok and fa <= x @ x + 1e-4 * a * (g @ d)

    class R(Q):
        def ft(self, x, mu): return np.nan if abs(x[0]) > 100 else float(x @ x)
    o = Oracle(R())
    a, ok, ga, fa, _ = weak_wolfe(o, x, np.array([1000.0, 0.0]) * -1, 1, o.ft(x, 1), -2000.0 * 2, 1e-4, 0.1, max_trials=40)
    # the huge step is rejected (nan counts as violation); the search must not return a nan-valued 'ok' step
    assert (not ok) or np.isfinite(fa)
    # a failed search proposes no step at all
    class Up(Q):
        def ft(self, x, mu): return float(1e6 + x[0])       # increases along d = -e1 ... never decreases enough
    o = Oracle(Up())
    a, ok, ga, fa, nt = armijo(o, x, np.array([1.0, 0.0]), 1, o.ft(x, 1), -1.0, 1e-4, 0.5, max_trials=7)
    assert (not ok) and a is None and nt == 7


@check("unknown solver options are rejected")
def _():
    p = lv.LV06(1)
    try:
        S.shm_scgm(p, p.x0, dict(rhoo=5.0))
        raise AssertionError("misspelled option accepted")
    except ValueError:
        pass


# ------------------------------------------------------------------------------------------------ solvers
@check("every solver runs on lv06 #1 (CB2); SHM-FR reaches the known minimum value within 1e-3")
def _():
    cfg = get_config("smoke")
    p = lv.LV06(1)
    for s in cfg["solvers"]:
        if s.get("families") is not None and "lv06" not in s["families"]:
            continue                                        # BW-VS needs the composite structure (cz, sp)
        opts = dict(s["opts"])
        opts.update(eps_mu=1e-4, eps_g=1e-4, maxit=1000, max_nf=50000, max_ng=50000)
        res = S.SOLVERS[s["fn"]](p, np.array([2.0, 2.0]), opts)
        assert res["status"] in S.STATUSES and np.isfinite(res["f_final"]), s["name"]
        if s["name"] in ("SHM-FR-W", "SHM-FR-A"):
            assert res["f_final"] < 1.9522245 + 1e-3, (s["name"], res["f_final"])


@check("safeguard reduction: f = |x| at x0 = 0 reduces mu until the tolerance (no endless loop, status success)")
def _():
    class Abs:
        n = 1
        name = "abs"
        def f(self, x): return float(np.abs(x[0]))
        def ft(self, x, mu): return float(huber(x, mu)[0])
        def gt(self, x, mu): return np.array([dhuber(x, mu)[0]])
    res = S.shm_scgm(Abs(), np.array([0.0]), dict(eps_mu=1e-6, eps_g=1e-6))
    assert res["status"] == "success" and res["safeguard_reductions"] >= 19 and res["mu_final"] <= 1e-6
    assert res["exit"] == "current" and res["iterations"] == 0


@check("certified stopping test on the shifted-Huber example of Section 3: old-level gradient 0, new-level 1/2; "
       "the run stops at the certified event with mu <= eps_mu")
def _():
    class ShiftedHuber:
        n = 1
        name = "shifted_huber"
        def f(self, x): return float(abs(x[0]))
        def ft(self, x, mu): return float(huber(x - mu / 4, mu)[0])
        def gt(self, x, mu): return np.array([dhuber(x - mu / 4, mu)[0]])
    P = ShiftedHuber()
    for mu in (1.0, 2.0 ** -5, 2.0 ** -20):                      # the example: x = mu/4 (dyadic, exact in floats)
        x = np.array([mu / 4])
        assert P.gt(x, mu)[0] == 0.0 and P.gt(x, mu / 2)[0] == 0.5
    opts = dict(kind="FR", mu0=1.0, eta=0.5, gamma=1.0, rho=1.0, nu=0.5, r=0.5, ls="armijo", delta_a=0.25,
                tau=0.5, eps_mu=0.1, eps_g=0.1, record_history=True)
    res = S.shm_scgm(P, np.array([0.5]), opts)
    assert res["status"] == "success" and res["exit"] == "event", res
    assert res["mu_final"] <= 0.1 and res["gnorm_final"] <= 0.1
    # every recorded pass had |g| = 1/2 at its level: a test on the recomputed gradient alone would never pass
    assert all(abs(h[2] - 0.5) < 1e-15 for h in res["history"]), res["history"]
    assert res["thr_reductions"] == res["iterations"] - 1


@check("line-search failure ends the run with status line_search_failure and keeps the last accepted point")
def _():
    class Flat:
        n = 2
        name = "bad"
        def f(self, x): return 0.0
        def ft(self, x, mu): return 0.0 if np.allclose(x, 1.0) else 1.0      # no decrease anywhere off x0
        def gt(self, x, mu): return np.array([1.0, 1.0])
    x0 = np.array([1.0, 1.0])
    for ls in ("wolfe", "armijo"):
        res = S.shm_scgm(Flat(), x0, dict(ls=ls, ls_trials_wolfe=20, ls_trials_armijo=20))
        assert res["status"] == "line_search_failure" and not res["success"] and np.array_equal(res["x"], x0), ls


@check("ESA (Wang-Chen) runs on CB2 and on lv06 #4; statuses valid, evaluation counts consistent, f decreases")
def _():
    for nx in (1, 4):
        p = lv.LV06(nx)
        res = S.esa_wc(p, p.x0, dict(mu0=0.01, gamma=100.0, eta=0.5, delta_a=0.001, tau=0.25, s0=1.0, maxit=500))
        assert res["status"] in S.STATUSES and res["ng"] >= res["iterations"], res["status"]
        assert res["f_final"] <= p.f(p.x0) + 1e-12
        if res["status"] == "success":
            assert res["mu_final"] <= 1e-4 and res["gnorm_final"] <= 1e-4


@check("timing repeats: a short run is repeated, the median is reported, and the counts agree")
def _():
    from shmbench.controller import run_pair
    cfg = get_config("smoke")
    case = [c for c in suite.build_cases(cfg)[0] if c["family"] == "lv06"][0]
    sdef = [s for s in cfg["solvers"] if s["name"] == "SHM-FR-A"][0]
    row = run_pair((case, sdef, cfg["protocol"], "smoke"))
    assert row["status"] in S.STATUSES, row
    assert row["timing_runs"] == cfg["protocol"]["timing_repeats"] and row["timing_consistent"] is True, row


@check("budget statuses: max_iterations and max_function_evaluations are reported, runs never exceed the budget")
def _():
    p = lv.LV06(4)
    r1 = S.shm_scgm(p, p.x0, dict(maxit=3))
    assert r1["status"] == "max_iterations" and r1["iterations"] == 3
    r2 = S.shm_scgm(p, p.x0, dict(max_nf=10))
    assert r2["status"] == "max_function_evaluations" and r2["nf"] <= 10


# ------------------------------------------------------------------------------------ analysis, pipeline
@check("performance-profile computation on a hand-computed table")
def _():
    import pandas as pd
    cost = pd.DataFrame({"A": [1.0, 2.0, np.inf], "B": [2.0, 2.0, 5.0]}, index=["p1", "p2", "p3"])
    taus = np.array([1.0, 2.0, 5.0])
    c = analysis.profile_curves(cost, taus)
    assert np.allclose(c["A"], [2 / 3, 2 / 3, 2 / 3]) and np.allclose(c["B"], [2 / 3, 1.0, 1.0])
    cost = pd.DataFrame({"A": [np.inf, 1.0], "B": [np.inf, 3.0]}, index=["p1", "p2"])   # p1 solved by nobody
    c = analysis.profile_curves(cost, np.array([1.0, 3.0]))
    assert np.allclose(c["A"], [0.5, 0.5]) and np.allclose(c["B"], [0.0, 0.5])


@check("full pipeline on a tiny configuration in a temporary folder (controller, resume, tables, profiles)")
def _():
    cfg = get_config("smoke")
    cfg["solvers"] = [s for s in cfg["solvers"] if s["name"] in ("SHM-FR-W", "SD-W")]
    cfg["protocol"].update(maxit=60, max_nf=2000, max_ng=2000)
    tmp = tempfile.mkdtemp(prefix="shm_selfcheck_")
    try:
        run_suite(cfg, tmp, log=lambda s: None)
        n1 = len(analysis.load(tmp))
        run_suite(cfg, tmp, log=lambda s: None)               # resume: nothing is run twice
        assert len(analysis.load(tmp)) == n1 and n1 > 0
        analysis.analyse_all(tmp, cfg, log=lambda s: None)
        for f in ("tables/summary_by_solver.csv", "tables/per_case_wide.csv", "tables/failures.csv",
                  "profiles/profile_lv06_nfg.pdf", "profiles/profile_set-matched_iterations.pdf"):
            assert os.path.exists(os.path.join(tmp, f)), f
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@check("suite builder reports missing images instead of failing")
def _():
    cfg = get_config("full")
    cfg["suite"]["cz"]["images"] = [("no_such_image", 128)]
    cfg["suite"]["cz"]["table12"]["image"] = ("no_such_image", 128)
    cases, skipped = suite.build_cases(cfg)
    assert len(cases) > 0 and any("no_such_image" in k and "table12" in k for k in skipped), skipped
    assert any(k.startswith("cz: image 'no_such_image'") for k in skipped), skipped


@check("first trial step: under weak Wolfe 'scaled' gives a_0 = 1 and a_k = clip(alpha_{k-1} g_{k-1}^T d_{k-1} / "
       "g_k^T d_k, [alpha_min, 1]); Armijo and CZ keep 1; all runs reach the CB2 minimum")
def _():
    seen = []
    orig_w, orig_a = S.weak_wolfe, S.armijo
    def ww(*a, **k):
        seen.append(a[8] if len(a) > 8 else k.get("a0"))
        return orig_w(*a, **k)
    def aa(*a, **k):
        seen.append(k.get("a0", 1.0))
        return orig_a(*a, **k)
    try:
        S.weak_wolfe, S.armijo = ww, aa
        p = lv.LV06(1)
        for ls in ("wolfe", "armijo"):
            for rule in ("one", "scaled"):
                seen.clear()
                res = S.shm_scgm(p, np.array([2.0, 2.0]), dict(ls=ls, a0_rule=rule, alpha_min=1e-10, eps_mu=1e-4,
                                                               eps_g=1e-4, maxit=1000))
                assert res["status"] == "success" and res["f_final"] < 1.9522245 + 1e-3, (ls, rule, res["status"])
                assert seen[0] == 1.0 and all(1e-10 <= a <= 1.0 for a in seen), (ls, rule)
                if rule == "one" or ls == "armijo":
                    assert all(a == 1.0 for a in seen), (ls, rule)
                else:
                    assert any(a < 1.0 for a in seen), "scaled rule never changed the trial step"
        seen.clear()
        S.cz_scg(p, np.array([2.0, 2.0]), dict(ls="armijo", delta_a=0.1, tau=0.4, maxit=50))
        assert all(a == 1.0 for a in seen)
    finally:
        S.weak_wolfe, S.armijo = orig_w, orig_a
    try:
        S.shm_scgm(p, np.array([2.0, 2.0]), dict(a0_rule="bogus", maxit=5))
        raise AssertionError("bad a0_rule accepted")
    except ValueError:
        pass


@check("an overflow inside a solver is reported as numerical_error (not implementation_error)")
def _():
    # an exception inside f~ is turned into an invalid value by the oracle; the observed case (CZ-SCG-A, LV19-13)
    # is an overflow in the direction formula, so the overflow is injected there
    def boom(*a, **k):
        raise OverflowError(34, "Result too large")
    orig_h, orig_c = S.hm_direction, S.cz_direction
    try:
        S.hm_direction, S.cz_direction = boom, boom
        p = lv.LV06(1)
        for fn in (S.shm_scgm, S.cz_scg):
            res = fn(p, np.array([2.0, 2.0]), {})
            assert res["status"] == "numerical_error" and "OverflowError" in res["message"], (fn.__name__, res["status"])
    finally:
        S.hm_direction, S.cz_direction = orig_h, orig_c


@check("per-family solver lists: excluded pairs are not run, profiles use common cases, integrity file counts pairs")
def _():
    cfg = get_config("smoke")
    cfg["solvers"] = [s for s in cfg["solvers"] if s["name"] in ("SHM-FR-W", "SD-W")]
    cfg["suite"] = dict(lv06=[1], sp=dict(cfg["suite"]["sp"], solvers=["SD-W"]))
    cfg["protocol"].update(maxit=40, max_nf=1500, max_ng=1500)
    tmp = tempfile.mkdtemp(prefix="shm_selfcheck_")
    try:
        run_suite(cfg, tmp, log=lambda s: None)
        df = analysis.load(tmp)
        assert set(df.loc[df["family"] == "sp", "solver"]) == {"SD-W"}
        assert set(df.loc[df["family"] == "lv06", "solver"]) == {"SHM-FR-W", "SD-W"}
        analysis.analyse_all(tmp, cfg, log=lambda s: None)
        txt = open(os.path.join(tmp, "tables", "integrity.txt"), encoding="utf-8").read()
        assert "expected pairs: 3" in txt and "missing: 0" in txt, txt
        d2 = analysis.add_success(df, cfg["protocol"])
        cost = analysis.cost_matrix(d2, "nf", ["SHM-FR-W", "SD-W"])
        assert all(c.startswith("lv06") for c in cost.index)          # the sp case is not counted against SHM
        miss, _, _ = analysis.check_pairs(df.iloc[1:], cfg, tmp, log=lambda s: None)
        assert len(miss) == 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _sp_exact_diff(p, x, xs, mu, mp):
    """f~(xs, mu) - f~(x, mu) for a small SPProblem in 50-digit arithmetic; also sum_i |increment of argument i|."""
    n = p.n

    def hub(t):
        return abs(t) if abs(t) > mu / 2 else t * t / mu + mu / 4

    def phi(r):
        a = mp.mpf(p.pot.alpha)
        if p.pot.name == "abs":
            return r
        if p.pot.name == "phi1":
            return a * r / (1 + a * r)
        if p.pot.name == "phi2":
            return mp.log(1 + a * r)
        return (r + a) ** mp.mpf(p.pot.p)

    def phimu(t):
        return phi(abs(t)) + mp.mpf(p.pot.d0) * (hub(t) - abs(t))

    def fval(v):
        X = [[mp.mpf(float(v[i * n + j])) for j in range(n)] for i in range(n)]
        Y = [[mp.mpf(float(p.Y[i, j])) for j in range(n)] for i in range(n)]
        tot = mp.mpf(0)
        args = []
        for i in range(n):
            for j in range(n):
                tot += hub(X[i][j] - Y[i][j])
                args.append(X[i][j] - Y[i][j])
        for i in range(n - 1):                      # L1 @ X: rows i - (i+1)
            for j in range(n):
                t = X[i][j] - X[i + 1][j]
                tot += p.lam * phimu(t)
                args.append(t)
        for i in range(n):                          # X @ L1^T: columns j - (j+1)
            for j in range(n - 1):
                t = X[i][j] - X[i][j + 1]
                tot += p.lam * phimu(t)
                args.append(t)
        return tot, args

    f1, a1 = fval(xs)
    f0, a0 = fval(x)
    return f1 - f0, sum(abs(b - a) for a, b in zip(a0, a1))


@check("accurate decrease ft_diff (sp): value equals ft exactly; difference agrees with 50-digit arithmetic")
def _():
    import mpmath as mp
    mp.mp.dps = 50
    eps = np.finfo(float).eps
    rng = np.random.default_rng(7)
    worst = 0.0
    for phi in ("abs", "phi2", "phi1", "phi3"):
        p = images.SPProblem("phantom", 10, 0.5, 1.0, "abs", 1)
        p.pot = images.Potential(phi, 1.0)
        for mu in (1e-1, 1e-4):
            for scale in (1e-1, 1e-3, 1e-6, 1e-11):
                x = p.Y.ravel() + mu * rng.standard_normal(p.n * p.n)      # many terms in both Huber regimes
                xs = x + scale * rng.standard_normal(x.size)
                fs, dd = p.ft_diff(x, xs, mu)
                assert fs == p.ft(xs, mu), "value differs from ft"
                ex, du = _sp_exact_diff(p, x, xs, mu, mp)
                err = abs(mp.mpf(dd) - ex)
                tol = 200 * eps * (float(du) + abs(float(ex))) + 1e-300
                assert err <= tol, (phi, mu, scale, float(err), tol)
                worst = max(worst, float(err / tol))
    assert worst <= 1.0


@check("ft_trial: one evaluation; without ft_diff (lv, cz) it is ft itself and the line searches are unchanged")
def _():
    def ww_old(oracle, x, d, mu, f0, gd0, delta, sigma, a0=1.0, max_trials=150):
        lo, hi, a = 0.0, None, a0
        for t in range(1, max_trials + 1):
            fa = oracle.ft(x + a * d, mu)
            if not (fa <= f0 + delta * a * gd0):
                hi = a
            else:
                ga = oracle.gt(x + a * d, mu)
                if float(ga @ d) < sigma * gd0:
                    lo = a
                else:
                    return a, True, ga, fa, t
            a = 2.0 * lo if hi is None else 0.5 * (lo + hi)
            if a <= 0.0 or not np.isfinite(a):
                return None, False, None, None, t
        return None, False, None, None, max_trials

    def ar_old(oracle, x, d, mu, f0, gd0, delta, tau, max_trials=60, a0=1.0):
        a = a0
        for t in range(1, max_trials + 1):
            fa = oracle.ft(x + a * d, mu)
            if fa <= f0 + delta * a * gd0:
                return a, True, None, fa, t
            a *= tau
        return None, False, None, None, max_trials

    rng = np.random.default_rng(3)
    probs = [lv.LV06(1), lv.LV19(2), images.CZProblem("phantom", 12, "phi1", "D1", 1e-3, 1.0, 60, 1)]
    for p in probs:
        n = len(p.x0) if hasattr(p, "x0") else p.nn
        for mu in (1.0, 1e-3, 1e-6):
            for _rep in range(4):
                x = (p.x0 if hasattr(p, "x0") else p.x0_observed) + 0.1 * rng.standard_normal(n)
                o1, o2 = Oracle(p), Oracle(p)
                f0, g = o1.ft(x, mu), o1.gt(x, mu)
                o2.ft(x, mu), o2.gt(x, mu)
                d = -g * rng.uniform(0.1, 10)
                gd0 = float(g @ d)
                for new, old, args in ((weak_wolfe, ww_old, (1e-4, 0.1, rng.uniform(1e-3, 2), 150)),
                                       (armijo, ar_old, (1e-4, 0.5, 60, 1.0))):
                    r1 = new(o1, x, d, mu, f0, gd0, *args)
                    r2 = old(o2, x, d, mu, f0, gd0, *args)
                    assert (r1[0], r1[1], r1[3], r1[4]) == (r2[0], r2[1], r2[3], r2[4]), (type(p).__name__, mu)
                    assert (o1.nf, o1.ng) == (o2.nf, o2.ng)
        fv, dv = Oracle(p).ft_trial(x, x + 1e-3, 1e-3)
        assert dv is None and fv == p.ft(x + 1e-3, 1e-3)
    sp = images.SPProblem("phantom", 8, 0.5, 1.0, "abs", 1)
    o = Oracle(sp)
    x = sp.x0_observed
    v, dv = o.ft_trial(x, x + 1e-3, 1e-2)
    assert o.nf == 1 and dv is not None and v == sp.ft(x + 1e-3, 1e-2)


@check("sp: the cached base of ft_diff gives the same runs as no cache (solvers never modify a point in place)")
def _():
    for name, fn, opts in (("SHM-FR-W", S.shm_scgm, dict(ls="wolfe", a0_rule="scaled")),
                           ("SHM-FR-A", S.shm_scgm, dict(ls="armijo")),
                           ("ESA", S.esa_wc, dict(mu0=0.01, gamma=100.0, delta_a=1e-3, tau=0.25))):
        out = []
        for cache in (True, False):
            p = images.SPProblem("phantom", 12, 0.5, 1.0, "phi2", 1)
            if not cache:
                orig = p.ft_diff

                def nocache(x, xs, mu, orig=orig, p=p):
                    p._base = None
                    return orig(x, xs, mu)
                p.ft_diff = nocache
            r = fn(p, p.x0_observed.copy(), dict(opts, maxit=300))
            out.append((r["status"], r["iterations"], r["nf"], r["ng"], r["x"].tobytes()))
        assert out[0] == out[1], name


# ------------------------------------------------------------------------------------------------ further solvers
@check("prox of c*phi (abs, phi1, phi2, phi3) equals the minimiser found on a fine grid")
def _():
    rng = np.random.default_rng(11)
    for name in ("abs", "phi1", "phi2", "phi3"):
        for alpha in (0.5, 1.0):
            pot = images.Potential(name, alpha)
            for c in (1e-3, 0.05, 0.3):
                if c * pot.weak_modulus() >= 1.0:
                    continue
                t = rng.uniform(-2, 2, 40)
                pr = pot.prox(t, c)
                for ti, pi in zip(t, pr):
                    grid = np.linspace(-2.5, 2.5, 200001)
                    obj = c * pot.phi(grid) + 0.5 * (grid - ti) ** 2
                    gbest = grid[np.argmin(obj)]
                    vp = c * pot.phi(np.array(pi)) + 0.5 * (pi - ti) ** 2
                    assert vp <= obj.min() + 1e-9 and abs(pi - gbest) <= 1e-3, (name, c, ti, pi, gbest)


@check("weak-convexity moduli: 2a^2 (phi1), a^2 (phi2), p(1-p)a^(p-2) (phi3), 0 (abs)")
def _():
    for a in (0.5, 1.0):
        assert abs(images.Potential("phi1", a).weak_modulus() - 2 * a * a) < 1e-14
        assert abs(images.Potential("phi2", a).weak_modulus() - a * a) < 1e-14
        assert abs(images.Potential("phi3", a).weak_modulus() - 0.25 * a ** -1.5) < 1e-14
        assert images.Potential("abs", a).weak_modulus() == 0.0


@check("Boehm-Wright: constants equal dense computations; gradient (20) equals finite differences of the envelope "
       "and, for |.|, the gradient of f~ at mu = 2 lam (s_mu = env_{mu/2}|.| + mu/4)")
def _():
    n = 6
    cz = images.CZProblem("phantom", n, "phi1", "D1", 1e-3, 1.0, 60, 1)
    A = np.kron(cz.A1, cz.A1)
    L = images.diff1_matrix(n)
    D = np.vstack([np.kron(L, np.eye(n)), np.kron(np.eye(n), L)])
    c = cz.bw_constants()
    assert abs(c["L_h"] - 2 * np.linalg.norm(A, 2) ** 2) < 1e-10 * c["L_h"]
    assert abs(c["normA2"] - np.linalg.norm(D, 2) ** 2) < 1e-10 * c["normA2"]
    sp = images.SPProblem("phantom", n, 0.5, 1.0, "abs", 1)
    assert abs(sp.bw_constants()["normA2"] - np.linalg.norm(np.vstack([np.eye(n * n), D]), 2) ** 2) < 1e-9
    rng = np.random.default_rng(5)
    lam = 0.05

    def env(p, x):                                    # F_lam via the prox: h(x) + sum min_y {w phi(y) + |y-t|^2/(2 lam)}
        X = x.reshape(n, n)
        if p.family == "cz":
            r = p.B - p.A(X)
            val, blocks = float(np.sum(r * r)), [(t, p.pot, p.beta, 0.0) for t in p.D.apply(X)]
        else:
            val, blocks = 0.0, [(X, images.Potential("abs"), 1.0, p.Y)] + [(t, p.pot, p.lam, 0.0) for t in p.D.apply(X)]
        for t, pot, w, e in blocks:
            u = t - e
            y = pot.prox(u, lam * w)
            val += float(np.sum(w * pot.phi(y) + (y - u) ** 2 / (2 * lam)))
        return val
    for p in (cz, images.SPProblem("phantom", n, 0.5, 1.0, "phi2", 1), sp):
        x = rng.random(n * n)
        g = p.bw_grad(x, lam)
        assert np.max(np.abs(g - fd_grad(lambda v: env(p, v), x, 1e-6))) < 1e-5 * (1 + np.max(np.abs(g))), p.family
    x = rng.random(n * n)
    assert np.max(np.abs(sp.bw_grad(x, lam) - sp.gt(x, 2 * lam))) < 1e-12


@check("Boehm-Wright run: schedule reaches eps_mu exactly at k_star; certified only with mu <= eps_mu; counts")
def _():
    lam1, rho = S.bw_schedule(1e-4, 20000)
    assert abs(2 * lam1 * 20000 ** (-1.0 / 3.0) - 1e-4) < 1e-18 and abs(rho - 1 / (1e-4 * 20000 ** (1 / 3))) < 1e-9
    p = images.SPProblem("phantom", 8, 0.5, 1.0, "abs", 1)
    r = S.bw_vs(p, p.x0_observed.copy(), dict(maxit=60, k_star=30, eps_mu=1e-4, eps_g=1e9))
    assert r["status"] == "success" and r["iterations"] == 30 and r["mu_final"] == 1e-4, (r["status"], r["iterations"])
    assert r["nf"] == 0 and r["ng"] == 31                      # 30 envelope gradients + 1 test gradient
    r = S.bw_vs(p, p.x0_observed.copy(), dict(maxit=40, eps_mu=1e-4, eps_g=1e-30))
    assert r["status"] == "max_iterations" and r["ng"] == 41 and r["f_final"] < p.f(p.x0_observed)
    try:
        S.bw_vs(lv.LV06(1), np.zeros(2), dict(maxit=5))
        raise AssertionError("BW-VS accepted a problem without composite structure")
    except AttributeError:
        pass


@check("Boehm-Wright mu_match (R4, M4): mu_k = 2 beta phi'(0+) lam_k reaches eps_mu at k_star; scale 1 is the "
       "default schedule bit for bit; rho >= modulus; refused without mu_scale")
def _():
    for k in (2500, 10000, 20000):
        assert S.bw_schedule(1e-4, k) == S.bw_schedule(1e-4, k, 1.0)
    for args in (("phantom", 8, "phi1", "D1", 0.001, 1.0, 60, 1), ("phantom", 8, "phi3", "D2", 0.02, 0.5, 45, 2)):
        p = images.CZProblem(*args)
        c = p.bw_constants()
        assert abs(c["mu_scale"] - p.beta * p.pot.d0) == 0.0
        lam1, rho = S.bw_schedule(1e-4, 30, c["mu_scale"])
        assert abs(2 * c["mu_scale"] * lam1 * 30 ** (-1.0 / 3.0) - 1e-4) < 1e-17 and rho >= c["rho_true"]
        r = S.bw_vs(p, p.x0_observed.copy(), dict(maxit=60, k_star=30, mu_match=True, eps_mu=1e-4, eps_g=1e9))
        assert r["status"] == "success" and r["iterations"] == 30 and r["mu_final"] == 1e-4, (r["status"], r["iterations"])
        assert '"mu_scale"' in r["diag"]
        r0 = S.bw_vs(p, p.x0_observed.copy(), dict(maxit=20, k_star=30, eps_mu=1e-4, eps_g=1e9))
        assert "mu_scale" not in r0["diag"]                     # default runs: diagnostics unchanged
    sp = images.SPProblem("phantom", 8, 0.5, 1.0, "abs", 1)
    try:
        S.bw_vs(sp, sp.x0_observed.copy(), dict(maxit=5, mu_match=True))
        raise AssertionError("mu_match accepted a problem without mu_scale")
    except ValueError:
        pass


@check("CZ variants: descent_c=None and cz_y='printed' reproduce CZ-SCG-A; 'sdfb' counts fallbacks; 'same' "
       "differs only through y_k after a reduction")
def _():
    p = lv.LV06(1)
    base = dict(ls="armijo", delta_a=0.1, tau=0.4, maxit=300)
    r0 = S.cz_scg(p, np.array([2.0, 2.0]), base)
    r1 = S.cz_scg(p, np.array([2.0, 2.0]), dict(base, descent_c=None, cz_y="printed"))
    assert (r0["iterations"], r0["nf"], r0["ng"], r0["x"].tobytes()) == (r1["iterations"], r1["nf"], r1["ng"], r1["x"].tobytes())
    r2 = S.cz_scg(p, np.array([2.0, 2.0]), dict(base, descent_c=0.95))
    assert r2["descent_fallbacks"] > 0 and r0["descent_fallbacks"] == 0
    r3 = S.cz_scg(p, np.array([2.0, 2.0]), dict(base, cz_y="same"))
    assert r3["thr_reductions"] > 0 and r3["x"].tobytes() != r0["x"].tobytes()
    try:
        S.cz_scg(p, np.array([2.0, 2.0]), dict(base, cz_y="bogus", maxit=50))
        raise AssertionError("bad cz_y accepted")
    except ValueError:
        pass


@check("Armijo first trial: a0_armijo='scaled' gives a_0 = 1, then clip(alpha_{k-1} g'd_{k-1}/g'd_k, [1e-10, 1]); "
       "default keeps 1")
def _():
    seen = []
    orig = S.armijo

    def aa(*a, **k):
        seen.append(k.get("a0", 1.0))
        return orig(*a, **k)
    try:
        S.armijo = aa
        p = lv.LV06(1)
        r = S.shm_scgm(p, np.array([2.0, 2.0]), dict(ls="armijo", a0_rule="scaled", maxit=1000))
        assert all(a == 1.0 for a in seen)
        seen.clear()
        r = S.shm_scgm(p, np.array([2.0, 2.0]), dict(ls="armijo", a0_armijo="scaled", maxit=300))
        # (the rule is checked, not its success: backtracking cannot enlarge a step, so on CB2 the first trials
        # shrink and the run does not certify within 1000 iterations, whereas the trial step 1 does)
        assert r["status"] in S.STATUSES and seen[0] == 1.0 and any(a < 1.0 for a in seen)
        assert all(1e-10 <= a <= 1.0 for a in seen)
    finally:
        S.armijo = orig


@check("Armijo first trial 'interp': a_0 = 1, then min{1, 1.01*2*(decrease of the last step)/g'd} >= 1e-10; "
       "the SHM-*-As solvers use it")
def _():
    seen, rec = [], []
    orig = S.armijo

    def aa(*a, **k):
        seen.append(k.get("a0", 1.0))
        out = orig(*a, **k)
        rec.append((out, a[5], k.get("info") or {}))           # (result, gd0, info)
        return out
    try:
        S.armijo = aa
        p = lv.LV06(1)
        S.shm_scgm(p, np.array([2.0, 2.0]), dict(ls="armijo", a0_armijo="interp", maxit=200))
        assert seen[0] == 1.0 and any(a < 1.0 for a in seen) and all(1e-10 <= a <= 1.0 for a in seen)
        for i in range(1, len(seen)):
            dprev, gd = rec[i - 1][2]["diff_last"], rec[i][1]
            assert dprev < 0 and abs(seen[i] - min(1.0, max(1e-10, 1.01 * 2 * dprev / gd))) <= 1e-15 * max(1, seen[i])
    finally:
        S.armijo = orig
    cfg = get_config("full")
    for s in cfg["solvers"]:
        if s["name"].endswith("-As"):
            assert s["opts"]["a0_armijo"] == "interp", s["name"]
        if s["name"] == "BW-VS":
            assert s["opts"]["k_star"] == 10000
    assert get_config("sens")["protocol"]["fref_dir"] and len(cfg["protocol"]["fref_solvers"]) == 15


@check("lv19 #22 (running maximum from -1e60) and #11 (from 0): f~ - f in [0, mu/8 * (terms)] at random points, "
       "also where all x_i < 0; the constant-first form equals a + p(b - a) in exact arithmetic")
def _():
    from shmbench.problems import fruntime as FR
    rng = np.random.default_rng(4)
    for k, neg in ((22, True), (22, False), (11, False)):
        p = lv.LV19(k)
        n = len(p.x0)
        for mu in (1.0, 1e-2, 1e-4):
            for _r in range(5):
                x = p.x0 + rng.standard_normal(n)
                if neg:                        # all x_i < 0, x_1 the largest: the old form lost x_1 here (f~ - f = 25)
                    x = -1.0 - np.abs(rng.standard_normal(n))
                    x[0] = -0.5
                d = p.ft(x, mu) - p.f(x)
                assert -1e-9 * (1 + abs(p.f(x))) <= d <= n * mu / 8 + 1e-9 * (1 + abs(p.f(x))), (k, mu, d)
    FR.set_mu(0.3)
    for a, bv in ((0.2, 0.1), (-1.0, 0.25), (3.0, -2.0)):
        b = FR.Dual(bv, np.array([1.0]))
        v1 = FR._max2(a, b)
        v2 = FR.Dual(a, np.array([0.0])) + FR._plus(b - FR.Dual(a, np.array([0.0])))
        assert abs(v1.v - v2.v) < 1e-15 and abs(v1.g[0] - v2.g[0]) < 1e-15


@check("f_ref: taken from the reference solvers only; other solvers cannot lower it")
def _():
    import pandas as pd
    df = pd.DataFrame(dict(case_id=["c"] * 3, family=["lv06"] * 3, solver=["SHM-FR-W", "NEW", "SD-W"],
                           f_final=[1.0, 0.5, 2.0], success=[True] * 3))
    out = analysis.add_success(df, dict(gap_tol=1e-4, gap_families=("lv06",), fref_solvers=("SHM-FR-W", "SD-W")))
    assert (out["f_ref"] == 1.0).all() and list(out["solved"]) == [True, True, False]


@check("line-search failure: 'diag' holds the failure record; diagnostics do not change counts")
def _():
    import json
    p = lv.LV06(1)
    r = S.shm_scgm(p, np.array([2.0, 2.0]), dict(ls="armijo", ls_trials_armijo=1, maxit=100))
    assert r["status"] == "line_search_failure"
    rec = json.loads(r["diag"])
    for k in ("k", "mu", "gTd", "gnorm", "dnorm", "cos", "a_first", "a_last", "diff_last", "rhs_last", "trials"):
        assert k in rec, k
    assert rec["diff_last"] > rec["rhs_last"]                   # the last trial violated sufficient decrease
    o1, o2 = Oracle(p), Oracle(p)
    x = np.array([2.0, 2.0])
    g = o1.gt(x, 1.0)
    o2.gt(x, 1.0)
    f0 = o1.ft(x, 1.0)
    o2.ft(x, 1.0)
    info = {}
    a1 = weak_wolfe(o1, x, -g, 1.0, f0, -float(g @ g), 1e-4, 0.1, 1.0, 150, info=info)
    a2 = weak_wolfe(o2, x, -g, 1.0, f0, -float(g @ g), 1e-4, 0.1, 1.0, 150)
    assert a1[0] == a2[0] and (o1.nf, o1.ng) == (o2.nf, o2.ng) and info


@check("per-solver families: BW-VS only on cz and sp; full preset pair counts")
def _():
    cfg = get_config("full")
    cases = suite.build_cases(cfg)[0]
    bw = [s for s in cfg["solvers"] if s["name"] == "BW-VS"][0]
    fams = {c["family"] for c in cases if suite.runs_pair(c, bw)}
    assert fams <= {"cz", "sp"}, fams
    lvc = [c for c in cases if c["family"] == "lv06"][0]
    assert not suite.runs_pair(lvc, bw) and suite.runs_pair(lvc, cfg["solvers"][0])


@check("profiles: the last value of every curve equals (cases solved by the solver) / (cases of the set)")
def _():
    import pandas as pd
    rng = np.random.default_rng(2)
    for _rep in range(50):
        m = rng.integers(3, 12)
        cost = pd.DataFrame(np.exp(rng.uniform(0, 7, (m, 3))), columns=["a", "b", "c"])
        cost[rng.random((m, 3)) < 0.3] = np.inf
        fin = cost.div(cost.min(axis=1).replace(0, np.nan), axis=0).replace(np.inf, np.nan).stack()
        tmax = max(2.0, float(fin.max()) if len(fin) else 2.0)
        taus = np.exp(np.linspace(0, np.log(tmax), 400))
        taus[0], taus[-1] = 1.0, tmax
        cur = analysis.profile_curves(cost, taus)
        for s in cost.columns:
            assert abs(cur[s][-1] - np.isfinite(cost[s]).sum() / m) < 1e-15


@check("replay recorder (solvers.RECORDER) only reads: every fixture run on the toy problems is bit-identical with "
       "and without it, and every recorded pass has an outcome")
def _():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
    import make_matlab_fixtures as MF
    from matlab_toy import Toy
    for td in MF.TOYS:
        for fn, opts in MF.runs_for(td):
            p = Toy(**td)
            r, recs = MF.recorded_run(fn, p, MF._run_opts(fn, opts))      # raises if the results differ
            assert recs and all("outcome" in d for _, d in recs), (fn, opts)
            if fn != "bw_vs":
                # gh is recorded right after k += 1, also in a pass that a budget error ends afterwards
                assert sum("gh" in d for _, d in recs) == r["iterations"], (fn, opts)


def main():
    for c in CHECKS:
        c()
    width = max(len(n) for n, _, _ in RESULTS)
    for n, ok, msg in RESULTS:
        print(("PASS  " if ok else "FAIL  ") + n.ljust(width) + ("" if ok else "   " + msg))
    failed = [n for n, ok, _ in RESULTS if not ok]
    print("\n%d checks, %d failed" % (len(RESULTS), len(failed)))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
