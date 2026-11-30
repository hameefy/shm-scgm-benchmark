"""Reference values ("fixtures") for the MATLAB port: the Luksan-Vlcek problems, computed by the verified
Python code.  Criterion fixed in advance: relative difference <= 1e-12 for the partial
functions and gradients (lv06), f, f~ and grad f~ at mu in {1, 1e-2, 1e-4, 1e-6}.  Points: the standard start x0, a
perturbed start, and late iterates of a short SHM-FR-W run (near a solution several pieces of the maximum are
nearly active, so the smoothing recursion takes its middle branch); the share of middle-branch steps is reported.
No benchmark case is run (runs of at most 60 iterations on single problems).
Usage (from code/):  python tools/make_matlab_fixtures_lv.py ../matlab/tests/fixtures lv06"""
import os
import sys

import numpy as np
from scipy.io import savemat

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from shmbench import solvers as S                    # noqa: E402
from shmbench.problems import lv                    # noqa: E402

MUS = [1.0, 1e-2, 1e-4, 1e-6]


def middle_share(F, mu):
    """Share of the steps of the smoothing recursion of max_i F_i that take the middle branch |t| < mu/2."""
    m, mid, h = float(F[0]), 0, mu / 2
    for i in range(1, len(F)):
        t = float(F[i]) - m
        if t >= h:
            m += t
        elif t > -h:
            m += (t + h) ** 2 / (2 * mu)
            mid += 1
    return mid / max(1, len(F) - 1)


def run_points(p, mu_stop):
    """Iterates of a short SHM-FR-W run (recorder; the run itself is unchanged): passes 20, 40, 60."""
    recs = []
    S.RECORDER = lambda state, dec: recs.append(state["x"])
    try:
        S.shm_scgm(p, p.x0.copy(), dict(kind="FR", ls="wolfe", a0_rule="scaled", alpha_min=1e-10, maxit=60,
                                         eps_mu=mu_stop, eps_g=1e-4, max_nf=3000, max_ng=3000))
    finally:
        S.RECORDER = None
    return [recs[j] for j in (20, 40, 60) if j < len(recs)]


def lv06(out):
    rng = np.random.default_rng(606)
    data, report, k = {}, [], 0
    for nx in lv.available("lv06"):
        k += 1
        p = lv.LV06(nx)
        pre = "c%d_" % k
        pts = [("x0", p.x0.copy()), ("perturbed", p.x0 + 0.1 * rng.standard_normal(p.n) * np.maximum(1.0, np.abs(p.x0)))]
        pts += [("iterate%d" % j, x) for j, x in enumerate(run_points(p, 1e-4), 1)]
        Xs, MU, LBL, FT, GT, OKF, OKG, MID = [], [], [], [], [], [], [], []
        PF, PJ = [], []
        for lbl, x in pts:
            try:
                F, J = p.partials(x)
                PF.append(F)
                PJ.append(J)
            except (OverflowError, ZeroDivisionError, ValueError, FloatingPointError):
                PF.append(np.full(p.na * (2 if p.iext == 0 else 1), np.nan))
                PJ.append(np.full((len(PF[-1]), p.n), np.nan))
            for mu in MUS:
                Xs.append(x)
                MU.append(mu)
                LBL.append(lbl)
                try:
                    FT.append(p.ft(x, mu))
                    GT.append(p.gt(x, mu))
                    OKF.append(1.0)
                    MID.append(middle_share(p.partials(x)[0], mu))
                except (OverflowError, ZeroDivisionError, ValueError, FloatingPointError):
                    FT.append(np.nan)
                    GT.append(np.full(p.n, np.nan))
                    OKF.append(0.0)
                    MID.append(np.nan)
        data.update({pre + "nx": nx, pre + "n": p.n, pre + "na": p.na, pre + "iext": p.iext,
                     pre + "x0": p.x0.reshape(-1, 1), pre + "X": np.array(Xs), pre + "MU": np.array(MU),
                     pre + "LBL": np.array(LBL, dtype=object), pre + "FT": np.array(FT), pre + "GT": np.array(GT),
                     pre + "OK": np.array(OKF), pre + "MID": np.array(MID),
                     pre + "PX": np.array([x for _, x in pts]), pre + "PF": np.array(PF), pre + "PJ": np.array(PJ),
                     pre + "F": np.array([p.f(x) for _, x in pts])})
        mids = [m for m in MID if np.isfinite(m) and m > 0]
        report.append("LV06-%02d: n %d, %d points x 4 mu, middle-branch share max %.2f (%d of %d evaluations > 0)"
                      % (nx, p.n, len(pts), max(mids) if mids else 0.0, len(mids), len(MID)))
    data["ncases"] = k
    savemat(os.path.join(out, "lv06.mat"), data, do_compression=True)
    print("lv06 fixtures: %d problems written to %s" % (k, out))
    for line in report:
        print("  " + line)


def lv19(out):
    """lv19: f, f~ (forward mode with the smoothing rules of fruntime) and grad f~.  Points as for lv06, plus for
    #22 the all-negative point of the #22 check.  The share of smoothed |.| and max(0, .) evaluations in their middle
    branch (|t| <= mu/2) is counted by wrapping fruntime._huber and _plus during the fixture computation only."""
    from shmbench.problems import fruntime as FR
    cnt = {"mid": 0, "all": 0}
    h0, p0 = FR._huber, FR._plus

    def huber(t):
        cnt["all"] += 1
        cnt["mid"] += abs(t.v) <= FR._STATE["mu"] / 2
        return h0(t)

    def plus(t):
        cnt["all"] += 1
        cnt["mid"] += abs(t.v) < FR._STATE["mu"] / 2
        return p0(t)
    rng = np.random.default_rng(1919)
    data, report, k = {}, [], 0
    for nx in lv.available("lv19"):
        k += 1
        p = lv.LV19(nx)
        pre = "c%d_" % k
        pts = [("x0", p.x0.copy()), ("perturbed", p.x0 + 0.1 * rng.standard_normal(p.n) * np.maximum(1.0, np.abs(p.x0)))]
        pts += [("iterate%d" % j, x) for j, x in enumerate(run_points(p, 1e-4), 1)]
        if nx == 22:
            pts.append(("allnegative", -np.abs(p.x0) - 0.5))
        Xs, MU, LBL, FT, GT, OKF, MID = [], [], [], [], [], [], []
        FR._huber, FR._plus = huber, plus
        try:
            for lbl, x in pts:
                for mu in MUS:
                    Xs.append(x)
                    MU.append(mu)
                    LBL.append(lbl)
                    cnt["mid"] = cnt["all"] = 0
                    try:
                        p._cache.clear()
                        FT.append(p.ft(x, mu))
                        GT.append(p.gt(x, mu))
                        OKF.append(1.0)
                        MID.append(cnt["mid"] / cnt["all"] if cnt["all"] else np.nan)
                    except (OverflowError, ZeroDivisionError, ValueError, FloatingPointError):
                        FT.append(np.nan)
                        GT.append(np.full(p.n, np.nan))
                        OKF.append(0.0)
                        MID.append(np.nan)
        finally:
            FR._huber, FR._plus = h0, p0
        p._cache.clear()
        FV = []
        for _, x in pts:
            try:
                FV.append(p.f(x))
            except (OverflowError, ZeroDivisionError, ValueError, FloatingPointError):
                FV.append(np.nan)
        data.update({pre + "nx": nx, pre + "n": p.n, pre + "x0": p.x0.reshape(-1, 1), pre + "X": np.array(Xs),
                     pre + "MU": np.array(MU), pre + "LBL": np.array(LBL, dtype=object), pre + "FT": np.array(FT),
                     pre + "GT": np.array(GT), pre + "OK": np.array(OKF), pre + "MID": np.array(MID),
                     pre + "PX": np.array([x for _, x in pts]), pre + "F": np.array(FV)})
        mids = [m for m in MID if np.isfinite(m)]
        report.append("LV19-%02d: n %d, %d points x 4 mu, middle-branch share of smoothed |.|/max: max %.2f, "
                      "evaluations with any %d of %d, errors %d" % (nx, p.n, len(pts), max(mids) if mids else float("nan"),
                                                                    sum(m > 0 for m in mids), len(MID),
                                                                    int(len(OKF) - sum(OKF))))
    data["ncases"] = k
    savemat(os.path.join(out, "lv19.mat"), data, do_compression=True)
    print("lv19 fixtures: %d problems written to %s" % (k, out))
    for line in report:
        print("  " + line)


if __name__ == "__main__":
    out = os.path.abspath(sys.argv[1])
    for fam in sys.argv[2:] or ["lv06", "lv19"]:
        {"lv06": lv06, "lv19": lv19}[fam](out)
