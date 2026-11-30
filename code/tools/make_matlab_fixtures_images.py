"""Reference values ("fixtures") for the MATLAB port: the image problems (cz, sp), computed by the
verified Python code.  Criteria fixed in advance: relative difference <= 1e-12 for
f, f~, grad f~ at mu in {1, 1e-2, 1e-4, 1e-6} (including points inside the quadratic branch of every smoothed term
and points that straddle it), the sp termwise difference ft_diff, the Boehm-Wright constants and gradient (20),
and the proximal mappings.  Tiny problems (16 x 16 images); no benchmark case is run.
Usage (from code/):  python tools/make_matlab_fixtures_images.py ../matlab/tests/fixtures"""
import os
import sys

import numpy as np
from scipy.io import savemat

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from shmbench.suite import instantiate               # noqa: E402
from shmbench.problems.images import Potential       # noqa: E402

MUS = [1.0, 1e-2, 1e-4, 1e-6]
SIDE = 16
CZ = [(phi, D, beta, alpha) for D in ("D0", "D1", "D2") for phi in ("phi1", "phi2", "phi3")
      for beta, alpha in ((0.001, 1.0), (0.02, 0.5))]
SP = [(phi, dens) for phi in ("abs", "phi1", "phi2") for dens in (0.5, 0.9)]


def specs():
    out = []
    for phi, D, beta, alpha in CZ:
        out.append(dict(kind="cz", image="phantom", side=SIDE, phi=phi, D=D, beta=beta, alpha=alpha, snr=60, seed=1,
                        start="observed"))
    for phi, dens in SP:
        out.append(dict(kind="sp", image="phantom", side=SIDE, density=dens, lam=1.0, phi=phi, seed=1))
    return out


def points(p, x0, rng, mu):
    """x0, a random point, and points whose smoothed terms are (i) all inside the quadratic branch |t| <= mu/2,
    (ii) on both sides of it; for sp also (iii) with the data term inside it."""
    nn = p.n * p.n
    pts = {"x0": x0.copy(), "rand": rng.random(nn)}
    if p.family == "cz" and p.D.kind == "D0":
        pts["inside"] = mu * 0.2 * (rng.random(nn) - 0.5)
        pts["straddle"] = mu * 2.0 * (rng.random(nn) - 0.5)
    else:
        pts["inside"] = 0.5 + mu * 0.05 * (rng.random(nn) - 0.5)
        pts["straddle"] = 0.5 + mu * 1.0 * (rng.random(nn) - 0.5)
    if p.family == "sp":
        pts["inside_data"] = p.Y.ravel() + mu * 0.2 * (rng.random(nn) - 0.5)
    return pts


def inside_fraction(p, x, mu):
    """Share of the smoothed potential terms (and data terms for sp) with |t| <= mu/2 (report)."""
    X = x.reshape(p.n, p.n)
    t = np.concatenate([q.ravel() for q in p.D.apply(X)])
    if p.family == "sp":
        t = np.concatenate([t, (X - p.Y).ravel()])
    return float(np.mean(np.abs(t) <= mu / 2))


def main(out):
    rng = np.random.default_rng(2026)
    data, report = {}, []
    for k, spec in enumerate(specs(), 1):
        p, x0 = instantiate(spec)
        pre = "c%d_" % k
        inst = dict(kind=spec["kind"], name=p.name, X0=p.X0)
        if spec["kind"] == "cz":
            inst.update(B=p.B, A1=p.A1, D=spec["D"], phi=spec["phi"], beta=float(spec["beta"]),
                        alpha=float(spec["alpha"]), p=0.5)
            w = p.beta
        else:
            inst.update(Y=p.Y, phi=spec["phi"], lam=float(spec["lam"]), alpha=1.0)
            w = p.lam
        data.update({pre + key: v for key, v in inst.items()})
        Xs, MU, FT, GT, LBL, BW, HASBW, XS, FS, DD, INS = [], [], [], [], [], [], [], [], [], [], []
        for mu in MUS:
            for lbl, x in points(p, x0, rng, mu).items():
                Xs.append(x)
                MU.append(mu)
                LBL.append(lbl)
                FT.append(p.ft(x, mu))
                GT.append(p.gt(x, mu))
                INS.append(inside_fraction(p, x, mu))
                lam = mu / 2.0                                        # BW: our mu = 2 lam
                ok = lam * w * p.pot.weak_modulus() < 1.0
                HASBW.append(ok)
                BW.append(p.bw_grad(x, lam) if ok else np.full(x.size, np.nan))
                if spec["kind"] == "sp":
                    xs = x + 1e-3 * mu * (rng.random(x.size) - 0.5)
                    fs, dd = p.ft_diff(x, xs, mu)
                    XS.append(xs)
                    FS.append(fs)
                    DD.append(dd)
        data.update({pre + "X": np.array(Xs), pre + "MU": np.array(MU), pre + "FT": np.array(FT),
                     pre + "GT": np.array(GT), pre + "BW": np.array(BW), pre + "HASBW": np.array(HASBW, float),
                     pre + "INSIDE": np.array(INS), pre + "LBL": np.array(LBL, dtype=object),
                     pre + "F": np.array([p.f(x0), p.f(Xs[1])]), pre + "FX": np.array([x0, Xs[1]])})
        c = p.bw_constants()
        data.update({pre + "L_h": c["L_h"], pre + "normA2": c["normA2"], pre + "rho_true": c["rho_true"]})
        if spec["kind"] == "sp":
            data.update({pre + "XS": np.array(XS), pre + "FS": np.array(FS), pre + "DD": np.array(DD)})
        report.append("%s: inside-branch share at the 'inside' points %.2f, at 'straddle' %.2f"
                      % (p.name, min(f for f, l in zip(INS, LBL) if l == "inside"),
                         float(np.mean([f for f, l in zip(INS, LBL) if l == "straddle"]))))
    data["ncases"] = len(specs())
    # proximal mappings of c*phi(|.|): t on both sides of the threshold c*phi'(0+), zero, large values
    PX = {}
    j = 0
    for name in ("abs", "phi1", "phi2", "phi3"):
        for alpha in (1.0, 0.5):
            pot = Potential(name, alpha)
            for c in (1e-6, 1e-3, 0.05, 0.3):
                if name != "abs" and c * pot.weak_modulus() >= 1.0:
                    continue
                j += 1
                th = c * pot.d0
                t = np.concatenate([[0.0, th, -th, th * (1 + 1e-12), -th * (1 + 1e-12), th * (1 - 1e-12)],
                                    th * np.linspace(-5, 5, 41), [10.0, -10.0, 1e3]])
                PX.update({"p%d_name" % j: name, "p%d_alpha" % j: alpha, "p%d_c" % j: c, "p%d_t" % j: t,
                           "p%d_y" % j: pot.prox(t, c)})
    PX["nprox"] = j
    data.update(PX)
    savemat(os.path.join(out, "images.mat"), data, do_compression=True)
    print("image fixtures: %d cases, %d prox sets written to %s" % (len(specs()), j, out))
    for line in report:
        print("  " + line)


if __name__ == "__main__":
    main(os.path.abspath(sys.argv[1]))
