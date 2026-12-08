"""Solvers: SHM-SCGM (the method of the paper, Algorithm 1), the smoothing conjugate gradient method of Chen and Zhou
(SCG, Algorithm 2.2 of their paper, as printed), steepest descent with the same smoothing rule, and the extrapolated
smoothing gradient algorithm ESA of Wang and Chen (2022, as printed).

Common interface:  result = solver(problem, x0, options)  with identical result fields for all solvers.
Unknown option names raise ValueError (a misspelled parameter can never be ignored silently).

Stopping test (identical for every solver; manuscript eq. (3.6)): a pair (z, mu) is certified if
    mu <= eps_mu  and  ||grad f~(z, mu)|| <= eps_g .
It is applied to the current pair at the start of every pass, and to (x_{k+1}, mu_k) with the old-level gradient
BEFORE a threshold reduction of mu.  The returned point, mu_final and gnorm_final are the certified pair.
"""
import math
import time

import numpy as np

from .oracle import Oracle, BudgetExceeded, NonFiniteGradient
from .linesearch import weak_wolfe, armijo

COMMON = dict(mu0=1.0, eta=0.5, gamma=1.0, eps_mu=1e-4, eps_g=1e-4, maxit=1000, max_nf=None, max_ng=None,
              ls="wolfe", delta_w=1e-4, sigma=0.1, delta_a=1e-4, tau=0.5, ls_trials_wolfe=150,
              ls_trials_armijo=60, record_history=False,
              a0_rule="one", alpha_min=1e-10,     # first Wolfe trial step: "one" (a_k = 1) or "scaled" (below)
              a0_armijo="one")                    # first Armijo trial step: "one", "scaled" or "interp" (below)
SHM_OPTS = dict(kind="FR", rho=50.0, nu=0.05, r=0.4, align=True, restart="proj")
CZ_OPTS = dict(eps0=1e-10, rr=1.0,
               cz_y="printed",       # "printed": y_k with g_{k+1} at mu_{k+1} after a reduction; "same": same-level y_k
               descent_c=None)       # None: fallback to -g only if g^T d >= 0; c: also if g^T d > -c ||g||^2
ESA_OPTS = dict(s0=1.0)
BW_OPTS = dict(k_star=None,          # Boehm-Wright: iteration at which mu (ours) reaches eps_mu; None = maxit
               mu_match=False)       # True: mu_k = 2 beta phi'(0+) lam_k (cz; R4, M4); False: mu_k = 2 lam_k
STATUSES = ("success", "max_iterations", "max_function_evaluations", "line_search_failure", "numerical_error",
            "stalled", "invalid_initial_point", "implementation_error")


RECORDER = None
"""Diagnostics hook for the lockstep replay test of the MATLAB port (tools/make_matlab_fixtures.py); None in every
benchmark run.  If set, it is called at the top of every pass of a main loop with (state, dec): `state` holds copies
of the loop variables, `dec` is a dict that the pass fills with its decisions (outcome, branch, first trial, trials,
accepted step, ...).  Nothing is read back from the hook, so a run takes the same decisions with or without it."""


def _record(state, dec):
    def cp(v):
        if isinstance(v, np.ndarray):
            return v.copy()
        if isinstance(v, dict):
            return {kk: cp(vv) for kk, vv in v.items()}
        return v
    RECORDER(cp(state), dec)


def _log_snap(log):
    return dict(branches=dict(log["branches"]), ls_trials=log["ls_trials"], thr_reductions=log["thr_reductions"],
                safeguard_reductions=log["safeguard_reductions"], min_cos=log["min_cos"], a0_clipped=log["a0_clipped"])


def _merge(defaults, options, allowed_extra=()):
    unknown = set(options) - set(defaults) - set(allowed_extra)
    if unknown:
        raise ValueError("unknown solver option(s): %s" % sorted(unknown))
    out = dict(defaults)
    out.update(options)
    return out


# ----------------------------------------------------------------------------------------------- directions
def beta_value(kind, g, gprev, dprev, y):
    """Conjugate parameter; None means 'undefined' (denominator <= 0 for HS and DY)."""
    ng2 = float(gprev @ gprev)
    if kind == "FR":
        return float(g @ g) / ng2
    if kind == "PRP":
        return float(g @ y) / ng2
    den = float(dprev @ y)
    if den <= 0.0:
        return None
    if kind == "HS":
        return float(g @ y) / den
    if kind == "DY":
        return float(g @ g) / den
    raise ValueError("unknown conjugate parameter " + kind)


def hm_direction(start, g, gprev, dprev, y, kind, rho, nu, r, align=True, restart="proj"):
    """Direction (3.2)-(3.3) of the manuscript. Returns (d, branch), branch in steepest / spectral / restart.
    Ablations (both keep the bounds of Lemma 4.1, so the theory still applies):
      align=False     drop the alignment test g^T g_{k-1} < r ||g||^2 (Lemma 4.1 does not use it);
      restart='sd'    use d = -g in the restart branch instead of the projection along p_k = y_{k-1}."""
    if start:
        return -g, "steepest"
    beta = beta_value(kind, g, gprev, dprev, y)
    ng2 = float(g @ g)
    if beta is not None:
        theta = 1.0 + max(0.0, beta * float(g @ dprev) / ng2)
        aligned = (not align) or float(g @ gprev) < r * ng2
        if abs(beta) * np.linalg.norm(dprev) <= rho * math.sqrt(ng2) and aligned:
            return -theta * g + beta * dprev, "spectral"
    if restart == "sd":
        return -g, "restart"
    p = y
    pn2 = float(p @ p)
    if pn2 == 0.0:
        return -g, "restart"
    return -g + nu * float(g @ p) / pn2 * p, "restart"


def cz_direction(g, d, s, y, eps0, rr, info=None):
    """Step 3 of Algorithm 2.2 of Chen and Zhou (2010), as printed:
    d = -g + (g^T z/d^T z - 2 |z|^2 g^T d/(d^T z)^2) d + (g^T d/d^T z) z,
    z = y + (eps0 |g|^rr + max{0, -s^T y/s^T s}) s.
    Undefined cases (d^T z = 0, non-finite result, no descent direction) fall back to -g and are counted as
    'restart' (the paper does not define them).  If a dict is passed as `info`, d^T z and the two coefficients are
    stored in it (diagnostics only)."""
    ss = float(s @ s)
    z = y + (eps0 * np.linalg.norm(g) ** rr + max(0.0, -float(s @ y) / ss if ss > 0 else 0.0)) * s
    dz = float(d @ z)
    if info is not None:
        info.update(dz=dz, znorm=float(np.linalg.norm(z)))
    if dz == 0.0 or not np.isfinite(dz):
        return -g, "restart"
    gz, gd = float(g @ z), float(g @ d)
    dn = -g + (gz / dz - 2.0 * float(z @ z) * gd / dz ** 2) * d + (gd / dz) * z
    if info is not None:                                 # after dn: an overflow is raised at the same place as before
        info.update(coef_d=gz / dz - 2.0 * float(z @ z) * gd / dz ** 2, coef_z=gd / dz)
    if not np.all(np.isfinite(dn)) or float(g @ dn) >= 0.0:
        return -g, "restart"
    return dn, "spectral"


def _certified(mu, gnorm, o):
    return mu <= o["eps_mu"] and gnorm <= o["eps_g"]


def _new_log():
    return dict(branches={"steepest": 0, "spectral": 0, "restart": 0, "fallback": 0}, ls_trials=0, thr_reductions=0,
                safeguard_reductions=0, history=[], exit="", min_cos=float("nan"), a0_clipped=0, diag="")


def _diag_json(**kw):
    """Compact JSON record of a line-search failure (diagnostics only; nothing here influences a run)."""
    import json

    def conv(v):
        if isinstance(v, (float, np.floating)):
            return float("%.6e" % v) if np.isfinite(v) else str(v)
        return v
    return json.dumps({k: conv(v) for k, v in kw.items()}, sort_keys=True)


# ------------------------------------------------------------------------------------------------- driver
def _run(method, problem, x0, options):
    o = _merge({**COMMON, **SHM_OPTS, **CZ_OPTS}, options, allowed_extra=("name",))
    orc = Oracle(problem, o["max_nf"], o["max_ng"])
    x = np.array(x0, dtype=float).copy()
    mu = o["mu0"]
    t0, c0 = time.perf_counter(), time.process_time()
    log = _new_log()
    status, msg, k, g = "max_iterations", "", 0, None
    gprev = dprev = y = s_prev = None
    a_prev = gd_prev = df_prev = None               # last accepted step, its slope g^T d, its decrease of f~
    dec = {}                                        # decisions of the current pass (RECORDER only)
    try:
        f = orc.ft(x, mu)
        if not np.isfinite(f):
            return _result(problem, orc, x, mu, 0, "invalid_initial_point", "f~(x0) not finite", log, t0, c0, None)
        g = orc.gt(x, mu)
        start = True
        while True:
            dec = {}
            if RECORDER is not None:
                _record(dict(k=k, x=x, mu=mu, f=f, g=g, start=start, gprev=gprev, dprev=dprev, y=y, s_prev=s_prev,
                             a_prev=a_prev, gd_prev=gd_prev, df_prev=df_prev, nf=orc.nf, ng=orc.ng,
                             log=_log_snap(log)), dec)
            gn = float(np.linalg.norm(g))
            if _certified(mu, gn, o):                                   # line 3 of Algorithm 1
                status, log["exit"] = "success", "current"
                dec["outcome"] = "current"
                break
            if gn == 0.0:                                               # safeguard reduction (g_k = 0 exactly)
                dec["outcome"] = "safeguard"
                mu *= o["eta"]
                log["safeguard_reductions"] += 1
                g = orc.gt(x, mu)
                f = orc.ft(x, mu)
                start = True
                continue
            if k >= o["maxit"]:
                status = "max_iterations"
                dec["outcome"] = "max_iterations"
                break
            if o["record_history"]:
                log["history"].append((k, f, gn, mu))
            if method == "SHM":
                d, br = hm_direction(start, g, gprev, dprev, y, o["kind"], o["rho"], o["nu"], o["r"],
                                     o["align"], o["restart"])
            elif method == "CZ":
                cinfo = {}
                d, br = (-g, "steepest") if start else cz_direction(g, dprev, s_prev, y, o["eps0"], o["rr"], cinfo)
            elif method == "SD":
                d, br = -g, "steepest"
            else:
                raise ValueError(method)
            gd0 = float(g @ d)
            if method == "CZ" and o["descent_c"] is not None and br == "spectral" and gd0 > -o["descent_c"] * gn * gn:
                # variant CZ-SCG-A-sdfb: sufficient-descent fallback g^T d <= -c ||g||^2, else d = -g
                d, br, gd0 = -g, "fallback", -float(g @ g)
            dec["branch"] = br
            log["branches"][br] += 1
            if not gd0 < 0.0:                                   # cannot happen for SHM (Lemma 4.1); guard for CZ
                d, gd0 = -g, -float(g @ g)
            dn_ = float(np.linalg.norm(d))
            cos_ = -gd0 / (gn * dn_) if dn_ > 0 else float("nan")
            if not (log["min_cos"] <= cos_):                     # nan-safe running minimum of cos(-g, d)
                log["min_cos"] = cos_
            if o["a0_rule"] not in ("one", "scaled") or o["a0_armijo"] not in ("one", "scaled", "interp"):
                raise ValueError("a0_rule")
            a0 = 1.0
            rule = o["a0_rule"] if o["ls"] == "wolfe" else o["a0_armijo"]
            if rule == "scaled" and a_prev is not None:
                # first trial a_k = alpha_{k-1} g_{k-1}^T d_{k-1} / (g_k^T d_k) (Nocedal-Wright, Sect. 3.5), clipped
                # to [alpha_min, 1].  Weak Wolfe: a0_rule; the doubling phase can still enlarge the step.  Armijo:
                # a0_armijo (default "one", the trial step 1 of the manuscript); with "scaled", backtracking cannot
                # enlarge a step, so the count of first trials clipped at alpha_min is recorded (a0_clipped).
                raw = a_prev * gd_prev / gd0
                a0 = min(1.0, max(o["alpha_min"], raw))
                if raw < o["alpha_min"]:
                    log["a0_clipped"] += 1
            elif rule == "interp" and df_prev is not None:
                # Armijo only: first trial min{1, 1.01 * 2 (f_k - f_{k-1}) / (g_k^T d_k)} (Nocedal-Wright, Sect. 3.5,
                # interpolation rule), clipped below at alpha_min.  f_k - f_{k-1} is the decrease of f~ achieved by
                # the last accepted step at the level of that line search (after a reduction of mu the two values
                # would belong to different functions); it is negative, so the trial is positive.
                raw = 1.01 * 2.0 * df_prev / gd0
                a0 = min(1.0, max(o["alpha_min"], raw))
                if raw < o["alpha_min"]:
                    log["a0_clipped"] += 1
            dec["a0"] = a0
            lsinfo = {}
            if o["ls"] == "wolfe":
                a, ok, ghat, fn, nt = weak_wolfe(orc, x, d, mu, f, gd0, o["delta_w"], o["sigma"], a0,
                                                 o["ls_trials_wolfe"], info=lsinfo)
            else:
                a, ok, ghat, fn, nt = armijo(orc, x, d, mu, f, gd0, o["delta_a"], o["tau"], o["ls_trials_armijo"],
                                             a0=a0, info=lsinfo)
            log["ls_trials"] += nt
            dec.update(nt=nt, diff_last=lsinfo.get("diff_last"), rhs_last=lsinfo.get("rhs_last"))
            if not ok:                                         # never accept an unverified step (Remark 3.2)
                status, msg = "line_search_failure", "trial limit reached at iteration %d" % k
                extra = cinfo if method == "CZ" else {}
                log["diag"] = _diag_json(k=k, mu=mu, f=f, gTd=gd0, gnorm=gn, dnorm=dn_, cos=cos_, branch=br,
                                         trials=nt, **lsinfo, **extra)
                dec["outcome"] = "line_search_failure"
                break
            dec["a"] = a
            xn = x + a * d
            if np.array_equal(xn, x):
                status, msg = "stalled", "x_{k+1} = x_k in floating point"
                dec["outcome"] = "stalled"
                break
            if ghat is None:
                ghat = orc.gt(xn, mu)
            a_prev, gd_prev, df_prev = a, gd0, lsinfo.get("diff_last")
            yk = ghat - g                                       # same-mu difference (SHM and SD)
            s_prev = xn - x
            k += 1
            gh = float(np.linalg.norm(ghat))
            dec["gh"] = gh
            if gh >= o["gamma"] * mu:
                gnew, munew, fnew = ghat, mu, fn
                dec["outcome"] = "keep"
            elif _certified(mu, gh, o):                         # line 13: certified event, before the reduction
                x, g, f = xn, ghat, fn
                status, log["exit"] = "success", "event"
                dec["outcome"] = "event"
                break
            else:
                dec["outcome"] = "reduce"
                log["thr_reductions"] += 1
                munew = o["eta"] * mu
                gnew = orc.gt(xn, munew)
                fnew = orc.ft(xn, munew)
                if method == "CZ" and o["cz_y"] == "printed":
                    yk = gnew - g        # Algorithm 2.2: y_k = g~_{k+1} - g~_k with g~_{k+1} at mu_{k+1}
                elif method == "CZ" and o["cz_y"] != "same":
                    raise ValueError("cz_y")
            gprev, dprev, y = g, d, yk
            x, mu, g, f = xn, munew, gnew, fnew
            start = False
    except BudgetExceeded as e:
        status, msg = "max_function_evaluations", str(e)
        dec["outcome"] = status
    except NonFiniteGradient as e:
        status, msg = "numerical_error", str(e)
        dec["outcome"] = status
    except (OverflowError, FloatingPointError, ZeroDivisionError) as e:      # e.g. a direction formula overflows
        status, msg = "numerical_error", "%s: %s" % (type(e).__name__, e)
        dec["outcome"] = status
    return _result(problem, orc, x, mu, k, status, msg, log, t0, c0, g)


def _run_esa(problem, x0, options):
    """Extrapolated Smoothing Algorithm (ESA) of Wang and Chen (2022), Steps 0-1.5, applied to the problem's
    smoothing function f~ (so that every solver uses the same smoothing).  Mapping of their symbols:
    eta_k -> mu, tau -> gamma, tau1 -> eta, rho -> tau (backtracking factor), delta -> delta_a, s0 -> s0.
    Their stopping rule (eta_k < tol) is replaced by the common certified test, applied to (u_{k+1}, eta_k) before
    the update of eta (Step 1.5).  'restarts' counts the iterations at which the extrapolated point is rejected
    (v_{k+1} = u_k, Step 1.3)."""
    o = _merge({**COMMON, **ESA_OPTS}, options, allowed_extra=("name",))
    orc = Oracle(problem, o["max_nf"], o["max_ng"])
    u = np.array(x0, dtype=float).copy()
    u_prev = u.copy()
    mu = mu_prev = o["mu0"]                                   # eta_k and eta_{k-1}; eta_{-1} = eta_0
    theta = 1.0
    t0, c0 = time.perf_counter(), time.process_time()
    log = _new_log()
    status, msg, k, g_out = "max_iterations", "", 0, None
    dec = {}                                                  # decisions of the current pass (RECORDER only)
    try:
        fu_prev_level = orc.ft(u, mu)                         # F_{eta_{k-1}}(u_k) (here k = 0)
        if not np.isfinite(fu_prev_level):
            return _result(problem, orc, u, mu, 0, "invalid_initial_point", "f~(x0) not finite", log, t0, c0, None)
        g_u = orc.gt(u, mu)                                   # grad F_{eta_k}(u_k)
        g_out = g_u
        while True:
            dec = {}
            if RECORDER is not None:
                _record(dict(k=k, u=u, u_prev=u_prev, mu=mu, mu_prev=mu_prev, theta=theta,
                             fu_prev_level=fu_prev_level, g_u=g_u, g_out=g_out, nf=orc.nf, ng=orc.ng,
                             log=_log_snap(log)), dec)
            if _certified(mu, float(np.linalg.norm(g_u)), o):
                status, log["exit"] = "success", "current"
                g_out = g_u
                dec["outcome"] = "current"
                break
            if k >= o["maxit"]:
                status = "max_iterations"
                dec["outcome"] = "max_iterations"
                break
            theta_n = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * theta * theta))           # Step 1.1
            w = u + ((theta - 1.0) / theta_n) * (u - u_prev)                       # Step 1.2
            if np.array_equal(w, u):
                v, fv_prev_level = u, fu_prev_level
            else:
                fw, dw = orc.ft_trial(u, w, mu_prev)                 # accurate difference on sp (ft_diff)
                better = (dw <= 0.0) if dw is not None else (fw <= fu_prev_level)
                v, fv_prev_level = (w, fw) if better else (u, fu_prev_level)               # Step 1.3
            dec["extrap"] = 0 if v is u else 1
            if v is u:
                if k > 0:
                    log["branches"]["restart"] += 1
                gv = g_u
                fv = fu_prev_level if mu == mu_prev else orc.ft(u, mu)
            else:
                log["branches"]["spectral"] += 1
                gv = orc.gt(v, mu)
                fv = fv_prev_level if mu == mu_prev else orc.ft(v, mu)
            gv2 = float(gv @ gv)
            lsinfo = {}
            if gv2 == 0.0:                                     # v stationary for F_mu: Step 1.4 gives u_{k+1} = v
                a, ok, fn, nt = 0.0, True, fv, 0
            else:
                a, ok, _, fn, nt = armijo(orc, v, -gv, mu, fv, -gv2, o["delta_a"], o["tau"],
                                          o["ls_trials_armijo"], a0=o["s0"], info=lsinfo)          # Step 1.4
            log["ls_trials"] += nt
            dec.update(nt=nt, diff_last=lsinfo.get("diff_last"), rhs_last=lsinfo.get("rhs_last"))
            if not ok:
                status, msg = "line_search_failure", "trial limit reached at iteration %d" % k
                gvn = math.sqrt(gv2)
                log["diag"] = _diag_json(k=k, mu=mu, f=fv, gTd=-gv2, gnorm=gvn, dnorm=gvn, cos=1.0, branch="steepest",
                                         trials=nt, **lsinfo)
                g_out = g_u
                dec["outcome"] = "line_search_failure"
                break
            dec["a"] = a
            un = v - a * gv
            ghat = gv if a == 0.0 else orc.gt(un, mu)
            k += 1
            gh = float(np.linalg.norm(ghat))
            dec["gh"] = gh
            mu_prev = mu
            if gh < o["gamma"] * mu:                                                # Step 1.5
                if _certified(mu, gh, o):
                    u_prev, u, g_out = u, un, ghat
                    status, log["exit"] = "success", "event"
                    dec["outcome"] = "event"
                    break
                dec["outcome"] = "reduce"
                log["thr_reductions"] += 1
                mu = o["eta"] * mu
                g_u = orc.gt(un, mu)
            else:
                dec["outcome"] = "keep"
                g_u = ghat
            u_prev, u, theta = u, un, theta_n
            fu_prev_level = fn                                 # F_{eta_{k}}(u_{k+1}) for the next Step 1.3
            g_out = g_u
            if k > 0 and np.array_equal(u, u_prev) and a != 0.0:
                status, msg = "stalled", "u_{k+1} = u_k in floating point"
                dec["outcome"] = "stalled"
                break
    except BudgetExceeded as e:
        status, msg = "max_function_evaluations", str(e)
        dec["outcome"] = status
    except NonFiniteGradient as e:
        status, msg = "numerical_error", str(e)
        dec["outcome"] = status
    except (OverflowError, FloatingPointError, ZeroDivisionError) as e:      # e.g. a direction formula overflows
        status, msg = "numerical_error", "%s: %s" % (type(e).__name__, e)
        dec["outcome"] = status
    return _result(problem, orc, u, mu, k, status, msg, log, t0, c0, g_out)


def bw_schedule(eps_mu, k_star, scale=1.0):
    """Smoothing schedule of Boehm-Wright Alg. 1, lam_k = (2 rho)^-1 k^(-1/3), with rho fixed so that our level
    mu_k = 2 scale lam_k (s_mu = env_{mu/2}|.| + mu/4) reaches eps_mu exactly at k = k_star:
    mu_k = eps_mu (k_star/k)^(1/3),  lam_k = mu_k / (2 scale),  rho = 1 / (2 lam_1) = scale / (eps_mu k_star^(1/3)).
    scale = 1 is the convention of the main benchmark; scale = beta phi'(0+) (cz, option mu_match) matches the
    Huber width of the envelope of beta phi (R4, M4)."""
    lam1 = 0.5 * eps_mu * float(k_star) ** (1.0 / 3.0) / scale
    return lam1, 1.0 / (2.0 * lam1)


def _run_bw(problem, x0, options):
    """Variable smoothing of Boehm and Wright (JOTA 188, 2021), Algorithm 1: x_{k+1} = x_k - L_k^-1 grad F_{lam_k}(x_k),
    F_lam(x) = h(x) + g_lam(Ax) (Moreau envelope of the outer g), gradient (20), L_k = L_h + ||A||^2 / lam_k (22).
    Needs the composite structure (problem.bw_constants, problem.bw_grad): cz and sp families only.
    Common stopping test: after step k, the pair (x_{k+1}, mu_k) with mu_k = 2 lam_k is tested with the gradient of
    the common smoothing function f~ (counted as a gradient evaluation); the test can only pass when mu_k <= eps_mu,
    so it is evaluated only then.  One evaluation of grad F_lam counts as one gradient evaluation; no f~ is used."""
    o = _merge({**COMMON, **BW_OPTS}, options, allowed_extra=("name",))
    orc = Oracle(problem, o["max_nf"], o["max_ng"])
    x = np.array(x0, dtype=float).copy()
    t0, c0 = time.perf_counter(), time.process_time()
    log = _new_log()
    k_star = o["k_star"] if o["k_star"] is not None else o["maxit"]
    c = problem.bw_constants()
    scale = 1.0
    if o["mu_match"]:
        scale = float(c.get("mu_scale", float("nan")))
        if not (np.isfinite(scale) and scale > 0.0):
            raise ValueError("Boehm-Wright: mu_match needs a positive mu_scale of the problem (cz only)")
    lam1, rho = bw_schedule(o["eps_mu"], k_star, scale)
    if rho < c["rho_true"]:
        raise ValueError("Boehm-Wright: chosen rho %.3g below the weak-convexity modulus %.3g" % (rho, c["rho_true"]))
    status, msg, k, g_test, mu = "max_iterations", "", 0, None, 2.0 * scale * lam1
    dec = {}                                                            # decisions of the current pass (RECORDER only)
    try:
        while k < o["maxit"]:
            dec = {}
            if RECORDER is not None:
                _record(dict(k=k, x=x, mu=mu, g_test=g_test, nf=orc.nf, ng=orc.ng, log=_log_snap(log)), dec)
            kk = k + 1                                                  # their index k = 1, 2, ...
            lam = lam1 * float(kk) ** (-1.0 / 3.0)
            mu = 2.0 * scale * lam if kk != k_star else o["eps_mu"]     # exact at k_star (no rounding above eps_mu)
            dec["mu"] = mu
            if o["max_ng"] is not None and orc.ng >= o["max_ng"]:
                raise BudgetExceeded("gradient evaluations")
            orc.ng += 1
            with np.errstate(all="ignore"):
                G = problem.bw_grad(x, lam)
            if not np.all(np.isfinite(G)):
                raise NonFiniteGradient("non-finite gradient")
            x = x - G / (c["L_h"] + c["normA2"] / lam)                  # step 1/L_k, (22)-(23)
            k = kk
            log["branches"]["steepest"] += 1
            dec["outcome"] = "keep"
            if mu <= o["eps_mu"]:
                g_test = orc.gt(x, mu)
                if _certified(mu, float(np.linalg.norm(g_test)), o):
                    status, log["exit"] = "success", "event"
                    dec["outcome"] = "event"
                    break
    except BudgetExceeded as e:
        status, msg = "max_function_evaluations", str(e)
        dec["outcome"] = status
    except NonFiniteGradient as e:
        status, msg = "numerical_error", str(e)
        dec["outcome"] = status
    except (OverflowError, FloatingPointError, ZeroDivisionError) as e:
        status, msg = "numerical_error", "%s: %s" % (type(e).__name__, e)
        dec["outcome"] = status
    extra = dict(mu_scale=scale) if o["mu_match"] else {}               # default runs: diagnostics unchanged
    log["diag"] = _diag_json(rho=rho, lam1=lam1, k_star=k_star, L_h=c["L_h"], normA2=c["normA2"],
                             rho_true=c["rho_true"], **extra)
    return _result(problem, orc, x, mu, k, status, msg, log, t0, c0, g_test)


def _result(problem, orc, x, mu, k, status, msg, log, t0, c0, g):
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    try:
        ftrue = float(problem.f(x))
    except Exception:           # the true objective is only used for reporting
        ftrue = float("nan")
    gn = float(np.linalg.norm(g)) if g is not None else float("nan")
    return dict(x=x, status=status, success=status == "success", exit=log["exit"], message=msg, iterations=int(k),
                nf=orc.nf, ng=orc.ng, invalid_f=orc.invalid_f, ls_trials=log["ls_trials"],
                restarts=log["branches"]["restart"], spectral=log["branches"]["spectral"],
                thr_reductions=log["thr_reductions"], safeguard_reductions=log["safeguard_reductions"],
                mu_final=float(mu), gnorm_final=gn, f_final=ftrue, time_wall=wall, time_cpu=cpu,
                history=log["history"], descent_fallbacks=log["branches"]["fallback"], min_cos=log["min_cos"],
                a0_clipped=log["a0_clipped"], diag=log["diag"])


def shm_scgm(problem, x0, options):
    return _run("SHM", problem, x0, options)


def cz_scg(problem, x0, options):
    return _run("CZ", problem, x0, options)


def smoothing_sd(problem, x0, options):
    return _run("SD", problem, x0, options)


def esa_wc(problem, x0, options):
    return _run_esa(problem, x0, options)


def bw_vs(problem, x0, options):
    return _run_bw(problem, x0, options)


SOLVERS = {"shm_scgm": shm_scgm, "cz_scg": cz_scg, "smoothing_sd": smoothing_sd, "esa_wc": esa_wc, "bw_vs": bw_vs}
