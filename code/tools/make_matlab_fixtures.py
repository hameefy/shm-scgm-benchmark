"""Reference values ("fixtures") computed by the verified Python implementation, against which the MATLAB
implementation is checked (criteria fixed in advance):
  directions.mat   HM-SCGM direction (all four beta, all branches, edge cases) and Chen-Zhou direction
  toy.mat          data of the small composite test problems (tools/matlab_toy.py)
  traces.mat       short solver runs on these problems: counters, status, final point, per-iteration history
  replay.mat       state and decisions of every pass of these runs (solvers.RECORDER), for the lockstep replay
  replay_images.mat  the same for benchmark solver definitions on two small image problems (cz, sp)
                   test; each run is also repeated without the recorder and must give a bit-identical result
These are tiny computations on test data (seconds); no benchmark case is run.
Usage (from code/):  python tools/make_matlab_fixtures.py ../matlab/tests/fixtures"""
import os
import sys

import numpy as np
from scipy.io import savemat

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tools"))

from shmbench import solvers as S        # noqa: E402
from matlab_toy import Toy               # noqa: E402

BRANCH = {"steepest": 0, "spectral": 1, "restart": 2, "fallback": 3}


def directions(out):
    rng = np.random.default_rng(123)
    G, GP, DP, Y, K, ST, AL, RS, DOUT, BOUT = [], [], [], [], [], [], [], [], [], []
    kinds = ["FR", "PRP", "HS", "DY"]
    for i in range(400):
        n = 5
        g, gp, dp, y = (rng.standard_normal(n) * 10.0 ** rng.uniform(-3, 3) for _ in range(4))
        if i % 7 == 0:
            y = np.zeros(n)                                   # p_k = 0
        if i % 11 == 0:
            y = -dp * rng.uniform(0.1, 2.0)                   # d'y < 0: HS, DY undefined
        if i % 13 == 0:
            gp = g * rng.uniform(0.5, 2.0)                    # alignment test fails
        kind = kinds[i % 4]
        start = (i % 17 == 0)
        align = (i % 19 != 0)
        restart = "sd" if i % 23 == 0 else "proj"
        d, br = S.hm_direction(start, g, gp, dp, y, kind, 50.0, 0.05, 0.4, align, restart)
        for L, v in ((G, g), (GP, gp), (DP, dp), (Y, y), (DOUT, d)):
            L.append(v)
        K.append(kinds.index(kind)), ST.append(start), AL.append(align), RS.append(restart == "sd")
        BOUT.append(BRANCH[br])
    CZ = dict(g=[], d=[], s=[], y=[], dout=[], bout=[])
    for i in range(200):
        g, d, s, y = (rng.standard_normal(5) * 10.0 ** rng.uniform(-2, 2) for _ in range(4))
        if i % 9 == 0:
            y = -y
        dn, br = S.cz_direction(g, d, s, y, 1e-10, 1.0)
        for k, v in (("g", g), ("d", d), ("s", s), ("y", y), ("dout", dn)):
            CZ[k].append(v)
        CZ["bout"].append(BRANCH[br])
    savemat(os.path.join(out, "directions.mat"), dict(
        hm_g=np.array(G), hm_gp=np.array(GP), hm_dp=np.array(DP), hm_y=np.array(Y), hm_kind=np.array(K) + 1,
        hm_start=np.array(ST, float), hm_align=np.array(AL, float), hm_sdrestart=np.array(RS, float),
        hm_d=np.array(DOUT), hm_branch=np.array(BOUT),
        cz_g=np.array(CZ["g"]), cz_d=np.array(CZ["d"]), cz_s=np.array(CZ["s"]), cz_y=np.array(CZ["y"]),
        cz_dout=np.array(CZ["dout"]), cz_branch=np.array(CZ["bout"])))


TOYS = [dict(seed=0, phi="phi1"), dict(seed=1, phi="abs"), dict(seed=2, phi="phi2"), dict(seed=3, phi="phi3")]
W = dict(ls="wolfe", delta_w=1e-4, sigma=0.1, a0_rule="scaled", alpha_min=1e-10)
A = dict(ls="armijo", delta_a=1e-4, tau=0.5)
CZA = dict(ls="armijo", delta_a=0.1, tau=0.4, gamma=2.0)
RUNS = [("shm_scgm", dict(kind="FR", **W)), ("shm_scgm", dict(kind="HS", **W)), ("shm_scgm", dict(kind="DY", **W)),
        ("shm_scgm", dict(kind="PRP", **W)), ("shm_scgm", dict(kind="FR", **A)), ("shm_scgm", dict(kind="HS", **A)),
        ("shm_scgm", dict(kind="FR", a0_armijo="interp", **A)), ("shm_scgm", dict(kind="FR", align=False, **W)),
        ("shm_scgm", dict(kind="FR", restart="sd", **W)), ("shm_scgm", dict(kind="FR", gamma=100.0, **W)),
        ("smoothing_sd", dict(**W)), ("smoothing_sd", dict(**A)), ("smoothing_sd", dict(a0_armijo="interp", **A)),
        ("cz_scg", dict(**CZA)), ("cz_scg", dict(descent_c=0.95, **CZA)), ("cz_scg", dict(cz_y="same", **CZA)),
        ("cz_scg", dict(gamma=2.0, **W)),
        ("esa_wc", dict(mu0=0.01, gamma=100.0, eta=0.5, delta_a=0.001, tau=0.25, s0=1.0)),
        ("esa_wc", dict(mu0=1.0, gamma=1.0, eta=0.5, delta_a=0.001, tau=0.25, s0=1.0)),
        ("bw_vs", dict(k_star=150)),
        ("shm_scgm", dict(kind="FR", ls_trials_armijo=2, **A))]          # forced line-search failure (diag)
STATUS = list(S.STATUSES)
ESA1 = dict(mu0=1.0, gamma=1.0, eta=0.5, delta_a=0.001, tau=0.25, s0=1.0)
# Budget exits in the middle of a pass (the exit of most failing benchmark runs): for each toy problem the budget
# is set from the unconstrained run so that the oracle refuses the call named here.
BUDGET_TARGETS = [("shm_scgm", dict(kind="FR", **W), "ng_after_reduction"),
                  ("shm_scgm", dict(kind="FR", **W), "nf_after_reduction"),
                  ("shm_scgm", dict(kind="FR", **W), "nf_inside_ls"),
                  ("shm_scgm", dict(kind="FR", **A), "ng_after_armijo"),
                  ("cz_scg", dict(**CZA), "ng_after_reduction"),
                  ("smoothing_sd", dict(**A), "nf_inside_ls"),
                  ("esa_wc", dict(ESA1), "ng_after_reduction"),
                  ("esa_wc", dict(ESA1), "nf_inside_ls"),
                  ("bw_vs", dict(k_star=150), "ng_test")]


def budget_runs(td):
    """The runs of BUDGET_TARGETS for toy problem td, with the budget chosen from the unconstrained run:
    ng/nf_after_reduction: the gradient (function) call after a threshold reduction is refused;
    nf_inside_ls: the second trial of a line search is refused; ng_after_armijo: the gradient at the accepted
    Armijo point is refused; ng_test: the test gradient of Boehm-Wright (mu <= eps_mu) is refused."""
    out = []
    for fn, opts, where in BUDGET_TARGETS:
        p = Toy(**td)
        _, recs = recorded_run(fn, p, _run_opts(fn, opts))
        b = None
        for j in range(len(recs) - 1):
            s0, s1, d = recs[j][0], recs[j + 1][0], recs[j][1]
            oc = d.get("outcome")
            if where in ("ng_after_reduction", "nf_after_reduction") and oc == "reduce":
                b = ("max_ng", s1["ng"] - 1) if where[1] == "g" else ("max_nf", s1["nf"] - 1)
            elif where == "nf_inside_ls" and d.get("nt", 0) >= 2 and oc == "keep":
                # a 'keep' pass makes no f~ call after its line search: the calls before the trials, then one trial
                b = ("max_nf", s0["nf"] + (s1["nf"] - s0["nf"] - d["nt"]) + 1)
            elif where == "ng_after_armijo" and oc == "keep":
                b = ("max_ng", s1["ng"] - 1)
            elif where == "ng_test" and oc == "keep" and s1["ng"] - s0["ng"] == 2:
                b = ("max_ng", s1["ng"] - 1)
            if b is not None:
                break
        if b is None:
            raise AssertionError("no pass for budget target %s %s on %s" % (fn, where, td))
        o = dict(opts)
        o[b[0]] = int(b[1])
        out.append((fn, o))
    return out


def runs_for(td):
    return RUNS + budget_runs(td)


def traces(out):
    data = {}
    for t, td in enumerate(TOYS, 1):
        p = Toy(**td)
        data.update({"toy%d_A" % t: p.A, "toy%d_b" % t: p.b.reshape(-1, 1), "toy%d_D" % t: p.D,
                     "toy%d_e" % t: p.e.reshape(-1, 1), "toy%d_lam" % t: p.lam, "toy%d_phi" % t: td["phi"],
                     "toy%d_x0" % t: p.x0.reshape(-1, 1)})
    savemat(os.path.join(out, "toy.mat"), data)
    tr, i = {}, 0
    for t, td in enumerate(TOYS, 1):
        for fn, opts in runs_for(td):
            i += 1
            p = Toy(**td)
            o = _run_opts(fn, opts)
            r = S.SOLVERS[fn](p, p.x0.copy(), o)
            h = np.array(r["history"], float).reshape(-1, 4) if r["history"] else np.zeros((0, 4))
            pre = "r%d_" % i
            tr.update({pre + "toy": t, pre + "fn": fn, pre + "opts": repr(sorted(o.items())),
                       pre + "status": STATUS.index(r["status"]) + 1, pre + "iterations": r["iterations"],
                       pre + "nf": r["nf"], pre + "ng": r["ng"], pre + "ls_trials": r["ls_trials"],
                       pre + "restarts": r["restarts"], pre + "spectral": r["spectral"],
                       pre + "thr_reductions": r["thr_reductions"], pre + "safeguard_reductions": r["safeguard_reductions"],
                       pre + "descent_fallbacks": r["descent_fallbacks"], pre + "a0_clipped": r["a0_clipped"],
                       pre + "mu_final": r["mu_final"], pre + "gnorm_final": r["gnorm_final"], pre + "f_final": r["f_final"],
                       pre + "x": r["x"].reshape(-1, 1), pre + "history": h, pre + "exit": r["exit"] or "-"})
    tr["nruns"] = i
    savemat(os.path.join(out, "traces.mat"), tr)
    return i


OUTCOMES = ["current", "safeguard", "max_iterations", "line_search_failure", "stalled", "event", "keep", "reduce",
            "max_function_evaluations", "numerical_error"]                 # codes 1..10 (0: not recorded)
LOGF = ["steepest", "spectral", "restart", "fallback", "ls_trials", "thr_reductions", "safeguard_reductions",
        "min_cos", "a0_clipped"]


def _run_opts(fn, opts):
    """Fixture protocol (tolerances 1e-4, 300 iterations, budgets 6000) overridden by the run's own options."""
    o = dict(eps_mu=1e-4, eps_g=1e-4, maxit=300, max_nf=6000, max_ng=6000)
    o.update(opts)
    if fn not in ("bw_vs", "esa_wc"):
        o["record_history"] = True
    return o


def _strip(r):
    """Result fields that must be bit-identical with and without the recorder (times excluded)."""
    return {k: v for k, v in r.items() if k not in ("time_wall", "time_cpu")}


def _same(a, b):
    if a.keys() != b.keys():
        return False
    for k in a:
        u, v = a[k], b[k]
        if isinstance(u, np.ndarray) or isinstance(v, np.ndarray):
            if not np.array_equal(np.asarray(u), np.asarray(v)):
                return False
        elif isinstance(u, float) and isinstance(v, float) and np.isnan(u) and np.isnan(v):
            continue
        elif u != v:
            return False
    return True


def recorded_run(fn, p, opts):
    """Run once with the recorder (S.RECORDER) and once without; the results must be bit-identical (the recorder
    only reads).  Returns (result, list of (state, dec))."""
    recs = []
    S.RECORDER = lambda state, dec: recs.append((state, dec))
    try:
        r1 = S.SOLVERS[fn](p, p.x0.copy(), dict(opts))
    finally:
        S.RECORDER = None
    r0 = S.SOLVERS[fn](p, p.x0.copy(), dict(opts))
    if not _same(_strip(r0), _strip(r1)):
        raise AssertionError("the recorder changed a run: %s %s" % (fn, opts))
    return r1, recs


def _vec(v, n):
    return np.full(n, np.nan) if v is None else np.asarray(v, float)


def _num(v):
    return np.nan if v is None else float(v)


def _replay_record(i, fn, r, recs, n):
    """Arrays of the recorded states and decisions of run i (prefix r<i>_) for replay.mat."""
    m, pre = len(recs), "r%d_" % i
    st = [s for s, _ in recs]
    dc = [d for _, d in recs]
    L = np.array([[s["log"]["branches"][f] if f in ("steepest", "spectral", "restart", "fallback")
                   else s["log"][f] for f in LOGF] for s in st], float).reshape(m, len(LOGF))
    D = {pre + "fn": fn, pre + "npass": m, pre + "LOG": L,
         pre + "K": np.array([s["k"] for s in st], float), pre + "NF": np.array([s["nf"] for s in st], float),
         pre + "NG": np.array([s["ng"] for s in st], float),
         pre + "MU": np.array([s["mu"] for s in st], float),
         pre + "OUT": np.array([OUTCOMES.index(d["outcome"]) + 1 if "outcome" in d else 0 for d in dc], float),
         pre + "NT": np.array([d.get("nt", -1) for d in dc], float),
         pre + "A": np.array([_num(d.get("a")) for d in dc]),
         pre + "GH": np.array([_num(d.get("gh")) for d in dc]),
         pre + "DIFF": np.array([_num(d.get("diff_last")) for d in dc]),
         pre + "RHS": np.array([_num(d.get("rhs_last")) for d in dc]),
         pre + "status": r["status"], pre + "iterations": r["iterations"], pre + "nf": r["nf"],
         pre + "ng": r["ng"], pre + "mu_final": r["mu_final"], pre + "x": r["x"].reshape(-1, 1)}
    if fn == "esa_wc":
        for key in ("u", "u_prev", "g_u", "g_out"):
            D[pre + key.upper()] = np.array([_vec(s[key], n) for s in st]).reshape(m, n)
        for key in ("mu_prev", "theta", "fu_prev_level"):
            D[pre + key.upper()] = np.array([_num(s[key]) for s in st])
        D[pre + "HAS_GOUT"] = np.array([s["g_out"] is not None for s in st], float)
        D[pre + "EXTRAP"] = np.array([d.get("extrap", -1) for d in dc], float)
    elif fn == "bw_vs":
        D[pre + "X"] = np.array([_vec(s["x"], n) for s in st]).reshape(m, n)
        D[pre + "GTEST"] = np.array([_vec(s["g_test"], n) for s in st]).reshape(m, n)
        D[pre + "HAS_GTEST"] = np.array([s["g_test"] is not None for s in st], float)
        D[pre + "DMU"] = np.array([_num(d.get("mu")) for d in dc])
    else:
        for key in ("x", "g", "gprev", "dprev", "y", "s_prev"):
            D[pre + key.upper()] = np.array([_vec(s[key], n) for s in st]).reshape(m, n)
        D[pre + "HAS_PREV"] = np.array([s["gprev"] is not None for s in st], float)
        D[pre + "HAS_SPREV"] = np.array([s["s_prev"] is not None for s in st], float)
        for key in ("f", "a_prev", "gd_prev", "df_prev"):
            D[pre + key.upper()] = np.array([_num(s[key]) for s in st])
        D[pre + "HAS_APREV"] = np.array([s["a_prev"] is not None for s in st], float)
        D[pre + "HAS_DF"] = np.array([s["df_prev"] is not None for s in st], float)
        D[pre + "START"] = np.array([s["start"] for s in st], float)
        D[pre + "BR"] = np.array([list(BRANCH).index(d["branch"]) + 1 if "branch" in d else 0 for d in dc],
                                 float)
        D[pre + "A0"] = np.array([_num(d.get("a0")) for d in dc])
    return D


def replay(out):
    """States and decisions of every pass of every fixture run, for the lockstep replay test of the MATLAB port
    (tests/check_replay_against_python.m): MATLAB starts each pass from the recorded state and must take the same
    decisions."""
    data, i, fired = {}, 0, []
    for t, td in enumerate(TOYS, 1):
        for fn, opts in runs_for(td):
            i += 1
            p = Toy(**td)
            o = _run_opts(fn, opts)
            r, recs = recorded_run(fn, p, o)
            if r["status"] == "max_function_evaluations":            # where the budget error fired (report)
                last = recs[-1][1]
                fired.append("run %d %s: %s after %s" % (i, fn, last.get("outcome"),
                                                         ",".join(k for k in last if k != "outcome") or "-"))
            D = _replay_record(i, fn, r, recs, p.n)
            data.update(D)
    data["nruns"] = i
    savemat(os.path.join(out, "replay.mat"), data)
    return i, fired


IMG_SPECS = [dict(kind="cz", image="phantom", side=12, phi="phi1", D="D1", beta=0.001, alpha=1.0, snr=60, seed=1,
                  start="observed"),
             dict(kind="sp", image="phantom", side=12, density=0.5, lam=1.0, phi="phi2", seed=1)]
IMG_SOLVERS = ["SHM-FR-W", "SHM-HS-W", "SHM-FR-A", "SHM-FR-As", "SD-W", "CZ-SCG-W", "CZ-SCG-A", "ESA-WC", "ESA-WC-m",
               "BW-VS"]


def replay_images(out):
    """Replay fixtures on two small image problems (cz and sp) with the solver definitions of the benchmark
    configuration (200 iterations, budgets 6000): covers the accurate termwise difference ft_diff of the sp family
    inside the line searches, which the toy problems do not have.  BW-VS is also run with k_star = 150 so that its
    test gradient is evaluated.  Instance data are stored with the runs (prefix r<i>_P_)."""
    import json
    from config import get_config
    from shmbench.suite import instantiate
    sd = {s["name"]: s for s in get_config("full")["solvers"]}
    defs = [(nm, sd[nm]["fn"], dict(sd[nm]["opts"])) for nm in IMG_SOLVERS] + [("BW-VS-k150", "bw_vs", dict(k_star=150))]
    data, i = {}, 0
    for spec in IMG_SPECS:
        for nm, fn, opts in defs:
            i += 1
            p, x0 = instantiate(spec)
            p.x0 = x0                                      # recorded_run starts from p.x0
            o = _run_opts(fn, dict(opts, maxit=200))
            r, recs = recorded_run(fn, p, o)
            D = _replay_record(i, fn, r, recs, p.n * p.n)
            pre = "r%d_" % i
            D[pre + "opts"] = json.dumps(o)
            D[pre + "solver"] = nm
            D[pre + "P_kind"] = spec["kind"]
            D[pre + "P_name"] = p.name
            D[pre + "P_X0"] = p.X0
            D[pre + "P_phi"] = spec["phi"]
            if spec["kind"] == "cz":
                D.update({pre + "P_B": p.B, pre + "P_A1": p.A1, pre + "P_D": spec["D"], pre + "P_beta": float(spec["beta"]),
                          pre + "P_alpha": float(spec["alpha"]), pre + "P_p": 0.5})
            else:
                D.update({pre + "P_Y": p.Y, pre + "P_lam": float(spec["lam"]), pre + "P_alpha": 1.0})
            data.update(D)
    data["nruns"] = i
    savemat(os.path.join(out, "replay_images.mat"), data, do_compression=True)
    return i


LV06_REPLAY = [1, 3, 9, 16, 23]
LV19_REPLAY = [2, 9, 15, 20, 22]
LV_SOLVERS = ["SHM-FR-W", "SHM-HS-W", "SHM-FR-A", "SHM-FR-As", "SD-W", "CZ-SCG-W", "CZ-SCG-A", "ESA-WC"]


def replay_lv(out, family="lv06"):
    """Replay fixtures on lv06 or lv19 problems with the benchmark solver definitions, 200 iterations."""
    import json
    from config import get_config
    from shmbench.problems import lv
    sd = {s["name"]: s for s in get_config("full")["solvers"]}
    data, i = {}, 0
    for nx in (LV06_REPLAY if family == "lv06" else LV19_REPLAY):
        for nm in LV_SOLVERS:
            i += 1
            p = lv.LV06(nx) if family == "lv06" else lv.LV19(nx)
            fn = sd[nm]["fn"]
            o = _run_opts(fn, dict(sd[nm]["opts"], maxit=200))
            r, recs = recorded_run(fn, p, o)
            D = _replay_record(i, fn, r, recs, p.n)
            pre = "r%d_" % i
            D.update({pre + "opts": json.dumps(o), pre + "solver": nm, pre + "P_kind": family, pre + "P_nx": nx})
            data.update(D)
    data["nruns"] = i
    savemat(os.path.join(out, "replay_%s.mat" % family), data, do_compression=True)
    return i


def runs_as_matlab_opts():
    """The solver options of RUNS (for the MATLAB test, written as JSON next to the fixtures)."""
    import json
    rows = []
    for td in TOYS:
        for fn, opts in runs_for(td):
            rows.append(dict(fn=fn, opts=_run_opts(fn, opts)))
    return json.dumps(rows, indent=1)


if __name__ == "__main__":
    out = os.path.abspath(sys.argv[1])
    os.makedirs(out, exist_ok=True)
    directions(out)
    n = traces(out)
    nr, fired = replay(out)
    ni = replay_images(out)
    nl = replay_lv(out, "lv06")
    nl19 = replay_lv(out, "lv19")
    with open(os.path.join(out, "runs.json"), "w", encoding="utf-8") as fh:
        fh.write(runs_as_matlab_opts())
    print("fixtures written to %s (%d solver traces, %d recorded runs for the replay test; recorder changed no run)"
          % (out, n, nr))
    print("%d recorded runs on two small image problems (replay_images.mat)" % ni)
    print("%d recorded runs on lv06 problems (replay_lv06.mat)" % nl)
    print("%d recorded runs on lv19 problems (replay_lv19.mat)" % nl19)
    print("budget exits in the middle of a pass (last recorded decisions):")
    for line in fired:
        print("  " + line)
