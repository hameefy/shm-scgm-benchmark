"""Controller: loop over cases x solvers, one raw CSV row appended immediately after each run, resume by key."""
import csv
import datetime
import os
import time
import traceback

import numpy as np
from concurrent.futures import ProcessPoolExecutor


from .solvers import SOLVERS as SOLVER_FUNCS
from .suite import build_cases, instantiate, runs_pair

FIELDS = ["key", "preset", "family", "case_id", "problem", "n", "solver", "status", "success", "exit", "iterations",
          "nf", "ng", "invalid_f", "ls_trials", "restarts", "spectral", "thr_reductions", "safeguard_reductions",
          "mu_final", "gnorm_final", "f_final", "psnr", "time_wall", "time_cpu", "timing_runs", "timing_consistent",
          "eps_mu", "eps_g", "maxit", "max_nf", "timestamp", "message", "descent_fallbacks", "min_cos", "a0_clipped",
          "diag"]
RESULT_KEYS = ("status", "success", "exit", "iterations", "nf", "ng", "invalid_f", "ls_trials", "restarts", "spectral",
               "thr_reductions", "safeguard_reductions", "mu_final", "gnorm_final", "f_final", "time_wall", "time_cpu",
               "descent_fallbacks", "min_cos", "a0_clipped", "diag")


def raw_path(out_dir):
    return os.path.join(out_dir, "raw_runs.csv")


def done_keys(out_dir):
    path = raw_path(out_dir)
    if not os.path.exists(path):
        return set()
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["key"] for r in csv.DictReader(fh)}


def _append(out_dir, row):
    path = raw_path(out_dir)
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})


def run_pair(task):
    """Run one (case, solver) pair; never raises (implementation errors become a row with that status)."""
    case, sdef, protocol, preset = task
    key = "%s||%s" % (case["case_id"], sdef["name"])
    row = dict(key=key, preset=preset, family=case["family"], case_id=case["case_id"], solver=sdef["name"],
               eps_mu=protocol["eps_mu"], eps_g=protocol["eps_g"], maxit=protocol["maxit"], max_nf=protocol["max_nf"],
               timestamp=datetime.datetime.now().isoformat(timespec="seconds"))
    try:
        problem, x0 = instantiate(case["spec"])
        row["problem"], row["n"] = problem.name, int(len(x0))
        opts = dict(sdef["opts"])
        opts.update(eps_mu=protocol["eps_mu"], eps_g=protocol["eps_g"], maxit=protocol["maxit"],
                    max_nf=protocol["max_nf"], max_ng=protocol["max_ng"])
        fn = SOLVER_FUNCS[sdef["fn"]]
        res = fn(problem, x0, opts)
        walls, cpus, consistent = [res["time_wall"]], [res["time_cpu"]], True
        reps = int(protocol.get("timing_repeats", 1))
        if reps > 1 and res["time_wall"] < float(protocol.get("timing_short", 0.0)):
            for _ in range(reps - 1):                       # deterministic reruns, for the timing only
                r2 = fn(problem, x0, opts)
                walls.append(r2["time_wall"])
                cpus.append(r2["time_cpu"])
                consistent &= (r2["iterations"], r2["nf"], r2["ng"], r2["status"]) ==                     (res["iterations"], res["nf"], res["ng"], res["status"])
        for k in RESULT_KEYS:
            row[k] = res[k]
        row["time_wall"], row["time_cpu"] = float(np.median(walls)), float(np.median(cpus))
        row["timing_runs"], row["timing_consistent"] = len(walls), consistent
        row["message"] = res["message"]
        if hasattr(problem, "psnr"):
            row["psnr"] = problem.psnr(res["x"])
    except Exception as exc:                                 # logged, not swallowed silently
        row.update(status="implementation_error", success=False, message=("%s: %s" % (type(exc).__name__, exc))[:300])
        row["message"] += " | " + traceback.format_exc().splitlines()[-3][:120]
    return row


def run_suite(cfg, out_dir, solvers=None, families=None, workers=1, fresh=False, log=print):
    os.makedirs(out_dir, exist_ok=True)
    if fresh and os.path.exists(raw_path(out_dir)):
        raise RuntimeError("raw_runs.csv exists in %s: move the folder away to start fresh (resume would skip all)" % out_dir)
    cases, skipped = build_cases(cfg)
    for s in skipped:
        log("SKIPPED: " + s)
    sdefs = [s for s in cfg["solvers"] if solvers is None or s["name"] in solvers]
    cases = [c for c in cases if families is None or c["family"] in families]
    done = done_keys(out_dir)
    tasks = [(c, s, cfg["protocol"], cfg["preset"]) for c in cases for s in sdefs
             if runs_pair(c, s) and "%s||%s" % (c["case_id"], s["name"]) not in done]
    log("cases: %d, solvers: %d, pairs to run: %d (already done: %d)" % (len(cases), len(sdefs), len(tasks), len(done)))
    t0 = time.time()
    if workers <= 1:
        for i, t in enumerate(tasks, 1):
            row = run_pair(t)
            _append(out_dir, row)
            log("[%d/%d] %s %s -> %s (%d it)" % (i, len(tasks), row["case_id"], row["solver"], row.get("status"), int(row.get("iterations") or 0)))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, row in enumerate(ex.map(run_pair, tasks, chunksize=1), 1):
                _append(out_dir, row)
                log("[%d/%d] %s %s -> %s" % (i, len(tasks), row["case_id"], row["solver"], row.get("status")))
    log("finished in %.1f s" % (time.time() - t0))
    return skipped
