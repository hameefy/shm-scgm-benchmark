"""Analysis from the raw log only: success rule (a) + (b), Dolan-More profiles, summary tables, image-quality table.
Everything is regenerated from raw_runs.csv; presentation options live in config.ANALYSIS."""
import os

import numpy as np
import pandas as pd

METRIC_LABEL = dict(iterations="iterations", nf=r"evaluations of $\tilde f$", ng=r"evaluations of $\nabla\tilde f$",
                    nfg=r"evaluations of $\tilde f$ and $\nabla\tilde f$", time_wall="wall time (s)")
FLOOR = dict(iterations=1.0, nf=1.0, ng=1.0, nfg=1.0, time_wall=1e-6)
# named comparison sets (a set is plotted when at least two of its solvers are present; cases on which a solver of
# the set was not run are left out of that set's profile)
SETS = dict(cmp=["SHM-FR-W", "SHM-FR-A", "SHM-FR-As", "SD-W", "SD-A", "SD-As", "CZ-SCG-W", "CZ-SCG-A", "ESA-WC"],
            img=["SHM-FR-W", "SHM-HS-W", "SHM-FR-A", "SHM-FR-As", "SD-W", "SD-A", "SD-As", "CZ-SCG-W", "CZ-SCG-A", "ESA-WC",
                 "BW-VS"],
            betas=["SHM-FR-W", "SHM-HS-W", "SHM-DY-W", "SHM-PRP-W", "SHM-FR-A", "SHM-HS-A", "SHM-DY-A", "SHM-PRP-A"],
            armijo0=["SHM-FR-A", "SHM-HS-A", "SHM-DY-A", "SHM-PRP-A", "SHM-FR-As", "SHM-HS-As", "SHM-DY-As",
                     "SHM-PRP-As", "SD-A", "SD-As"],
            ablation=["SHM-FR-W", "SHM-FR-W-noalign", "SHM-FR-W-sdrestart", "SD-W"],
            czdiag=["CZ-SCG-A", "CZ-SCG-A-sdfb", "CZ-SCG-A-same", "SHM-FR-A"],
            matched=["SHM-FR-W", "SD-W", "CZ-SCG-W-m", "CZ-SCG-A-m", "ESA-WC-m"],
            gamma=["SHM-FR-W", "SHM-FR-W-g2", "SHM-FR-W-g100", "CZ-SCG-W", "ESA-WC"])


def load(out_dir):
    df = pd.read_csv(os.path.join(out_dir, "raw_runs.csv"))
    for c in ("success",):
        df[c] = df[c].astype(str).str.lower().isin(("true", "1"))
    df["nfg"] = df["nf"] + df["ng"]                       # cost measure of the paper: f~ plus gradient evaluations
    return df


def add_success(df, protocol, ref_df=None):
    """success_a: stopping rule reached within the budgets.  success_b: objective gap against f_ref, the best finite
    final value on the case among the solvers protocol['fref_solvers'] (all solvers if that key is absent), taken
    from ref_df (default: df itself).  solved = (a) and, on the families listed in the protocol, (b).
    A case without any reference row gets f_ref = NaN, so criterion (b) fails there (reported by analyse_all)."""
    df = df.copy()
    src = df if ref_df is None else ref_df
    if protocol.get("fref_solvers"):
        src = src[src["solver"].isin(protocol["fref_solvers"])]
    ref = src["f_final"].replace([np.inf, -np.inf], np.nan).groupby(src["case_id"]).min()
    fin = df["f_final"].replace([np.inf, -np.inf], np.nan)
    df["f_ref"] = df["case_id"].map(ref)
    gap = (fin - df["f_ref"]) / (1.0 + df["f_ref"].abs())
    df["gap"] = gap
    df["success_a"] = df["success"]
    df["success_b"] = gap <= protocol["gap_tol"]
    use_b = df["family"].isin(protocol["gap_families"])
    df["solved"] = df["success_a"] & (df["success_b"] | ~use_b)
    return df


def cost_matrix(df, metric, solvers, subset_mask=None):
    d = df if subset_mask is None else df[subset_mask]
    piv = d.pivot_table(index="case_id", columns="solver", values=metric, aggfunc="first")
    solved = d.pivot_table(index="case_id", columns="solver", values="solved", aggfunc="first")
    piv = piv.reindex(columns=solvers)
    solved = solved.reindex(columns=solvers).fillna(False).astype(bool)
    cost = piv.clip(lower=FLOOR.get(metric, 1.0)).where(solved, np.inf)
    # a profile compares solvers on the same cases: keep only cases on which every solver of the set was run
    # (families may restrict their solvers; a missing row is reported by check_pairs, not counted as a failure)
    ran = d.pivot_table(index="case_id", columns="solver", values="status", aggfunc="count")
    ran = ran.reindex(index=cost.index, columns=solvers).fillna(0) > 0
    return cost[ran.all(axis=1)]


def profile_curves(cost, taus):
    best = cost.min(axis=1)
    out = {}
    for s in cost.columns:
        r = cost[s] / best
        r = r.where(np.isfinite(best), np.inf)          # cases solved by nobody stay in the denominator
        out[s] = np.array([(r <= t).sum() / len(cost) for t in taus])
    return out


def summary_table(df, solvers, common_set=None):
    """common_set: the medians 'median_*_common' are taken over the cases solved by every solver of this set that is
    present in the family and solves at least one of its cases (default: all solvers of the family).  Solvers that
    solve nothing are left out of the reference set, which would otherwise be empty on the image families."""
    rows = []
    all_solvers = solvers
    for fam, d in df.groupby("family"):
        solvers = [s for s in all_solvers if s in set(d["solver"])]     # a family may run a subset of the solvers
        nsolved = d.groupby("solver")["solved"].sum()
        ref = list(dict.fromkeys(s for s in (common_set or solvers) if s in solvers and nsolved.get(s, 0) > 0))
        ref = ref or solvers
        solved = d.pivot_table(index="case_id", columns="solver", values="solved", aggfunc="first").reindex(columns=ref).fillna(False).astype(bool)
        common = solved.index[solved.all(axis=1)]
        for s in solvers:
            ds = d[d["solver"] == s]
            row = dict(family=fam, solver=s, cases=len(ds), solved=int(ds["solved"].sum()),
                       failed_stopping_rule=int((~ds["success_a"]).sum()),
                       failed_gap_only=int((ds["success_a"] & ~ds["solved"]).sum()))
            for st in ("max_iterations", "max_function_evaluations", "line_search_failure", "numerical_error", "stalled",
                       "invalid_initial_point", "implementation_error"):
                row[st] = int((ds["status"] == st).sum())
            dc = ds[ds["case_id"].isin(common)]
            for m in ("iterations", "nf", "ng", "nfg", "time_wall"):
                row["median_" + m + "_common"] = float(dc[m].median()) if len(dc) else np.nan
            row["common_cases"] = len(common)
            row["common_set"] = "+".join(ref) if common_set else "all"
            row["descent_fallbacks"] = int(ds["descent_fallbacks"].sum()) if "descent_fallbacks" in ds else 0
            row["a0_clipped"] = int(ds["a0_clipped"].sum()) if "a0_clipped" in ds else 0
            row["restart_pct"] = float(100.0 * ds["restarts"].sum() / max(1, ds["iterations"].sum()))
            row["ls_trials_per_iteration"] = float(ds["ls_trials"].sum() / max(1, ds["iterations"].sum()))
            row["exit_event"] = int((ds["exit"] == "event").sum())
            row["exit_current"] = int((ds["exit"] == "current").sum())
            if "timing_consistent" in ds:
                row["timing_inconsistent"] = int((~ds["timing_consistent"].astype(str).str.lower().isin(("true", "1"))).sum())
            rows.append(row)
        # wins on iterations among all cases
        for m in ("iterations", "nf", "nfg", "time_wall"):
            ms = [s for s in solvers if not (m == "nf" and s == "BW-VS")]     # BW-VS: no f~ evaluations
            cost = cost_matrix(df, m, ms, df["family"] == fam)
            best = cost.min(axis=1)
            for s in ms:
                wins = int(((cost[s] == best) & np.isfinite(best)).sum())
                for r in rows:
                    if r["family"] == fam and r["solver"] == s:
                        r["wins_" + m] = wins
    return pd.DataFrame(rows)


def image_quality_table(df):
    d = df[df["family"].isin(["cz", "sp"]) & df["psnr"].notna()]
    if d.empty:
        return pd.DataFrame()
    g = d.groupby(["family", "solver"]).agg(runs=("psnr", "size"), mean_psnr=("psnr", "mean"),
                                           mean_iterations=("iterations", "mean"), mean_nf=("nf", "mean"),
                                           mean_time=("time_wall", "mean"), solved=("solved", "sum"))
    return g.reset_index()


def per_case_wide(df):
    keep = ["iterations", "nf", "ng", "nfg", "time_wall", "f_final", "status"]
    out = {}
    for k in keep:
        w = df.pivot_table(index="case_id", columns="solver", values=k, aggfunc="first")
        w.columns = ["%s:%s" % (k, c) for c in w.columns]
        out[k] = w
    return pd.concat(out.values(), axis=1)


def failures_table(df):
    """One row per line-search failure with the diagnostics recorded at the failure (column 'diag', JSON)."""
    import json
    d = df[df["status"] == "line_search_failure"] if "diag" in df else df.iloc[0:0]
    rows = []
    for _, r in d.iterrows():
        rec = dict(family=r["family"], case_id=r["case_id"], solver=r["solver"])
        try:
            rec.update(json.loads(r["diag"]) if isinstance(r["diag"], str) and r["diag"] else {})
        except ValueError:
            rec["diag_unparsed"] = r["diag"]
        rows.append(rec)
    return pd.DataFrame(rows)


def plot_profiles(df, solvers, an_cfg, out_dir, tag="all", subset_mask=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(out_dir, "profiles"), exist_ok=True)
    plt.rcParams.update({"font.size": an_cfg["font_size"], "pdf.fonttype": 42})   # TrueType, no Type 3 fonts
    for m in an_cfg["profile_metrics"]:
        if m == "nf" and "BW-VS" in solvers:      # BW-VS evaluates no f~ (fixed step): an nf ratio means nothing
            continue
        cost = cost_matrix(df, m, solvers, subset_mask)
        if len(cost) == 0:
            continue
        # ratio to the best solver on each case (row-wise division; failures are inf and are dropped here)
        finite = cost.div(cost.min(axis=1).replace(0, np.nan), axis=0).replace(np.inf, np.nan).stack()
        tmax = an_cfg["tau_max"] or max(2.0, float(finite.max()) if len(finite) else 2.0)
        taus = np.exp(np.linspace(0, np.log(tmax), 400))
        taus[0], taus[-1] = 1.0, tmax          # exp(log(tmax)) can be one ulp below tmax and drop the largest ratio
        curves = profile_curves(cost, taus)
        ncol = an_cfg.get("legend_ncol", 3)
        rows = int(np.ceil(len(curves) / ncol))
        fig, ax = plt.subplots(figsize=(an_cfg.get("fig_width", 6.3), an_cfg.get("fig_height", 3.6) + 0.28 * rows))
        for s, rho in curves.items():         # Armijo-based solvers dashed, the others solid
            ls = "--" if ("-A" in s or s.startswith("ESA")) else "-"
            ax.step(taus, rho, where="post", label=s, linewidth=an_cfg["line_width"], linestyle=ls)
        ax.set_xscale("log" if an_cfg["log_axis"] else "linear")
        if an_cfg["log_axis"]:
            from matplotlib.ticker import NullFormatter
            ax.xaxis.set_minor_formatter(NullFormatter())    # label decades only (minor labels overlap)
        ax.set_xlabel(r"$\tau$ (%s)" % METRIC_LABEL[m])
        ax.set_ylabel(r"$\rho_s(\tau)$")
        ax.set_ylim(0, 1.02)
        ax.set_xlim(1.0, tmax * (1.06 if an_cfg["log_axis"] else 1.02))   # the last step stays visible
        ax.grid(alpha=0.3)
        if an_cfg["legend_loc"] == "below":                  # under the axes, full width, so that no curve is hidden
            fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=ncol, frameon=False,
                       fontsize=an_cfg["font_size"], handlelength=2.2, columnspacing=1.2)
            fig.tight_layout(rect=(0, (0.22 * rows + 0.08) / fig.get_figheight(), 1, 1))
        elif an_cfg["legend_loc"] == "outside":              # beside the axes
            ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=an_cfg["font_size"] - 3)
            fig.tight_layout()
        else:
            ax.legend(loc=an_cfg["legend_loc"], fontsize=an_cfg["font_size"] - 3)
            fig.tight_layout()
        base = os.path.join(out_dir, "profiles", "profile_%s_%s" % (tag, m))
        fig.savefig(base + ".pdf")
        fig.savefig(base + ".png", dpi=200)
        plt.close(fig)
        pd.DataFrame(curves, index=taus).rename_axis("tau").to_csv(base + ".csv")


def check_pairs(df, cfg, out_dir, log=print):
    """Integrity: every (case, solver) pair of the preset must have exactly one row; missing or duplicated pairs are
    listed in tables/integrity.txt (re-running the same command fills missing pairs)."""
    from .suite import build_cases, runs_pair
    cases = build_cases(cfg)[0]
    expected = {"%s||%s" % (c["case_id"], s["name"]) for c in cases for s in cfg["solvers"] if runs_pair(c, s)}
    counts = df["key"].value_counts()
    present = set(counts.index)
    missing = sorted(expected - present)
    dupl = sorted(counts[counts > 1].index)
    extra = sorted(present - expected)
    os.makedirs(os.path.join(out_dir, "tables"), exist_ok=True)
    with open(os.path.join(out_dir, "tables", "integrity.txt"), "w", encoding="utf-8") as fh:
        fh.write("expected pairs: %d\npresent pairs: %d\nmissing: %d\nduplicated: %d\nnot in preset (dropped from the analysis): %d\n"
                 % (len(expected), len(present & expected), len(missing), len(dupl), len(extra)))
        for tag, lst in (("MISSING", missing), ("DUPLICATED", dupl), ("NOT IN PRESET", extra)):
            for kk in lst:
                fh.write("%s %s\n" % (tag, kk))
    if missing or dupl:
        log("INTEGRITY: %d missing, %d duplicated pairs (see tables/integrity.txt); "
            "re-run the same command to fill missing pairs" % (len(missing), len(dupl)))
    if extra:
        log("INTEGRITY: %d rows of pairs not in the preset are kept in raw_runs.csv and dropped from the analysis"
            % len(extra))
    return missing, dupl, extra


def analyse_all(out_dir, cfg, log=print):
    raw = load(out_dir)
    ref_df = None
    if cfg["protocol"].get("fref_dir"):
        rp = os.path.normpath(os.path.join(out_dir, cfg["protocol"]["fref_dir"]))
        ref_df = load(rp)
        log("f_ref of criterion (b) taken from %s (solvers: %s)" % (rp, ", ".join(cfg["protocol"]["fref_solvers"])))
    df = add_success(raw, cfg["protocol"], ref_df)
    gapfam = df["family"].isin(cfg["protocol"]["gap_families"])
    noref = sorted(set(df.loc[gapfam & df["f_ref"].isna(), "case_id"]))
    if noref:
        log("WARNING: %d case(s) without reference value f_ref (criterion (b) fails there): %s"
            % (len(noref), ", ".join(noref[:5])))
    extra = check_pairs(df, cfg, out_dir, log)[2]
    # rows of pairs no longer in the preset (e.g. problems excluded in the registry after a run) stay in raw_runs.csv
    # as the record, but are not analysed; f_ref is per case, so the other cases are unaffected
    df = df[~df["key"].isin(extra)]
    solvers = [s["name"] for s in cfg["solvers"] if s["name"] in set(df["solver"])]
    os.makedirs(os.path.join(out_dir, "tables"), exist_ok=True)
    df.to_csv(os.path.join(out_dir, "tables", "runs_with_success.csv"), index=False)
    summary_table(df, solvers, SETS["img"] + SETS["cmp"]).to_csv(
        os.path.join(out_dir, "tables", "summary_by_solver.csv"), index=False)
    failures_table(df).to_csv(os.path.join(out_dir, "tables", "failures.csv"), index=False)
    per_case_wide(df).to_csv(os.path.join(out_dir, "tables", "per_case_wide.csv"))
    iq = image_quality_table(df)
    if len(iq):
        iq.to_csv(os.path.join(out_dir, "tables", "image_quality.csv"), index=False)
    if cfg["preset"] == "sens":                              # 24 settings: a table, not profiles
        log("analysis written to %s" % out_dir)
        return df
    for tag, ss in SETS.items():
        ss = [s for s in ss if s in solvers]
        if len(ss) >= 2:
            plot_profiles(df, ss, cfg["analysis"], out_dir, "set-" + tag)
    for fam in sorted(df["family"].unique()):
        present = set(df.loc[df["family"] == fam, "solver"])
        base = SETS["img"] if fam in ("cz", "sp") else SETS["cmp"]
        fam_solvers = [s for s in base if s in present and s in solvers]
        if len(fam_solvers) >= 2:
            plot_profiles(df, fam_solvers, cfg["analysis"], out_dir, fam, df["family"] == fam)
    log("analysis written to %s" % out_dir)
    return df
