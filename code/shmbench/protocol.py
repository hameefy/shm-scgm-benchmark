"""Protocol record: software, hardware, threading, every parameter and its source, and the documented resolutions of
ambiguities in the sources.  Written once per run folder (protocol.txt + config_snapshot.json)."""
import json
import os
import platform
import sys

RESOLUTIONS = [
    "Chen-Zhou blur kernel a(i,j)=exp(-2(i/3)^2-2(j/3)^2) (7x7) is printed without normalisation; implemented normalised to sum 1 with reflective boundary.",
    "Chen-Zhou Algorithm 2.2, Step 0: the exponent r of eps0*||g||^r is not given numerically; implemented with r=1 (the term is of order 1e-10 for any r).",
    "Chen-Zhou direction: d^T z = 0, a non-finite direction or a non-descent direction is undefined in the paper; implemented as restart with -g and counted in 'restarts'.",
    "Chen-Zhou y_k uses g_{k+1} evaluated at mu_{k+1} (mixed smoothing levels) as printed; SHM-SCGM uses the same-level difference.",
    "Chen-Zhou potential phi3 = (|t|+alpha)^p: p is not given; implemented with p = 0.5.",
    "SNR of the observed images: SNR = 10 log10( mean((A x_orig)^2) / noise variance ).",
    "Images are resized (bicubic) to the stated size; 'phantom' is the modified Shepp-Logan phantom generated in code.",
    "l1 salt-and-pepper model: f(x) = ||x-y||_1 + lam * sum_i phi((D1 x)_i), D1 first differences; lam and phi are ours (not fixed by a source).",
    "Luksan-Vlcek problems come from the authors' Fortran sources (test06, test19) via tools/fortran2py.py; lv06 #6, lv19 #10, lv19 #21 are not run (reasons in the registry); lv19 #13 (Colville 1) and #14 (HS78) are excluded because f is unbounded below (the cubic and product terms outgrow the exact penalty, assumption (S1) fails), a decision made after the first full run, in which none of the 15 solvers solved them; rows already present for them are dropped by the analysis.",
    "lv19 smoothing: abs -> Huber, max -> plus-function recursion, sqrt(u) -> sqrt(u+mu^2), branch-coded kinks -> plus function; gradients by forward-mode differentiation.",
    "Failed line searches (trial limit reached: 150 trials weak Wolfe, 60 trials Armijo) end the run with status line_search_failure; the last unverified trial step is never accepted (manuscript Remark 3.2).",
    "Stopping test, identical for all solvers: (z, mu) certified if mu <= eps_mu and ||grad f~(z, mu)|| <= eps_g, applied to the current pair and to (x_{k+1}, mu_k) with the old-level gradient before a threshold reduction (manuscript (3.6), Algorithm 1). The field 'exit' records which test fired (current / event).",
    "Success rule: (a) certified stopping test within maxit iterations and the evaluation budgets; (b) on lv06 and lv19 additionally f(x) - f_ref <= gap_tol (1+|f_ref|) with f_ref the best final value found on the case by the 15 solvers of the first full benchmark (protocol key fref_solvers), so that adding solvers cannot move the reference; for the 'sens' preset f_ref is read from the main run (../final4).",
    "ESA (Wang-Chen 2022) is applied to the same smoothing function f~ as all other solvers (their own smoothing of ||d_i u|| is not used); its stopping rule eta_k < tol is replaced by the common certified test; s0 (initial Armijo step) is not stated in the paper, ours = 1; iterations count Steps 1.1-1.5 once; 'restarts' counts rejected extrapolations (v = u_k).",
    "Ablations SHM-FR-W-noalign (alignment test g^T g_{k-1} < r||g||^2 removed) and SHM-FR-W-sdrestart (restart branch d = -g): both keep the bounds of Lemma 4.1, so the theory still applies.",
    "Smoothed maximum (lv06): the plus-function recursion uses the order in which the Fortran source defines the partial functions.",
    "Timing: runs shorter than timing_short seconds are repeated (deterministically) up to timing_repeats calls and the median wall/CPU time is reported; timing_consistent=False flags a rerun whose counts differ.",
    "Evaluations of f~ and of its gradient are counted separately; the true objective f used for reporting is not counted.",
    "Accurate decrease test (sp family only; introduced after a first full run, in which the sp line searches failed at mu ~ 1e-4 for this reason): "
    "every sufficient-decrease test (weak Wolfe (W1), Armijo, ESA Step 1.3 comparison) uses f~(x_s) - f~(x) computed termwise "
    "without cancellation (SPProblem.ft_diff), counted as one evaluation of f~; the inequality tested is unchanged. "
    "Reason: near mu = 1e-4 the attainable decrease is below one ulp of f~ (~2e4), so the difference of the two computed sums "
    "decides the test by rounding. lv06, lv19 and cz are unchanged bit for bit (their decrease stays far above the rounding floor).",
    "Cost measure: nf + ng (evaluations of f~ plus evaluations of its gradient), reported next to nf, ng, iterations and wall time.",
    "Armijo with a safeguarded first trial step (solvers SHM-*-As and SD-As): a_k = min{1, 1.01 * 2 (f_k - f_{k-1}) / (g_k^T d_k)} (Nocedal-Wright "
    "Sect. 3.5, interpolation rule), clipped below at alpha_min = 1e-10, first trial 1 at k = 0; f_k - f_{k-1} is the decrease of f~ "
    "achieved by the last accepted step at the level of that line search (termwise on sp); 'a0_clipped' counts first trials clipped at "
    "alpha_min. The other Armijo solvers keep the first trial 1. (The scaled rule alpha_{k-1} g'd_{k-1}/g'd_k is also implemented, "
    "a0_armijo='scaled', but not used: on CB2 its first trials shrank to 4.5e-7, since backtracking cannot enlarge a step.)",
    "Diagnosis of CZ-SCG-A: CZ-SCG-A-sdfb replaces a direction with g^T d > -0.95 ||g||^2 by -g (counted in 'descent_fallbacks'); "
    "CZ-SCG-A-same uses the same-level difference vector y_k = grad f~(x_{k+1}, mu_k) - grad f~(x_k, mu_k). At every line-search failure "
    "of any solver the column 'diag' records iteration, mu, f~, g^T d, ||g||, ||d||, cos(-g, d), branch, first and last trial step, the "
    "last computed difference f~(x + a d) - f~(x) and delta a g^T d (and, for CZ, d^T z and the two coefficients); these values are "
    "taken from quantities the solver computes anyway and do not change any decision or count.",
    "Matched continuation (solvers *-m): mu0 = 1, eta = 0.5, gamma = 1 for CZ-SCG and ESA; all other parameters as in the original solvers. "
    "SHM-FR-W-g2 and SHM-FR-W-g100: SHM-FR-W with the thresholds gamma = 2 (Chen-Zhou) and gamma = 100 (Wang-Chen).",
    "Boehm-Wright variable smoothing (BW-VS), cz and sp only: F_lam(x) = h(x) + g_lam(Ax) with the Moreau envelope g_lam of the outer "
    "function (cz: h = ||b - A x||^2, g = beta sum phi(D x); sp: h = 0, A = [I; D1], g = sum |u - y| + lam sum phi(v)); gradient (20) of "
    "their paper with the exact scalar prox of c phi (soft thresholding for |.|, monotone Newton for phi1-phi3); step 1/L_k, "
    "L_k = L_h + ||A||^2 / lam_k with L_h and ||A||^2 computed from the 1-D factors (eigenvalues); lam_k = (2 rho)^-1 k^(-1/3) with rho "
    "chosen so that our level mu_k = 2 lam_k (s_mu = env_{mu/2}|.| + mu/4) equals eps_mu at k = k_star = 10000 (half the iteration budget), i.e. rho = 1/(eps_mu k_star^(1/3)) = 464.2; "
    "this rho exceeds the weak-convexity modulus of g (checked per case), so their assumptions hold. Stopping: the common test on "
    "(x_{k+1}, mu_k) with grad f~ of the common smoothing, evaluated (and counted) only when mu_k <= eps_mu. rho, lam_1, L_h, ||A||^2 "
    "and the modulus of each run are recorded in 'diag'.",
    "Sensitivity grid (preset 'sens'): SHM-FR-W with gamma in {0.5, 1, 2, 10}, eta in {0.25, 0.5, 0.75}, mu0 in {0.1, 1} on lv06, lv19 "
    "and all 47 cz cases (92 cases); the setting (1, 0.5, 1) is SHM-FR-W itself and is rerun inside the grid.",
    "Performance profiles: the tau grid ends exactly at the largest finite ratio, so that every curve ends at the "
    "fraction of the cases that the solver solves.",
]


def write_protocol(out_dir, cfg, skipped=()):
    os.makedirs(out_dir, exist_ok=True)
    import numpy, scipy, pandas, matplotlib
    lines = ["SHM-SCGM benchmark protocol", "=" * 28, "",
             "preset: %s" % cfg["preset"],
             "python: %s" % sys.version.replace("\n", " "),
             "platform: %s" % platform.platform(),
             "processor: %s; logical cpus: %s" % (platform.processor(), os.cpu_count()),
             "numpy %s, scipy %s, pandas %s, matplotlib %s" % (numpy.__version__, scipy.__version__, pandas.__version__, matplotlib.__version__),
             "threading env: " + ", ".join("%s=%s" % (k, os.environ.get(k, "<unset>")) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")),
             "", "PROTOCOL"]
    for k, v in cfg["protocol"].items():
        lines.append("  %s = %s" % (k, v))
    lines += ["", "SOLVERS (name: parameters; source)"]
    for s in cfg["solvers"]:
        lines.append("  %s: %s; %s" % (s["name"], json.dumps(s["opts"], sort_keys=True), s["source"]))
    lines += ["", "SUITE", "  " + json.dumps(cfg["suite"], default=str)]
    lines += ["", "ANALYSIS", "  " + json.dumps(cfg["analysis"])]
    lines += ["", "RESOLUTIONS OF AMBIGUITIES AND CHOICES"] + ["  - " + r for r in RESOLUTIONS]
    lines += ["", "LEVEL-BOUNDEDNESS CHECK (Remark 7.2(b)): smallest singular value of the 1-D blur matrix of the cz family"]
    try:
        from .problems.images import blur_matrix_1d
        import numpy as _np
        for side in sorted({c[1] if isinstance(c, (tuple, list)) else 24 for c in cfg["suite"].get("cz", {}).get("images", [])} or {24}):
            sv = _np.linalg.svd(blur_matrix_1d(int(side)), compute_uv=False)
            lines.append("  side %d: sigma_min = %.3e (A = A1 kron A1 has sigma_min = %.3e; > 0 means full rank, f level-bounded)" % (side, sv.min(), sv.min() ** 2))
    except Exception as exc:                       # reported, not fatal
        lines.append("  not computed: %s" % exc)
    lines.append("  sp family: A = I (full rank).")
    if skipped:
        lines += ["", "SKIPPED"] + ["  - " + s for s in skipped]
    with open(os.path.join(out_dir, "protocol.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(out_dir, "config_snapshot.json"), "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=1, default=str)
