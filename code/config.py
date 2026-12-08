"""ALL settings of the benchmark in one place: suites (problem families, sizes, seeds), protocol (tolerance, budgets,
success rule), solver list with parameters and their sources, analysis options.

Values marked 'ours' are chosen by the authors because no source fixes them; values with a source name are taken from
that source.  The parameter values of SHM-SCGM are the defaults of the first experiment and may be tuned afterwards
(a tuning run uses its own output folder and a rule fixed beforehand).
"""
import copy
import os

# ------------------------------------------------------------------------------------------------ protocol
PROTOCOL = dict(
    eps_mu=1e-4,              # certified stopping test (manuscript (3.6)): mu <= eps_mu and ||grad f~(z,mu)|| <= eps_g;
    eps_g=1e-4,               #   values of Chen (2012, Math. Program. 134), Example 4, p. 95: ||G(z^k)||_inf <= 1e-4 and mu_k <= 1e-4
    maxit=20000,              # iteration budget; large, so that the evaluation budgets bind
    max_nf=50000,             # budget of evaluations of f~   (ours; refused by the oracle when exhausted)
    max_ng=50000,             # budget of evaluations of grad f~ (ours)
    gap_tol=1e-4,             # criterion (b): f(x) - f_ref <= gap_tol * (1 + |f_ref|)   (ours)
    gap_families=("lv06", "lv19"),   # families on which criterion (b) is applied; images: criterion (a) + PSNR
    # f_ref of criterion (b): best final f over THESE 15 solvers, a fixed set, so that
    # adding solvers cannot move the reference; fref_dir: folder whose raw_runs.csv provides
    # them (None = the analysed folder; the 'sens' preset reads ../final4)
    fref_solvers=("SHM-FR-W", "SHM-HS-W", "SHM-DY-W", "SHM-PRP-W", "SHM-FR-A", "SHM-HS-A", "SHM-DY-A", "SHM-PRP-A",
                  "SHM-FR-W-noalign", "SHM-FR-W-sdrestart", "SD-W", "SD-A", "CZ-SCG-W", "CZ-SCG-A", "ESA-WC"),
    fref_dir=None,
    timing_repeats=5,         # a run shorter than timing_short seconds is repeated until timing_repeats timed calls
    timing_short=1.0,         #   exist; the median wall and CPU times are reported (counts must agree, else flagged)
    timing="median of timing_repeats calls for runs shorter than timing_short s, else one call; no warm-up (the first run of a solver in a process includes compilation)",
)

# ---------------------------------------------------------------------------------------------- solvers
_W = dict(ls="wolfe", delta_w=1e-4, sigma=0.1)               # weak Wolfe constants of the HM-SCGM experiments
_A = dict(ls="armijo", delta_a=1e-4, tau=0.5)                # Armijo constants: ours (HM-SCGM states none)
_A0 = dict(a0_rule="scaled", alpha_min=1e-10)                # first WEAK WOLFE trial step: Nocedal-Wright Sect. 3.5,
                                                             #   clipped to [alpha_min, 1] (alpha_min ours); Armijo keeps
                                                             #   the trial step 1; CZ and ESA keep their own rules
_SHM = dict(rho=50.0, nu=0.05, r=0.4, mu0=1.0, eta=0.5, gamma=1.0, **_A0)   # rho, nu, r: HM-SCGM; mu0, eta, gamma: ours
_CZ = dict(mu0=1.0, eta=0.5, gamma=2.0, eps0=1e-10, rr=1.0)  # Chen-Zhou: mu0, gamma, gamma1 (= eta), eps0; rr ours
_SD = dict(mu0=1.0, eta=0.5, gamma=1.0, **_A0)               # same rule for mu and first trial step as SHM-SCGM
_SRC = "HM-SCGM direction + this paper"
_ABL = "ablation of this paper (Lemma 4.1 still holds)"
_SDS = "steepest descent, same smoothing, mu rule, line search and stopping test (ours)"
_AS = ("HM-SCGM direction + this paper; Armijo first trial NW Sect. 3.5 interpolation rule "
       "min{1, 1.01*2(f_k - f_{k-1})/g_k'd_k}, clipped below at 1e-10 (ours)")
_MAT = "matched continuation mu0 = 1, eta = 0.5, gamma = 1 (SHM-SCGM values); other parameters as the original"

SOLVERS = [
    # the method: four conjugate parameters, both line searches
    dict(name="SHM-FR-W", fn="shm_scgm", opts=dict(kind="FR", **_SHM, **_W), source=_SRC, group="main"),
    dict(name="SHM-HS-W", fn="shm_scgm", opts=dict(kind="HS", **_SHM, **_W), source=_SRC, group="main"),
    dict(name="SHM-DY-W", fn="shm_scgm", opts=dict(kind="DY", **_SHM, **_W), source=_SRC, group="main"),
    dict(name="SHM-PRP-W", fn="shm_scgm", opts=dict(kind="PRP", **_SHM, **_W), source=_SRC, group="main"),
    dict(name="SHM-FR-A", fn="shm_scgm", opts=dict(kind="FR", **_SHM, **_A), source=_SRC, group="main"),
    dict(name="SHM-HS-A", fn="shm_scgm", opts=dict(kind="HS", **_SHM, **_A), source=_SRC, group="main"),
    dict(name="SHM-DY-A", fn="shm_scgm", opts=dict(kind="DY", **_SHM, **_A), source=_SRC, group="main"),
    dict(name="SHM-PRP-A", fn="shm_scgm", opts=dict(kind="PRP", **_SHM, **_A), source=_SRC, group="main"),
    # ablations of the direction (FR, weak Wolfe)
    dict(name="SHM-FR-W-noalign", fn="shm_scgm", opts=dict(kind="FR", align=False, **_SHM, **_W), source=_ABL,
         group="ablation"),
    dict(name="SHM-FR-W-sdrestart", fn="shm_scgm", opts=dict(kind="FR", restart="sd", **_SHM, **_W), source=_ABL,
         group="ablation"),
    # smoothing steepest descent in the same framework
    dict(name="SD-W", fn="smoothing_sd", opts=dict(**_SD, **_W), source=_SDS, group="baseline"),
    dict(name="SD-A", fn="smoothing_sd", opts=dict(**_SD, **_A), source=_SDS, group="baseline"),
    # competitors from the literature (same smoothing function and stopping test)
    dict(name="CZ-SCG-W", fn="cz_scg", opts=dict(**_CZ, **_W),
         source="Chen-Zhou 2010, Alg. 2.2 with weak Wolfe (their Remark 2.4); Wolfe constants ours", group="competitor"),
    dict(name="CZ-SCG-A", fn="cz_scg", opts=dict(**_CZ, ls="armijo", delta_a=0.1, tau=0.4),
         source="Chen-Zhou 2010, Alg. 2.2: Armijo with rho=0.4, delta=0.1 as printed", group="competitor"),
    dict(name="ESA-WC", fn="esa_wc", opts=dict(mu0=0.01, gamma=100.0, eta=0.5, delta_a=0.001, tau=0.25, s0=1.0),
         source="Wang-Chen 2022, ESA, Sect. 4.1.1 values: delta=0.001, rho=0.25, eta0=0.01, tau=100, tau1=0.5; "
                "s0 not stated (ours: 1)", group="competitor"),
    # ---- further variants ----
    # Armijo with the safeguarded first trial step (NW Sect. 3.5 scaled rule, clipped to [alpha_min, 1] = [1e-10, 1])
    dict(name="SHM-FR-As", fn="shm_scgm", opts=dict(kind="FR", **_SHM, **_A, a0_armijo="interp"), source=_AS,
         group="armijo0"),
    dict(name="SHM-HS-As", fn="shm_scgm", opts=dict(kind="HS", **_SHM, **_A, a0_armijo="interp"), source=_AS,
         group="armijo0"),
    dict(name="SHM-DY-As", fn="shm_scgm", opts=dict(kind="DY", **_SHM, **_A, a0_armijo="interp"), source=_AS,
         group="armijo0"),
    dict(name="SHM-PRP-As", fn="shm_scgm", opts=dict(kind="PRP", **_SHM, **_A, a0_armijo="interp"), source=_AS,
         group="armijo0"),
    dict(name="SD-As", fn="smoothing_sd", opts=dict(**_SD, **_A, a0_armijo="interp"),
         source=_SDS + "; Armijo first trial as SHM-*-As", group="armijo0"),
    # diagnosis of the CZ-SCG-A line-search failures: each variant changes one thing of CZ-SCG-A
    dict(name="CZ-SCG-A-sdfb", fn="cz_scg", opts=dict(**_CZ, ls="armijo", delta_a=0.1, tau=0.4, descent_c=0.95),
         source="CZ-SCG-A + sufficient-descent fallback: d = -g if g'd > -c||g||^2, c = 1 - nu = 0.95 (ours)",
         group="czdiag"),
    dict(name="CZ-SCG-A-same", fn="cz_scg", opts=dict(**_CZ, ls="armijo", delta_a=0.1, tau=0.4, cz_y="same"),
         source="CZ-SCG-A with the same-level difference vector y_k of SHM-SCGM (ours)", group="czdiag"),
    # matched continuation: every solver with mu0 = 1, eta = 0.5, gamma = 1 (the values of SHM-SCGM)
    dict(name="CZ-SCG-W-m", fn="cz_scg", opts=dict(_CZ, gamma=1.0, **_W), source=_MAT, group="matched"),
    dict(name="CZ-SCG-A-m", fn="cz_scg", opts=dict(_CZ, gamma=1.0, ls="armijo", delta_a=0.1, tau=0.4), source=_MAT,
         group="matched"),
    dict(name="ESA-WC-m", fn="esa_wc", opts=dict(mu0=1.0, gamma=1.0, eta=0.5, delta_a=0.001, tau=0.25, s0=1.0),
         source=_MAT, group="matched"),
    # SHM-FR-W with the thresholds of the competitors (gamma = 2: Chen-Zhou; gamma = 100: Wang-Chen)
    dict(name="SHM-FR-W-g2", fn="shm_scgm", opts=dict(kind="FR", **dict(_SHM, gamma=2.0), **_W),
         source="SHM-FR-W with gamma = 2 (Chen-Zhou's value)", group="gamma"),
    dict(name="SHM-FR-W-g100", fn="shm_scgm", opts=dict(kind="FR", **dict(_SHM, gamma=100.0), **_W),
         source="SHM-FR-W with gamma = 100 (Wang-Chen's value)", group="gamma"),
    # variable smoothing of Boehm-Wright (2021), Alg. 1; composite structure needed: cz and sp only
    dict(name="BW-VS", fn="bw_vs", opts=dict(k_star=10000), families=("cz", "sp"),
         source="Boehm-Wright 2021, Alg. 1 (Moreau envelope of the outer g, step 1/L_k, lam_k = (2 rho)^-1 k^-1/3); "
                "rho chosen so that mu = 2 lam reaches eps_mu at k_star = 10000 = maxit/2 (our choice; rho = 464.2)",
         group="bw"),
]

# --------------------------------------------------------------------------------------------- suites
# image families are run with the comparison set only (one SHM representative per line search, the steepest-descent
# baseline and the competitors); the four conjugate parameters and the ablations are compared on lv06/lv19.
# Cost per image run is bounded by the evaluation budgets: about 3.6 min (cz, 128) and 15 min (sp, 256) single-threaded
# (planning measurement); 512 x 512 would cost up to about 2 h per run and is not used.
CMP = ["SHM-FR-W", "SHM-FR-A", "SD-W", "SD-A", "CZ-SCG-W", "CZ-SCG-A", "ESA-WC"]
# solvers run on the image families
IMG = CMP + ["SHM-HS-W", "SHM-FR-As", "SD-As", "CZ-SCG-A-sdfb", "CZ-SCG-A-same", "CZ-SCG-W-m", "CZ-SCG-A-m", "ESA-WC-m",
             "SHM-FR-W-g2", "SHM-FR-W-g100", "BW-VS"]
# sensitivity grid of SHM-FR-W (separate preset 'sens'): gamma x eta x mu0
GRID = [(g, e, m) for g in (0.5, 1.0, 2.0, 10.0) for e in (0.25, 0.5, 0.75) for m in (0.1, 1.0)]


def grid_name(g, e, m):
    return "SHM-FR-W_g%g_e%g_m%g" % (g, e, m)
SHM_SD = [s["name"] for s in SOLVERS if s["group"] in ("main", "ablation", "baseline")]

SUITES = {
    "smoke": dict(
        lv06=[3, 5, 11], lv19=[2, 9],
        cz=dict(images=["phantom"], side=24, grid=[("phi1", "D1")], beta=0.001, alpha=1.0, snr=60, seeds=[1], starts=["observed"]),
        sp=dict(images=["phantom"], side=24, densities=[0.5], lam=1.0, phis=["abs"], seeds=[1]),
    ),
    "full": dict(
        lv06="all", lv19="all",
        cz=dict(images=[("cameraman", 128), ("boat", 128), ("phantom", 128)],
                grid=[(p, d) for d in ("D0", "D1", "D2") for p in ("phi1", "phi2", "phi3")],
                beta=0.001, alpha=1.0, snr=60, seeds=[1], starts=["observed"], solvers=IMG,
                table12=dict(image=("cameraman", 128), phi="phi1", D="D1", settings=[(0.001, 1.0, 45), (0.02, 0.5, 60)],
                             starts=["flat0.0001", "flat0.001", "flat0.01", "flat0.1", "flat0.2", "flat0.4",
                                     "flat0.6", "flat0.8", "observed", "random"])),
        sp=dict(images=[("cameraman", 256), ("hill", 256), ("man", 256), ("boat", 256)], densities=[0.5, 0.9],
                lam=1.0, phis=["abs", "phi2"], seeds=[1], solvers=IMG),
    ),
}
# sensitivity grid: lv06, lv19 and the whole cz family (47 cases), SHM-FR-W at the 24 settings of GRID only
SUITES["sens"] = dict(lv06="all", lv19="all",
                      cz=dict(SUITES["full"]["cz"], solvers=[grid_name(*t) for t in GRID]))
SENS_SOLVERS = [dict(name=grid_name(g, e, m), fn="shm_scgm",
                     opts=dict(kind="FR", **dict(_SHM, gamma=g, eta=e, mu0=m), **_W),
                     source="sensitivity grid of SHM-FR-W (gamma, eta, mu0) = (%g, %g, %g)" % (g, e, m), group="sens")
                for g, e, m in GRID]

# R4 (comment M4): sensitivity of BW-VS to its parameter rho (varpi in the paper), separate preset 'bwsens'.
# (i) the convention of the main benchmark, mu_k = 2 lam_k, with k_star in BW_KSTAR (rho = 1/(eps_mu k_star^(1/3)):
#     737, 585 and 368; k_star = 20000 = maxit gives the smallest rho for which mu_k reaches eps_mu within the
#     iteration limit); BW-VS itself (k_star = 10000, rho = 464.2) is in final4;
# (ii) cz only: mu_match, mu_k = 2 beta phi'(0+) lam_k, the Huber width of the envelope of beta phi near 0, with
#     rho = beta phi'(0+) / (eps_mu k_star^(1/3)) per case (for example 0.464 for beta = 0.001, phi'(0+) = 1, against
#     the modulus beta M_phi = 0.002); the code checks rho >= modulus in every run;
# (iii) control: BW-VS-k10000 has exactly the options of BW-VS (k_star = 10000, rho = 464.2) and repeats it
#     with the MATLAB release of the bwsens runs, because final4 was run with R2025b (author's decision, R4).
BW_KSTAR = (2500, 5000, 20000)
BW_KSTAR_MATCH = (2500, 5000, 10000)
BW_SENS_SOLVERS = (
    [dict(name="BW-VS-k10000", fn="bw_vs", opts=dict(k_star=10000), families=("cz", "sp"),
          source="control: the options of BW-VS (k_star = 10000, rho = 464.2), rerun with the release of the bwsens "
                 "runs", group="bwsens")]
    + [dict(name="BW-VS-k%d" % k, fn="bw_vs", opts=dict(k_star=k), families=("cz", "sp"),
          source="Boehm-Wright 2021, Alg. 1, as BW-VS but k_star = %d (rho = %.1f)" % (k, 1.0 / (1e-4 * k ** (1 / 3))),
          group="bwsens") for k in BW_KSTAR]
    + [dict(name="BW-VS-match-k%d" % k, fn="bw_vs", opts=dict(k_star=k, mu_match=True), families=("cz",),
            source="Boehm-Wright 2021, Alg. 1, mu_k = 2 beta phi'(0+) lam_k (Huber width of env(beta phi)), "
                   "reaches eps_mu at k_star = %d" % k, group="bwsens") for k in BW_KSTAR_MATCH])
SUITES["bwsens"] = dict(cz=dict(SUITES["full"]["cz"], solvers=[s["name"] for s in BW_SENS_SOLVERS]),
                        sp=dict(SUITES["full"]["sp"], solvers=["BW-VS-k10000"] + ["BW-VS-k%d" % k for k in BW_KSTAR]))

# figures are made at the text width of the manuscript (A4, 2.5 cm margins: 16.0 cm = 6.3 in) and included at
# width=\textwidth, so that the font sizes below are the printed sizes
ANALYSIS = dict(profile_metrics=("iterations", "nf", "ng", "nfg", "time_wall"), tau_max=None, log_axis=True,
                titles=False, legend_loc="below", legend_ncol=4, font_size=10.5, line_width=1.6,
                fig_width=6.3, fig_height=3.6)


def get_config(preset="smoke"):
    cfg = dict(preset=preset, protocol=copy.deepcopy(PROTOCOL),
               solvers=copy.deepcopy(SENS_SOLVERS if preset == "sens" else
                                     BW_SENS_SOLVERS if preset == "bwsens" else SOLVERS),
               suite=copy.deepcopy(SUITES[preset]), analysis=copy.deepcopy(ANALYSIS))
    if preset == "sens":          # f_ref from the 15 reference solvers of the main run (folder next to sens/)
        cfg["protocol"]["fref_dir"] = os.path.join("..", "final4")
    return cfg
