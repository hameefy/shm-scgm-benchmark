"""Build the list of cases of a suite and instantiate them.  A case is a small picklable dict ('spec'); the
problem object is created inside the worker so that nothing large crosses process boundaries."""
import numpy as np

from .problems import lv, images


def _flat_or_random(problem, start, seed):
    if start == "observed":
        return problem.x0_observed.copy()
    if start.startswith("flat"):
        return np.full(problem.n * problem.n, float(start[4:]))
    if start == "random":
        return np.random.default_rng(10_000 + seed).random(problem.n * problem.n)
    raise ValueError(start)


def instantiate(spec):
    kind = spec["kind"]
    if kind == "lv06":
        p = lv.LV06(spec["nx"])
        return p, p.x0.copy()
    if kind == "lv19":
        p = lv.LV19(spec["nx"])
        return p, p.x0.copy()
    if kind == "cz":
        p = images.CZProblem(spec["image"], spec["side"], spec["phi"], spec["D"], spec["beta"], spec["alpha"],
                             spec["snr"], spec["seed"])
        return p, _flat_or_random(p, spec["start"], spec["seed"])
    if kind == "sp":
        p = images.SPProblem(spec["image"], spec["side"], spec["density"], spec["lam"], spec["phi"], spec["seed"])
        return p, _flat_or_random(p, "observed", spec["seed"])
    raise ValueError(kind)


def build_cases(cfg):
    suite = cfg["suite"]
    cases, skipped = [], []
    have = set(images.available_images())

    def add(family, spec, label):
        sel_solvers = (suite.get(family) or {}).get("solvers") if isinstance(suite.get(family), dict) else None
        cases.append(dict(case_id="%s|%s" % (family, label), family=family, spec=spec, solvers=sel_solvers))

    for fam, mod in (("lv06", "lv06"), ("lv19", "lv19")):
        sel = suite.get(fam)
        if not sel:
            continue
        nums = lv.available(fam) if sel == "all" else [k for k in sel if (fam, k) not in lv.NOT_RUN]
        for k in nums:
            add(fam, dict(kind=fam, nx=k), "%s-%02d" % (fam.upper(), k))
        for (f, k), why in lv.NOT_RUN.items():
            if f == fam:
                skipped.append("%s #%d not run: %s" % (f, k, why))

    cz = suite.get("cz")
    if cz:
        for item in cz["images"]:
            name, side = (item, cz.get("side")) if isinstance(item, str) else item
            if name not in have:
                skipped.append("cz: image '%s' missing (put %s.png in data/images/)" % (name, name))
                continue
            for phi, D in cz["grid"]:
                for seed in cz["seeds"]:
                    for start in cz["starts"]:
                        spec = dict(kind="cz", image=name, side=side, phi=phi, D=D, beta=cz["beta"],
                                    alpha=cz["alpha"], snr=cz["snr"], seed=seed, start=start)
                        add("cz", spec, "CZ-%s-%d-%s-%s-b%g-a%g-snr%g-s%d-%s" % (name, side, phi, D, cz["beta"], cz["alpha"], cz["snr"], seed, start))
        t12 = cz.get("table12")
        if t12 and t12["image"][0] not in have:
            skipped.append("cz table12: image '%s' missing (put %s.png in data/images/)" % ((t12["image"][0],) * 2))
        if t12 and t12["image"][0] in have:
            name, side = t12["image"]
            for beta, alpha, snr in t12["settings"]:
                for start in t12["starts"]:
                    spec = dict(kind="cz", image=name, side=side, phi=t12["phi"], D=t12["D"], beta=beta, alpha=alpha,
                                snr=snr, seed=1, start=start)
                    add("cz", spec, "CZ12-%s-%d-b%g-a%g-snr%g-%s" % (name, side, beta, alpha, snr, start))
    sp = suite.get("sp")
    if sp:
        for item in sp["images"]:
            name, side = (item, sp.get("side")) if isinstance(item, str) else item
            if name not in have:
                skipped.append("sp: image '%s' missing (put %s.png in data/images/)" % (name, name))
                continue
            for dens in sp["densities"]:
                for phi in sp["phis"]:
                    for seed in sp["seeds"]:
                        spec = dict(kind="sp", image=name, side=side, density=dens, lam=sp["lam"], phi=phi, seed=seed)
                        add("sp", spec, "SP-%s-%d-d%g-%s-l%g-s%d" % (name, side, dens, phi, sp["lam"], seed))
    return cases, skipped


def runs_pair(case, solver):
    """True if the solver is run on the case.  `solver` is a solver definition (dict) or a name.  An image family may
    restrict its solvers with the suite key 'solvers'; a solver definition may restrict its families with the key
    'families' (e.g. Boehm-Wright needs the composite structure of cz and sp)."""
    name = solver["name"] if isinstance(solver, dict) else solver
    fams = solver.get("families") if isinstance(solver, dict) else None
    if fams is not None and case["family"] not in fams:
        return False
    return case.get("solvers") is None or name in case["solvers"]
