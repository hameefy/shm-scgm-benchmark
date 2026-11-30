"""Export everything the MATLAB implementation must NOT regenerate, so that both implementations solve the same
instances with the same parameters:
  <out>/config_<preset>.json   protocol, solver definitions (name, fn, opts, families, source), analysis options,
                               the resolutions of ambiguities of the Python protocol
  <out>/cases_<preset>.json    case list (case_id, family, spec, solvers) in the order of build_cases
  <out>/instances/<file>.mat   per image case: X0, observed data (B or Y), x0, blur factor A1 (cz)
  <out>/instances/lv19_Y.mat   per lv19 problem: the data array Y filled by the Fortran set-up routine (if any)
Usage (from code/):  python tools/export_for_matlab.py ../matlab/data [presets ...]
Nothing is computed that a run would compute; this only writes problem data and settings."""
import hashlib
import json
import os
import sys

import numpy as np
from scipy.io import savemat

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from config import get_config                      # noqa: E402
from shmbench.suite import build_cases, instantiate   # noqa: E402


def instance_file(case_id):
    return hashlib.sha1(case_id.encode()).hexdigest()[:16] + ".mat"


def export_instance(case, out_dir):
    spec = case["spec"]
    path = os.path.join(out_dir, "instances", instance_file(case["case_id"]))
    if spec["kind"] not in ("cz", "sp"):
        return None            # lv cases are built in MATLAB; no instance file
    if os.path.exists(path):
        return path
    p, x0 = instantiate(spec)
    data = dict(case_id=case["case_id"], family=case["family"], name=p.name, x0=np.asarray(x0, float).reshape(-1, 1))
    if spec["kind"] == "cz":
        data.update(X0=p.X0, B=p.B, A1=p.A1, D=spec["D"], phi=spec["phi"], beta=float(spec["beta"]),
                    alpha=float(spec["alpha"]), p=0.5)
    elif spec["kind"] == "sp":
        data.update(X0=p.X0, Y=p.Y, phi=spec["phi"], lam=float(spec["lam"]), alpha=1.0)
    else:
        return None
    savemat(path, data, do_compression=True)
    return path


def main(out_dir, presets):
    os.makedirs(os.path.join(out_dir, "instances"), exist_ok=True)
    for preset in presets:
        cfg = get_config(preset)
        cases = build_cases(cfg)[0]
        for c in cases:
            c["instance"] = instance_file(c["case_id"]) if c["family"] in ("cz", "sp") else ""
            export_instance(c, out_dir)
        from shmbench.protocol import RESOLUTIONS
        cfg = dict(cfg, resolutions=RESOLUTIONS)      # written into the MATLAB protocol.txt
        with open(os.path.join(out_dir, "config_%s.json" % preset), "w", encoding="utf-8") as fh:
            json.dump(cfg, fh, indent=1, default=str)
        with open(os.path.join(out_dir, "cases_%s.json" % preset), "w", encoding="utf-8") as fh:
            json.dump(cases, fh, indent=1, default=str)
        print("%s: %d cases, %d solvers" % (preset, len(cases), len(cfg["solvers"])))


if __name__ == "__main__":
    main(os.path.abspath(sys.argv[1]), sys.argv[2:] or ["smoke", "full", "sens"])
