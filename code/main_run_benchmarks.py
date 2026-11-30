"""Driver.  Examples (run from this folder):
    python main_run_benchmarks.py --preset smoke --out ../runs/py_smoke
    python main_run_benchmarks.py --preset smoke --out ../runs/py_smoke            # resumes
    python main_run_benchmarks.py --preset smoke --out ../runs/py_smoke --analyse-only
    python main_run_benchmarks.py --preset full --out ../runs/py_full --workers 1
Options: --solvers NAME ...  --families lv06 lv19 cz sp  --workers N (timings are less reliable with N > 1).
"""
import argparse
import datetime
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config                         # noqa: E402
from shmbench.controller import run_suite              # noqa: E402
from shmbench.protocol import write_protocol           # noqa: E402
from shmbench.analysis import analyse_all              # noqa: E402
from shmbench.suite import build_cases                 # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="smoke", choices=["smoke", "full", "sens"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--solvers", nargs="*")
    ap.add_argument("--exclude", nargs="*", help="solvers NOT to run now (they stay in the preset; run them later "
                                                  "with the same --out, the run resumes)")
    ap.add_argument("--families", nargs="*")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--list", action="store_true", help="list the cases and exit")
    ap.add_argument("--a0-rule", choices=["one", "scaled"],
                    help="first trial step of SHM-SCGM and SD (CZ and ESA keep their own); default from config.py")
    a = ap.parse_args()
    cfg = get_config(a.preset)
    if a.solvers:                                   # analysis and integrity check use the same solver list
        cfg["solvers"] = [sd for sd in cfg["solvers"] if sd["name"] in a.solvers]
    if a.a0_rule:
        for sd in cfg["solvers"]:
            if "a0_rule" in sd["opts"]:
                sd["opts"]["a0_rule"] = a.a0_rule
    if a.list:
        cases, skipped = build_cases(cfg)
        for c in cases:
            print(c["case_id"])
        for s in skipped:
            print("SKIPPED:", s)
        return
    if not a.analyse_only:
        skipped = build_cases(cfg)[1]
        if not os.path.exists(os.path.join(a.out, "protocol.txt")):
            write_protocol(a.out, cfg, skipped)
        with open(os.path.join(a.out, "protocol.txt"), "a", encoding="utf-8") as fh:      # one line per invocation
            fh.write("\nRUN %s: families=%s solvers=%s workers=%d a0_rule=%s\n" % (
                datetime.datetime.now().isoformat(timespec="seconds"), a.families or "all", a.solvers or "all",
                a.workers, a.a0_rule or "config") + ("EXCLUDED (run later): %s\n" % a.exclude if a.exclude else ""))
        names = [sd["name"] for sd in cfg["solvers"]]
        bad = sorted(set(a.exclude or ()) - set(names))
        if bad:
            raise SystemExit("unknown solver(s) in --exclude: %s" % bad)
        run = [n for n in names if n not in set(a.exclude or ())] if a.exclude else a.solvers
        with open(os.path.join(a.out, "protocol.txt"), "a", encoding="utf-8") as fh:     # definitions used NOW
            import json
            fh.write("  solver definitions of this invocation:\n")
            for sd in cfg["solvers"]:
                if run is None or sd["name"] in run:
                    fh.write("    %s: %s; %s\n" % (sd["name"], json.dumps(sd["opts"], sort_keys=True), sd["source"]))
        run_suite(cfg, a.out, run, a.families, a.workers)
    analyse_all(a.out, cfg)


if __name__ == "__main__":
    main()
