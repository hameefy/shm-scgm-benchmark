# Python reference implementation

See the README in the repository root for what this folder is used for and for the commands.

```
code/
  main_run_benchmarks.py   driver of the Python implementation: protocol, controller, analysis
  config.py                all settings: suites, protocol, solvers with their sources, analysis options
  run_self_checks.py       software tests on tiny problems
  smoothing_checks.py      numerical checks of the smoothing functions (approximation, monotonicity, gradient, consistency)
  shmbench/
    solvers.py             SHM-SCGM, smoothing steepest descent, CZ-SCG, ESA, BW-VS and the modifications
    linesearch.py          weak Wolfe (doubling and bisection) and Armijo backtracking
    oracle.py              counting oracle with budgets; accurate decrease test on sp
    smoothing.py           Huber function, plus-function smoothing, smoothed maximum
    suite.py controller.py analysis.py protocol.py
    problems/              images.py (cz, sp), lv.py (Luksan-Vlcek), lv_gen06.py / lv_gen19.py (generated, not distributed; see the main README), fruntime.py
  tools/
    export_for_matlab.py   problem data and settings for the MATLAB benchmark
    make_matlab_fixtures*.py   reference values for the MATLAB checks
    matlab_toy.py          small composite test problems used by the fixtures
    py2matlab_lv.py        conversion of lv_gen06.py / lv_gen19.py into MATLAB (matlab/problems/lvgen)
    make_sec8_tables_final4.py   tables of Section 8 and of the supplement from the result files
  data/images/             test images (not distributed; see data/images/README.md)
```
