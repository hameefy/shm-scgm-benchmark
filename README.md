# SHM-SCGM benchmark

Code and results for the paper *A smoothing spectral restart conjugate gradient method for nonsmooth nonconvex
minimisation* (the full reference will be added on publication).

Repository: https://github.com/hameefy/shm-scgm-benchmark

The repository contains

* `matlab/`: the benchmark implementation that produced every number, table and figure of Section 8 and of the
  supplementary material (SHM-SCGM, smoothing steepest descent, the literature methods and their modifications, the
  test problems, the driver, the analysis and the diagnostics of supplement Sections S3 and S6);
* `code/`: the Python reference implementation of the same solvers and problems. It defines the test cases and
  writes the problem data and settings that the MATLAB benchmark reads, and the reference values ("fixtures") against
  which the MATLAB implementation is checked;
* `results/`: the result files of the runs reported in the paper (`results/matlab/`) and the rows of two earlier runs of the
  Python implementation on the two excluded lv19 problems (`results/python_archive/`).

Archived version (1.0.0): https://doi.org/10.5281/zenodo.24674573 (Zenodo).

## Results reported in the paper

| folder | content | paper |
|---|---|---|
| `results/matlab/final4/` | main benchmark: 108 cases, 28 solvers, 2349 (case, solver) pairs | Section 8, Tables 2-3, Figures 1-3; supplement S1, S2, S3.1, S4, S6, S8, S9 |
| `results/matlab/sens/` | sensitivity grid of SHM-FR-W over (gamma, eta, mu0) | Section 8.4; supplement S7 |
| `results/matlab/diag_ls/` | exact-arithmetic replay of weak Wolfe line-search failures on lv06 and lv19 | supplement S3.4 |
| `results/matlab/diag_sp/` | plain and accurate decrease test on one sp case; 50-digit accuracy check | supplement S3.2-S3.3 |
| `results/matlab/bwsens/` | BW-VS with other values of its parameter and, on cz, with a matched tested level: 393 runs, including a control run with the settings of BW-VS in `final4` | Section 8.4; supplement S10 |
| `results/python_archive/` | lv19 problems 13 and 14 (excluded, f unbounded below) in two earlier runs of the Python implementation: `final` (iteration limit 1000) and `final3` (settings of Section 8); only the 30 rows of these two problems of each run, with its protocol | supplement S11 |

Each benchmark folder holds `raw_runs.csv` (one row per pair), `protocol.txt` (settings, software, hardware, the
resolutions of ambiguities in the source papers), `config_snapshot.json`, `tables/` and `profiles/`.
The tables of the paper are generated from these files by

```
cd code
python tools/make_sec8_tables_final4.py ../results/matlab/final4 ../results/matlab/sens <output folder>
python tools/ref_robustness_final4.py ../results/matlab/final4 <output folder>
python tools/make_bwsens_table.py ../results/matlab/final4 ../results/matlab/bwsens <output folder>
python tools/make_lvexcl_table.py <output folder> "run 1=../results/python_archive/final" "run 2=../results/python_archive/final3"
```

The main runs used MATLAB R2025b on 64-bit Windows, an Intel Core Ultra 9 275HX (24 cores) and 64 GB of memory,
with 22 worker processes of one computational thread each. The diagnostics in `diag_ls` and `diag_sp` and the runs in
`bwsens` used MATLAB R2026b; the control run in `bwsens` reproduces BW-VS of `final4`. Runs that end near the rounding level can depend on the MATLAB release (supplement S3.3).

## Requirements

* MATLAB (R2025b was used for the reported runs). Parallel Computing Toolbox is optional (parallel workers); the
  50-digit check of `diag_sp_accurate_test` needs the Symbolic Math Toolbox.
* Python 3.11 with NumPy, SciPy, pandas, matplotlib, Pillow and mpmath (tested with Python 3.11.9, NumPy 2.4.6,
  SciPy 1.17.0, pandas 3.0.0, matplotlib 3.10.8, Pillow 12.1.0, mpmath 1.3.0). Python is needed to regenerate the
  problem data and the fixtures and to produce the tables of the paper; the MATLAB benchmark itself does not call
  Python.

## Data that are not in the repository

**Test images.** The cz and sp families use the grey-level images cameraman, boat, hill and man, which are
standard test images in image processing; they are not distributed here because of their licences. Put them into
`code/data/images/` under the names given in `code/data/images/README.md`. The Shepp-Logan phantom is generated in
the code.

**Problem instances** (`matlab/data/instances/`, one `.mat` file per image case). With the images in place:

```
cd code
python tools/export_for_matlab.py ../matlab/data full sens
```

This writes the observed data, starting points and blur factors of every image case, and the settings
`config_<preset>.json` and `cases_<preset>.json` (these two are also in the repository). Noise is generated with
fixed seeds listed in the case identifiers, so the instances are the same on every machine with the same NumPy.

**Fixtures for the MATLAB checks** (`matlab/tests/fixtures/`):

```
cd code
python tools/make_matlab_fixtures.py ../matlab/tests/fixtures
python tools/make_matlab_fixtures_images.py ../matlab/tests/fixtures
python tools/make_matlab_fixtures_lv.py ../matlab/tests/fixtures lv06 lv19
python tools/export_for_matlab.py ../matlab/tests/fixtures/smoke smoke
```

These are small computations on test data; no benchmark case is run.

## Running the benchmark (MATLAB)

```
cd matlab
shm_setup                                   % path and one computational thread; once per session
cd tests, run_all_checks, cd ..             % checks against the Python fixtures
run_benchmarks('smoke', fullfile('..', 'runs', 'smoke'))                          % 7 tiny cases
run_benchmarks('full',  fullfile('..', 'runs', 'final'), 'Workers', 22)           % the main benchmark
run_benchmarks('sens',  fullfile('..', 'runs', 'sens'),  'Workers', 22)           % the sensitivity grid
```

* **Resume.** Each finished pair is appended to `raw_runs.csv` at once; the same command again skips every pair that
  is already there. **To start afresh, move or delete the output folder first.**
* Options: `'Solvers', {...}`, `'Exclude', {...}`, `'Families', {'lv06', 'lv19', 'cz', 'sp'}`, `'Workers', N`,
  `'Analyse', false`. The analysis (tables and profiles) runs at the end of each invocation, or separately with
  `analyse_all(out_dir, preset, data_dir)`.
* The success criterion on lv06 and lv19 uses the best final value of 15 fixed solvers; for the `sens` preset it is
  read from the `final4` folder (see `protocol.txt`).
* The image families dominate the cost of the main benchmark.
* Wall times depend on the machine and on the number of workers; the paper uses them only as indicative figures.

Diagnostics of the supplementary material:

```
diag_ls_failure(fullfile('..', 'runs', 'diag_ls'), case_ids)   % S3.4; case_ids: the failed lv06/lv19 cases (help diag_ls_failure)
diag_sp_accurate_test(fullfile('..', 'runs', 'diag_sp'))                     % S3.2-S3.3
rerun_pair('full', 'sp|SP-hill-256-d0.5-abs-l1-s1', 'SHM-FR-W')               % one pair, counts printed
```

## Python reference implementation

```
cd code
python run_self_checks.py                                   # software tests
python main_run_benchmarks.py --preset smoke --out ../runs/py_smoke
python main_run_benchmarks.py --preset full --out x --list  # list the cases, run nothing
```

Pin the BLAS threads before a Python run (cmd: `set OMP_NUM_THREADS=1`, `set MKL_NUM_THREADS=1`,
`set OPENBLAS_NUM_THREADS=1`), otherwise the rounding of dense products depends on the number of threads.
The reported results were computed with the MATLAB implementation, not with the Python one.

## Solvers, parameters and sources

All settings are in `code/config.py` and are exported to `matlab/data/config_<preset>.json`; `protocol.txt` of each
run lists the solver definitions with their sources. In short:

| solvers | method | parameters (source) |
|---|---|---|
| SHM-{FR,HS,DY,PRP}-{W,A,As} | SHM-SCGM (Algorithm 1 of the paper); W weak Wolfe, A Armijo from the trial step 1, As Armijo from an interpolated first trial step | rho = 50, nu = 0.05, r = 0.4, delta_W = 1e-4, sigma = 0.1 (HM-SCGM); delta_A = 1e-4, tau = 0.5, mu0 = 1, eta = 0.5, gamma = 1 (ours) |
| SHM-FR-W-noalign, SHM-FR-W-sdrestart | ablations of the direction | as SHM-FR-W |
| SHM-FR-W-g2, SHM-FR-W-g100 | SHM-FR-W with gamma = 2 and gamma = 100 | as SHM-FR-W |
| SD-{W,A,As} | smoothing steepest descent, same smoothing, rule for mu, line searches and stopping test | as SHM-SCGM |
| CZ-SCG-{W,A} | Chen and Zhou (2010), Algorithm 2.2, as printed | their parameters; exponent of the safeguard (left open in the source): 1 |
| ESA-WC | Wang and Chen (2022), extrapolated smoothing method (ESA) | their Section 4.1.1; s0 = 1 (not stated in the source) |
| BW-VS | Boehm and Wright (2021), Algorithm 1 (variable smoothing); cz and sp only | weak-convexity parameter 464.2 (ours: chosen so that the level 2 lam_k reaches 1e-4 at k = 10 000) |
| CZ-SCG-A-sdfb, CZ-SCG-A-same, CZ-SCG-W-m, CZ-SCG-A-m, ESA-WC-m | our modifications of the literature methods (sufficient-descent fallback; same-level difference vector; continuation of SHM-SCGM) | as the method modified |

Every solver is stopped by the same certified test: mu <= 1e-4 and ||grad f~(z, mu)|| <= 1e-4 (Chen 2012,
Example 4), within 20 000 iterations and 50 000 evaluations of f~ and of grad f~ each.

### Symbols of the paper and names in the code

| paper | code | meaning |
|---|---|---|
| rho, nu, r | `rho`, `nu`, `r` | parameters of the HM-SCGM direction |
| delta_W, sigma | `delta_w`, `sigma` | weak Wolfe constants |
| delta_A, tau, s_k | `delta_a`, `tau`, `a0_armijo` | Armijo constants; rule for the first trial step |
| mu_0, eta, gamma | `mu0`, `eta`, `gamma` | initial smoothing level, reduction factor, threshold factor |
| eps_mu, eps_g | `eps_mu`, `eps_g` | tolerances of the certified stopping test |
| lambda (cz weight), chi | `beta`, `alpha` | regularisation weight and potential parameter of the cz family |
| lambda (sp weight) | `lam` | regularisation weight of the sp family |
| varsigma | `rr` | exponent of the Chen-Zhou safeguard eps0 \|\|g\|\|^varsigma |
| vartheta_k | `lam_k` (`lam1` = vartheta_1) | Moreau-envelope parameter of BW-VS |
| varpi | `rho` in `bw_schedule` / `bw_run` (from `k_star`) | weak-convexity parameter of BW-VS |

## Test problems

* `lv06`, `lv19`: the nonsmooth test problems of Luksan and Vlcek (Technical Report V-798, Institute of Computer
  Science, Prague, 2000), 24 and 21 problems; the problems not run and the reasons are listed in `protocol.txt`.
  The problem routines are machine translations of the authors' Fortran sources `test06.for` and `test19.for`
  (original authors: L. Luksan and J. Vlcek, Institute of Computer Science, Prague). Neither the Fortran sources nor
  their translations are distributed with this repository. Obtain `test06.for` and `test19.for` from their authors and
  regenerate the translations with the tools included here (from `code/`):

  ```
  python tools/fortran2py.py <path>/test06.for shmbench/problems/lv_gen06.py TIUD06 TAFU06 TAGU06
  python tools/fortran2py.py <path>/test19.for shmbench/problems/lv_gen19.py TIUD19 TFFU19
  python tools/py2matlab_lv.py shmbench/problems/lv_gen06.py ../matlab/problems/lvgen
  python tools/py2matlab_lv.py shmbench/problems/lv_gen19.py ../matlab/problems/lvgen
  ```

  The lv06 and lv19 runs, the self-checks that use them (`code/run_self_checks.py`,
  `matlab/tests/check_lv06_against_python.m`, `check_lv19_against_python.m`) and the lv fixtures need these generated
  files. The cz and sp problems do not. The published results of all four families are in `results/`.
* `cz`: image deblurring problems of Chen and Zhou (2010), 47 cases, 128 x 128.
* `sp`: l1 salt-and-pepper denoising, 16 cases, 256 x 256.

## Licence

Code: MIT licence (see `LICENSE`). The Luksan-Vlcek problem routines are not part of this repository and are not
covered by this licence (see Test problems).

## How to cite

See `CITATION.cff`. The reference of the paper will be added on publication.
