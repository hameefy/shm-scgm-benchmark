function o = solver_defaults(which)
%SOLVER_DEFAULTS  Default options (port of COMMON, SHM_OPTS, CZ_OPTS, ESA_OPTS, BW_OPTS in solvers.py).
%   which: 'run' (SHM, CZ, SD), 'esa', 'bw'.  The benchmark always passes its options explicitly (config JSON
%   exported from Python); the defaults only fill options a definition does not set.
o = struct('mu0', 1.0, 'eta', 0.5, 'gamma', 1.0, 'eps_mu', 1e-4, 'eps_g', 1e-4, 'maxit', 1000, ...
    'max_nf', Inf, 'max_ng', Inf, 'ls', 'wolfe', 'delta_w', 1e-4, 'sigma', 0.1, 'delta_a', 1e-4, 'tau', 0.5, ...
    'ls_trials_wolfe', 150, 'ls_trials_armijo', 60, 'record_history', false, 'a0_rule', 'one', ...
    'alpha_min', 1e-10, 'a0_armijo', 'one');
switch which
    case 'run'
        o.kind = 'FR'; o.rho = 50.0; o.nu = 0.05; o.r = 0.4; o.align = true; o.restart = 'proj';
        o.eps0 = 1e-10; o.rr = 1.0; o.cz_y = 'printed'; o.descent_c = [];
    case 'esa'
        o.s0 = 1.0;
    case 'bw'
        o.k_star = []; o.mu_match = false;           % mu_match: mu_k = 2 beta phi'(0+) lam_k (cz; R4, M4)
    otherwise
        error('shm:option', 'unknown defaults %s', which);
end
end
