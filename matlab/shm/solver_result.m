function R = solver_result(problem, orc, x, mu, k, status, msg, L, t0, c0, g)
%SOLVER_RESULT  Result fields identical for all solvers and to the Python implementation (port of _result).
wall = toc(t0); cpu = cputime - c0;
try
    ftrue = problem.f(x);
catch
    ftrue = NaN;                          % the true objective is only used for reporting
end
if isempty(g)
    gn = NaN;
else
    gn = sqrt(g' * g);
end
R = struct('x', x, 'status', status, 'success', strcmp(status, 'success'), 'exit', L.exit, 'message', msg, ...
    'iterations', k, 'nf', orc.nf, 'ng', orc.ng, 'invalid_f', orc.invalid_f, 'ls_trials', L.ls_trials, ...
    'restarts', L.restart, 'spectral', L.spectral, 'thr_reductions', L.thr_reductions, ...
    'safeguard_reductions', L.safeguard_reductions, 'mu_final', mu, 'gnorm_final', gn, 'f_final', ftrue, ...
    'time_wall', wall, 'time_cpu', cpu, 'history', L.history, 'descent_fallbacks', L.fallback, ...
    'min_cos', L.min_cos, 'a0_clipped', L.a0_clipped, 'diag', L.diag);
end
