function L = new_log()
%NEW_LOG  Run log shared by all solvers (port of _new_log).
L = struct('steepest', 0, 'spectral', 0, 'restart', 0, 'fallback', 0, 'ls_trials', 0, 'thr_reductions', 0, ...
    'safeguard_reductions', 0, 'history', zeros(0, 4), 'exit', '', 'min_cos', NaN, 'a0_clipped', 0, 'diag', '');
end
