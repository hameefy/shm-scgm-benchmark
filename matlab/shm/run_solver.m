function R = run_solver(fn, problem, x0, opts)
%RUN_SOLVER  Dispatch by the solver function name used in the configuration (same names as in Python).
switch fn
    case 'shm_scgm'
        R = shm_run('SHM', problem, x0, opts);
    case 'cz_scg'
        R = shm_run('CZ', problem, x0, opts);
    case 'smoothing_sd'
        R = shm_run('SD', problem, x0, opts);
    case 'esa_wc'
        R = esa_run(problem, x0, opts);
    case 'bw_vs'
        R = bw_run(problem, x0, opts);
    otherwise
        error('shm:option', 'unknown solver function %s', fn);
end
end
