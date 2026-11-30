function R = shm_run(method, problem, x0, options)
%SHM_RUN  Algorithm 1 (SHM-SCGM, method 'SHM'), the smoothing CG method of Chen and Zhou (method 'CZ') and
%smoothing steepest descent (method 'SD'), with the common certified stopping test (port of solvers.py, _run).
%   Stopping test (manuscript (3.6)): (z, mu) certified if mu <= eps_mu and ||grad f~(z, mu)|| <= eps_g; applied
%   to the current pair at the start of every pass and to (x_{k+1}, mu_k) with the old-level gradient BEFORE a
%   threshold reduction.  The returned point, mu_final and gnorm_final are the certified pair.
%   One pass of the loop is shm_pass (also used by the lockstep replay test).
o = merge_opts(solver_defaults('run'), options);
orc = Oracle(problem, o.max_nf, o.max_ng);
t0 = tic; c0 = cputime;
if ~any(strcmp(o.a0_rule, {'one', 'scaled'})) || ~any(strcmp(o.a0_armijo, {'one', 'scaled', 'interp'}))
    error('shm:option', 'a0_rule');
end
S = shm_state(x0(:), o.mu0);
try
    S.f = orc.ft(S.x, S.mu);
    if ~isfinite(S.f)
        R = solver_result(problem, orc, S.x, S.mu, 0, 'invalid_initial_point', 'f~(x0) not finite', S.L, t0, c0, []);
        return
    end
    S.g = orc.gt(S.x, S.mu);
    S.start = true;
catch ME
    [S.status, S.msg] = map_error(ME);
    R = solver_result(problem, orc, S.x, S.mu, S.k, S.status, S.msg, S.L, t0, c0, S.g);
    return
end
done = false;
while ~done
    [S, done] = shm_pass(method, S, orc, o);
end
R = solver_result(problem, orc, S.x, S.mu, S.k, S.status, S.msg, S.L, t0, c0, S.g);
end
