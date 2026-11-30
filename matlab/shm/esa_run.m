function R = esa_run(problem, x0, options)
%ESA_RUN  Extrapolated Smoothing Algorithm (ESA) of Wang and Chen (2022), Steps 0-1.5, applied to the common
%smoothing function f~ (port of solvers.py, _run_esa).  Symbols: eta_k -> mu, tau -> gamma, tau1 -> eta,
%rho -> tau (backtracking factor), delta -> delta_a, s0 -> s0.  Their stopping rule is replaced by the common
%certified test, applied to (u_{k+1}, eta_k) before the update of eta (Step 1.5).  'restarts' counts rejected
%extrapolations (v_{k+1} = u_k, Step 1.3).  One pass of the loop is esa_pass.
o = merge_opts(solver_defaults('esa'), options);
orc = Oracle(problem, o.max_nf, o.max_ng);
t0 = tic; c0 = cputime;
S = struct('u', x0(:), 'u_prev', x0(:), 'mu', o.mu0, 'mu_prev', o.mu0, 'theta', 1.0, 'fu_prev_level', [], ...
    'g_u', [], 'g_out', [], 'k', 0, 'status', 'max_iterations', 'msg', '', 'L', new_log());
try
    S.fu_prev_level = orc.ft(S.u, S.mu);
    if ~isfinite(S.fu_prev_level)
        R = solver_result(problem, orc, S.u, S.mu, 0, 'invalid_initial_point', 'f~(x0) not finite', S.L, t0, c0, []);
        return
    end
    S.g_u = orc.gt(S.u, S.mu);
    S.g_out = S.g_u;
catch ME
    [S.status, S.msg] = map_error(ME);
    R = solver_result(problem, orc, S.u, S.mu, S.k, S.status, S.msg, S.L, t0, c0, S.g_out);
    return
end
done = false;
while ~done
    [S, done] = esa_pass(S, orc, o);
end
R = solver_result(problem, orc, S.u, S.mu, S.k, S.status, S.msg, S.L, t0, c0, S.g_out);
end
