function [S, done, dec] = esa_pass(S, orc, o)
%ESA_PASS  One pass of the main loop of ESA (port of one pass of the while loop of solvers.py, _run_esa); called by
%esa_run in a loop and once per recorded state by the lockstep replay test.
%   S    state: u, u_prev, mu, mu_prev, theta, fu_prev_level, g_u, g_out, k, status, msg, L
%   dec  decisions of the pass (outcome, extrap = 1 if the extrapolated point is accepted, 0 if rejected, -1 if
%        not reached; nt, a, gh, diff_last, rhs_last); diagnostics only
%An error ends the run with the status of map_error; partial updates are kept as in the Python loop.
dec = struct('outcome', '', 'extrap', -1, 'nt', -1, 'a', NaN, 'gh', NaN, 'diff_last', NaN, 'rhs_last', NaN);
done = false;
try
    if sqrt(S.g_u' * S.g_u) <= o.eps_g && S.mu <= o.eps_mu
        S.status = 'success'; S.L.exit = 'current'; S.g_out = S.g_u;
        dec.outcome = 'current'; done = true;
        return
    end
    if S.k >= o.maxit
        S.status = 'max_iterations'; dec.outcome = 'max_iterations'; done = true;
        return
    end
    u = S.u;
    theta_n = 0.5 * (1.0 + sqrt(1.0 + 4.0 * S.theta * S.theta));             % Step 1.1
    w = u + ((S.theta - 1.0) / theta_n) * (u - S.u_prev);                     % Step 1.2
    if isequal(w, u)
        v = u; fv_prev_level = S.fu_prev_level; v_is_u = true;
    else
        [fw, dw] = orc.ft_trial(u, w, S.mu_prev);
        if ~isempty(dw), better = dw <= 0.0; else, better = fw <= S.fu_prev_level; end
        if better
            v = w; fv_prev_level = fw; v_is_u = false;                        % Step 1.3
        else
            v = u; fv_prev_level = S.fu_prev_level; v_is_u = true;
        end
    end
    dec.extrap = double(~v_is_u);
    if v_is_u
        if S.k > 0, S.L.restart = S.L.restart + 1; end
        gv = S.g_u;
        if S.mu == S.mu_prev, fv = S.fu_prev_level; else, fv = orc.ft(u, S.mu); end
    else
        S.L.spectral = S.L.spectral + 1;
        gv = orc.gt(v, S.mu);
        if S.mu == S.mu_prev, fv = fv_prev_level; else, fv = orc.ft(v, S.mu); end
    end
    gv2 = gv' * gv;
    lsinfo = struct();
    if gv2 == 0.0
        a = 0.0; ok = true; fn = fv; nt = 0;
    else
        [a, ok, ~, fn, nt, lsinfo] = armijo(orc, v, -gv, S.mu, fv, -gv2, o.delta_a, o.tau, o.ls_trials_armijo, o.s0);
    end
    S.L.ls_trials = S.L.ls_trials + nt;
    dec.nt = nt;
    if isfield(lsinfo, 'diff_last'), dec.diff_last = lsinfo.diff_last; dec.rhs_last = lsinfo.rhs_last; end
    if ~ok
        S.status = 'line_search_failure'; S.msg = sprintf('trial limit reached at iteration %d', S.k);
        S.g_out = S.g_u;
        gvn = sqrt(gv2);
        S.L.diag = diag_json('k', S.k, 'mu', S.mu, 'f', fv, 'gTd', -gv2, 'gnorm', gvn, 'dnorm', gvn, 'cos', 1.0, ...
            'branch', 'steepest', 'trials', nt, lsinfo);
        dec.outcome = 'line_search_failure'; done = true;
        return
    end
    dec.a = a;
    un = v - a * gv;
    if a == 0.0, ghat = gv; else, ghat = orc.gt(un, S.mu); end
    S.k = S.k + 1;
    gh = sqrt(ghat' * ghat);
    dec.gh = gh;
    S.mu_prev = S.mu;
    if gh < o.gamma * S.mu                                                    % Step 1.5
        if S.mu <= o.eps_mu && gh <= o.eps_g
            S.u_prev = S.u; S.u = un; S.g_out = ghat;
            S.status = 'success'; S.L.exit = 'event';
            dec.outcome = 'event'; done = true;
            return
        end
        dec.outcome = 'reduce';
        S.L.thr_reductions = S.L.thr_reductions + 1;
        S.mu = o.eta * S.mu;
        S.g_u = orc.gt(un, S.mu);
    else
        dec.outcome = 'keep';
        S.g_u = ghat;
    end
    S.u_prev = S.u; S.u = un; S.theta = theta_n;
    S.fu_prev_level = fn;
    S.g_out = S.g_u;
    if S.k > 0 && isequal(S.u, S.u_prev) && a ~= 0.0
        S.status = 'stalled'; S.msg = 'u_{k+1} = u_k in floating point';
        dec.outcome = 'stalled'; done = true;
    end
catch ME
    [S.status, S.msg] = map_error(ME);
    dec.outcome = S.status; done = true;
end
end
