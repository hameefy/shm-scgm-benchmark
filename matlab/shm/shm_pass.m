function [S, done, dec] = shm_pass(method, S, orc, o)
%SHM_PASS  One pass of the main loop of SHM-SCGM ('SHM'), the smoothing CG method of Chen and Zhou ('CZ') and
%smoothing steepest descent ('SD') (port of one pass of the while loop of solvers.py, _run).  shm_run calls it in
%a loop; the lockstep replay test (tests/check_replay_against_python.m) calls it once from a state recorded by
%the Python implementation.
%   S    state: x, mu, f, g, start, gprev, dprev, y, s_prev, a_prev, gd_prev, df_prev, k, status, msg, L (log)
%   orc  Oracle (handle; its counters carry the budget)
%   done true when the run ends in this pass (S.status says why)
%   dec  decisions taken in this pass (outcome, branch, a0, nt, a, gh, diff_last, rhs_last); diagnostics only
%An error raised inside the pass ends the run with the status of map_error; the state keeps the partial updates
%made before the error, exactly as the local variables of the Python loop do.
dec = struct('outcome', '', 'branch', '', 'a0', NaN, 'nt', -1, 'a', NaN, 'gh', NaN, 'diff_last', NaN, ...
    'rhs_last', NaN);
done = false;
try
    gn = sqrt(S.g' * S.g);
    if certified(S.mu, gn, o)                                      % line 3 of Algorithm 1
        S.status = 'success'; S.L.exit = 'current'; dec.outcome = 'current'; done = true;
        return
    end
    if gn == 0.0                                                   % safeguard reduction (g_k = 0 exactly)
        dec.outcome = 'safeguard';
        S.mu = S.mu * o.eta;
        S.L.safeguard_reductions = S.L.safeguard_reductions + 1;
        S.g = orc.gt(S.x, S.mu);
        S.f = orc.ft(S.x, S.mu);
        S.start = true;
        return
    end
    if S.k >= o.maxit
        S.status = 'max_iterations'; dec.outcome = 'max_iterations'; done = true;
        return
    end
    if o.record_history
        S.L.history(end + 1, :) = [S.k, S.f, gn, S.mu];
    end
    g = S.g;
    cinfo = struct();
    switch method
        case 'SHM'
            [d, br] = hm_direction(S.start, g, S.gprev, S.dprev, S.y, o.kind, o.rho, o.nu, o.r, o.align, o.restart);
        case 'CZ'
            if S.start
                d = -g; br = 'steepest';
            else
                [d, br, cinfo] = cz_direction(g, S.dprev, S.s_prev, S.y, o.eps0, o.rr);
            end
        case 'SD'
            d = -g; br = 'steepest';
        otherwise
            error('shm:option', 'unknown method %s', method);
    end
    gd0 = g' * d;
    if strcmp(method, 'CZ') && ~isempty(o.descent_c) && strcmp(br, 'spectral') && gd0 > -o.descent_c * gn * gn
        d = -g; br = 'fallback'; gd0 = -(g' * g);                  % CZ-SCG-A-sdfb
    end
    dec.branch = br;
    S.L.(br) = S.L.(br) + 1;
    if ~(gd0 < 0.0)                                                % cannot happen for SHM (Lemma 4.1)
        d = -g; gd0 = -(g' * g);
    end
    dn_ = sqrt(d' * d);
    if dn_ > 0
        cos_ = -gd0 / (gn * dn_);
    else
        cos_ = NaN;
    end
    if ~(S.L.min_cos <= cos_)                                      % NaN-safe running minimum
        S.L.min_cos = cos_;
    end
    a0 = 1.0;
    if strcmp(o.ls, 'wolfe'), rule = o.a0_rule; else, rule = o.a0_armijo; end
    if strcmp(rule, 'scaled') && ~isempty(S.a_prev)
        raw = S.a_prev * S.gd_prev / gd0;                          % Nocedal-Wright Sect. 3.5, scaled
        a0 = min(1.0, max(o.alpha_min, raw));
        if raw < o.alpha_min, S.L.a0_clipped = S.L.a0_clipped + 1; end
    elseif strcmp(rule, 'interp') && ~isempty(S.df_prev)
        raw = 1.01 * 2.0 * S.df_prev / gd0;                        % Nocedal-Wright Sect. 3.5, interpolation
        a0 = min(1.0, max(o.alpha_min, raw));
        if raw < o.alpha_min, S.L.a0_clipped = S.L.a0_clipped + 1; end
    end
    dec.a0 = a0;
    if strcmp(o.ls, 'wolfe')
        [a, ok, ghat, fn, nt, lsinfo] = weak_wolfe(orc, S.x, d, S.mu, S.f, gd0, o.delta_w, o.sigma, a0, o.ls_trials_wolfe);
    else
        [a, ok, ghat, fn, nt, lsinfo] = armijo(orc, S.x, d, S.mu, S.f, gd0, o.delta_a, o.tau, o.ls_trials_armijo, a0);
    end
    S.L.ls_trials = S.L.ls_trials + nt;
    dec.nt = nt;
    if isfield(lsinfo, 'diff_last'), dec.diff_last = lsinfo.diff_last; dec.rhs_last = lsinfo.rhs_last; end
    if ~ok                                                         % never accept an unverified step
        S.status = 'line_search_failure'; S.msg = sprintf('trial limit reached at iteration %d', S.k);
        S.L.diag = diag_json('k', S.k, 'mu', S.mu, 'f', S.f, 'gTd', gd0, 'gnorm', gn, 'dnorm', dn_, 'cos', cos_, ...
            'branch', br, 'trials', nt, lsinfo, cinfo);
        dec.outcome = 'line_search_failure'; done = true;
        return
    end
    dec.a = a;
    xn = S.x + a * d;
    if isequal(xn, S.x)
        S.status = 'stalled'; S.msg = 'x_{k+1} = x_k in floating point';
        dec.outcome = 'stalled'; done = true;
        return
    end
    if isempty(ghat)
        ghat = orc.gt(xn, S.mu);
    end
    S.a_prev = a; S.gd_prev = gd0;
    if isfield(lsinfo, 'diff_last'), S.df_prev = lsinfo.diff_last; else, S.df_prev = []; end
    yk = ghat - g;                                                 % same-mu difference (SHM and SD)
    S.s_prev = xn - S.x;
    S.k = S.k + 1;
    gh = sqrt(ghat' * ghat);
    dec.gh = gh;
    if gh >= o.gamma * S.mu
        gnew = ghat; munew = S.mu; fnew = fn;
        dec.outcome = 'keep';
    elseif certified(S.mu, gh, o)                                  % line 13: certified event
        S.x = xn; S.g = ghat;
        S.status = 'success'; S.L.exit = 'event';
        dec.outcome = 'event'; done = true;
        return
    else
        dec.outcome = 'reduce';
        S.L.thr_reductions = S.L.thr_reductions + 1;
        munew = o.eta * S.mu;
        gnew = orc.gt(xn, munew);
        fnew = orc.ft(xn, munew);
        if strcmp(method, 'CZ')
            if strcmp(o.cz_y, 'printed')
                yk = gnew - g;        % Algorithm 2.2: y_k with g_{k+1} at mu_{k+1}
            elseif ~strcmp(o.cz_y, 'same')
                error('shm:option', 'cz_y');
            end
        end
    end
    S.gprev = g; S.dprev = d; S.y = yk;
    S.x = xn; S.mu = munew; S.g = gnew; S.f = fnew;
    S.start = false;
catch ME
    [S.status, S.msg] = map_error(ME);
    dec.outcome = S.status; done = true;
end
end

function c = certified(mu, gn, o)
c = mu <= o.eps_mu && gn <= o.eps_g;
end
