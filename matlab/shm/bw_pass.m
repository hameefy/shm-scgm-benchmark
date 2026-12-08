function [S, done, dec] = bw_pass(S, orc, o, problem, B)
%BW_PASS  One iteration of the variable smoothing method of Boehm and Wright, Algorithm 1 (port of one pass of
%the while loop of solvers.py, _run_bw); called by bw_run while S.k < maxit and once per recorded state by the
%lockstep replay test.
%   S  state: x, k, mu, g_test, status, msg, L;   B  schedule and constants: lam1, k_star, c (bw_constants)
%   dec  decisions of the pass (outcome 'keep', 'event' or an error status; mu); diagnostics only
dec = struct('outcome', '', 'mu', NaN);
done = false;
try
    kk = S.k + 1;
    lam = B.lam1 * kk ^ (-1.0 / 3.0);
    if isfield(B, 'scale'), sc = B.scale; else, sc = 1.0; end           % R4, M4 (mu_match); 1 = main benchmark
    if kk ~= B.k_star, S.mu = 2.0 * sc * lam; else, S.mu = o.eps_mu; end % exact at k_star
    dec.mu = S.mu;
    if orc.ng >= orc.max_ng
        error('shm:budget', 'gradient evaluations');
    end
    orc.ng = orc.ng + 1;
    G = problem.bw_grad(S.x, lam);
    if ~all(isfinite(G))
        error('shm:nonfinite', 'non-finite gradient');
    end
    S.x = S.x - G / (B.c.L_h + B.c.normA2 / lam);                          % step 1/L_k, (22)-(23)
    S.k = kk;
    S.L.steepest = S.L.steepest + 1;
    dec.outcome = 'keep';
    if S.mu <= o.eps_mu
        S.g_test = orc.gt(S.x, S.mu);
        if S.mu <= o.eps_mu && sqrt(S.g_test' * S.g_test) <= o.eps_g
            S.status = 'success'; S.L.exit = 'event';
            dec.outcome = 'event'; done = true;
        end
    end
catch ME
    [S.status, S.msg] = map_error(ME);
    dec.outcome = S.status; done = true;
end
end
