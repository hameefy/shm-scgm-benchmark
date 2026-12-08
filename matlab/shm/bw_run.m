function R = bw_run(problem, x0, options)
%BW_RUN  Variable smoothing of Boehm and Wright (JOTA 188, 2021), Algorithm 1 (port of solvers.py, _run_bw):
%   x_{k+1} = x_k - grad F_{lam_k}(x_k) / L_k,  F_lam = h + g_lam(A .) (Moreau envelope of the outer g),
%   gradient (20), L_k = L_h + ||A||^2/lam_k (22), lam_k = (2 rho)^-1 k^(-1/3), rho = 1/(eps_mu k_star^(1/3)).
%   Common test on (x_{k+1}, mu_k), mu_k = 2 lam_k, with grad f~ of the common smoothing, evaluated (and counted)
%   only when mu_k <= eps_mu.  One evaluation of grad F_lam counts as one gradient evaluation; no f~ is used.
%   One iteration is bw_pass.
o = merge_opts(solver_defaults('bw'), options);
orc = Oracle(problem, o.max_nf, o.max_ng);
t0 = tic; c0 = cputime;
L = new_log();
if isempty(o.k_star), k_star = o.maxit; else, k_star = o.k_star; end
c = problem.bw_constants();
scale = 1.0;
if o.mu_match                                     % R4, M4: mu_k = 2 beta phi'(0+) lam_k (cz only)
    if ~isfield(c, 'mu_scale') || ~(isfinite(c.mu_scale) && c.mu_scale > 0)
        error('shm:option', 'Boehm-Wright: mu_match needs a positive mu_scale of the problem (cz only)');
    end
    scale = c.mu_scale;
end
[lam1, rho] = bw_schedule(o.eps_mu, k_star, scale);
if rho < c.rho_true
    error('shm:option', 'Boehm-Wright: chosen rho %.3g below the weak-convexity modulus %.3g', rho, c.rho_true);
end
B = struct('lam1', lam1, 'k_star', k_star, 'c', c, 'scale', scale);
S = struct('x', x0(:), 'k', 0, 'mu', 2.0 * scale * lam1, 'g_test', [], 'status', 'max_iterations', 'msg', '', ...
    'L', L);
done = false;
while S.k < o.maxit && ~done
    [S, done] = bw_pass(S, orc, o, problem, B);
end
if o.mu_match                                     % default runs: diagnostics unchanged
    S.L.diag = diag_json('rho', rho, 'lam1', lam1, 'k_star', k_star, 'L_h', c.L_h, 'normA2', c.normA2, ...
        'rho_true', c.rho_true, 'mu_scale', scale);
else
    S.L.diag = diag_json('rho', rho, 'lam1', lam1, 'k_star', k_star, 'L_h', c.L_h, 'normA2', c.normA2, ...
        'rho_true', c.rho_true);
end
R = solver_result(problem, orc, S.x, S.mu, S.k, S.status, S.msg, S.L, t0, c0, S.g_test);
end
