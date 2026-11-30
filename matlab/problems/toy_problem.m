function P = toy_problem(A, b, D, e, lam, phi)
%TOY_PROBLEM  Small composite test problem (port of tools/matlab_toy.py), used only for the cross-check:
%   f(x) = ||A x - b||^2 + lam sum_i phi(d_i' x - e_i),  f~ with phi_mu (Section 7.1).
pot = potential(phi, 1.0);
P = struct('family', 'toy', 'name', ['toy-' phi], 'n', size(A, 2));
P.f = @(x) toy_f(x, A, b, D, e, lam, pot.phi);
P.ft = @(x, mu) toy_f(x, A, b, D, e, lam, @(t) pot.phi_mu(t, mu));
P.gt = @(x, mu) (2.0 * A') * (A * x - b) + (lam * D') * pot.dphi_mu(D * x - e, mu);
P.bw_constants = @() struct('L_h', 2.0 * max(eig(A' * A)), 'normA2', max(eig(D' * D)), 'rho_true', lam * pot.M);
P.bw_grad = @(x, l) (2.0 * A') * (A * x - b) + D' * ((D * x - e - pot.prox(D * x - e, l * lam)) / l);
end

function v = toy_f(x, A, b, D, e, lam, phifun)
r = A * x - b;
v = r' * r + lam * sum(phifun(D * x - e));
end
