function P = cz_problem(S)
%CZ_PROBLEM  Image deblurring model of Chen and Zhou (2010) (port of images.py, CZProblem):
%   f(x) = ||B - A X||^2 + beta sum_i phi((D X)_i),  A X = A1 X A1' (Gaussian blur, reflective boundary),
%   f~ with phi_mu = phi + phi'(0+) (s_mu - |.|) (Section 7.1).
%   S: instance data exported by tools/export_for_matlab.py (X0, B, A1, D, phi, beta, alpha, p, name); the data
%   are not regenerated in MATLAB, so both implementations solve the same instance.
H = image_helpers();
n = size(S.X0, 1);
A1 = S.A1; A1t = A1.';
B = S.B;
D = diff_op(strtrim(S.D), n);
pot = potential(strtrim(S.phi), S.alpha, S.p);
beta = S.beta;
toX = @(x) H.toX(x, n);
A = @(X) A1 * X * A1t;
At = @(Y) A1t * Y * A1;
P = struct('family', 'cz', 'name', strtrim(S.name), 'n', n * n, 'side', n);
P.f = @(x) cz_value(toX(x), A, B, beta, D, H, pot.phi);
P.ft = @(x, mu) cz_value(toX(x), A, B, beta, D, H, @(t) pot.phi_mu(t, mu));
P.gt = @(x, mu) cz_grad(toX(x), A, At, B, beta, D, H, @(t) pot.dphi_mu(t, mu));
% Boehm-Wright structure: h(x) = ||B - A x||^2, g(D x) = beta sum phi((D x)_i)
s1 = H.lmax_gram(A1);                                     % ||A1||^2, ||A|| = ||A1||^2 (A = A1 (x) A1)
C = struct('L_h', 2.0 * s1 * s1, 'normA2', H.diff_norm2(D.kind, n), 'rho_true', beta * pot.M, ...
    'mu_scale', beta * pot.d0);                           % Huber width of env(beta phi): mu = 2 beta phi'(0+) lam (M4)
P.bw_constants = @() C;
P.bw_grad = @(x, lam) cz_bw_grad(toX(x), A, At, B, beta, D, H, pot, lam);
X0 = S.X0;
P.psnr = @(x) -10.0 * log10(mean((toX(x) - X0) .^ 2, 'all') + 1e-300);
end

function v = cz_value(X, A, B, beta, D, H, phifun)
r = B - A(X);
v = sum(r .* r, 'all') + beta * H.sum_parts(phifun, D.apply(X));
end

function g = cz_grad(X, A, At, B, beta, D, H, dphifun)
G = 2.0 * At(A(X) - B);
parts = D.apply(X);
for i = 1:numel(parts), parts{i} = dphifun(parts{i}); end
G = G + beta * D.adjoint(parts);
g = H.tox(G);
end

function g = cz_bw_grad(X, A, At, B, beta, D, H, pot, lam)
G = 2.0 * At(A(X) - B);
parts = D.apply(X);
for i = 1:numel(parts), parts{i} = (parts{i} - pot.prox(parts{i}, lam * beta)) / lam; end
G = G + D.adjoint(parts);
g = H.tox(G);
end
