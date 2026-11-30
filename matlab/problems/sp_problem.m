function P = sp_problem(S)
%SP_PROBLEM  l1 salt-and-pepper denoising (port of images.py, SPProblem):
%   f(x) = ||X - Y||_1 + lam sum_i phi((D1 X)_i),  data term smoothed by the Huber function s_mu,
%   phi_mu = phi + phi'(0+) (s_mu - |.|).  P.ft_diff(x, xs, mu) returns f~(xs, mu) (computed exactly as ft) and
%   the difference f~(xs, mu) - f~(x, mu) summed termwise without cancellation (accurate sufficient-decrease test).
%   S: instance data exported by tools/export_for_matlab.py (X0, Y, phi, lam, alpha, name).
H = image_helpers();
n = size(S.X0, 1);
Y = S.Y;
lam = S.lam;
D = diff_op('D1', n);
pot = potential(strtrim(S.phi), S.alpha, 0.5);
toX = @(x) H.toX(x, n);
P = struct('family', 'sp', 'name', strtrim(S.name), 'n', n * n, 'side', n);
P.f = @(x) sp_value(toX(x), Y, lam, D, H, @abs, pot.phi);
P.ft = @(x, mu) sp_value(toX(x), Y, lam, D, H, @(t) huber(t, mu), @(t) pot.phi_mu(t, mu));
P.gt = @(x, mu) sp_grad(toX(x), Y, lam, D, H, pot, mu);
cache = BaseCache();
P.ft_diff = @(x, xs, mu) sp_ft_diff(x, xs, mu, n, Y, lam, D, H, pot, cache);
% Boehm-Wright structure: h = 0, A = [I; D1], g(u, v) = sum |u_i - y_i| + lam sum phi(v_j)
C = struct('L_h', 0.0, 'normA2', 1.0 + H.diff_norm2('D1', n), 'rho_true', lam * pot.M);
P.bw_constants = @() C;
absp = potential('abs');
P.bw_grad = @(x, l) sp_bw_grad(toX(x), Y, lam, D, H, pot, absp, l);
X0 = S.X0;
P.psnr = @(x) -10.0 * log10(mean((toX(x) - X0) .^ 2, 'all') + 1e-300);
end

function v = sp_value(X, Y, lam, D, H, datafun, phifun)
v = datafun(X - Y);
v = sum(v, 'all') + lam * H.sum_parts(phifun, D.apply(X));
end

function g = sp_grad(X, Y, lam, D, H, pot, mu)
parts = D.apply(X);
for i = 1:numel(parts), parts{i} = pot.dphi_mu(parts{i}, mu); end
G = dhuber(X - Y, mu) + lam * D.adjoint(parts);
g = H.tox(G);
end

function [fs, dd] = sp_ft_diff(x, xs, mu, n, Y, lam, D, H, pot, c)
if ~(c.mu == mu && isequal(c.x, x))
    X = H.toX(x, n);
    c.x = x; c.mu = mu; c.R = X - Y; c.P = D.apply(X);
end
Xs = H.toX(xs, n);
U = Xs - H.toX(x, n);
Rn = Xs - Y;
Pn = D.apply(Xs);
fs = sum(huber(Rn, mu), 'all') + lam * H.sum_parts(@(t) pot.phi_mu(t, mu), Pn);
dd = sum(dhuber_diff(c.R, U, Rn, mu), 'all');
PU = D.apply(U);
s = 0.0;
for i = 1:numel(Pn)
    s = s + sum(dphi_mu_diff(pot, c.P{i}, PU{i}, Pn{i}, mu), 'all');
end
dd = dd + lam * s;
end

function g = sp_bw_grad(X, Y, lam, D, H, pot, absp, l)
R = X - Y;
G = (R - absp.prox(R, l)) / l;
parts = D.apply(X);
for i = 1:numel(parts), parts{i} = (parts{i} - pot.prox(parts{i}, l * lam)) / l; end
G = G + D.adjoint(parts);
g = H.tox(G);
end
