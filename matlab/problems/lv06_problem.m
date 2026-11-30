function [P, x0] = lv06_problem(nx)
%LV06_PROBLEM  Luksan-Vlcek unconstrained minimax problem nx of test06.for (port of lv.LV06):
%   f(x) = max_i F_i(x)  (max_i |F_i(x)| when IEXT = 0, written as the maximum of +-F_i),
%   f~ = recursive plus-function smoothing of the maximum (Proposition 7.2), gradient from the partial gradients.
%   The routines TIUD06, TAFU06, TAGU06 are generated (problems/lvgen) from the transpiled Fortran source.
[N, NA, X, ~, ~, ~, IEXT, IERR, Y] = TIUD06(60, 200, zeros(64, 1), 0.0, 0.0, nx, 0, 0, zeros(3000, 1));
if IERR
    error('shm:problem', 'TIUD06 failed for problem %d', nx);
end
x0 = X(1:N);
P = struct('family', 'lv06', 'name', sprintf('LV06-%02d', nx), 'n', N, 'na', NA, 'iext', IEXT, 'nx', nx);
C = PartialsCache();
P.partials = @(x) lv06_partials(x, N, NA, IEXT, nx, Y, C);
P.f = @(x) lv06_f(x, N, NA, IEXT, nx, Y, C);
P.ft = @(x, mu) smooth_max(lv06_F(x, N, NA, IEXT, nx, Y, C), [], mu, false);
P.gt = @(x, mu) lv06_gt(x, N, NA, IEXT, nx, Y, C, mu);
end

function [F, J] = lv06_partials(x, N, NA, IEXT, nx, Y, C)
if isequal(C.x, x) && ~isempty(C.F)
    F = C.F; J = C.J;
    return
end
F = zeros(NA, 1);
J = zeros(NA, N);
for k = 1:NA
    [~, ~, ~, FA] = TAFU06(N, k, x, 0.0, nx, Y);
    F(k) = FA;
    [~, ~, ~, Gk] = TAGU06(N, k, x, zeros(N + 1, 1), nx, Y);
    J(k, :) = Gk(1:N).';
end
if IEXT == 0                                   % maximum of absolute values = maximum of +-F_i
    F = [F; -F];
    J = [J; -J];
end
C.x = x; C.F = F; C.J = J;
end

function F = lv06_F(x, N, NA, IEXT, nx, Y, C)
[F, ~] = lv06_partials(x, N, NA, IEXT, nx, Y, C);
end

function v = lv06_f(x, N, NA, IEXT, nx, Y, C)
F = lv06_F(x, N, NA, IEXT, nx, Y, C);
if any(isnan(F)), v = NaN; else, v = max(F); end    % numpy max propagates NaN
end

function g = lv06_gt(x, N, NA, IEXT, nx, Y, C, mu)
[F, J] = lv06_partials(x, N, NA, IEXT, nx, Y, C);
[~, g] = smooth_max(F, J, mu, true);
end
