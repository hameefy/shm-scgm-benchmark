function [P, x0] = lv19_problem(nx)
%LV19_PROBLEM  Luksan-Vlcek general nonsmooth problem nx of test19.for (port of lv.LV19).
%   f: the routine TFFU19 on plain numbers.  f~ and grad f~: the same routine in forward mode (generated with
%   tools/py2matlab_lv.py --dual TFFU19), with the smoothing rules of fruntime: |.| -> Huber function, max ->
%   plus-function recursion (with the lv19 #22 form for a constant first argument), sqrt(u) -> sqrt(u + mu^2),
%   max(0, .) -> plus function.  Value and gradient come from one pass and are cached for the last (x, mu).
[N, X, ~, ~, ~, IERR, Y] = TIUD19(50, zeros(72, 1), 0.0, 0.0, nx, 0, zeros(3000, 1));
if IERR
    error('shm:problem', 'TIUD19 failed for problem %d', nx);
end
x0 = X(1:N);
P = struct('family', 'lv19', 'name', sprintf('LV19-%02d', nx), 'n', N, 'nx', nx);
C = PartialsCache();                         % here: x, F = [mu, f~, grad f~']
P.f = @(x) lv19_f(x, N, nx, Y);
P.ft = @(x, mu) lv19_dual(x, mu, N, nx, Y, C, 1);
P.gt = @(x, mu) lv19_dual(x, mu, N, nx, Y, C, 2);
end

function v = lv19_f(x, N, nx, Y)
[~, ~, v] = TFFU19(N, x(:), 0.0, nx, Y, 0.0);
v = real(v);
end

function out = lv19_dual(x, mu, N, nx, Y, C, what)
if ~(isequal(C.x, x) && ~isempty(C.F) && C.F(1) == mu)
    [~, ~, F] = TFFU19(N, [x(:), eye(N)], 0.0, nx, Y, mu);
    if isscalar(F), F = [F, zeros(1, N)]; end      % f~ does not depend on x
    C.x = x; C.F = [mu, F];
end
if what == 1
    out = C.F(2);
else
    out = C.F(3:end).';
end
end
