function ok = check_lv19_against_python()
%CHECK_LV19_AGAINST_PYTHON  Cross-check of the lv19 problems (lv19_problem: generated TIUD19 and the
%forward-mode TFFU19) against the fixtures of the verified Python code (tools/make_matlab_fixtures_lv.py: forward-
%mode dual numbers of fruntime).  Criterion fixed in advance: relative difference <= 1e-12 for the starting point,
%f, f~ and grad f~ at mu in {1, 1e-2, 1e-4, 1e-6} (x0, a perturbed x0, iterates of a short run, the all-negative
%point of #22); a point where Python raised an arithmetic error must raise in MATLAB too.
root = shm_setup();
F = load(fullfile(root, 'tests', 'fixtures', 'lv19.mat'));
TOL = 1e-12;
q = {'x0', 'f', 'ft', 'gt', 'errors'};
W = struct();
for i = 1:numel(q), W.(q{i}) = struct('n', 0, 'worst', 0, 'above', 0, 'where', ''); end
for k = 1:double(F.ncases)
    pre = sprintf('c%d_', k);
    nx = double(F.([pre 'nx']));
    [P, x0] = lv19_problem(nx);
    name = P.name;
    W = upd(W, 'x0', relv(x0, F.([pre 'x0'])), name, TOL);
    PX = F.([pre 'PX']); FF = F.([pre 'F']);
    for j = 1:size(PX, 1)
        x = PX(j, :)';
        if isnan(FF(j))
            W = upd(W, 'errors', double(~raises(@() P.f(x))), sprintf('%s point %d', name, j), 0);
        else
            W = upd(W, 'f', rels(P.f(x), FF(j)), sprintf('%s point %d', name, j), TOL);
        end
    end
    X = F.([pre 'X']); MU = F.([pre 'MU']); LBL = cellstr(F.([pre 'LBL'])); OK = F.([pre 'OK']);
    for j = 1:size(X, 1)
        x = X(j, :)'; mu = MU(j);
        where = sprintf('%s mu=%g %s', name, mu, strtrim(LBL{j}));
        if ~OK(j)
            W = upd(W, 'errors', double(~raises(@() P.ft(x, mu))), where, 0);
            continue
        end
        W = upd(W, 'ft', rels(P.ft(x, mu), F.([pre 'FT'])(j)), where, TOL);
        W = upd(W, 'gt', relv(P.gt(x, mu), F.([pre 'GT'])(j, :)'), where, TOL);
    end
end
ok = true;
fprintf('lv19: %d problems (relative tolerance %.0e)\n', F.ncases, TOL);
for i = 1:numel(q)
    s = W.(q{i});
    fprintf('  %-7s %5d compared, max rel. diff %.2e, %4d above tolerance   (worst: %s)\n', q{i}, s.n, s.worst, ...
        s.above, s.where);
    ok = ok && s.above == 0;
end
end

function t = raises(fun)
try
    fun();
    t = false;
catch
    t = true;
end
end

function W = upd(W, name, r, where, tol)
s = W.(name);
s.n = s.n + 1;
if isnan(r), r = Inf; end
if r > s.worst, s.worst = r; s.where = where; end
if r > tol, s.above = s.above + 1; end
W.(name) = s;
end

function r = rels(a, b)
if b == 0, r = abs(a); else, r = abs(a - b) / abs(b); end
end

function r = relv(a, b)
nb = norm(b);
if nb == 0, r = norm(a); else, r = norm(a - b) / nb; end
end
