function ok = check_lv06_against_python()
%CHECK_LV06_AGAINST_PYTHON  Cross-check of the lv06 problems (lv06_problem, generated TIUD06/TAFU06/TAGU06)
%against the fixtures of the verified Python code (tools/make_matlab_fixtures_lv.py).  Criterion fixed in advance:
%relative difference <= 1e-12 for the starting point, the partial functions and their gradients, f, f~ and
%grad f~ at mu in {1, 1e-2, 1e-4, 1e-6}; a point where Python raised an arithmetic error must raise in MATLAB too.
%The gradient difference is measured against the scale of the pieces,
%||g_MATLAB - g_Python|| / max_i ||grad F_i|| (Python's partial gradients at the point), at 1e-12; the difference
%relative to ||g|| is reported as well (gt_rel_g, report only).
root = shm_setup();
F = load(fullfile(root, 'tests', 'fixtures', 'lv06.mat'));
TOL = 1e-12;
q = {'x0', 'partials_F', 'partials_J', 'f', 'ft', 'gt', 'gt_rel_g', 'errors'};
W = struct();
for i = 1:numel(q), W.(q{i}) = struct('n', 0, 'worst', 0, 'above', 0, 'where', ''); end
for k = 1:double(F.ncases)
    pre = sprintf('c%d_', k);
    nx = double(F.([pre 'nx']));
    [P, x0] = lv06_problem(nx);
    name = P.name;
    W = upd(W, 'x0', relv(x0, F.([pre 'x0'])), name, TOL);
    PX = F.([pre 'PX']); PF = F.([pre 'PF']); PJ = F.([pre 'PJ']); FF = F.([pre 'F']);
    for j = 1:size(PX, 1)
        x = PX(j, :)';
        if all(isnan(PF(j, :)))
            W = upd(W, 'errors', double(~raises(@() P.partials(x))), name, 0);
            continue
        end
        [Fm, Jm] = P.partials(x);
        Jp = reshape(PJ(j, :, :), size(Jm));
        W = upd(W, 'partials_F', relv(Fm, PF(j, :)'), sprintf('%s point %d', name, j), TOL);
        W = upd(W, 'partials_J', relv(Jm(:), Jp(:)), sprintf('%s point %d', name, j), TOL);
        W = upd(W, 'f', rels(P.f(x), FF(j)), sprintf('%s point %d', name, j), TOL);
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
        gp = F.([pre 'GT'])(j, :)'; gm = P.gt(x, mu);
        ip = floor((j - 1) / 4) + 1;                         % points outer, the four mu inner
        Jp = reshape(PJ(ip, :, :), [], numel(x));
        W = upd(W, 'gt', norm(gm - gp) / max(max(vecnorm(Jp, 2, 2)), realmin), where, TOL);
        W = upd(W, 'gt_rel_g', relv(gm, gp), where, Inf);
    end
end
ok = true;
fprintf('lv06: %d problems (relative tolerance %.0e)\n', F.ncases, TOL);
for i = 1:numel(q)
    s = W.(q{i});
    fprintf('  %-11s %5d compared, max rel. diff %.2e, %4d above tolerance   (worst: %s)\n', q{i}, s.n, s.worst, ...
        s.above, s.where);
    if ~strcmp(q{i}, 'gt_rel_g'), ok = ok && s.above == 0; end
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
