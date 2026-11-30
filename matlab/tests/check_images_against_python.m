function ok = check_images_against_python()
%CHECK_IMAGES_AGAINST_PYTHON  Cross-check of the image problems (cz_problem, sp_problem) against the
%fixtures of the verified Python code (tools/make_matlab_fixtures_images.py).  Criterion fixed in advance
%(fixed in advance): relative difference <= 1e-12 for f, f~ and grad f~ at mu in {1, 1e-2, 1e-4, 1e-6}
%(points with all smoothed terms inside the quadratic branch, points straddling it, x0, a random point), the sp
%termwise difference ft_diff (value and difference), the Boehm-Wright constants and gradient (20), and the
%proximal mappings.  Relative difference: |a - b| / |b| for scalars, ||a - b|| / ||b|| for vectors.
root = shm_setup();
F = load(fullfile(root, 'tests', 'fixtures', 'images.mat'));
TOL = 1e-12;
q = {'f', 'ft', 'gt', 'bw_grad', 'bw_const', 'ft_diff_value', 'ft_diff_diff', 'prox'};
W = struct();
for i = 1:numel(q), W.(q{i}) = struct('n', 0, 'worst', 0, 'above', 0, 'where', ''); end
for k = 1:double(F.ncases)
    pre = sprintf('c%d_', k);
    S = struct('name', F.([pre 'name']), 'X0', F.([pre 'X0']), 'phi', F.([pre 'phi']), 'alpha', F.([pre 'alpha']));
    if strcmp(strtrim(F.([pre 'kind'])), 'cz')
        S.B = F.([pre 'B']); S.A1 = F.([pre 'A1']); S.D = F.([pre 'D']); S.beta = F.([pre 'beta']); S.p = F.([pre 'p']);
        P = cz_problem(S);
    else
        S.Y = F.([pre 'Y']); S.lam = F.([pre 'lam']);
        P = sp_problem(S);
    end
    name = strtrim(F.([pre 'name']));
    X = F.([pre 'X']); MU = F.([pre 'MU']); LBL = cellstr(F.([pre 'LBL']));
    for j = 1:size(X, 1)
        x = X(j, :)'; mu = MU(j);
        where = sprintf('%s mu=%g %s', name, mu, strtrim(LBL{j}));
        W = upd(W, 'ft', rels(P.ft(x, mu), F.([pre 'FT'])(j)), where, TOL);
        W = upd(W, 'gt', relv(P.gt(x, mu), F.([pre 'GT'])(j, :)'), where, TOL);
        if F.([pre 'HASBW'])(j)
            W = upd(W, 'bw_grad', relv(P.bw_grad(x, mu / 2), F.([pre 'BW'])(j, :)'), where, TOL);
        end
        if isfield(P, 'ft_diff')
            [fs, dd] = P.ft_diff(x, F.([pre 'XS'])(j, :)', mu);
            W = upd(W, 'ft_diff_value', rels(fs, F.([pre 'FS'])(j)), where, TOL);
            W = upd(W, 'ft_diff_diff', rels(dd, F.([pre 'DD'])(j)), where, TOL);
        end
    end
    FX = F.([pre 'FX']); FF = F.([pre 'F']);
    for j = 1:size(FX, 1)
        W = upd(W, 'f', rels(P.f(FX(j, :)'), FF(j)), name, TOL);
    end
    C = P.bw_constants();
    W = upd(W, 'bw_const', max([rels(C.L_h, F.([pre 'L_h'])), rels(C.normA2, F.([pre 'normA2'])), ...
        rels(C.rho_true, F.([pre 'rho_true']))]), name, TOL);
end
for j = 1:double(F.nprox)
    pre = sprintf('p%d_', j);
    pot = potential(strtrim(F.([pre 'name'])), F.([pre 'alpha']), 0.5);
    y = pot.prox(F.([pre 't'])(:), F.([pre 'c']));
    W = upd(W, 'prox', relv(y, F.([pre 'y'])(:)), sprintf('%s a=%g c=%g', strtrim(F.([pre 'name'])), ...
        F.([pre 'alpha']), F.([pre 'c'])), TOL);
end
ok = true;
fprintf('image problems: %d cases (relative tolerance %.0e)\n', F.ncases, TOL);
for i = 1:numel(q)
    s = W.(q{i});
    fprintf('  %-14s %5d compared, max rel. diff %.2e, %4d above tolerance   (worst: %s)\n', q{i}, s.n, s.worst, ...
        s.above, s.where);
    ok = ok && s.above == 0;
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
