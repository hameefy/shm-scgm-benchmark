function D = diag_ls_failure(out_dir, case_ids, varargin)
%DIAG_LS_FAILURE  Exact-arithmetic check of weak Wolfe line-search failures (supplementary material, S3).
%   D = diag_ls_failure(out_dir, {'lv06|LV06-22', ...})        SHM-FR-W on the listed cases of the full preset
%   Options: 'Solver' (default 'SHM-FR-W'; an SHM-SCGM variant with weak Wolfe search), 'GridPoints' (801),
%   'DataDir', 'Reference' (failures.csv of the benchmark run, printed for comparison; default
%   <root>/../results/matlab/final4/tables/failures.csv if present), 'Toy' (true: a small synthetic sp problem
%   instead of the listed cases, for the code check).
%For each case the solver is run single-threaded with the benchmark options (the loop of shm_run). If the run ends
%with a line-search failure, the failing search is replayed trial by trial and analysed on a grid of step sizes:
%computed difference f~(x + a d) - f~(x) in rounding units of f~(x), exact difference by adaptive Gauss-Kronrod
%quadrature of a -> grad f~(x + a d)' d, and the points where (W1) and (W2) hold exactly / as computed; the last
%trial step is checked exactly as well.  Writes out_dir/diag_ls.txt and diag_ls.mat; the solver code is unchanged.
ip = inputParser;
ip.addParameter('Solver', 'SHM-FR-W');
ip.addParameter('GridPoints', 801);
ip.addParameter('DataDir', '');
ip.addParameter('Reference', '');
ip.addParameter('Toy', false);
ip.parse(varargin{:});
a = ip.Results;
root = shm_setup();
if isempty(a.DataDir), a.DataDir = fullfile(root, 'data'); end
if isempty(a.Reference), a.Reference = fullfile(root, '..', 'results', 'matlab', 'final4', 'tables', 'failures.csv'); end
if ~isfolder(out_dir), mkdir(out_dir); end
nthr = maxNumCompThreads(1);
cleanup = onCleanup(@() maxNumCompThreads(nthr));
fid = fopen(fullfile(out_dir, 'diag_ls.txt'), 'w', 'n', 'UTF-8');
closer = onCleanup(@() fclose(fid));
say = @(varargin) fprintf_both(fid, varargin{:});
say('diag_ls_failure  %s  MATLAB %s  threads=1  solver %s  toy=%d\n', ...
    char(datetime('now', 'Format', 'yyyy-MM-dd''T''HH:mm:ss')), version('-release'), a.Solver, a.Toy);
cfg = jsondecode(fileread(fullfile(a.DataDir, 'config_full.json')));
sdefs = as_cell(cfg.solvers);
sdef = sdefs{cellfun(@(s) strcmp(s.name, a.Solver), sdefs)};
opts = sdef.opts;
pr = cfg.protocol;
opts.eps_mu = pr.eps_mu; opts.eps_g = pr.eps_g; opts.maxit = pr.maxit; opts.max_nf = pr.max_nf; opts.max_ng = pr.max_ng;
o = merge_opts(solver_defaults('run'), opts);
if ~strcmp(o.ls, 'wolfe'), error('shm:option', 'diag_ls_failure: weak Wolfe solvers only'); end
ref = [];
if isfile(a.Reference), ref = readtable(a.Reference, 'TextType', 'char'); end
cases = as_cell(jsondecode(fileread(fullfile(a.DataDir, 'cases_full.json'))));
if a.Toy, case_ids = {'toy'}; end
D = struct('case_id', {}, 'run', {}, 'search', {});
for i = 1:numel(case_ids)
    cid = case_ids{i};
    if a.Toy
        S = toy_instance(24, 'abs', 1);
        P = rmfield(sp_problem(S), 'ft_diff');                % plain difference, as on lv06/lv19/cz
        x0 = reshape(S.Y.', [], 1);
    else
        c = cases{cellfun(@(c) strcmp(c.case_id, cid), cases)};
        [P, x0] = instantiate_case(c, a.DataDir);
    end
    [R, Sprev] = run_loop(P, x0, o);
    say('\n=== %s: status %s after %d iterations, mu %.3g, f~ %.15g\n', cid, R.status, R.k, R.mu, R.f);
    if ~isempty(ref)
        r = ref(strcmp(ref.case_id, cid) & strcmp(ref.solver, a.Solver), :);
        if height(r)
            say('    benchmark run: line-search failure at k = %d, mu = %.3g, f~ = %.15g\n', r.k(1), r.mu(1), r.f(1));
        else
            say('    benchmark run: no line-search failure recorded for this pair\n');
        end
    end
    A = [];
    if strcmp(R.status, 'line_search_failure') || a.Toy
        if ~strcmp(R.status, 'line_search_failure')
            say('    (toy run did not fail; analysis of the last state, code check only)\n');
        end
        A = analyse_search(P, Sprev, o, a.GridPoints, say);
    end
    D(end + 1) = struct('case_id', cid, 'run', R, 'search', A); %#ok<AGROW>
end
save(fullfile(out_dir, 'diag_ls.mat'), 'D');
say('\nwritten: %s\n', fullfile(out_dir, 'diag_ls.txt'));
end

%% ------------------------------------------------------------------------------------------------------------
function fprintf_both(fid, varargin)
fprintf(varargin{:});
fprintf(fid, varargin{:});
end

function [R, Sprev] = run_loop(P, x0, o)
orc = Oracle(P, o.max_nf, o.max_ng);
S = shm_state(x0(:), o.mu0);
S.f = orc.ft(S.x, S.mu);
S.g = orc.gt(S.x, S.mu);
S.start = true;
done = false;
Sprev = S;
while ~done
    Sprev = S;
    [S, done] = shm_pass('SHM', S, orc, o);
end
R = struct('status', S.status, 'k', S.k, 'nf', orc.nf, 'ng', orc.ng, 'mu', S.mu, 'f', S.f);
end

function [d, gd0, a0] = direction_of(S, o)
d = hm_direction(S.start, S.g, S.gprev, S.dprev, S.y, o.kind, o.rho, o.nu, o.r, o.align, o.restart);
gd0 = S.g' * d;
if ~(gd0 < 0.0), d = -S.g; gd0 = -(S.g' * S.g); end
a0 = 1.0;
if strcmp(o.a0_rule, 'scaled') && ~isempty(S.a_prev)
    a0 = min(1.0, max(o.alpha_min, S.a_prev * S.gd_prev / gd0));
end
end

function A = analyse_search(P, S, o, npts, say)
[d, gd0, a0] = direction_of(S, o);
x = S.x; mu = S.mu; f0 = S.f;
ulp = eps(f0);
rhs = @(al) o.delta_w * al * gd0;
lo = 0; hi = []; al = a0; T = zeros(0, 4); ok = false;
for t = 1:o.ls_trials_wolfe
    fa = P.ft(x + al * d, mu);
    w1 = fa <= f0 + rhs(al);
    sl = NaN;
    if w1
        sl = (P.gt(x + al * d, mu)' * d) / gd0;
        if sl * gd0 >= o.sigma * gd0, ok = true; T(end + 1, :) = [al, (fa - f0) / ulp, w1, sl]; break, end %#ok<AGROW>
        lo = al;
    else
        hi = al;
    end
    T(end + 1, :) = [al, (fa - f0) / ulp, w1, sl]; %#ok<AGROW>
    if isempty(hi), al = 2 * lo; else, al = 0.5 * (lo + hi); end
    if al <= 0 || ~isfinite(al), break, end
end
say('    [search] k = %d, mu = %.3g, f~ = %.6g, rounding unit %.3g, g''d = %.3g, |g| = %.3g, |d| = %.3g, first trial %.3g\n', ...
    S.k, mu, f0, ulp, gd0, norm(S.g), norm(d), a0);
say('    [search] replay: %d trials, success = %d, last trial %.6g; |rhs of (W1)| at the first and last trial: %.3g, %.3g\n', ...
    size(T, 1), ok, T(end, 1), abs(rhs(T(1, 1))), abs(rhs(T(end, 1))));
nshow = min(8, size(T, 1));
for i = 1:nshow
    say('    [trial %d] a = %.6g, computed difference %.4g rounding units, (W1) %d, slope ratio %.4g\n', i, T(i, :));
end
G = unique([logspace(log10(min(T(:, 1))) - 1, log10(max(T(:, 1))) + 1, npts).'; T(:, 1)]);
comp = zeros(size(G)); slope = zeros(size(G));
for i = 1:numel(G)
    xa = x + G(i) * d;
    comp(i) = P.ft(xa, mu) - f0;
    slope(i) = P.gt(xa, mu)' * d;
end
[ex, eb] = exact_diffs(P, x, d, mu, G);
w1e = ex <= rhs(G); w1c = comp <= rhs(G); w2 = slope >= o.sigma * gd0;
[mn, im] = min(ex);
u = unique(round(comp / ulp));
say('    [grid] %d step sizes in [%.3g, %.3g]; quadrature error bound (largest cumulative) %.3g\n', numel(G), G(1), ...
    G(end), max(eb));
say('    [grid] computed differences: %d distinct values, from %d to %d rounding units\n', numel(u), min(u), max(u));
say('    [grid] exact difference: minimum %.3g (%.3g rounding units) at a = %.3g\n', mn, mn / ulp, G(im));
if any(w1e & w2)
    say('    [grid] (W1) and (W2) hold exactly at %d points, in [%.3g, %.3g]; with the computed difference at %d\n', ...
        sum(w1e & w2), min(G(w1e & w2)), max(G(w1e & w2)), sum(w1c & w2));
else
    say('    [grid] (W1) and (W2) hold exactly at 0 points; with the computed difference at %d\n', sum(w1c & w2));
end
[~, il] = min(abs(G - T(end, 1)));
say('    [last trial] exact difference %.3g (%.3g rounding units), rhs %.3g: (W1) exact %d, computed %d\n', ...
    ex(il), ex(il) / ulp, rhs(G(il)), ex(il) <= rhs(G(il)), comp(il) <= rhs(G(il)));
A = struct('T', T, 'grid', G, 'computed', comp, 'exact', ex, 'errbnd', eb, 'slope', slope, 'gd0', gd0, ...
    'ulp', ulp, 'mu', mu, 'k', S.k, 'ok', ok);
end

function [ex, eb] = exact_diffs(P, x, d, mu, G)
phid = @(s) arrayfun(@(t) P.gt(x + t * d, mu)' * d, s);
ex = zeros(size(G)); eb = zeros(size(G));
acc = 0; bnd = 0; prev = 0;
ws = warning('off', 'MATLAB:quadgk:MaxIntervalCountReached');
wr = onCleanup(@() warning(ws));
for i = 1:numel(G)
    [q, e] = quadgk(phid, prev, G(i), 'RelTol', 1e-10, 'AbsTol', 1e-24, 'MaxIntervalCount', 1000);
    acc = acc + q; bnd = bnd + e; prev = G(i);
    ex(i) = acc; eb(i) = bnd;
end
end

function S = toy_instance(n, phi, seed)
rs = RandStream('mt19937ar', 'Seed', seed);
[I, J] = ndgrid(linspace(0, 1, n));
X0 = 0.5 + 0.3 * sin(3 * I) .* cos(2 * J);
mask = rand(rs, n) < 0.5;
salt = rand(rs, n) < 0.5;
Y = X0; Y(mask) = double(salt(mask));
S = struct('X0', X0, 'Y', Y, 'lam', 1.0, 'phi', phi, 'alpha', 1.0, 'name', sprintf('toy-%d-%s', n, phi));
end

function c = as_cell(s)
if iscell(s), c = s(:).'; else, c = num2cell(s(:).'); end
end
