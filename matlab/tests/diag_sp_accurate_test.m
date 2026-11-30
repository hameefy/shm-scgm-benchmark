function D = diag_sp_accurate_test(out_dir, varargin)
%DIAG_SP_ACCURATE_TEST  Diagnostics of the accurate decrease test on the sp family (supplementary material, S3).
%   D = diag_sp_accurate_test(out_dir)            full diagnostics on sp|SP-hill-256-d0.5-abs-l1-s1 (SHM-FR-W)
%   D = diag_sp_accurate_test(out_dir, 'Toy', true)   the same code paths on a small synthetic sp problem (check)
%   Options: 'Parts' (default {'plain','accurate','accuracy'}), 'GridPoints' (default 401), 'DataDir'.
%Single process, maxNumCompThreads(1).  Nothing is written outside out_dir; the solver code is not changed.
%   plain     SHM-FR-W with the plain difference f~(x + a d) - f~(x) of two computed values in (W1) (the
%             termwise difference ft_diff removed from the problem); if the run ends with a line-search failure,
%             the failing search is replayed and analysed on a grid of step sizes: computed difference (in
%             rounding units of f~), exact difference by adaptive Gauss-Kronrod quadrature of
%             a -> grad f~(x + a d)' d, and the points where (W1) and (W2) hold exactly / as computed.
%   accurate  SHM-FR-W as in the benchmark (termwise difference); counts, final pair, largest number of trial
%             steps per search, and for the last three accepted steps the plain, termwise and exact differences
%             and the right-hand side of (W1).
%   accuracy  termwise and plain differences against 50-digit arithmetic (Symbolic Math Toolbox) on a 16 x 16
%             synthetic sp problem, four potentials, mu in {1e-1, 1e-4}, steps 1e-1 ... 1e-11; error relative to
%             the bound 200 eps (sum_i |Delta_i| + |Delta|).
%   Timing of the plain and accurate runs (time per iteration) gives the cost of the accurate test.
ip = inputParser;
ip.addParameter('Toy', false);
ip.addParameter('Parts', {'plain', 'accurate', 'accuracy'});
ip.addParameter('GridPoints', 401);
ip.addParameter('DataDir', '');
ip.parse(varargin{:});
a = ip.Results;
root = shm_setup();
if isempty(a.DataDir), a.DataDir = fullfile(root, 'data'); end
if ~isfolder(out_dir), mkdir(out_dir); end
nthr = maxNumCompThreads(1);
cleanup = onCleanup(@() maxNumCompThreads(nthr));
rep = fullfile(out_dir, 'diag_sp.txt');
fid = fopen(rep, 'w', 'n', 'UTF-8');
closer = onCleanup(@() fclose(fid));
say = @(varargin) fprintf_both(fid, varargin{:});
say('diag_sp_accurate_test  %s  MATLAB %s  threads=1  toy=%d\n', ...
    char(datetime('now', 'Format', 'yyyy-MM-dd''T''HH:mm:ss')), version('-release'), a.Toy);
[P, x0, o, cname] = setup_case(a);
say('case %s, n = %d\n', cname, numel(x0));
D = struct('case', cname);
if ismember('plain', a.Parts)
    P2 = rmfield(P, 'ft_diff');
    [R, Sprev, ~] = run_loop(P2, x0, o, 0);
    say('\n[plain] status %s after %d iterations, nf %d, ng %d, mu %.3g, time %.1f s, %.2f ms/iteration\n', ...
        R.status, R.k, R.nf, R.ng, R.mu, R.time, 1e3 * R.time / max(1, R.k));
    D.plain = R;
    if strcmp(R.status, 'line_search_failure') || a.Toy
        if ~strcmp(R.status, 'line_search_failure')
            say('[plain] toy run did not fail; the search analysis is applied to the last state (code check)\n');
        end
        D.plain_search = analyse_search(P2, Sprev, o, a.GridPoints, say);
    end
end
if ismember('accurate', a.Parts)
    [R, ~, last] = run_loop(P, x0, o, 3);
    say('\n[accurate] status %s after %d iterations, nf %d, ng %d, mu %.3g, |grad| %.3g, max trials/search %d, time %.1f s, %.2f ms/iteration\n', ...
        R.status, R.k, R.nf, R.ng, R.mu, R.gnorm, R.max_trials, R.time, 1e3 * R.time / max(1, R.k));
    D.accurate = R;
    D.accurate_steps = analyse_steps(P, last, o, say);
    if isfield(D, 'plain') && D.plain.k > 0 && R.k > 0
        say('[cost] time per iteration: plain %.2f ms, accurate %.2f ms, ratio %.2f\n', ...
            1e3 * D.plain.time / D.plain.k, 1e3 * R.time / R.k, (R.time / R.k) / (D.plain.time / D.plain.k));
    end
end
if ismember('accuracy', a.Parts)
    D.accuracy = accuracy_check(a.Toy, say);
end
save(fullfile(out_dir, 'diag_sp.mat'), 'D');
say('\nwritten: %s\n', rep);
end

%% ------------------------------------------------------------------------------------------------------------
function fprintf_both(fid, varargin)
fprintf(varargin{:});
fprintf(fid, varargin{:});
end

function [P, x0, o, cname] = setup_case(a)
%Problem, starting point and the options of SHM-FR-W with the protocol of the full preset (as run_pair).
cfg = jsondecode(fileread(fullfile(a.DataDir, 'config_full.json')));
sdefs = as_cell(cfg.solvers);
sdef = sdefs{cellfun(@(s) strcmp(s.name, 'SHM-FR-W'), sdefs)};
opts = sdef.opts;
pr = cfg.protocol;
opts.eps_mu = pr.eps_mu; opts.eps_g = pr.eps_g; opts.maxit = pr.maxit; opts.max_nf = pr.max_nf; opts.max_ng = pr.max_ng;
if a.Toy
    S = toy_instance(32, 'abs', 1);
    P = sp_problem(S);
    x0 = reshape(S.Y.', [], 1);
    opts.maxit = 3000;
    cname = 'toy sp 32 x 32, abs';
else
    cases = as_cell(jsondecode(fileread(fullfile(a.DataDir, 'cases_full.json'))));
    cname = 'sp|SP-hill-256-d0.5-abs-l1-s1';
    c = cases{cellfun(@(c) strcmp(c.case_id, cname), cases)};
    [P, x0] = instantiate_case(c, a.DataDir);
end
o = merge_opts(solver_defaults('run'), opts);
end

function S = toy_instance(n, phi, seed)
%Synthetic sp instance (for the code check only): smooth image, salt-and-pepper noise of density 0.5.
rs = RandStream('mt19937ar', 'Seed', seed);
[I, J] = ndgrid(linspace(0, 1, n));
X0 = 0.5 + 0.3 * sin(3 * I) .* cos(2 * J);
mask = rand(rs, n) < 0.5;
salt = rand(rs, n) < 0.5;
Y = X0; Y(mask) = double(salt(mask));
S = struct('X0', X0, 'Y', Y, 'lam', 1.0, 'phi', phi, 'alpha', 1.0, 'name', sprintf('toy-%d-%s', n, phi));
end

function [R, Sprev, last] = run_loop(P, x0, o, keep)
%The loop of shm_run, keeping the state before the last pass (Sprev) and the last `keep` accepted steps.
orc = Oracle(P, o.max_nf, o.max_ng);
t0 = tic;
S = shm_state(x0(:), o.mu0);
S.f = orc.ft(S.x, S.mu);
S.g = orc.gt(S.x, S.mu);
S.start = true;
last = {};
maxt = 0;
done = false;
Sprev = S;
while ~done
    Sprev = S;
    [S, done, dec] = shm_pass('SHM', S, orc, o);
    maxt = max(maxt, dec.nt);
    if keep > 0 && any(strcmp(dec.outcome, {'keep', 'reduce', 'event'}))
        last{end + 1} = struct('S', Sprev, 'a', dec.a, 'x_next', S.x); %#ok<AGROW>
        if numel(last) > keep, last(1) = []; end
    end
end
R = struct('status', S.status, 'k', S.k, 'nf', orc.nf, 'ng', orc.ng, 'mu', S.mu, 'gnorm', sqrt(S.g' * S.g), ...
    'max_trials', maxt, 'time', toc(t0));
end

function [d, gd0, a0] = direction_of(S, o)
%Direction and first trial step of the pass started from state S (as shm_pass, method 'SHM', weak Wolfe).
d = hm_direction(S.start, S.g, S.gprev, S.dprev, S.y, o.kind, o.rho, o.nu, o.r, o.align, o.restart);
gd0 = S.g' * d;
if ~(gd0 < 0.0), d = -S.g; gd0 = -(S.g' * S.g); end
a0 = 1.0;
if strcmp(o.a0_rule, 'scaled') && ~isempty(S.a_prev)
    a0 = min(1.0, max(o.alpha_min, S.a_prev * S.gd_prev / gd0));
end
end

function A = analyse_search(P, S, o, npts, say)
%Replays the weak Wolfe search from state S with the plain difference and analyses it on a grid of steps.
[d, gd0, a0] = direction_of(S, o);
x = S.x; mu = S.mu; f0 = S.f;
ulp = eps(f0);
rhs = @(al) o.delta_w * al * gd0;
% replay (the logic of weak_wolfe.m, recording every trial)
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
say('\n[search] k = %d, mu = %.3g, f = %.6g, rounding unit of f~ = %.3g, g''d = %.3g, |d| = %.3g, first trial %.3g\n', ...
    S.k, mu, f0, ulp, gd0, norm(d), a0);
say('[search] replay: %d trials, success = %d, last trial %.6g, last bracket [%.6g, %.6g]\n', size(T, 1), ok, ...
    T(end, 1), lo, max([hi, NaN]));
say('[search] largest |right-hand side of (W1)| over the trials: %.3g\n', max(abs(rhs(T(:, 1)))));
% grid: log-spaced from a tenth of the smallest to ten times the largest trial step, plus all trial steps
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
say('[grid] %d step sizes in [%.3g, %.3g]; quadrature error bound (largest cumulative) %.3g\n', numel(G), G(1), ...
    G(end), max(eb));
say('[grid] computed differences take %d distinct values in rounding units, from %d to %d\n', numel(u), ...
    min(u), max(u));
say('[grid] exact difference: minimum %.3g (%.3g rounding units) at a = %.3g\n', mn, mn / ulp, G(im));
if any(w1e & w2)
    say('[grid] (W1) and (W2) hold exactly at %d points, in [%.3g, %.3g]; with the computed difference at %d\n', ...
        sum(w1e & w2), min(G(w1e & w2)), max(G(w1e & w2)), sum(w1c & w2));
else
    say('[grid] (W1) and (W2) hold exactly at 0 points; with the computed difference at %d\n', sum(w1c & w2));
end
A = struct('T', T, 'grid', G, 'computed', comp, 'exact', ex, 'errbnd', eb, 'slope', slope, 'gd0', gd0, ...
    'ulp', ulp, 'mu', mu, 'k', S.k, 'ok', ok);
end

function [ex, eb] = exact_diffs(P, x, d, mu, G)
%Delta(a) = integral_0^a grad f~(x + s d, mu)' d ds at the sorted steps G (adaptive Gauss-Kronrod, quadgk),
%accumulated over consecutive subintervals; eb: accumulated error bounds of quadgk.
phid = @(s) arrayfun(@(t) P.gt(x + t * d, mu)' * d, s);
ex = zeros(size(G)); eb = zeros(size(G));
acc = 0; bnd = 0; prev = 0;
ws = warning('off', 'MATLAB:quadgk:MaxIntervalCountReached');   % the error bound e is accumulated and reported
wr = onCleanup(@() warning(ws));
for i = 1:numel(G)
    [q, e] = quadgk(phid, prev, G(i), 'RelTol', 1e-10, 'AbsTol', 1e-21, 'MaxIntervalCount', 1000);
    acc = acc + q; bnd = bnd + e; prev = G(i);
    ex(i) = acc; eb(i) = bnd;
end
end

function A = analyse_steps(P, last, o, say)
%Plain, termwise and exact differences and the right-hand side of (W1) at the last accepted steps.
A = struct('k', {}, 'a', {}, 'plain', {}, 'termwise', {}, 'exact', {}, 'errbnd', {}, 'rhs', {}, 'ulp', {});
for i = 1:numel(last)
    S = last{i}.S; al = last{i}.a;
    [d, gd0] = direction_of(S, o);
    xa = S.x + al * d;
    if ~isequal(xa, last{i}.x_next)
        say('[steps] WARNING: recomputed step at k = %d does not reproduce the iterate\n', S.k);
    end
    pl = P.ft(xa, S.mu) - P.ft(S.x, S.mu);
    [~, tw] = P.ft_diff(S.x, xa, S.mu);
    [ex, eb] = exact_diffs(P, S.x, d, S.mu, al);
    A(i) = struct('k', S.k, 'a', al, 'plain', pl, 'termwise', tw, 'exact', ex, 'errbnd', eb, ...
        'rhs', o.delta_w * al * gd0, 'ulp', eps(S.f));
    say('[steps] k = %d, a = %.3g: plain %.3g (%g rounding units), termwise %.3g, exact %.3g (bound %.1g), rhs of (W1) %.3g, (W1) exact: %d\n', ...
        S.k, al, pl, pl / eps(S.f), tw, ex, eb, A(i).rhs, ex <= A(i).rhs);
end
end

%% ------------------------------------------------------------------------------------------------------------
function A = accuracy_check(toy, say)
%Termwise and plain differences against 50-digit arithmetic on a synthetic sp problem.
if isempty(ver('symbolic'))
    say('\n[accuracy] Symbolic Math Toolbox not available: skipped\n');
    A = [];
    return
end
digits(50);
if toy, n = 6; steps = 10 .^ (-1:-5:-11); else, n = 16; steps = 10 .^ (-1:-1:-11); end
pots = {'abs', 'phi1', 'phi2', 'phi3'};
mus = [1e-1, 1e-4];
rows = zeros(0, 5);
selfmax = 0;
for ip = 1:numel(pots)
    for im = 1:numel(mus)
        mu = mus(im);
        S = toy_instance(n, pots{ip}, 7);
        rs = RandStream('mt19937ar', 'Seed', 11 + ip + 10 * im);
        X = S.Y + mu * (rand(rs, n) - 0.5);                % residuals and differences near the kink scale mu
        x = reshape(X.', [], 1);
        d = randn(rs, n * n, 1);
        P = sp_problem(S);
        pot = potential(pots{ip}, 1.0, 0.5);
        selfmax = max(selfmax, self_check(pot, X, mu));
        for is = 1:numel(steps)
            xs = x + steps(is) * d;
            [~, tw] = P.ft_diff(x, xs, mu);
            pl = P.ft(xs, mu) - P.ft(x, mu);
            [Dex, Dabs] = exact_terms(S, pot, x, xs, mu, n);
            bnd = 200 * eps * (Dabs + abs(Dex));
            rows(end + 1, :) = [ip, mu, steps(is), abs(tw - Dex) / bnd, abs(pl - Dex) / bnd]; %#ok<AGROW>
        end
    end
end
say('\n[accuracy] %d x %d problem, potentials %s, mu in {1e-1, 1e-4}, %d steps from %.0e to %.0e\n', n, n, ...
    strjoin(pots, ', '), numel(steps), steps(1), steps(end));
say('[accuracy] self-check of the symbolic potentials against potential.m: largest relative difference %.2g\n', selfmax);
say('[accuracy] error / (200 eps (sum|Delta_i| + |Delta|)): termwise at most %.3g, plain difference at most %.3g\n', ...
    max(rows(:, 4)), max(rows(:, 5)));
for ip = 1:numel(pots)
    r = rows(rows(:, 1) == ip, :);
    say('[accuracy]   %-5s termwise max %.3g, plain max %.3g\n', pots{ip}, max(r(:, 4)), max(r(:, 5)));
end
A = struct('rows', rows, 'selfmax', selfmax, 'n', n, 'steps', steps);
end

function [Dex, Dabs] = exact_terms(S, pot, x, xs, mu, n)
%Exact difference f~(xs) - f~(x) of the sp objective (lam = S.lam) from the double inputs, in 50 digits, and the
%sum of the absolute term differences.
X = sym(reshape(x, n, n).', 'f'); Xs = sym(reshape(xs, n, n).', 'f'); Y = sym(S.Y, 'f');
m = sym(mu, 'f');
Dop = diff_op('D1', n);
L = sym(Dop.L);
dd = hub(Xs - Y, m, mu) - hub(X - Y, m, mu);
t1 = phimu(pot, L * Xs, m, mu) - phimu(pot, L * X, m, mu);
t2 = phimu(pot, Xs * L.', m, mu) - phimu(pot, X * L.', m, mu);
lam = sym(S.lam, 'f');
terms = [dd(:); lam * t1(:); lam * t2(:)];
tv = vpa(terms, 50);
Dex = double(sum(tv));
Dabs = double(sum(abs(tv)));
end

function s = hub(t, m, mu)
a = abs(t);
s = t .^ 2 / m + m / 4;
k = double(a) > mu / 2;
s(k) = a(k);
end

function v = phimu(pot, t, m, mu)
r = abs(t);
switch pot.name
    case 'abs'
        ph = r; d0 = sym(1);
    case 'phi1'
        ph = r ./ (1 + r); d0 = sym(1);
    case 'phi2'
        ph = log(1 + r); d0 = sym(1);
    case 'phi3'
        ph = sqrt(r + 1); d0 = sym(1) / 2;
end
v = ph + d0 * (hub(t, m, mu) - r);
end

function e = self_check(pot, X, mu)
%Largest relative difference between the symbolic phi_mu (alpha = 1, p = 1/2) and potential.m at sample points.
t = [X(:); 1e-3 * X(:); -X(:)];
v1 = pot.phi_mu(t, mu);
v2 = double(vpa(phimu(pot, sym(t, 'f'), sym(mu, 'f'), mu), 30));
e = max(abs(v1 - v2) ./ max(1, abs(v1)));
end

function c = as_cell(s)
if iscell(s), c = s(:).'; else, c = num2cell(s(:).'); end
end
