function ok = check_replay_against_python(verbose, which)
%CHECK_REPLAY_AGAINST_PYTHON  Lockstep replay test of the MATLAB solvers against the verified Python code
%(criterion fixed before the port).  For every pass of every fixture run, MATLAB starts
%from the state recorded by Python (solvers.RECORDER, tools/make_matlab_fixtures.py: replay.mat), executes ONE
%pass of the same code the benchmark runs (shm_pass, esa_pass, bw_pass) and must take the same decisions:
%   outcome of the pass (current / safeguard / max_iterations / line_search_failure / stalled / event / keep /
%   reduce / error status), branch of the direction (or ESA: extrapolation accepted), number of line-search trials,
%   smoothing level after the pass, iteration counter, evaluation counters and log counters (exact);
%   first trial step a0, accepted step a, ||g^|| and the Boehm-Wright schedule mu are floating-point values: per
%   quantity the number compared, the number bit-identical, the largest relative difference and the number above
%   the relative tolerance 1e-12 are reported.  Criterion: a0, a and the BW schedule mu must
%   agree to relative 1e-12 (part of the criterion); ||g^|| is report only (the decision it feeds is compared).
%The state values after the pass (x, f, g) are compared with Python's next state and reported (not a criterion).
%   which = 'toy' (default; replay.mat, the toy problems) or 'images' (replay_images.mat: benchmark solver
%   definitions on a small cz and a small sp problem, which exercise the termwise difference ft_diff) or 'lv06'
%   (replay_lv06.mat: benchmark solver definitions on five lv06 problems) or 'lv19' (the same on five lv19).
if nargin < 1, verbose = false; end
if nargin < 2, which = 'toy'; end
root = shm_setup();
fx = fullfile(root, 'tests', 'fixtures');
if strcmp(which, 'images')
    R = load(fullfile(fx, 'replay_images.mat'));
elseif any(strcmp(which, {'lv06', 'lv19'}))
    R = load(fullfile(fx, ['replay_' which '.mat']));
else
    T = load(fullfile(fx, 'toy.mat'));
    R = load(fullfile(fx, 'replay.mat'));
    runs = jsondecode(fileread(fullfile(fx, 'runs.json')));
end
OUT = {'current', 'safeguard', 'max_iterations', 'line_search_failure', 'stalled', 'event', 'keep', 'reduce', ...
    'max_function_evaluations', 'numerical_error'};
BRN = {'steepest', 'spectral', 'restart', 'fallback'};
LOGF = {'steepest', 'spectral', 'restart', 'fallback', 'ls_trials', 'thr_reductions', 'safeguard_reductions', ...
    'min_cos', 'a0_clipped'};
TOL = 1e-12;
npass = 0; nbad = 0; nbadruns = 0;
z = struct('n', 0, 'exact', 0, 'worst', 0, 'above', 0);
fl = struct('a0', z, 'a', z, 'gh', z, 'bw_mu', z);    % floating-point values
val = struct('x', 0, 'f', 0, 'g', 0);                 % state values after the pass (report only)
for i = 1:double(R.nruns)
    pre = sprintf('r%d_', i);
    if strcmp(which, 'images')
        rr = struct('fn', strtrim(R.([pre 'fn'])), 'opts', jsondecode(R.([pre 'opts'])));
        P = image_from_fixture(R, [pre 'P_']);
    elseif any(strcmp(which, {'lv06', 'lv19'}))
        rr = struct('fn', strtrim(R.([pre 'fn'])), 'opts', jsondecode(R.([pre 'opts'])));
        if strcmp(which, 'lv06'), P = lv06_problem(double(R.([pre 'P_nx']))); else, P = lv19_problem(double(R.([pre 'P_nx']))); end
    else
        if iscell(runs), rr = runs{i}; else, rr = runs(i); end
        t = 1 + floor((i - 1) / (double(R.nruns) / 4));      % toys outer, runs inner
        tp = sprintf('toy%d_', t);
        P = toy_problem(T.([tp 'A']), T.([tp 'b']), T.([tp 'D']), T.([tp 'e']), T.([tp 'lam']), strtrim(T.([tp 'phi'])));
    end
    fn = rr.fn;
    switch fn
        case {'shm_scgm', 'cz_scg', 'smoothing_sd'}, kind = 'run';
        case 'esa_wc', kind = 'esa';
        case 'bw_vs', kind = 'bw';
    end
    o = merge_opts(solver_defaults(kind), rr.opts);
    if strcmp(kind, 'bw')
        if isempty(o.k_star), k_star = o.maxit; else, k_star = o.k_star; end
        [lam1, ~] = bw_schedule(o.eps_mu, k_star);
        B = struct('lam1', lam1, 'k_star', k_star, 'c', P.bw_constants());
    end
    m = R.([pre 'npass']);
    LOG = R.([pre 'LOG']);
    badrun = false;
    run_x = 0; run_d = 0; run_gh = 0; run_ghv = NaN;          % per-run report (verbose)
    for j = 1:m
        npass = npass + 1;
        orc = Oracle(P, o.max_nf, o.max_ng);
        orc.nf = R.([pre 'NF'])(j); orc.ng = R.([pre 'NG'])(j);
        L = new_log();
        for q = 1:numel(LOGF), L.(LOGF{q}) = LOG(j, q); end
        mu = R.([pre 'MU'])(j); k = R.([pre 'K'])(j);
        switch kind
            case 'run'
                S = shm_state(R.([pre 'X'])(j, :)', mu);
                S.f = R.([pre 'F'])(j); S.g = R.([pre 'G'])(j, :)'; S.start = logical(R.([pre 'START'])(j));
                if R.([pre 'HAS_PREV'])(j)
                    S.gprev = R.([pre 'GPREV'])(j, :)'; S.dprev = R.([pre 'DPREV'])(j, :)'; S.y = R.([pre 'Y'])(j, :)';
                end
                if R.([pre 'HAS_SPREV'])(j), S.s_prev = R.([pre 'S_PREV'])(j, :)'; end
                if R.([pre 'HAS_APREV'])(j), S.a_prev = R.([pre 'A_PREV'])(j); S.gd_prev = R.([pre 'GD_PREV'])(j); end
                if R.([pre 'HAS_DF'])(j), S.df_prev = R.([pre 'DF_PREV'])(j); end
                S.k = k; S.L = L;
                method = struct('shm_scgm', 'SHM', 'cz_scg', 'CZ', 'smoothing_sd', 'SD');
                [S2, ~, dec] = shm_pass(method.(fn), S, orc, o);
            case 'esa'
                S = struct('u', R.([pre 'U'])(j, :)', 'u_prev', R.([pre 'U_PREV'])(j, :)', 'mu', mu, ...
                    'mu_prev', R.([pre 'MU_PREV'])(j), 'theta', R.([pre 'THETA'])(j), ...
                    'fu_prev_level', R.([pre 'FU_PREV_LEVEL'])(j), 'g_u', R.([pre 'G_U'])(j, :)', 'g_out', [], ...
                    'k', k, 'status', 'max_iterations', 'msg', '', 'L', L);
                if R.([pre 'HAS_GOUT'])(j), S.g_out = R.([pre 'G_OUT'])(j, :)'; end
                [S2, ~, dec] = esa_pass(S, orc, o);
            case 'bw'
                S = struct('x', R.([pre 'X'])(j, :)', 'k', k, 'mu', mu, 'g_test', [], 'status', 'max_iterations', ...
                    'msg', '', 'L', L);
                if R.([pre 'HAS_GTEST'])(j), S.g_test = R.([pre 'GTEST'])(j, :)'; end
                [S2, ~, dec] = bw_pass(S, orc, o, P, B);
        end
        bad = {};
        oc = R.([pre 'OUT'])(j);
        if oc == 0 || ~strcmp(dec.outcome, OUT{oc})
            bad{end + 1} = sprintf('outcome %s vs %s', dec.outcome, pick(OUT, oc)); %#ok<AGROW>
        end
        switch kind
            case 'run'
                b = R.([pre 'BR'])(j);
                if ~strcmp(dec.branch, pick(BRN, b)), bad{end + 1} = sprintf('branch %s vs %s', dec.branch, pick(BRN, b)); end %#ok<AGROW>
                fl = fcmp(fl, 'a0', dec.a0, R.([pre 'A0'])(j), TOL);
            case 'esa'
                if dec.extrap ~= R.([pre 'EXTRAP'])(j), bad{end + 1} = 'extrapolation'; end %#ok<AGROW>
            case 'bw'
                fl = fcmp(fl, 'bw_mu', dec.mu, R.([pre 'DMU'])(j), TOL);
        end
        if ~strcmp(kind, 'bw')
            if dec.nt ~= R.([pre 'NT'])(j), bad{end + 1} = sprintf('trials %d vs %d', dec.nt, R.([pre 'NT'])(j)); end %#ok<AGROW>
            fl = fcmp(fl, 'a', dec.a, R.([pre 'A'])(j), TOL);
            fl = fcmp(fl, 'gh', dec.gh, R.([pre 'GH'])(j), TOL);
        end
        if strcmp(kind, 'esa'), xs = S2.u; else, xs = S2.x; end
        if j < m                                                   % next recorded state
            if S2.k ~= R.([pre 'K'])(j + 1), bad{end + 1} = 'k'; end %#ok<AGROW>
            if S2.mu ~= R.([pre 'MU'])(j + 1) && ~strcmp(kind, 'bw'), bad{end + 1} = 'mu'; end %#ok<AGROW>
            if orc.nf ~= R.([pre 'NF'])(j + 1) || orc.ng ~= R.([pre 'NG'])(j + 1), bad{end + 1} = 'nf/ng'; end %#ok<AGROW>
            for q = 1:numel(LOGF)
                u = S2.L.(LOGF{q}); v = LOG(j + 1, q);
                if strcmp(LOGF{q}, 'min_cos')
                    if ~(isnan(u) && isnan(v)) && ~(abs(u - v) <= TOL * max(1, abs(v)))
                        bad{end + 1} = 'min_cos'; %#ok<AGROW>
                    end
                elseif u ~= v
                    bad{end + 1} = ['log ' LOGF{q}]; %#ok<AGROW>
                end
            end
            if strcmp(kind, 'esa'), xn = R.([pre 'U'])(j + 1, :)'; else, xn = R.([pre 'X'])(j + 1, :)'; end
            val.x = max(val.x, rel(xs, xn));
            run_x = max(run_x, norm(xs - xn) / max(norm(xn), realmin));
            if strcmp(kind, 'run') && any(strcmp(dec.outcome, {'keep', 'reduce'}))
                dp = R.([pre 'DPREV'])(j + 1, :)';
                run_d = max(run_d, norm(S2.dprev - dp) / max(norm(dp), realmin));
            end
            if isfield(dec, 'gh') && ~isnan(dec.gh)
                gp = R.([pre 'GH'])(j);
                r_ = abs(dec.gh - gp) / gp;
                if r_ > run_gh, run_gh = r_; run_ghv = gp; end
            end
            if strcmp(kind, 'run')
                val.f = max(val.f, rel(S2.f, R.([pre 'F'])(j + 1)));
                val.g = max(val.g, rel(S2.g, R.([pre 'G'])(j + 1, :)'));
            end
        else                                                       % last pass: the result of the run
            if ~strcmp(S2.status, R.([pre 'status'])), bad{end + 1} = sprintf('status %s vs %s', S2.status, R.([pre 'status'])); end %#ok<AGROW>
            if S2.k ~= R.([pre 'iterations']), bad{end + 1} = 'iterations'; end %#ok<AGROW>
            if orc.nf ~= R.([pre 'nf']) || orc.ng ~= R.([pre 'ng']), bad{end + 1} = 'final nf/ng'; end %#ok<AGROW>
            if S2.mu ~= R.([pre 'mu_final']) && ~strcmp(kind, 'bw'), bad{end + 1} = 'mu_final'; end %#ok<AGROW>
            val.x = max(val.x, rel(xs, R.([pre 'x'])));
        end
        if ~isempty(bad)
            nbad = nbad + 1; badrun = true;
            fprintf('  MISMATCH run %d (%s) pass %d of %d: %s\n', i, fn, j, m, strjoin(bad, '; '));
            fprintf('     Python: diff %.17g rhs %.17g gh %.17g | MATLAB: diff %.17g rhs %.17g gh %.17g | gamma*mu %.17g\n', ...
                R.([pre 'DIFF'])(j), R.([pre 'RHS'])(j), R.([pre 'GH'])(j), getf(dec, 'diff_last'), ...
                getf(dec, 'rhs_last'), getf(dec, 'gh'), o.gamma * mu);
        end
    end
    nbadruns = nbadruns + badrun;
    if verbose
        fprintf('run %2d %-13s %4d passes%s  max rel diff: d %.1e, x %.1e, gh %.1e (at gh = %.1e)\n', ...
            i, fn, m, ifelse(badrun, '  MISMATCH', ''), run_d, run_x, run_gh, run_ghv);
    end
end
fprintf('replay: %d runs, %d passes; %d passes with a different decision (in %d runs)\n', R.nruns, npass, nbad, nbadruns);
fprintf('  floating-point values (relative tolerance %.0e):\n', TOL);
q = fieldnames(fl);
for ii = 1:numel(q)
    v = fl.(q{ii});
    fprintf('    %-6s %6d compared, %6d bit-identical, max rel. diff %.2e, %5d above tolerance\n', q{ii}, v.n, ...
        v.exact, v.worst, v.above);
end
fprintf('  state after the pass vs Python''s next state (report only): max rel. diff x %.2e, f %.2e, g %.2e\n', ...
    val.x, val.f, val.g);
ok = nbad == 0 && fl.a0.above == 0 && fl.a.above == 0 && fl.bw_mu.above == 0;   % gh: report only
end

function P = image_from_fixture(R, pp)
S = struct('name', R.([pp 'name']), 'X0', R.([pp 'X0']), 'phi', R.([pp 'phi']), 'alpha', R.([pp 'alpha']));
if strcmp(strtrim(R.([pp 'kind'])), 'cz')
    S.B = R.([pp 'B']); S.A1 = R.([pp 'A1']); S.D = R.([pp 'D']); S.beta = R.([pp 'beta']); S.p = R.([pp 'p']);
    P = cz_problem(S);
else
    S.Y = R.([pp 'Y']); S.lam = R.([pp 'lam']);
    P = sp_problem(S);
end
end

function s = pick(names, c)
if c >= 1 && c <= numel(names), s = names{c}; else, s = ''; end
end

function fl = fcmp(fl, name, u, v, tol)
if isnan(u) && isnan(v), return, end
s = fl.(name);
s.n = s.n + 1;
if u == v, s.exact = s.exact + 1; end
r = abs(u - v) / max(abs(v), realmin);
if isnan(r), r = Inf; end
s.worst = max(s.worst, r);
if r > tol, s.above = s.above + 1; end
fl.(name) = s;
end

function r = rel(u, v)
r = norm(u - v) / max(1, norm(v));
end

function v = getf(s, f)
if isfield(s, f), v = s.(f); else, v = NaN; end
end

function s = ifelse(c, a, b)
if c, s = a; else, s = b; end
end
