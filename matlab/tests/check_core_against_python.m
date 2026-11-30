function ok = check_core_against_python()
%CHECK_CORE_AGAINST_PYTHON  Cross-check: MATLAB core against the fixtures of the verified Python code
%(tools/make_matlab_fixtures.py).  Criteria fixed before the port:
%   directions: relative difference <= 1e-12 and the same branch (pass/fail);
%   whole solver runs on the toy problems: REPORT ONLY.  Rounding differences between the two maths libraries
%   grow along a run until a decision flips, so whole runs cannot agree; the run-level criterion is the lockstep
%   replay (check_replay_against_python).
root = shm_setup();
fx = fullfile(root, 'tests', 'fixtures');
ok = true;
S = load(fullfile(fx, 'directions.mat'));
kinds = {'FR', 'PRP', 'HS', 'DY'};
names = {'steepest', 'spectral', 'restart', 'fallback'};
worst = 0; nbad = 0;
for i = 1:size(S.hm_g, 1)
    if S.hm_sdrestart(i), rs = 'sd'; else, rs = 'proj'; end
    [d, br] = hm_direction(logical(S.hm_start(i)), S.hm_g(i, :)', S.hm_gp(i, :)', S.hm_dp(i, :)', S.hm_y(i, :)', ...
        kinds{S.hm_kind(i)}, 50.0, 0.05, 0.4, logical(S.hm_align(i)), rs);
    ref = S.hm_d(i, :)';
    rel = norm(d - ref) / max(norm(ref), realmin);
    worst = max(worst, rel);
    if rel > 1e-12 || ~strcmp(br, names{S.hm_branch(i) + 1}), nbad = nbad + 1; end
end
fprintf('HM direction: %d cases, %d mismatches, max relative difference %.2e\n', size(S.hm_g, 1), nbad, worst);
ok = ok && nbad == 0;
worst = 0; nbad = 0;
for i = 1:size(S.cz_g, 1)
    [d, br] = cz_direction(S.cz_g(i, :)', S.cz_d(i, :)', S.cz_s(i, :)', S.cz_y(i, :)', 1e-10, 1.0);
    ref = S.cz_dout(i, :)';
    rel = norm(d - ref) / max(norm(ref), realmin);
    worst = max(worst, rel);
    if rel > 1e-12 || ~strcmp(br, names{S.cz_branch(i) + 1}), nbad = nbad + 1; end
end
fprintf('CZ direction: %d cases, %d mismatches, max relative difference %.2e\n', size(S.cz_g, 1), nbad, worst);
ok = ok && nbad == 0;

T = load(fullfile(fx, 'toy.mat'));
TR = load(fullfile(fx, 'traces.mat'));
runs = jsondecode(fileread(fullfile(fx, 'runs.json')));
statuses = {'success', 'max_iterations', 'max_function_evaluations', 'line_search_failure', 'numerical_error', ...
    'stalled', 'invalid_initial_point', 'implementation_error'};
cnt = {'iterations', 'nf', 'ng', 'ls_trials', 'restarts', 'spectral', 'thr_reductions', 'safeguard_reductions', ...
    'descent_fallbacks', 'a0_clipped'};
nbad = 0; wf = 0; wx = 0;
for i = 1:TR.nruns
    pre = sprintf('r%d_', i);
    t = TR.([pre 'toy']);
    tp = sprintf('toy%d_', t);
    P = toy_problem(T.([tp 'A']), T.([tp 'b']), T.([tp 'D']), T.([tp 'e']), T.([tp 'lam']), strtrim(T.([tp 'phi'])));
    if iscell(runs), rr = runs{i}; else, rr = runs(i); end
    R = run_solver(rr.fn, P, T.([tp 'x0']), rr.opts);
    bad = {};
    if ~strcmp(R.status, statuses{TR.([pre 'status'])}), bad{end + 1} = sprintf('status %s vs %s', R.status, statuses{TR.([pre 'status'])}); end
    for j = 1:numel(cnt)
        if R.(cnt{j}) ~= TR.([pre cnt{j}]), bad{end + 1} = sprintf('%s %d vs %d', cnt{j}, R.(cnt{j}), TR.([pre cnt{j}])); end %#ok<AGROW>
    end
    if R.mu_final ~= TR.([pre 'mu_final']), bad{end + 1} = 'mu_final'; end
    H = TR.([pre 'history']);
    if ~isempty(H) || ~isempty(R.history)
        if ~isequal(size(H), size(R.history)) || any(H(:, 1) ~= R.history(:, 1)) || any(H(:, 4) ~= R.history(:, 4))
            bad{end + 1} = 'history (k or mu)';
        end
    end
    wf = max(wf, abs(R.f_final - TR.([pre 'f_final'])) / max(1, abs(TR.([pre 'f_final']))));
    wx = max(wx, norm(R.x - TR.([pre 'x'])) / max(1, norm(TR.([pre 'x']))));
    if ~isempty(bad)
        nbad = nbad + 1;
        fprintf('  TRACE MISMATCH run %d (toy %d, %s): %s\n', i, t, rr.fn, strjoin(bad, '; '));
    end
end
fprintf('whole runs (report only): %d runs, %d with a different decision somewhere; max rel. diff f_final %.2e, x %.2e\n', ...
    TR.nruns, nbad, wf, wx);
end
