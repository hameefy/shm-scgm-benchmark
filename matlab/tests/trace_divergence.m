function trace_divergence(runs_to_show)
%TRACE_DIVERGENCE  For the given fixture runs, print the relative difference of f~ and ||g|| between MATLAB and
%Python along the history, and the first iteration at which the smoothing levels differ (diagnostics only).
root = shm_setup();
fx = fullfile(root, 'tests', 'fixtures');
T = load(fullfile(fx, 'toy.mat'));
TR = load(fullfile(fx, 'traces.mat'));
runs = jsondecode(fileread(fullfile(fx, 'runs.json')));
for i = runs_to_show
    pre = sprintf('r%d_', i);
    t = TR.([pre 'toy']); tp = sprintf('toy%d_', t);
    P = toy_problem(T.([tp 'A']), T.([tp 'b']), T.([tp 'D']), T.([tp 'e']), T.([tp 'lam']), strtrim(T.([tp 'phi'])));
    if iscell(runs), rr = runs{i}; else, rr = runs(i); end
    R = run_solver(rr.fn, P, T.([tp 'x0']), rr.opts);
    H = TR.([pre 'history']); M = R.history;
    n = min(size(H, 1), size(M, 1));
    rf = abs(M(1:n, 2) - H(1:n, 2)) ./ max(1, abs(H(1:n, 2)));
    rg = abs(M(1:n, 3) - H(1:n, 3)) ./ max(1e-300, abs(H(1:n, 3)));
    kmu = find(M(1:n, 4) ~= H(1:n, 4), 1);
    fprintf('run %d (%s): first k with different mu: %s\n', i, rr.fn, mat2str(kmu));
    for k = [1 2 3 5 10 20 40 60 80 100 150 200]
        if k <= n
            fprintf('   k=%3d  rel diff f %.2e  ||g|| %.2e  (mu %.3g / %.3g)\n', k - 1, rf(k), rg(k), M(k, 4), H(k, 4));
        end
    end
end
end
