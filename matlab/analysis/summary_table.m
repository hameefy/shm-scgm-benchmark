function S = summary_table(T, solvers, common_set)
%SUMMARY_TABLE  Per family and solver: cases, solved, failure statuses, medians over the commonly solved cases,
%counters and wins (port of analysis.summary_table, same columns and order).  common_set: the medians
%median_*_common are taken over the cases solved by every solver of this set that is present in the family and
%solves at least one of its cases (empty: all solvers of the family).
ST = {'max_iterations', 'max_function_evaluations', 'line_search_failure', 'numerical_error', 'stalled', ...
    'invalid_initial_point', 'implementation_error'};
MED = {'iterations', 'nf', 'ng', 'nfg', 'time_wall'};
WIN = {'iterations', 'nf', 'nfg', 'time_wall'};
if nargin < 3, common_set = {}; end
rows = {};
fams = unique(T.family);                              % groupby: sorted families
for f = 1:numel(fams)
    fam = fams{f};
    D = T(strcmp(T.family, fam), :);
    sv = solvers(ismember(solvers, D.solver));
    nsolved = cellfun(@(s) sum(D.solved(strcmp(D.solver, s))), sv);
    if isempty(common_set), cand = sv; else, cand = common_set; end
    ref = {};
    for i = 1:numel(cand)
        k = find(strcmp(sv, cand{i}), 1);
        if ~isempty(k) && nsolved(k) > 0 && ~ismember(cand{i}, ref), ref{end + 1} = cand{i}; end %#ok<AGROW>
    end
    if isempty(ref), ref = sv; end
    cases = unique(D.case_id);
    SOL = false(numel(cases), numel(ref));
    seen = false(size(SOL));
    [~, ci] = ismember(D.case_id, cases);
    [tj, sj] = ismember(D.solver, ref);
    for r = find(tj)'
        if ~seen(ci(r), sj(r)), SOL(ci(r), sj(r)) = D.solved(r); seen(ci(r), sj(r)) = true; end
    end
    common = cases(all(SOL, 2));
    first = numel(rows) + 1;
    for i = 1:numel(sv)
        s = sv{i};
        ds = D(strcmp(D.solver, s), :);
        row = struct('family', fam, 'solver', s, 'cases', height(ds), 'solved', sum(ds.solved), ...
            'failed_stopping_rule', sum(~ds.success_a), 'failed_gap_only', sum(ds.success_a & ~ds.solved));
        for k = 1:numel(ST), row.(ST{k}) = sum(strcmp(ds.status, ST{k})); end
        dc = ds(ismember(ds.case_id, common), :);
        for k = 1:numel(MED)
            if height(dc), row.(['median_' MED{k} '_common']) = median(dc.(MED{k}), 'omitnan');
            else, row.(['median_' MED{k} '_common']) = NaN; end
        end
        row.common_cases = numel(common);
        if isempty(common_set), row.common_set = 'all'; else, row.common_set = strjoin(ref, '+'); end
        row.descent_fallbacks = colsum(ds, 'descent_fallbacks');      % 0 if the column is absent (older files)
        row.a0_clipped = colsum(ds, 'a0_clipped');
        row.restart_pct = 100.0 * sum(ds.restarts, 'omitnan') / max(1, sum(ds.iterations, 'omitnan'));
        row.ls_trials_per_iteration = sum(ds.ls_trials, 'omitnan') / max(1, sum(ds.iterations, 'omitnan'));
        row.exit_event = sum(strcmp(ds.exit, 'event'));
        row.exit_current = sum(strcmp(ds.exit, 'current'));
        if ismember('timing_consistent', ds.Properties.VariableNames)
            row.timing_inconsistent = sum(~ds.timing_consistent);
        end
        for k = 1:numel(WIN), row.(['wins_' WIN{k}]) = NaN; end
        rows{end + 1} = row; %#ok<AGROW>
    end
    for k = 1:numel(WIN)                              % wins among all cases of the family
        m = WIN{k};
        ms = sv;
        if strcmp(m, 'nf'), ms = ms(~strcmp(ms, 'BW-VS')); end      % BW-VS evaluates no f~
        [C, ~] = cost_matrix(T, m, ms, strcmp(T.family, fam));
        best = min(C, [], 2);
        for j = 1:numel(ms)
            w = sum(C(:, j) == best & isfinite(best));
            for r = first:numel(rows)
                if strcmp(rows{r}.solver, ms{j}), rows{r}.(['wins_' m]) = w; end
            end
        end
    end
end
S = struct2table([rows{:}]', 'AsArray', true);
end

function v = colsum(d, c)
if ismember(c, d.Properties.VariableNames), v = sum(d.(c), 'omitnan'); else, v = 0; end
end
