function S = compare_implementations(dir_a, dir_b, preset, data_dir, out_dir, labels)
%COMPARE_IMPLEMENTATIONS  Compare two run folders of the same preset, e.g. MATLAB and Python (report only; no
%pass/fail criterion).  Each folder is evaluated with
%its own success rule (add_success with its own f_ref).  Written to out_dir:
%   compare_pairs.csv   one row per pair present in both: status, solved, iterations, nf, ng, nfg, f_final, time
%   compare_by_solver.csv   per family and solver: pairs, solved in A / in B / in both / in exactly one, equal
%                       status, medians of the ratios A/B of iterations, nfg and wall time on the pairs solved by both
%   compare_fref.csv    per case of the gap families: f_ref in A and in B and their relative difference
%   compare_summary.txt totals
%labels: names of the two folders in the output (default {'A', 'B'}).
if nargin < 4 || isempty(data_dir), data_dir = fullfile(shm_setup(), 'data'); end
if nargin < 6 || isempty(labels), labels = {'A', 'B'}; end
cfg = jsondecode(fileread(fullfile(data_dir, sprintf('config_%s.json', preset))));
P = cfg.protocol;
A = add_success(load_raw(dir_a), P);
B = add_success(load_raw(dir_b), P);
if ~isfolder(out_dir), mkdir(out_dir); end
[keys, ia, ib] = intersect(A.key, B.key, 'stable');
A = A(ia, :); B = B(ib, :);
X = table(keys, A.family, A.case_id, A.solver, A.status, B.status, A.solved, B.solved, 'VariableNames', ...
    {'key', 'family', 'case_id', 'solver', ['status_' labels{1}], ['status_' labels{2}], ['solved_' labels{1}], ...
    ['solved_' labels{2}]});
M = {'iterations', 'nf', 'ng', 'nfg', 'f_final', 'time_wall'};
for k = 1:numel(M)
    X.([M{k} '_' labels{1}]) = A.(M{k});
    X.([M{k} '_' labels{2}]) = B.(M{k});
end
write_csv(X, fullfile(out_dir, 'compare_pairs.csv'));
[g, fam, sol] = findgroups(A.family, A.solver);
rows = {};
for i = 1:max(g)
    k = g == i;
    sa = A.solved(k); sb = B.solved(k);
    both = sa & sb;
    r = struct('family', fam{i}, 'solver', sol{i}, 'pairs', sum(k), ['solved_' labels{1}], sum(sa), ...
        ['solved_' labels{2}], sum(sb), 'solved_both', sum(both), ['solved_only_' labels{1}], sum(sa & ~sb), ...
        ['solved_only_' labels{2}], sum(~sa & sb), 'status_equal', sum(strcmp(A.status(k), B.status(k))));
    for m = {'iterations', 'nfg', 'time_wall'}
        a = A.(m{1})(k); b = B.(m{1})(k);
        q = a(both) ./ b(both);
        r.(['median_ratio_' m{1}]) = median(q(isfinite(q)), 'omitnan');
    end
    rows{end + 1} = r; %#ok<AGROW>
end
BS = struct2table([rows{:}]', 'AsArray', true);
write_csv(BS, fullfile(out_dir, 'compare_by_solver.csv'));
gf = cellstr(P.gap_families);
ca = unique(A.case_id(ismember(A.family, gf)));
fa = NaN(numel(ca), 1); fb = fa;
for i = 1:numel(ca)
    fa(i) = A.f_ref(find(strcmp(A.case_id, ca{i}), 1));
    fb(i) = B.f_ref(find(strcmp(B.case_id, ca{i}), 1));
end
FR = table(ca, fa, fb, abs(fa - fb) ./ (1 + abs(fb)), 'VariableNames', {'case_id', ['f_ref_' labels{1}], ...
    ['f_ref_' labels{2}], 'difference_rel'});
write_csv(FR, fullfile(out_dir, 'compare_fref.csv'));
S = struct('pairs_common', numel(keys), 'only_in_A', numel(setdiff(load_keys(dir_a), keys)), ...
    'only_in_B', numel(setdiff(load_keys(dir_b), keys)), 'solved_A', sum(A.solved), 'solved_B', sum(B.solved), ...
    'solved_both', sum(A.solved & B.solved), 'status_equal', sum(strcmp(A.status, B.status)), ...
    'fref_max_rel_difference', max([FR.difference_rel; 0]));
fid = fopen(fullfile(out_dir, 'compare_summary.txt'), 'w', 'n', 'UTF-8');
fprintf(fid, 'A = %s (%s)\nB = %s (%s)\npreset %s\n', labels{1}, dir_a, labels{2}, dir_b, preset);
f = fieldnames(S);
for i = 1:numel(f), fprintf(fid, '%s: %g\n', f{i}, S.(f{i})); end
fclose(fid);
fprintf('compare: %d common pairs; solved %s %d, %s %d, both %d; equal status %d; f_ref max rel. difference %.2e\n', ...
    S.pairs_common, labels{1}, S.solved_A, labels{2}, S.solved_B, S.solved_both, S.status_equal, ...
    S.fref_max_rel_difference);
end

function k = load_keys(d)
T = load_raw(d);
k = T.key;
end
