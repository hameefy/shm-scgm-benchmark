function [C, cases] = cost_matrix(T, metric, solvers, mask)
%COST_MATRIX  Cases x solvers matrix of a cost metric for performance profiles (port of analysis.cost_matrix):
%the first non-missing value per (case, solver) (pandas pivot_table, aggfunc 'first'), clipped below at the floor
%of the metric, Inf where the pair is not solved.  Only cases on which every solver of the set was run are kept
%(a family may restrict its solvers; a missing pair is reported by the integrity check, not counted as a failure);
%cases without any value of the metric are dropped (as pivot_table does).  Cases are sorted.
FLOOR = struct('iterations', 1.0, 'nf', 1.0, 'ng', 1.0, 'nfg', 1.0, 'time_wall', 1e-6);
if nargin >= 4 && ~isempty(mask), T = T(mask, :); end
solvers = cellstr(solvers);
cases = unique(T.case_id);
n = numel(cases); m = numel(solvers);
V = NaN(n, m); S = false(n, m); seen = false(n, m); ran = false(n, m);
[ti, ci] = ismember(T.case_id, cases);
[tj, sj] = ismember(T.solver, solvers);
x = T.(metric);
for r = find(ti & tj)'                                 % file order: the first value of a pair wins
    i = ci(r); j = sj(r);
    if ~isempty(T.status{r}), ran(i, j) = true; end
    if isnan(V(i, j)) && ~isnan(x(r)), V(i, j) = x(r); end
    if ~seen(i, j), S(i, j) = T.solved(r); seen(i, j) = true; end
end
fl = 1.0;
if isfield(FLOOR, metric), fl = FLOOR.(metric); end
keep = any(~isnan(V), 2) & all(ran, 2);
C = V;
C(V < fl) = fl;                                        % clip below; NaN stays NaN (pandas clip)
C(~S) = Inf;
C = C(keep, :);
cases = cases(keep);
end
