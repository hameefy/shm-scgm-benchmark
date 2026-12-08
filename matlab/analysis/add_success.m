function T = add_success(T, protocol, R)
%ADD_SUCCESS  Success rule (port of analysis.add_success).
%   success_a: certified stopping test within the budgets (column success);
%   success_b: f_final - f_ref <= gap_tol (1 + |f_ref|), f_ref = smallest finite f_final on the case among the
%   solvers protocol.fref_solvers, taken from table R (default: T itself); a case without reference row has
%   f_ref = NaN and fails (b);  solved = success_a and, on protocol.gap_families, success_b.
%   If R has no row of protocol.fref_solvers (preset bwsens: BW-VS variants on cz and sp only), every f_ref is NaN;
%   this affects only the gap families, which such a preset does not contain.
if nargin < 3 || isempty(R), R = T; end
if isfield(protocol, 'fref_solvers') && ~isempty(protocol.fref_solvers)
    R = R(ismember(R.solver, cellstr(protocol.fref_solvers)), :);
end
fr = R.f_final; fr(isinf(fr)) = NaN;
if isempty(fr)                                          % no reference row (e.g. preset bwsens): f_ref = NaN, as pandas
    ids = {}; ref = [];
else
    [g, ids] = findgroups(R.case_id);
    ref = splitapply(@(v) min(v, [], 'omitnan'), fr, g);
end
fin = T.f_final; fin(isinf(fin)) = NaN;
[tf, loc] = ismember(T.case_id, ids);
T.f_ref = NaN(height(T), 1);
T.f_ref(tf) = ref(loc(tf));
T.gap = (fin - T.f_ref) ./ (1.0 + abs(T.f_ref));
T.success_a = T.success;
T.success_b = T.gap <= protocol.gap_tol;                % NaN -> false
use_b = ismember(T.family, cellstr(protocol.gap_families));
T.solved = T.success_a & (T.success_b | ~use_b);
end
