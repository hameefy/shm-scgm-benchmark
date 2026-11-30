function T = analyse_all(out_dir, preset, data_dir, varargin)
%ANALYSE_ALL  Analysis of a run folder from its raw_runs.csv only (port of analysis.analyse_all):
%   tables/runs_with_success.csv, summary_by_solver.csv, failures.csv, per_case_wide.csv, image_quality.csv,
%   integrity.txt; profiles/profile_<tag>_<metric>.pdf/.png/.csv for the named solver sets and per family.
%   preset, data_dir: the exported configuration (config_<preset>.json, cases_<preset>.json) that defines the
%   expected pairs, the protocol (success rule) and the figure options (config.ANALYSIS).
%   Option 'Profiles', false: tables only.
%   Preset 'sens': tables only, plus tables/summary_by_solver_gamma_le2.csv (medians over the cases solved by
%   every grid cell with gamma <= 2; column solved_on_common = how many of those cases the row's cell solves).
%   Option 'SensProfiles', true (sens only, default false): profiles per family of the four cells
%   SHM-FR-W_g<gamma>_e0.5_m1 (eta, mu0 at their defaults), files profile_sens-gamma-<family>_<metric>.*.
ip = inputParser; ip.addParameter('Profiles', true); ip.addParameter('SensProfiles', false); ip.parse(varargin{:});
if nargin < 3 || isempty(data_dir), data_dir = fullfile(shm_setup(), 'data'); end
cfg = jsondecode(fileread(fullfile(data_dir, sprintf('config_%s.json', preset))));
cases = as_cell(jsondecode(fileread(fullfile(data_dir, sprintf('cases_%s.json', preset)))));
sdefs = as_cell(cfg.solvers);
P = cfg.protocol;
raw = load_raw(out_dir);
R = [];
if isfield(P, 'fref_dir') && ~isempty(P.fref_dir)
    rp = fullfile(out_dir, P.fref_dir);
    R = load_raw(rp);
    fprintf('f_ref of criterion (b) taken from %s (solvers: %s)\n', rp, strjoin(cellstr(P.fref_solvers), ', '));
end
T = add_success(raw, P, R);
noref = unique(T.case_id(ismember(T.family, cellstr(P.gap_families)) & isnan(T.f_ref)));
if ~isempty(noref)
    fprintf('WARNING: %d case(s) without reference value f_ref (criterion (b) fails there): %s\n', numel(noref), ...
        strjoin(noref(1:min(5, end)), ', '));
end
tdir = fullfile(out_dir, 'tables');
if ~isfolder(tdir), mkdir(tdir); end
extra = check_pairs(T, cases, sdefs, tdir);
T = T(~ismember(T.key, extra), :);
names = cellfun(@(s) s.name, sdefs, 'UniformOutput', false);
solvers = names(ismember(names, T.solver));
write_csv(T, fullfile(tdir, 'runs_with_success.csv'));
SETS = solver_sets();
write_csv(summary_table(T, solvers, [SETS.img, SETS.cmp]), fullfile(tdir, 'summary_by_solver.csv'));
F = failures_table(T);
if ~isempty(F)
    write_csv(F, fullfile(tdir, 'failures.csv'));
else
    fclose(fopen(fullfile(tdir, 'failures.csv'), 'w'));            % empty file, as pandas writes it
end
write_csv(per_case_wide(T), fullfile(tdir, 'per_case_wide.csv'));
IQ = image_quality_table(T);
if ~isempty(IQ), write_csv(IQ, fullfile(tdir, 'image_quality.csv')); end
if strcmp(cfg.preset, 'sens')
    sens_tables(T, solvers, tdir);
    if ip.Results.SensProfiles
        gp = sens_gamma_set(solvers);
        fams = unique(T.family);
        for i = 1:numel(fams)
            gl = cellfun(@(g) sprintf('$\\gamma = %g$', g), num2cell(sens_gamma(gp)), 'UniformOutput', false);
            if numel(gp) >= 2, plot_profiles(T, gp, cfg.analysis, out_dir, ['sens-gamma-' fams{i}], ...
                    strcmp(T.family, fams{i}), gl); end
        end
    end
    fprintf('analysis written to %s\n', out_dir);
    return
end
if ~ip.Results.Profiles
    fprintf('analysis written to %s\n', out_dir);
    return
end
tags = fieldnames(SETS);
for i = 1:numel(tags)
    ss = SETS.(tags{i});
    ss = ss(ismember(ss, solvers));
    if numel(ss) >= 2, plot_profiles(T, ss, cfg.analysis, out_dir, ['set-' tags{i}], []); end
end
fams = unique(T.family);
for i = 1:numel(fams)
    present = unique(T.solver(strcmp(T.family, fams{i})));
    if any(strcmp(fams{i}, {'cz', 'sp'})), base = SETS.img; else, base = SETS.cmp; end
    fs = base(ismember(base, present) & ismember(base, solvers));
    if numel(fs) >= 2, plot_profiles(T, fs, cfg.analysis, out_dir, fams{i}, strcmp(T.family, fams{i})); end
end
fprintf('analysis written to %s\n', out_dir);
end

function sens_tables(T, solvers, tdir)
%Sensitivity grid: summary with the common set = all cells with gamma <= 2 (cells named ..._g<gamma>_e<eta>_m<mu0>).
g = sens_gamma(solvers);
cs = solvers(g <= 2);
if isempty(cs), return, end
S = summary_table(T, solvers, cs);
S.solved_on_common = zeros(height(S), 1);
fams = unique(S.family);
for f = 1:numel(fams)
    D = T(strcmp(T.family, fams{f}), :);
    cases = unique(D.case_id);
    ok = true(numel(cases), 1);
    for j = 1:numel(cs)
        dj = D(strcmp(D.solver, cs{j}), :);
        if ~any(dj.solved), continue, end                 % as summary_table: cells solving nothing are skipped
        ok = ok & ismember(cases, dj.case_id(dj.solved));
    end
    common = cases(ok);
    for r = find(strcmp(S.family, fams{f}))'
        d = D(strcmp(D.solver, S.solver{r}), :);
        S.solved_on_common(r) = sum(d.solved & ismember(d.case_id, common));
    end
end
write_csv(S, fullfile(tdir, 'summary_by_solver_gamma_le2.csv'));
end

function g = sens_gamma(names)
g = NaN(numel(names), 1);
for i = 1:numel(names)
    t = regexp(names{i}, '_g([\d.]+)_e', 'tokens', 'once');
    if ~isempty(t), g(i) = str2double(t{1}); end
end
end

function gp = sens_gamma_set(solvers)
g = sens_gamma(solvers);
k = ~isnan(g) & contains(solvers(:), '_e0.5_m1') & endsWith(solvers(:), '_m1');
gp = solvers(k);
[~, o] = sort(g(k)); gp = reshape(gp(o), 1, []);             % row, as the named sets
end

function SETS = solver_sets()
%Named comparison sets (analysis.SETS, same order).
SETS = struct();
SETS.cmp = {'SHM-FR-W', 'SHM-FR-A', 'SHM-FR-As', 'SD-W', 'SD-A', 'SD-As', 'CZ-SCG-W', 'CZ-SCG-A', 'ESA-WC'};
SETS.img = {'SHM-FR-W', 'SHM-HS-W', 'SHM-FR-A', 'SHM-FR-As', 'SD-W', 'SD-A', 'SD-As', 'CZ-SCG-W', 'CZ-SCG-A', ...
    'ESA-WC', 'BW-VS'};
SETS.betas = {'SHM-FR-W', 'SHM-HS-W', 'SHM-DY-W', 'SHM-PRP-W', 'SHM-FR-A', 'SHM-HS-A', 'SHM-DY-A', 'SHM-PRP-A'};
SETS.armijo0 = {'SHM-FR-A', 'SHM-HS-A', 'SHM-DY-A', 'SHM-PRP-A', 'SHM-FR-As', 'SHM-HS-As', 'SHM-DY-As', ...
    'SHM-PRP-As', 'SD-A', 'SD-As'};
SETS.ablation = {'SHM-FR-W', 'SHM-FR-W-noalign', 'SHM-FR-W-sdrestart', 'SD-W'};
SETS.czdiag = {'CZ-SCG-A', 'CZ-SCG-A-sdfb', 'CZ-SCG-A-same', 'SHM-FR-A'};
SETS.matched = {'SHM-FR-W', 'SD-W', 'CZ-SCG-W-m', 'CZ-SCG-A-m', 'ESA-WC-m'};
SETS.gamma = {'SHM-FR-W', 'SHM-FR-W-g2', 'SHM-FR-W-g100', 'CZ-SCG-W', 'ESA-WC'};
end

function extra = check_pairs(T, cases, sdefs, tdir)
%Integrity (analysis.check_pairs): every expected (case, solver) pair has exactly one row.
expected = {};
for i = 1:numel(cases)
    for j = 1:numel(sdefs)
        if runs_pair(cases{i}, sdefs{j}), expected{end + 1} = sprintf('%s||%s', cases{i}.case_id, sdefs{j}.name); end %#ok<AGROW>
    end
end
[u, ~, k] = unique(T.key);
cnt = accumarray(k, 1);
missing = sort(setdiff(expected, u));
dupl = sort(u(cnt > 1));
extra = sort(setdiff(u, expected));
fid = fopen(fullfile(tdir, 'integrity.txt'), 'w', 'n', 'UTF-8');
fprintf(fid, ['expected pairs: %d\npresent pairs: %d\nmissing: %d\nduplicated: %d\n' ...
    'not in preset (dropped from the analysis): %d\n'], numel(expected), numel(intersect(u, expected)), ...
    numel(missing), numel(dupl), numel(extra));
tags = {'MISSING', 'DUPLICATED', 'NOT IN PRESET'};
lists = {missing, dupl, extra};
for t = 1:3
    for i = 1:numel(lists{t}), fprintf(fid, '%s %s\n', tags{t}, lists{t}{i}); end
end
fclose(fid);
if ~isempty(missing) || ~isempty(dupl)
    fprintf(['INTEGRITY: %d missing, %d duplicated pairs (see tables/integrity.txt); re-run the same command to ' ...
        'fill missing pairs\n'], numel(missing), numel(dupl));
end
if ~isempty(extra)
    fprintf('INTEGRITY: %d rows of pairs not in the preset are kept in raw_runs.csv and dropped from the analysis\n', ...
        numel(extra));
end
end

function t = runs_pair(c, s)
t = true;
if isfield(s, 'families') && ~isempty(s.families) && ~ismember(c.family, cellstr(s.families))
    t = false;
elseif isfield(c, 'solvers') && ~isempty(c.solvers) && ~ismember(s.name, cellstr(c.solvers))
    t = false;
end
end

function F = failures_table(T)
%One row per line-search failure with the recorded diagnostics (column diag, JSON); columns in order of appearance.
d = T(strcmp(T.status, 'line_search_failure'), :);
if ~ismember('diag', T.Properties.VariableNames), d = d([], :); end     % older files: no diagnostics
recs = {}; cols = {'family', 'case_id', 'solver'};
for r = 1:height(d)
    rec = struct('family', d.family{r}, 'case_id', d.case_id{r}, 'solver', d.solver{r});
    if ~isempty(d.diag{r})
        try
            j = jsondecode(d.diag{r});
            f = fieldnames(j);
            for i = 1:numel(f), rec.(f{i}) = j.(f{i}); end
        catch
            rec.diag_unparsed = d.diag{r};
        end
    end
    f = fieldnames(rec);
    cols = [cols, f(~ismember(f, cols))']; %#ok<AGROW>
    recs{end + 1} = rec; %#ok<AGROW>
end
if isempty(recs), F = table(); return, end
C = cell(numel(recs), numel(cols));
for r = 1:numel(recs)
    for i = 1:numel(cols)
        if isfield(recs{r}, cols{i}), C{r, i} = recs{r}.(cols{i}); else, C{r, i} = NaN; end
    end
end
F = cell2table(C, 'VariableNames', cols);
end

function W = per_case_wide(T)
%Per case and solver: iterations, nf, ng, nfg, time_wall, f_final, status (columns 'metric:solver', sorted).
keep = {'iterations', 'nf', 'ng', 'nfg', 'time_wall', 'f_final', 'status'};
cases = unique(T.case_id);
sv = unique(T.solver);
W = table(cases, 'VariableNames', {'case_id'});
[~, ci] = ismember(T.case_id, cases);
[~, sj] = ismember(T.solver, sv);
for k = 1:numel(keep)
    if strcmp(keep{k}, 'status')
        M = repmat({''}, numel(cases), numel(sv));
        for r = height(T):-1:1, M{ci(r), sj(r)} = T.status{r}; end      % first row wins
    else
        M = NaN(numel(cases), numel(sv));
        x = T.(keep{k});
        for r = height(T):-1:1, if ~isnan(x(r)), M(ci(r), sj(r)) = x(r); end, end
    end
    for j = 1:numel(sv)
        W.(sprintf('%s:%s', keep{k}, sv{j})) = M(:, j);
    end
end
end

function G = image_quality_table(T)
d = T(ismember(T.family, {'cz', 'sp'}) & ~isnan(T.psnr), :);
if isempty(d), G = table(); return, end
[g, fam, sol] = findgroups(d.family, d.solver);
G = table(fam, sol, splitapply(@numel, d.psnr, g), splitapply(@mean, d.psnr, g), ...
    splitapply(@mean, d.iterations, g), splitapply(@mean, d.nf, g), splitapply(@mean, d.time_wall, g), ...
    splitapply(@sum, d.solved, g), 'VariableNames', {'family', 'solver', 'runs', 'mean_psnr', 'mean_iterations', ...
    'mean_nf', 'mean_time', 'solved'});
end

function plot_profiles(T, solvers, A, out_dir, tag, mask, names)
%Profiles as in analysis.plot_profiles: full text width (fig_width in), legend below the axes in legend_ncol
%columns, Armijo-based solvers dashed, log axis in the profile variable t labelled at decades,
%PDF (vector, embedded fonts) + PNG + CSV. names (optional): legend labels, default the solver names.
if nargin < 7 || isempty(names), names = solvers; end
LABEL = struct('iterations', 'iterations', 'nf', 'evaluations of $\tilde f$', ...
    'ng', 'evaluations of $\nabla\tilde f$', 'nfg', 'evaluations of $\tilde f$ and $\nabla\tilde f$', ...
    'time_wall', 'wall time (s)');
pdir = fullfile(out_dir, 'profiles');
if ~isfolder(pdir), mkdir(pdir); end
TAB10 = [31 119 180; 255 127 14; 44 160 44; 214 39 40; 148 103 189; 140 86 75; 227 119 194; 127 127 127; ...
    188 189 34; 23 190 207] / 255;                     % the default colour cycle of the Python figures
PAL = [TAB10; 0 0 0; 0 0 128 / 255];                   % black and navy for the 11th and 12th solver (set img has 11)
metrics = cellstr(A.profile_metrics);
for k = 1:numel(metrics)
    m = metrics{k};
    if strcmp(m, 'nf') && ismember('BW-VS', solvers), continue, end      % BW-VS evaluates no f~
    [C, ~] = cost_matrix(T, m, solvers, mask);
    if isempty(C), continue, end
    taus = [];
    if isfield(A, 'tau_max') && ~isempty(A.tau_max)
        taus = exp(linspace(0, log(A.tau_max), 400))'; taus(1) = 1; taus(end) = A.tau_max;
    end
    [rho, taus] = profile_curves(C, taus);
    tmax = taus(end);
    ncol = A.legend_ncol;
    rows = ceil(numel(solvers) / ncol);
    W = A.fig_width; H = A.fig_height + 0.28 * rows;
    fig = figure('Visible', 'off', 'Units', 'inches', 'Position', [1 1 W H], 'PaperUnits', 'inches', ...
        'PaperSize', [W H], 'PaperPosition', [0 0 W H], 'Color', 'w');
    ax = axes(fig); hold(ax, 'on');
    h = gobjects(1, numel(solvers));
    for s = 1:numel(solvers)
        if contains(solvers{s}, '-A') || startsWith(solvers{s}, 'ESA'), ls = '--'; else, ls = '-'; end
        np = size(PAL, 1);
        if s > np, ls = ':'; end                         % beyond the palette: dotted, so no two curves coincide
        h(s) = stairs(ax, taus, rho(:, s), 'LineWidth', A.line_width, 'LineStyle', ls, ...
            'Color', PAL(mod(s - 1, np) + 1, :), 'DisplayName', names{s});
    end
    if A.log_axis, set(ax, 'XScale', 'log'); xl = [1, tmax * 1.06]; else, xl = [1, tmax * 1.02]; end
    set(ax, 'XLim', xl, 'YLim', [0 1.02], 'FontSize', A.font_size, 'Box', 'on', 'TickLabelInterpreter', 'latex', ...
        'TickDir', 'out', 'LineWidth', 0.6);
    if A.log_axis, ax.XAxis.MinorTick = 'on'; ax.XAxis.MinorTickValues = minor_ticks(xl); end
    grid(ax, 'on'); ax.GridAlpha = 0.15; ax.XMinorGrid = 'off';
    xlabel(ax, sprintf('$t$ (%s)', LABEL.(m)), 'Interpreter', 'latex', 'FontSize', A.font_size);
    ylabel(ax, '$\rho_s(t)$', 'Interpreter', 'latex', 'FontSize', A.font_size);
    lg = legend(ax, h, 'Location', 'southoutside', 'Orientation', 'horizontal', 'NumColumns', ncol, ...
        'FontSize', A.font_size, 'Box', 'off', 'Interpreter', 'latex');
    lg.ItemTokenSize = [20, 18];
    base = fullfile(pdir, sprintf('profile_%s_%s', tag, m));
    exportgraphics(fig, [base '.pdf'], 'ContentType', 'vector', 'Padding', 8);     % 8 pt margin: legend not clipped
    exportgraphics(fig, [base '.png'], 'Resolution', 200, 'Padding', 8);
    close(fig);
    Tc = array2table([taus, rho], 'VariableNames', [{'tau'}, solvers]);
    write_csv(Tc, [base '.csv']);
end
end

function v = minor_ticks(xl)
%Minor ticks 2..9 x 10^k inside the axis limits (log axis).
v = [];
for k = floor(log10(xl(1))):ceil(log10(xl(2)))
    v = [v, (2:9) * 10 ^ k]; %#ok<AGROW>
end
v = v(v > xl(1) & v < xl(2));
end

function C = as_cell(S)
if iscell(S), C = S; else, C = num2cell(S); end
end
