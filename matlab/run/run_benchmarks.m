function run_benchmarks(preset, out_dir, varargin)
%RUN_BENCHMARKS  Driver of the MATLAB benchmark (port of main_run_benchmarks.py and controller.run_suite).
%   run_benchmarks(preset, out_dir)                      all pairs of the exported preset, one worker
%   run_benchmarks(..., 'Workers', N)                    N parallel workers (process-based pool), one thread each
%   run_benchmarks(..., 'Solvers', {...})                only these solvers
%   run_benchmarks(..., 'Exclude', {...})                not these solvers now (run later with the same out_dir)
%   run_benchmarks(..., 'Families', {'lv06', ...})       only these families
%   run_benchmarks(..., 'DataDir', dir)                  exported configuration (default: <matlab>/data)
%   run_benchmarks(..., 'Analyse', false)                no analysis at the end (default: tables and profiles)
%Reads data_dir/config_<preset>.json, cases_<preset>.json and instances/ (tools/export_for_matlab.py).  One row per
%(case, solver) pair is appended to out_dir/raw_runs.csv as soon as the pair is finished (columns as in Python);
%a rerun with the same out_dir resumes (pairs whose key is present are skipped).  protocol.txt is written once and
%each invocation appends its RUN line and the solver definitions it uses.
root = shm_setup();
ip = inputParser;
ip.addParameter('Workers', 1);
ip.addParameter('Solvers', {});
ip.addParameter('Exclude', {});
ip.addParameter('Families', {});
ip.addParameter('DataDir', fullfile(root, 'data'));
ip.addParameter('Analyse', true);
ip.parse(varargin{:});
a = ip.Results;
data_dir = a.DataDir;
cfg = jsondecode(fileread(fullfile(data_dir, sprintf('config_%s.json', preset))));
cases = as_cell(jsondecode(fileread(fullfile(data_dir, sprintf('cases_%s.json', preset)))));
sdefs = as_cell(cfg.solvers);
names = cellfun(@(s) s.name, sdefs, 'UniformOutput', false);
bad = setdiff([cellstr(a.Solvers), cellstr(a.Exclude)], names);
if ~isempty(bad)
    error('shm:option', 'unknown solver(s): %s', strjoin(bad, ', '));
end
if ~isempty(a.Solvers), sdefs = sdefs(ismember(names, a.Solvers)); end
if ~isempty(a.Exclude)
    names = cellfun(@(s) s.name, sdefs, 'UniformOutput', false);
    sdefs = sdefs(~ismember(names, a.Exclude));
end
if ~isempty(a.Families)
    cases = cases(cellfun(@(c) ismember(c.family, cellstr(a.Families)), cases));
end
if ~isfolder(out_dir), mkdir(out_dir); end
if ~isfile(fullfile(out_dir, 'protocol.txt'))
    write_protocol(out_dir, cfg, a.Workers, cases, data_dir);
end
fid = fopen(fullfile(out_dir, 'protocol.txt'), 'a', 'n', 'UTF-8');
fprintf(fid, '\r\nRUN %s: families=%s solvers=%s workers=%d (MATLAB %s)\r\n', ...
    char(datetime('now', 'Format', 'yyyy-MM-dd''T''HH:mm:ss')), joined(a.Families), joined(a.Solvers), a.Workers, ...
    version('-release'));
if ~isempty(a.Exclude), fprintf(fid, 'EXCLUDED (run later): %s\r\n', strjoin(cellstr(a.Exclude), ', ')); end
fprintf(fid, '  solver definitions of this invocation:\r\n');
for i = 1:numel(sdefs)
    fprintf(fid, '    %s: %s; %s\r\n', sdefs{i}.name, jsonencode(sdefs{i}.opts), sdefs{i}.source);
end
fclose(fid);
raw = fullfile(out_dir, 'raw_runs.csv');
done = csv_io('done', raw);
tasks = {};
for i = 1:numel(cases)
    for j = 1:numel(sdefs)
        key = sprintf('%s||%s', cases{i}.case_id, sdefs{j}.name);
        if runs_pair(cases{i}, sdefs{j}) && ~ismember(key, done)
            tasks{end + 1} = {cases{i}, sdefs{j}}; %#ok<AGROW>
        end
    end
end
fprintf('cases: %d, solvers: %d, pairs to run: %d (already done: %d)\n', numel(cases), numel(sdefs), numel(tasks), ...
    numel(done));
t0 = tic;
P = cfg.protocol;
if a.Workers <= 1
    for i = 1:numel(tasks)
        row = run_pair(tasks{i}{1}, tasks{i}{2}, P, cfg.preset, data_dir);
        csv_io('append', raw, row);
        report(i, numel(tasks), row);
    end
else
    pool = gcp('nocreate');
    if isempty(pool) || pool.NumWorkers ~= a.Workers || ~isa(pool, 'parallel.ProcessPool')
        delete(pool);
        pool = parpool('Processes', a.Workers);
    end
    wait(parfevalOnAll(pool, @addpath, 0, root));
    wait(parfevalOnAll(pool, @shm_setup, 1));                 % paths and maxNumCompThreads(1) on every worker
    F(numel(tasks)) = parallel.FevalFuture;
    for i = 1:numel(tasks)
        F(i) = parfeval(pool, @run_pair, 1, tasks{i}{1}, tasks{i}{2}, P, cfg.preset, data_dir);
    end
    for i = 1:numel(tasks)
        try
            [idx, row] = fetchNext(F);
        catch ME                                              % a worker failure outside run_pair
            idx = find(arrayfun(@(f) strcmp(f.State, 'finished') && ~isempty(f.Error) && ~f.Read, F), 1);
            if isempty(idx), rethrow(ME); end
            F(idx).fetchOutputs('UniformOutput', false);
            c = tasks{idx}{1}; s = tasks{idx}{2};
            row = struct('key', sprintf('%s||%s', c.case_id, s.name), 'preset', cfg.preset, 'family', c.family, ...
                'case_id', c.case_id, 'solver', s.name, 'status', 'implementation_error', 'success', false, ...
                'message', ME.message);
        end
        csv_io('append', raw, row);
        report(i, numel(tasks), row);
    end
end
fprintf('finished in %.1f s\n', toc(t0));
if a.Analyse
    analyse_all(out_dir, preset, data_dir);              % tables and profiles from raw_runs.csv (as in Python)
end
end

function t = runs_pair(c, s)
%Port of suite.runs_pair: a solver may be restricted to families, an image family to a list of solvers.
t = true;
if isfield(s, 'families') && ~isempty(s.families) && ~ismember(c.family, cellstr(s.families))
    t = false;
elseif isfield(c, 'solvers') && ~isempty(c.solvers) && ~ismember(s.name, cellstr(c.solvers))
    t = false;
end
end

function report(i, n, row)
it = 0;
if isfield(row, 'iterations') && ~isempty(row.iterations), it = row.iterations; end
fprintf('[%d/%d] %s %s -> %s (%d it)\n', i, n, row.case_id, row.solver, row.status, it);
end

function s = joined(c)
if isempty(c), s = 'all'; else, s = strjoin(cellstr(c), ' '); end
end

function C = as_cell(S)
if iscell(S), C = S; else, C = num2cell(S); end
end
