function ok = check_pipeline(workers)
%CHECK_PIPELINE  Self-check of the MATLAB controller on the tiny configuration of the Python self-check "full
%pipeline on a tiny configuration in a temporary folder": preset smoke (exported to tests/fixtures/smoke), solvers
%SHM-FR-W and SD-W, maxit = 60, max_nf = max_ng = 2000, temporary folders deleted afterwards.  Checks:
%   (1) every pair gives one row, with the columns of the Python controller;
%   (2) resume: a second invocation runs nothing;
%   (3) a run with `workers` parallel workers (default 2) gives the same keys and the same status, iterations,
%       nf and ng as the serial run (one thread per worker, deterministic solvers);
%   (4) protocol.txt holds the RUN lines and the solver definitions of each invocation;
%   (5) the analysis at the end of an invocation writes the tables and the profiles.
if nargin < 1, workers = 2; end
root = shm_setup();
src = fullfile(root, 'tests', 'fixtures', 'smoke');
data = tempname; out1 = tempname; out2 = tempname;
cleaner = onCleanup(@() cellfun(@(d) rmdir_quiet(d), {data, out1, out2}));
mkdir(data);
copyfile(fullfile(src, '*'), data);
cfg = jsondecode(fileread(fullfile(data, 'config_smoke.json')));
cfg.protocol.maxit = 60; cfg.protocol.max_nf = 2000; cfg.protocol.max_ng = 2000;
fid = fopen(fullfile(data, 'config_smoke.json'), 'w', 'n', 'UTF-8'); fprintf(fid, '%s', jsonencode(cfg)); fclose(fid);
sol = {'SHM-FR-W', 'SD-W'};
run_benchmarks('smoke', out1, 'DataDir', data, 'Solvers', sol, 'Workers', 1, 'Analyse', false);
T1 = read_raw(fullfile(out1, 'raw_runs.csv'));
cases = jsondecode(fileread(fullfile(data, 'cases_smoke.json')));
ok1 = height(T1) == numel(cases) * numel(sol) && isequal(T1.Properties.VariableNames, csv_io('fields'));
run_benchmarks('smoke', out1, 'DataDir', data, 'Solvers', sol, 'Workers', 1);      % resume (with the analysis)
ok2 = height(read_raw(fullfile(out1, 'raw_runs.csv'))) == height(T1);
run_benchmarks('smoke', out2, 'DataDir', data, 'Solvers', sol, 'Workers', workers, 'Analyse', false);
T2 = read_raw(fullfile(out2, 'raw_runs.csv'));
T1 = sortrows(T1, 'key'); T2 = sortrows(T2, 'key');
ok3 = isequal(T1.key, T2.key) && isequal(T1.status, T2.status) && isequal(T1.iterations, T2.iterations) && ...
    isequal(T1.nf, T2.nf) && isequal(T1.ng, T2.ng);
P = fileread(fullfile(out1, 'protocol.txt'));
ok5 = isfile(fullfile(out1, 'tables', 'summary_by_solver.csv')) && isfile(fullfile(out1, 'profiles', 'profile_lv06_nfg.pdf'));
ok4 = numel(strfind(P, 'RUN ')) == 2 && contains(P, 'SHM-FR-W: {') && contains(P, 'RESOLUTIONS OF AMBIGUITIES');
fprintf(['pipeline: (1) rows %d, columns as in Python: %d; (2) resume runs nothing: %d; (3) %d workers = serial: %d; ' ...
    '(4) protocol: %d; (5) analysis tables and profiles: %d\n'], height(T1), ok1, ok2, workers, ok3, ok4, ok5);
fprintf('  statuses: %s\n', strjoin(unique(T1.status)', ', '));
ok = ok1 && ok2 && ok3 && ok4 && ok5;
end

function T = read_raw(path)
opts = detectImportOptions(path, 'Delimiter', ',', 'VariableNamingRule', 'preserve', 'TextType', 'char');
opts = setvartype(opts, {'key', 'status', 'solver', 'case_id'}, 'char');
T = readtable(path, opts);
end

function rmdir_quiet(d)
if isfolder(d), rmdir(d, 's'); end
end
