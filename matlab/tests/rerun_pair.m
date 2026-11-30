function row = rerun_pair(preset, case_id, solver, varargin)
%RERUN_PAIR  Rerun one (case, solver) pair through the benchmark path (run_pair, as run_benchmarks does) in this
%MATLAB session, single-threaded, and print its counts.  Nothing is written.
%   row = rerun_pair('full', 'sp|SP-hill-256-d0.5-abs-l1-s1', 'SHM-FR-W')
%   Option 'DataDir' (default <matlab>/data).
ip = inputParser;
ip.addParameter('DataDir', '');
ip.parse(varargin{:});
root = shm_setup();
data_dir = ip.Results.DataDir;
if isempty(data_dir), data_dir = fullfile(root, 'data'); end
nthr = maxNumCompThreads(1);
cleanup = onCleanup(@() maxNumCompThreads(nthr));
cfg = jsondecode(fileread(fullfile(data_dir, sprintf('config_%s.json', preset))));
cases = as_cell(jsondecode(fileread(fullfile(data_dir, sprintf('cases_%s.json', preset)))));
sdefs = as_cell(cfg.solvers);
ic = find(cellfun(@(c) strcmp(c.case_id, case_id), cases), 1);
is = find(cellfun(@(s) strcmp(s.name, solver), sdefs), 1);
if isempty(ic) || isempty(is)
    error('shm:option', 'case or solver not found in preset %s', preset);
end
row = run_pair(cases{ic}, sdefs{is}, cfg.protocol, cfg.preset, data_dir);
fprintf('MATLAB %s, threads 1: %s / %s\n', version('-release'), case_id, solver);
fprintf('status %s, iterations %d, nf %d, ng %d, mu_final %.6g, gnorm_final %.6g, f_final %.15g, time %.1f s\n', ...
    row.status, row.iterations, row.nf, row.ng, row.mu_final, row.gnorm_final, row.f_final, row.time_wall);
if isfield(row, 'message') && ~isempty(row.message), fprintf('message: %s\n', row.message); end
end

function c = as_cell(s)
if iscell(s), c = s(:).'; else, c = num2cell(s(:).'); end
end
