function write_protocol(out_dir, cfg, workers, cases, data_dir)
%WRITE_PROTOCOL  protocol.txt of a MATLAB run folder (port of protocol.write_protocol): software, hardware,
%threading, every parameter and its source, the resolutions of ambiguities (exported with the configuration) and
%the MATLAB-specific choices.  Written once per folder; each invocation appends a RUN line (run_benchmarks).
L = {'SHM-SCGM benchmark protocol (MATLAB implementation)', repmat('=', 1, 51), '', ...
    sprintf('preset: %s', cfg.preset), ...
    sprintf('MATLAB %s (%s); computer %s', version, version('-release'), computer), ...
    sprintf('processor: %s; physical cores: %d; logical processors: %s', getenv('PROCESSOR_IDENTIFIER'), ...
    feature('numcores'), getenv('NUMBER_OF_PROCESSORS'))};
try
    [~, sys] = memory();
    L{end + 1} = sprintf('physical memory: %.1f GB', sys.PhysicalMemory.Total / 2^30);
catch
end
L = [L, {sprintf(['threading: maxNumCompThreads(1) in the client and on every worker; parallel workers: %d ' ...
    '(process-based pool; one (case, solver) pair per task)'], workers), '', 'PROTOCOL'}];
f = fieldnames(cfg.protocol);
for i = 1:numel(f)
    L{end + 1} = sprintf('  %s = %s', f{i}, jsonencode(cfg.protocol.(f{i}))); %#ok<AGROW>
end
L = [L, {'', 'SOLVERS (name: parameters; source)'}];
S = as_cell(cfg.solvers);
for i = 1:numel(S)
    L{end + 1} = sprintf('  %s: %s; %s', S{i}.name, jsonencode(S{i}.opts), S{i}.source); %#ok<AGROW>
end
L = [L, {'', 'SUITE', ['  ' jsonencode(cfg.suite)], '', 'ANALYSIS', ['  ' jsonencode(cfg.analysis)], '', ...
    'RESOLUTIONS OF AMBIGUITIES AND CHOICES (as in the Python protocol)'}];
R = cfg.resolutions;
for i = 1:numel(R)
    L{end + 1} = ['  - ' R{i}]; %#ok<AGROW>
end
L = [L, {'', 'MATLAB IMPLEMENTATION', ...
    ['  - Same solvers, problems, smoothing, stopping test, budgets and CSV columns as the Python implementation; ' ...
    'cases, solver definitions and image instances (data, noise, starting points) are exported from Python ' ...
    '(tools/export_for_matlab.py), nothing random is regenerated.'], ...
    ['  - Agreement with the Python implementation is checked by fixtures (tests/): directions, problem values ' ...
    'and gradients, and a lockstep replay of every pass of recorded solver runs (identical decisions).  Results of ' ...
    'whole runs can differ case by case from the Python ones, because rounding differences of the two maths ' ...
    'libraries grow along a run.'], ...
    ['  - Luksan-Vlcek problems: MATLAB generated (tools/py2matlab_lv.py) from the Python transpilation of the ' ...
    'Fortran sources; lv19 f~ and gradient by generated forward-mode code with the smoothing rules of the Python ' ...
    'dual numbers; arithmetic errors raised where Python raises them (division by zero, overflow of a power, sqrt ' ...
    'or log of an invalid argument), which the oracle maps to f~ = Inf or a non-finite-gradient status.'], ...
    ['  - Timing: as in the Python protocol (median of timing_repeats calls for runs shorter than timing_short s); ' ...
    'no warm-up call, so the first run of a solver on a worker includes the compilation of the MATLAB code.']}];
L = [L, {'', 'LEVEL-BOUNDEDNESS CHECK (Remark 7.2(b)): smallest singular value of the 1-D blur matrix of the cz family'}];
C = as_cell(cases);
seen = [];
for i = 1:numel(C)
    if ~strcmp(C{i}.family, 'cz') || ismember(C{i}.spec.side, seen), continue, end
    seen(end + 1) = C{i}.spec.side; %#ok<AGROW>
    try
        S = load(fullfile(data_dir, 'instances', C{i}.instance), 'A1');
        sv = min(svd(S.A1));
        L{end + 1} = sprintf(['  side %d: sigma_min = %.3e (A = A1 kron A1 has sigma_min = %.3e; > 0 means full ' ...
            'rank, f level-bounded)'], C{i}.spec.side, sv, sv ^ 2); %#ok<AGROW>
    catch ME
        L{end + 1} = sprintf('  side %d: not computed (%s)', C{i}.spec.side, ME.message); %#ok<AGROW>
    end
end
L{end + 1} = '  sp family: A = I (full rank).';
fid = fopen(fullfile(out_dir, 'protocol.txt'), 'w', 'n', 'UTF-8');
fprintf(fid, '%s\r\n', L{:});
fclose(fid);
fid = fopen(fullfile(out_dir, 'config_snapshot.json'), 'w', 'n', 'UTF-8');
fprintf(fid, '%s', jsonencode(cfg, 'PrettyPrint', true));
fclose(fid);
end

function C = as_cell(S)
if iscell(S), C = S; else, C = num2cell(S); end
end
