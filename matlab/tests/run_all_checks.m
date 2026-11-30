function ok = run_all_checks(workers)
%RUN_ALL_CHECKS  All checks of the MATLAB implementation against the fixtures of the Python implementation, and the
%pipeline self-check (tiny configuration in temporary folders).  workers: parallel workers of the pipeline check
%(default 2; 1 if the Parallel Computing Toolbox is not installed).  Prints one line per check and the total.
if nargin < 1
    workers = 2;
    if ~license('test', 'Distrib_Computing_Toolbox') || isempty(ver('parallel')), workers = 1; end
end
shm_setup();
names = {'directions (and whole runs, report only)', 'image problems', 'lv06 problems', 'lv19 problems', ...
    'replay: toy problems', 'replay: image problems', 'replay: lv06', 'replay: lv19', 'pipeline'};
f = {@check_core_against_python, @check_images_against_python, @check_lv06_against_python, ...
    @check_lv19_against_python, @() check_replay_against_python(false, 'toy'), ...
    @() check_replay_against_python(false, 'images'), @() check_replay_against_python(false, 'lv06'), ...
    @() check_replay_against_python(false, 'lv19'), @() check_pipeline(workers)};
r = false(1, numel(f));
for i = 1:numel(f)
    fprintf('\n=== %s\n', names{i});
    try
        r(i) = f{i}();
    catch ME
        fprintf('ERROR: %s\n', ME.message);
    end
end
fprintf('\nSUMMARY\n');
for i = 1:numel(f)
    if r(i), s = 'PASS'; else, s = 'FAIL'; end
    fprintf('  %s  %s\n', s, names{i});
end
ok = all(r);
fprintf('%d checks, %d failed\n', numel(r), sum(~r));
end
