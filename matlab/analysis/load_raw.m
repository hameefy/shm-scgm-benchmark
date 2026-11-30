function T = load_raw(out_dir)
%LOAD_RAW  raw_runs.csv of a run folder (MATLAB or Python) as a table (port of analysis.load): text columns as
%char, success and timing_consistent as logical (True/1), nfg = nf + ng (cost measure of the paper).
path = fullfile(out_dir, 'raw_runs.csv');
opts = detectImportOptions(path, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
txt = {'key', 'preset', 'family', 'case_id', 'problem', 'solver', 'status', 'exit', 'timestamp', 'message', 'diag', ...
    'success', 'timing_consistent'};
txt = intersect(txt, opts.VariableNames, 'stable');
opts = setvartype(opts, txt, 'char');
num = setdiff(opts.VariableNames, txt, 'stable');
opts = setvartype(opts, num, 'double');
T = readtable(path, opts);
T.success = truthy(T.success);
if ismember('timing_consistent', T.Properties.VariableNames)
    T.timing_consistent = truthy(T.timing_consistent);
end
T.nfg = T.nf + T.ng;
end

function b = truthy(c)
b = ismember(lower(strtrim(c)), {'true', '1'});
end
