function varargout = csv_io(action, varargin)
%CSV_IO  The raw result file raw_runs.csv, with the columns of the Python controller (controller.FIELDS):
%   csv_io('fields')                    the column names
%   csv_io('append', path, row)         append one row (header first if the file is new); retried if the file is
%                                       locked (e.g. by a sync client), error after 60 tries
%   keys = csv_io('done', path)         keys of the rows already present (resume)
%   s = csv_io('format', v, isint)      one value as Python's csv module writes it: True/False; integer columns as
%                                       integers; floats as the shortest round-trip text with '.0' for integral
%                                       values (Python repr); inf/nan; empty for missing; line breaks -> space
FIELDS = {'key', 'preset', 'family', 'case_id', 'problem', 'n', 'solver', 'status', 'success', 'exit', ...
    'iterations', 'nf', 'ng', 'invalid_f', 'ls_trials', 'restarts', 'spectral', 'thr_reductions', ...
    'safeguard_reductions', 'mu_final', 'gnorm_final', 'f_final', 'psnr', 'time_wall', 'time_cpu', 'timing_runs', ...
    'timing_consistent', 'eps_mu', 'eps_g', 'maxit', 'max_nf', 'timestamp', 'message', 'descent_fallbacks', ...
    'min_cos', 'a0_clipped', 'diag'};
switch action
    case 'fields'
        varargout{1} = FIELDS;
    case 'append'
        append_row(varargin{1}, varargin{2}, FIELDS);
    case 'done'
        varargout{1} = done_keys(varargin{1});
    case 'format'
        varargout{1} = fmt(varargin{1}, varargin{2});
    otherwise
        error('shm:csv', 'unknown action %s', action);
end
end

function append_row(path, row, FIELDS)
INTS = {'n', 'iterations', 'nf', 'ng', 'invalid_f', 'ls_trials', 'restarts', 'spectral', 'thr_reductions', ...
    'safeguard_reductions', 'timing_runs', 'maxit', 'max_nf', 'descent_fallbacks', 'a0_clipped'};
cells = cell(1, numel(FIELDS));
for i = 1:numel(FIELDS)
    if isfield(row, FIELDS{i})
        cells{i} = quote(fmt(row.(FIELDS{i}), ismember(FIELDS{i}, INTS)));
    else
        cells{i} = '';
    end
end
line = strjoin(cells, ',');
for attempt = 1:60
    isnew = ~isfile(path);
    fid = fopen(path, 'a', 'n', 'UTF-8');
    if fid >= 0
        if isnew, fprintf(fid, '%s\r\n', strjoin(FIELDS, ',')); end
        fprintf(fid, '%s\r\n', line);
        fclose(fid);
        return
    end
    pause(0.5);
end
error('shm:csv', 'could not open %s for appending', path);
end

function keys = done_keys(path)
%Keys are the first column; they never contain a comma or a quote, and no value contains a line break.
keys = {};
if ~isfile(path), return, end
L = splitlines(fileread(path));
L = L(2:end);
L = L(~cellfun(@isempty, L));
keys = cellfun(@(s) strtok(s, ','), L, 'UniformOutput', false);
end

function s = fmt(v, isint)
if isempty(v)
    s = '';
elseif islogical(v)
    if v, s = 'True'; else, s = 'False'; end
elseif ischar(v) || isstring(v)
    s = char(v);
    s(s == newline | s == char(13)) = ' ';
elseif isnumeric(v)
    v = double(v);
    if isnan(v), s = 'nan';
    elseif isinf(v), if v > 0, s = 'inf'; else, s = '-inf'; end
    elseif isint, s = sprintf('%d', v);
    else
        for p = 1:17                                  % shortest representation that reads back exactly
            s = sprintf('%.*g', p, v);
            if str2double(s) == v, break, end
        end
        if ~any(ismember(s, '.e')), s = [s '.0']; end % Python repr of an integral float
    end
else
    error('shm:csv', 'cannot format a value of class %s', class(v));
end
end

function s = quote(s)
if any(s == ',') || any(s == '"') || any(s == newline) || any(s == char(13))
    s = ['"' strrep(s, '"', '""') '"'];
end
end
