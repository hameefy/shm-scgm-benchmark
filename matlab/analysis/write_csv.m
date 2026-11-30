function write_csv(T, path)
%WRITE_CSV  Write a table as pandas' to_csv does: full round-trip precision (writetable keeps 15 digits), logical as
%True/False, NaN as an empty field, Inf as inf; numeric columns whose finite values are all integral are written
%as integers; text quoted when it contains a comma, a quote or a line break.
names = T.Properties.VariableNames;
n = height(T);
cols = cell(n, numel(names));
for j = 1:numel(names)
    v = T.(names{j});
    if islogical(v)
        s = repmat({'False'}, n, 1); s(v) = {'True'};
    elseif isnumeric(v)
        v = double(v);
        fin = v(isfinite(v));
        isint = all(fin == fix(fin)) && all(abs(fin) < 1e15);
        s = cell(n, 1);
        for i = 1:n
            if isnan(v(i)), s{i} = '';
            else, s{i} = csv_io('format', v(i), isint);
            end
        end
    elseif iscell(v)
        s = cellfun(@as_text, v, 'UniformOutput', false);
    else
        s = cellstr(string(v));
    end
    cols(:, j) = cellfun(@quote, s, 'UniformOutput', false);
end
fid = fopen(path, 'w', 'n', 'UTF-8');
fprintf(fid, '%s\n', strjoin(cellfun(@quote, names, 'UniformOutput', false), ','));
for i = 1:n
    fprintf(fid, '%s\n', strjoin(cols(i, :), ','));
end
fclose(fid);
end

function s = as_text(x)
if ischar(x) || isstring(x), s = char(x);
elseif islogical(x), if x, s = 'True'; else, s = 'False'; end
elseif isnumeric(x) && isscalar(x), if isnan(x), s = ''; else, s = csv_io('format', double(x), false); end
else, s = jsonencode(x);
end
end

function s = quote(s)
if any(s == ',') || any(s == '"') || any(s == newline) || any(s == char(13))
    s = ['"' strrep(s, '"', '""') '"'];
end
end
