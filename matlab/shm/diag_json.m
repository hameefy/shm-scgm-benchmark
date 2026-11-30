function s = diag_json(varargin)
%DIAG_JSON  Compact JSON record of a line-search failure (diagnostics only).  Arguments: name/value pairs and
%structs (whose fields are added).  Numbers are rounded to 7 significant digits; non-finite numbers become strings.
S = struct();
i = 1;
while i <= numel(varargin)
    a = varargin{i};
    if isstruct(a)
        f = fieldnames(a);
        for j = 1:numel(f), S.(f{j}) = a.(f{j}); end
        i = i + 1;
    else
        S.(a) = varargin{i + 1};
        i = i + 2;
    end
end
f = sort(fieldnames(S));
S = orderfields(S, f);
for j = 1:numel(f)
    v = S.(f{j});
    if isnumeric(v) && isscalar(v)
        if isfinite(v)
            S.(f{j}) = str2double(sprintf('%.6e', v));
        else
            S.(f{j}) = sprintf('%g', v);
        end
    end
end
s = jsonencode(S);
end
