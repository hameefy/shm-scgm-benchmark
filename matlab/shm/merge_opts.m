function o = merge_opts(defaults, opts)
%MERGE_OPTS  Override the defaults by opts; an unknown option name is an error (a misspelled parameter can never be
%ignored silently).  The field 'name' is allowed and ignored.  Empty values (JSON null) mean "none": for the
%budgets this is Inf.
o = defaults;
if isempty(opts), return, end
f = fieldnames(opts);
for i = 1:numel(f)
    k = f{i};
    if strcmp(k, 'name'), continue, end
    if ~isfield(defaults, k)
        error('shm:option', 'unknown solver option(s): %s', k);
    end
    v = opts.(k);
    if any(strcmp(k, {'max_nf', 'max_ng'})) && isempty(v)
        v = Inf;
    end
    o.(k) = v;
end
end
