function r = d_plus_fn(a, mu)
%D_PLUS_FN  max(0, .) (fruntime._plus_fn): smoothed for a dual, Python max(0.0, a) for a constant.
if isscalar(a)
    if a > 0, r = a; else, r = 0.0; end
else
    r = d_plus(a, mu);
end
end
