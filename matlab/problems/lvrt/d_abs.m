function r = d_abs(a, mu)
%D_ABS  ABS (fruntime._abs): Huber smoothing for a dual, |a| for a constant.
if isscalar(a), r = abs(a); else, r = d_huber(a, mu); end
end
