function r = d_sqrt(a, mu)
%D_SQRT  SQRT (fruntime._sqrt): for a dual sqrt(v + mu^2) (raises if negative, as math.sqrt), Dual(r, g/(2r)).
if isscalar(a), r = f_sqrt(a); return, end
s = f_sqrt(a(1) + mu ^ 2);
r = [s, a(2:end) / (2 * s)];
end
