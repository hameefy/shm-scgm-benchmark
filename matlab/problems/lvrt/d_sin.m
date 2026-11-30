function r = d_sin(a)
%D_SIN  sin: Dual(sin v, cos(v) g).
if isscalar(a), r = sin(a); return, end
r = [sin(a(1)), cos(a(1)) * a(2:end)];
end
