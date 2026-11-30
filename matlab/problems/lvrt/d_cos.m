function r = d_cos(a)
%D_COS  cos: Dual(cos v, -sin(v) g).
if isscalar(a), r = cos(a); return, end
r = [cos(a(1)), (-sin(a(1))) * a(2:end)];
end
