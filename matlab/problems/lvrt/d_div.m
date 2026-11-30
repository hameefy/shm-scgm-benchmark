function r = d_div(a, b)
%D_DIV  a / b (fruntime.Dual.__truediv__ / __rtruediv__); division by a zero value raises as in Python.
if isscalar(a) && isscalar(b)
    r = f_div(a, b);
    return
end
if isscalar(a), av = a; ag = 0.0 * b(2:end); else, av = a(1); ag = a(2:end); end
if isscalar(b), bv = b; bg = 0.0 * a(2:end); else, bv = b(1); bg = b(2:end); end
v = f_div(av, bv);
r = [v, (ag * bv - av * bg) / (bv * bv)];
end
