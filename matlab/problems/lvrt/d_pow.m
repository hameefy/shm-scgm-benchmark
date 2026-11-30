function r = d_pow(a, p)
%D_POW  a ** p (fruntime.Dual.__pow__ / __rpow__): dual ** dual is unsupported; dual ** c with c integer-valued
%uses the integer power; c ** dual = Dual(c^v, c^v log(c) g).
if isscalar(a) && isscalar(p)
    r = f_pow(a, p);
elseif isscalar(p)
    if p == 0
        r = [1.0, 0.0 * a(2:end)];
    else
        r = [f_pow(a(1), p), (p * f_pow(a(1), p - 1)) * a(2:end)];
    end
elseif isscalar(a)
    e = f_pow(a, p(1));
    r = [e, (e * f_log(a)) * p(2:end)];
else
    error('lv:unsupported', 'Dual ** Dual');
end
end
