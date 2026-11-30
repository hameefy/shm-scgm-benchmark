function r = d_mul(a, b)
%D_MUL  a * b (fruntime.Dual.__mul__: Dual(v*o.v, g*o.v + v*o.g); __rmul__ = __mul__ with the dual as self).
if isscalar(a) && isscalar(b)
    r = a * b;
    return
end
if isscalar(a), t = a; a = b; b = t; end                  % self = the dual operand
if isscalar(b), bg = 0.0 * a(2:end); bv = b; else, bg = b(2:end); bv = b(1); end
r = [a(1) * bv, a(2:end) * bv + a(1) * bg];
end
