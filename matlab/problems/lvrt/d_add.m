function r = d_add(a, b)
%D_ADD  a + b for the forward-mode lv19 code: a dual is the row [v, grad v], a constant a scalar.  Same operation
%order as fruntime.Dual (a constant c is promoted to Dual(c, 0*g) of the other operand).
if isscalar(a) && isscalar(b)
    r = a + b;
elseif isscalar(b)
    r = [a(1) + b, a(2:end) + 0.0 * a(2:end)];
elseif isscalar(a)
    r = [b(1) + a, b(2:end) + 0.0 * b(2:end)];           % __radd__ = b.__add__(a)
else
    r = a + b;
end
end
