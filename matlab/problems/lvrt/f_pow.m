function r = f_pow(a, b)
%F_POW  a ** b with the Python semantics: 0 ** negative raises (ZeroDivisionError); a finite result of finite
%operands that overflows raises (OverflowError); negative ** non-integer gives the principal complex value.
if a == 0 && real(b) < 0
    error('lv:arith', 'zero to a negative power');
end
r = a ^ b;
if all(isfinite([a, b])) && ~all(isfinite(r))
    error('lv:arith', 'overflow in power');
end
end
