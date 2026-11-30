function r = d_sub(a, b)
%D_SUB  a - b (fruntime.Dual.__sub__ / __rsub__).
if isscalar(a) && isscalar(b)
    r = a - b;
elseif isscalar(b)
    r = [a(1) - b, a(2:end) - 0.0 * a(2:end)];
elseif isscalar(a)
    r = [a - b(1), 0.0 * b(2:end) - b(2:end)];           % Dual(a, 0*g) - b
else
    r = a - b;
end
end
