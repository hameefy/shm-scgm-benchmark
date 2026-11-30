function r = f_sqrt(x)
%F_SQRT  math.sqrt / cmath.sqrt of the transpiled lv code: a negative real argument raises (ValueError).
if isreal(x) && x < 0
    error('lv:arith', 'sqrt of a negative number');
end
r = sqrt(x);
end
