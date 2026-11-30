function r = f_log(x)
%F_LOG  math.log of the transpiled lv code: a real argument <= 0 raises (ValueError); complex raises too.
if ~isreal(x) || x <= 0
    error('lv:arith', 'log of a non-positive number');
end
r = log(x);
end
