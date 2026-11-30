function r = f_div(a, b)
%F_DIV  a / b with the Python semantics of the transpiled lv code: division by zero raises an error (Python:
%ZeroDivisionError, also for NaN / 0 and complex / 0); the oracle maps it to f~ = Inf or a gradient error.
if b == 0
    error('lv:arith', 'division by zero');
end
r = a / b;
end
