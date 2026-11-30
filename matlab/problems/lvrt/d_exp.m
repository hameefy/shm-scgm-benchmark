function r = d_exp(a)
%D_EXP  exp (fruntime._exp): Dual(e, e g); exp overflow gives Inf as in Python.
if isscalar(a), r = exp(a); return, end
e = exp(a(1));
r = [e, e * a(2:end)];
end
