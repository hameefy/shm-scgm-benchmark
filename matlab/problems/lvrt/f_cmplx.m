function z = f_cmplx(a, b)
%F_CMPLX  Fortran CMPLX(a, b).
if nargin < 2, b = 0.0; end
z = complex(a, b);
end
