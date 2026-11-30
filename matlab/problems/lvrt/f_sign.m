function r = f_sign(a, b)
%F_SIGN  Fortran SIGN(a, b): |a| if b >= 0, else -|a|.
if b >= 0, r = abs(a); else, r = -abs(a); end
end
