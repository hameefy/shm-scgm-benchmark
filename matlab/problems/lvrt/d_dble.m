function r = d_dble(a)
%D_DBLE  DBLE: a dual is returned unchanged; a constant gives its real part.
if isscalar(a), r = real(a); else, r = a; end
end
