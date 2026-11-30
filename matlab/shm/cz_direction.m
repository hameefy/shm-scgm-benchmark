function [dn, br, info] = cz_direction(g, d, s, y, eps0, rr)
%CZ_DIRECTION  Step 3 of Algorithm 2.2 of Chen and Zhou (2010), as printed (port of solvers.py, cz_direction):
%   d = -g + (g'z/d'z - 2|z|^2 g'd/(d'z)^2) d + (g'd/d'z) z,   z = y + (eps0 |g|^rr + max{0, -s'y/s's}) s.
%   Undefined cases (d'z = 0, non-finite result, no descent direction) fall back to -g ('restart').
%   (d'z)^2 overflowing raises 'shm:overflow', as the Python float power does (status numerical_error).
info = struct();
ss = s' * s;
if ss > 0
    c = max(0.0, -(s' * y) / ss);
else
    c = 0.0;
end
z = y + (eps0 * sqrt(g' * g) ^ rr + c) * s;
dz = d' * z;
info.dz = dz;
info.znorm = sqrt(z' * z);
if dz == 0.0 || ~isfinite(dz)
    dn = -g; br = 'restart';
    return
end
gz = g' * z; gd = g' * d;
dz2 = dz ^ 2;
if ~isfinite(dz2)
    error('shm:overflow', 'OverflowError: (34, ''Result too large'')');
end
dn = -g + (gz / dz - 2.0 * (z' * z) * gd / dz2) * d + (gd / dz) * z;
info.coef_d = gz / dz - 2.0 * (z' * z) * gd / dz2;
info.coef_z = gd / dz;
if ~all(isfinite(dn)) || g' * dn >= 0.0
    dn = -g; br = 'restart';
    return
end
br = 'spectral';
end
