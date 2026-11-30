function s = dhuber(t, mu)
%DHUBER  s_mu'(t) = sign(t) for |t| > mu/2, 2 t/mu otherwise.
s = 2 * t / mu;
m = abs(t) > mu / 2;
s(m) = sign(t(m));
end
