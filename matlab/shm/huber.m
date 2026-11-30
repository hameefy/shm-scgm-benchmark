function s = huber(t, mu)
%HUBER  s_mu(t) = |t| for |t| > mu/2, t^2/mu + mu/4 otherwise (Section 7.1; port of smoothing.py).
a = abs(t);
s = t .* t / mu + mu / 4;
m = a > mu / 2;
s(m) = a(m);
end
