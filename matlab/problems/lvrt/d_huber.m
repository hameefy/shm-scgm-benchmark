function r = d_huber(t, mu)
%D_HUBER  Smoothed |t| of a dual (fruntime._huber): |v| > mu/2: Dual(s v, s g); else Dual(v^2/mu + mu/4, (2v/mu) g).
v = t(1);
if abs(v) > mu / 2
    if v > 0, s = 1.0; else, s = -1.0; end
    r = [s * v, s * t(2:end)];
else
    r = [v * v / mu + mu / 4, (2 * v / mu) * t(2:end)];
end
end
