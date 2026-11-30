function r = d_plus(t, mu)
%D_PLUS  Smoothed max(0, t) of a dual (fruntime._plus).
v = t(1);
if v >= mu / 2
    r = t;
elseif v <= -mu / 2
    r = [0.0, 0.0 * t(2:end)];
else
    r = [(v + mu / 2) ^ 2 / (2 * mu), ((v + mu / 2) / mu) * t(2:end)];
end
end
