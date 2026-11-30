function out = dhuber_diff(t, u, tn, mu)
%DHUBER_DIFF  s_mu(t + u) - s_mu(t) without cancellation (port of images.py, dhuber_diff): both points in the
%quadratic part: u (2 t + u)/mu; both outside: dabs; one in each part: the direct difference (both values are of
%size mu/2).
qt = abs(t) <= mu / 2;
qn = abs(tn) <= mu / 2;
out = huber(tn, mu) - huber(t, mu);
both = qt & qn;
out(both) = u(both) .* (2.0 * t(both) + u(both)) / mu;
outside = ~qt & ~qn;
da = dabs(t, u, tn);
out(outside) = da(outside);
end
