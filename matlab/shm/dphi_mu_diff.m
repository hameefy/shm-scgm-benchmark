function out = dphi_mu_diff(pot, t, u, tn, mu)
%DPHI_MU_DIFF  phi_mu(t + u) - phi_mu(t) without cancellation, phi_mu = phi(|.|) + d0 (s_mu - |.|)
%(port of images.py, dphi_mu_diff and dphi_diff).
out = dphi_diff(pot, t, u, tn) + pot.d0 * (dhuber_diff(t, u, tn, mu) - dabs(t, u, tn));
end

function out = dphi_diff(pot, t, u, tn)
a = pot.alpha;
r = abs(t);
dr = dabs(t, u, tn);
switch pot.name
    case 'abs'
        out = dr;
    case 'phi1'
        out = a * dr ./ ((1.0 + a * r) .* (1.0 + a * abs(tn)));
    case 'phi2'
        out = log1p(a * dr ./ (1.0 + a * r));
    otherwise
        out = (r + a) .^ pot.p .* expm1(pot.p * log1p(dr ./ (r + a)));
end
end
