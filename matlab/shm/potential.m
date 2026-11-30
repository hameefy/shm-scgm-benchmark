function P = potential(name, alpha, p)
%POTENTIAL  Potentials phi of Chen and Zhou, (3.1), and |.| (port of images.py, class Potential).
%   P = potential(name, alpha, p) returns a struct with function handles
%     P.phi(t)        phi(|t|)              P.dphi(r)    phi'(r), r >= 0
%     P.d2phi(r)      phi''(r), r >= 0      P.M          weak-convexity modulus -phi''(0+)
%     P.phi_mu(t,mu)  phi + phi'(0+)(s_mu - |.|)        P.dphi_mu(t,mu)  its derivative
%     P.prox(t,c)     proximal mapping of c*phi(|.|) (c*M < 1)
%   name in {'abs','phi1','phi2','phi3'}; phi1 = a r/(1+a r), phi2 = log(1+a r), phi3 = (r+a)^p.
if nargin < 2 || isempty(alpha), alpha = 1.0; end
if nargin < 3 || isempty(p), p = 0.5; end
a = alpha;
P = struct('name', name, 'alpha', alpha, 'p', p);
switch name
    case 'abs'
        P.d0 = 1.0;
        P.phi = @(t) abs(t);
        P.dphi = @(r) ones(size(r));
        P.d2phi = @(r) zeros(size(r));
    case 'phi1'
        P.d0 = alpha;
        P.phi = @(t) a * abs(t) ./ (1 + a * abs(t));
        P.dphi = @(r) a ./ (1 + a * r) .^ 2;
        P.d2phi = @(r) -2.0 * a * a ./ (1 + a * r) .^ 3;
    case 'phi2'
        P.d0 = alpha;
        P.phi = @(t) log1p(a * abs(t));
        P.dphi = @(r) a ./ (1 + a * r);
        P.d2phi = @(r) -a * a ./ (1 + a * r) .^ 2;
    case 'phi3'
        P.d0 = p * alpha ^ (p - 1.0);
        P.phi = @(t) (abs(t) + a) .^ p;
        P.dphi = @(r) p * (r + a) .^ (p - 1.0);
        P.d2phi = @(r) p * (p - 1.0) * (r + a) .^ (p - 2.0);
    otherwise
        error('shm:option', 'unknown potential %s', name);
end
P.M = -P.d2phi(0.0);
d0 = P.d0; phi = P.phi; dphi = P.dphi;
P.phi_mu = @(t, mu) phi(t) + d0 * (huber(t, mu) - abs(t));
P.dphi_mu = @(t, mu) sign(t) .* (dphi(abs(t)) - d0) + d0 * dhuber(t, mu);
P.prox = @(t, c) pot_prox(P, t, c);
end

function y = pot_prox(P, t, c)
%POT_PROX  prox of c*phi(|.|) at t: 0 if |t| <= c phi'(0+); else sign(t) r with r + c phi'(r) = |t|, found by
%monotone Newton from r = |t| (h increasing and convex for phi1-phi3).  Port of Potential.prox.
a = abs(t);
if strcmp(P.name, 'abs')
    y = sign(t) .* max(a - c, 0.0);
    return
end
if c * P.M >= 1.0
    error('shm:option', 'prox: c * modulus >= 1, scalar problem not strongly convex');
end
act = a > c * P.d0;
r = a;
for it = 1:60
    h = r + c * P.dphi(r) - a;
    step = h ./ (1.0 + c * P.d2phi(r));
    r_new = r - step;
    r_new(~act) = 0.0;
    if all(abs(r_new - r) <= 4 * eps * max(1.0, a))
        r = r_new;
        break
    end
    r = r_new;
end
r = min(max(r, 0.0), a);
r(~act) = 0.0;
y = sign(t) .* r;
end
