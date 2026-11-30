function [rho, taus] = profile_curves(C, taus)
%PROFILE_CURVES  Dolan-More performance profiles (port of analysis.profile_curves and of the tau grid of
%plot_profiles).  C: cases x solvers costs (Inf = not solved).  Without taus, the grid is 400 points from 1 to
%tmax = max(2, largest finite ratio), log-spaced, with the end points set exactly.  rho(t, s) = share of cases with
%ratio <= tau_t; cases solved by nobody stay in the denominator.
best = min(C, [], 2);
if nargin < 2 || isempty(taus)
    b = best; b(b == 0) = NaN;
    R = C ./ b;
    R = R(isfinite(R));
    tmax = 2.0;
    if ~isempty(R), tmax = max(2.0, max(R)); end
    taus = exp(linspace(0, log(tmax), 400))';
    taus(1) = 1.0; taus(end) = tmax;                   % exp(log(tmax)) can fall one ulp below tmax
end
R = C ./ best;
R(~isfinite(best), :) = Inf;
n = size(C, 1);
rho = zeros(numel(taus), size(C, 2));
for s = 1:size(C, 2)
    r = R(:, s);
    for t = 1:numel(taus)
        rho(t, s) = sum(r <= taus(t)) / n;
    end
end
end
