function [d, br] = hm_direction(start, g, gprev, dprev, y, kind, rho, nu, r, align, restart)
%HM_DIRECTION  Direction (3.2)-(3.3) of the manuscript (port of solvers.py, hm_direction).
%   br is 'steepest', 'spectral' or 'restart'.  beta_HS and beta_DY are undefined when d_{k-1}'y_{k-1} <= 0 (the
%   manuscript's rule; the HM-SCGM code of the smooth paper declares them undefined only for a zero denominator).
%   Ablations: align = false drops the alignment test; restart = 'sd' uses d = -g in the restart branch.
%   Both keep the bounds of Lemma 4.1.
if nargin < 10 || isempty(align), align = true; end
if nargin < 11 || isempty(restart), restart = 'proj'; end
if start
    d = -g; br = 'steepest';
    return
end
beta = beta_value(kind, g, gprev, dprev, y);
ng2 = g' * g;
if ~isempty(beta)
    theta = 1.0 + max(0.0, beta * (g' * dprev) / ng2);
    aligned = (~align) || (g' * gprev < r * ng2);
    if abs(beta) * sqrt(dprev' * dprev) <= rho * sqrt(ng2) && aligned
        d = -theta * g + beta * dprev; br = 'spectral';
        return
    end
end
if strcmp(restart, 'sd')
    d = -g; br = 'restart';
    return
end
p = y;
pn2 = p' * p;
if pn2 == 0.0
    d = -g; br = 'restart';
    return
end
d = -g + nu * (g' * p) / pn2 * p; br = 'restart';
end

function beta = beta_value(kind, g, gprev, dprev, y)
%BETA_VALUE  Conjugate parameter; [] means 'undefined' (denominator <= 0 for HS and DY).
ng2 = gprev' * gprev;
switch kind
    case 'FR'
        beta = (g' * g) / ng2;
    case 'PRP'
        beta = (g' * y) / ng2;
    case {'HS', 'DY'}
        den = dprev' * y;
        if den <= 0.0
            beta = [];
        elseif strcmp(kind, 'HS')
            beta = (g' * y) / den;
        else
            beta = (g' * g) / den;
        end
    otherwise
        error('shm:option', 'unknown conjugate parameter %s', kind);
end
end
