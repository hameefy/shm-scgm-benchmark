function [m, g] = smooth_max(F, J, mu, need_grad)
%SMOOTH_MAX  Recursive smoothing f~_i = f~_{i-1} + p_mu(F_i - f~_{i-1}) of max_i F_i and its gradient
%(Proposition 7.2; port of smoothing.py, smooth_max).  F: values (m x 1), J: rows are the gradients of F_i.
if nargin < 4, need_grad = true; end
m = F(1);
if need_grad, g = J(1, :).'; else, g = []; end
h = mu / 2;
for i = 2:numel(F)
    t = F(i) - m;
    if t >= h
        m = m + t;
        w = 1.0;
    elseif t <= -h
        w = 0.0;
    else
        m = m + (t + h) ^ 2 / (2 * mu);
        w = (t + h) / mu;
    end
    if need_grad && w ~= 0.0
        g = g + w * (J(i, :).' - g);
    end
end
end
