function m = d_max(mu, varargin)
%D_MAX  MAX over the arguments (fruntime._max, folded left with _max2): duals by the plus-function recursion
%a + p_mu(b - a); a constant first argument uses b + p_mu(a - b) (the lv19 #22 fix, same function, no rounding
%loss); constants only: Python max.
m = varargin{1};
for i = 2:numel(varargin)
    b = varargin{i};
    if isscalar(m) && isscalar(b)
        if b > m, m = b; end
    elseif isscalar(m)
        m = d_add(b, d_plus(d_sub([m, 0.0 * b(2:end)], b), mu));
    else
        if isscalar(b), b = [b, 0.0 * m(2:end)]; end
        m = d_add(m, d_plus(d_sub(b, m), mu));
    end
end
end
