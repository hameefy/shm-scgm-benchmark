function [a, ok, ga, fa, t, info] = weak_wolfe(orc, x, d, mu, f0, gd0, delta, sigma, a0, max_trials)
%WEAK_WOLFE  Weak Wolfe search by doubling then bisection from the trial step a0 (port of linesearch.py).
%   (W1) is tested on the difference f~(x + a d) - f~(x): termwise when the problem provides ft_diff, otherwise as
%   fa <= f0 + delta a g'd.  When the trial limit is reached the search FAILS (ok = false) and no step is proposed.
%   ga is grad f~(x + a d, mu), computed for the curvature test.  info: first and last trial, last difference,
%   right-hand side of the last trial (diagnostics only).
if nargin < 9 || isempty(a0), a0 = 1.0; end
if nargin < 10 || isempty(max_trials), max_trials = 150; end
lo = 0.0; hi = []; a = a0;
ga = []; fa = []; info = struct();
for t = 1:max_trials
    xa = x + a * d;
    [fa, df] = orc.ft_trial(x, xa, mu);
    if ~isempty(df)
        w1 = df <= delta * a * gd0;
    else
        w1 = fa <= f0 + delta * a * gd0;
    end
    info = note(a0, a, fa, df, f0, delta * a * gd0);
    if ~w1
        hi = a;
    else
        ga = orc.gt(xa, mu);
        if ga' * d < sigma * gd0
            lo = a;
        else
            ok = true;
            return
        end
    end
    if isempty(hi)
        a = 2.0 * lo;
    else
        a = 0.5 * (lo + hi);
    end
    if a <= 0.0 || ~isfinite(a)
        a = []; ok = false; ga = []; fa = [];
        return
    end
end
a = []; ok = false; ga = []; fa = []; t = max_trials;
end

function info = note(a_first, a, fa, df, f0, rhs)
if ~isempty(df)
    info = struct('a_first', a_first, 'a_last', a, 'diff_last', df, 'rhs_last', rhs, 'diff_kind', 'termwise');
else
    info = struct('a_first', a_first, 'a_last', a, 'diff_last', fa - f0, 'rhs_last', rhs, 'diff_kind', 'computed');
end
end
