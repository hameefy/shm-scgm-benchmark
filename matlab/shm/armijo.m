function [a, ok, ga, fa, t, info] = armijo(orc, x, d, mu, f0, gd0, delta, tau, max_trials, a0)
%ARMIJO  Backtracking from a0: the first a = a0 tau^m with f~(x + a d) <= f0 + delta a g'd (port of linesearch.py).
%   Termwise difference when the problem provides ft_diff.  ga is always empty (gradient evaluated by the caller).
if nargin < 9 || isempty(max_trials), max_trials = 60; end
if nargin < 10 || isempty(a0), a0 = 1.0; end
a = a0; ga = []; info = struct();
for t = 1:max_trials
    [fa, df] = orc.ft_trial(x, x + a * d, mu);
    if ~isempty(df)
        info = struct('a_first', a0, 'a_last', a, 'diff_last', df, 'rhs_last', delta * a * gd0, 'diff_kind', 'termwise');
        acc = df <= delta * a * gd0;
    else
        info = struct('a_first', a0, 'a_last', a, 'diff_last', fa - f0, 'rhs_last', delta * a * gd0, 'diff_kind', 'computed');
        acc = fa <= f0 + delta * a * gd0;
    end
    if acc
        ok = true;
        return
    end
    a = a * tau;
end
a = []; ok = false; fa = []; t = max_trials;
end
