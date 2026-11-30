classdef Oracle < handle
    %ORACLE  Counting oracle (port of shmbench/oracle.py).  Every evaluation of the smoothed function f~ and of
    %its gradient goes through one object and is counted separately; when a budget is exhausted the oracle refuses
    %further calls with the error 'shm:budget' (the solver reports max_function_evaluations).
    %A non-finite value of f~ is returned as Inf (a violation of sufficient decrease) and counted in invalid_f;
    %a non-finite gradient raises 'shm:nonfinite'.
    properties
        p
        max_nf = Inf
        max_ng = Inf
        nf = 0
        ng = 0
        invalid_f = 0
    end
    methods
        function o = Oracle(problem, max_nf, max_ng)
            o.p = problem;
            if nargin > 1 && ~isempty(max_nf), o.max_nf = max_nf; end
            if nargin > 2 && ~isempty(max_ng), o.max_ng = max_ng; end
        end

        function v = ft(o, x, mu)
            if o.nf >= o.max_nf
                error('shm:budget', 'function evaluations');
            end
            o.nf = o.nf + 1;
            try
                v = o.p.ft(x, mu);
            catch
                v = Inf;
            end
            if ~isfinite(v)
                o.invalid_f = o.invalid_f + 1;
                v = Inf;
            end
        end

        function [v, dv] = ft_trial(o, x, xs, mu)
            %FT_TRIAL  Value at the trial point xs and, if the problem provides ft_diff (sp family), the accurate
            %difference f~(xs) - f~(x); dv = [] without ft_diff.  Counted as ONE evaluation of f~.
            if ~isfield(o.p, 'ft_diff')
                v = o.ft(xs, mu);
                dv = [];
                return
            end
            if o.nf >= o.max_nf
                error('shm:budget', 'function evaluations');
            end
            o.nf = o.nf + 1;
            try
                [v, dv] = o.p.ft_diff(x, xs, mu);
            catch
                v = Inf; dv = NaN;
            end
            if ~(isfinite(v) && isfinite(dv))
                o.invalid_f = o.invalid_f + 1;
                v = Inf; dv = [];
            end
        end

        function g = gt(o, x, mu)
            if o.ng >= o.max_ng
                error('shm:budget', 'gradient evaluations');
            end
            o.ng = o.ng + 1;
            try
                g = o.p.gt(x, mu);
            catch
                error('shm:nonfinite', 'arithmetic error in the gradient');
            end
            if ~all(isfinite(g))
                error('shm:nonfinite', 'non-finite gradient');
            end
        end
    end
end
