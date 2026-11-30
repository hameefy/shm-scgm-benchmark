classdef BaseCache < handle
    %BASECACHE  Holds the base quantities of the last point x of sp_problem's ft_diff (port of the cache of
    %SPProblem.ft_diff).  Python keys the cache on the identity of x; MATLAB has no identity of numeric arrays,
    %so the key is the value (isequal) and mu.  Either way the cached quantities equal a fresh computation.
    properties
        x = []
        mu = NaN
        R = []
        P = {}
    end
end
