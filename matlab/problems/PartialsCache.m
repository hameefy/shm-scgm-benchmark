classdef PartialsCache < handle
    %PARTIALSCACHE  The partial functions F and their gradients J at the last point (port of the one-entry cache of
    %lv.LV06.partials, keyed on the bytes of x; here on the value of x).
    properties
        x = []
        F = []
        J = []
    end
end
