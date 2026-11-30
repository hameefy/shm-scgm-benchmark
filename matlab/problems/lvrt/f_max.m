function m = f_max(varargin)
%F_MAX  Python max over the arguments: the first one unless a later one compares greater.
m = varargin{1};
for i = 2:nargin
    if varargin{i} > m, m = varargin{i}; end
end
end
