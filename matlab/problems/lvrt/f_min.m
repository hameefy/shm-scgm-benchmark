function m = f_min(varargin)
%F_MIN  Python min over the arguments: the first one unless a later one compares smaller.
m = varargin{1};
for i = 2:nargin
    if varargin{i} < m, m = varargin{i}; end
end
end
