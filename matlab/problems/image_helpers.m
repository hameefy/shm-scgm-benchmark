function H = image_helpers()
%IMAGE_HELPERS  Small shared functions of the image problems (port of images.py):
%   H.sum_parts(fn, parts)  sum over the parts of sum(fn(part))       (_sum_parts)
%   H.lmax_gram(M)          largest eigenvalue of M' M                  (_lmax_gram)
%   H.diff_norm2(kind, n)   ||D||^2: 1 for D0, 2 lambda_max(L' L) else  (_diff_norm2)
%   H.toX(x, n), H.tox(X)   vector <-> image in the row-major orientation of the Python code
H.sum_parts = @sum_parts;
H.lmax_gram = @(M) max(eig(M.' * M));
H.diff_norm2 = @diff_norm2;
H.toX = @(x, n) reshape(x, n, n).';
H.tox = @(X) reshape(X.', [], 1);
end

function s = sum_parts(fn, parts)
s = 0.0;
for i = 1:numel(parts)
    v = fn(parts{i});
    s = s + sum(v(:));
end
end

function v = diff_norm2(kind, n)
if strcmp(kind, 'D0')
    v = 1.0;
    return
end
D = diff_op(kind, n);
v = 2.0 * max(eig(D.L.' * D.L));
end
