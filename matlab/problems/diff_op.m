function D = diff_op(kind, n)
%DIFF_OP  Difference operator of an n x n image (port of images.py, DiffOp and diff1/diff2_matrix):
%   'D0' identity; 'D1' [L1 (x) I; I (x) L1] (first differences, L1 is (n-1) x n);
%   'D2' [L2 (x) I; I (x) L2] (second differences with Neumann boundary, L2 is n x n).
%   D.apply(X) returns the cell {L X, X L'} ({X} for D0); D.adjoint(parts) returns L' P1 + P2 L (P1 for D0).
%   X is the image in the orientation of the Python code (row-major flattening: X = reshape(x, n, n).').
D = struct('kind', kind, 'n', n, 'L', []);
switch kind
    case 'D0'
        D.apply = @(X) {X};
        D.adjoint = @(P) P{1};
        return
    case 'D1'
        L = zeros(n - 1, n);
        for i = 1:n - 1
            L(i, i) = 1.0; L(i, i + 1) = -1.0;
        end
    case 'D2'
        L = zeros(n, n);
        for i = 1:n
            L(i, i) = 2.0;
            if i > 1, L(i, i - 1) = -1.0; end
            if i < n, L(i, i + 1) = -1.0; end
        end
        L(1, 1) = 1.0; L(n, n) = 1.0;
    otherwise
        error('shm:option', 'unknown difference operator %s', kind);
end
D.L = L;
Lt = L.';
D.apply = @(X) {L * X, X * Lt};
D.adjoint = @(P) Lt * P{1} + P{2} * L;
end
