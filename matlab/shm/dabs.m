function out = dabs(t, u, tn)
%DABS  |t + u| - |t| without cancellation (port of images.py, dabs): +u or -u when t and t + u = tn have the
%same sign, else the direct difference |tn| - |t| (then its size is at most |u|).
out = abs(tn) - abs(t);
neg = (t <= 0) & (tn <= 0);
pos = (t >= 0) & (tn >= 0);
out(neg) = -u(neg);
out(pos) = u(pos);
end
