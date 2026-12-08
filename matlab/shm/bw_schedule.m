function [lam1, rho] = bw_schedule(eps_mu, k_star, scale)
%BW_SCHEDULE  lam_k = (2 rho)^-1 k^(-1/3) with rho chosen so that our level mu_k = 2 scale lam_k equals eps_mu at
%k = k_star:  lam_1 = eps_mu k_star^(1/3) / (2 scale),  rho = 1/(2 lam_1)  (port of solvers.py, bw_schedule).
%scale = 1 (default) is the convention of the main benchmark; scale = beta phi'(0+) (cz, option mu_match) matches
%the Huber width of the envelope of beta phi (R4, M4).
if nargin < 3 || isempty(scale), scale = 1.0; end
lam1 = 0.5 * eps_mu * k_star ^ (1.0 / 3.0) / scale;
rho = 1.0 / (2.0 * lam1);
end
