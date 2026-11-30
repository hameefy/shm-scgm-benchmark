function [lam1, rho] = bw_schedule(eps_mu, k_star)
%BW_SCHEDULE  lam_k = (2 rho)^-1 k^(-1/3) with rho chosen so that our level mu_k = 2 lam_k equals eps_mu at
%k = k_star:  lam_1 = eps_mu k_star^(1/3) / 2,  rho = 1/(2 lam_1)  (port of solvers.py, bw_schedule).
lam1 = 0.5 * eps_mu * k_star ^ (1.0 / 3.0);
rho = 1.0 / (2.0 * lam1);
end
