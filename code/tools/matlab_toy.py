"""Small composite test problem used ONLY to compare the Python and MATLAB implementations (fixtures):
    f(x) = ||A x - b||^2 + lam * sum_i phi(d_i' x - e_i),   f~ as in Section 7.1 (phi_mu = psi + phi'(0+) s_mu).
The data (A, b, D, e) are generated here and exported, so both implementations use the same numbers."""
import numpy as np

from shmbench.problems.images import Potential


class Toy:
    family = "toy"

    def __init__(self, seed=0, n=6, m=5, r=7, lam=0.7, phi="phi1", alpha=1.0):
        rng = np.random.default_rng(seed)
        self.A = rng.standard_normal((m, n))
        self.b = rng.standard_normal(m)
        self.D = rng.standard_normal((r, n))
        self.e = 0.3 * rng.standard_normal(r)
        self.lam, self.pot = lam, Potential(phi, alpha)
        self.n = n
        self.name = "toy-%d-%s" % (seed, phi)
        self.x0 = rng.standard_normal(n)

    def f(self, x):
        r = self.A @ x - self.b
        return float(r @ r) + self.lam * float(np.sum(self.pot.phi(self.D @ x - self.e)))

    def ft(self, x, mu):
        r = self.A @ x - self.b
        return float(r @ r) + self.lam * float(np.sum(self.pot.phi_mu(self.D @ x - self.e, mu)))

    def gt(self, x, mu):
        return 2.0 * self.A.T @ (self.A @ x - self.b) + self.lam * self.D.T @ self.pot.dphi_mu(self.D @ x - self.e, mu)

    def bw_constants(self):
        return dict(L_h=2.0 * float(np.linalg.eigvalsh(self.A.T @ self.A)[-1]),
                    normA2=float(np.linalg.eigvalsh(self.D.T @ self.D)[-1]),
                    rho_true=self.lam * self.pot.weak_modulus())

    def bw_grad(self, x, lam):
        u = self.D @ x - self.e
        return 2.0 * self.A.T @ (self.A @ x - self.b) + self.D.T @ ((u - self.pot.prox(u, lam * self.lam)) / lam)
