"""Image-restoration problems.

CZ : the model of Chen and Zhou (2010),  f(x) = ||b - A x||^2 + beta * sum_i phi((D x)_i),
     A = Gaussian blur a(i,j) = exp(-2 (i/3)^2 - 2 (j/3)^2) with 7 x 7 support (normalised to sum 1, reflective
     boundary), D in {D0 = I, D1 = first differences, D2 = second differences with Neumann boundary} as printed in
     Section 4 of their paper, phi in {phi1, phi2, phi3} of their (3.1), Gaussian noise at a given SNR.
SP : l1 salt-and-pepper denoising,  f(x) = ||x - y||_1 + lam * sum_i phi((D1 x)_i), phi in {|t|, phi1, phi2}.

Smoothing as in Section 7.1 of the manuscript: phi_mu = psi + phi'(0+) s_mu with psi = phi - phi'(0+)|t|; the l1 data
term is smoothed by the Huber function s_mu.

Choices made here that the source does not fix (reported in the protocol): the blur kernel is normalised to sum 1
(the printed formula is not normalised); the boundary condition of the blur is reflective (Neumann); phi3 uses
p = 0.5; SNR is defined as 10 log10(mean((A x_orig)^2) / noise variance); images are resized to the stated size.
"""
import os

import numpy as np

from ..smoothing import huber, dhuber

IMAGE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "images")


# ------------------------------------------------------------------------------------------------ images
def phantom(n):
    """Modified Shepp-Logan phantom (ellipse table of the common 'modified' variant), values in [0, 1]."""
    E = [(1.0, .69, .92, 0, 0, 0), (-.8, .6624, .874, 0, -.0184, 0), (-.2, .11, .31, .22, 0, -18),
         (-.2, .16, .41, -.22, 0, 18), (.1, .21, .25, 0, .35, 0), (.1, .046, .046, 0, .1, 0),
         (.1, .046, .046, 0, -.1, 0), (.1, .046, .023, -.08, -.605, 0), (.1, .023, .023, 0, -.606, 0),
         (.1, .023, .046, .06, -.605, 0)]
    xs = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(xs, -xs)
    P = np.zeros((n, n))
    for A, a, b, x0, y0, phi in E:
        c, s = np.cos(np.radians(phi)), np.sin(np.radians(phi))
        xr = (X - x0) * c + (Y - y0) * s
        yr = -(X - x0) * s + (Y - y0) * c
        P[(xr / a) ** 2 + (yr / b) ** 2 <= 1] += A
    P = np.clip(P, 0, None)
    return P / P.max()


def load_image(name, side):
    """Grey-scale image in [0, 1], side x side.  'phantom' is generated; others are read from data/images/."""
    if name == "phantom":
        return phantom(side)
    from PIL import Image
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".pgm"):
        path = os.path.join(IMAGE_DIR, name + ext)
        if os.path.exists(path):
            im = Image.open(path).convert("L")
            if im.size != (side, side):
                im = im.resize((side, side), Image.BICUBIC)
            return np.asarray(im, dtype=float) / 255.0
    raise FileNotFoundError("image '%s' not found in %s (see data/images/README.md)" % (name, os.path.abspath(IMAGE_DIR)))


def available_images():
    out = ["phantom"]
    if os.path.isdir(IMAGE_DIR):
        for f in os.listdir(IMAGE_DIR):
            b, e = os.path.splitext(f)
            if e.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".pgm"):
                out.append(b.lower())
    return sorted(set(out))


# --------------------------------------------------------------------------------------------- operators
def blur_matrix_1d(n):
    g = np.exp(-2.0 * (np.arange(-3, 4) / 3.0) ** 2)
    g = g / g.sum()
    A = np.zeros((n, n))
    for r in range(n):
        for off, w in zip(range(-3, 4), g):
            c = r + off
            if c < 0:
                c = -c - 1
            if c > n - 1:
                c = 2 * n - 1 - c
            A[r, c] += w
    return A


def diff1_matrix(n):
    L = np.zeros((n - 1, n))
    for i in range(n - 1):
        L[i, i], L[i, i + 1] = 1.0, -1.0
    return L


def diff2_matrix(n):
    L = np.zeros((n, n))
    for i in range(n):
        L[i, i] = 2.0
        if i > 0:
            L[i, i - 1] = -1.0
        if i < n - 1:
            L[i, i + 1] = -1.0
    L[0, 0], L[-1, -1] = 1.0, 1.0
    return L


class DiffOp:
    """D x and D^T v for an n x n image: 'D0' identity, 'D1' [L1 (x) I; I (x) L1], 'D2' [L2 (x) I; I (x) L2]."""

    def __init__(self, kind, n):
        self.kind, self.n = kind, n
        self.L = None if kind == "D0" else (diff1_matrix(n) if kind == "D1" else diff2_matrix(n))

    def apply(self, X):
        if self.kind == "D0":
            return [X]
        return [self.L @ X, X @ self.L.T]

    def adjoint(self, parts):
        if self.kind == "D0":
            return parts[0]
        return self.L.T @ parts[0] + parts[1] @ self.L


# ------------------------------------------------------------------------------------------- potentials
class Potential:
    """phi, phi'(r) for r >= 0, phi'(0+); all on arrays."""

    def __init__(self, name, alpha=1.0, p=0.5):
        self.name, self.alpha, self.p = name, alpha, p
        if name == "abs":
            self.d0 = 1.0
        elif name == "phi1":
            self.d0 = alpha
        elif name == "phi2":
            self.d0 = alpha
        elif name == "phi3":
            self.d0 = p * alpha ** (p - 1.0)
        else:
            raise ValueError(name)

    def phi(self, t):
        a, r = self.alpha, np.abs(t)
        if self.name == "abs":
            return r
        if self.name == "phi1":
            return a * r / (1 + a * r)
        if self.name == "phi2":
            return np.log1p(a * r)
        return (r + a) ** self.p

    def dphi(self, r):
        a = self.alpha
        if self.name == "abs":
            return np.ones_like(r)
        if self.name == "phi1":
            return a / (1 + a * r) ** 2
        if self.name == "phi2":
            return a / (1 + a * r)
        return self.p * (r + a) ** (self.p - 1.0)

    def d2phi(self, r):
        """phi''(r) for r >= 0 (used by the proximal mapping)."""
        a = self.alpha
        if self.name == "abs":
            return np.zeros_like(r)
        if self.name == "phi1":
            return -2.0 * a * a / (1 + a * r) ** 3
        if self.name == "phi2":
            return -a * a / (1 + a * r) ** 2
        return self.p * (self.p - 1.0) * (r + a) ** (self.p - 2.0)

    def weak_modulus(self):
        """M with phi(|.|) + (M/2) t^2 convex: M = sup_{r>0} -phi''(r) = -phi''(0+) (2 a^2, a^2, p(1-p) a^(p-2))."""
        return float(-self.d2phi(np.array(0.0)))

    def prox(self, t, c):
        """prox of c*phi(|.|) at t (componentwise), for c * weak_modulus() < 1 (strongly convex scalar problem):
        0 if |t| <= c phi'(0+); otherwise sign(t) r with r in (0, |t|) the root of h(r) = r + c phi'(r) - |t|.
        h is increasing (h' = 1 + c phi'' > 0) and convex (phi''' > 0 for phi1, phi2, phi3), so Newton's method
        started at r = |t| (where h >= 0) decreases monotonically to the root."""
        a = np.abs(t)
        if self.name == "abs":
            return np.sign(t) * np.maximum(a - c, 0.0)
        if c * self.weak_modulus() >= 1.0:
            raise ValueError("prox: c * modulus >= 1, scalar problem not strongly convex")
        act = a > c * self.d0
        r = a.copy()
        for _ in range(60):
            h = r + c * self.dphi(r) - a
            step = h / (1.0 + c * self.d2phi(r))
            r_new = np.where(act, r - step, 0.0)
            if np.all(np.abs(r_new - r) <= 4 * np.finfo(float).eps * np.maximum(1.0, a)):
                r = r_new
                break
            r = r_new
        return np.sign(t) * np.where(act, np.clip(r, 0.0, a), 0.0)

    def phi_mu(self, t, mu):
        return self.phi(t) + self.d0 * (huber(t, mu) - np.abs(t))

    def dphi_mu(self, t, mu):
        return np.sign(t) * (self.dphi(np.abs(t)) - self.d0) + self.d0 * dhuber(t, mu)


# ------------------------------------------------------------------------ accurate differences (sp family)
# Near mu = 1e-4 the decrease f~(x_s) - f~(x) of a line-search step on the sp family can be below one ulp of f~
# (a sum of about 2e5 terms, f~ ~ 2e4), so subtracting the two computed sums cannot resolve it (supplementary
# material, S3).  The functions below compute each term difference psi(t + u) - psi(t) from the
# base value t and the increment u (formed directly as D(x_s - x)) without cancellation; tn, the computed value at
# the trial point, only selects the regime.  The sum is then accurate to about eps * sum_i |difference_i|.

def dabs(t, u, tn):
    """|t + u| - |t|: +u or -u when t and t + u have the same sign, else the direct difference (then |.| <= |u|)."""
    out = np.abs(tn) - np.abs(t)
    pos, neg = (t >= 0) & (tn >= 0), (t <= 0) & (tn <= 0)
    out = np.where(neg, -u, out)
    return np.where(pos, u, out)


def dhuber_diff(t, u, tn, mu):
    """s_mu(t + u) - s_mu(t), with s_mu as in smoothing.huber."""
    qt, qn = np.abs(t) <= mu / 2, np.abs(tn) <= mu / 2
    out = huber(tn, mu) - huber(t, mu)                   # one point in each regime: both values are of size mu/2
    out = np.where(qt & qn, u * (2.0 * t + u) / mu, out)
    return np.where(~qt & ~qn, dabs(t, u, tn), out)


def dphi_diff(pot, t, u, tn):
    """phi(|t + u|) - phi(|t|) for the potentials of Potential."""
    a = pot.alpha
    r, dr = np.abs(t), dabs(t, u, tn)
    if pot.name == "abs":
        return dr
    if pot.name == "phi1":
        return a * dr / ((1.0 + a * r) * (1.0 + a * np.abs(tn)))
    if pot.name == "phi2":
        return np.log1p(a * dr / (1.0 + a * r))
    return (r + a) ** pot.p * np.expm1(pot.p * np.log1p(dr / (r + a)))


def dphi_mu_diff(pot, t, u, tn, mu):
    """phi_mu(t + u) - phi_mu(t), where phi_mu(t) = phi(|t|) + d0 (s_mu(t) - |t|) (Potential.phi_mu)."""
    return dphi_diff(pot, t, u, tn) + pot.d0 * (dhuber_diff(t, u, tn, mu) - dabs(t, u, tn))


# ------------------------------------------------------------------------------------------------ problems
def _sum_parts(fn, parts):
    return float(sum(np.sum(fn(p)) for p in parts))


def _lmax_gram(M):
    """Largest eigenvalue of M^T M (exact up to rounding; M is a small 1-D factor)."""
    return float(np.linalg.eigvalsh(M.T @ M)[-1])


def _diff_norm2(kind, n):
    """||D||^2 for DiffOp(kind, n): 1 for D0; for D1, D2 the stacked [L (x) I; I (x) L] has
    D^T D = L^T L (x) I + I (x) L^T L, so ||D||^2 = 2 lambda_max(L^T L)."""
    if kind == "D0":
        return 1.0
    L = diff1_matrix(n) if kind == "D1" else diff2_matrix(n)
    return 2.0 * _lmax_gram(L)


# Variable smoothing of Boehm and Wright (JOTA 188, 2021): problems of the form h(x) + g(Ax) with h L_h-smooth and
# g weakly convex and Lipschitz.  Their gradient (20):  grad F_lam(x) = grad h(x) + lam^-1 A^T (Ax - prox_{lam g}(Ax)).
# Each problem lists its blocks (A_i, g_i) with g_i(t) = w_i sum_j phi_i(t_j - e_ij); prox of w*phi is Potential.prox.


class CZProblem:
    family = "cz"

    def __init__(self, image, side, phi, D, beta, alpha, snr_db, seed, p=0.5):
        self.n, self.nn = side, side * side
        self.X0 = load_image(image, side)
        self.A1 = blur_matrix_1d(side)
        self.D = DiffOp(D, side)
        self.pot = Potential(phi, alpha, p)
        self.beta = beta
        rng = np.random.default_rng(seed)
        AX = self.A1 @ self.X0 @ self.A1.T
        sigma = np.sqrt(np.mean(AX ** 2) / 10 ** (snr_db / 10.0))
        self.B = AX + sigma * rng.standard_normal(AX.shape)
        self.name = "CZ-%s-%d-%s-%s-b%g-a%g-snr%g" % (image, side, phi, D, beta, alpha, snr_db)
        self.x0_observed = self.B.ravel().copy()

    def A(self, X):
        return self.A1 @ X @ self.A1.T

    def At(self, Y):
        return self.A1.T @ Y @ self.A1

    def f(self, x):
        X = x.reshape(self.n, self.n)
        r = self.B - self.A(X)
        return float(np.sum(r * r)) + self.beta * _sum_parts(self.pot.phi, self.D.apply(X))

    def ft(self, x, mu):
        X = x.reshape(self.n, self.n)
        r = self.B - self.A(X)
        return float(np.sum(r * r)) + self.beta * _sum_parts(lambda t: self.pot.phi_mu(t, mu), self.D.apply(X))

    def gt(self, x, mu):
        X = x.reshape(self.n, self.n)
        g = 2.0 * self.At(self.A(X) - self.B)
        g = g + self.beta * self.D.adjoint([self.pot.dphi_mu(t, mu) for t in self.D.apply(X)])
        return g.ravel()

    # Boehm-Wright structure: h(x) = ||b - A x||^2, g(D x) = beta sum phi((D x)_i)
    def bw_constants(self):
        """L_h = 2 ||A||^2 with ||A|| = ||A1||^2 (A = A1 (x) A1); ||D||^2; weak-convexity modulus beta * M_phi;
        mu_scale = beta phi'(0+): near 0 the envelope of beta phi with parameter lam is a Huber function of width
        mu = 2 beta phi'(0+) lam in our parametrisation (s_mu = env_{mu/2}|.| + mu/4); used only with mu_match (R4, M4)."""
        s1 = _lmax_gram(self.A1)                                   # ||A1||^2
        return dict(L_h=2.0 * s1 * s1, normA2=_diff_norm2(self.D.kind, self.n), rho_true=self.beta * self.pot.weak_modulus(),
                    mu_scale=self.beta * self.pot.d0)

    def bw_grad(self, x, lam):
        X = x.reshape(self.n, self.n)
        g = 2.0 * self.At(self.A(X) - self.B)
        parts = self.D.apply(X)
        g = g + self.D.adjoint([(t - self.pot.prox(t, lam * self.beta)) / lam for t in parts])
        return g.ravel()

    def psnr(self, x):
        return float(-10.0 * np.log10(np.mean((x.reshape(self.n, self.n) - self.X0) ** 2) + 1e-300))


class SPProblem:
    family = "sp"

    def __init__(self, image, side, density, lam, phi, seed, alpha=1.0):
        self.n = side
        self.X0 = load_image(image, side)
        rng = np.random.default_rng(seed)
        mask = rng.random(self.X0.shape) < density
        salt = rng.random(self.X0.shape) < 0.5
        Y = self.X0.copy()
        Y[mask] = np.where(salt[mask], 1.0, 0.0)
        self.Y = Y
        self.lam = lam
        self.D = DiffOp("D1", side)
        self.pot = Potential(phi, alpha)
        self.name = "SP-%s-%d-d%g-%s-l%g" % (image, side, density, phi, lam)
        self.x0_observed = Y.ravel().copy()
        self._base = None

    def f(self, x):
        X = x.reshape(self.n, self.n)
        return float(np.sum(np.abs(X - self.Y))) + self.lam * _sum_parts(self.pot.phi, self.D.apply(X))

    def ft(self, x, mu):
        X = x.reshape(self.n, self.n)
        return float(np.sum(huber(X - self.Y, mu))) + self.lam * _sum_parts(lambda t: self.pot.phi_mu(t, mu), self.D.apply(X))

    def gt(self, x, mu):
        X = x.reshape(self.n, self.n)
        g = dhuber(X - self.Y, mu) + self.lam * self.D.adjoint([self.pot.dphi_mu(t, mu) for t in self.D.apply(X)])
        return g.ravel()

    def ft_diff(self, x, xs, mu):
        """(f~(xs, mu), f~(xs, mu) - f~(x, mu)).  The value is computed exactly as by ft; the difference termwise,
        without cancellation (accurate sufficient-decrease test).  The base quantities of x are cached by identity;
        the solvers never modify a point in place (self-check)."""
        c = self._base
        if c is None or c[0] is not x or c[1] != mu:
            X = x.reshape(self.n, self.n)
            c = self._base = (x, mu, X - self.Y, self.D.apply(X))
        _, _, R, P = c
        Xs = xs.reshape(self.n, self.n)
        U = Xs - x.reshape(self.n, self.n)
        Rn, Pn = Xs - self.Y, self.D.apply(Xs)
        fs = float(np.sum(huber(Rn, mu))) + self.lam * _sum_parts(lambda t: self.pot.phi_mu(t, mu), Pn)
        dd = float(np.sum(dhuber_diff(R, U, Rn, mu)))
        dd += self.lam * float(sum(np.sum(dphi_mu_diff(self.pot, p, q, pn, mu))
                                   for p, q, pn in zip(P, self.D.apply(U), Pn)))
        return fs, dd

    # Boehm-Wright structure: h = 0, A = [I; D1], g(u, v) = sum |u_i - y_i| + lam sum phi(v_j)
    def bw_constants(self):
        return dict(L_h=0.0, normA2=1.0 + _diff_norm2("D1", self.n), rho_true=self.lam * self.pot.weak_modulus())

    def bw_grad(self, x, lam):
        X = x.reshape(self.n, self.n)
        R = X - self.Y
        absp = Potential("abs")
        g = (R - absp.prox(R, lam)) / lam
        g = g + self.D.adjoint([(t - self.pot.prox(t, lam * self.lam)) / lam for t in self.D.apply(X)])
        return g.ravel()

    def psnr(self, x):
        return float(-10.0 * np.log10(np.mean((x.reshape(self.n, self.n) - self.X0) ** 2) + 1e-300))
