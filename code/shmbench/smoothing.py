"""Smoothing building blocks shared by all problem families (Huber function, plus-function smoothing, smoothed
maximum).  They are the functions of Sections 7.1 and 7.2 of the manuscript."""
import numpy as np


def huber(t, mu):
    """s_mu(t): |t| for |t| > mu/2, t^2/mu + mu/4 otherwise."""
    a = np.abs(t)
    return np.where(a > mu / 2, a, t * t / mu + mu / 4)


def dhuber(t, mu):
    return np.where(np.abs(t) > mu / 2, np.sign(t), 2 * t / mu)


def plus_smooth(t, mu):
    """p_mu(t): smoothing of max(t, 0); t for t >= mu/2, 0 for t <= -mu/2, (t + mu/2)^2/(2 mu) between."""
    return np.where(t >= mu / 2, t, np.where(t <= -mu / 2, 0.0, (t + mu / 2) ** 2 / (2 * mu)))


def dplus_smooth(t, mu):
    return np.where(t >= mu / 2, 1.0, np.where(t <= -mu / 2, 0.0, (t + mu / 2) / mu))


def smooth_max(F, J, mu, need_grad=True):
    """Value and gradient of the recursive smoothing f~_i = f~_{i-1} + p_mu(F_i - f~_{i-1}) of max_i F_i
    (Proposition 7.2).  F: (m,), J: (m, n) rows are the gradients of F_i."""
    m = float(F[0])
    g = J[0].copy() if need_grad else None
    h = mu / 2
    for i in range(1, len(F)):
        t = float(F[i]) - m
        if t >= h:
            m = m + t
            w = 1.0
        elif t <= -h:
            w = 0.0
        else:
            m = m + (t + h) ** 2 / (2 * mu)
            w = (t + h) / mu
        if need_grad and w != 0.0:
            g = g + w * (J[i] - g)
    return m, g
