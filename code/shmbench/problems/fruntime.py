"""Runtime support for the transpiled Luksan-Vlcek routines: Fortran intrinsics on floats, complex numbers
and forward-mode dual numbers (value + gradient).  Absolute values and maxima of dual numbers are smoothed
(Huber function and plus-function smoothing, as in Sections 7.1 and 7.2 of the manuscript)."""
import math
import cmath


class UnsupportedFortran(Exception):
    """Raised when a transpiled routine reaches a construct that has no smoothing or no support."""


_STATE = {"mu": 1.0}


def set_mu(mu):
    _STATE["mu"] = float(mu)


class Dual:
    __slots__ = ("v", "g")

    def __init__(self, v, g):
        self.v, self.g = float(v), g

    def _o(self, o):
        return o if isinstance(o, Dual) else Dual(o, 0.0 * self.g)

    def __add__(self, o):
        o = self._o(o)
        return Dual(self.v + o.v, self.g + o.g)

    __radd__ = __add__

    def __sub__(self, o):
        o = self._o(o)
        return Dual(self.v - o.v, self.g - o.g)

    def __rsub__(self, o):
        return self._o(o).__sub__(self)

    def __mul__(self, o):
        o = self._o(o)
        return Dual(self.v * o.v, self.g * o.v + self.v * o.g)

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = self._o(o)
        return Dual(self.v / o.v, (self.g * o.v - self.v * o.g) / (o.v * o.v))

    def __rtruediv__(self, o):
        return self._o(o).__truediv__(self)

    def __neg__(self):
        return Dual(-self.v, -self.g)

    def __pos__(self):
        return self

    def __pow__(self, p):
        if isinstance(p, Dual):
            raise UnsupportedFortran("Dual ** Dual")
        if p == int(p):
            p = int(p)
        return Dual(self.v ** p, p * self.v ** (p - 1) * self.g) if p != 0 else Dual(1.0, 0.0 * self.g)

    def __rpow__(self, b):
        return Dual(b ** self.v, b ** self.v * math.log(b) * self.g)

    def __lt__(self, o):
        return self.v < (o.v if isinstance(o, Dual) else o)

    def __le__(self, o):
        return self.v <= (o.v if isinstance(o, Dual) else o)

    def __gt__(self, o):
        return self.v > (o.v if isinstance(o, Dual) else o)

    def __ge__(self, o):
        return self.v >= (o.v if isinstance(o, Dual) else o)


def _huber(t):
    mu = _STATE["mu"]
    if abs(t.v) > mu / 2:
        s = 1.0 if t.v > 0 else -1.0
        return Dual(s * t.v, s * t.g)
    return Dual(t.v * t.v / mu + mu / 4, (2 * t.v / mu) * t.g)


def _plus(t):
    mu = _STATE["mu"]
    if t.v >= mu / 2:
        return t
    if t.v <= -mu / 2:
        return Dual(0.0, 0.0 * t.g)
    return Dual((t.v + mu / 2) ** 2 / (2 * mu), ((t.v + mu / 2) / mu) * t.g)


def _abs(x):
    if isinstance(x, Dual):
        return _huber(x)
    return abs(x)


def _max2(a, b):
    if isinstance(a, Dual) or isinstance(b, Dual):
        if not isinstance(a, Dual):
            # running maximum that starts from a constant (e.g. -ETA9 = -1e60 in lv19 #22): a + p(b - a) would lose b
            # to rounding; b + p(a - b) is the same function (p(t) - p(-t) = t for every t) and loses nothing
            return b + _plus(Dual(a, 0.0 * b.g) - b)
        a = a if isinstance(a, Dual) else Dual(a, 0.0 * b.g)
        b = b if isinstance(b, Dual) else Dual(b, 0.0 * a.g)
        return a + _plus(b - a)
    return max(a, b)


def _max(*args):
    m = args[0]
    for b in args[1:]:
        m = _max2(m, b)
    return m


def _min(*args):
    if any(isinstance(a, Dual) for a in args):
        return -_max(*[-a for a in args])
    return min(args)


def _plus_fn(x):
    if isinstance(x, Dual):
        return _plus(x)
    return max(0.0, x)


def _sqrt(x):
    if isinstance(x, Dual):
        # smoothing of the Euclidean-norm type: sqrt(u + mu^2), |sqrt(u+mu^2) - sqrt(u)| <= mu
        r = math.sqrt(x.v + _STATE["mu"] ** 2)
        return Dual(r, x.g / (2 * r))
    if isinstance(x, complex):
        return cmath.sqrt(x)
    return math.sqrt(x)


def _exp(x):
    try:
        if isinstance(x, Dual):
            e = math.exp(x.v)
            return Dual(e, e * x.g)
        return cmath.exp(x) if isinstance(x, complex) else math.exp(x)
    except OverflowError:
        return math.inf if not isinstance(x, Dual) else Dual(math.inf, math.inf * x.g)


def _sin(x):
    if isinstance(x, Dual):
        return Dual(math.sin(x.v), math.cos(x.v) * x.g)
    return math.sin(x)


def _cos(x):
    if isinstance(x, Dual):
        return Dual(math.cos(x.v), -math.sin(x.v) * x.g)
    return math.cos(x)


def _atan(x):
    if isinstance(x, Dual):
        return Dual(math.atan(x.v), x.g / (1 + x.v * x.v))
    return math.atan(x)


def _log(x):
    if isinstance(x, Dual):
        return Dual(math.log(x.v), x.g / x.v)
    return math.log(x)


def _dble(x):
    if isinstance(x, Dual):
        return x
    return float(x.real) if isinstance(x, complex) else float(x)


def _sign(a, b):
    if isinstance(b, Dual) or isinstance(a, Dual):
        raise UnsupportedFortran("SIGN of a variable-dependent value (discontinuous)")
    return abs(a) if b >= 0 else -abs(a)


def _cmplx(a, b=0.0):
    return complex(a, b)


def _conj(z):
    return complex(z).conjugate()


def _cdabs(z):
    return abs(z)


def _frange(a, b, c):
    a, b, c = int(a), int(b), int(c)
    return range(a, b + 1, c) if c > 0 else range(a, b - 1, c)
