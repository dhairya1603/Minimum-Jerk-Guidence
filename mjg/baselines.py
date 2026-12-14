"""Comparison guidance laws used in paper Sec. 7.4.

* ApolloQuadratic : 2nd-order polynomial (Apollo/E-guidance) acceleration,
  final r, v, a imposed; time-to-go is a user tuning parameter (fixed tf).
* CTVG            : constrained terminal velocity guidance (D'Souza 1997),
  i.e. ZEM/ZEV law with the optimal free-final-time quartic.
Both return TOTAL kinematic acceleration commands.
"""
import numpy as np
from .polyroots import smallest_positive_root


class ApolloQuadratic:
    def __init__(self, rf, vf, af, tgo0, dt, t_freeze=2.0):
        self.rf, self.vf, self.af = map(np.asarray, (rf, vf, af))
        self.T, self.dt, self.t_freeze = tgo0, dt, t_freeze
        self.k = None
        self.log = dict(tgo=[])

    def _solve(self, r, v, T):
        Zr = r - self.rf + self.vf * T - 0.5 * self.af * T**2
        Zv = v - self.vf + self.af * T
        A = np.array([[T**3 / 6, T**4 / 12], [-T**2 / 2, -T**3 / 3]])
        k = np.linalg.solve(A, np.vstack([Zr, Zv]))
        self.k = k

    def start(self, r, v, a):
        self._solve(r, v, self.T); self.log["tgo"].append(self.T); return self.T

    def command(self):
        tau = max(self.T - self.dt, 0)
        return self.af + self.k[0] * tau + self.k[1] * tau**2

    def update(self, r, v, a):
        self.T = max(self.T - self.dt, 0.0)
        if self.T > self.t_freeze:
            self._solve(r, v, self.T)
        self.log["tgo"].append(self.T)
        return self.T

    @property
    def done(self):
        return self.T <= 1e-9


class CTVG:
    """a_T = 6 ZEM/tgo^2 - 2 ZEV/tgo  (thrust accel), tgo from D'Souza quartic
    (Gamma + |g|^2/2) t^4 - 2|v|^2 t^2 - 12 v.dr t - 18|dr|^2 = 0 (vf = 0)."""

    def __init__(self, rf, vf, g, Gamma, dt, t_freeze=2.0, t_countdown=8.0,
                 tgo_target=None):
        self.rf, self.vf, self.g = map(np.asarray, (rf, vf, g))
        self.Gamma, self.dt, self.t_freeze = Gamma, dt, t_freeze
        self.t_countdown, self.tgo_target = t_countdown, tgo_target
        self.log = dict(tgo=[])

    def _tgo(self, r, v):
        dr = r - self.rf
        return smallest_positive_root([self.Gamma + 0.5 * self.g @ self.g, 0,
                                       -2 * v @ v, -12 * v @ dr, -18 * dr @ dr])

    def _cmd(self, r, v, T):
        zem = self.rf - (r + v * T + 0.5 * self.g * T**2)
        zev = self.vf - (v + self.g * T)
        self.aT = 6 * zem / T**2 - 2 * zev / T
        self.acmd = self.aT + self.g

    def start(self, r, v, a):
        if self.tgo_target is not None:      # pick Gamma so that tgo = target
            t, dr = self.tgo_target, r - self.rf
            self.Gamma = (2 * v @ v * t**2 + 12 * v @ dr * t + 18 * dr @ dr) / t**4 \
                - 0.5 * self.g @ self.g
        self.T = self._tgo(r, v); self._cmd(r, v, self.T)
        self.log["tgo"].append(self.T); return self.T

    def command(self):
        return self.acmd

    def update(self, r, v, a):
        That = self.T - self.dt
        if That > self.t_countdown:
            T = self._tgo(r, v)
            self.T = T if T is not None else That
            self._cmd(r, v, self.T)
        elif That > self.t_freeze:
            self.T = That
            self._cmd(r, v, self.T)
        else:                                # hold last command
            self.T = max(That, 0.0)
        self.log["tgo"].append(self.T)
        return self.T

    @property
    def done(self):
        return self.T <= 1e-9
