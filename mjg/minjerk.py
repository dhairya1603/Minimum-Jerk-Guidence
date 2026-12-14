"""Minimum-jerk explicit guidance with on-board time-to-go (paper Secs. 3-6).

Everything is written in the time-to-go domain (tau = tf - t).  Vectors may be
3-D (Phases I/II) or 1-D (vertical Phase III).

Corrections relative to the printed paper (verified symbolically, see
docs/TECHNICAL_NOTE.md):
  * Eq. (31)/(35a): the t^4 coefficient of the time-to-go quartic is
        70*Gamma + 47/4 |a0|^2 + 37/2 a0.af + 47/4 |af|^2
  * Eq. (33)/(35d): linear term is -1200 (r0-rf).(v0+vf)
  * Eq. (35e): constant term is -1800 |r0-rf|^2
  * Eq. (41): first coefficient is cz3 t^5 + cz2 t^4 (paper repeats cz3)
"""
import numpy as np
from .polyroots import real_roots, smallest_positive_root


# ---------------------------------------------------------------- closed form
def zem_terms(r, v, a, rf, vf, af, T):
    """Eq. (21) evaluated at tau = T."""
    Zr = r - rf + vf * T - 0.5 * af * T * T
    Zv = v - vf + af * T
    Za = a - af
    return Zr, Zv, Za


def coeffs(r, v, a, rf, vf, af, T):
    """Eq. (24): polynomial coefficient vectors c1, c2, c3."""
    Zr, Zv, Za = zem_terms(r, v, a, rf, vf, af, T)
    c1 = 10 / T**3 * Zr + 4 / T**2 * Zv + Za / (2 * T)
    c2 = -15 / T**4 * Zr - 7 / T**3 * Zv - Za / T**2
    c3 = 6 / T**5 * Zr + 3 / T**4 * Zv + Za / (2 * T**3)
    return c1, c2, c3


def eval_state(c, rf, vf, af, tau):
    """Eqs. (23), (25), (26): acceleration, velocity, position at tau."""
    c1, c2, c3 = c
    a = 20 * c3 * tau**3 + 12 * c2 * tau**2 + 6 * c1 * tau + af
    v = -5 * c3 * tau**4 - 4 * c2 * tau**3 - 3 * c1 * tau**2 - af * tau + vf
    r = c3 * tau**5 + c2 * tau**4 + c1 * tau**3 + 0.5 * af * tau**2 - vf * tau + rf
    return r, v, a


def jerk(c, tau):
    c1, c2, c3 = c
    return -(60 * c3 * tau**2 + 24 * c2 * tau + 6 * c1)   # da/dt = -da/dtau


# ------------------------------------------------------------ time-to-go (S4)
def tgo_poly_wo_gamma(r, v, a, rf, vf, af):
    """Coefficients [P4, P3, P2, P1, P0] of 70 T^4 dJa/dT with Gamma = 0."""
    dr, dv = r - rf, v + vf
    P4 = 47 / 4 * a @ a + 37 / 2 * a @ af + 47 / 4 * af @ af
    P2 = -(30 * (a - af) @ dr + 192 * v @ v + 216 * v @ vf + 192 * vf @ vf)
    P1 = -1200 * dr @ dv
    P0 = -1800 * dr @ dr
    return np.array([P4, 0.0, P2, P1, P0])


def tgo_poly(r, v, a, rf, vf, af, Gamma):
    p = tgo_poly_wo_gamma(np.atleast_1d(r), np.atleast_1d(v), np.atleast_1d(a),
                          np.atleast_1d(rf), np.atleast_1d(vf), np.atleast_1d(af))
    p[0] += 70.0 * Gamma
    return p


def solve_tgo(r, v, a, rf, vf, af, Gamma):
    """Smallest real positive root of the quartic (Eq. 34), or None."""
    return smallest_positive_root(tgo_poly(r, v, a, rf, vf, af, Gamma))


def gamma_for_tgo(r, v, a, rf, vf, af, T):
    """Eq. (38): Gamma that makes T a stationary point of Ja."""
    p = tgo_poly_wo_gamma(np.atleast_1d(r), np.atleast_1d(v), np.atleast_1d(a),
                          np.atleast_1d(rf), np.atleast_1d(vf), np.atleast_1d(af))
    return -np.polyval(p, T) / (70.0 * T**4)


def tgo_cost(r, v, a, rf, vf, af, T, Gamma, n=400):
    """Numerical value of Ja (Eq. 27) - used only for verification/plots."""
    c = coeffs(r, v, a, rf, vf, af, T)
    tau = np.linspace(0, T, n)
    abar = 0.5 * (a + af)
    acc = np.array([eval_state(c, rf, vf, af, t)[2] for t in tau])
    return Gamma * T + 0.5 * np.trapezoid(np.sum((acc - abar)**2, axis=1), tau)


# ---------------------------------------------------- altitude excursion (S6)
def _z_coeffs(z0, w0, az0, zf, wf, azf, T):
    return coeffs(np.array([z0]), np.array([w0]), np.array([az0]),
                  np.array([zf]), np.array([wf]), np.array([azf]), T)


def altitude_minimum(z0, w0, az0, zf, wf, azf, T):
    """Return (tau_m, z_min) of the interior minimum of the planned altitude
    (Eqs. 46-49), or (None, None) if the planned altitude has none."""
    c1, c2, c3 = [float(x[0]) for x in _z_coeffs(z0, w0, az0, zf, wf, azf, T)]
    # dz/dtau = -w = 0  ->  5c3 t^4 + 4c2 t^3 + 3c1 t^2 + azf t - wf = 0  (47)
    cand = real_roots([5 * c3, 4 * c2, 3 * c1, azf, -wf])
    best = (None, None)
    for t in cand:
        if 1e-6 * T < t < T * (1 - 1e-9):
            if 20 * c3 * t**3 + 12 * c2 * t**2 + 6 * c1 * t + azf > 0:  # (49)
                z = c3 * t**5 + c2 * t**4 + c1 * t**3 + 0.5 * azf * t**2 - wf * t + zf
                if best[1] is None or z < best[1]:
                    best = (t, z)
    return best


def excursion_quintic(z0, w0, az0, zf, wf, azf, tm):
    """Eq. (51)-(52): q5..q0 in T* such that z(tm; T*) = zf."""
    dz = z0 - zf
    q5 = -wf * tm + azf * tm**2 / 2
    q4 = (az0 - 3 * azf) * tm**3 / 2
    q3 = (4 * w0 + 6 * wf - (2 * az0 - 3 * azf) * tm / 2) * tm**3
    q2 = (10 * dz - (7 * w0 + 8 * wf) * tm + (az0 - azf) * tm**2 / 2) * tm**3
    q1 = (-15 * dz + 3 * (w0 + wf) * tm) * tm**4
    q0 = 6 * dz * tm**5
    return np.array([q5, q4, q3, q2, q1, q0])


def prevent_excursion(z0, w0, az0, zf, wf, azf, T, tol=0.5, mode="exact",
                      max_iter=25):
    """Sec. 6.2: shrink/adjust T until the planned altitude never dips below zf.

    mode = "exact"  : solve the quintic (51) (companion-matrix roots)
    mode = "paper"  : quartic (53) with wf = azf = 0 (closed form), then the
                      convex combination T <- (T + T*)/2 recommended in the paper
    Returns (T_new, corrected_flag)."""
    corrected = False
    for _ in range(max_iter):
        tm, zmin = altitude_minimum(z0, w0, az0, zf, wf, azf, T)
        if tm is None or zmin >= zf - tol:
            break
        corrected = True
        q = excursion_quintic(z0, w0, az0, zf, wf, azf, tm)
        if mode == "paper":
            q = q.copy(); q[0] = 0.0
            q4 = excursion_quintic(z0, w0, az0, zf, 0.0, 0.0, tm)
            cand = real_roots(q4[1:])
        else:
            cand = real_roots(q)
        cand = cand[cand > tm * 1.0001]
        if cand.size == 0:
            T = 0.9 * T          # fallback: shorten time-to-go
            continue
        Ts = float(cand[np.argmin(np.abs(cand - T))])
        T = 0.5 * (T + Ts) if mode == "paper" else Ts
    return T, corrected


# --------------------------------------------------------- the guidance phase
class MinJerkPhase:
    """One guidance segment.  Call ``start`` once, then alternately
    ``command`` (acceleration to hold over the next step) and ``update``
    (new navigation state).

    Parameters
    ----------
    rf, vf, af : terminal position, velocity, TOTAL kinematic acceleration
    Gamma0     : initial weight on final time (Sec. 7.1)
    dt         : guidance cycle
    t_freeze   : coefficients frozen once tgo <= t_freeze (Sec. 7)
    t_countdown: below this, tgo is no longer re-solved but counted down
                 (the quartic degenerates as the state converges to the target;
                 coefficients are still refreshed until t_freeze)
    z_index    : index of the altitude component (None disables Sec. 6)
    backup_tgo : callable(r, v) -> tgo used if the quartic has no positive root
                 at the very first call (Eqs. 36-37)
    """

    def __init__(self, rf, vf, af, Gamma0, dt, t_freeze=2.0, t_countdown=8.0,
                 z_index=2,
                 excursion=True, excursion_mode="exact", excursion_tol=0.5,
                 backup_tgo=None, update_gamma=True, accel_limit=None,
                 g_model=None):
        self.rf, self.vf, self.af = map(lambda x: np.atleast_1d(np.asarray(x, float)), (rf, vf, af))
        self.Gamma = Gamma0
        self.dt = dt
        self.t_freeze = t_freeze
        self.t_countdown = t_countdown
        self.z_index = z_index
        self.excursion = excursion and z_index is not None
        self.excursion_mode = excursion_mode
        self.excursion_tol = excursion_tol
        self.backup_tgo = backup_tgo
        self.update_gamma = update_gamma
        # extension (not in paper): thrust-feasibility guard on the excursion
        # correction.  accel_limit() -> max thrust acceleration available.
        self.accel_limit = accel_limit
        self.g_model = None if g_model is None else np.atleast_1d(g_model)
        self.log = dict(tgo=[], Gamma=[], excursion=[], backup=[])

    # -------------------------------------------------------------- helpers
    def _peak_thrust_accel(self, r, v, a, T, n=40):
        c = coeffs(r, v, a, self.rf, self.vf, self.af, T)
        taus = np.linspace(0, T, n)
        return max(np.linalg.norm(eval_state(c, self.rf, self.vf, self.af, t)[2]
                                  - self.g_model) for t in taus)

    def _excursion(self, r, v, a, T):
        if not self.excursion:
            return T, False
        k = self.z_index
        Tn, exc = prevent_excursion(r[k], v[k], a[k], self.rf[k], self.vf[k],
                                    self.af[k], T, tol=self.excursion_tol,
                                    mode=self.excursion_mode)
        if exc and self.accel_limit is not None and Tn < T:
            amax = self.accel_limit()
            if self._peak_thrust_accel(r, v, a, Tn) > amax:
                lo, hi = Tn, T          # back off toward the unconstrained T
                if self._peak_thrust_accel(r, v, a, hi) > amax:
                    return T, exc
                for _ in range(20):
                    mid = 0.5 * (lo + hi)
                    if self._peak_thrust_accel(r, v, a, mid) > amax:
                        lo = mid
                    else:
                        hi = mid
                Tn = hi
        return Tn, exc

    def _set(self, r, v, a, T):
        self.T = T
        self.c = coeffs(r, v, a, self.rf, self.vf, self.af, T)

    # ---------------------------------------------------------------- API
    def start(self, r, v, a):
        r, v, a = map(np.atleast_1d, (r, v, a))
        T = solve_tgo(r, v, a, self.rf, self.vf, self.af, self.Gamma)
        backup = False
        if T is None:
            backup = True
            T = self.backup_tgo(r, v) if self.backup_tgo else \
                3.0 * np.linalg.norm(r - self.rf) / max(np.linalg.norm(v), 1.0) + 10
        T, exc = self._excursion(r, v, a, T)
        self._set(r, v, a, T)
        self._record(exc, backup)
        return T

    def command(self):
        """Predicted acceleration a_hat at tau = T - dt (Sec. 5)."""
        tau = max(self.T - self.dt, 0.0)
        return eval_state(self.c, self.rf, self.vf, self.af, tau)[2]

    def planned(self, n=200):
        tau = np.linspace(self.T, 0, n)
        return tau, np.array([eval_state(self.c, self.rf, self.vf, self.af, t)[0] for t in tau])

    def update(self, r, v, a):
        r, v, a = map(np.atleast_1d, (r, v, a))
        That = self.T - self.dt
        if That <= self.t_freeze:            # freeze coefficients near the end
            self.T = max(That, 0.0)
            self._record(False, False)
            return self.T
        if That <= self.t_countdown:
            self._set(r, v, a, That)
            self._record(False, False)
            return self.T
        rh, vh, ah = eval_state(self.c, self.rf, self.vf, self.af, That)
        if self.update_gamma:                 # Eq. (38)
            self.Gamma = gamma_for_tgo(rh, vh, ah, self.rf, self.vf, self.af, That)
        T = solve_tgo(r, v, a, self.rf, self.vf, self.af, self.Gamma)
        backup = T is None
        if backup:
            T = That
        T, exc = self._excursion(r, v, a, T)
        T = max(T, self.t_freeze + 1e-3)
        self._set(r, v, a, T)
        self._record(exc, backup)
        return T

    @property
    def done(self):
        return self.T <= 1e-9

    def _record(self, exc, backup):
        self.log["tgo"].append(self.T)
        self.log["Gamma"].append(self.Gamma)
        self.log["excursion"].append(exc)
        self.log["backup"].append(backup)
