"""Lunar terminal-phase simulation reproducing paper Sec. 7.

Truth model: spherical Moon, landing-site frame rotating with the Moon
(Coriolis + centrifugal), variable mass, thrust & thrust-rate limits.
Guidance model: flat Moon, constant gravity (as in the paper).
"""
import numpy as np
from .minjerk import MinJerkPhase
from .thrust import ThrustLimiter

MU_MOON = 4.9028e12
R_MOON = 1737.4e3
W_MOON = 2.6617e-6
G0 = 9.81

PAR = dict(Isp=300.0, m0=560.0, Tmax=1600.0, Tmin=640.0, Tdmax=35.0,
           Tdmin=-35.0, g=1.62, dt=0.1, nsub=5, T_hold=1000.0)


def g_model(par=PAR):
    return np.array([0.0, 0.0, -par["g"]])


def truth_accel(r, v, F, m):
    """Kinematic acceleration in the rotating landing frame (X east = downrange,
    Y north, Z up, site on the equator)."""
    R = r + np.array([0.0, 0.0, R_MOON])
    w = np.array([0.0, W_MOON, 0.0])
    g = -MU_MOON * R / np.linalg.norm(R)**3
    return F / m + g - 2 * np.cross(w, v) - np.cross(w, np.cross(w, R))


def propagate(r, v, m, F, dt, n, Isp):
    h = dt / n
    mdot = -np.linalg.norm(F) / (Isp * G0)
    for _ in range(n):
        def f(rr, vv, mm):
            return vv, truth_accel(rr, vv, F, mm)
        k1r, k1v = f(r, v, m)
        k2r, k2v = f(r + h / 2 * k1r, v + h / 2 * k1v, m + h / 2 * mdot)
        k3r, k3v = f(r + h / 2 * k2r, v + h / 2 * k2v, m + h / 2 * mdot)
        k4r, k4v = f(r + h * k3r, v + h * k3v, m + h * mdot)
        r = r + h / 6 * (k1r + 2 * k2r + 2 * k3r + k4r)
        v = v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        m = m + h * mdot
    return r, v, m


def thrust_angles(F):
    Fx, Fy, Fz = F
    h = np.hypot(Fx, Fy)
    beta = np.degrees(np.arctan2(Fz, np.sign(Fx if abs(Fx) > 1e-9 else 1.0) * h))
    alpha = np.degrees(np.arctan2(Fy, abs(Fx) + 1e-12))
    return beta, alpha


class Log(dict):
    def add(self, **kw):
        for k, val in kw.items():
            self.setdefault(k, []).append(np.copy(val))

    def arr(self):
        return {k: np.array(v) for k, v in self.items()}


def run_phase(guid, st, limiter, par=PAR, phase=1, axis_mask=None,
              perturb=None, log=None, rng=None, gmod=None):
    """Fly one guidance segment.  st = dict(t, r, v, m, F).
    axis_mask: for the vertical phase, guidance is 1-D on z; x,y total
    acceleration commanded to zero (paper: Phase III is 1-D)."""
    dt, n = par["dt"], par["nsub"]
    gmod = g_model(par) if gmod is None else gmod
    log = Log() if log is None else log
    # "measured" acceleration state = accelerometer specific force + model
    # gravity (the guidance-model acceleration, which is what Eq. (1) uses)
    a = st["F"] / st["m"] + gmod
    if axis_mask is None:
        guid.start(st["r"], st["v"], a)
    else:
        guid.start(st["r"][2:], st["v"][2:], a[2:])
    pert = sorted(perturb or [], key=lambda p: p[0])
    k = 0
    while not guid.done:
        ac = guid.command()
        if axis_mask is not None:
            ac = np.array([-0.5 * st["v"][0], -0.5 * st["v"][1], ac[0]])
        Fc = st["m"] * (ac - gmod)
        F = limiter.apply(Fc, dt)
        log.add(t=st["t"], r=st["r"], v=st["v"], a=a, acmd=ac, F=F,
                Tcmd=np.linalg.norm(Fc),
                T=np.linalg.norm(F), m=st["m"], tgo=guid.T,
                Gamma=getattr(guid, "Gamma", np.nan), phase=phase,
                beta=thrust_angles(F)[0], alpha=thrust_angles(F)[1])
        r, v, m = propagate(st["r"], st["v"], st["m"], F, dt, n, par["Isp"])
        st.update(t=st["t"] + dt, r=r, v=v, m=m, F=F)
        while pert and st["t"] >= pert[0][0]:
            _, dr, dv = pert.pop(0)
            st["r"] = st["r"] + dr; st["v"] = st["v"] + dv
        a = F / st["m"] + gmod
        if axis_mask is None:
            guid.update(st["r"], st["v"], a)
        else:
            guid.update(st["r"][2:], st["v"][2:], a[2:])
        k += 1
        if k > 20000:
            break
    return st, log


def initial_state(x0=-9500., y0=0., z0=6000., u0=144., v0=0., w0=-44.,
                  alpha0=0., beta0=140., T0=None, par=PAR):
    T0 = par["T_hold"] if T0 is None else T0
    b, al = np.radians(beta0), np.radians(alpha0)
    F = T0 * np.array([np.cos(b) * np.cos(al), np.cos(b) * np.sin(al), np.sin(b)])
    return dict(t=0.0, r=np.array([x0, y0, z0]), v=np.array([u0, v0, w0]),
                m=par["m0"], F=F)


def backup_phase1(r, v):                       # Eq. (36)
    h = r[2]
    return 8e-7 * h**2 - 0.015 * h + 150.8 if h >= 6800 else 1.4e-6 * h**2 - 0.024 * h + 180


def backup_retarget(r, v):                     # Eq. (37)
    d = np.linalg.norm(r)
    return -0.00039 * d**2 + 0.316 * d + 20


def fly_mission(ic=None, retarget=(0.0, 0.0), perturb=None, excursion=True,
                excursion_mode="exact", par=PAR, phases=(1, 2, 3), Gamma0=None,
                feasibility_guard=True,
                guidance="minjerk", tgo_apollo=None, Gamma_ctvg=None):
    from .baselines import ApolloQuadratic, CTVG
    st = initial_state(**(ic or {}), par=par)
    lim = ThrustLimiter(par["Tmin"], par["Tmax"], par["Tdmin"], par["Tdmax"],
                        np.linalg.norm(st["F"]))
    log = Log()
    gmod = g_model(par)
    zero = np.zeros(3)
    dt = par["dt"]
    if 1 in phases:
        G0 = Gamma0 or (0.03 if st["r"][2] >= 6300 else 0.05)
        rf = np.array([0, 0, 100.0])
        if guidance == "minjerk":
            guard = (lambda: 0.95 * par["Tmax"] / st["m"]) if feasibility_guard else None
            g1 = MinJerkPhase(rf, zero, zero, G0, dt, excursion=excursion,
                              excursion_mode=excursion_mode, backup_tgo=backup_phase1,
                              accel_limit=guard, g_model=gmod)
        elif guidance == "apollo":
            g1 = ApolloQuadratic(rf, zero, zero, tgo_apollo, dt)
        else:
            g1 = CTVG(rf, zero, gmod, Gamma_ctvg, dt, tgo_target=tgo_apollo)
        st, log = run_phase(g1, st, lim, par, 1, perturb=perturb, log=log)
        log["g1"] = g1
    if 2 in phases:
        rf = np.array([retarget[0], retarget[1], 20.0])
        if guidance == "minjerk":
            g2 = MinJerkPhase(rf, zero, zero, 0.01, dt, excursion=excursion,
                              excursion_mode=excursion_mode, backup_tgo=backup_retarget)
        elif guidance == "apollo":
            g2 = ApolloQuadratic(rf, zero, zero, 75.0, dt)
        else:
            g2 = CTVG(rf, zero, gmod, Gamma_ctvg, dt, tgo_target=75.0)
        st, log = run_phase(g2, st, lim, par, 2, log=log)
    if 3 in phases:
        g3 = MinJerkPhase([0.0], [0.0], [0.0], 0.005, dt, z_index=0,
                          excursion=excursion, excursion_mode=excursion_mode)
        st, log = run_phase(g3, st, lim, par, 3, axis_mask=True, log=log)
    out = {k: v for k, v in log.arr().items() if k != "g1"}
    out["final"] = st
    return out
