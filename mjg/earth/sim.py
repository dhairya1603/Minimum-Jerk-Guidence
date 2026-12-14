"""Closed-loop Earth landing simulation with minimum-jerk guidance.

Truth : WGS-84 ellipsoid, gravity with J2-J4, rotating Earth (Coriolis and
        centrifugal), US76 atmosphere (+density dispersion, wind), capsule
        aerodynamics with retro-plume drag interaction, ambient-pressure thrust,
        variable mass, thrust-magnitude / thrust-rate / attitude-slew limits.
Guidance (Eqs. 21-53, unchanged) plans TOTAL kinematic acceleration in the
        pad-fixed frame L.  What changes for Earth is everything around it:
   1. acceleration "state" fed to the law = accelerometer specific force +
      onboard gravity model (J2 + centrifugal) - Coriolis,
   2. the commanded acceleration is INVERTED through the onboard force model
      (gravity J2, Coriolis, aerodynamics incl. plume shielding) to get the
      thrust vector - a fixed-point iteration, since aero depends on the
      thrust direction (attitude) and on CT = T/(qS),
   3. thrust bounds become altitude dependent (exit-pressure loss),
   4. thrust-direction slew-rate limit (strap-down engines + attitude loop).
"""
import copy
import numpy as np
from ..minjerk import MinJerkPhase
from .geodesy import LandingFrame, gravity, W_ECEF, ecef_to_geodetic
from .vehicle import Vehicle


def _rotate_toward(b0, b1, max_ang):
    c = np.clip(b0 @ b1, -1, 1)
    ang = np.arccos(c)
    if ang <= max_ang or ang < 1e-12:
        return b1
    axis = np.cross(b0, b1)
    n = np.linalg.norm(axis)
    if n < 1e-12:                       # antiparallel: pick any perpendicular
        axis = np.cross(b0, [1, 0, 0]) if abs(b0[0]) < 0.9 else np.cross(b0, [0, 1, 0])
        n = np.linalg.norm(axis)
    k = axis / n
    return b0 * np.cos(max_ang) + np.cross(k, b0) * np.sin(max_ang) + k * (k @ b0) * (1 - np.cos(max_ang))


class Log(dict):
    def add(self, **kw):
        for k, v in kw.items():
            self.setdefault(k, []).append(np.copy(v))

    def arr(self):
        return {k: np.array(v) for k, v in self.items()}


class EarthLanding:
    def __init__(self, lat=28.5, lon=-80.6, az=90.0, h_pad=0.0, vehicle=None,
                 onboard_vehicle=None, wind=None, wind_known=False,
                 nzonal_truth=4, nzonal_onboard=2, plume_aware=True,
                 aero_aware=True, dt=0.1, nsub=5, nav_noise=None, rng=None,
                 accel_state="model"):
        self.L = LandingFrame(lat, lon, h_pad, az)
        self.veh = vehicle or Vehicle()
        self.obv = onboard_vehicle or Vehicle()             # nominal onboard copy
        self.wind = wind                                     # callable h -> wind in L
        self.wind_known = wind_known
        self.nzt, self.nzo = nzonal_truth, nzonal_onboard
        self.plume_aware, self.aero_aware = plume_aware, aero_aware
        self.dt, self.nsub = dt, nsub
        self.nav_noise = nav_noise
        self.max_steps = 6000
        # "model": acceleration state = (applied thrust + ONBOARD aero estimate)/m
        #          + onboard gravity - Coriolis  (consistent with the plan;
        #          aero/wind errors act as r,v disturbances - recommended)
        # "imu"  : accelerometer specific force + onboard gravity - Coriolis
        self.accel_state = accel_state
        # onboard thrust-scale estimator (accelerometer vs commanded thrust),
        # updated only where aero uncertainty cannot bias it: q < 30 Pa, or the
        # onboard aero estimate (plume-shielded) is < 1 % of thrust
        self.k_hat, self.k_tau, self.k_qmax, self.k_band = 1.0, 3.0, 30.0, 0.05
        self.estimate_thrust = True
        self.rng = rng or np.random.default_rng(0)

    # -------------------------------------------------------------- truth
    def _wind_L(self, h):
        return np.zeros(3) if self.wind is None else self.wind(h)

    def truth_deriv(self, rE, vE, m, FT_L, b_L):
        lat, lon, h = ecef_to_geodetic(rE)
        vL = self.L.vec_to_L(vE)
        Fa_L, info = self.veh.aero_force(vL - self._wind_L(h), b_L, np.linalg.norm(FT_L), h)
        F_E = self.L.vec_to_E(FT_L + Fa_L)
        aE = gravity(rE, self.nzt) - 2 * np.cross(W_ECEF, vE) \
            - np.cross(W_ECEF, np.cross(W_ECEF, rE)) + F_E / m
        T = np.linalg.norm(FT_L)
        return aE, (self.veh.mdot(T, h) if T > 0 else 0.0), Fa_L, info, h

    def propagate(self, st):
        hstep = self.dt / self.nsub
        rE, vE, m = st["rE"], st["vE"], st["m"]
        FT, b = st["FT"], st["b"]
        for _ in range(self.nsub):
            def f(r, v, mm):
                a, md, *_ = self.truth_deriv(r, v, mm, FT, b)
                return v, a, md
            k1 = f(rE, vE, m)
            k2 = f(rE + hstep / 2 * k1[0], vE + hstep / 2 * k1[1], m + hstep / 2 * k1[2])
            k3 = f(rE + hstep / 2 * k2[0], vE + hstep / 2 * k2[1], m + hstep / 2 * k2[2])
            k4 = f(rE + hstep * k3[0], vE + hstep * k3[1], m + hstep * k3[2])
            rE = rE + hstep / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            vE = vE + hstep / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            m = m + hstep / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        st.update(rE=rE, vE=vE, m=m, t=st["t"] + self.dt)

    # ---------------------------------------------------- onboard models
    def nav(self, st):
        rL, vL = self.L.from_ecef(st["rE"], st["vE"])
        if self.nav_noise is not None:
            rL = rL + self.rng.normal(0, self.nav_noise[0], 3)
            vL = vL + self.rng.normal(0, self.nav_noise[1], 3)
        return rL, vL

    def g_onboard(self, rL):
        return self.L.g_eff_L(rL, self.nzo)

    def onboard_aero(self, rL, vL, b, T):
        if not self.aero_aware:
            return np.zeros(3)
        h = rL[2] + self.L.h_pad
        w = self._wind_L(h) if self.wind_known else np.zeros(3)
        if self.plume_aware:
            return self.obv.aero_force(vL - w, b, T, h)[0]
        return self.obv.aero_force(vL - w, b, 0.0, h)[0]     # plume-blind model

    def invert(self, a_cmd, rL, vL, m, b_guess):
        """Thrust vector (L frame) producing kinematic acceleration a_cmd."""
        F_req = m * (a_cmd - self.g_onboard(rL) + 2 * np.cross(self.L.w_L, vL))
        FT = F_req - self.onboard_aero(rL, vL, b_guess, np.linalg.norm(F_req))
        for _ in range(8):
            T = np.linalg.norm(FT)
            b = FT / T if T > 1e-6 else b_guess
            FT_new = F_req - self.onboard_aero(rL, vL, b, T)
            if np.linalg.norm(FT_new - FT) < 1e-3 * max(T, 1.0):
                FT = FT_new; break
            FT = 0.5 * FT + 0.5 * FT_new
        return FT

    # ------------------------------------------------------------- phase
    def run_phase(self, guid, st, phase, log, vertical=False, perturb=None, hold_xy=(0.0, 0.0)):
        dt = self.dt
        pert = sorted(perturb or [], key=lambda p: p[0])

        def measured_accel():
            rL, vL = self.nav(st)
            _, _, Fa, info, h = self.truth_deriv(st["rE"], st["vE"], st["m"], st["FT"], st["b"])
            Fa_est = self.onboard_aero(rL, vL, st["b"], st["T"])
            f_imu = (st["FT"] + Fa) / st["m"]               # accelerometer
            if self.estimate_thrust and st["T"] > 0 and \
                    (info["q"] < self.k_qmax or np.linalg.norm(Fa_est) < 0.01 * st["T"]):
                k_meas = ((f_imu * st["m"] - Fa_est) @ st["b"]) / st["T"]
                self.k_hat += (self.dt / self.k_tau) * (k_meas - self.k_hat)
                self.k_hat = float(np.clip(self.k_hat, 1 - self.k_band, 1 + self.k_band))
            if self.accel_state == "imu":
                f = f_imu
            else:
                f = (st["T"] * self.k_hat * st["b"] + Fa_est) / st["m"]
            a = f + self.g_onboard(rL) - 2 * np.cross(self.L.w_L, vL)
            return rL, vL, a, Fa, info, h

        rL, vL, a, Fa, info, h = measured_accel()
        (guid.start(rL[2:], vL[2:], a[2:]) if vertical else guid.start(rL, vL, a))
        ixy = np.zeros(2)                                    # Phase III integrator
        k = 0
        while not guid.done and k < self.max_steps:
            ac = guid.command()
            if vertical:
                # horizontal station-keeping (PID) during the 1-D vertical descent
                exy = rL[:2] - np.asarray(hold_xy)
                ixy = ixy + exy * dt
                axy = -1.2 * vL[:2] - 0.36 * exy - 0.04 * ixy
                ac = np.array([axy[0], axy[1], ac[0]])
            FTc = self.invert(ac, rL, vL, st["m"], st["b"])
            Fn = np.linalg.norm(FTc)
            bc = FTc / Fn if Fn > 1e-6 else st["b"]
            Tc = Fn / self.k_hat                            # engine command
            # actuator limits: slew, thrust rate, altitude-dependent bounds
            b = _rotate_toward(st["b"], bc, self.veh.slew_max * dt)
            Tmin, Tmax = self.veh.thrust_limits(h)
            Tdot = np.clip((Tc - st["T"]) / dt, -self.veh.Tdot_max, self.veh.Tdot_max)
            T = float(np.clip(st["T"] + Tdot * dt, Tmin, Tmax))
            if st["m"] <= self.veh.m_dry:          # propellant depleted
                T = 0.0; st["depleted"] = True
            T_true = T * self.veh.thrust_scale
            st.update(FT=T_true * b, b=b, T=T)
            beta = np.degrees(np.arctan2(b[2], np.sign(b[0] if abs(b[0]) > 1e-9 else 1) * np.hypot(b[0], b[1])))
            log.add(t=st["t"], r=rL, v=vL, a=a, acmd=ac, T=T, Tcmd=Tc, Tmin=Tmin, Tmax=Tmax,
                    b=b, beta=beta, tilt=np.degrees(np.arccos(np.clip(b[2], -1, 1))),
                    m=st["m"], h=h, q=info["q"], M=info["M"], alpha=info["alpha"],
                    CT=min(info["CT"], 99.0), eta=info["eta"], Fa=Fa,
                    throttle=self.veh.throttle_for(T, h), tgo=guid.T, k_hat=self.k_hat,
                    Gamma=getattr(guid, "Gamma", np.nan), phase=phase)
            self.propagate(st)
            while pert and st["t"] >= pert[0][0]:
                _, dr, dv = pert.pop(0)
                st["rE"] = st["rE"] + self.L.vec_to_E(dr); st["vE"] = st["vE"] + self.L.vec_to_E(dv)
            rL, vL, a, Fa, info, h = measured_accel()
            (guid.update(rL[2:], vL[2:], a[2:]) if vertical else guid.update(rL, vL, a))
            k += 1
            if vertical and rL[2] <= 0.0:                # ground contact
                st["touchdown"] = True
                break
        return st

    # ------------------------------------------- constraint-aware initial tgo
    def select_tgo(self, rL, vL, a0, m, rf, vf, af, T_grid=None, n=30,
                   margins=(1.05, 0.90)):
        """Scan candidate time-to-go values; for each, evaluate the min-jerk plan,
        invert it through the onboard force model (gravity, Coriolis, aero with
        plume shielding) and keep candidates whose required thrust stays within
        [1.05 Tmin(h), 0.90 Tmax(h)].  Return the feasible T with the least
        estimated propellant (or the least-violating T if none is feasible)."""
        from ..minjerk import coeffs, eval_state
        T_grid = np.arange(15.0, 121.0, 1.0) if T_grid is None else T_grid
        best_ok, best_bad = (None, np.inf), (None, np.inf)
        for T in T_grid:
            c = coeffs(rL, vL, a0, rf, vf, af, T)
            viol, imp = 0.0, 0.0
            b = -vL / max(np.linalg.norm(vL), 1e-3)
            for tau in np.linspace(T, 0.0, n):
                r, v, a = eval_state(c, rf, vf, af, tau)
                F_req = m * (a - self.g_onboard(r) + 2 * np.cross(self.L.w_L, v))
                Fa = self.onboard_aero(r, v, b, np.linalg.norm(F_req))
                FT = F_req - Fa
                Tn = np.linalg.norm(FT)
                b = FT / Tn if Tn > 1e-6 else b
                lo, hi = self.obv.thrust_limits(max(r[2], 0.0) + self.L.h_pad)
                viol += max(0.0, margins[0] * lo - Tn) + max(0.0, Tn - margins[1] * hi)
                imp += Tn * T / n
            if viol <= 0 and imp < best_ok[1]:
                best_ok = (T, imp)
            if viol < best_bad[1]:
                best_bad = (T, viol)
        return (best_ok[0], True) if best_ok[0] is not None else (best_bad[0], False)

    # ------------------------------------------------------------ mission
    def initial_state(self, rL0, vL0, T0_frac=0.45):
        rE, vE = self.L.to_ecef(np.asarray(rL0, float), np.asarray(vL0, float))
        h = ecef_to_geodetic(rE)[2]
        # engine lit at hand-over, thrust axis retrograde to the air-relative velocity
        v_air = np.asarray(vL0, float) - self._wind_L(h)
        b = -v_air / np.linalg.norm(v_air)
        p_amb_T = self.veh.thrust_limits(h)
        T0 = T0_frac * self.veh.Tvac_max - (self.veh.Tvac_max - p_amb_T[1])
        return dict(t=0.0, rE=rE, vE=vE, m=self.veh.m0, b=b, T=T0,
                    FT=T0 * self.veh.thrust_scale * b)

    def fly(self, rL0, vL0, retarget=(0.0, 0.0), Gammas=(None, None, None),
            excursion=True, phases=(1, 2, 3), perturb=None, T0_frac=0.45,
            tgo_targets=("auto", 25.0, 15.0), hover_alt=(100.0, 20.0)):
        st = self.initial_state(rL0, vL0, T0_frac)
        log = Log()
        z3 = np.zeros(3)
        gpad = self.g_onboard(np.zeros(3))
        from ..minjerk import gamma_for_tgo
        if 1 in phases:
            rf = np.array([0.0, 0.0, hover_alt[0]])
            rL, vL = self.nav(st)
            a0 = (st["T"] * self.k_hat * st["b"] + self.onboard_aero(rL, vL, st["b"], st["T"])) / st["m"] \
                + self.g_onboard(rL) - 2 * np.cross(self.L.w_L, vL)
            if Gammas[0] is not None:
                G = Gammas[0]
            else:
                T1 = tgo_targets[0]
                if T1 == "auto":
                    T1, self.tgo_feasible = self.select_tgo(rL, vL, a0, st["m"], rf, z3, z3)
                self.T1 = T1
                G = gamma_for_tgo(rL, vL, a0, rf, z3, z3, T1)
            guard = lambda: 0.95 * self.veh.thrust_limits(st_h(st, self))[1] / st["m"]
            g1 = MinJerkPhase(rf, z3, z3, G, self.dt, excursion=excursion,
                              accel_limit=guard, g_model=gpad,
                              backup_tgo=lambda r, v: 1.6 * np.linalg.norm(r - rf) / max(np.linalg.norm(v), 5))
            st = self.run_phase(g1, st, 1, log, perturb=perturb)
            self.G1 = G
        if 2 in phases:
            rf = np.array([retarget[0], retarget[1], hover_alt[1]])
            rL, vL = self.nav(st)
            G = Gammas[1] if Gammas[1] is not None else gamma_for_tgo(
                np.array([0, 0, hover_alt[0]]), z3, z3, np.array([0, 0, hover_alt[1]]), z3, z3, tgo_targets[1])
            g2 = MinJerkPhase(rf, z3, z3, G, self.dt, excursion=excursion)
            st = self.run_phase(g2, st, 2, log)
        if 3 in phases:
            o1 = np.zeros(1)
            G = Gammas[2] if Gammas[2] is not None else gamma_for_tgo(
                np.array([hover_alt[1]]), o1, o1, o1, o1, o1, tgo_targets[2])
            g3 = MinJerkPhase([0.0], [0.0], [0.0], G, self.dt, z_index=0, excursion=excursion)
            st = self.run_phase(g3, st, 3, log, vertical=True, hold_xy=retarget)
        out = log.arr()
        rL, vL = self.L.from_ecef(st["rE"], st["vE"])
        out["final"] = dict(r=rL, v=vL, m=st["m"], t=st["t"], depleted=st.get("depleted", False),
                            h=ecef_to_geodetic(st["rE"])[2])
        return out


def st_h(st, sim):
    return ecef_to_geodetic(st["rE"])[2]
