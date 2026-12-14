"""Earth-return lander: blunt capsule flying heat-shield first with
throttleable retro-engines in the forebody (thrust directed INTO the
oncoming flow - supersonic/subsonic retro-propulsion, SRP).

Models
------
* Engine: T = throttle * T_vac_max - p_amb * A_exit  (ambient back-pressure),
  mdot = throttle * T_vac_max / (Isp_vac g0)  (chamber-set mass flow).
* Aerodynamics (body axis b = thrust direction, flow from the heat shield):
      F_aero = q S [ CA(M, alpha) * eta_A(CT) * b + CN(M, alpha) * eta_N(CT) * n ]
  CT = T / (q S) is the thrust coefficient; eta(CT) is the fraction of
  "engine-off" aerodynamic force that survives the plume/shock interaction.
  - peripheral nozzles: drag ~preserved for CT <~ 1, lost above CT ~ 3
    (Korzun, Braun & Cruz 2009; Jarvinen & Adams data)
  - central nozzle   : little/no preservation, decays quickly with CT
* All coefficient tables are engineering estimates for a 4.5 m, Apollo-like
  blunt body; replace with CFD / wind-tunnel data for a real vehicle.
"""
import numpy as np
from .atmosphere import us76

G0 = 9.80665


class Vehicle:
    def __init__(self, **kw):
        self.diam = 4.5
        self.S = np.pi * self.diam**2 / 4
        self.m0 = 13200.0
        self.m_dry = 7800.0
        self.Tvac_max = 260e3
        self.throttle_min = 0.30
        self.A_exit = 0.30               # total nozzle exit area [m^2]
        self.Isp_vac = 310.0
        self.Tdot_max = 150e3            # thrust rate limit [N/s]
        self.slew_max = np.radians(20)   # attitude (thrust-direction) rate [rad/s]
        self.nozzle = "peripheral"       # or "central"
        self.CT_ref = 2.0                # peripheral: 50 % drag loss point
        self.CT_width = 0.35
        self.CT_central = 0.15           # central: e-folding CT
        # axial-force coefficient vs Mach (heat shield first, alpha = 0)
        self.M_tab = np.array([0.0, 0.4, 0.6, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0])
        self.CA_tab = np.array([0.80, 0.82, 0.86, 0.95, 1.02, 1.12, 1.25, 1.33, 1.38, 1.42, 1.45])
        self.CNa = 0.10                  # normal-force slope [1/rad]
        self.Cdc = 1.0                   # side cross-flow drag coefficient
        self.A_side = 4.5 * 3.6          # side (planform) area [m^2]
        self.rho_scale = 1.0             # truth density dispersion
        self.CA_scale = 1.0              # dispersion knobs (truth model)
        self.eta_scale = 1.0
        self.thrust_scale = 1.0
        self.isp_scale = 1.0
        self.__dict__.update(kw)

    # ------------------------------------------------------------ engine
    def thrust_limits(self, h):
        p = us76(h)[1]
        return (self.throttle_min * self.Tvac_max - p * self.A_exit,
                self.Tvac_max - p * self.A_exit)

    def throttle_for(self, T, h):
        p = us76(h)[1]
        return (T + p * self.A_exit) / self.Tvac_max

    def mdot(self, T, h):
        thr = self.throttle_for(T / self.thrust_scale, h)
        return -thr * self.Tvac_max / (self.Isp_vac * self.isp_scale * G0)

    # ------------------------------------------------------- aerodynamics
    def eta(self, CT):
        """Fraction of engine-off aerodynamic force retained with plume."""
        CT = max(CT, 0.0) / self.eta_scale
        if self.nozzle == "central":
            return float(np.exp(-CT / self.CT_central))
        return float(1.0 / (1.0 + np.exp(min((CT - self.CT_ref) / self.CT_width, 60.0))))

    def aero_force(self, v_air, b, T, h):
        """Aerodynamic force [N] given air-relative velocity v_air (vehicle
        velocity minus wind), body/thrust axis unit vector b, thrust T [N]."""
        Vt = np.linalg.norm(v_air)
        if Vt < 1e-3:
            return np.zeros(3), dict(q=0.0, M=0.0, alpha=0.0, CT=np.inf, eta=0.0)
        _, _, rho, a_snd = us76(h)
        q = 0.5 * rho * self.rho_scale * Vt**2
        M = Vt / a_snd
        w = -v_air / Vt                                  # direction air moves past body
        # alpha: angle between thrust axis b and the direction OPPOSITE to motion
        cosal = np.clip(b @ (-v_air / Vt), -1.0, 1.0)
        alpha = np.arccos(cosal)
        CA0 = np.interp(M, self.M_tab, self.CA_tab) * self.CA_scale
        CT = T / (q * self.S) if T > 0 else 0.0
        e = self.eta(CT)
        FA = q * self.S * CA0 * cosal * e * b
        wperp = w - (w @ b) * b
        nrm = np.linalg.norm(wperp)
        FN = np.zeros(3)
        if nrm > 1e-9:
            CN = self.CNa * np.sin(alpha) * abs(cosal) + \
                 self.Cdc * (self.A_side / self.S) * np.sin(alpha)**2
            FN = q * self.S * CN * e * (wperp / nrm)
        return FA + FN, dict(q=q, M=M, alpha=np.degrees(alpha), CT=CT, eta=e)
