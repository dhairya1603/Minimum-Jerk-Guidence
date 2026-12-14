"""Thrust magnitude / thrust-rate limiter of paper Sec. 7, Eqs. (54)-(58)."""
import numpy as np


class ThrustLimiter:
    def __init__(self, Tmin, Tmax, Tdot_min, Tdot_max, T_init):
        self.Tmin, self.Tmax = Tmin, Tmax
        self.Tdmin, self.Tdmax = Tdot_min, Tdot_max
        self.Ta = T_init                       # actual thrust at previous step

    def apply(self, Fc, dt):
        """Fc: commanded thrust force vector [N].  Returns achievable vector."""
        Tc = float(np.linalg.norm(Fc))
        Tdot = np.clip((Tc - self.Ta) / dt, self.Tdmin, self.Tdmax)   # (54)-(55)
        Tr = self.Ta + dt * Tdot                                      # (56)
        Ta = float(np.clip(Tr, self.Tmin, self.Tmax))                 # (57)
        self.Ta = Ta
        if Tc < 1e-9:
            return np.array([0, 0, Ta])
        return Fc * (Ta / Tc)                                         # (58)
