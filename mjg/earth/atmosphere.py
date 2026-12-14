"""U.S. Standard Atmosphere 1976, 0-86 km geometric altitude."""
import numpy as np

R_AIR, GAMMA, G0, R_E0 = 287.05287, 1.4, 9.80665, 6356766.0
_HB = np.array([0.0, 11e3, 20e3, 32e3, 47e3, 51e3, 71e3, 84.852e3])   # geopotential
_LB = np.array([-6.5e-3, 0.0, 1e-3, 2.8e-3, 0.0, -2.8e-3, -2.0e-3, 0.0])
_TB = [288.15]; _PB = [101325.0]
for i in range(len(_HB) - 1):
    dh = _HB[i + 1] - _HB[i]
    T1 = _TB[i] + _LB[i] * dh
    if _LB[i] == 0:
        P1 = _PB[i] * np.exp(-G0 * dh / (R_AIR * _TB[i]))
    else:
        P1 = _PB[i] * (T1 / _TB[i]) ** (-G0 / (R_AIR * _LB[i]))
    _TB.append(T1); _PB.append(P1)
_TB, _PB = np.array(_TB), np.array(_PB)


def us76(h):
    """Return (T [K], p [Pa], rho [kg/m^3], a [m/s]) at geometric altitude h [m]."""
    h = float(np.clip(h, -500.0, 86e3))
    H = R_E0 * h / (R_E0 + h)
    i = int(np.clip(np.searchsorted(_HB, H, side="right") - 1, 0, len(_HB) - 2))
    dh = H - _HB[i]
    T = _TB[i] + _LB[i] * dh
    if _LB[i] == 0:
        p = _PB[i] * np.exp(-G0 * dh / (R_AIR * _TB[i]))
    else:
        p = _PB[i] * (T / _TB[i]) ** (-G0 / (R_AIR * _LB[i]))
    rho = p / (R_AIR * T)
    return T, p, rho, np.sqrt(GAMMA * R_AIR * T)
