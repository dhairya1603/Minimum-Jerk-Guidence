"""WGS-84 geodesy, zonal gravity (J2, J3, J4) and the landing-site frame."""
import numpy as np

MU = 3.986004418e14
RE = 6378137.0
F = 1 / 298.257223563
E2 = F * (2 - F)
OMEGA = 7.292115e-5
J2, J3, J4 = 1.08262668e-3, -2.53265649e-6, -1.61962159e-6
W_ECEF = np.array([0.0, 0.0, OMEGA])


def geodetic_to_ecef(lat, lon, h):
    sl, cl = np.sin(lat), np.cos(lat)
    N = RE / np.sqrt(1 - E2 * sl * sl)
    return np.array([(N + h) * cl * np.cos(lon), (N + h) * cl * np.sin(lon),
                     (N * (1 - E2) + h) * sl])


def ecef_to_geodetic(r):
    x, y, z = r
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1 - E2))
    for _ in range(5):
        N = RE / np.sqrt(1 - E2 * np.sin(lat) ** 2)
        h = p / np.cos(lat) - N
        lat = np.arctan2(z, p * (1 - E2 * N / (N + h)))
    N = RE / np.sqrt(1 - E2 * np.sin(lat) ** 2)
    h = p / np.cos(lat) - N
    return lat, lon, h


def gravity(r, nzonal=4):
    """Gravitational acceleration (no centrifugal) in ECEF, zonal terms to J4
    (nzonal=0 -> point mass, 2 -> J2 only)."""
    x, y, z = r
    rn = np.linalg.norm(r)
    s = z / rn
    q = RE / rn
    k = -MU / rn**3
    fxy, fz = 1.0, 1.0
    extra_z = 0.0
    if nzonal >= 2:
        fxy += -1.5 * J2 * q**2 * (5 * s**2 - 1)
        fz += 1.5 * J2 * q**2 * (3 - 5 * s**2)
    if nzonal >= 3:
        fxy += 2.5 * J3 * q**3 * (3 * s - 7 * s**3)
        extra_z = 1.5 * J3 * q**3 * rn * (10 * s**2 - 35.0 / 3.0 * s**4 - 1)
    if nzonal >= 4:
        fxy += -0.625 * J4 * q**4 * (3 - 42 * s**2 + 63 * s**4)
        fz += -0.625 * J4 * q**4 * (15 - 70 * s**2 + 63 * s**4)
    return k * np.array([x * fxy, y * fxy, z * fz + extra_z])


def potential(r, nzonal=4):
    rn = np.linalg.norm(r); s = r[2] / rn; q = RE / rn
    P2 = 0.5 * (3 * s**2 - 1); P3 = 0.5 * (5 * s**3 - 3 * s); P4 = (35 * s**4 - 30 * s**2 + 3) / 8
    U = 1.0
    if nzonal >= 2: U -= J2 * q**2 * P2
    if nzonal >= 3: U -= J3 * q**3 * P3
    if nzonal >= 4: U -= J4 * q**4 * P4
    return MU / rn * U


class LandingFrame:
    """Pad-fixed frame L: origin at pad (geodetic lat, lon, h), Z = geodetic
    up, X = downrange along azimuth `az` (from north), Y = Z x X."""

    def __init__(self, lat_deg, lon_deg, h_pad=0.0, az_deg=90.0):
        self.lat, self.lon = np.radians(lat_deg), np.radians(lon_deg)
        self.h_pad = h_pad
        self.r0 = geodetic_to_ecef(self.lat, self.lon, h_pad)
        sl, cl, so, co = np.sin(self.lat), np.cos(self.lat), np.sin(self.lon), np.cos(self.lon)
        east = np.array([-so, co, 0.0]); north = np.array([-sl * co, -sl * so, cl])
        up = np.array([cl * co, cl * so, sl])
        az = np.radians(az_deg)
        X = np.sin(az) * east + np.cos(az) * north
        Z = up
        Y = np.cross(Z, X)
        self.C = np.vstack([X, Y, Z])          # rows: L axes in ECEF -> v_L = C v_E
        self.w_L = self.C @ W_ECEF
        self.east_L, self.north_L = self.C @ east, self.C @ north

    def to_ecef(self, rL, vL):
        return self.r0 + self.C.T @ rL, self.C.T @ vL

    def from_ecef(self, rE, vE):
        return self.C @ (rE - self.r0), self.C @ vE

    def vec_to_L(self, vE):
        return self.C @ vE

    def vec_to_E(self, vL):
        return self.C.T @ vL

    def g_eff_L(self, rL, nzonal=2):
        """Gravity + centrifugal at L-position, expressed in L (onboard model)."""
        rE = self.r0 + self.C.T @ rL
        gE = gravity(rE, nzonal) - np.cross(W_ECEF, np.cross(W_ECEF, rE))
        return self.C @ gE

    def altitude(self, rL):
        return ecef_to_geodetic(self.r0 + self.C.T @ rL)[2]
