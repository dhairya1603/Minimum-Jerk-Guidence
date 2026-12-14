"""Closed-form polynomial roots (paper Appendix 2), with Newton polishing.

The paper insists on analytic (non-iterative) root finding so that the guidance
can run on low-speed flight processors.  We implement Ferrari's method for the
quartic via the resolvent cubic of Eq. (88) and Cardano for the cubic, using
complex arithmetic so no branch logic is needed.  Two Newton steps polish the
roots; ``numpy.roots`` is used only as a safety net (and for the quintic of
Sec. 6, which has no closed form).
"""
import cmath
import numpy as np

_EPS = 1e-12


def cubic_roots(q3, q2, q1, q0):
    """All three (complex) roots of q3 x^3 + q2 x^2 + q1 x + q0 = 0 (Cardano)."""
    if abs(q3) < _EPS:
        return quadratic_roots(q2, q1, q0)
    b2, b1, b0 = q2 / q3, q1 / q3, q0 / q3
    c = b1 - b2 * b2 / 3.0                       # Eq. (101)
    d = 2.0 * b2 ** 3 / 27.0 - b2 * b1 / 3.0 + b0  # Eq. (102) (typo in paper)
    disc = d * d / 4.0 + c ** 3 / 27.0           # discriminant Delta
    sq = cmath.sqrt(disc)
    w3 = -d / 2.0 + sq
    if abs(w3) < 1e-14:
        w3 = -d / 2.0 - sq
    w = w3 ** (1.0 / 3.0) if abs(w3) > 0 else 0.0
    omega = complex(-0.5, np.sqrt(3) / 2)
    roots = []
    for k in range(3):
        wk = w * omega ** k
        yk = wk - (c / (3.0 * wk) if abs(wk) > 1e-14 else 0.0)
        roots.append(yk - b2 / 3.0)
    return roots


def quadratic_roots(a, b, c):
    if abs(a) < _EPS:
        return [] if abs(b) < _EPS else [complex(-c / b)]
    s = cmath.sqrt(b * b - 4 * a * c)
    return [(-b + s) / (2 * a), (-b - s) / (2 * a)]


def quartic_roots(p4, p3, p2, p1, p0):
    """All four roots of p4 x^4 + p3 x^3 + p2 x^2 + p1 x + p0 (Ferrari, App. 2)."""
    if abs(p4) < _EPS * max(1.0, abs(p3), abs(p2), abs(p1), abs(p0)):
        return cubic_roots(p3, p2, p1, p0)
    a3, a2, a1, a0 = p3 / p4, p2 / p4, p1 / p4, p0 / p4
    p = a2 - 3 * a3 ** 2 / 8.0                                   # Eq. (75)
    q = a1 - a2 * a3 / 2.0 + a3 ** 3 / 8.0                       # Eq. (76)
    r = a0 - a1 * a3 / 4.0 + a2 * a3 ** 2 / 16.0 - 3 * a3 ** 4 / 256.0  # (77)
    shift = -a3 / 4.0
    scale = max(1.0, abs(p), abs(q) ** (2 / 3), abs(r) ** 0.5)
    if abs(q) < 1e-12 * scale ** 1.5:                            # biquadratic
        zs = []
        for z2 in quadratic_roots(1.0, p, r):
            s = cmath.sqrt(z2)
            zs += [s, -s]
        return [z + shift for z in zs]
    # resolvent cubic, Eq. (88): u^3 - p u^2 - 4 r u + (4 p r - q^2) = 0
    us = cubic_roots(1.0, -p, -4 * r, 4 * p * r - q * q)
    # root selection (Sec. "Selection of root of cubic"): smallest residue of
    # Eq. (112), preferring a root with u - p away from zero
    best, best_res = None, np.inf
    for u in us:
        if abs(u - p) < 1e-14:
            continue
        res = abs(0.25 * (u * u - q * q / (u - p)) - r)
        res += 1e-9 * (1.0 / abs(u - p))
        if res < best_res:
            best, best_res = u, res
    u = best
    s = cmath.sqrt(u - p)
    zs = quadratic_roots(1.0, s, u / 2.0 - q / (2 * s)) + \
         quadratic_roots(1.0, -s, u / 2.0 + q / (2 * s))
    return [z + shift for z in zs]


def _polish(coeffs, x, n=3):
    dc = np.polyder(coeffs)
    for _ in range(n):
        f = np.polyval(coeffs, x)
        df = np.polyval(dc, x)
        if df == 0:
            break
        x = x - f / df
    return x


def real_roots(coeffs, imag_tol=1e-6):
    """Real roots of a polynomial (highest power first).  Degree <= 4 is solved
    in closed form; degree 5 falls back to the companion matrix."""
    c = np.asarray(coeffs, dtype=float)
    nz = np.flatnonzero(np.abs(c) > 0)
    if nz.size == 0:
        return np.array([])
    c = c[nz[0]:]
    deg = len(c) - 1
    if deg == 4:
        rts = quartic_roots(*c)
    elif deg == 3:
        rts = cubic_roots(*c)
    elif deg == 2:
        rts = quadratic_roots(*c)
    elif deg == 1:
        rts = [complex(-c[1] / c[0])]
    elif deg == 0:
        return np.array([])
    else:
        rts = list(np.roots(c))
    out = []
    for z in rts:
        z = complex(z)
        mag = max(1.0, abs(z))
        if abs(z.imag) <= imag_tol * mag:
            out.append(_polish(c, z.real))
        else:
            # near-double real root: polish and accept if it really is a root
            x = _polish(c, z.real, 6)
            sc = np.polyval(np.abs(c), abs(x)) + 1e-30
            if abs(np.polyval(c, x)) / sc < 1e-9 and abs(z.imag) < 1e-3 * mag:
                out.append(x)
    out = np.array(out, dtype=float)
    # safety net: verify against numpy for degree<=4
    if deg <= 4:
        sc = np.polyval(np.abs(c), np.abs(out)) + 1e-30
        bad = np.abs(np.polyval(c, out)) / sc > 1e-6
        if bad.any():
            nr = np.roots(c)
            out = np.array([_polish(c, z.real) for z in nr
                            if abs(z.imag) <= imag_tol * max(1, abs(z))])
    return np.sort(out)


def smallest_positive_root(coeffs, tmin=1e-6):
    r = real_roots(coeffs)
    r = r[r > tmin]
    return float(r.min()) if r.size else None
