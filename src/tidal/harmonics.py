"""Harmonic tidal analysis by ordinary least squares.

A tide is modelled as a constant (mean sea level) plus a sum of sinusoids whose
frequencies are fixed by astronomy (the constituents: M2, S2, K1, ...).
Only the amplitude and phase of each constituent are unknown, so the problem is
linear: write each sinusoid as a cos term plus a sin term and solve

    h(t) = b0 + sum_k [ a_k cos(w_k t + u_k) + c_k sin(w_k t + u_k) ] * f_k

for (b0, a_k, c_k) with least squares. Amplitude = hypot(a_k, c_k).

f_k and u_k are the nodal corrections: the Moon's orbit precesses over 18.61
years, which slowly modulates the size (f) and timing (u) of lunar constituents.
"""
import numpy as np

# Constituent periods in hours.
CONST = {"M2": 12.4206012, "S2": 12.0, "N2": 12.65834751, "K2": 11.96723606,
         "K1": 23.93447213, "O1": 25.81933871, "P1": 24.06588766, "Q1": 26.868350,
         "L2": 12.19162085, "NU2": 12.62600509, "MU2": 12.8717576, "2N2": 12.90537297,
         "M4": 6.210300601, "MS4": 6.103339275, "MN4": 6.269173724, "M6": 4.140200401,
         "M8": 3.105150301, "MSf": 354.3670666, "Sa": 8766.15265, "Ssa": 4383.076325}
NAMES = list(CONST)
T0 = np.datetime64("2000-01-01T00:00")


def nodal(t):
    """Nodal amplitude factors f and phase corrections u (radians), Schureman approximations.
    N is the longitude of the Moon's ascending node (18.61-year cycle)."""
    days = (t - np.datetime64("2000-01-01T12:00")) / np.timedelta64(1, "D")
    N = np.radians(125.0445 - 0.0529539 * days)
    c, s = np.cos(N), np.sin(N)
    fM2 = 1.0004 - 0.0373 * c + 0.0002 * np.cos(2 * N)
    uM2 = np.radians(-2.14 * s)
    fK1 = 1.0060 + 0.1150 * c - 0.0088 * np.cos(2 * N)
    uK1 = np.radians(-8.86 * s + 0.68 * np.sin(2 * N))
    fO1 = 1.0089 + 0.1871 * c - 0.0147 * np.cos(2 * N)
    uO1 = np.radians(10.80 * s - 1.34 * np.sin(2 * N))
    fK2 = 1.0241 + 0.2863 * c + 0.0083 * np.cos(2 * N)
    uK2 = np.radians(-17.74 * s + 0.68 * np.sin(2 * N))
    one, zero = np.ones_like(c), np.zeros_like(c)
    return {"M2": (fM2, uM2), "N2": (fM2, uM2), "2N2": (fM2, uM2), "MU2": (fM2, uM2), "NU2": (fM2, uM2),
            "L2": (fM2, uM2), "S2": (one, zero), "K2": (fK2, uK2), "K1": (fK1, uK1), "O1": (fO1, uO1),
            "Q1": (fO1, uO1), "P1": (one, zero), "M4": (fM2 ** 2, 2 * uM2), "MN4": (fM2 ** 2, 2 * uM2),
            "MS4": (fM2, uM2), "M6": (fM2 ** 3, 3 * uM2), "M8": (fM2 ** 4, 4 * uM2), "MSf": (fM2, -uM2),
            "Sa": (one, zero), "Ssa": (one, zero)}


def design(t, nodal_corr=True):
    """Design matrix X with columns [1, cos, sin, cos, sin, ...] evaluated at times t."""
    th = (t - T0) / np.timedelta64(1, "h")
    cols = [np.ones_like(th, dtype=float)]
    nf = nodal(t) if nodal_corr else None
    for n in NAMES:
        w = 2 * np.pi / CONST[n]
        f, u = nf[n] if nf else (1.0, 0.0)
        cols += [f * np.cos(w * th + u), f * np.sin(w * th + u)]
    return np.column_stack(cols)


def fit(t, h):
    """Least-squares fit. Returns (coefficients b, amplitudes dict, residuals)."""
    X = design(t)
    b, *_ = np.linalg.lstsq(X, h, rcond=None)
    res = h - X @ b
    return b, amplitudes(b), res


def amplitudes(b):
    return {n: float(np.hypot(b[1 + 2 * i], b[2 + 2 * i])) for i, n in enumerate(NAMES)}


def predict(t, b, nodal_corr=True):
    return design(t, nodal_corr) @ b


def one_year_tide(b, year, step_min=15):
    """Rebuild a nodal-mean tide for one calendar year from fitted coefficients.
    Nodal-mean (f=1, u=0) puts every station on the same footing regardless of fit year."""
    tt = np.arange(np.datetime64(f"{year}-01-01T00:00"), np.datetime64(f"{year + 1}-01-01T00:00"),
                   np.timedelta64(step_min, "m"))
    return tt, predict(tt, b, nodal_corr=False)


def tidal_ranges(sea):
    """Successive high-water minus low-water ranges of a smooth predicted series."""
    s = np.asarray(sea)
    hw = s[1:-1][(s[:-2] < s[1:-1]) & (s[2:] <= s[1:-1])]
    lw = s[1:-1][(s[:-2] > s[1:-1]) & (s[2:] >= s[1:-1])]
    n = min(len(hw), len(lw))
    return np.abs(hw[:n] - lw[:n])
