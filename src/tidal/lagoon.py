"""0D ("zero-dimensional") tidal lagoon model, unchanged from v1 so that v1 vs v2
differences come from the data, not the physics.

The lagoon is one well-mixed basin with a single water level. Each time step:
  head h = sea level - lagoon level
  turbine flow  Q = n * Cd * A_turbine * sqrt(2 g |h|)     (orifice equation)
  power         P = efficiency * rho * g * Q * |h|          (capped at rated power)
  lagoon level += Q * dt / basin area
A simple state machine holds water until the head reaches a start head, generates
until it falls to an end head, then sluices to refill/empty. Start and end heads are
chosen by grid search to maximise energy on 30 days of tide.
"""
import math

import numpy as np

G, RHO = 9.81, 1025.0


def lagoon(sea, dt, area_m2, n_turb, sluice_m2, hs, he, mode="two-way",
           diam=7.2, rated=20e6, eff=0.88, cd=1.0):
    """Return (energy J, peak W). sea: water levels outside (m, any datum)."""
    at = math.pi * diam ** 2 / 4
    cap = n_turb * rated
    hin = sea[0]
    st = "hold"
    E = 0.0
    pk = 0.0
    k_t = n_turb * cd * at
    k_s = cd * (sluice_m2 + n_turb * at)
    h_prev = 0.0
    for hout in sea:
        h = hout - hin
        ah = abs(h)
        # ebb generation = lagoon higher than sea (h < 0)
        gen_ok = mode == "two-way" or h < 0
        if st == "hold":
            if ah >= hs and gen_ok:
                st = "gen"
            elif mode == "ebb" and h > 0.05:
                st = "fill"
        elif st == "gen" and ah <= he:
            st = "sl"
        elif st in ("sl", "fill") and (ah < 0.05 or h * h_prev < 0):
            # levels have met: stop when close OR when the head has changed sign
            # (a coarse step can jump past the 5 cm band and would otherwise keep sluicing)
            st = "hold"
        q = 0.0
        if st == "gen":
            q = k_t * math.sqrt(2 * G * ah)
            p = eff * RHO * G * q * ah
            if p > cap:
                p = cap
                q = p / (eff * RHO * G * ah)
            E += p * dt
            if p > pk:
                pk = p
            q = math.copysign(q, h)
        elif st in ("sl", "fill"):
            q = math.copysign(k_s * math.sqrt(2 * G * ah), h)
        hin += q / area_m2 * dt
        h_prev = h
    return E, pk


def optimise(sea, dt, area, n, sl, R, mode):
    best = (-1, None)
    for hs in np.arange(1.0, max(1.5, 0.75 * R), 0.5):
        for he in (0.5, 1.0, 1.5, 2.0):
            if he >= hs - 0.4:
                continue
            e, _ = lagoon(sea, dt, area, n, sl, hs, he, mode)
            if e > best[0]:
                best = (e, (round(float(hs), 1), he))
    return best[1]


