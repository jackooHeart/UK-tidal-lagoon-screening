"""Hour-by-hour lagoon output and the storage needed to supply a flat load ("Tides for AI").

`lagoon_ts` uses exactly the same physics and state machine as `tidal.lagoon.lagoon`, but
returns power at every time step instead of only the yearly total, so the two agree on
annual energy to the last digit (tested in tests/test_core.py).
"""
import math

import numpy as np

from .lagoon import G, RHO


def lagoon_ts(sea, dt, area_m2, n_turb, sluice_m2, hs, he, mode="two-way",
              diam=7.2, rated=20e6, eff=0.88, cd=1.0):
    """Return power (W) at every step. Same arguments as tidal.lagoon.lagoon."""
    at = math.pi * diam ** 2 / 4
    cap = n_turb * rated
    hin = sea[0]
    st = "hold"
    k_t = n_turb * cd * at
    k_s = cd * (sluice_m2 + n_turb * at)
    h_prev = 0.0
    P = np.zeros(len(sea))
    for i, hout in enumerate(sea):
        h = hout - hin
        ah = abs(h)
        gen_ok = mode == "two-way" or h < 0
        if st == "hold":
            if ah >= hs and gen_ok:
                st = "gen"
            elif mode == "ebb" and h > 0.05:
                st = "fill"
        elif st == "gen" and ah <= he:
            st = "sl"
        elif st in ("sl", "fill") and (ah < 0.05 or h * h_prev < 0):
            st = "hold"
        q = 0.0
        if st == "gen":
            q = k_t * math.sqrt(2 * G * ah)
            p = eff * RHO * G * q * ah
            if p > cap:
                p = cap
                q = p / (eff * RHO * G * ah)
            P[i] = p
            q = math.copysign(q, h)
        elif st in ("sl", "fill"):
            q = math.copysign(k_s * math.sqrt(2 * G * ah), h)
        hin += q / area_m2 * dt
        h_prev = h
    return P


def supply_stats(hourly_mw, load_mw, round_trip=0.85):
    """How well hourly tidal output (MW) serves a constant load.

    Returns the share of hours covered by tide alone, the longest run of hours below the
    load, and the smallest battery (MWh) that keeps the load supplied all year, charged
    from surplus and discharged into deficits with the given round-trip efficiency.
    The battery size is the largest drawdown of the cumulative energy balance, run over
    two years back to back so the result does not depend on the starting charge.
    """
    hr = np.asarray(hourly_mw, float)
    eta = math.sqrt(round_trip)
    net = np.where(hr >= load_mw, (hr - load_mw) * eta, (hr - load_mw) / eta)
    feasible = net.sum() >= 0
    cum = np.concatenate([[0.0], np.cumsum(np.concatenate([net, net]))])
    storage = float((np.maximum.accumulate(cum) - cum).max()) if feasible else float("nan")
    longest = run = 0
    for below in hr < load_mw:
        run = run + 1 if below else 0
        longest = max(longest, run)
    return dict(load_MW=load_mw, hours_tide_alone_pct=100 * float((hr >= load_mw).mean()),
                longest_gap_h=longest, storage_MWh=storage)
