"""Is the start/stop-head optimiser grid coarse enough to cause energy jumps?

v1 searches start heads in 0.5 m steps and end heads in {0.5, 1.0, 1.5, 2.0} m. At a
low-range site only two or three start heads are tried, so a tiny change in the tide can
flip the optimum to a different grid point and move energy by several percent.
This script reruns selected gauges with a 0.1 m grid and compares.

Usage: python scripts/check_head_grid.py <stations_dir>
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from run_v2 import AREA_KM2, energy, ranges_from_coeffs  # noqa: E402
from tidal.bodc import read_station  # noqa: E402
from tidal.cleaning import clean_station, triage_years  # noqa: E402
from tidal.lagoon import lagoon  # noqa: E402

STATIONS = ["CRO", "KIN", "PTM", "AVO"]


def fine_energy(sea, R):
    sea5 = np.interp(np.arange(0, len(sea) * 6) / 6.0, np.arange(len(sea)), sea)
    dt, A = 150.0, AREA_KM2 * 1e6
    nt, sl = max(4, round(1.4 * AREA_KM2)), 100.0 * AREA_KM2
    month = sea5[: 30 * 576]
    best = (-1, None)
    for hs in np.arange(1.0, max(1.5, 0.75 * R) + 1e-9, 0.1):
        for he in np.arange(0.3, hs - 0.39, 0.1):
            e, _ = lagoon(month, dt, A, nt, sl, hs, he, "two-way")
            if e > best[0]:
                best = (e, (hs, he))
    hs, he = best[1]
    return lagoon(sea5, dt, A, nt, sl, hs, he, "two-way")[0] / 3.6e12, hs, he


def main(src):
    rows = []
    for code in STATIONS:
        _, raw = read_station(os.path.join(src, code))
        d, _ = clean_station(code, raw)
        _, fits = triage_years(code, d)
        b = np.mean([f["b"] for f in fits], axis=0)
        R, sea = ranges_from_coeffs(b)
        coarse = energy(sea, R, "two-way")
        fine, hs, he = fine_energy(sea, R)
        rows.append(dict(station=code, range_m=round(R, 2), GWh_coarse_grid=round(coarse, 1),
                         GWh_fine_grid=round(fine, 1), fine_start_head=round(hs, 1), fine_end_head=round(he, 1),
                         change_pct=round((fine / coarse - 1) * 100, 1)))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(os.path.dirname(__file__), "..", "results", "v2",
                                           "head_grid_check.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
