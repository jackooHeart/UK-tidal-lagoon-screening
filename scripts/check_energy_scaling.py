"""Check the rule of thumb 'energy error ~ 2 x range error' with the actual 0D model.

Why we expect 2: lagoon energy is roughly (stored volume) x (head). Both are proportional
to tidal range R, so E ~ R^2, and d(ln E) / d(ln R) = 2.

Method: take a station's cleaned tide, stretch it about mean sea level by factors
0.90 ... 1.10 (i.e. change the range by -10% ... +10%), rerun the lagoon model, and fit
the slope of ln(E) against ln(scale). That slope is the elasticity.

Usage: python scripts/check_energy_scaling.py <stations_dir>
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from run_v2 import energy, ranges_from_coeffs  # noqa: E402
from tidal.bodc import read_station  # noqa: E402
from tidal.cleaning import clean_station, triage_years  # noqa: E402

STATIONS = ["AVO", "HEY", "ILF"]          # Severn, Morecambe Bay, North Devon: high-range sites
SCALES = [0.90, 0.95, 1.00, 1.05, 1.10]


def main(src):
    rows = []
    for code in STATIONS:
        meta, raw = read_station(os.path.join(src, code))
        d, _ = clean_station(code, raw)
        _, fits = triage_years(code, d)
        b = np.mean([f["b"] for f in fits], axis=0)
        R, sea = ranges_from_coeffs(b)
        msl = sea.mean()
        es = []
        for k in SCALES:
            s = msl + k * (sea - msl)
            e = energy(s, k * R, "two-way")
            es.append(e)
            rows.append(dict(station=code, scale=k, range_m=round(k * R, 3), GWh=round(e, 1)))
        slope = np.polyfit(np.log(SCALES), np.log(es), 1)[0]
        rows.append(dict(station=code, scale="elasticity", range_m=None, GWh=round(slope, 2)))
        print(code, "elasticity d lnE / d lnR = %.2f" % slope, flush=True)
    out = os.path.join(os.path.dirname(__file__), "..", "results", "v2", "energy_scaling_check.csv")
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(sys.argv[1])
