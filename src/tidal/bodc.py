"""Reader for BODC (British Oceanographic Data Centre) UK tide-gauge yearly text files.

Each data row looks like:   1) 2015/01/01 00:00:00     4.123      0.051
i.e. index, date, time, sea level (m, Admiralty Chart Datum), flag, residual, flag.
Flags: M = improbable value, N = null value, T = interpolated value.
"""
import glob
import os
import re

import pandas as pd

ROW = re.compile(r"^\s*\d+\)\s+(\S+)\s+(\S+)\s+(-?[\d.]+)([A-Z]?)\s+(-?[\d.]+)([A-Z]?)")
HDR = re.compile(r"^(Site|Latitude|Longitude|Port):\s+(.+?)\s*$")


def read_station(folder):
    """Return (metadata dict, DataFrame[t, h, flag]) for one station folder of yearly files."""
    meta, frames = {}, []
    for f in sorted(glob.glob(os.path.join(folder, "*.txt"))):
        recs = []
        with open(f, errors="ignore") as fh:
            for line in fh:
                m = ROW.match(line)
                if m:
                    recs.append((m[1] + " " + m[2], float(m[3]), m[4]))
                elif not recs:
                    h = HDR.match(line)
                    if h:
                        meta[h[1]] = h[2]
        d = pd.DataFrame(recs, columns=["t", "h", "flag"])
        d["t"] = pd.to_datetime(d["t"], format="%Y/%m/%d %H:%M:%S")
        frames.append(d)
    d = pd.concat(frames, ignore_index=True).drop_duplicates("t").sort_values("t").reset_index(drop=True)
    return meta, d
