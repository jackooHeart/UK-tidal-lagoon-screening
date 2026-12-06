"""v2 pipeline: clean -> triage years -> fit -> ranges with uncertainty -> 0D lagoon energy.

Usage:  python scripts/run_v2.py <stations_dir> <out_dir>
        stations_dir holds one folder per gauge, e.g. AVO/2004AVO.txt (BODC yearly files)

Outputs (in out_dir):
  cleaning_log.csv     records removed per station, by rule
  station_years.csv    every station-year with coverage, fit results and keep/exclude decision
  station_summary.csv  ranges with year-to-year uncertainty, confidence, energy with interval
  lowwater_check.csv   range with and without the clipped-low-water rule (tests the clipping idea)
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from tidal import harmonics as H  # noqa: E402
from tidal.bodc import read_station  # noqa: E402
from tidal.cleaning import RULES, REC_PER_YEAR, clean_station, triage_years  # noqa: E402
from tidal.lagoon import lagoon, optimise  # noqa: E402

REF_YEAR = 2015          # calendar year used to rebuild every nodal-mean tide (same footing for all)
AREA_KM2 = 10            # lagoon size used for the site comparison (as in v1 site records)


def ranges_from_coeffs(b):
    _, sea = H.one_year_tide(b, REF_YEAR)
    r = H.tidal_ranges(sea)
    return float(r.mean()), sea


def energy(sea, R, mode):
    """Annual GWh for a 10 km2 lagoon, v1 settings: 14 turbines, 1000 m2 sluices, 2.5-min steps."""
    if R < 2.0:
        return 0.0
    sea5 = np.interp(np.arange(0, len(sea) * 6) / 6.0, np.arange(len(sea)), sea)
    dt, A = 150.0, AREA_KM2 * 1e6
    nt, sl = max(4, round(1.4 * AREA_KM2)), 100.0 * AREA_KM2
    hs, he = optimise(sea5[: 30 * 576], dt, A, nt, sl, R, mode)
    E, _ = lagoon(sea5, dt, A, nt, sl, hs, he, mode)
    return E / 3.6e12


def summarise(code, meta, d, yt, fits):
    out = dict(station=code, site=meta.get("Site", code), lat=float(meta.get("Latitude", "nan")),
               lon=float(meta.get("Longitude", "nan")))
    fallback = False
    if not fits:
        # Rule 6 fallback: no year passes, but keep the best year with >= 25% usable as LOW confidence
        cand = yt.sort_values("usable_pct", ascending=False)
        if len(cand) and cand.iloc[0].usable_pct >= 25:
            y = int(cand.iloc[0].year)
            g = d[(d.year == y) & d.keep]
            b, amp, _ = H.fit(g.t.values, g.h.values)
            fits = [dict(year=y, b=b, amp=amp, usable=cand.iloc[0].usable_pct)]
            fallback = True
        else:
            out.update(status="no usable year", confidence="none")
            return out, None
    yearly_R = [ranges_from_coeffs(f["b"])[0] for f in fits]
    b_mean = np.mean([f["b"] for f in fits], axis=0)
    R, sea = ranges_from_coeffs(b_mean)
    amp = H.amplitudes(b_mean)
    kept_years = [f["year"] for f in fits]
    clean_years = float(d[d.year.isin(kept_years) & d.keep].shape[0] / REC_PER_YEAR)
    n = len(fits)
    if n >= 2:
        sd = float(np.std(yearly_R, ddof=1))
        sd_kind = "year-to-year scatter"
    else:
        sd, sd_kind = np.nan, "single year: no scatter available"
    if fallback or clean_years < 1:
        conf = "low"
    elif n >= 3 and clean_years >= 3:
        conf = "high"
    else:
        conf = "medium"
    out.update(status="ok", years_kept=n, kept_years=" ".join(map(str, kept_years)),
               clean_years=round(clean_years, 2), fallback_year_used=fallback, confidence=conf,
               M2_m=round(amp["M2"], 3), S2_m=round(amp["S2"], 3), M4_m=round(amp["M4"], 3),
               mean_range_m=round(R, 3), range_sd_m=round(sd, 3) if not np.isnan(sd) else None,
               range_sd_basis=sd_kind, spring_range_m=round(2 * (amp["M2"] + amp["S2"]), 3),
               neap_range_m=round(2 * (amp["M2"] - amp["S2"]), 3))
    return out, sea


def main(src, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    logs, years, summ, lw = [], [], [], []
    for folder in sorted(glob.glob(os.path.join(src, "[A-Z][A-Z][A-Z]"))):
        code = os.path.basename(folder)
        meta, raw = read_station(folder)
        d, log = clean_station(code, raw)
        yt, fits = triage_years(code, d)
        log["years_in_files"] = len(yt)
        log["years_kept"] = int((yt.decision == "kept").sum())
        log["years_excluded"] = int((yt.decision != "kept").sum())
        logs.append(log)
        years.append(yt)
        s, sea = summarise(code, meta, d, yt, fits)
        if sea is not None:
            R = s["mean_range_m"]
            for mode in ("two-way", "ebb"):
                s[f"GWh_{mode}"] = round(energy(sea, R, mode), 1)
            # energy scales with range squared, so relative energy error ~ 2 x relative range error
            if s.get("range_sd_m") is not None:
                rel = 2 * s["range_sd_m"] / R
                s["energy_rel_unc"] = round(rel, 4)
                s["GWh_two-way_low"] = round(s["GWh_two-way"] * (1 - rel), 1)
                s["GWh_two-way_high"] = round(s["GWh_two-way"] * (1 + rel), 1)
            # test the clipping hypothesis: same pipeline with the low-water rule switched off
            if log["clip_rule_triggered"]:
                r2 = dict(RULES, lw_offset_m=1e9, floor_share=1.0)
                d2, _ = clean_station(code, raw, r2)
                yt2, f2 = triage_years(code, d2, r2)
                s2, _ = summarise(code, meta, d2, yt2, f2)
                lw.append(dict(station=code, site=s["site"], lw_offset_m=log["lw_offset_m"],
                               floor_share_pct=log["floor_share_pct"],
                               range_without_rule_m=s2.get("mean_range_m"), range_with_rule_m=R))
        summ.append(s)
        print(code, s.get("site"), s.get("mean_range_m"), s.get("range_sd_m"), s.get("confidence"), flush=True)
    pd.DataFrame(logs).to_csv(os.path.join(out_dir, "cleaning_log.csv"), index=False)
    pd.concat(years).to_csv(os.path.join(out_dir, "station_years.csv"), index=False)
    pd.DataFrame(summ).to_csv(os.path.join(out_dir, "station_summary.csv"), index=False)
    pd.DataFrame(lw, columns=["station", "site", "lw_offset_m", "floor_share_pct", "range_without_rule_m",
                              "range_with_rule_m"]).to_csv(os.path.join(out_dir, "lowwater_check.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
