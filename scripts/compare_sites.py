"""Site-level v1 vs v2 comparison with gauge-to-site distance bands.

Usage: python scripts/compare_sites.py
Reads data/sites.csv, data/v1_site_features.csv, data/v1_gauge_profiles.json and
results/v2/station_summary.csv; writes results/v2/site_comparison.csv.

Distance rule (v2):
  < 15 km    use the gauge directly
  15-30 km   usable only after scaling by a modelled range ratio (needs the environment
             grid, not in this repo), so the estimate is flagged and its uncertainty widened
  > 30 km    no energy estimate: the site needs a local tide survey
"""
import json
import math
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def band(km):
    return "<15 km" if km < 15 else ("15-30 km" if km <= 30 else ">30 km")


def kendall_tau(a, b):
    """Kendall's rank correlation: share of concordant minus discordant pairs (no ties handling)."""
    n, s = len(a), 0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
    return s / (n * (n - 1) / 2)


def main():
    sites = pd.read_csv(os.path.join(ROOT, "data", "sites.csv"))
    v1 = pd.read_csv(os.path.join(ROOT, "data", "v1_site_features.csv")).set_index("site_id")
    v2 = pd.read_csv(os.path.join(ROOT, "results", "v2", "station_summary.csv")).set_index("station")
    gauges = {c: (r.lat, r.lon) for c, r in v2.iterrows()}
    # fair baseline: the frozen v1 code rerun on the same files (results/v1_baseline)
    b1 = pd.read_csv(os.path.join(ROOT, "results", "v1_baseline", "lagoon_runs.csv"))
    b1 = b1[(b1.area_km2 == 10) & (b1["mode"] == "two-way")].set_index("station").annual_GWh
    for p in json.load(open(os.path.join(ROOT, "data", "v1_gauge_profiles.json"))):
        gauges.setdefault(p["station"], (p["lat"], p["lon"]))
    rows = []
    for _, s in sites.iterrows():
        assigned = s.nearest_gauges if isinstance(s.nearest_gauges, str) and s.nearest_gauges != "NONE" else None
        dists = {c: haversine_km(s.lat, s.lon, *ll) for c, ll in gauges.items()}
        nearest = min(dists, key=dists.get)
        g = assigned or nearest
        km = dists[g]
        row = dict(site_id=s.site_id, site=s["name"], gauge=g, gauge_assigned_in_v1=bool(assigned),
                   distance_km=round(km, 1), distance_band=band(km),
                   v1_mean_range_m=v1.loc[s.site_id, "physical__mean_range_m"],
                   v1_GWh_as_reported=v1.loc[s.site_id, "physical__annual_GWh"],
                   v1_GWh=b1.get(g, np.nan) if assigned else np.nan)
        if km > 30:
            row["v2_status"] = "needs local tide survey (no estimate)"
        elif g not in v2.index:
            row["v2_status"] = "gauge data not in this repo"
        else:
            r = v2.loc[g]
            row.update(v2_mean_range_m=r.mean_range_m, v2_range_sd_m=r.range_sd_m, v2_confidence=r.confidence,
                       v2_GWh=r["GWh_two-way"], v2_GWh_low=r.get("GWh_two-way_low"),
                       v2_GWh_high=r.get("GWh_two-way_high"))
            row["v2_status"] = "direct" if km < 15 else "flagged: needs grid range ratio"
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(ROOT, "results", "v2", "site_comparison.csv"), index=False)
    both = out.dropna(subset=["v2_GWh", "v1_GWh"])
    tau = kendall_tau(both.v1_GWh.values, both.v2_GWh.values)
    print(out[["site", "gauge", "distance_km", "distance_band", "v1_GWh_as_reported", "v1_GWh", "v2_GWh", "v2_status"]].to_string())
    print("\nBands:", out.distance_band.value_counts().to_dict())
    print("Kendall tau (v1 vs v2 energy, %d sites with both): %.3f" % (len(both), tau))
    with open(os.path.join(ROOT, "results", "v2", "site_stats.json"), "w") as f:
        json.dump(dict(bands=out.distance_band.value_counts().to_dict(), kendall_tau=round(tau, 3),
                       n_sites_compared=int(len(both))), f, indent=1)


if __name__ == "__main__":
    main()
