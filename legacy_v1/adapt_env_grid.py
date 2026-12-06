"""Adapt the UK tidal-environment grid (teammate's work) to our site list.

Usage: python3 adapt_env_grid.py <uk_tidal_environment.csv> <sites.csv> <stations_dir> <pipeline_out_dir> <out_dir>

For each site, takes grid cells within RADIUS_KM that are shallow enough for a lagoon wall (depth <= MAX_DEPTH_M):
  - tidal range (median), depth, slope
  - share of those cells inside a protected area (any / SAC / SPA)
Sites with no tide gauge data get a 0D lagoon run from the nearest gauge's tide curve,
scaled by (grid range at site / grid range at gauge), which cancels the grid model's own bias.
Writes site_grid_metrics.csv and physical_from_grid.csv.
"""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P

GRID, SITES, ST, PO, OUT = sys.argv[1:6]
RADIUS_KM, MAX_DEPTH_M = 5.0, 20.0
os.makedirs(OUT, exist_ok=True)
cols = ["latitude_deg", "longitude_deg", "depth_below_lat_m", "seabed_slope_deg", "any_included_mpa_overlap",
        "marine_sac_overlap", "marine_spa_overlap", "distance_to_included_mpa_km", "mean_spring_range_m",
        "mean_tidal_range_m"]
g = pd.read_csv(GRID, usecols=cols)
g = g[g.mean_tidal_range_m.notna()]
lat, lon = g.latitude_deg.values, g.longitude_deg.values
sites = pd.read_csv(SITES)
prof = {p["station"]: p for p in json.load(open(f"{PO}/station_profiles.json"))}


def km(la, lo):
    return np.hypot((lat - la) * 111.0, (lon - lo) * 111.0 * np.cos(np.radians(la)))


def grid_range_at(la, lo):
    dist = km(la, lo)
    return float(g.mean_tidal_range_m.values[np.argmin(dist)])


rows = []
for s in sites.to_dict("records"):
    dist = km(s["lat"], s["lon"])
    sub = g[(dist <= RADIUS_KM) & (g.depth_below_lat_m <= MAX_DEPTH_M)]
    if sub.empty:
        sub = g[dist <= RADIUS_KM]
    rows.append(dict(site_id=s["site_id"], grid_cells=len(sub),
                     grid_mean_range_m=round(sub.mean_tidal_range_m.median(), 2),
                     grid_spring_range_m=round(sub.mean_spring_range_m.median(), 2),
                     median_depth_m=round(sub.depth_below_lat_m.median(), 1),
                     median_slope_deg=round(sub.seabed_slope_deg.median(), 3),
                     protected_area_overlap_pct=round(100 * sub.any_included_mpa_overlap.mean(), 1),
                     sac_overlap_pct=round(100 * sub.marine_sac_overlap.mean(), 1),
                     spa_overlap_pct=round(100 * sub.marine_spa_overlap.mean(), 1)))
m = pd.DataFrame(rows)
m.to_csv(f"{OUT}/site_grid_metrics.csv", index=False)

# physical for sites whose own gauge has no data: scale nearest gauge's curve
ok_gauges = {k: v for k, v in prof.items() if v.get("status") == "ok"}
phys = []
for s in sites.to_dict("records"):
    gcode = str(s["nearest_gauges"]).split(";")[0]
    if gcode in ok_gauges:
        continue
    ref = min(ok_gauges.values(), key=lambda p: np.hypot(p["lat"] - s["lat"], (p["lon"] - s["lon"]) * np.cos(np.radians(s["lat"]))))
    r_site = float(m.loc[m.site_id == s["site_id"], "grid_mean_range_m"].iloc[0])
    r_ref = grid_range_at(ref["lat"], ref["lon"])
    k = r_site / r_ref
    meta, d = P.read_station(os.path.join(ST, ref["station"]))
    d = d[(d.flag == "") & (d.h > -90)]
    y = ref["reference_year"]
    a = d[d.t.dt.year == y]
    coef, *_ = np.linalg.lstsq(P.design(a.t.values), a.h.values, rcond=None)
    tt = np.arange(np.datetime64(f"{y}-01-01T00:00"), np.datetime64(f"{y + 1}-01-01T00:00"), np.timedelta64(15, "m"))
    sea = P.design(tt) @ coef
    sea = coef[0] + (sea - coef[0]) * k
    sea2 = np.interp(np.arange(0, len(sea) * 6) / 6.0, np.arange(len(sea)), sea)
    area = float(s["lagoon_area_km2"]) * 1e6
    nt = max(4, round(1.4 * s["lagoon_area_km2"]))
    sl = 100.0 * s["lagoon_area_km2"]
    R = ref["mean_range_m"] * k
    best = None
    for mode in ("two-way", "ebb"):
        hs, he = P.optimise(sea2[: 30 * 576], 150.0, area, nt, sl, R, mode)
        E, pk = P.lagoon(sea2, 150.0, area, nt, sl, hs, he, mode)
        gwh = E / 3.6e12
        if best is None or gwh > best[0]:
            best = (gwh, mode, hs, he)
    gwh, mode, hs, he = best
    dens = gwh / s["lagoon_area_km2"]
    phys.append(dict(site_id=s["site_id"], gauge=f"{ref['station']} scaled x{k:.2f}",
                     score=int(round(min(100, 100 * dens / 90))), confidence="low",
                     mean_range_m=round(R, 2), spring_range_m=round(ref["spring_range_m"] * k, 2),
                     lagoon_area_km2=float(s["lagoon_area_km2"]), annual_GWh=round(gwh, 1),
                     installed_MW=float(nt * 20), capacity_factor=round(gwh * 1e3 / (nt * 20 * 8766), 3),
                     best_mode=mode, energy_density_GWh_per_km2_yr=round(dens, 1),
                     data_note=f"no local gauge; tide curve from {ref['station']} scaled by grid range ratio {k:.2f}"))
pd.DataFrame(phys).to_csv(f"{OUT}/physical_from_grid.csv", index=False)
print(m.to_string(index=False))
print(pd.DataFrame(phys)[["site_id", "gauge", "mean_range_m", "annual_GWh", "score"]].to_string(index=False))
