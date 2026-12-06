"""Physical factor per candidate site, from the gauge pipeline outputs.

Usage: python3 physical_sites.py <sites.csv> <pipeline_out_dir> <physical.csv>
Takes each site's nearest gauge, the 0D run for the site's lagoon area (nearest of 5/10/20/50 km2),
and scores it with the same rule as the physical model: score = min(100, 100 * GWh_per_km2 / 90).
Sites whose gauge has no data get empty values (to be filled once the gauge is downloaded).
"""
import sys, json
import pandas as pd

sites = pd.read_csv(sys.argv[1])
prof = {p["station"]: p for p in json.load(open(f"{sys.argv[2]}/station_profiles.json"))}
runs = pd.read_csv(f"{sys.argv[2]}/lagoon_runs.csv")
rows = []
for s in sites.to_dict("records"):
    g = str(s["nearest_gauges"]).split(";")[0]
    p = prof.get(g)
    row = {"site_id": s["site_id"], "gauge": g}
    if not p or p.get("status") != "ok":
        row.update(score=None, confidence=None, mean_range_m=None, spring_range_m=None,
                   lagoon_area_km2=s["lagoon_area_km2"], annual_GWh=None, installed_MW=None,
                   capacity_factor=None, best_mode=None, energy_density_GWh_per_km2_yr=None,
                   data_note=f"no usable data for gauge {g}")
        rows.append(row)
        continue
    areas = sorted(runs.area_km2.unique())
    a = min(areas, key=lambda x: abs(x - s["lagoon_area_km2"]))
    r = runs[(runs.station == g) & (runs.area_km2 == a)]
    best = r.loc[r.annual_GWh.idxmax()]
    dens = best.annual_GWh / a
    nf, npar = len(p["full_years"]), len(p["partial_years"])
    conf = "high" if nf >= 2 else "medium" if (nf == 1 or npar >= 3) else "low"
    row.update(score=int(round(min(100, 100 * dens / 90))), confidence=conf,
               mean_range_m=p["mean_range_m"], spring_range_m=p["spring_range_m"],
               lagoon_area_km2=float(a), annual_GWh=best.annual_GWh,
               installed_MW=float(best.turbines * 20), capacity_factor=best.capacity_factor,
               best_mode=best["mode"], energy_density_GWh_per_km2_yr=round(dens, 1),
               data_note="" if a == s["lagoon_area_km2"] else f"area rounded to {a} km2 run")
    rows.append(row)
pd.DataFrame(rows).to_csv(sys.argv[3], index=False)
print(pd.DataFrame(rows)[["site_id", "gauge", "score", "confidence", "mean_range_m", "annual_GWh"]].to_string(index=False))
