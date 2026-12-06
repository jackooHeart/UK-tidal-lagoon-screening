"""Turn pipeline outputs into fine-tuning data for AutoScientist.

Usage: python3 build_dataset.py <pipeline_out_dir> <dataset_out_dir>
Writes train.jsonl / test.jsonl (chat format) and train.csv / test.csv (prompt,completion).
Test set = stations held out entirely (TEST_STATIONS), so evaluation uses unseen sites.
"""
import sys, os, json, itertools, random
import pandas as pd, numpy as np

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
random.seed(7)
TEST_STATIONS = {"AVO", "DEV", "FIS"}
DATUM = {"ABE": -2.25, "AVO": -6.50, "BAR": -2.44, "BOU": -1.40, "CRO": -2.75, "DEV": -3.22,
         "DOV": -3.67, "FEL": -1.95, "FIS": -2.44, "HIN": -5.90, "NPO": -5.81,
         "HAR": -2.02, "HEY": -4.90, "HOL": -3.05, "ILF": -4.80, "IMM": -3.90,
         "KIN": -2.50, "LEI": -2.90, "LER": -1.22, "LIV": -4.93, "LLA": -3.85, "LOW": -1.50, "MHA": -3.71, "MIL": -1.62,
         "ISL": -0.19, "MOR": -2.10, "MUM": -5.00, "NHA": -3.52, "NSH": -2.60, "POR": -1.80, "PTM": -2.73}

SYSTEM = ("You are a tidal-range (lagoon) site screening assistant for UK tide gauge sites. "
          "You receive pre-processed tide-gauge statistics and 0D lagoon simulation results as JSON. "
          "Use only the numbers given. Never invent constraint data (protected areas, bathymetry, grid, cost) "
          "that is not in the input; list it under not_assessed. Answer with a single JSON object and nothing else.")

prof = {p["station"]: p for p in json.load(open(os.path.join(SRC, "station_profiles.json")))}
runs = pd.read_csv(os.path.join(SRC, "lagoon_runs.csv"))
years = pd.read_csv(os.path.join(SRC, "station_years.csv"))


def confidence(p):
    nf, npar = len(p["full_years"]), len(p["partial_years"])
    if nf >= 2:
        return "high"
    if nf == 1 or npar >= 3:
        return "medium"
    return "low"


def score(density):
    return int(round(min(100, 100 * density / 90)))


def verdict(s):
    return "strong candidate" if s >= 70 else "marginal" if s >= 40 else "not viable for a lagoon"


def site_input(p):
    keys = ["station", "site", "lat", "lon", "years_in_files", "full_years", "partial_years",
            "reference_year", "mean_range_m", "spring_range_m", "neap_range_m", "max_range_m",
            "M2", "S2", "form_factor"]
    d = {k: p[k] for k in keys}
    d["datum_ACD_minus_ODN_m"] = DATUM.get(p["station"])
    return d


def data_issues(p):
    out = []
    if not p["full_years"]:
        out.append("no year with 90% or more usable data; harmonics combine partial years")
    if DATUM.get(p["station"]) is None:
        out.append("ACD to ODN datum offset not given; needed to combine with LiDAR heights")
    last = int(p["years_in_files"].split("-")[1])
    if last < 2015:
        out.append(f"record ends in {last}; outside the 2015-2024 study window")
    return out


NOT_ASSESSED = ["protected areas", "bathymetry and intertidal hypsometry", "grid connection",
                "navigation", "cost / LCOE", "turbine hill chart (constant efficiency assumed)"]


def assessment(p, area):
    tw = runs[(runs.station == p["station"]) & (runs.area_km2 == area) & (runs["mode"] == "two-way")].iloc[0]
    eb = runs[(runs.station == p["station"]) & (runs.area_km2 == area) & (runs["mode"] == "ebb")].iloc[0]
    dens = tw.annual_GWh / area
    s = score(dens)
    gain = (tw.annual_GWh / eb.annual_GWh - 1) * 100 if eb.annual_GWh > 0 else None
    best = tw if tw.annual_GWh >= eb.annual_GWh else eb
    conf = confidence(p)
    just = (f"Mean range {p['mean_range_m']} m (spring {p['spring_range_m']} m) gives "
            f"{dens:.1f} GWh per km2 per year for a {area} km2 lagoon in {best['mode']} mode, "
            f"so the site scores {s}/100 ({verdict(s)}). Data confidence is {conf}"
            + (f" ({len(p['full_years'])} full years)." if p["full_years"] else " (partial years only).")
            + (" Energy scales with range squared, so the resource is the deciding factor here."
               if s < 40 else " Constraints and cost still need checking before ranking."))
    return {
        "station": p["station"], "verdict": verdict(s), "suitability_score": s, "confidence": conf,
        "resource": {"mean_range_m": p["mean_range_m"], "spring_range_m": p["spring_range_m"],
                     "energy_density_GWh_per_km2_yr": round(dens, 1)},
        "recommended_operation": {"mode": best["mode"], "start_head_m": best.start_head_m,
                                  "end_head_m": best.end_head_m, "annual_GWh": best.annual_GWh,
                                  "capacity_factor": best.capacity_factor,
                                  "two_way_gain_over_ebb_pct": None if gain is None else round(gain, 1)},
        "data_issues": data_issues(p), "not_assessed": NOT_ASSESSED, "justification": just}


def design_input(area):
    rr = runs[runs.area_km2 == area].iloc[0]
    return {"lagoon_area_km2": area, "turbines": int(rr.turbines), "turbine_diameter_m": 7.2,
            "turbine_rated_MW": 20, "sluice_area_m2": rr.sluice_m2}


def sim_input(p, area):
    r = runs[(runs.station == p["station"]) & (runs.area_km2 == area)]
    return [{k: (None if pd.isna(v) else v) for k, v in row.items() if k not in ("station", "area_km2", "turbines", "sluice_m2")}
            for row in r.to_dict("records")]


examples = []  # (station_set, user_text, assistant_obj)
ok = [s for s, p in prof.items() if p.get("status") == "ok"]

# Task 1: site assessment
for s in ok:
    p = prof[s]
    for area in sorted(runs.area_km2.unique()):
        u = {"task": "assess_site", "site": site_input(p), "design": design_input(area),
             "simulation_0D": sim_input(p, area)}
        examples.append(({s}, u, assessment(p, area)))

# Task 2: pairwise comparison
for a, b in itertools.combinations(ok, 2):
    for area in (10, 20):
        ea, eb_ = assessment(prof[a], area), assessment(prof[b], area)
        win, lose = (ea, eb_) if ea["suitability_score"] >= eb_["suitability_score"] else (eb_, ea)
        ratio = (win["recommended_operation"]["annual_GWh"] /
                 max(lose["recommended_operation"]["annual_GWh"], 0.1))
        out = {"better_site": win["station"], "score_difference": win["suitability_score"] - lose["suitability_score"],
               "energy_ratio": round(ratio, 2),
               "reason": (f"{win['station']} has a mean range of {win['resource']['mean_range_m']} m against "
                          f"{lose['resource']['mean_range_m']} m, giving {ratio:.1f}x the annual energy "
                          f"for the same {area} km2 lagoon."
                          + (f" Note {win['station']} data confidence is {win['confidence']}."
                             if win["confidence"] != "high" else "")),
               "not_assessed": NOT_ASSESSED}
        u = {"task": "compare_sites", "design": design_input(area),
             "site_A": {"site": site_input(prof[a]), "simulation_0D": sim_input(prof[a], area)},
             "site_B": {"site": site_input(prof[b]), "simulation_0D": sim_input(prof[b], area)}}
        if random.random() < 0.5:
            u["site_A"], u["site_B"] = u["site_B"], u["site_A"]
        examples.append(({a, b}, u, out))

# Task 3: data-quality triage per station-year
for s, g in years.groupby("station"):
    med = g[g.usable_pct >= 40][["MSL_ACD", "M2"]].median()
    for r in g.to_dict("records"):
        flags = []
        use = r["usable_pct"] >= 40
        if r["usable_pct"] < 40:
            flags.append("too little usable data (under 40%)")
        if use and abs(r["MSL_ACD"] - med.MSL_ACD) > 0.3:
            flags.append(f"mean sea level {r['MSL_ACD']} m is {r['MSL_ACD'] - med.MSL_ACD:+.2f} m from the station median: possible datum shift")
            use = False
        if use and abs(r["M2"] / med.M2 - 1) > 0.05:
            flags.append("M2 amplitude more than 5% from station median: check timing or sensor")
            use = False
        status = ("full year" if r["usable_pct"] >= 90 else "partial" if r["usable_pct"] >= 40 else "unusable")
        u = {"task": "triage_year", "station": s, "year": r["year"], "usable_pct": r["usable_pct"],
             "MSL_ACD": None if pd.isna(r.get("MSL_ACD")) else r["MSL_ACD"],
             "M2": None if pd.isna(r.get("M2")) else r["M2"],
             "rms_residual": None if pd.isna(r.get("rms_residual")) else r["rms_residual"],
             "station_median": {"MSL_ACD": None if pd.isna(med.MSL_ACD) else round(med.MSL_ACD, 2),
                                "M2": None if pd.isna(med.M2) else round(med.M2, 3)}}
        examples.append(({s}, u, {"station": s, "year": r["year"], "status": status,
                                  "use_for_harmonics": bool(use), "flags": flags}))


def _np(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def row(u, a):
    return {"messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": json.dumps(u, separators=(",", ":"), default=_np)},
                         {"role": "assistant", "content": json.dumps(a, separators=(",", ":"), default=_np)}]}


train = [row(u, a) for st, u, a in examples if not (st & TEST_STATIONS)]
test = [row(u, a) for st, u, a in examples if st & TEST_STATIONS]
random.shuffle(train)
for name, rows in (("train", train), ("test", test)):
    with open(os.path.join(OUT, f"{name}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    pd.DataFrame({"prompt": [r["messages"][1]["content"] for r in rows],
                  "completion": [r["messages"][2]["content"] for r in rows]}).to_csv(
        os.path.join(OUT, f"{name}.csv"), index=False)
counts = pd.Series([json.loads(r["messages"][1]["content"])["task"] for r in train]).value_counts()
print("train", len(train), dict(counts), "| test", len(test))
