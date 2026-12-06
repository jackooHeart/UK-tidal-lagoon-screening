"""Compile everything into the two folders the final model is trained from.

Usage:
  python3 compile.py --stations <gauge station folders> --grid <uk_tidal_environment.csv> \
                     --inputs <folder with sites.csv, weights.json and any teammate tables> --out <compiled>

Teammate tables in --inputs are optional: financial.csv, social.csv, environmental.csv
(one row per site_id with score, confidence and metrics). A missing table falls back to:
  environmental -> built from the grid with the draft rule (real data)
  financial / social -> PLACEHOLDER (fake; every output file is then prefixed DRYRUN_)

Output:
  <out>/instructions/  system_prompt.md, rules.md, data_dictionary.md, weights.json
  <out>/data/          site tables, site records, gauge quality, and training/ (train, val, test)
"""
import argparse, os, json, shutil, subprocess, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PHYS = HERE  # all scripts live in one folder
ap = argparse.ArgumentParser()
ap.add_argument("--stations", required=True)
ap.add_argument("--grid", required=True)
ap.add_argument("--inputs", required=True)
ap.add_argument("--out", required=True)
A = ap.parse_args()
py = [sys.executable, "-I"]
W = os.path.join(A.out, "_work")
INS, DAT = os.path.join(A.out, "instructions"), os.path.join(A.out, "data")
for d in (W, INS, DAT, os.path.join(DAT, "training")):
    os.makedirs(d, exist_ok=True)


def run(*args):
    print("+", " ".join(os.path.basename(a) for a in args[:3]), flush=True)
    subprocess.run(py + list(args), check=True)


# 1. physical: gauges -> harmonics, ranges, 0D lagoon runs, physical training examples
run(f"{PHYS}/pipeline.py", A.stations, f"{W}/gauges")
run(f"{PHYS}/build_dataset.py", f"{W}/gauges", f"{W}/phys_dataset")
shutil.copy(f"{A.inputs}/sites.csv", f"{W}/sites.csv")
shutil.copy(f"{A.inputs}/weights.json", f"{W}/weights.json")
run(f"{HERE}/physical_sites.py", f"{W}/sites.csv", f"{W}/gauges", f"{W}/physical_gauges.csv")
run(f"{HERE}/adapt_env_grid.py", A.grid, f"{W}/sites.csv", A.stations, f"{W}/gauges", f"{W}/grid")

sites = pd.read_csv(f"{W}/sites.csv")
pg = pd.read_csv(f"{W}/physical_gauges.csv")
pgrid = pd.read_csv(f"{W}/grid/physical_from_grid.csv")
gm = pd.read_csv(f"{W}/grid/site_grid_metrics.csv").set_index("site_id")
phys = pd.concat([pg[pg.score.notna()], pgrid]).drop_duplicates("site_id").set_index("site_id")
phys = phys.join(gm[["median_depth_m", "median_slope_deg"]]).reindex(sites.site_id)
phys.reset_index().to_csv(f"{W}/physical.csv", index=False)

WF = list(json.load(open(f"{W}/weights.json"))["weights"])  # factors in this build
# 2. environmental: teammate table if given, else grid with the draft rule
if os.path.exists(f"{A.inputs}/environmental.csv"):
    shutil.copy(f"{A.inputs}/environmental.csv", f"{W}/environmental.csv")
    env_source = "teammate table"
else:
    e = gm.reset_index()[["site_id", "protected_area_overlap_pct", "sac_overlap_pct", "spa_overlap_pct"]].copy()
    e.insert(1, "score", (100 - 0.8 * e.protected_area_overlap_pct).clip(0, 100).round().astype(int))
    e.insert(2, "confidence", "medium")
    e.to_csv(f"{W}/environmental.csv", index=False)
    env_source = "grid, draft rule"

# 3. financial / social: teammate tables if given, else placeholders
#    financial can also be derived from the teammate's company file (benchmark costs + CfD price)
comp = f"{A.inputs}/uk_tidal_power_companies_financials.csv"
if "financial" in WF and not os.path.exists(f"{A.inputs}/financial.csv") and os.path.exists(comp):
    run(f"{HERE}/adapt_financial.py", comp, f"{W}/physical.csv", f"{W}/financial.csv")
    shutil.copy(f"{W}/financial.csv", f"{W}/financial_derived.csv")
extra = []
qa = f"{A.inputs}/tidal_community_impact_qa.csv"
if "social" in WF and not os.path.exists(f"{A.inputs}/social.csv") and os.path.exists(qa):
    run(f"{HERE}/adapt_social.py", qa, f"{W}/sites.csv", f"{W}/soc")
    shutil.copy(f"{W}/soc/social.csv", f"{W}/social.csv")
    extra = [f"{W}/soc"]
fake = []
for f in [x for x in ("financial", "social") if x in WF]:
    if os.path.exists(f"{A.inputs}/{f}.csv"):
        shutil.copy(f"{A.inputs}/{f}.csv", f"{W}/{f}.csv")
    elif not os.path.exists(f"{W}/{f}.csv"):
        fake.append(f)
if fake:
    run(f"{HERE}/make_placeholders.py", f"{W}/sites.csv", f"{W}/physical.csv", W)
    os.remove(f"{W}/PLACEHOLDER_environmental.csv")
    for f in ("financial", "social"):
        if f not in fake and os.path.exists(f"{W}/PLACEHOLDER_{f}.csv"):
            os.remove(f"{W}/PLACEHOLDER_{f}.csv")
P = "DRYRUN_" if fake else ""

# 4. merge -> site records + balanced train / val / test
run(f"{HERE}/merge.py", "--data", W, "--phys-dataset", f"{W}/phys_dataset", "--out", f"{W}/merged",
    *(["--extra"] + extra if extra else []))

# 5. data folder
recs = json.load(open(f"{W}/merged/{P}site_records.json"))
wide = []
for r in recs:
    row = {"site_id": r["site_id"], "name": r["name"], "lat": r["lat"], "lon": r["lon"]}
    for f in WF:
        row[f"{f}_score"] = r[f]["score"]
        row[f"{f}_confidence"] = r[f]["confidence"]
        for k, v in r[f]["metrics"].items():
            row[f"{f}__{k}"] = v
    wide.append(row)
wide = pd.DataFrame(wide)
w = json.load(open(f"{W}/weights.json"))["weights"]
full = wide[[f"{f}_score" for f in w]].notna().all(axis=1)
wide.loc[full, "weighted_total"] = sum(w[f] * wide.loc[full, f"{f}_score"] for f in w).round(1)
exc = json.load(open(f"{W}/weights.json"))["exclusions"]
def _excluded(r):
    for e in exc:
        v = r.get(f"{e['factor']}__{e['metric']}")
        if v is not None and not pd.isna(v) and ((e["op"] == "<" and v < e["value"]) or (e["op"] == ">" and v > e["value"])):
            return e["label"]
    return ""
wide["excluded_by"] = wide.apply(_excluded, axis=1)
wide["split"] = wide.site_id.map(dict(zip(sites.site_id, sites.split)))
wide.to_csv(f"{DAT}/{P}site_features.csv", index=False)
shutil.copy(f"{W}/merged/{P}site_records.json", f"{DAT}/{P}site_records.json")
for f in ("sites", "physical", "environmental"):
    shutil.copy(f"{W}/{f}.csv", f"{DAT}/{f}.csv")
for f in [x for x in ("financial", "social") if x in WF]:
    src = f"{W}/{f}.csv" if f not in fake else f"{W}/PLACEHOLDER_{f}.csv"
    shutil.copy(src, f"{DAT}/{os.path.basename(src)}")
shutil.copy(f"{W}/gauges/station_years.csv", f"{DAT}/gauge_quality_by_year.csv")
shutil.copy(f"{W}/gauges/station_profiles.json", f"{DAT}/gauge_profiles.json")
shutil.copy(f"{W}/grid/site_grid_metrics.csv", f"{DAT}/site_grid_metrics.csv")
if extra:
    shutil.copy(f"{W}/soc/social_projects.csv", f"{DAT}/social_projects.csv")
for s in ("train", "val", "test"):
    for ext in ("csv", "jsonl"):
        shutil.copy(f"{W}/merged/{P}{s}.{ext}", f"{DAT}/training/{P}{s}.{ext}")
stats = {}
for s in ("train", "val", "test"):
    tasks = pd.Series([json.loads(json.loads(l)["messages"][1]["content"])["task"]
                       for l in open(f"{DAT}/training/{P}{s}.jsonl")]).value_counts()
    stats[s] = tasks
st = pd.DataFrame(stats).fillna(0).astype(int)
st.loc["TOTAL"] = st.sum()
open(f"{DAT}/training/{P}stats.md", "w").write(
    "# Training data\n\n" + ("**DRY RUN: financial and social data are placeholders.**\n\n" if fake else "")
    + "Held-out test sites: " + ", ".join(sites[sites.split == "test"].site_id) + "\n\n" + st.to_markdown() + "\n")

# 6. instructions folder
shutil.copy(f"{W}/merged/{P}system_prompt.md", f"{INS}/system_prompt.md")
shutil.copy(f"{W}/weights.json", f"{INS}/weights.json")
open(f"{INS}/rules.md", "w").write(f"""# Rules the model learns (and the scripts apply)

Every answer is one JSON object. Numbers are copied from the input or follow from these rules; nothing is invented.
Missing data goes in `not_assessed` / `incomplete`. Station codes, site IDs, keys and enum values stay exactly as written.

## Physical (gauges)
- suitability_score = min(100, round(100 x two-way energy density in GWh per km2 per year / 90))
- verdict: "strong candidate" >= 70, "marginal" 40-69, "not viable for a lagoon" < 40
- confidence: "high" with 2+ full years (90%+ usable data), "medium" with 1 full year or 3+ partial years, else "low"
- triage_year: not used for harmonics if usable data < 40%, mean sea level more than 0.3 m from the station median,
  or M2 amplitude more than 5% from the median
- tidal ranges are nodal-mean (18.6-year cycle removed), so all stations compare on the same footing
- sites with no local gauge: nearest gauge's tide curve scaled by the grid's range ratio; confidence "low"

## Environmental ({env_source})
- draft: score = 100 - 0.8 x protected-area overlap % (cells within 5 km and shallower than 20 m)

## Financial
{"- Derived from the teammate company file: capex = installed MW x Mersey benchmark (GBP 3.5bn / 850 MW), wall share (55%) scaled by (wall height / Mersey wall height)^2; O&M 1% of capex a year; LCOE at 7% over 120 years; score 100 at <= GBP 90/MWh, 0 at >= the latest tidal CfD strike (GBP 265/MWh, AR7a, 2024 prices)." if os.path.exists(f"{W}/financial_derived.csv") else ""}

## Social
{"- From the teammate community-impact export: TCIS 0-100 (higher = more impact) = (visual + noise + ecology + access) x vulnerability multiplier; per site the nearest lagoon/barrage record within 25 km (lagoon preferred, capacity nearest 280 MW), else within 40 km (confidence low); social score = 100 - TCIS. Sites with no record have no social data and are not ranked." if extra else ""}

## Factors not in this build
{chr(10).join("- " + f + ": not assessed yet; the model lists it under not_assessed." for f in ("physical","financial","environmental","social") if f not in WF) or "- none"}
{("- PLACEHOLDER (fake) in this build: " + ", ".join(fake)) if fake else ""}

## Combining
- weighted total = sum of weight x factor score; weights in weights.json (sum to 1)
- exclusions: {", ".join(e["label"] for e in json.load(open(f"{W}/weights.json"))["exclusions"])}
- robustness = share of randomly varied weight sets (Dirichlet around the base weights) under which the best site stays best:
  "robust" >= 0.7, "moderate" 0.4-0.69, "fragile" < 0.4
- a site with any factor missing is "incomplete" and is not ranked
""")
dd = [("site_id", "Shared site code (L01...)", "sites.csv"),
      ("physical__mean_range_m", "Nodal-mean tidal range at the site, m", "gauge harmonics or scaled grid"),
      ("physical__annual_GWh", "0D lagoon model annual energy, best mode, GWh/yr", "pipeline.py"),
      ("physical__installed_MW", "Turbines x 20 MW", "design assumption"),
      ("physical__capacity_factor", "annual energy / (installed MW x 8766 h)", "pipeline.py"),
      ("physical__energy_density_GWh_per_km2_yr", "annual energy / lagoon area", "pipeline.py"),
      ("physical__median_depth_m", "median depth below LAT of shallow cells within 5 km, m", "teammate grid"),
      ("environmental__protected_area_overlap_pct", "share of shallow cells within 5 km inside any protected area, %", "teammate grid"),
      ("environmental__sac_overlap_pct / spa_overlap_pct", "same, for SAC / SPA only, %", "teammate grid"),
      ("*_score", "0-100, higher = better for the project", "rules.md"),
      ("*_confidence", "high / medium / low", "rules.md"),
      ("weighted_total", "weighted sum of the factor scores in this build (only when all exist)", "weights.json")]
open(f"{INS}/data_dictionary.md", "w").write("# Data dictionary\n\n| Field | Meaning and unit | Source |\n| --- | --- | --- |\n"
                                             + "\n".join(f"| `{a}` | {b} | {c} |" for a, b, c in dd) + "\n")
shutil.rmtree(W)
print("\ncompiled ->", A.out, "| placeholders:", fake or "none", "| environmental:", env_source)
print(st.to_string())
