"""Turn the teammate's community-impact Q&A export into a social factor per site, plus training examples.

Usage: python3 adapt_social.py <tidal_community_impact_qa.csv> <sites.csv> <out_dir>

The export embeds project records (JSON) in its prompts, each with the teammate's Tidal Community Impact
Score: tcis_total 0-100 (higher = more impact) = (visual + noise + ecology + access) x vulnerability multiplier.
Per site: the nearest lagoon/barrage record within MAX_KM (lagoon preferred, capacity closest to our 280 MW).
If none, the nearest record of any technology within MAX_KM (confidence low). Otherwise no social data.
social score = 100 - tcis_total.
Writes social.csv, social_projects.csv and soc_train.jsonl / soc_test.jsonl (JSON-only tasks built from the records).
"""
import sys, os, json, random
import numpy as np, pandas as pd

QA, SITES, OUT = sys.argv[1:4]
MAX_KM, FALLBACK_KM, OUR_MW = 25.0, 40.0, 280.0
os.makedirs(OUT, exist_ok=True)
random.seed(5)


def text(s):
    try:
        m = json.loads(s)
    except Exception:
        return str(s)
    if isinstance(m, list):
        return " ".join(str(x.get("content") or "") for x in m if isinstance(x, dict))
    return str(m)


def blocks(t):
    out, depth, start = [], 0, None
    for i, ch in enumerate(t):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                try:
                    out.append(json.loads(t[start:i + 1]))
                except Exception:
                    pass
    return out


d = pd.read_csv(QA, usecols=["original_prompt", "expand_row_source"])
recs = []
for s in d[d.expand_row_source.isna()].original_prompt:
    for b in blocks(text(s)):
        if isinstance(b, dict) and "project_name" in b and "tcis_total" in b:
            recs.append(b)
P = pd.DataFrame(recs).drop_duplicates(subset=["project_name", "lat", "lon"]).reset_index(drop=True)
P.to_csv(f"{OUT}/social_projects.csv", index=False)
COMP = ["visual_score", "noise_score", "ecology_score", "access_score"]

sites = pd.read_csv(SITES)
rows, site_of_project = [], {}
for s in sites.to_dict("records"):
    dist = np.hypot((P.lat - s["lat"]) * 111, (P.lon - s["lon"]) * 111 * np.cos(np.radians(s["lat"])))
    near = P[dist <= MAX_KM].assign(km=dist[dist <= MAX_KM])
    rng_ = near[near.technology.str.contains("Lagoon|Barrage", case=False)]
    if not rng_.empty:
        rng_ = rng_.assign(lag=~rng_.technology.str.contains("Lagoon", case=False),
                           cap=(rng_.capacity_mw - OUR_MW).abs())
        r = rng_.sort_values(["lag", "km", "cap"]).iloc[0]
        conf = "medium" if r.record_type == "real_project" else "low"
    elif not near.empty:
        r = near.sort_values("km").iloc[0]
        conf = "low"
    elif ((dist <= FALLBACK_KM) & P.technology.str.contains("Lagoon|Barrage", case=False)).any():
        far = P[(dist <= FALLBACK_KM) & P.technology.str.contains("Lagoon|Barrage", case=False)].assign(km=dist)
        far = far.assign(cap=(far.capacity_mw - OUR_MW).abs())
        r = far.sort_values(["km", "cap"]).iloc[0]
        conf = "low"
    else:
        rows.append(dict(site_id=s["site_id"], score=None, confidence=None))
        continue
    driver = max(COMP, key=lambda c: r[c]).replace("_score", "")
    rows.append(dict(site_id=s["site_id"], score=int(round(100 - r.tcis_total)), confidence=conf,
                     tcis_total=r.tcis_total, tcis_band=r.tcis_band, main_driver=driver,
                     pop_5km=r.pop_5km, nearest_town=r.nearest_town,
                     source_project=r.project_name, source_technology=r.technology,
                     source_distance_km=round(float(r.km), 1)))
    site_of_project.setdefault(r.project_name, set()).add(s["split"])
pd.DataFrame(rows).to_csv(f"{OUT}/social.csv", index=False)

# training examples (JSON only), held out if a project feeds a test site
test_projects = {k for k, v in site_of_project.items() if "test" in v}
SYS = ("You are a tidal-range (lagoon) site selection assistant for the UK. You receive pre-computed site data "
       "as JSON: one section per assessed factor (physical, financial, environmental, social), each with a 0-100 score "
       "and a confidence. Use only the numbers given. Never invent data; list missing factors under not_assessed. "
       "Answer with a single JSON object and nothing else.")
KEEP = ["project_name", "technology", "status_group", "capacity_mw", "nearest_town", "nearest_town_km", "pop_2km",
        "pop_5km", "pop_10km"] + COMP + ["burden_score", "vulnerability_multiplier", "tcis_total", "tcis_band", "record_type"]


def rec(r):
    return {k: (None if pd.isna(r[k]) else (r[k].item() if hasattr(r[k], "item") else r[k])) for k in KEEP}


def assess(r):
    driver = max(COMP, key=lambda c: r[c]).replace("_score", "")
    return {"project_name": r.project_name, "tcis_total": r.tcis_total, "tcis_band": r.tcis_band,
            "social_score": int(round(100 - r.tcis_total)), "main_driver": driver,
            "residents_within_5km": r.pop_5km,
            "explanation": (f"Burden {r.burden_score} (" + ", ".join(f"{c[:-6]} {r[c]}" for c in COMP) + ") "
                            f"x vulnerability {r.vulnerability_multiplier} gives TCIS {r.tcis_total} ({r.tcis_band}); "
                            f"the largest component is {driver}."),
            "screening_note": "TCIS is a screening heuristic, not a formal environmental impact assessment."}


ex = []
for _, r in P.iterrows():
    ex.append((r.project_name, {"task": "soc_assess_impact", "project": rec(r)}, assess(r)))
idx = list(P.index)
pairs = [(a, b) for i, a in enumerate(idx) for b in idx[i + 1:]]
random.shuffle(pairs)
for a, b in pairs[:150]:
    ra, rb = P.loc[a], P.loc[b]
    hi, lo = (ra, rb) if ra.tcis_total >= rb.tcis_total else (rb, ra)
    out = {"higher_impact_project": hi.project_name, "tcis_gap": round(float(hi.tcis_total - lo.tcis_total), 1),
           "higher_driver": max(COMP, key=lambda c: hi[c]).replace("_score", ""),
           "lower_driver": max(COMP, key=lambda c: lo[c]).replace("_score", ""),
           "residents_within_5km": {hi.project_name: hi.pop_5km, lo.project_name: lo.pop_5km}}
    u = {"task": "soc_compare_impact", "project_A": rec(ra), "project_B": rec(rb)}
    ex.append(((ra.project_name, rb.project_name), u, out))


def row(u, a):
    return {"messages": [{"role": "system", "content": SYS},
                         {"role": "user", "content": json.dumps(u, separators=(",", ":"))},
                         {"role": "assistant", "content": json.dumps(a, separators=(",", ":"))}]}


def is_test(k):
    ks = k if isinstance(k, tuple) else (k,)
    return any(x in test_projects for x in ks)


with open(f"{OUT}/soc_train.jsonl", "w") as f:
    for k, u, a in ex:
        if not is_test(k):
            f.write(json.dumps(row(u, a), default=lambda o: o.item()) + "\n")
with open(f"{OUT}/soc_test.jsonl", "w") as f:
    for k, u, a in ex:
        if is_test(k):
            f.write(json.dumps(row(u, a), default=lambda o: o.item()) + "\n")
print(f"{len(P)} unique projects ({(P.record_type == 'real_project').sum()} real); held out with test sites: {sorted(test_projects)}")
print(pd.DataFrame(rows)[["site_id", "score", "confidence", "tcis_total", "source_project", "source_distance_km"]].to_string(index=False))
