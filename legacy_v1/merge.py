"""Merge the four factor tables into site records and build the final training set.

Usage:
  python3 merge.py --data <data_dir> --phys-dataset <dir with physical train.jsonl/test.jsonl> --out <out_dir>

<data_dir> holds sites.csv, weights.json, physical.csv and financial.csv / environmental.csv / social.csv.
If a real factor file is missing, PLACEHOLDER_<factor>.csv is used instead and every output file is
prefixed DRYRUN_ so it cannot be mistaken for the real dataset.
"""
import argparse, json, os, random, itertools
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--phys-dataset", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--extra", nargs="*", default=[], help="folders with <name>_train.jsonl / <name>_test.jsonl added as they are")
ap.add_argument("--cap", type=int, default=80, help="max training rows per task, so no task dominates")
ap.add_argument("--val-frac", type=float, default=0.1, help="share of training rows kept for validation")
A = ap.parse_args()
random.seed(A.seed)
rng = np.random.default_rng(A.seed)
os.makedirs(A.out, exist_ok=True)

SYSTEM = ("You are a tidal-range (lagoon) site selection assistant for the UK. You receive pre-computed site data "
          "as JSON: one section per assessed factor (physical, financial, environmental, social), each with a 0-100 score and a confidence. "
          "Use only the numbers given. Never invent data; list missing factors under not_assessed. "
          "Answer with a single JSON object and nothing else.")

sites = pd.read_csv(f"{A.data}/sites.csv")
cfg = json.load(open(f"{A.data}/weights.json"))
BASE_W = cfg["weights"]
FACTORS = list(BASE_W)  # only the factors that have a weight are used
used_placeholder = []
tables = {}
for f in FACTORS:
    real, fake = f"{A.data}/{f}.csv", f"{A.data}/PLACEHOLDER_{f}.csv"
    if os.path.exists(real):
        tables[f] = pd.read_csv(real).set_index("site_id")
    elif os.path.exists(fake):
        tables[f] = pd.read_csv(fake).set_index("site_id")
        used_placeholder.append(f)
    else:
        tables[f] = None
PREFIX = "DRYRUN_" if used_placeholder else ""


def clean(v):
    if isinstance(v, (np.generic,)):
        v = v.item()
    if isinstance(v, float) and np.isnan(v):
        return None
    return v


# ---------- build records ----------
records = {}
for s in sites.to_dict("records"):
    rec = {"site_id": s["site_id"], "name": s["name"], "lat": s["lat"], "lon": s["lon"],
           "nearest_gauges": str(s["nearest_gauges"]).split(";")}
    for f in FACTORS:
        t = tables[f]
        if t is None or s["site_id"] not in t.index:
            rec[f] = {"score": None, "confidence": None, "metrics": {}}
            continue
        row = t.loc[s["site_id"]].to_dict()
        metrics = {k: clean(v) for k, v in row.items()
                   if k not in ("score", "confidence", "is_placeholder", "gauge", "data_note")}
        sc = clean(row.get("score"))
        sc = int(sc) if isinstance(sc, float) else sc
        rec[f] = {"score": sc, "confidence": clean(row.get("confidence")), "metrics": metrics}
    records[s["site_id"]] = rec
json.dump(list(records.values()), open(f"{A.out}/{PREFIX}site_records.json", "w"), indent=1)
SPLIT = dict(zip(sites.site_id, sites.split))


# ---------- scoring ----------
def excluded_reason(rec):
    for e in cfg["exclusions"]:
        v = rec[e["factor"]]["metrics"].get(e["metric"])
        if v is None:
            continue
        if (e["op"] == "<" and v < e["value"]) or (e["op"] == ">" and v > e["value"]):
            return e["label"]
    return None


def missing(rec):
    return [f for f in FACTORS if rec[f]["score"] is None]


def total(rec, w):
    return round(sum(w[f] * rec[f]["score"] for f in FACTORS), 1)


def rank(ids, w):
    ok, exc, inc = [], [], []
    for i in ids:
        r = records[i]
        if missing(r):
            inc.append({"site_id": i, "missing": missing(r)})
        elif excluded_reason(r):
            exc.append({"site_id": i, "reason": excluded_reason(r)})
        else:
            ok.append((total(r, w), i))
    ok.sort(key=lambda x: (-x[0], x[1]))
    return ok, exc, inc


def robustness(ids, w, n=500):
    ok, _, _ = rank(ids, w)
    if len(ok) < 2:
        return 1.0
    best = ok[0][1]
    alpha = np.array([w[f] for f in FACTORS]) * 20
    hits = 0
    for ws in rng.dirichlet(alpha, n):
        wd = dict(zip(FACTORS, ws))
        o, _, _ = rank(ids, wd)
        hits += o[0][1] == best
    return round(hits / n, 2)


def site_block(i, w):
    r = records[i]
    blk = {"site_id": i, "name": r["name"],
           "scores": {f: r[f]["score"] for f in FACTORS},
           "confidence": {f: r[f]["confidence"] for f in FACTORS}}
    m, e = missing(r), excluded_reason(r)
    blk["total"] = None if m else total(r, w)
    blk["excluded"] = bool(e) if not m else None
    return blk


def rand_weights():
    ws = rng.dirichlet([3] * len(FACTORS))
    ws = np.round(ws, 2)
    ws[-1] = round(1 - ws[:-1].sum(), 2)
    return dict(zip(FACTORS, [float(x) for x in ws]))


def label(share):
    return "robust" if share >= 0.7 else "moderate" if share >= 0.4 else "fragile"


examples = []  # (sites involved, task input, output)

# recommend_site
train_ids = [i for i in sites.site_id if SPLIT[i] == "train"]
test_ids = [i for i in sites.site_id if SPLIT[i] == "test"]
k = -1
n_rec = 0
while n_rec < 60 and k < 600:
    k += 1
    is_test = k % 4 == 0
    pool = train_ids if not is_test else train_ids + test_ids
    n = random.randint(4, min(9, len(pool)))
    ids = random.sample(pool, n)
    if is_test and not set(ids) & set(test_ids):
        ids[-1] = random.choice(test_ids)
    w = BASE_W if k % 5 == 0 else rand_weights()
    ok, exc, inc = rank(ids, w)
    if len(ok) < 2:
        continue
    n_rec += 1
    best_t, best = ok[0]
    share = robustness(ids, w)
    br = records[best]
    weakest = min(FACTORS, key=lambda f: br[f]["score"])
    strongest = max(FACTORS, key=lambda f: w[f] * br[f]["score"])
    trade = [f"{best} is weakest on {weakest} ({br[weakest]['score']}/100)"]
    if len(ok) > 1:
        ru = records[ok[1][1]]
        better_f = [f for f in FACTORS if ru[f]["score"] > br[f]["score"]]
        if better_f:
            trade.append(f"runner-up {ok[1][1]} scores higher on " + ", ".join(
                f"{f} ({ru[f]['score']} vs {br[f]['score']})" for f in better_f))
    low_conf = [f for f in FACTORS if br[f]["confidence"] == "low"]
    out = {"best_site": best,
           "ranking": [{"rank": j + 1, "site_id": i, "total": t} for j, (t, i) in enumerate(ok)],
           "why": (f"{best} has the highest weighted total ({best_t}), driven mostly by {strongest} "
                   f"({br[strongest]['score']}/100 at weight {w[strongest]})."
                   + (f" Its lead over {ok[1][1]} is {round(best_t - ok[1][0], 1)} points." if len(ok) > 1 else "")),
           "trade_offs": trade,
           "robustness": {"best_site_share_of_weight_sets": share, "label": label(share)},
           "excluded": exc, "incomplete": inc,
           "low_confidence_factors_for_best": low_conf}
    inp = {"task": "recommend_site", "weights": w, "exclusions": [e["label"] for e in cfg["exclusions"]],
           "sites": [site_block(i, w) for i in ids],
           "sensitivity": {"best_site_share_of_weight_sets": share}}
    examples.append((set(ids), inp, out))

# compare_sites_balanced
complete = [i for i in sites.site_id if not missing(records[i])]
all_pairs = list(itertools.combinations(complete, 2))
keep_p = min(1.0, 80 / max(1, len(all_pairs)))  # about 80 comparisons whatever the number of complete sites
for a, b in all_pairs:
    if random.random() > keep_p:
        continue
    w = BASE_W if random.random() < 0.5 else rand_weights()
    ta, tb = total(records[a], w), total(records[b], w)
    win, lose = (a, b) if ta >= tb else (b, a)
    diffs = {f: records[win][f]["score"] - records[lose][f]["score"] for f in FACTORS}
    deciding = max(FACTORS, key=lambda f: w[f] * diffs[f])
    out = {"better_site": win, "total_difference": round(abs(ta - tb), 1), "factor_differences": diffs,
           "deciding_factor": deciding,
           "reason": (f"{win} leads by {round(abs(ta - tb), 1)} points overall; the largest weighted gain is "
                      f"{deciding} ({records[win][deciding]['score']} vs {records[lose][deciding]['score']})."
                      + (" " + win + " is outside an exclusion rule: " + excluded_reason(records[win]) + "."
                         if excluded_reason(records[win]) else ""))}
    inp = {"task": "compare_sites_balanced", "weights": w,
           "site_A": site_block(a, w), "site_B": site_block(b, w)}
    if random.random() < 0.5:
        inp["site_A"], inp["site_B"] = inp["site_B"], inp["site_A"]
    examples.append(({a, b}, inp, out))

# what_if_weights
k = -1
n_wi = 0
while n_wi < 30 and k < 600:
    k += 1
    pool = train_ids if k % 4 else train_ids + test_ids
    ids = random.sample(pool, random.randint(4, min(8, len(pool))))
    w0, w1 = BASE_W, rand_weights()
    o0, _, _ = rank(ids, w0)
    o1, _, _ = rank(ids, w1)
    if len(o0) < 2:
        continue
    n_wi += 1
    r0 = {i: j + 1 for j, (_, i) in enumerate(o0)}
    r1 = {i: j + 1 for j, (_, i) in enumerate(o1)}
    changes = [{"site_id": i, "old_rank": r0[i], "new_rank": r1[i]} for i in r0 if r0[i] != r1[i]]
    up = max(FACTORS, key=lambda f: w1[f] - w0[f])
    out = {"old_best": o0[0][1], "new_best": o1[0][1], "best_changed": o0[0][1] != o1[0][1],
           "rank_changes": changes,
           "explanation": (f"The largest weight increase is {up} ({w0[up]} to {w1[up]}). "
                           + (f"{o1[0][1]} overtakes {o0[0][1]}." if o0[0][1] != o1[0][1]
                              else f"{o0[0][1]} stays best under the new weights."))}
    inp = {"task": "what_if_weights", "old_weights": w0, "new_weights": w1,
           "sites_old": [site_block(i, w0) for i in ids], "sites_new": [site_block(i, w1) for i in ids]}
    examples.append((set(ids), inp, out))

# explain_site and check_record
for i in sites.site_id:
    r = records[i]
    m = missing(r)
    strengths = [f"{f} {r[f]['score']}/100" for f in FACTORS if r[f]["score"] is not None and r[f]["score"] >= 70]
    weak = [f"{f} {r[f]['score']}/100" for f in FACTORS if r[f]["score"] is not None and r[f]["score"] < 40]
    oq = [f"{f} not assessed" for f in m] + [f"{f} confidence is low" for f in FACTORS if r[f]["confidence"] == "low"]
    exc = excluded_reason(r)
    summ = (f"{r['name']} ({i}) " + (f"is excluded by the rule {exc}. " if exc else "")
            + (f"has a weighted total of {total(r, BASE_W)} under the agreed weights." if not m
               else "cannot be ranked yet because " + ", ".join(m) + " data is missing."))
    examples.append(({i}, {"task": "explain_site", "weights": BASE_W, "site": r},
                     {"site_id": i, "summary": summ, "strengths": strengths, "weaknesses": weak,
                      "open_questions": oq}))
    # check_record on the real record and on a copy with blanked fields
    for variant in range(2):
        rr = json.loads(json.dumps(r))
        if variant == 1:
            f = random.choice(FACTORS)
            rr[f]["confidence"] = None
            if rr[f]["metrics"]:
                k = random.choice(list(rr[f]["metrics"]))
                rr[f]["metrics"][k] = None
        miss = [f"{f}.score" for f in FACTORS if rr[f]["score"] is None]
        miss += [f"{f}.confidence" for f in FACTORS if rr[f]["score"] is not None and rr[f]["confidence"] is None]
        miss += [f"{f}.metrics.{k}" for f in FACTORS for k, v in rr[f]["metrics"].items()
                 if v is None and rr[f]["score"] is not None]
        incons = []
        mr = rr["physical"]["metrics"].get("mean_range_m") if "physical" in rr else None
        if mr is not None and rr["physical"]["score"] is not None and mr < 4 and rr["physical"]["score"] > 40:
            incons.append("physical score above 40 with mean range under 4 m")
        examples.append(({i}, {"task": "check_record", "site": rr},
                         {"site_id": i, "complete": not miss and not incons, "missing_fields": miss,
                          "low_confidence_factors": [f for f in FACTORS if rr[f]["confidence"] == "low"],
                          "inconsistencies": incons}))


def _np(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def row(u, a):
    return {"messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": json.dumps(u, separators=(",", ":"), default=_np)},
                         {"role": "assistant", "content": json.dumps(a, separators=(",", ":"), default=_np)}]}


test_set = set(test_ids)
train = [row(u, a) for st, u, a in examples if not st & test_set]
test = [row(u, a) for st, u, a in examples if st & test_set]

# physical examples from the current model's dataset, renamed with phys_
for name, bucket in (("train", train), ("test", test)):
    p = f"{A.phys_dataset}/{name}.jsonl"
    if os.path.exists(p):
        for line in open(p):
            m = json.loads(line)["messages"]
            u = json.loads(m[1]["content"])
            u["task"] = "phys_" + u["task"]
            bucket.append({"messages": [{"role": "system", "content": SYSTEM},
                                        {"role": "user", "content": json.dumps(u, separators=(",", ":"))},
                                        m[2]]})
# extra task files from teammates (already in chat JSONL format)
import glob as _g
for d_ in A.extra:
    for f_ in _g.glob(f"{d_}/*_train.jsonl"):
        train += [json.loads(l) for l in open(f_)]
    for f_ in _g.glob(f"{d_}/*_test.jsonl"):
        test += [json.loads(l) for l in open(f_)]

# balance: cap rows per task so the model does not learn mostly one command
by_task = {}
for r in train:
    by_task.setdefault(json.loads(r["messages"][1]["content"])["task"], []).append(r)
train = []
for t, rows in by_task.items():
    random.shuffle(rows)
    train += rows[: A.cap]
random.shuffle(train)
# cap the test set per task too, so one command does not dominate the evaluation
tb = {}
for r in test:
    tb.setdefault(json.loads(r["messages"][1]["content"])["task"], []).append(r)
test = []
for t, rows in tb.items():
    random.shuffle(rows)
    test += rows[:30]
n_val = int(round(len(train) * A.val_frac))
val, train = train[:n_val], train[n_val:]
for name, rows in (("train", train), ("val", val), ("test", test)):
    with open(f"{A.out}/{PREFIX}{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    pd.DataFrame({"prompt": [r["messages"][1]["content"] for r in rows],
                  "completion": [r["messages"][2]["content"] for r in rows]}).to_csv(
        f"{A.out}/{PREFIX}{name}.csv", index=False)
open(f"{A.out}/{PREFIX}system_prompt.md", "w").write(SYSTEM + "\n")
cnt = pd.Series([json.loads(r["messages"][1]["content"])["task"] for r in train]).value_counts().to_dict()
print("placeholder factors used:", used_placeholder or "none")
print("train", len(train), cnt)
print("val", len(val), "| test", len(test))
