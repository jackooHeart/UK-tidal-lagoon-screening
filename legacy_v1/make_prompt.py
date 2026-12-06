"""Make a ready-to-paste prompt for the trained model from compiled data, so no retraining is needed.

Usage (run after compile.py has rebuilt compiled/ with your new data):
  python3 make_prompt.py <compiled_dir> recommend [site_id ...]      rank sites (all rankable sites if none given)
  python3 make_prompt.py <compiled_dir> explain <site_id>            explain one site
  python3 make_prompt.py <compiled_dir> compare <site_id> <site_id>  compare two sites
  python3 make_prompt.py <compiled_dir> check <site_id>              check a site record for gaps
  python3 make_prompt.py <compiled_dir> whatif <weights_json> [site_id ...]
        e.g. whatif '{"physical":0.2,"financial":0.2,"environmental":0.45,"social":0.15}'
Prints the system prompt and the JSON prompt; paste both into the model (system prompt first, if your chat has a box for it).
Totals and robustness are computed here, exactly as in training, so the model only reads and explains them.
"""
import sys, json
import numpy as np

C, task, args = sys.argv[1], sys.argv[2], sys.argv[3:]
recs = {r["site_id"]: r for r in json.load(open(f"{C}/data/site_records.json"))}
cfg = json.load(open(f"{C}/instructions/weights.json"))
W = cfg["weights"]
F = list(W)
SYSTEM = open(f"{C}/instructions/system_prompt.md").read().strip()


def missing(r):
    return [f for f in F if r[f]["score"] is None]


def excluded(r):
    for e in cfg["exclusions"]:
        v = r[e["factor"]]["metrics"].get(e["metric"])
        if v is not None and ((e["op"] == "<" and v < e["value"]) or (e["op"] == ">" and v > e["value"])):
            return e["label"]
    return None


def total(r, w):
    return round(sum(w[f] * r[f]["score"] for f in F), 1)


def block(i, w):
    r = recs[i]
    m = missing(r)
    return {"site_id": i, "name": r["name"], "scores": {f: r[f]["score"] for f in F},
            "confidence": {f: r[f]["confidence"] for f in F},
            "total": None if m else total(r, w), "excluded": None if m else bool(excluded(r))}


def robustness(ids, w, n=2000):
    ok = [i for i in ids if not missing(recs[i]) and not excluded(recs[i])]
    if len(ok) < 2:
        return 1.0
    best = max(ok, key=lambda i: total(recs[i], w))
    rng = np.random.default_rng(0)
    hits = sum(max(ok, key=lambda i: total(recs[i], dict(zip(F, ws)))) == best
               for ws in rng.dirichlet(np.array([w[f] for f in F]) * 20, n))
    return round(hits / n, 2)


def pick(ids):
    return ids or [i for i, r in recs.items() if not missing(r) and not excluded(r)]


if task == "recommend":
    ids = pick(args)
    p = {"task": "recommend_site", "weights": W, "exclusions": [e["label"] for e in cfg["exclusions"]],
         "sites": [block(i, W) for i in ids], "sensitivity": {"best_site_share_of_weight_sets": robustness(ids, W)}}
elif task == "explain":
    p = {"task": "explain_site", "weights": W, "site": recs[args[0]]}
elif task == "compare":
    p = {"task": "compare_sites_balanced", "weights": W, "site_A": block(args[0], W), "site_B": block(args[1], W)}
elif task == "check":
    p = {"task": "check_record", "site": recs[args[0]]}
elif task == "whatif":
    w1 = json.loads(args[0])
    ids = pick(args[1:])
    p = {"task": "what_if_weights", "old_weights": W, "new_weights": w1,
         "sites_old": [block(i, W) for i in ids], "sites_new": [block(i, w1) for i in ids]}
else:
    sys.exit(__doc__)
print("SYSTEM PROMPT:\n" + SYSTEM + "\n\nPROMPT:\n" + json.dumps(p, separators=(",", ":")))
