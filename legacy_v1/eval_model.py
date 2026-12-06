"""Score a trained model's answers against test.jsonl.

Usage: python3 eval_model.py <test.jsonl> <predictions.jsonl> [report.md]
predictions.jsonl: one line per test row, in the same order, either {"completion": "<model text>"}
or the model's raw text on each line. Works for the physical model and the final merged model.
"""
import sys, json, re
from collections import defaultdict

EXACT = {"assess_site": ["verdict", "confidence"], "compare_sites": ["better_site"],
         "triage_year": ["status", "use_for_harmonics"], "recommend_site": ["best_site"],
         "compare_sites_balanced": ["better_site", "deciding_factor"],
         "what_if_weights": ["old_best", "new_best", "best_changed"], "check_record": ["complete"],
         "soc_assess_impact": ["tcis_band", "main_driver"], "soc_compare_impact": ["higher_impact_project"]}
NUM_TOL = {"suitability_score": 3, "score_difference": 3, "total_difference": 1.0, "social_score": 1, "tcis_gap": 1.0}


def strip(t):
    t = t.strip()
    t = re.sub(r"^```(json)?|```$", "", t).strip()
    return t


def nums(o):
    if isinstance(o, dict):
        for v in o.values():
            yield from nums(v)
    elif isinstance(o, list):
        for v in o:
            yield from nums(v)
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield o


test = [json.loads(l)["messages"] for l in open(sys.argv[1])]
preds = []
for l in open(sys.argv[2]):
    l = l.rstrip("\n")
    try:
        o = json.loads(l)
        preds.append(o["completion"] if isinstance(o, dict) and "completion" in o else l)
    except Exception:
        preds.append(l)
assert len(preds) == len(test), f"{len(preds)} predictions for {len(test)} test rows"

stat = defaultdict(lambda: defaultdict(int))
bad = []
for i, (m, p) in enumerate(zip(test, preds)):
    u = json.loads(m[1]["content"])
    ref = json.loads(m[2]["content"])
    task = u["task"].replace("phys_", "") if u["task"].startswith("phys_") else u["task"]
    s = stat[task]
    s["rows"] += 1
    try:
        out = json.loads(strip(p))
        s["valid_json"] += 1
    except Exception:
        bad.append((i, task, "invalid JSON"))
        continue
    if set(ref) <= set(out):
        s["all_keys"] += 1
    else:
        bad.append((i, task, "missing keys " + str(sorted(set(ref) - set(out)))))
    for k in EXACT.get(task, []):
        s[f"{k}_total"] += 1
        if out.get(k) == ref.get(k):
            s[f"{k}_ok"] += 1
        else:
            bad.append((i, task, f"{k}: got {out.get(k)!r}, expected {ref.get(k)!r}"))
    for k, tol in NUM_TOL.items():
        if k in ref and ref[k] is not None:
            s[f"{k}_total"] += 1
            if isinstance(out.get(k), (int, float)) and abs(out[k] - ref[k]) <= tol:
                s[f"{k}_ok"] += 1
    prompt = m[1]["content"]
    invented = [x for x in nums(out) if x not in set(nums(ref)) and json.dumps(x) not in prompt]
    s["no_invented_numbers"] += not invented
    if invented:
        bad.append((i, task, f"numbers not in prompt or reference: {invented[:5]}"))

lines = ["# Model evaluation", "", "| Task | Rows | Valid JSON | All keys | No invented numbers | Field accuracy |",
         "| --- | --- | --- | --- | --- | --- |"]
for task, s in sorted(stat.items()):
    n = s["rows"]
    acc = ", ".join(f"{k[:-6]} {100 * s[k] / s[k[:-6] + '_total']:.0f}%" for k in s
                    if k.endswith("_total") and s[k]) if False else ", ".join(
        f"{k.replace('_total', '')} {100 * s[k.replace('_total', '_ok')] / s[k]:.0f}%" for k in s if k.endswith("_total"))
    lines.append(f"| {task} | {n} | {100 * s['valid_json'] / n:.0f}% | {100 * s['all_keys'] / n:.0f}% | "
                 f"{100 * s['no_invented_numbers'] / n:.0f}% | {acc} |")
lines += ["", f"{len(bad)} problems. First 20:", ""] + [f"- row {i} ({t}): {msg}" for i, t, msg in bad[:20]]
txt = "\n".join(lines)
print(txt)
if len(sys.argv) > 3:
    open(sys.argv[3], "w").write(txt)
