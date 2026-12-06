"""Maturity tests for the physical pipeline and its training data.

Usage: python3 test_physical.py <stations_dir> <pipeline_out_dir> <dataset_dir> <report.md>
  1. Harmonic hindcast: fit on one year, predict another year, compare with observations.
  2. 0D model sensitivity: how much annual energy moves when each assumption moves.
  3. Numerical check: same run at 2.5-min and 1.25-min steps.
  4. Dataset checks: valid JSON, scoring rule, numbers copied from prompt, duplicates, train/test leakage.
"""
import sys, os, json, glob
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P

ST, PO, DS, REPORT = sys.argv[1:5]
out = ["# Physical model maturity tests", ""]

# ---------- 1. hindcast ----------
out += ["## 1. Harmonic hindcast (fit one year, predict another)", "",
        "| Station | Fit year | Test year | RMSE vs observed (m) | Mean range error (m) | Verdict |",
        "| --- | --- | --- | --- | --- | --- |"]
yrs = pd.read_csv(f"{PO}/station_years.csv")
hind = []
for st, g in yrs[yrs.usable_pct >= 90].groupby("station"):
    if len(g) < 2:
        continue
    y_fit, y_test = int(g.year.iloc[0]), int(g.year.iloc[-1])
    meta, d = P.read_station(os.path.join(ST, st))
    d = d[(d.flag == "") & (d.h > -90)]
    a = d[d.t.dt.year == y_fit]
    b = d[d.t.dt.year == y_test]
    coef, *_ = np.linalg.lstsq(P.design(a.t.values), a.h.values, rcond=None)
    pred = P.design(b.t.values) @ coef
    # mean level drifts between years; judge the tide, not the datum
    resid = b.h.values - pred - (b.h.values - pred).mean()
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    s_obs, s_pre = pd.Series(b.h.values), pd.Series(pred)

    def mean_rng(s):
        hw = s[(s.shift(1) < s) & (s.shift(-1) <= s)].values
        lw = s[(s.shift(1) > s) & (s.shift(-1) >= s)].values
        n = min(len(hw), len(lw))
        return np.abs(hw[:n] - lw[:n]).mean()
    rerr = float(mean_rng(s_pre) - mean_rng(s_obs.rolling(5, center=True).mean().dropna().reset_index(drop=True)))
    ok = rmse < 0.4 and abs(rerr) < 0.3
    hind.append(ok)
    out.append(f"| {st} | {y_fit} | {y_test} | {rmse:.2f} | {rerr:+.2f} | {'pass' if ok else 'check'} |")
out += ["", "RMSE includes storm surge, which no tidal prediction can capture; 0.2-0.4 m is typical for UK gauges. "
        "Range error compares predicted against observed (lightly smoothed) mean tidal range in the test year. "
        "Pass = RMSE under 0.4 m and range error under 0.3 m.", ""]

# ---------- 2/3. 0D sensitivity ----------
prof = {p["station"]: p for p in json.load(open(f"{PO}/station_profiles.json"))}
st = "HIN"
p = prof[st]
meta, d = P.read_station(os.path.join(ST, st))
d = d[(d.flag == "") & (d.h > -90)]
yr = p["reference_year"]
a = d[d.t.dt.year == yr]
coef, *_ = np.linalg.lstsq(P.design(a.t.values), a.h.values, rcond=None)
tt = np.arange(np.datetime64(f"{yr}-01-01T00:00"), np.datetime64(f"{yr + 1}-01-01T00:00"), np.timedelta64(15, "m"))
sea = P.design(tt) @ coef
sea5 = np.interp(np.arange(0, len(sea) * 6) / 6.0, np.arange(len(sea)), sea)
area, nt, sl = 10e6, 14, 1000.0
runs = pd.read_csv(f"{PO}/lagoon_runs.csv")
r = runs[(runs.station == st) & (runs.area_km2 == 10) & (runs["mode"] == "two-way")].iloc[0]
hs, he = r.start_head_m, r.end_head_m


def aep(**kw):
    args = dict(sea=sea5, dt=150.0, area_m2=area, n_turb=nt, sluice_m2=sl, hs=hs, he=he, mode="two-way")
    args.update(kw)
    return P.lagoon(**args)[0] / 3.6e12


base = aep()
cases = [("Turbine efficiency 0.80 (base 0.88)", dict(eff=0.80)), ("Turbine efficiency 0.95", dict(eff=0.95)),
         ("Discharge coefficient 0.8 (base 1.0)", dict(cd=0.8)), ("Discharge coefficient 1.2", dict(cd=1.2)),
         ("Sluice area 500 m2 (base 1000)", dict(sluice_m2=500.0)), ("Sluice area 2000 m2", dict(sluice_m2=2000.0)),
         ("Turbines 10 (base 14)", dict(n_turb=10)), ("Turbines 20", dict(n_turb=20)),
         ("Rated power 15 MW (base 20)", dict(rated=15e6)), ("Start head +0.5 m", dict(hs=hs + 0.5)),
         ("Start head -0.5 m", dict(hs=hs - 0.5))]
out += [f"## 2. 0D sensitivity (Hinkley Point, 10 km2, two-way, base {base:.0f} GWh/yr)", "",
        "| Change | Annual energy (GWh) | Change vs base |", "| --- | --- | --- |"]
for name, kw in cases:
    v = aep(**kw)
    out.append(f"| {name} | {v:.0f} | {100 * (v / base - 1):+.1f}% |")
fine = np.interp(np.arange(0, len(sea) * 12) / 12.0, np.arange(len(sea)), sea)
v_fine = P.lagoon(fine, 75.0, area, nt, sl, hs, he, "two-way")[0] / 3.6e12
out += ["", "## 3. Numerical convergence", "",
        f"Halving the time step from 2.5 to 1.25 minutes changes annual energy from {base:.1f} to {v_fine:.1f} GWh "
        f"({100 * (v_fine / base - 1):+.2f}%). {'Pass: the 2.5-minute step is fine.' if abs(v_fine / base - 1) < 0.01 else 'Check: use a smaller step.'}", ""]

# ---------- 4. dataset checks ----------
SCORE = lambda dens: int(round(min(100, 100 * dens / 90)))
issues = {"invalid_json": 0, "score_rule": 0, "verdict_rule": 0, "numbers_not_in_prompt": 0, "duplicates": 0}
seen = set()
stations = {"train": set(), "test": set()}
n = 0
for split in ("train", "test"):
    for line in open(f"{DS}/{split}.jsonl"):
        n += 1
        m = json.loads(line)["messages"]
        try:
            u, a = json.loads(m[1]["content"]), json.loads(m[2]["content"])
        except Exception:
            issues["invalid_json"] += 1
            continue
        if m[1]["content"] in seen:
            issues["duplicates"] += 1
        seen.add(m[1]["content"])
        if u["task"] == "assess_site":
            stations[split].add(u["site"]["station"])
            dens = a["resource"]["energy_density_GWh_per_km2_yr"]
            if SCORE(dens) != a["suitability_score"] and abs(SCORE(dens) - a["suitability_score"]) > 1:
                issues["score_rule"] += 1
            s = a["suitability_score"]
            v = "strong candidate" if s >= 70 else "marginal" if s >= 40 else "not viable for a lagoon"
            if v != a["verdict"]:
                issues["verdict_rule"] += 1
            ro = a["recommended_operation"]
            for k in ("annual_GWh", "start_head_m", "end_head_m", "capacity_factor"):
                if ro[k] is not None and json.dumps(ro[k]) not in m[1]["content"]:
                    issues["numbers_not_in_prompt"] += 1
leak = stations["train"] & stations["test"]
out += ["## 4. Training data checks", "", f"{n} rows checked.", "",
        "| Check | Problems found |", "| --- | --- |"]
for k, v in issues.items():
    out.append(f"| {k.replace('_', ' ')} | {v} |")
out.append(f"| stations in both train and test | {len(leak)} {sorted(leak) if leak else ''} |")
out.append("")
open(REPORT, "w").write("\n".join(out))
print("\n".join(out))
