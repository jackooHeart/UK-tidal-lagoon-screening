"""v2 data cleaning for BODC tide-gauge records, applied BEFORE the yearly harmonic fit.

Every rule marks records (or whole station-years) as removed and says why, so the
effect of each rule can be read straight from the cleaning log.

Rules, in order
 1. Flags: drop null sentinels and BODC flags M (improbable) and N (null);
    keep T (interpolated) only in runs of 1 hour or less.
 2. Spikes and flat lines: fit a first-pass harmonic model per year, drop readings
    more than 4 robust standard deviations from it (robust sd = 1.4826 x MAD), and
    drop runs of 4+ identical readings (1 hour or more at 15-minute spacing).
 3. Clipped low waters: fit the upper 85% of readings, then compare observed low
    waters with that fit. If they sit on average > 0.10 m above it, or > 0.5% of
    readings sit at one floor value, drop the readings within 0.3 m of the floor.
    Caveat: in strongly distorted estuary tides the extrapolated low water can be
    wrong by more than this threshold, so a trigger is a prompt to inspect, not proof.
 4. Coverage: a year must cover every calendar month and most spring-neap cycles.
    Gaps are NOT filled: least squares handles missing times, and filled values
    would just copy the model back into itself.
 5. Year triage: drop a year if < 40% usable, its mean sea level is > 0.3 m from the
    station median (datum shift), or its M2 amplitude is > 5% off the station median.
 6. Record length: a station with under one full year of clean data is low confidence.

Why robust statistics: a mean and standard deviation are pulled by the very outliers
we want to find. The median and the median absolute deviation (MAD) are not, and for
normally distributed noise 1.4826 x MAD equals the standard deviation.
"""
import numpy as np
import pandas as pd

from . import harmonics as H

REC_PER_YEAR = 365.25 * 96          # 15-minute records in an average year
SPRING_NEAP_DAYS = 14.765           # one spring-neap cycle (M2/S2 beat period)

RULES = dict(t_max_run=4, spike_sigma=4.0, flat_run=4, lw_offset_m=0.10, floor_share=0.005,
             floor_band_m=0.3, min_usable_pct=40.0, msl_shift_m=0.3, m2_tol=0.05,
             min_cycles=20, min_month_pct=10.0)


def _runs(mask):
    """Length of the run of consecutive True values that each element belongs to (0 where False)."""
    mask = np.asarray(mask, bool)
    out = np.zeros(len(mask), int)
    if not mask.any():
        return out
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    for s, e in zip(edges[::2], edges[1::2]):
        out[s:e] = e - s
    return out


def _equal_runs(h):
    """Run length of consecutive identical values (rounded to mm)."""
    v = np.round(np.asarray(h), 3)
    same = np.r_[False, v[1:] == v[:-1]]
    # a run of k identical readings has k-1 'same' links; group them
    grp = np.cumsum(~same)
    counts = pd.Series(grp).map(pd.Series(grp).value_counts()).values
    return counts


def _robust_sd(x):
    med = np.median(x)
    return 1.4826 * np.median(np.abs(x - med)), med


def _fit_years(d, keep, min_frac=0.25):
    """First-pass fit per year on currently kept data. Returns predicted series (NaN where no fit)."""
    pred = np.full(len(d), np.nan)
    for y, idx in d.groupby("year").groups.items():
        idx = np.asarray(idx)
        k = idx[keep[idx]]
        if len(k) < min_frac * REC_PER_YEAR:
            continue
        b, _, _ = H.fit(d.t.values[k], d.h.values[k])
        pred[idx] = H.predict(d.t.values[idx], b)
    return pred


def _low_water_offsets(d, keep, pred):
    """Mean observed-minus-predicted level within +/- 30 minutes of each predicted low water.
    Averaging residuals (rather than taking the window minimum) keeps random noise from
    biasing the offset; a systematic positive offset means low waters are being cut off."""
    p = pred
    ok = ~np.isnan(p)
    is_lw = np.zeros(len(p), bool)
    is_lw[1:-1] = (p[1:-1] < p[:-2]) & (p[1:-1] <= p[2:]) & ok[1:-1] & ok[:-2] & ok[2:]
    offs = []
    res = d.h.values - p
    for i in np.flatnonzero(is_lw):
        w = np.arange(max(0, i - 2), min(len(p), i + 3))
        w = w[keep[w]]
        if len(w) >= 3:
            offs.append(res[w].mean())
    return np.array(offs)


def clean_station(code, d, rules=RULES):
    """Apply rules 1-3 to records. Returns (d with 'keep' and 'reason' columns, station log dict)."""
    d = d.copy()
    d["year"] = d.t.dt.year
    n0 = len(d)
    reason = np.array([""] * n0, dtype=object)

    # Rule 1: flags and null sentinels
    null = d.h.values <= -90
    reason[null] = "null_value"
    mn = d.flag.isin(["M", "N"]).values & (reason == "")
    reason[mn] = "flag_M_or_N"
    t_run = _runs(d.flag.values == "T")
    long_t = (t_run > rules["t_max_run"]) & (reason == "")
    reason[long_t] = "flag_T_long_gap"
    keep = reason == ""

    # Rule 2a: flat lines (stuck sensor)
    eq = _equal_runs(d.h.values)
    flat = (eq >= rules["flat_run"]) & keep
    reason[flat] = "flat_line"
    keep = reason == ""

    # Rule 2b: spikes against a first-pass harmonic model
    pred = _fit_years(d, keep)
    res = d.h.values - pred
    have = keep & ~np.isnan(res)
    if have.any():
        sd, med = _robust_sd(res[have])
        spike = have & (np.abs(res - med) > rules["spike_sigma"] * sd)
        reason[spike] = "spike"
    keep = reason == ""

    # Rule 3: clipped low waters.
    # A fit to ALL the data hides clipping: least squares bends the curve to match the clipped
    # low waters. So fit only the upper 85% of readings (the part a clipped sensor still gets
    # right) and check how the observed low waters compare with that fit's prediction.
    upper = keep & (d.h.values > np.quantile(d.h.values[keep], 0.15)) if keep.any() else keep
    pred = _fit_years(d, upper, min_frac=0.20)
    offs = _low_water_offsets(d, keep, pred)
    lw_offset = float(np.mean(offs)) if len(offs) else np.nan
    hv = np.round(d.h.values[keep], 3)
    floor_val, floor_share = np.nan, 0.0
    if len(hv):
        low = hv[hv <= np.quantile(hv, 0.05)]
        vals, cnt = np.unique(low, return_counts=True)
        j = int(np.argmax(cnt))
        floor_val, floor_share = float(vals[j]), cnt[j] / len(hv)
    clip_trigger = (lw_offset > rules["lw_offset_m"]) or (floor_share > rules["floor_share"])
    if clip_trigger:
        # the floor is the stuck value if one exists, otherwise the 1st percentile of observed levels
        floor = floor_val if floor_share > rules["floor_share"] else float(np.quantile(hv, 0.01))
        clip = keep & (d.h.values <= floor + rules["floor_band_m"])
        reason[clip] = "clipped_low_water"
        keep = reason == ""
    d["keep"] = keep
    d["reason"] = reason
    log = dict(station=code, records=n0,
               **{f"removed_{r}": int((reason == r).sum()) for r in
                  ["null_value", "flag_M_or_N", "flag_T_long_gap", "flat_line", "spike", "clipped_low_water"]},
               lw_offset_m=round(lw_offset, 3) if not np.isnan(lw_offset) else None,
               floor_value_m=floor_val, floor_share_pct=round(100 * floor_share, 3),
               clip_rule_triggered=bool(clip_trigger))
    return d, log


def year_coverage(g, rules=RULES):
    """Rule 4: every calendar month present, and enough spring-neap cycles at >= 50% coverage."""
    k = g[g.keep]
    year = int(g.year.iloc[0])
    month_pct = k.t.dt.month.value_counts().reindex(range(1, 13), fill_value=0) / (REC_PER_YEAR / 12) * 100
    start = np.datetime64(f"{year}-01-01")
    days = (k.t.values - start) / np.timedelta64(1, "D")
    nbins = int(np.floor(365.25 / SPRING_NEAP_DAYS))     # 24 whole cycles fit in a year
    per_bin = np.bincount(np.clip((days // SPRING_NEAP_DAYS).astype(int), 0, nbins - 1), minlength=nbins)
    full_bin = SPRING_NEAP_DAYS * 96
    cycles_ok = int((per_bin >= 0.5 * full_bin).sum())
    months_ok = bool((month_pct >= rules["min_month_pct"]).all())
    return months_ok, cycles_ok


def triage_years(code, d, rules=RULES):
    """Rules 4-5. Returns (DataFrame of station-years with fit results and decision, list of kept fits)."""
    rows, fits = [], []
    for y, g in d.groupby("year"):
        usable = g.keep.mean() * 100
        row = dict(station=code, year=int(y), records=len(g), usable_pct=round(usable, 1))
        months_ok, cycles_ok = year_coverage(g, rules)
        row.update(all_months=months_ok, spring_neap_cycles_ok=cycles_ok)
        if usable < rules["min_usable_pct"]:
            row["decision"] = "excluded: under 40% usable"
        elif not months_ok or cycles_ok < rules["min_cycles"]:
            row["decision"] = "excluded: coverage (months or spring-neap cycles)"
        else:
            k = g[g.keep]
            b, amp, res = H.fit(k.t.values, k.h.values)
            row.update(MSL_m=round(float(b[0]), 3), M2_m=round(amp["M2"], 4), S2_m=round(amp["S2"], 4),
                       rms_residual_m=round(float(res.std()), 3), decision="candidate")
            fits.append(dict(year=int(y), b=b, amp=amp, usable=usable))
        rows.append(row)
    yt = pd.DataFrame(rows)
    # Rule 5 drift checks need a meaningful median: apply with 3 or more candidate years
    cand = yt[yt.decision == "candidate"]
    if len(cand) >= 3:
        msl_med, m2_med = cand.MSL_m.median(), cand.M2_m.median()
        for i in cand.index:
            if abs(yt.at[i, "MSL_m"] - msl_med) > rules["msl_shift_m"]:
                yt.at[i, "decision"] = "excluded: datum shift (MSL > 0.3 m from median)"
            elif abs(yt.at[i, "M2_m"] / m2_med - 1) > rules["m2_tol"]:
                yt.at[i, "decision"] = "excluded: M2 more than 5% off median"
    yt.loc[yt.decision == "candidate", "decision"] = "kept"
    kept_years = set(yt.loc[yt.decision == "kept", "year"])
    fits = [f for f in fits if f["year"] in kept_years]
    return yt, fits
