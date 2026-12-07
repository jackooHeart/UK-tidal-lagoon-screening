"""Unit tests on synthetic data, where the right answer is known. Run: python -m pytest tests"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from tidal import harmonics as H  # noqa: E402
from tidal.cleaning import clean_station, triage_years  # noqa: E402
from tidal.lagoon import lagoon  # noqa: E402


def synthetic_year(year=2015, m2=3.0, s2=1.0, msl=5.0, noise=0.05, seed=0):
    t = np.arange(np.datetime64(f"{year}-01-01T00:00"), np.datetime64(f"{year + 1}-01-01T00:00"),
                  np.timedelta64(15, "m"))
    th = (t - H.T0) / np.timedelta64(1, "h")
    f = H.nodal(t)
    h = msl + m2 * f["M2"][0] * np.cos(2 * np.pi / H.CONST["M2"] * th + f["M2"][1] + 0.3) \
        + s2 * np.cos(2 * np.pi / H.CONST["S2"] * th + 1.1)
    h = h + np.random.default_rng(seed).normal(0, noise, len(t))
    return pd.DataFrame(dict(t=pd.to_datetime(t), h=h, flag=""))


def test_harmonic_fit_recovers_amplitudes():
    d = synthetic_year()
    b, amp, res = H.fit(d.t.values, d.h.values)
    assert abs(amp["M2"] - 3.0) < 0.01
    assert abs(amp["S2"] - 1.0) < 0.01
    assert abs(b[0] - 5.0) < 0.01
    assert res.std() < 0.06


def test_fit_handles_gaps_without_filling():
    d = synthetic_year()
    gappy = d.drop(d.index[20000:26000])            # remove ~2 months
    _, amp, _ = H.fit(gappy.t.values, gappy.h.values)
    assert abs(amp["M2"] - 3.0) < 0.02


def test_spikes_and_flags_are_removed():
    d = synthetic_year()
    d.loc[1000, "h"] += 3.0                          # a spike
    d.loc[2000:2003, "h"] = 4.321                    # a 4-reading flat line
    d.loc[3000, "flag"] = "M"
    out, log = clean_station("TST", d)
    assert not out.keep[1000]
    assert not out.keep[2000:2003].any()
    assert not out.keep[3000]
    assert log["removed_spike"] >= 1 and log["removed_flat_line"] == 4 and log["removed_flag_M_or_N"] == 1


def test_clean_synthetic_data_loses_almost_nothing():
    out, log = clean_station("TST", synthetic_year())
    assert out.keep.mean() > 0.999
    assert not log["clip_rule_triggered"]


def test_stuck_floor_is_caught_as_flat_line():
    d = synthetic_year()
    floor = d.h.quantile(0.10)
    d.loc[d.h < floor, "h"] = round(floor, 3)        # sensor bottoms out at exactly one value
    out, log = clean_station("TST", d)
    assert log["removed_flat_line"] > 0.05 * len(d)  # long identical runs are removed by rule 2


def test_clipped_low_waters_trigger_the_rule():
    d = synthetic_year()
    floor = d.h.quantile(0.10)
    low = d.h < floor
    jitter = np.random.default_rng(1).normal(0, 0.01, low.sum())
    d.loc[low, "h"] = floor + jitter                 # clipped, but with sensor jitter (no flat runs)
    _, log = clean_station("TST", d)
    assert log["clip_rule_triggered"]
    assert log["removed_clipped_low_water"] > 0


def test_short_year_is_excluded():
    d = synthetic_year()
    d = d.iloc[: len(d) // 3]                          # four months only
    d.loc[:, "year"] = d.t.dt.year
    out, _ = clean_station("TST", d)
    yt, fits = triage_years("TST", out)
    assert yt.decision.iloc[0].startswith("excluded") and fits == []


def test_lagoon_energy_grows_with_range():
    t = np.arange(0, 30 * 24 * 3600, 150.0)
    def sea(R):
        return (R / 2) * np.cos(2 * np.pi * t / (12.42 * 3600))
    e_small, _ = lagoon(sea(4.0), 150.0, 10e6, 14, 1000.0, 1.5, 0.5)
    e_big, _ = lagoon(sea(8.0), 150.0, 10e6, 14, 1000.0, 1.5, 0.5)
    assert e_big > 2.5 * e_small > 0


def test_hourly_model_matches_yearly_model():
    from tidal.supply import lagoon_ts
    t = np.arange(0, 30 * 24 * 3600, 150.0)
    sea = 4.0 * np.cos(2 * np.pi * t / (12.42 * 3600)) + 1.5 * np.cos(2 * np.pi * t / (12.0 * 3600))
    e, _ = lagoon(sea, 150.0, 10e6, 14, 1000.0, 3.0, 1.0)
    p = lagoon_ts(sea, 150.0, 10e6, 14, 1000.0, 3.0, 1.0)
    assert abs(p.sum() * 150.0 - e) < 1e-6 * e


def test_storage_for_flat_load():
    from tidal.supply import supply_stats
    hr = np.tile([100.0, 0.0], 50)                     # 100 MW for an hour, then nothing
    s = supply_stats(hr, 25.0, round_trip=1.0)
    assert s["longest_gap_h"] == 1 and s["hours_tide_alone_pct"] == 50.0
    assert abs(s["storage_MWh"] - 25.0) < 1e-9        # each empty hour draws 25 MWh
