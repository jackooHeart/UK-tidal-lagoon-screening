"""Tides for AI: can a tidal lagoon supply a data centre around the clock?

Usage:  python scripts/tides_for_ai.py <stations_dir> <out_dir> [STATION]

Rebuilds one year of tide for a gauge (default AVO, Avonmouth) from the cleaned harmonic
fit, runs the 0D lagoon hour by hour (10 km2, two-way), and compares two operating
settings: the energy-optimal start/stop heads from the grid search, and a steadier
4.0/1.5 m setting. Writes tides_for_ai_storage.csv and tides_for_ai.png to out_dir.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from tidal import harmonics as H  # noqa: E402
from tidal.bodc import read_station  # noqa: E402
from tidal.cleaning import RULES, clean_station, triage_years  # noqa: E402
from tidal.lagoon import optimise  # noqa: E402
from tidal.supply import lagoon_ts, supply_stats  # noqa: E402

AREA_KM2, REF_YEAR, DT = 10, 2015, 150.0
STEADY_HEADS = (4.0, 1.5)
LOADS = np.arange(10, 81, 5)


def hourly_output(sea15, heads):
    sea = np.interp(np.arange(len(sea15) * 6) / 6.0, np.arange(len(sea15)), sea15)
    nt, sl = max(4, round(1.4 * AREA_KM2)), 100.0 * AREA_KM2
    P = lagoon_ts(sea, DT, AREA_KM2 * 1e6, nt, sl, *heads)
    return P.reshape(-1, 24).mean(axis=1) / 1e6, sea, nt, sl


def main(stations_dir, out_dir, code="AVO"):
    os.makedirs(out_dir, exist_ok=True)
    meta, d = read_station(os.path.join(stations_dir, code))
    d, _ = clean_station(code, d, RULES)
    _, fits = triage_years(code, d)
    b = np.mean([f["b"] for f in fits], axis=0)
    _, sea15 = H.one_year_tide(b, REF_YEAR)
    R = float(H.tidal_ranges(sea15).mean())

    sea = np.interp(np.arange(len(sea15) * 6) / 6.0, np.arange(len(sea15)), sea15)
    nt, sl = max(4, round(1.4 * AREA_KM2)), 100.0 * AREA_KM2
    opt = optimise(sea[: 30 * 576], DT, AREA_KM2 * 1e6, nt, sl, R, "two-way")
    hr_opt, *_ = hourly_output(sea15, opt)
    hr_std, *_ = hourly_output(sea15, STEADY_HEADS)
    print(f"{code}: energy-optimal heads {opt}: {hr_opt.sum() / 1e3:.1f} GWh/yr; "
          f"steady heads {STEADY_HEADS}: {hr_std.sum() / 1e3:.1f} GWh/yr")

    rows = []
    for L in LOADS:
        a, s = supply_stats(hr_opt, L), supply_stats(hr_std, L)
        rows.append(dict(load_MW=L,
                         storage_MWh_optimal=a["storage_MWh"], storage_MWh_steady=s["storage_MWh"],
                         hours_tide_alone_pct_optimal=a["hours_tide_alone_pct"],
                         hours_tide_alone_pct_steady=s["hours_tide_alone_pct"],
                         longest_gap_h_optimal=a["longest_gap_h"], longest_gap_h_steady=s["longest_gap_h"]))
    tab = pd.DataFrame(rows)
    tab.round(1).to_csv(os.path.join(out_dir, "tides_for_ai_storage.csv"), index=False)
    print(tab[tab.load_MW.isin([25, 50, 75])].round(0).to_string(index=False))

    # figure: a neap week, and storage vs load
    day = hr_opt.reshape(-1, 24).sum(axis=1)
    zero = np.where(day < 1)[0]
    s0 = (max(0, zero[0] - 2) if len(zero) else 0) * 24
    w = slice(s0, s0 + 7 * 24)
    days = np.arange(7 * 24) / 24
    c1, c2 = "#9aa3ad", "#0b6e8a"
    plt.rcParams.update({"font.size": 18, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.33, 7.5),
                                   gridspec_kw=dict(width_ratios=[1.5, 1], wspace=0.32))
    ax1.fill_between(days, hr_opt[w], step="mid", color=c1, alpha=0.6, lw=0)
    ax1.step(days, hr_std[w], where="mid", color=c2, lw=1.8)
    ax1.axhline(50, color="#c0392b", lw=2, ls="--")
    ax1.set(xlim=(0, 7), ylim=(0, 300), xlabel="Day of a neap week", ylabel="Lagoon output (MW)")
    ax1.set_title("Max-energy settings go dark at neaps", loc="left", pad=48)
    ax1.legend(handles=[Patch(color=c1, alpha=0.6, label=f"Max energy ({opt[0]:g} m start)"),
                        Line2D([], [], color=c2, lw=2.5, label=f"Steadier ({STEADY_HEADS[0]:g} m start)")],
               loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=15)
    ax1.text(0, -0.19, "– – a 50 MW data centre", transform=ax1.transAxes, color="#c0392b", va="top")
    ax2.plot(LOADS, tab.storage_MWh_optimal / 1e3, "o-", color=c1, lw=2.5)
    ax2.plot(LOADS, tab.storage_MWh_steady / 1e3, "o-", color=c2, lw=2.5)
    ax2.axhline(1.243, color="0.3", lw=1.2, ls=":")
    ax2.text(0, -0.19, "··· UK's largest battery (1.2 GWh)", transform=ax2.transAxes, color="0.3", va="top")
    ax2.set(xlim=(5, 85), xlabel="Flat data-centre load (MW)", ylabel="Battery for 24/7 supply (GWh)")
    ax2.set_title("Storage needed all year", loc="left", pad=48)
    fig.savefig(os.path.join(out_dir, "tides_for_ai.png"), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main(*sys.argv[1:4])
