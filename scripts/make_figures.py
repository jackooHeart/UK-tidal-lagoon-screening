"""Figures for the README. Usage: python scripts/make_figures.py"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})


def fig_ranges():
    s = pd.read_csv(os.path.join(RES, "v2", "station_summary.csv")).dropna(subset=["mean_range_m"])
    s = s.sort_values("mean_range_m")
    y = np.arange(len(s))
    fig, ax = plt.subplots(figsize=(7, 9))
    styles = {"high": (BLUE, "o", "high confidence (3+ clean years)"),
              "medium": (ORANGE, "s", "medium (1-3 clean years)"),
              "low": (AQUA, "D", "low (under 1 clean year)")}
    for conf, (c, m, lab) in styles.items():
        k = s.confidence.values == conf
        err = np.nan_to_num(s.range_sd_m.values[k])
        ax.errorbar(s.mean_range_m.values[k], y[k], xerr=err, fmt=m, color=c, ms=6, lw=1.5, capsize=3,
                    label=lab, mfc=c if conf != "low" else "white", mew=1.5)
    ax.set_yticks(y, [f"{a} ({b})" for a, b in zip(s.site, s.station)], fontsize=8)
    ax.set_xlabel("Mean tidal range (m), v2, with year-to-year scatter (1 sd)")
    ax.set_title("Cleaned tidal range at 41 UK gauges", loc="left", color=INK)
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "ranges_v2.png"), dpi=160)


def fig_sites():
    c = pd.read_csv(os.path.join(RES, "v2", "site_comparison.csv"))
    c["order"] = c.v2_GWh.fillna(c.v1_GWh_as_reported)
    c = c.sort_values("order")
    y = np.arange(len(c))
    fig, ax = plt.subplots(figsize=(8, 7.5))
    ax.scatter(c.v1_GWh, y, s=60, facecolors="white", edgecolors=INK2, lw=1.5, label="v1 (same code, same files)",
               zorder=3)
    lo = (c.v2_GWh - c["v2_GWh_low"]).fillna(0)
    hi = (c["v2_GWh_high"] - c.v2_GWh).fillna(0)
    ax.errorbar(c.v2_GWh, y, xerr=[lo, hi], fmt="o", color=BLUE, ms=7, lw=1.5, capsize=3,
                label="v2 with energy interval", zorder=4)
    for yi, (_, r) in zip(y, c.iterrows()):
        if isinstance(r.v2_status, str) and not r.v2_status.startswith(("direct", "flagged")):
            note = "needs local tide survey" if "survey" in r.v2_status else "gauge data not in repo"
            ax.text(20, yi, note, va="center", fontsize=8, color=INK2, style="italic")
        elif isinstance(r.v2_status, str) and r.v2_status.startswith("flagged"):
            ax.text(r.v2_GWh + 25, yi, "15-30 km from gauge", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, c.site, fontsize=8)
    ax.set_xlabel("Annual energy, 10 km2 two-way lagoon (GWh/yr)")
    ax.set_xlim(0, 950)
    ax.set_title("Site energy: v1 vs v2", loc="left", color=INK)
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "sites_v1_v2.png"), dpi=160)


def fig_scaling():
    e = pd.read_csv(os.path.join(RES, "v2", "energy_scaling_check.csv"))
    fig, ax = plt.subplots(figsize=(6, 4))
    for code, col in zip(["AVO", "HEY", "ILF"], [BLUE, ORANGE, AQUA]):
        g = e[(e.station == code) & (e.scale != "elasticity")]
        sc = g.scale.astype(float).values
        rel = g.GWh.values / g.GWh.values[sc == 1.0][0]
        el = float(e[(e.station == code) & (e.scale == "elasticity")].GWh.iloc[0])
        ax.plot((sc - 1) * 100, (rel - 1) * 100, "-o", color=col, lw=2, ms=6, label=f"{code}: slope {el:.2f}")
    xs = np.linspace(-10, 10, 50)
    ax.plot(xs, ((1 + xs / 100) ** 2 - 1) * 100, "--", color=INK2, lw=1.2, label="E ~ R^2 (slope 2)")
    ax.set_xlabel("Change in tidal range (%)")
    ax.set_ylabel("Change in annual energy (%)")
    ax.set_title("Energy grows a little slower than range squared", loc="left", color=INK)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "energy_scaling.png"), dpi=160)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    fig_ranges()
    fig_sites()
    fig_scaling()
    print("figures written to", FIG)
