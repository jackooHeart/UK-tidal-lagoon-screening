"""Tide gauge -> station profiles for lagoon screening.

Usage: python3 pipeline.py <stations_dir> <out_dir>
Each station is a folder of BODC yearly files (e.g. HIN/2015HIN.txt).
Outputs: station_years.csv, station_profiles.json, lagoon_runs.csv
"""
import re, sys, os, glob, json, math
import numpy as np, pandas as pd


ROW = re.compile(r"^\s*\d+\)\s+(\S+)\s+(\S+)\s+(-?[\d.]+)([A-Z]?)\s+(-?[\d.]+)([A-Z]?)")
HDR = re.compile(r"^(Site|Latitude|Longitude|Port):\s+(.+?)\s*$")

# ---------- harmonic analysis ----------
CONST = {"M2": 12.4206012, "S2": 12.0, "N2": 12.65834751, "K2": 11.96723606,
         "K1": 23.93447213, "O1": 25.81933871, "P1": 24.06588766, "Q1": 26.868350,
         "L2": 12.19162085, "NU2": 12.62600509, "MU2": 12.8717576, "2N2": 12.90537297,
         "M4": 6.210300601, "MS4": 6.103339275, "MN4": 6.269173724, "M6": 4.140200401,
         "M8": 3.105150301, "MSf": 354.3670666, "Sa": 8766.15265, "Ssa": 4383.076325}
NAMES = list(CONST)
T0 = np.datetime64("2000-01-01T00:00")


def nodal(t):
    """Nodal amplitude factors f and phase corrections u (radians) per constituent (Schureman approximations).
    N = longitude of the Moon's ascending node, which cycles every 18.61 years."""
    days = (t - np.datetime64("2000-01-01T12:00")) / np.timedelta64(1, "D")
    N = np.radians(125.0445 - 0.0529539 * days)
    c, s2 = np.cos(N), np.sin(N)
    fM2 = 1.0004 - 0.0373 * c + 0.0002 * np.cos(2 * N)
    uM2 = np.radians(-2.14 * s2)
    fK1 = 1.0060 + 0.1150 * c - 0.0088 * np.cos(2 * N)
    uK1 = np.radians(-8.86 * s2 + 0.68 * np.sin(2 * N))
    fO1 = 1.0089 + 0.1871 * c - 0.0147 * np.cos(2 * N)
    uO1 = np.radians(10.80 * s2 - 1.34 * np.sin(2 * N))
    fK2 = 1.0241 + 0.2863 * c + 0.0083 * np.cos(2 * N)
    uK2 = np.radians(-17.74 * s2 + 0.68 * np.sin(2 * N))
    one, zero = np.ones_like(c), np.zeros_like(c)
    return {"M2": (fM2, uM2), "N2": (fM2, uM2), "2N2": (fM2, uM2), "MU2": (fM2, uM2), "NU2": (fM2, uM2),
            "L2": (fM2, uM2), "S2": (one, zero), "K2": (fK2, uK2), "K1": (fK1, uK1), "O1": (fO1, uO1),
            "Q1": (fO1, uO1), "P1": (one, zero), "M4": (fM2 ** 2, 2 * uM2), "MN4": (fM2 ** 2, 2 * uM2),
            "MS4": (fM2, uM2), "M6": (fM2 ** 3, 3 * uM2), "M8": (fM2 ** 4, 4 * uM2), "MSf": (fM2, -uM2),
            "Sa": (one, zero), "Ssa": (one, zero)}


def design(t, nodal_corr=True):
    """Harmonic design matrix. nodal_corr=True applies the 18.6-year nodal factors for the dates in t;
    False gives the nodal-mean tide (f = 1, u = 0), used to compare stations on a common footing."""
    th = (t - T0) / np.timedelta64(1, "h")
    cols = [np.ones_like(th, dtype=float)]
    nf = nodal(t) if nodal_corr else None
    for n in NAMES:
        w = 2 * np.pi / CONST[n]
        f, u = nf[n] if nf else (1.0, 0.0)
        cols += [f * np.cos(w * th + u), f * np.sin(w * th + u)]
    return np.column_stack(cols)


def read_station(folder):
    meta, frames = {}, []
    for f in sorted(glob.glob(os.path.join(folder, "*.txt"))):
        recs = []
        for line in open(f, errors="ignore"):
            m = ROW.match(line)
            if m:
                recs.append((m[1] + " " + m[2], float(m[3]), m[4]))
            elif not recs:
                h = HDR.match(line)
                if h:
                    meta[h[1]] = h[2]
        d = pd.DataFrame(recs, columns=["t", "h", "flag"])
        d["t"] = pd.to_datetime(d["t"], format="%Y/%m/%d %H:%M:%S")
        frames.append(d)
    return meta, pd.concat(frames, ignore_index=True)


# ---------- 0D lagoon model ----------
G, RHO = 9.81, 1025.0


def lagoon(sea, dt, area_m2, n_turb, sluice_m2, hs, he, mode="two-way",
           diam=7.2, rated=20e6, eff=0.88, cd=1.0):
    """Return (energy J, peak W). sea: water levels outside (m, any datum)."""
    at = math.pi * diam ** 2 / 4
    cap = n_turb * rated
    hin = sea[0]
    st = "hold"
    E = 0.0
    pk = 0.0
    k_t = n_turb * cd * at
    k_s = cd * (sluice_m2 + n_turb * at)
    h_prev = 0.0
    for hout in sea:
        h = hout - hin
        ah = abs(h)
        # ebb generation = lagoon higher than sea (h < 0)
        gen_ok = mode == "two-way" or h < 0
        if st == "hold":
            if ah >= hs and gen_ok:
                st = "gen"
            elif mode == "ebb" and h > 0.05:
                st = "fill"
        elif st == "gen" and ah <= he:
            st = "sl"
        elif st in ("sl", "fill") and (ah < 0.05 or h * h_prev < 0):
            # levels have met: stop when close OR when the head has changed sign
            # (a coarse step can jump past the 5 cm band and would otherwise keep sluicing)
            st = "hold"
        q = 0.0
        if st == "gen":
            q = k_t * math.sqrt(2 * G * ah)
            p = eff * RHO * G * q * ah
            if p > cap:
                p = cap
                q = p / (eff * RHO * G * ah)
            E += p * dt
            if p > pk:
                pk = p
            q = math.copysign(q, h)
        elif st in ("sl", "fill"):
            q = math.copysign(k_s * math.sqrt(2 * G * ah), h)
        hin += q / area_m2 * dt
        h_prev = h
    return E, pk


def optimise(sea, dt, area, n, sl, R, mode):
    best = (-1, None)
    for hs in np.arange(1.0, max(1.5, 0.75 * R), 0.5):
        for he in (0.5, 1.0, 1.5, 2.0):
            if he >= hs - 0.4:
                continue
            e, _ = lagoon(sea, dt, area, n, sl, hs, he, mode)
            if e > best[0]:
                best = (e, (round(float(hs), 1), he))
    return best[1]


# ---------- main ----------
def main(SRC, OUT):
  os.makedirs(OUT, exist_ok=True)
  years_rows, profiles, runs = [], [], []
  for folder in sorted(glob.glob(os.path.join(SRC, "[A-Z][A-Z][A-Z]"))):
      code = os.path.basename(folder)
      meta, d = read_station(folder)
      d = d.drop_duplicates("t").sort_values("t")
      d["good"] = (d.flag == "") & (d.h > -90)
      d["year"] = d.t.dt.year
      fits = []
      for y, g in d.groupby("year"):
          pct = g.good.mean() * 100
          row = dict(station=code, year=int(y), usable_pct=round(pct, 1))
          gg = g[g.good]
          if pct >= 40:
              X = design(gg.t.values)
              b, *_ = np.linalg.lstsq(X, gg.h.values, rcond=None)
              res = gg.h.values - X @ b
              amp = {n: float(np.hypot(b[1 + 2 * i], b[2 + 2 * i])) for i, n in enumerate(NAMES)}
              row.update(MSL_ACD=round(float(b[0]), 2), M2=round(amp["M2"], 3), S2=round(amp["S2"], 3),
                         rms_residual=round(float(res.std()), 3))
              fits.append((pct, y, b, amp))
          years_rows.append(row)
      usable = [r for r in years_rows if r["station"] == code]
      full = [r["year"] for r in usable if r["usable_pct"] >= 90]
      partial = [r["year"] for r in usable if 40 <= r["usable_pct"] < 90]
      prof = dict(station=code, site=meta.get("Site", code), lat=float(meta.get("Latitude", "nan")),
                  lon=float(meta.get("Longitude", "nan")), years_in_files=f"{d.year.min()}-{d.year.max()}",
                  full_years=full, partial_years=partial)
      if not fits:
          # fallback: no year reaches 40%, so use the best year if it still has >= 25% (about 3 months)
          y_best = max(usable, key=lambda r: r["usable_pct"]) if usable else None
          if y_best and y_best["usable_pct"] >= 25:
              gg = d[(d.year == y_best["year"]) & d.good]
              X = design(gg.t.values)
              b, *_ = np.linalg.lstsq(X, gg.h.values, rcond=None)
              amp = {n: float(np.hypot(b[1 + 2 * i], b[2 + 2 * i])) for i, n in enumerate(NAMES)}
              fits.append((y_best["usable_pct"], y_best["year"], b, amp))
              prof["partial_years"] = [y_best["year"]]
      if not fits:
          prof["status"] = "no usable year"
          profiles.append(prof)
          continue
      pct, yref, b, amp = max(fits, key=lambda x: (x[0], x[1]))
      m2 = np.mean([f[3]["M2"] for f in fits])
      s2 = np.mean([f[3]["S2"] for f in fits])
      tt = np.arange(np.datetime64(f"{yref}-01-01T00:00"), np.datetime64(f"{yref + 1}-01-01T00:00"),
                     np.timedelta64(15, "m"))
      sea = design(tt, nodal_corr=False) @ b  # nodal-mean tide: every station on the same footing
      s = pd.Series(sea)
      hw = s[(s.shift(1) < s) & (s.shift(-1) <= s)].values
      lw = s[(s.shift(1) > s) & (s.shift(-1) >= s)].values
      n = min(len(hw), len(lw))
      rng = np.abs(hw[:n] - lw[:n])
      R = float(rng.mean())
      prof.update(status="ok", reference_year=int(yref), reference_year_usable_pct=round(pct, 1),
                  M2=round(m2, 3), S2=round(s2, 3), K1=round(float(np.mean([f[3]["K1"] for f in fits])), 3),
                  M4=round(float(np.mean([f[3]["M4"] for f in fits])), 3),
                  mean_range_m=round(R, 2), spring_range_m=round(2 * (m2 + s2), 2),
                  neap_range_m=round(2 * (m2 - s2), 2), max_range_m=round(float(rng.max()), 2),
                  form_factor=round((prof.get("K1", 0) or 0), 3))
      prof["form_factor"] = round((np.mean([f[3]["K1"] + f[3]["O1"] for f in fits])) / (m2 + s2), 3)
      # lagoon runs: 2.5-min steps (converged within ~1% of 30 s steps), optimise heads on 30 days, then full year
      sea5 = np.interp(np.arange(0, len(sea) * 6) / 6.0, np.arange(len(sea)), sea)
      dt = 150.0
      month = sea5[: 30 * 576]
      for area_km2 in (5, 10, 20, 50):
          A = area_km2 * 1e6
          nt = max(4, round(1.4 * area_km2))
          sl = 100.0 * area_km2
          for mode in ("two-way", "ebb"):
              if R < 2.0:
                  runs.append(dict(station=code, area_km2=area_km2, turbines=nt, sluice_m2=sl, mode=mode,
                                   start_head_m=None, end_head_m=None, annual_GWh=0.0, peak_MW=0.0,
                                   capacity_factor=0.0))
                  continue
              hs, he = optimise(month, dt, A, nt, sl, R, mode)
              E, pk = lagoon(sea5, dt, A, nt, sl, hs, he, mode)
              gwh = E / 3.6e12
              runs.append(dict(station=code, area_km2=area_km2, turbines=nt, sluice_m2=sl, mode=mode,
                               start_head_m=hs, end_head_m=he, annual_GWh=round(gwh, 1),
                               peak_MW=round(pk / 1e6, 1),
                               capacity_factor=round(gwh * 1e3 / (nt * 20 * 8766), 3)))
      profiles.append(prof)
      print(code, prof["site"], "R=%.2f" % R, flush=True)

  pd.DataFrame(years_rows).to_csv(os.path.join(OUT, "station_years.csv"), index=False)
  pd.DataFrame(runs).to_csv(os.path.join(OUT, "lagoon_runs.csv"), index=False)
  json.dump(profiles, open(os.path.join(OUT, "station_profiles.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
