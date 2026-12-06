# Where should the UK build its first tidal lagoon? Screening v2

A reproducible pipeline that turns over 20 years (2001-2024) of raw UK tide-gauge records into tidal
ranges with error bars and annual lagoon energy for 23 candidate sites, with every
data-cleaning decision logged.

v1 was built in a hackathon (GreenHack, November 2026). This repository is v2: it
keeps the v1 physics frozen as a baseline and fixes the data side first. It cleans
the records before fitting, applies the year-quality rules that v1 only used as
labels, puts an uncertainty on every range, and stops borrowing tides from gauges
that are too far away.

## Headline results

| Question | Answer |
| --- | --- |
| Does cleaner data change the tidal ranges? | Barely. Across 41 gauges the mean range moves by -2.5% to +1.2%, and 38 of 41 move by under 1%. |
| Does it change which sites look best? | No. Kendall's tau between v1 and v2 site energy is **0.95** (16 sites with data in both). |
| How much data survives cleaning? | 191 of 437 station-years pass all quality rules. 5.8 million of 15.3 million 15-minute records carry BODC flags M/N or null values and are dropped. |
| How sure are the ranges? | 25 gauges high confidence (3+ clean years), 9 medium, 7 low (under one clean year, including Mumbles, the gauge behind Swansea Bay). |
| Which sites lose their estimate? | Carmarthen Bay (33 km), Rye Bay (47 km) and The Wash (67 km) are too far from any gauge: they need a local tide survey. Cardiff (16 km) and the Solway Firth (30 km) are flagged. |
| Is energy error twice the range error? | Slightly less. Stretching real tides by +/-10% gives an energy elasticity of 1.5-1.9, because turbines hit rated power on big tides. "Twice" is a safe upper bound. |
| Are low waters being clipped by drying sensors? | Only Dover stands out (+0.11 m, 3.6 robust sd above the other gauges). Fixing it raises Dover's range by 0.6%: real but small. |

**The point to take away:** measurement noise is not what limits this screening.
Year-to-year scatter puts under 2% on most site energies. The large uncertainties
are elsewhere: sites far from their gauge, the 0D model's physics (it reads 1.51x
measured output at La Rance), and the start/stop-head optimiser, which moves energy
by up to 6% at low-range sites.

![Site energy, v1 vs v2](figures/sites_v1_v2.png)

## What the pipeline does

```
BODC yearly files  ->  clean  ->  triage years  ->  harmonic fit  ->  range +/- scatter  ->  0D lagoon  ->  site table
  (15-min levels)      rules 1-3     rules 4-5       20 constituents    nodal-mean tide        energy           distance bands
```

1. **Read** BODC yearly files (sea level in metres above chart datum, every 15 minutes).
2. **Clean** each record, logging every removal (`src/tidal/cleaning.py`):
   flags and null values, spikes over 4 robust standard deviations, stuck-sensor flat
   lines, and clipped low waters.
3. **Triage years**: keep a year only if it is at least 40% usable, covers every month
   and most spring-neap cycles, and has no datum shift or M2 drift against the station median.
4. **Fit** 20 tidal constituents per kept year by least squares, with nodal corrections
   (`src/tidal/harmonics.py`).
5. **Range with uncertainty**: rebuild a nodal-mean tide from each year's fit; the station
   range is the mean of the years' coefficients, and its error bar is the year-to-year scatter.
6. **Energy**: run the 0D lagoon model (unchanged from v1) for a 10 km2 lagoon, with start
   and stop heads optimised on 30 days of tide.
7. **Sites**: attach each site to its gauge, and band it by distance: under 15 km direct,
   15-30 km flagged, over 30 km no estimate.

A plain-language guide to every method, written for presenting this work, is in
[docs/METHOD_EXPLAINER.md](docs/METHOD_EXPLAINER.md).

## Results files

| File | What it holds |
| --- | --- |
| `results/v2/cleaning_log.csv` | Records removed per gauge, by rule, plus the low-water offset test |
| `results/v2/station_years.csv` | Every station-year: coverage, fit, and why it was kept or excluded |
| `results/v2/station_summary.csv` | Range +/- scatter, confidence and energy interval per gauge |
| `results/v2/site_comparison.csv` | The 23 sites: gauge, distance band, v1 and v2 energy, status |
| `results/v2/energy_scaling_check.csv` | The energy-vs-range elasticity test |
| `results/v2/head_grid_check.csv` | Coarse vs fine start/stop-head optimisation |
| `results/v2/lowwater_check.csv` | Range with and without the clipped-low-water rule |
| `results/v1_baseline/` | The frozen v1 code rerun on the same files (the fair baseline) |

![Cleaned tidal range at 41 gauges](figures/ranges_v2.png)

## Run it yourself

```bash
pip install -r requirements.txt
python scripts/run_v2.py <stations_dir> results/v2        # about 2 minutes for 42 gauges
python scripts/compare_sites.py
python scripts/check_energy_scaling.py <stations_dir>
python scripts/check_head_grid.py <stations_dir>
python scripts/make_figures.py
python -m pytest tests                                    # 8 tests on synthetic tides
```

`<stations_dir>` holds one folder per gauge, e.g. `AVO/2004AVO.txt`. The raw data
(about 760 MB) is not in this repository; see [data/README.md](data/README.md).

## Known gaps and next steps

- **Three Severn gauges are missing from this dataset**: Hinkley Point (HIN), Newport (NPO)
  and Portbury (PTB). Cardiff, Newport, West Somerset and Portishead therefore have v1
  numbers only. Adding those folders and rerunning fills them in.
- **15-30 km sites** need the modelled range ratio from the environment grid (not in this
  repository) before their energy can be trusted.
- **Model calibration** (v2 plan, part 2): add an area-elevation curve, a head-dependent
  turbine efficiency, per-plant operating modes and real tidal constituents for La Rance
  and Sihwa, then fit on La Rance and predict Sihwa and Swansea.
- **Head optimisation**: optimise start/stop heads per range band (neap, mean, spring)
  on the full year instead of one pair on 30 days.

## Credits

Built by the GreenHack team: Jacko, Sanjana and Aiden. v1 pipeline, site screening,
environment grid and social-context research were team work; this v2 data-cleaning
and uncertainty layer extends it. See [CREDITS.md](CREDITS.md).

Tide-gauge data: British Oceanographic Data Centre (BODC), UK National Tide Gauge
Network. Contains public sector information licensed under the
[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
