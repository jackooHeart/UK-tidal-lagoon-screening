# Data

## Included here

| File | What it is |
| --- | --- |
| `sites.csv` | The 23 candidate sites, their approximate coordinates and v1 gauge assignment |
| `v1_site_features.csv` | v1 site table as reported in the hackathon (frozen) |
| `v1_gauge_profiles.json` | v1 gauge profiles, used for coordinates of gauges not in this dataset |

## Not included: raw tide-gauge records (about 760 MB)

Download yearly 15-minute files for each gauge from the BODC UK National Tide Gauge
Network on the BODC website (bodc.ac.uk; free registration),
then arrange them one folder per gauge:

```
stations/
  AVO/2004AVO.txt 2005AVO.txt ...
  DOV/2015DOV.txt ...
```

This analysis used 42 gauges, 2001-2024. Hinkley Point (HIN), Newport (NPO) and
Portbury (PTB) were used in v1 but are not in this dataset yet.

Licence: Open Government Licence v3.0. Contains public sector information.
