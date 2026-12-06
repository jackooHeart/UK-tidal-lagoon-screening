"""Turn the teammate's company financials into a financial factor per site.

Usage: python3 adapt_financial.py <uk_tidal_power_companies_financials.csv> <physical.csv> <financial.csv>

The file is mostly tidal-STREAM companies. Two things in it apply to lagoons:
  1. Cost benchmark: Mersey Tidal Power (tidal range), 700-1,000 MW for about GBP 3.5bn  -> GBP m per MW
  2. Price benchmark: the latest tidal CfD strike price (AR7a, GBP/MWh, 2024 prices)      -> score ceiling
Cost per site = installed MW x benchmark GBP m/MW, with the wall share scaled by wall height squared
relative to the Mersey site (L08). Wall height = depth below LAT + spring range + 1 m freeboard.
"""
import sys, re
import pandas as pd

COMP, PHYS, OUT = sys.argv[1:4]
CIVILS_SHARE = 0.55   # assumed share of capex in the wall/embankment (scales with height^2)
OPEX_SHARE = 0.01     # assumed O&M per year, as a share of capex
DISCOUNT = 0.07       # commercial discount rate
DISCOUNT_RAB = 0.035  # regulated-asset-base style public financing (Mersey's preferred model)
LIFE_YR = 120
REF_SITE = "L08"      # Mersey: the benchmark's own location

c = pd.read_csv(COMP)
mersey = c[c.technology_type.str.contains("Tidal Range", case=False, na=False)].iloc[0]
capex_ref = float(mersey.estimated_total_funding_gbp_m)
mw = [float(x.replace(",", "")) for x in re.findall(r"([\d,]+)\s*-\s*([\d,]+)\s*MW", mersey.financial_notes)[0]]
mw_ref = sum(mw) / 2
gbp_m_per_mw = capex_ref / mw_ref
cfd_ceiling = float(c.ar7a_strike_2024_gbp_mwh.max())
p = pd.read_csv(PHYS).set_index("site_id")
H = p.median_depth_m + p.spring_range_m + 1.0
H_ref = float(H[REF_SITE])


def crf(r, n):
    return r / (1 - (1 + r) ** -n)


rows = []
for sid, r in p.iterrows():
    if pd.isna(r.annual_GWh) or r.annual_GWh <= 0 or pd.isna(H[sid]):
        rows.append(dict(site_id=sid, score=None, confidence=None))
        continue
    capex = r.installed_MW * gbp_m_per_mw * ((1 - CIVILS_SHARE) + CIVILS_SHARE * (H[sid] / H_ref) ** 2)
    opex = OPEX_SHARE * capex
    lcoe = (capex * crf(DISCOUNT, LIFE_YR) + opex) / r.annual_GWh * 1000
    lcoe_rab = (capex * crf(DISCOUNT_RAB, LIFE_YR) + opex) / r.annual_GWh * 1000
    score = max(0, min(100, (cfd_ceiling - lcoe) / (cfd_ceiling - 90) * 100))
    rows.append(dict(site_id=sid, score=int(round(score)), confidence="medium" if sid == REF_SITE else "low",
                     capex_GBP_m=round(capex), opex_GBP_m_per_yr=round(opex, 1),
                     lcoe_GBP_per_MWh=round(lcoe, 1), lcoe_GBP_per_MWh_at_3_5pct=round(lcoe_rab, 1),
                     wall_height_m=round(float(H[sid]), 1), cfd_reference_GBP_per_MWh=cfd_ceiling))
out = pd.DataFrame(rows)
out.to_csv(OUT, index=False)
print(f"benchmark: Mersey GBP {capex_ref:.0f}m / {mw_ref:.0f} MW = GBP {gbp_m_per_mw:.2f}m per MW; "
      f"score 100 at <= GBP 90/MWh, 0 at >= GBP {cfd_ceiling:.0f}/MWh (AR7a tidal CfD)")
print(out.to_string(index=False))
