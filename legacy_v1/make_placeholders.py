"""DRY-RUN ONLY: fake financial / environmental / social tables to test the merge route.

Usage: python3 make_placeholders.py <sites.csv> <physical.csv> <out_dir>
Every row has is_placeholder = true. Delete these files when real teammate data arrives.
"""
import sys, math
import numpy as np, pandas as pd

sites = pd.read_csv(sys.argv[1])
phys = pd.read_csv(sys.argv[2]).set_index("site_id")
out = sys.argv[3]
fin, env, soc = [], [], []
for s in sites.site_id:
    rng = np.random.default_rng(abs(hash(s)) % 2**32 if False else int(s[1:]) * 97)
    gwh = phys.loc[s, "annual_GWh"]
    capex = float(rng.uniform(900, 1600))
    opex = float(rng.uniform(12, 30))
    crf = 0.07 / (1 - 1.07 ** -120)
    lcoe = None if pd.isna(gwh) or gwh <= 0 else round((capex * crf + opex) * 1e6 / (gwh * 1e3), 1)
    fscore = None if lcoe is None else int(round(max(0, min(100, (250 - lcoe) / (250 - 80) * 100))))
    fin.append(dict(site_id=s, score=fscore, confidence="low", capex_GBP_m=round(capex), opex_GBP_m_per_yr=round(opex, 1),
                    discount_rate_pct=7, lifetime_yr=120, lcoe_GBP_per_MWh=lcoe, is_placeholder=True))
    overlap = float(rng.uniform(0, 100))
    habitat = float(rng.uniform(0.5, 8))
    escore = int(round(max(0, 100 - 0.6 * overlap - 5 * habitat)))
    env.append(dict(site_id=s, score=escore, confidence="low", protected_area_overlap_pct=round(overlap, 1),
                    intertidal_habitat_lost_km2=round(habitat, 1), is_placeholder=True))
    jobs = int(rng.integers(20, 150))
    pop = int(rng.integers(5000, 400000))
    sscore = int(round(min(100, jobs / 1.5 * 0.6 + (1 - min(pop, 400000) / 400000) * 40)))
    soc.append(dict(site_id=s, score=sscore, confidence="low", jobs_operation=jobs,
                    population_within_10km=pop, is_placeholder=True))
pd.DataFrame(fin).to_csv(f"{out}/PLACEHOLDER_financial.csv", index=False)
pd.DataFrame(env).to_csv(f"{out}/PLACEHOLDER_environmental.csv", index=False)
pd.DataFrame(soc).to_csv(f"{out}/PLACEHOLDER_social.csv", index=False)
print("wrote placeholder tables for", len(sites), "sites")
