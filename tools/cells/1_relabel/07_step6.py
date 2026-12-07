# ---- data: report + CheXpert/NegBio (study) + radiologist 687 ----
import importlib, numpy as np, pandas as pd, ext_core as E, rl_core as R; importlib.reload(E); importlib.reload(R)
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 60)
store = E.Store()
rep, CHX, NB = R.load_reports(store); RAD = R.load_rad(store)
RAD = RAD[RAD.index.isin(rep.study_id)]
g = rep.set_index("study_id").loc[RAD.index]
G_IMP = g.report_text.map(R.impression).tolist(); G_FULL = g.report_text.map(R.findings_impression).tolist()
print(f"report {len(rep):,} | radiologist study (report ache) {len(RAD)} | radiologist positive:")
print(RAD[[d for d in R.DISEASE_LABELS if d in RAD.columns]].eq(1).sum().to_string())
print("\nudahoron impression:", G_IMP[0][:300]); print("udahoron findings+impression:", G_FULL[0][:300])
