# ---- data table (prothom account banay -> GCS; baki-ra same ta ney) + image cache + pretrained weight ----
import importlib, pandas as pd, abl4_core as C; importlib.reload(C)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
store = C.Store()
df, box = C.build_tables(store); C.data_summary(df, box)
need = df.loc[df.role.isin(["train"] + [r for r, _ in C.EVAL_SETS.values()]), "file"]
C.ensure_images(store, need)
timm.create_model(C.MODEL_NAME, pretrained=True)
print(C.job_status(store).to_string(index=False))
