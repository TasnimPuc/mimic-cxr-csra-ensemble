# ---- what is in the bucket (MB per folder) ----
import importlib, pandas as pd, export_core as X; importlib.reload(X)
pd.set_option("display.max_rows", 200)
INV = X.inventory(depth=2); print(INV.to_string(index=False)); print(f"total {INV.MB.sum()/1024:.1f} GB")
