# ---- Results zip -> Output tab: results_<MODEL>.zip (GitHub-safe) + private_<MODEL>.zip (your backup only) ----
import importlib, export_core as X; importlib.reload(X)
X.package(MODEL, include_private=True, include_weights=False)
