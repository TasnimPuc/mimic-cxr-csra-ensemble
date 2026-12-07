# ---- Results zip -> Output tab: results_ensemble.zip (GitHub-safe) + private_ensemble.zip (your backup only) ----
import importlib, export_core as X; importlib.reload(X)
X.package("ensemble", include_private=True, include_weights=False)
