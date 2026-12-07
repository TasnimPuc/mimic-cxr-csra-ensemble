# ---- Results zip -> Output tab: results_external.zip (GitHub-safe) + private_external.zip (your backup only) ----
import importlib, export_core as X; importlib.reload(X)
X.package("external", include_private=True, include_weights=False)
