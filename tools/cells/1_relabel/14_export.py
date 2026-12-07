# ---- Results zip -> Output tab: results_relabel.zip (GitHub-safe) + private_relabel.zip (your backup only) ----
if ACCOUNT == "A":
    import importlib, export_core as X; importlib.reload(X)
    X.package("relabel", include_private=True, include_weights=False)
