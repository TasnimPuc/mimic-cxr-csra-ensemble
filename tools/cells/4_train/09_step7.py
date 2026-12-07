# ---- training history (val / calib / selection mAP, AUC, target-5) ----
H = C.plot_history(store)
_d = store.read_json(f"{C.CKPT}/DONE.json"); print({k: v for k, v in _d.items() if k != "hist"})
