for k, t in {**GOLD, "threshold": TH_TABLE, **{f"counts_{k}": v.reset_index() for k, v in COUNTS.items()}}.items():
    fn = f"ensemble_ft2_{k}.csv"; t.to_csv(f"{WORK_DIR}/{fn}", index=False); bucket_upload(f"{WORK_DIR}/{fn}", f"checkpoints/ensemble_ft2/{fn}")
print("saved:", sorted(f"ensemble_ft2_{k}.csv" for k in list(GOLD) + ["threshold"]))
