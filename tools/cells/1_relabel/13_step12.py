# ---- ASSEMBLE -> relabel_v1/labels_study.parquet ----
if ACCOUNT == "A":
    OUT = R.assemble(store)
    print(R.change_table(OUT).to_string(index=False))
    test_ids = set(pd.read_csv(R.get_csv(store, "mimic-cxr-2.0.0-split.csv.gz")).query("split == 'test'").study_id)
    print(f"\ntest study relabel-o hoyeche: {OUT.study_id.isin(test_ids).sum():,}")
    print(json.dumps(store.read_json(R.rp("meta.json")), indent=1, ensure_ascii=False)[:1500])
