if ACCOUNT == "A":
    # ---- CheXbert pura MIMIC (impression + findings+impression), GCS-e thakle skip ----
    need = [k for k in ("chexbert_imp", "chexbert_full") if not store.exists(R.rp(f"{k}.parquet"))]
    if need:
        tok, cb = R.load_chexbert("cuda:0")
        for k in need:
            f = R.impression if k == "chexbert_imp" else R.findings_impression
            codes = R.chexbert_label(rep.report_text.map(f).tolist(), tok, cb, "cuda:0", bs=128)
            df = pd.DataFrame(codes, columns=R.DISEASE_LABELS); df.insert(0, "study_id", rep.study_id.to_numpy())
            store.put_df(df, R.rp(f"{k}.parquet")); print(k, "saved", df.shape)
        del cb; torch.cuda.empty_cache()
    else: print("CheXbert full agei ache")

else:
    print("account B: ei cell skip (account A kore)")
