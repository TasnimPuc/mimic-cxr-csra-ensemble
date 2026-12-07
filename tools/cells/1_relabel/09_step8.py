if ACCOUNT == "A":
    # ---- GATE 2: LLM on 687 (13 class, findings+impression) ----
    gpath = R.rp("gate", "llm.parquet"); GLM = None if FORCE_GATE else store.get_df(gpath)
    if GLM is None:
        import time; t0 = time.time()
        tok, llm = R.load_llm(0)
        codes, bad = R.llm_label(G_FULL, R.DIS13, tok, llm, bs=LLM_BS)
        GLM = pd.DataFrame(codes, columns=R.DIS13); GLM.insert(0, "study_id", RAD.index.to_numpy()); store.put_df(GLM, gpath)
        RATE = len(G_FULL) / (time.time() - t0); store.write_json(R.rp("gate", "llm_rate.json"), dict(rate=RATE, parse_fail=int(bad)))
        print(f"LLM gate: {RATE:.2f} report/s (13 class, 1 GPU) | parse-fail {bad}")
        del llm; torch.cuda.empty_cache()
    print("LLM gate done:", GLM.shape)

else:
    print("account B: ei cell skip (account A kore)")
