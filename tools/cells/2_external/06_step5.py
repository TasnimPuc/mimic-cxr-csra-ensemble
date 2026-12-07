# ---- NODE21 (shudhu account A): Zenodo zip -> 512 shard + label/box ----
if DO_NODE21:
    E.node21_build(store, procs=2 * os.cpu_count())
else:
    print("account B: NODE21 skip")
