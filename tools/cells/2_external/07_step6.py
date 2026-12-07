# ---- VinDr: shard claim -> stream download -> 512 -> GCS (dui account parallel) ----
# proti 60 s progress log (img/s, MB/s, fail) ashbe
miss = E.vindr_worker(store, PHYS_USER, PHYS_PASS, ACCOUNT, threads=(2 * os.cpu_count() if LOCAL_VINDR else 16), local=LOCAL_VINDR)
print("baki shard:", miss)
