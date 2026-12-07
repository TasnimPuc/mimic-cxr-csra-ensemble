# ---- TRAINING (torchrun, 2 GPU DDP). 10 min por por progress. Shesh / session kete gele abar Run All -> resume ----
import time, re
def _tail(path, n=12):
    try: L = [l for l in open(path).read().splitlines() if re.match(r"^\d\d:\d\d:\d\d ", l) or "Error" in l or "Traceback" in l]
    except FileNotFoundError: return ""
    return "\n".join(L[-n:])
LOG = f"{C.WORK}/train_{MODEL}.log"
if store.exists(f"{C.CKPT}/DONE.json"):
    print("training DONE (age-r session-e)")
else:
    env = dict(os.environ, PYTHONUNBUFFERED="1", FT_MODEL=MODEL, OMP_NUM_THREADS="2")
    P = subprocess.Popen([sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={max(torch.cuda.device_count(), 1)}", "ft_train.py"],
                         cwd="/kaggle/working", env=env, stdout=open(LOG, "a"), stderr=subprocess.STDOUT)
    t0, last = time.time(), 0
    while P.poll() is None:
        time.sleep(60)
        if time.time() - last > 600: print(f"\n==== {(time.time()-t0)/3600:.1f} h ====\n{_tail(LOG)}", flush=True); last = time.time()
    print(f"\nexit {P.returncode}\n{_tail(LOG, 30)}")
    assert store.exists(f"{C.CKPT}/DONE.json"), "training shesh hoyni (error upore dekho) -- abar Run All dile resume hobe"
