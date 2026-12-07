# ---- launch: GPU proti 1 worker (background). 10 min por por status ----
import time
os.makedirs(f"{C.WORK}/logs", exist_ok=True)
if "PROCS" not in globals() or all(p.poll() is not None for p in PROCS.values()):
    PROCS = {}
    for g in range(torch.cuda.device_count()):
        wid = f"{ACCOUNT}-gpu{g}"; env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED="1")
        PROCS[wid] = subprocess.Popen([sys.executable, "abl4_worker.py", wid], cwd="/kaggle/working", env=env,
                                      stdout=open(f"{C.WORK}/logs/{wid}.log", "a"), stderr=subprocess.STDOUT)
        print("started", wid); time.sleep(30)
def _tail(w, n=4):
    try: return "".join(open(f"{C.WORK}/logs/{w}.log").readlines()[-n:])
    except FileNotFoundError: return ""
t0 = time.time()
while any(p.poll() is None for p in PROCS.values()):
    time.sleep(600); print(f"\n======== {(time.time()-t0)/3600:.1f} h ========")
    for w in PROCS: print(f"--- {w} ({'running' if PROCS[w].poll() is None else 'exit'})\n{_tail(w)}")
    print(C.job_status(store).to_string(index=False))
print("workers exit:", {k: p.returncode for k, p in PROCS.items()}); print(C.job_status(store).to_string(index=False))
