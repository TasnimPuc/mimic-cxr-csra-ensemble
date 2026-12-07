"""1 GPU = 1 worker. GCS queue theke job claim -> train -> porer-ta. usage: python abl4_worker.py A-gpu0"""
import sys, time, traceback
import abl4_core as C
me = sys.argv[1]; store = C.Store()
def log(*a): print(time.strftime("%H:%M:%S"), f"[{me}]", *a, flush=True)
fails = {}
while True:
    if all(C.finished(store, n) for n in C.JOBS): log("shob job shesh"); break
    picked = None
    for name, spec in C.JOBS.items():
        if fails.get(name, 0) >= 2: continue
        cl = C.try_claim(store, name, me)
        if cl: picked = (name, spec, cl); break
    if picked is None: log("claim korar moto job nei (baki gulo onno worker-e) -> exit"); break
    name, spec, cl = picked
    try:
        log(f"START {name}: {C.spec_desc(spec)}"); C.run_arm(store, cl, name, spec, log)
    except C.LostClaim as e: log(f"LOST {e}")
    except Exception:
        tb = traceback.format_exc(); log(f"ERROR {name}\n{tb}"); fails[name] = fails.get(name, 0) + 1
        if fails[name] >= 2: store.write_json(C.jpath(name, "FAILED.json"), dict(worker=me, traceback=tb[-4000:]))
        time.sleep(20)
