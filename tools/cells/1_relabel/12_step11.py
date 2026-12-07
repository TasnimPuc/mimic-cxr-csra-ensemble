# ---- LLM pura MIMIC (LLM-jeta class only). account A ar B dui jaygay ei cell; 2 GPU = 2 worker ----
import time, json
ch = store.read_json(R.rp("choice.json"))
while ch is None and ACCOUNT != "A": print("gate-er opekkha (account A)..."); time.sleep(300); ch = store.read_json(R.rp("choice.json"))
LLM_CLASSES = sorted({d for d, v in ch["choice"].items() if v == "llm_full" and d != "No Finding"})
if LLM_CLASSES:
    if ACCOUNT == "A": todo = R.llm_todo(store, rep, LLM_CLASSES)
    else:
        while not store.exists(R.rp("llm", "todo.parquet")): print("todo-r opekkha..."); time.sleep(120)
        todo = store.get_df(R.rp("llm", "todo.parquet"))
    rr = store.read_json(R.rp("gate", "llm_rate.json")) or {}
    if rr: print(f"ETA (13-class gate rate theke, {len(LLM_CLASSES)} class-e druto hobe): ~{len(todo)/(rr['rate']*2)/3600:.1f} h / account (2 GPU)")
    os.makedirs(f"{R.WORK}/logs", exist_ok=True); PROCS = {}
    for g in range(torch.cuda.device_count()):
        wid = f"{ACCOUNT}-gpu{g}"; env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED="1")
        PROCS[wid] = subprocess.Popen([sys.executable, "rl_llm_worker.py", wid, str(g + (2 if ACCOUNT != "A" else 0))], env=env,
                                      stdout=open(f"{R.WORK}/logs/{wid}.log", "a"), stderr=subprocess.STDOUT)
    while any(p.poll() is None for p in PROCS.values()):
        time.sleep(600)
        for w in PROCS: print(f"--- {w}:", "".join(open(f"{R.WORK}/logs/{w}.log").readlines()[-2:]))
        R.llm_status(store)
    print({k: p.returncode for k, p in PROCS.items()}); R.llm_status(store)
else: print("LLM full lagbe na")
