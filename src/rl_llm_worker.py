"""1 GPU = 1 LLM worker. usage: CUDA_VISIBLE_DEVICES=g python rl_llm_worker.py A-gpu0 <parity>"""
import sys, time
import rl_core as R
from ext_core import Store
me, parity = sys.argv[1], int(sys.argv[2])
log = lambda *a: print(time.strftime("%H:%M:%S"), f"[{me}]", *a, flush=True)
R.llm_worker(Store(), me, device_index=0, parity=parity, log=log)
log("done")
