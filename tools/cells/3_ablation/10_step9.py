# ---- cleanup (shob arm shesh hole) ----
import shutil
if all(C.finished(store, n) for n in C.JOBS): shutil.rmtree(C.IMG_DIR, ignore_errors=True); print("image cache deleted")
