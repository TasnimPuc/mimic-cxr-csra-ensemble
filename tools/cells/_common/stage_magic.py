# ---- %%stage <name>: the cell runs only when <name> is in RUN; Run All skips the other stages ----
from IPython import get_ipython
from IPython.core.magic import register_cell_magic

BLOCKED = set()                                         # stages whose required inputs are missing

@register_cell_magic
def stage(line, cell):
    name = line.strip()
    assert name in STAGES, f"unknown stage {name!r}"
    if name not in RUN:
        print(f"[skipped: '{name}' is not in RUN]")
        return
    if name in BLOCKED:
        print(f"[skipped: required inputs of '{name}' are missing (see its first cell)]")
        return
    res = get_ipython().run_cell(cell)
    if not res.success:
        if STOP_ON_ERROR: res.raise_error()            # errors stop Run All as usual
        if cell.lstrip().startswith("need("):
            BLOCKED.add(name); print(f"[stage '{name}' skipped: required inputs missing; STOP_ON_ERROR = False -> Run All continues]")
        else:
            print("[this cell failed -> continuing, because STOP_ON_ERROR = False]")
del stage
