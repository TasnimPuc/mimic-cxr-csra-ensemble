# ---- FINALIZE (shob shard shesh hole; je kono account) ----
import pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
if not E.vindr_status(store) and store.exists(E.gp("node21", "labels.parquet")):
    if not store.exists(E.gp("vindr", "labels.parquet")): E.vindr_finalize(store)
    lab, box = E.finalize_all(store)
    print("\n===== positive count (dataset x role; mask = loss-e ignore) =====")
    print(E.prevalence_table(lab).to_string(index=False))
    print("\nbox per class:\n", box.groupby(["dataset", "cls"]).size().to_string())
    print("\nVinDr image size (orig):", lab[lab.dataset == "vindr"][["W", "H"]].describe().round(0).to_string())
    from IPython.display import Image, display
    display(Image(E.preview_grid(store)))
else:
    print("ekhono baki (onno account cholche) -- pore ei cell abar chalao")
