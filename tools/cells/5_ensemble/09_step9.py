# ===== 2b) DATA: kon dataset-e kon class-e koita image (train / selection / test / gold / external) =====
import importlib, sys; sys.path.insert(0, WORK_DIR); os.chdir(WORK_DIR)
import ft_core as FC; importlib.reload(FC)
FSTORE = FC.Store(); FC.build_split(FSTORE, allow_build=False); V2 = FC.build_v2(FSTORE)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
COUNTS = FC.data_counts(V2)
T5 = ["Enlarged Cardiomediastinum", "Fracture", "Lung Lesion", "Pleural Other", "Consolidation"]
print("\nensemble eval set (image):", {sp: len(S[sp]["y"]) for sp in S})
