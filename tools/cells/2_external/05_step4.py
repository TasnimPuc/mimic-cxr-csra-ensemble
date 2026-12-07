# ---- access test: VinDr index (SHA256SUMS + 4 csv) + 1 DICOM wget diye ----
import importlib, ext_core as E; importlib.reload(E)
store = E.Store()
dic, csv = E.vindr_index(store, PHYS_USER, PHYS_PASS)
print(dic.split.value_counts().to_dict(), "| path udahoron:", dic.path.iloc[0])
for k, v in csv.items(): print(f"{k}: {v.shape} | columns {list(v.columns)[:8]}{' ...' if v.shape[1] > 8 else ''}")
# wget (PhysioNet-er dewa command-er moto) -- ek-ta file
t = f"{E.TMP}/wget_test.dicom"; os.makedirs(E.TMP, exist_ok=True)
E.wget_file(f"{E.VINDR_BASE}/{dic.path.iloc[0]}", t, PHYS_USER, PHYS_PASS)
jpg, meta = E.dicom_to_jpg(open(t, "rb").read()); print("wget OK:", os.path.getsize(t) // 1024, "KB ->", meta); os.remove(t)
# terminal-e pura dataset namate chaile (ekhane lage na, disk 192 GB):
#   wget -r -N -c -np --user <PHYSIONET_USER> --ask-password https://physionet.org/files/vindr-cxr/1.0.0/
LOCAL_VINDR = E.find_kaggle_vindr(dic[dic.split == "train"].image_id)
print("VinDr source:", LOCAL_VINDR or "PhysioNet stream")
if not LOCAL_VINDR: SPEED = E.speed_test(dic, PHYS_USER, PHYS_PASS, n=8)
# GCS-e ki ache (diagnose)
for p in ["vindr/raw", "vindr/locks", "vindr/shards", "vindr/" + E.LOCKS, "vindr/" + E.VSHARDS, "node21/shards", "node21/raw"]:
    print(f"  ext512/{p}: {len(store.list(E.gp(p) + '/'))} file")
