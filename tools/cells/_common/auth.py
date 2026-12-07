# ---- Storage: the private bucket (Google Cloud SDK add-on) or LOCAL_STORE (your own files, no GCP) ----
# If the bucket cannot be read (e.g. "billing account ... closed") and datasets are attached, LOCAL_STORE is used automatically.
import json, shutil
from pathlib import Path
from kaggle_secrets import UserSecretsClient
MIRROR = os.environ.get("CXR_MIRROR", "/tmp/cxr_mirror")
bucket = None

if not LOCAL_STORE:
    try:
        import google.auth
        from google.auth.transport.requests import Request
        from google.cloud import storage
        adc = json.loads(UserSecretsClient().get_gcloud_credential())
        adc.setdefault("type", "authorized_user"); adc["quota_project_id"] = GCS_PROJECT
        adc_path = "/root/.config/gcloud/adc.json"; os.makedirs(os.path.dirname(adc_path), exist_ok=True)
        with open(adc_path, "w") as f: json.dump(adc, f)
        os.chmod(adc_path, 0o600)
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = adc_path; os.environ["GOOGLE_CLOUD_PROJECT"] = GCS_PROJECT
        creds, _ = google.auth.default(); creds.refresh(Request())
        _client = storage.Client(project=GCS_PROJECT)
        _probe = next(iter(_client.list_blobs(BUCKET, max_results=1)), None)
        if _probe is not None: _probe.download_as_bytes(start=0, end=0)         # listing can work while downloads are refused
        bucket = _client.bucket(BUCKET)
    except Exception as e:
        print(f"bucket gs://{BUCKET} cannot be used: {type(e).__name__}: {str(e)[:200]}")
        has_input = Path("/kaggle/input").is_dir() and any(Path("/kaggle/input").iterdir())
        assert has_input, ("attach your downloaded checkpoint / result files as a PRIVATE Kaggle dataset (Add Input) "
                           "and Run All again (LOCAL_STORE is then used automatically)")
        LOCAL_STORE = "auto"; print("-> using LOCAL_STORE = 'auto' (attached datasets)")

if LOCAL_STORE:
    import local_store as LS
    from IPython.display import display
    if LOCAL_STORE == "auto": LOCAL_STORE = "/kaggle/input"          # every attached dataset
    STORE_DIR = "/tmp/cxr_store"                                     # bucket layout as symlinks (no copies)
    MAP = LS.build_store(LOCAL_STORE, STORE_DIR)
    for k in ("FT_LOCAL_STORE", "EXT_LOCAL_STORE", "ABL_LOCAL_STORE"): os.environ[k] = STORE_DIR
    print(f"LOCAL_STORE {LOCAL_STORE}: {(MAP.status == 'ok').sum()} files placed, {(MAP.status == 'not used').sum()} not used")
    display(MAP[MAP.status == "ok"].drop(columns="status").reset_index(drop=True))
    display(LS.checklist(STORE_DIR))
    def need(paths):
        miss = [p for p in paths if not os.path.exists(os.path.join(STORE_DIR, p))]
        assert not miss, f"missing in LOCAL_STORE ({LOCAL_STORE}): {miss}"
    def bucket_download(blob_path, local_path):
        src = os.path.join(STORE_DIR, blob_path)
        if not os.path.exists(src): return False
        os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True); shutil.copyfile(src, local_path); return True
    def bucket_upload(local_path, blob_path):
        for root in (STORE_DIR, MIRROR):
            dst = os.path.join(root, blob_path); os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.islink(dst): os.remove(dst)
            shutil.copyfile(local_path, dst)
else:
    def need(paths):
        """inputs a stage needs from the earlier stages"""
        miss = [p for p in paths if not bucket.blob(p).exists()]
        assert not miss, f"missing in gs://{BUCKET}: {miss} (run the earlier stage first)"
    def bucket_download(blob_path, local_path):
        blob = bucket.blob(blob_path)
        if blob.exists():
            blob.download_to_filename(local_path); return True
        return False
    def bucket_upload(local_path, blob_path):
        """local mirror first (goes into the results zip), then the bucket (best effort)"""
        dst = os.path.join(MIRROR, blob_path); os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copyfile(local_path, dst)
        try: bucket.blob(blob_path).upload_from_filename(local_path)
        except Exception as e: print(f"  bucket upload failed ({type(e).__name__}) -> kept for the results zip: {blob_path}")
    print(f"auth OK | gs://{BUCKET}")
cache_bucket = bucket

try:
    _s = UserSecretsClient(); PHYS_USER, PHYS_PASS = _s.get_secret("PHYSIONET_USER"), _s.get_secret("PHYSIONET_PASS")
except Exception:
    PHYS_USER = PHYS_PASS = None
if {"split", "external"} & set(RUN):
    assert PHYS_USER, "add the Kaggle secrets PHYSIONET_USER / PHYSIONET_PASS"
