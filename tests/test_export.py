import json
import zipfile

import numpy as np
import pandas as pd
import pytest

import export_core as X


@pytest.fixture
def store(tmp_path):
    root = tmp_path / "store"

    def put(name, data=b"x"):
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data if isinstance(data, bytes) else data.encode())

    rng = np.random.default_rng(1)
    for k, pre in X.MEMBER_PREFIX.items():
        put(f"{pre}/results/summary.csv", pd.DataFrame({"cls": X.DISEASES, "AP": rng.random(14), "n_pos": range(14)}).to_csv(index=False))
        put(f"{pre}/history.csv", pd.DataFrame({"epoch": [0.5, 1.0], "sel_map": [0.3, 0.4], "val_map": [0.3, 0.41],
                                                 "sel_auc": [0.8, 0.82], "val_auc": [0.8, 0.83]}).to_csv(index=False))
        put(f"{pre}/DONE.json", json.dumps(dict(best_sel_map=0.4, epochs_run=1.0, cap=100, cycles=1, minutes=90)))
        put(f"{pre}/infer_best.npz"); put(f"{pre}/best.pt")
    y = rng.integers(0, 2, size=(300, 14)).astype(float); y[:5, 3] = -1
    p = np.clip(0.6 * y + 0.4 * rng.random(y.shape), 0, 1)
    buf = root / X.ENS_PREDS; buf.parent.mkdir(parents=True, exist_ok=True)
    np.savez(buf, test_y_raw=y, ens_TTA_test_prob=p, ens_noTTA_test_prob=p * 0.9, ens_TTA_t_star=np.full(14, 0.5),
             disease_labels=np.array(X.DISEASES))
    put(f"{X.ENS_PREFIX}/ensemble_ft2_counts_test.csv", pd.DataFrame({"cls": ["A", "B"], "test": [3, 250], "epoch": [5, 5]}).to_csv(index=False))
    put("relabel_v1/choice.json", json.dumps({"choice": {"Fracture": "chexbert_imp"}}))
    put("relabel_v1/labels_study.parquet")
    return root


def _names(z):
    with zipfile.ZipFile(z) as f:
        return f.namelist()


def test_package_all_public_is_aggregate_only(store, tmp_path):
    res = X.package("all", out_dir=str(tmp_path / "out"), reader=X.Reader(str(store), overlay=str(tmp_path / "none")),
                    log=lambda *a: None)
    pub = _names(res["public_zip"])
    assert "results/REPORT.md" in pub and "results/figures/roc.png" in pub and "results/figures/training.png" in pub
    assert not [n for n in pub if n.endswith((".npz", ".parquet", ".pt", ".jpg", ".tar"))]
    priv = _names(res["private_zip"])
    assert any(n.endswith("ensemble_ft2_preds.npz") for n in priv) and any(n.endswith(".parquet") for n in priv)
    assert not any(n.endswith(".pt") for n in priv)                      # weights only on request
    with zipfile.ZipFile(res["public_zip"]) as f:
        counts = pd.read_csv(f.open(f"results/tables/{X.ENS_PREFIX}/ensemble_ft2_counts_test.csv"))
        report = f.read("results/REPORT.md").decode()
    assert counts.test.tolist() == ["<10", "250"] and counts.epoch.tolist() == [5, 5]
    assert "mAP" in report and "Fracture" in report
    assert "ablation_v4/results/*.csv" in res["missing"]


def test_weights_and_overlay(store, tmp_path):
    ov = tmp_path / "mirror" / X.MEMBER_PREFIX["effb4"] / "DONE.json"
    ov.parent.mkdir(parents=True)
    ov.write_text(json.dumps(dict(best_sel_map=0.5, epochs_run=2.0, cap=100, cycles=1, minutes=60)))
    res = X.package("effb4", include_weights=True, out_dir=str(tmp_path / "o"),
                    reader=X.Reader(str(store), overlay=str(tmp_path / "mirror")), log=lambda *a: None)
    assert any(n.endswith("best.pt") for n in _names(res["private_zip"]))
    with zipfile.ZipFile(res["public_zip"]) as f:
        assert "0.5000" in f.read("results/REPORT.md").decode()           # session copy wins over the bucket copy


def test_suppress_small_keeps_metrics():
    df = pd.DataFrame({"n": [3, 12, 0], "AUC": [0.9, 0.8, 0.7], "flag": [0, 1, 1], "epoch": [1, 2, 3]})
    out = X.suppress_small(df)
    assert out.n.tolist() == ["<10", 12, 0] and out.AUC.tolist() == [0.9, 0.8, 0.7]
    assert out.flag.tolist() == [0, 1, 1] and out.epoch.tolist() == [1, 2, 3]
