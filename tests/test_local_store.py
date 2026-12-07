from pathlib import Path

import local_store as LS


def test_place_recognises_layouts():
    p = LS.place
    assert p("mydata/backup/checkpoints/effb4_512_ft2/DONE.json") == "checkpoints/effb4_512_ft2/DONE.json"   # bucket layout
    assert p("x/ens_inputs_convnextv2512v2.npz") == "checkpoints/convnextv2_512_ft2/ens_inputs_convnextv2512v2.npz"
    assert p("x/ens_inputs_effb4512.npz") == "checkpoints/effb4_512_csra_ft1/ens_inputs_effb4512.npz"
    assert p("eff-512/DONE.json") == "checkpoints/effb4_512_ft2/DONE.json"                                  # model from folder
    assert p("conv-512 ft2/results/vindr_test.csv") == "checkpoints/convnextv2_512_ft2/results/vindr_test.csv"
    assert p("conv-512ft1/best.pt") == "checkpoints/convnextv2_512_csra_ft1/best.pt"
    assert p("out/effb4512v2_summary.csv") == "checkpoints/effb4_512_ft2/results/summary.csv"            # Kaggle working copy
    assert p("out/history_convnextv2.csv") == "checkpoints/convnextv2_512_ft2/history.csv"
    assert p("ens/ensemble_ft2_preds.npz") == "checkpoints/ensemble_ft2/ensemble_ft2_preds.npz"
    assert p("a/split.parquet") == "fulltrain_v1/split/split.parquet"
    assert p("a/metadata_phase_2.csv") == "derived/reflacx/metadata_phase_2.csv"
    assert p("a/random.txt") is None and p("a/DONE.json") is None                                       # unknown model


def test_build_store_symlinks_and_checklist(tmp_path):
    src = tmp_path / "input"
    for rel in ("ds1/eff-512/DONE.json", "ds1/eff-512/ens_inputs_effb4512v2.npz", "ds2/copy/ens_inputs_effb4512v2.npz",
                "ds2/notes.txt"):
        f = src / rel; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(rel)
    m = LS.build_store(str(src), str(tmp_path / "store"))
    assert (m.status == "ok").sum() == 2 and m.status.str.startswith("duplicate").sum() == 1 and (m.status == "not used").sum() == 1
    t = tmp_path / "store" / "checkpoints/effb4_512_ft2/DONE.json"
    assert t.is_symlink() and t.read_text() == "ds1/eff-512/DONE.json"
    c = LS.checklist(str(tmp_path / "store")).set_index("file").found
    assert c["checkpoints/effb4_512_ft2/ens_inputs_effb4512v2.npz"] == "yes"
    assert c["checkpoints/convnextv2_512_ft2/ens_inputs_convnextv2512v2.npz"] == "MISSING"
    LS.build_store(str(src), str(tmp_path / "store"))                     # re-run in the same session is fine
    assert Path(t).is_symlink()
