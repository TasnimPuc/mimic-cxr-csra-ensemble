# ===== Pair ensembles: prottek 2-model jora-r full output (image-level, equal logit mean, val-calibrated F1@0.5), no-TTA ar TTA =====
PAIRS = [("ConvNeXtV2", "EffNet-B4")]
SHOW_STUDY = False        # True dile study-level per-class report-o dekhabe

_rows = []
for _a, _b in PAIRS:
    if _a not in NAMES or _b not in NAMES: continue
    for _st in ("noTTA", "TTA"):
        _Lv = mix([S["val"]["L"][_st][_a], S["val"]["L"][_st][_b]], [0.5, 0.5]); _Lt = mix([S["test"]["L"][_st][_a], S["test"]["L"][_st][_b]], [0.5, 0.5])
        _e = eval_logits(_Lv, _Lt); _lab = f"ENSEMBLE {_st} [equal-logit: {_a}+{_b}]"
        masked_report(S["test"]["y"], _e["pt"], THRESHOLD, f"{_lab} | image-level | val-calibrated F1@0.5")
        if SHOW_STUDY: masked_report(S["test"]["ys"], _e["ps"], THRESHOLD, f"{_lab} | study-level")
        ri, rs = _e["r_img"], _e["r_std"]
        _rows.append(dict(ensemble=f"{_a}+{_b}", set=_st, img_P=ri.precision.mean(), img_R=ri.recall.mean(), img_F1=ri.f1.mean(), img_AUC=ri.auc.mean(), img_mAP=ri.ap.mean(),
                          study_AUC=rs.auc.mean(), study_mAP=rs.ap.mean()))
if "FINAL" in globals():      # reference: cell 6-er final (3-model) ensemble
    for _st in ("noTTA", "TTA"):
        ri, rs = FINAL[_st]["r_img"], FINAL[_st]["r_std"]
        _rows.append(dict(ensemble=f"all {len(NAMES)} [{FINAL[_st]['variant']}]", set=_st, img_P=ri.precision.mean(), img_R=ri.recall.mean(), img_F1=ri.f1.mean(),
                          img_AUC=ri.auc.mean(), img_mAP=ri.ap.mean(), study_AUC=rs.auc.mean(), study_mAP=rs.ap.mean()))
PAIR_TABLE = pd.DataFrame(_rows)
print("\n===== PAIR ENSEMBLES: macro summary (test) =====")
print(PAIR_TABLE.round(4).to_string(index=False))
