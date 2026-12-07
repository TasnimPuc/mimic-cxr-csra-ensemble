# ===== 3) Final ensemble (val-e selected variant) -- model notebook-er moto full output: without-TTA ensemble + with-TTA ensemble =====
FINAL = {}
for st in ("noTTA", "TTA"):
    V, tab, pick = SEARCH[st]; W, mode, _ = V[pick]
    Lv = mix([S["val"]["L"][st][n] for n in NAMES], W, mode); Lt = mix([S["test"]["L"][st][n] for n in NAMES], W, mode)
    FINAL[st] = dict(variant=pick, W=W, mode=mode, Lv=Lv, Lt=Lt, **eval_logits(Lv, Lt))
ENS_LAB = {st: f"ENSEMBLE {st} [{FINAL[st]['variant']}]" for st in FINAL}

for st in ("noTTA", "TTA"):
    f = FINAL[st]
    masked_report(S["test"]["y"], f["pt"], THRESHOLD, f"{ENS_LAB[st]} | image-level | val-calibrated F1@0.5")
    masked_report(S["test"]["ys"], f["ps"], THRESHOLD, f"{ENS_LAB[st]} | study-level")

# ---- summary: sob model + ensemble ek table-e ----
rows = []
for n in NAMES:
    for st in ("noTTA", "TTA"):
        rows.append(dict(name=f"{n} {st}", **{k: v for k, v in MEMBER_TABLE[(MEMBER_TABLE.model == n) & (MEMBER_TABLE.set == st)].iloc[0].items() if k not in ("model", "set")}))
for st in ("noTTA", "TTA"):
    f = FINAL[st]; ri, rs = f["r_img"], f["r_std"]
    rows.append(dict(name=ENS_LAB[st], val_mAP=f["val_map"], val_AUC=f["val_auc"], img_mAP=ri.ap.mean(), img_AUC=ri.auc.mean(), img_F1=ri.f1.mean(),
                     std_mAP=rs.ap.mean(), std_AUC=rs.auc.mean(), std_F1=rs.f1.mean()))
SUMMARY = pd.DataFrame(rows)
print("\n===== SUMMARY: shob model vs ensemble (test) =====")
print(SUMMARY.round(4).to_string(index=False))
for st in ("noTTA", "TTA"):
    b = BEST_SINGLE[st]; e = SUMMARY[SUMMARY.name == ENS_LAB[st]].iloc[0]; s = SUMMARY[SUMMARY.name == f"{b} {st}"].iloc[0]
    print(f"  {st}: ensemble - best single ({b}) : img mAP {e.img_mAP - s.img_mAP:+.4f}  img AUC {e.img_AUC - s.img_AUC:+.4f} | study mAP {e.std_mAP - s.std_mAP:+.4f}  study AUC {e.std_AUC - s.std_AUC:+.4f}")
e0, e1 = SUMMARY[SUMMARY.name == ENS_LAB["noTTA"]].iloc[0], SUMMARY[SUMMARY.name == ENS_LAB["TTA"]].iloc[0]
print(f"  TTA ensemble - noTTA ensemble: img mAP {e1.img_mAP - e0.img_mAP:+.4f} AUC {e1.img_AUC - e0.img_AUC:+.4f} | study mAP {e1.std_mAP - e0.std_mAP:+.4f} AUC {e1.std_AUC - e0.std_AUC:+.4f}")

# ---- per-class AUC/AP: best single vs ensemble (dui set) ----
cmp = pd.DataFrame({"disease": LABELS, "support": R[(NAMES[0], "TTA")]["r_img"].support.to_numpy()})
for st in ("noTTA", "TTA"):
    b = BEST_SINGLE[st]
    cmp[f"AP_{st}_single"] = R[(b, st)]["r_img"].ap.to_numpy(); cmp[f"AP_{st}_ens"] = FINAL[st]["r_img"].ap.to_numpy()
    cmp[f"AUC_{st}_single"] = R[(b, st)]["r_img"].auc.to_numpy(); cmp[f"AUC_{st}_ens"] = FINAL[st]["r_img"].auc.to_numpy()
print("\n===== per-class (image-level): best single vs ensemble =====")
print(cmp.round(4).to_string(index=False))

# ---- ROC: ensemble no-TTA vs TTA (model notebook cell 18-er moto) ----
y_true = (S["test"]["y"] >= 0.5).astype(int); _valid = [c for c in range(C) if 0 < y_true[:, c].sum() < len(y_true)]
ncols = 5; nrows = int(np.ceil(len(_valid) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows)); axes = np.array(axes).reshape(-1)
for i, c in enumerate(_valid):
    ax = axes[i]; t = []
    for st, col in (("noTTA", "#7f8c8d"), ("TTA", "#c0392b")):
        p = FINAL[st]["pt"]; fpr, tpr, _ = roc_curve(y_true[:, c], p[:, c]); t.append(roc_auc_score(y_true[:, c], p[:, c]))
        ax.plot(fpr, tpr, color=col, lw=1.8, label=f"ens {st}")
    ax.plot([0, 1], [0, 1], color="gray", ls="--", lw=1); ax.set_title(f"{LABELS[c]}\nAUC {t[0]:.3f} -> {t[1]:.3f}", fontsize=9)
    if i == 0: ax.legend(fontsize=7, loc="lower right")
for j in range(len(_valid), len(axes)): axes[j].axis("off")
plt.tight_layout(); plt.show()
for st in ("noTTA", "TTA"):
    p = FINAL[st]["pt"]
    print(f"ens {st:6s} Micro-avg AUC: {roc_auc_score(y_true[:, _valid], p[:, _valid], average='micro'):.4f}   Macro-avg AUC: {roc_auc_score(y_true[:, _valid], p[:, _valid], average='macro'):.4f}")

# ---- confusion @0.5 (cell 19-er moto) ----
for st in ("noTTA", "TTA"):
    cms = multilabel_confusion_matrix(y_true[:, _valid], (FINAL[st]["pt"] >= THRESHOLD).astype(int)[:, _valid])
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3 * nrows)); axes = np.array(axes).reshape(-1)
    for i, c in enumerate(_valid):
        ax = axes[i]; ax.imshow(cms[i], cmap="Blues")
        for r_ in range(2):
            for c_ in range(2): ax.text(c_, r_, str(cms[i][r_, c_]), ha="center", va="center")
        ax.set_title(LABELS[c], fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    for j in range(len(_valid), len(axes)): axes[j].axis("off")
    fig.suptitle(f"Confusion @0.5 | {ENS_LAB[st]}", fontsize=12); plt.tight_layout(); plt.show()
