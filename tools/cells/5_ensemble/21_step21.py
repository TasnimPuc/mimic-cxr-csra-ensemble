# ===== 6c) Ensemble prediction example -- model notebook-er cell 15 demo-r moto: X-ray + prediction bar + GT milano =====
# Ensemble input-e shudhu disease logit ache (age/gender/severity/Grad-CAM nei) -> ekhane X-ray, ensemble top-N probability (GT sathe correct/wrong), ar model-wise table.
import matplotlib.patches as mpatches
from PIL import Image

EX_SPLIT   = "test"      # "test" (honest) ba "val"
EX_STATE   = "TTA"       # main panel-e kon ensemble: "TTA" ba "noTTA" (table-e dui-ta-i thake)
N_DEMO     = 6
TOP_N      = 8
EX_MIN_GT  = 2           # kom-pokkhe koyta GT finding (No Finding bade) thakle sample nibe
EX_SEED    = 42
EX_DIR     = f"{WORK_DIR}/ens_examples"; os.makedirs(EX_DIR, exist_ok=True)
IMG_CACHE  = f"{WORK_DIR}/ens_example_imgs"; os.makedirs(IMG_CACHE, exist_ok=True)
CACHE_RES  = 384

def get_xray(path):
    """cache bucket-er full_cache_384/<basename> theke ekta image nambe (local copy thakle ota)"""
    name = os.path.basename(str(path)); loc = os.path.join(IMG_CACHE, name)
    for _d in (f"{WORK_DIR}/full_cache_{CACHE_RES}",):     # model notebook-er cache ei session-e thakle sheta
        if os.path.exists(os.path.join(_d, name)): loc = os.path.join(_d, name)
    if not os.path.exists(loc):
        if not bucket_download(f"full_cache_{CACHE_RES}/{name}", loc): return None
    img = Image.open(loc).convert("RGB")
    return np.array(img if img.size == (CACHE_RES, CACHE_RES) else img.resize((CACHE_RES, CACHE_RES)))

def ens_probs(split, state):
    f = FINAL[state]; return f["pt"] if split == "test" else f["pv"]
def member_probs(split, n, state):
    r = R[(n, state)]; return r["pt"] if split == "test" else r["pv"]

def plot_ens_example(i, split, state=EX_STATE, top_n=TOP_N):
    s = S[split]; y = s["y"][i]; p = ens_probs(split, state)[i]
    view = "Lateral" if s["lat"][i] == 1.0 else "Frontal"
    gt = [LABELS[c] for c in range(C) if LABELS[c] != "No Finding" and y[c] == 1]
    unc = [LABELS[c] for c in range(C) if y[c] < 0]
    fig = plt.figure(figsize=(21, 7.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.05, 1.25], wspace=0.7)
    ax0, ax1, ax2 = (fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2]))
    fig.suptitle(f"{view}  |  GT: {', '.join(gt) if gt else 'No Finding'}" + (f"  |  uncertain: {', '.join(unc)}" if unc else ""),
                 fontsize=14, fontweight="bold", y=1.03)
    img = get_xray(s["path"][i])
    if img is not None: ax0.imshow(img)
    else: ax0.text(0.5, 0.5, "image cache-e nei", ha="center", va="center", transform=ax0.transAxes)
    ax0.set_title("X-ray", fontsize=11, fontweight="bold"); ax0.axis("off")

    top_idx = np.argsort(p)[::-1][:top_n][::-1]
    col = lambda c: "#2ecc71" if y[c] == 1 else ("#bdc3c7" if y[c] < 0 else "#e74c3c")
    ypos = np.arange(len(top_idx)); bars = ax1.barh(ypos, p[top_idx], color=[col(c) for c in top_idx], edgecolor="white", height=0.6)
    ax1.axvline(0.5, color="black", lw=1.2, ls="--", alpha=0.6)
    ax1.set_yticks(ypos); ax1.set_yticklabels([LABELS[c] for c in top_idx], fontsize=9)
    ax1.set_xlim(0, 1.08); ax1.set_xlabel("Probability (val-calibrated, 0.5 = decision line)", fontsize=9)
    ax1.set_title(f"Ensemble ({state}) Top-{top_n} Predictions", fontsize=11, fontweight="bold")
    for b, v in zip(bars, p[top_idx]): ax1.text(v + 0.02, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", fontsize=9)
    ax1.legend(handles=[mpatches.Patch(color="#2ecc71", label="Correct (GT=1)"), mpatches.Patch(color="#e74c3c", label="Wrong (GT=0)"),
                        mpatches.Patch(color="#bdc3c7", label="Uncertain (masked)")], loc="lower right", fontsize=8)

    # model-wise table: ensemble no-TTA/TTA + prottek model (TTA) -- same top class
    cols = [("Ens noTTA", ens_probs(split, "noTTA")[i]), ("Ens TTA", ens_probs(split, "TTA")[i])] + [(f"{n}\nTTA", member_probs(split, n, "TTA")[i]) for n in NAMES]
    M = np.stack([v[top_idx[::-1]] for _, v in cols], 1)
    ax2.imshow(M, cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")
    ax2.set_xticks(range(len(cols))); ax2.set_xticklabels([c for c, _ in cols], fontsize=8)
    ax2.set_yticks(range(len(top_idx))); ax2.set_yticklabels([LABELS[c] + (" *" if y[c] == 1 else "") for c in top_idx[::-1]], fontsize=9)
    for r in range(M.shape[0]):
        for k in range(M.shape[1]): ax2.text(k, r, f"{M[r, k]:.2f}", ha="center", va="center", fontsize=8, color="black" if M[r, k] < 0.7 else "white")
    ax2.set_title("Model-wise probability  (* = GT positive)", fontsize=11, fontweight="bold")
    plt.tight_layout(); return fig

_s = S[EX_SPLIT]; _y = _s["y"]
_nf = np.array([c for c in range(C) if LABELS[c] != "No Finding"])
_multi = np.where((_y[:, _nf] == 1).sum(1) >= EX_MIN_GT)[0]
_rng = np.random.RandomState(EX_SEED); _seen, EX_IDX = set(), []
for pos in _rng.permutation(_multi):
    pid = _s["patient"][pos]
    if pid in _seen: continue
    _seen.add(pid); EX_IDX.append(int(pos))
    if len(EX_IDX) >= N_DEMO: break
if not EX_IDX: EX_IDX = [int(q) for q in _multi[:N_DEMO]] or list(range(min(N_DEMO, len(_y))))

for k, i in enumerate(EX_IDX):
    print(f"Sample {k} (patient {_s['patient'][i]}): {os.path.basename(str(_s['path'][i]))}")
    fig = plot_ens_example(i, EX_SPLIT)
    plt.savefig(f"{EX_DIR}/ensemble_prediction_sample_{k}.png", dpi=120, bbox_inches="tight")
    plt.show(); plt.close(fig)
print(f"saved: {EX_DIR}/ensemble_prediction_sample_*.png")
