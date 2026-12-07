# ===== 5) Significance: patient-level paired bootstrap (test, image-level) =====
def show(label, d): print(f"{label:55s} dmAP {d['mAP'][0]:+.4f} [{d['mAP'][1]:+.4f},{d['mAP'][2]:+.4f}] P>0={d['mAP'][3]:.2f} | dAUC {d['AUC'][0]:+.4f} [{d['AUC'][1]:+.4f},{d['AUC'][2]:+.4f}] P>0={d['AUC'][3]:.2f}")
y_, pat_ = S["test"]["y"], S["test"]["patient"]
print(f"===== paired bootstrap (patient-level, B={BOOT_B}); CI zero-ke na chhunle significant =====")
for st in ("noTTA", "TTA"):
    b = BEST_SINGLE[st]
    show(f"ensemble {st} - best single ({b}) {st}", boot_delta(y_, R[(b, st)]["pt"], FINAL[st]["pt"], pat_, BOOT_B))
for n in NAMES:
    show(f"{n}: TTA - noTTA", boot_delta(y_, R[(n, "noTTA")]["pt"], R[(n, "TTA")]["pt"], pat_, BOOT_B))
show("ensemble TTA - ensemble noTTA", boot_delta(y_, FINAL["noTTA"]["pt"], FINAL["TTA"]["pt"], pat_, BOOT_B))
show(f"ensemble TTA - best single noTTA ({BEST_SINGLE['noTTA']})", boot_delta(y_, R[(BEST_SINGLE['noTTA'], 'noTTA')]["pt"], FINAL["TTA"]["pt"], pat_, BOOT_B))
