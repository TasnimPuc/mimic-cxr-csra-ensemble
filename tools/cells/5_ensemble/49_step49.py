# ===== 15) REFLACX INTER-READER agreement: radiologist-ra nijera koto ekmot (training lage na) =====
# ek-i image >= 2 reading -> pairwise κ (symmetric) + Krippendorff α (nominal), image-bootstrap CI. Eta-o kom hole class-er songgai osposhto.
try:
    from kaggle_secrets import UserSecretsClient as _U; _pu, _pp = _U().get_secret("PHYSIONET_USER"), _U().get_secret("PHYSIONET_PASS")
except Exception: _pu = _pp = None
_files = FC.fetch_physionet(FSTORE, _pu, _pp)                       # GCS derived/reflacx/ cache (credential lagbe na thakle)
_, RD = FC.parse_reflacx(_files["reflacx"])
nread = RD.groupby("dicom_id").size(); RDm = RD[RD.dicom_id.isin(nread[nread >= 2].index)].copy()
print(f"REFLACX reading {len(RD):,} | image {RD.dicom_id.nunique():,} | >= 2 reading-wala image {RDm.dicom_id.nunique():,} (phase: {RDm.groupby('phase').dicom_id.nunique().to_dict()})")
def _alpha(units):
    o01 = n = n1 = 0.0
    for x in units:
        m = len(x)
        if m < 2: continue
        k1 = x.sum(); k0 = m - k1; o01 += k1 * k0 / (m - 1); n += m; n1 += k1
    n0 = n - n1
    return np.nan if n0 == 0 or n1 == 0 else 1 - (n - 1) * o01 / (n0 * n1)
def _pairs(units):
    a, b = [], []
    for x in units:
        for i in range(len(x)):
            for j in range(i + 1, len(x)): a += [x[i], x[j]]; b += [x[j], x[i]]
    return np.array(a), np.array(b)
CLS_IRR = list(dict.fromkeys([d for d in LOW if d in FC.REFLACX_CLASSES] + [d for d in FC.REFLACX_CLASSES if d != "Pleural (any)"]))
rng = np.random.default_rng(0); rows = []
for cls in CLS_IRR:
    for k in (4, 3):
        units = [ (g[cls].dropna().to_numpy() >= k).astype(int) for _, g in RDm.groupby("dicom_id") ]
        units = [u for u in units if len(u) >= 2]
        if not units: rows.append(dict(cls=cls, cert=k, images=0)); continue
        A_, B2 = _pairs(units); al = _alpha(units)
        bs = [_alpha([units[i] for i in rng.integers(0, len(units), len(units))]) for _ in range(500)]
        n11 = ((A_ == 1) & (B2 == 1)).sum() / 2; n10 = ((A_ == 1) & (B2 == 0)).sum() / 2
        rows.append(dict(cls=cls, low="*" if cls in LOW else "", cert=k, images=len(units), readings=int(sum(len(u) for u in units)),
                         pos_readings=int(sum(u.sum() for u in units)), pairwise_kappa=_kappa(A_, B2), alpha=al,
                         alpha_CI=f"[{np.nanpercentile(bs, 2.5):.3f},{np.nanpercentile(bs, 97.5):.3f}]", pos_agreement=2 * n11 / max(2 * n11 + 2 * n10, 1)))
IRR = pd.DataFrame(rows)
print("===== inter-reader agreement (REFLACX, same image) ====="); print(IRR.round(3).to_string(index=False))
if "LIMIT_RFX" in globals():
    cmp_ = IRR[IRR.cert == CERT][["cls", "alpha", "pairwise_kappa", "images"]].merge(
        LIMIT_RFX[LIMIT_RFX.view == "ALL"][["cls", "κ new-report vs gold", "κ old-report vs gold", "AUC gold [CI]"]], on="cls", how="inner")
    print("\n===== paper table: radiologist-radiologist (image) vs report label-image gold vs model AUC ====="); print(cmp_.round(3).to_string(index=False))
    GOLD["irr_vs_label"] = cmp_
print("\npora: radiologist-der nijeder α-o kom hole (jemon < 0.4) class-ta X-ray-e osposhto (songga / dekha kothin) -> label noise + task difficulty. "
      "α boro kintu report-vs-image κ kom hole somossa report label-e.")
GOLD["reflacx_inter_reader"] = IRR
for k in ("reflacx_inter_reader", "irr_vs_label"):
    if k in GOLD: fn = f"ensemble_ft2_{k}.csv"; GOLD[k].to_csv(f"{WORK_DIR}/{fn}", index=False); bucket_upload(f"{WORK_DIR}/{fn}", f"checkpoints/ensemble_ft2/{fn}")
