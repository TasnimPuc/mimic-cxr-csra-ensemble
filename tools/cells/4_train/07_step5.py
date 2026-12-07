import importlib, ft_core as C; importlib.reload(C)
store = C.Store()
df = C.build_split(store, allow_build=False); C.split_summary(df)           # MIMIC split + gold parquet
V2 = C.build_v2(store)                                                      # notun label + VinDr/NODE21 table (fulltrain_v2/)
COUNTS = C.data_counts(V2)                                                  # kon dataset-e kon class-e koita image
C.ensure_cache512(store); C.ensure_ext512(store)                            # MIMIC ~18 GB + external ~1 GB -> /tmp/cache_512
timm.create_model(C.A["timm"], pretrained=C.PRETRAINED)
print(f"\nMODEL={C.MODEL} | {C.A} | RES={C.RES} | EXT_FRAC={C.EXT_FRAC} BOX={C.BOX_LAMBDA} ECM_AORTA={C.ECM_AORTA} | CKPT=gs://.../{C.CKPT} | DONE={store.exists(f'{C.CKPT}/DONE.json')}")
