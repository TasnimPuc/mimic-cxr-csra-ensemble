# ---- INFERENCE (2 GPU): val, calib, test, REFLACX, PE, VinDr test x 4 TTA view (+ severity/age/gender) ----
if not store.exists(f"{C.CKPT}/infer_{WEIGHTS}.npz"):
    r = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={max(torch.cuda.device_count(), 1)}", "ft_infer.py", WEIGHTS],
                       cwd="/kaggle/working", env=dict(os.environ, PYTHONUNBUFFERED="1", FT_MODEL=MODEL), capture_output=True, text=True)
    print("\n".join(l for l in (r.stdout + r.stderr).splitlines() if re.match(r"^\d\d:\d\d", l) or "Error" in l)[-3000:])
S = C.load_infer(store, WEIGHTS)
print({s: len(S[s]["y"]) for s in C.EVAL_SETS})
