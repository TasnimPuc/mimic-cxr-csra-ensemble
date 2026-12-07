# ---- Setup: packages needed by the selected stages ----
import os, sys, subprocess, importlib.util
os.chdir("/kaggle/working"); sys.path.insert(0, "/kaggle/working")
pip = lambda *a: subprocess.run([sys.executable, "-m", "pip", "install", "-q", *a], check=False)
if importlib.util.find_spec("timm") is None: pip("timm")
if "relabel" in RUN: pip("-U", "bitsandbytes>=0.45", "accelerate")
if "external" in RUN: pip("pydicom>=2.4", "pylibjpeg", "pylibjpeg-libjpeg", "pylibjpeg-openjpeg", "python-gdcm", "SimpleITK")
import torch, timm
print("torch", torch.__version__, "| timm", timm.__version__, "| GPU:", torch.cuda.device_count(),
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
if {"relabel", "ablation", "train"} & set(RUN) and torch.cuda.device_count() == 0:
    print("WARNING: relabel / ablation / train need Accelerator = GPU T4 x2")
