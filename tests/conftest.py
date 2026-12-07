"""Tests run on CPU with synthetic data only: no PhysioNet data, no bucket, no GPU."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
_tmp = tempfile.mkdtemp(prefix="cxr_test_")
for _k in ("FT_WORK", "RL_WORK", "EXT_WORK", "ABL_WORK"):          # never /kaggle/working on CI
    os.environ.setdefault(_k, f"{_tmp}/{_k.lower()}")
os.environ.setdefault("EXT_TMP", f"{_tmp}/ext_tmp")
os.environ.setdefault("FT_TIMM", "resnet18")          # tiny backbone instead of EfficientNet-B4 / ConvNeXtV2-B
os.environ.setdefault("FT_PRETRAINED", "0")
os.environ.setdefault("CXR_MIRROR", f"{_tmp}/mirror")
