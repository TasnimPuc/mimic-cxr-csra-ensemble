"""Tests run on CPU with synthetic data only: no PhysioNet data, no bucket, no GPU."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
_tmp = tempfile.mkdtemp(prefix="cxr_test_")
os.environ.setdefault("FT_WORK", f"{_tmp}/work")
os.environ.setdefault("FT_TIMM", "resnet18")          # tiny backbone instead of EfficientNet-B4 / ConvNeXtV2-B
os.environ.setdefault("FT_PRETRAINED", "0")
os.environ.setdefault("CXR_MIRROR", f"{_tmp}/mirror")
