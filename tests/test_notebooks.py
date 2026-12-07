import ast
import re
import subprocess
import sys

import nbformat
import pytest

from conftest import ROOT

NB = ROOT / "notebooks" / "kaggle_run.ipynb"
STAGES = ["split", "relabel", "external", "ablation", "train", "ensemble", "export"]


def test_notebook_matches_src():
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "build_notebooks.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_notebook_clean_valid_and_staged():
    nb = nbformat.read(NB, as_version=4)
    seen, after_magic = [], False
    for c in nb.cells:
        if c.cell_type != "code":
            continue
        assert not c.get("outputs") and c.get("execution_count") is None, "outputs must be stripped"
        src = c.source
        if src.startswith(("%%writefile", "%%stage")):
            head, src = src.split("\n", 1)
            if head.startswith("%%stage"):
                seen.append(head.split()[1])
        elif after_magic:
            pytest.fail(f"code cell without %%stage after the stage magic: {src[:80]!r}")
        if "register_cell_magic" in src:
            after_magic = True
        ast.parse("\n".join(l for l in src.split("\n") if not l.lstrip().startswith(("!", "%"))))
    assert set(seen) == set(STAGES)
    order = [s for i, s in enumerate(seen) if i == 0 or seen[i - 1] != s]
    assert order == STAGES, f"stages must appear once, in pipeline order: {order}"


def test_stage_magic_runs_only_selected_stages():
    IPython = pytest.importorskip("IPython")
    from IPython.testing.globalipapp import start_ipython
    ip = start_ipython()
    nb = nbformat.read(NB, as_version=4)
    magic = next(c.source for c in nb.cells if "register_cell_magic" in c.source)
    ip.run_cell("STAGES = %r; RUN = ['export']; hits = []; STOP_ON_ERROR = True" % STAGES).raise_error()
    ip.run_cell(magic).raise_error()
    ip.run_cell("%%stage train\nhits.append('train')").raise_error()
    ip.run_cell("%%stage export\nhits.append('export')").raise_error()
    assert ip.user_ns["hits"] == ["export"]
    with pytest.raises(Exception):
        ip.run_cell("%%stage export\nraise ValueError('boom')").raise_error()
    ip.run_cell("STOP_ON_ERROR = False").raise_error()
    ip.run_cell("%%stage export\nraise ValueError('optional file missing')").raise_error()   # reported, Run All continues
    ip.run_cell("%%stage export\nhits.append('after')").raise_error()
    assert ip.user_ns["hits"] == ["export", "after"]
    ip.run_cell("RUN = ['ensemble', 'export']").raise_error()
    ip.run_cell("%%stage ensemble\nneed(['x'])").raise_error()            # need() undefined here -> fails like a missing input
    ip.run_cell("%%stage ensemble\nhits.append('ens')").raise_error()     # rest of the stage is skipped
    ip.run_cell("%%stage export\nhits.append('exp2')").raise_error()
    assert ip.user_ns["hits"] == ["export", "after", "exp2"]
    assert "stage" not in ip.user_ns          # the helper name does not leak into the notebook namespace


RUNS = sorted((ROOT / "notebooks" / "runs").glob("*.ipynb")) + sorted((ROOT / "notebooks").glob("*_executed.ipynb"))


@pytest.mark.parametrize("path", RUNS, ids=[p.name for p in RUNS])
def test_published_runs_have_no_images_or_identifiers(path):
    sys.path.insert(0, str(ROOT / "tools"))
    from sanitize_runs import check
    assert check(nbformat.read(path, as_version=4)) == []
