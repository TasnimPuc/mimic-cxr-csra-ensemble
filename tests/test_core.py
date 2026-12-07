import numpy as np
import torch

import ft_core as C


def test_csra_head_shapes_and_lateral_offset():
    head = C.CSRAHead(32, C.NCLS)
    fmap = torch.randn(2, 32, 4, 4)
    z0, s = head(fmap, torch.zeros(2), return_scores=True)
    z1 = head(fmap, torch.ones(2))
    assert z0.shape == (2, C.NCLS) and s.shape == (2, C.NCLS, 16)
    assert torch.allclose(z1 - z0, head.lat.weight.view(1, -1).expand(2, -1), atol=1e-5)


def test_net_forward_all_heads():
    net = C.Net(pretrained=False).eval()
    with torch.no_grad():
        z, sev, age, sex, s = net(torch.randn(2, 3, 64, 64), torch.tensor([0.0, 1.0]), scores=True)
    assert z.shape == (2, C.NCLS) and sev.shape == (2, 7, 3) and age.shape == (2,) and sex.shape == (2,)
    assert s.shape[:2] == (2, C.NCLS)


def test_box_loss_prefers_attention_inside_box():
    lesion = C.DISEASE_LABELS.index("Lung Lesion")
    boxes = torch.full((1, C.MAX_BOX, 5), -1.0)
    boxes[0, 0] = torch.tensor([lesion, 0.0, 0.0, 255.0, 255.0])          # top-left quarter of the 512 image
    theta = torch.tensor([[[1.0, 0, 0], [0, 1.0, 0]]])
    inside = torch.zeros(1, C.NCLS, 4, 4); inside[0, lesion, :2, :2] = 5.0
    outside = torch.zeros(1, C.NCLS, 4, 4); outside[0, lesion, 2:, 2:] = 5.0
    l_in = C.box_loss(inside.flatten(2), boxes, theta)
    l_out = C.box_loss(outside.flatten(2), boxes, theta)
    assert l_in is not None and float(l_in) < float(l_out)
    assert C.box_loss(inside.flatten(2), torch.full((1, C.MAX_BOX, 5), -1.0), theta) is None


def test_thresholds_and_masked_metrics():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=(400, C.NCLS)).astype(float)
    y[:20, 0] = -1                                                         # uncertain labels are masked
    p = np.clip(0.7 * y + 0.3 * rng.random(y.shape), 0, 1)
    m, auc = C.masked_map_auc(y, p)
    assert m > 0.9 and auc > 0.9
    t = C.calibrate(y, p)
    assert t.shape == (C.NCLS,) and np.all((t > 0) & (t < 1))


def test_other_cores_import():
    import abl4_core, ext_core, rl_core  # noqa: F401
    assert ext_core.DISEASE_LABELS == C.DISEASE_LABELS
