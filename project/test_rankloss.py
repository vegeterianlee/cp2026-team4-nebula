"""Self-checks for rankloss.py. Run: python test_rankloss.py (CPU, a few seconds)."""
import torch

from rankloss import BCEWithTopPush, top_push_hinge


def test_hand_computed_value():
    # benign logits 0.5, 2.0 -> s_neg_max = 2.0; malware logits 3.5, 1.0; margin 1
    # malware 3.5: max(0, 1 - 1.5) = 0 ; malware 1.0: max(0, 1 - (-1.0)) = 2.0 ; mean = 1.0
    s = torch.tensor([0.5, 2.0, 3.5, 1.0]); y = torch.tensor([0., 0., 1., 1.])
    assert torch.isclose(top_push_hinge(s, y, 1.0), torch.tensor(1.0))


def test_single_class_batch_is_zero_and_keeps_graph():
    for y in (torch.ones(4), torch.zeros(4)):
        s = torch.randn(4, requires_grad=True)
        r = top_push_hinge(s, y)
        assert r.item() == 0.0
        r.backward()  # must not raise
        assert torch.all(s.grad == 0)


def test_shape_B1_vs_B():
    loss = BCEWithTopPush(lam=0.5)
    s = torch.randn(6, 1); y = torch.tensor([0, 1, 0, 1, 1, 0])  # int labels, [B] vs [B,1]
    a = loss(s, y); b = loss(s.reshape(-1), y.float())
    assert torch.isclose(a, b)


def test_gradient_targets():
    s = torch.tensor([0.5, 2.0, 3.5, 1.0], requires_grad=True); y = torch.tensor([0., 0., 1., 1.])
    top_push_hinge(s, y, 1.0).backward()
    g = s.grad.tolist()
    assert g[0] == 0.0          # benign that is not the max gets nothing
    assert g[1] > 0             # top benign is pushed down (positive grad -> decrease under SGD)
    assert g[2] == 0.0          # malware already past the margin
    assert g[3] < 0             # malware inside the margin is pushed up


def test_lam_zero_equals_bce():
    s = torch.randn(8); y = (torch.rand(8) > 0.5).float()
    assert torch.isclose(BCEWithTopPush(lam=0.0)(s, y), torch.nn.BCEWithLogitsLoss()(s, y))


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok", n)
