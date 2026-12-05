"""BCE + top-push ranking loss for the Nebula project.

    loss = BCE(logits, y) + lam * mean_i max(0, m - (s_i - s_neg_max))

s_i       : logit of malware sample i in the batch
s_neg_max : highest benign logit in the batch (the batch's estimate of the low-FPR threshold)
m         : margin, lam : weight. Both are chosen on a grouped validation split, never on the test set.

The ranking term is 0 when the batch has no benign or no malware sample.
Gradient flows to every malware logit inside the margin and to the single top benign logit
(max() passes the gradient only to its argmax).
"""
import torch
import torch.nn.functional as F
from torch import nn


def top_push_hinge(logits, y, margin=1.0):
    """mean over malware of max(0, margin - (s_pos - max s_neg)). logits, y: shape [B]."""
    pos, neg = logits[y > 0.5], logits[y <= 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        return logits.sum() * 0.0  # keeps the graph and device, value 0
    return F.relu(margin - (pos - neg.max())).mean()


class BCEWithTopPush(nn.Module):
    def __init__(self, lam=0.1, margin=1.0):
        super().__init__()
        self.lam, self.margin = lam, margin
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, y):
        logits, y = logits.reshape(-1), y.reshape(-1).to(logits.dtype)
        assert logits.shape == y.shape, f"logits {tuple(logits.shape)} vs y {tuple(y.shape)}"
        return self.bce(logits, y) + self.lam * top_push_hinge(logits, y, self.margin)
