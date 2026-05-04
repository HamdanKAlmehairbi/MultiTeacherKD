import math

import torch
import torch.nn.functional as F

from src.evaluation.calibration import linear_cka  # noqa: F401  (re-exported)


def batch_normalized_entropy(logits, num_classes, tau_ctrl=1.0):
    """Mean per-sample entropy normalized to [0, 1] by log(C). Uses tau_ctrl (raw=1.0)."""
    probs = F.softmax(logits / tau_ctrl, dim=-1)
    ent = -(probs * (probs.clamp_min(1e-12)).log()).sum(dim=-1)
    return float(ent.mean().item() / math.log(num_classes))


def ema(old, new, beta=0.9):
    if old == 0.0:
        return float(new)
    return float(beta * old + (1.0 - beta) * new)


def relative_ce_progress(ema_prev, ema_now):
    return float((ema_prev - ema_now) / max(ema_prev, 1e-8))
