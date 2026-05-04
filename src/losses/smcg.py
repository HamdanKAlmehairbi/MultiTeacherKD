import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SmcgGate(nn.Module):
    """Learned sigmoid over 4 signals → α_s in [0, 1].

    Inputs: (Δ_CKA_g, Δ_CKA_s, u_t, p_t).
    Bias init targets α_s ≈ 0.2 at startup.
    """

    def __init__(self, init_alpha=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )
        with torch.no_grad():
            self.net[-1].bias.fill_(math.log(init_alpha / (1.0 - init_alpha)))

    def forward(self, signals_vec):
        # signals_vec: (4,) on device
        return torch.sigmoid(self.net(signals_vec)).squeeze(-1)


def _kd_term(student_logits, teacher_logits, tau):
    return F.kl_div(
        F.log_softmax(student_logits / tau, dim=-1),
        F.softmax(teacher_logits / tau, dim=-1),
        reduction="batchmean",
    ) * (tau ** 2)


def smcg_loss(student_logits, teacher_logit_g, teacher_logit_s, labels, alpha_s,
              lambda_kd, tau_kd):
    ce = F.cross_entropy(student_logits, labels)
    kd_g = _kd_term(student_logits, teacher_logit_g, tau_kd)
    kd_s = _kd_term(student_logits, teacher_logit_s, tau_kd)
    weighted_kd = (1.0 - alpha_s) * kd_g + alpha_s * kd_s
    total = ce + lambda_kd * weighted_kd
    return total, ce, kd_g, kd_s
