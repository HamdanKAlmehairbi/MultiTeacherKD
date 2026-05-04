"""Regime-gated soft switching: CKA triggers flip the dominance ratio.

In GENERALIST mode: alpha_s stays as the gate computes (~0.2, generalist-dominant).
In SPECIALIST mode: alpha_s flips to (1 - alpha_s) (~0.8, specialist-dominant).
Both teachers always active — no teacher ever contributes zero gradient.
"""
import torch.nn.functional as F


def _kd_term(student_logits, teacher_logits, tau):
    return F.kl_div(
        F.log_softmax(student_logits / tau, dim=-1),
        F.softmax(teacher_logits / tau, dim=-1),
        reduction="batchmean",
    ) * (tau ** 2)


def flip_ratio_loss(student_logits, teacher_logit_g, teacher_logit_s, labels,
                    alpha_s, mode, lambda_kd, tau_kd):
    """Both teachers always active. Mode flips which one dominates.

    alpha_s: base specialist weight from SMCG gate (typically ~0.2).
    mode: "WARMUP" -> 50/50, "G" -> alpha_s as-is, "S" -> flip to (1 - alpha_s).
    Returns (total, ce, kd_g, kd_s).
    """
    ce = F.cross_entropy(student_logits, labels)
    kd_g = _kd_term(student_logits, teacher_logit_g, tau_kd)
    kd_s = _kd_term(student_logits, teacher_logit_s, tau_kd)

    if mode == "WARMUP":
        effective_alpha_s = 0.5
    elif mode == "G":
        effective_alpha_s = alpha_s      # generalist-dominant (~0.8 generalist, ~0.2 specialist)
    elif mode == "S":
        effective_alpha_s = 1.0 - alpha_s  # specialist-dominant (~0.8 specialist, ~0.2 generalist)
    else:
        raise ValueError(f"unknown mode: {mode}")

    total = ce + lambda_kd * ((1.0 - effective_alpha_s) * kd_g + effective_alpha_s * kd_s)
    return total, ce, kd_g, kd_s
