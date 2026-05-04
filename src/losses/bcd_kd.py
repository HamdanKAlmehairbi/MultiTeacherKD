import torch.nn.functional as F


def _kd_term(student_logits, teacher_logits, tau):
    return F.kl_div(
        F.log_softmax(student_logits / tau, dim=-1),
        F.softmax(teacher_logits / tau, dim=-1),
        reduction="batchmean",
    ) * (tau ** 2)


def bcd_loss(student_logits, teacher_logit_g, teacher_logit_s, labels, mode,
             lambda_kd, tau_kd):
    """Hard-switched BCD loss.

    mode: "WARMUP" (joint 0.5/0.5), "G" (only T_g), "S" (only T_s).
    Returns (total, ce, kd_g, kd_s); exactly one of kd_g/kd_s is nonzero in G/S modes.
    """
    ce = F.cross_entropy(student_logits, labels)
    if mode == "WARMUP":
        kd_g = _kd_term(student_logits, teacher_logit_g, tau_kd)
        kd_s = _kd_term(student_logits, teacher_logit_s, tau_kd)
        total = ce + 0.5 * lambda_kd * (kd_g + kd_s)
        return total, ce, kd_g, kd_s
    if mode == "G":
        kd_g = _kd_term(student_logits, teacher_logit_g, tau_kd)
        total = ce + lambda_kd * kd_g
        return total, ce, kd_g, kd_g.detach() * 0.0
    if mode == "S":
        kd_s = _kd_term(student_logits, teacher_logit_s, tau_kd)
        total = ce + lambda_kd * kd_s
        return total, ce, kd_s.detach() * 0.0, kd_s
    raise ValueError(f"unknown mode: {mode}")
