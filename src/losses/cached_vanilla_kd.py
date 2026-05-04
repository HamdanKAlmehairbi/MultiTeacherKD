import torch.nn.functional as F


def cached_vanilla_kd_loss(student_logits, teacher_logit, labels, lambda_kd, tau_kd):
    """Vanilla KD with a single cached teacher logit (same protocol as BCD/SMCG)."""
    ce = F.cross_entropy(student_logits, labels)
    kd = F.kl_div(
        F.log_softmax(student_logits / tau_kd, dim=-1),
        F.softmax(teacher_logit / tau_kd, dim=-1),
        reduction="batchmean",
    ) * (tau_kd ** 2)
    return ce + lambda_kd * kd, ce, kd


def cached_static_avg_kd_loss(student_logits, teacher_logit_g, teacher_logit_s, labels,
                              lambda_kd, tau_kd, alpha_s=0.5):
    """Equal-weight (or fixed-weight) static two-teacher averaging KD with cached logits."""
    ce = F.cross_entropy(student_logits, labels)
    kd_g = F.kl_div(
        F.log_softmax(student_logits / tau_kd, dim=-1),
        F.softmax(teacher_logit_g / tau_kd, dim=-1),
        reduction="batchmean",
    ) * (tau_kd ** 2)
    kd_s = F.kl_div(
        F.log_softmax(student_logits / tau_kd, dim=-1),
        F.softmax(teacher_logit_s / tau_kd, dim=-1),
        reduction="batchmean",
    ) * (tau_kd ** 2)
    kd = (1.0 - alpha_s) * kd_g + alpha_s * kd_s
    return ce + lambda_kd * kd, ce, kd_g, kd_s
