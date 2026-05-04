import torch.nn.functional as F


def vanilla_kd_loss(student_logits, teacher_logits, labels, lambda_kd, tau):
    ce = F.cross_entropy(student_logits, labels)
    kd = F.kl_div(
        F.log_softmax(student_logits / tau, dim=-1),
        F.softmax(teacher_logits / tau, dim=-1),
        reduction="batchmean",
    ) * (tau ** 2)
    total = ce + lambda_kd * kd
    return total, ce, kd
