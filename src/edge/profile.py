import torch
from thop import profile as thop_profile


def profile(student, input_shape=(1, 3, 32, 32)):
    student.eval()
    dummy = torch.zeros(*input_shape)
    macs, _ = thop_profile(student, inputs=(dummy,), verbose=False)
    params_total = sum(p.numel() for p in student.parameters())
    params_trainable = sum(p.numel() for p in student.parameters() if p.requires_grad)
    return {
        "params_total": int(params_total),
        "params_trainable": int(params_trainable),
        "macs": int(macs),
    }
