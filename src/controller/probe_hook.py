from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset


class ProbeBufferSet:
    """Loads cached probe features for two teachers and holds probe indices.

    Requires both probe files to have been produced from the same probe buffer
    (same seed, same n, same num_classes) in Phase 02.
    """

    def __init__(self, probe_g_path, probe_s_path, device):
        g = torch.load(probe_g_path, map_location="cpu", weights_only=False)
        s = torch.load(probe_s_path, map_location="cpu", weights_only=False)
        gi = g["manifest"]["probe_indices"]
        si = s["manifest"]["probe_indices"]
        if gi != si:
            raise ValueError("probe_g and probe_s have mismatched probe_indices; "
                             "rebuild with the same seed/n.")
        self.indices = gi
        self.T_g = g["features"].to(device).float()   # (N, D_g)
        self.T_s = s["features"].to(device).float()   # (N, D_s)
        self.path_g = str(Path(probe_g_path))
        self.path_s = str(Path(probe_s_path))


@torch.no_grad()
def compute_student_probe_features(student, probe_dataset, indices, device,
                                   batch_size=512, num_workers=0):
    sub = Subset(probe_dataset, indices)
    loader = DataLoader(sub, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    feats = []
    was_training = student.training
    student.eval()
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        f = student.forward_features(x)
        if f.dim() == 4:
            f = F.adaptive_avg_pool2d(f, 1).flatten(1)
        elif f.dim() == 3:
            f = f.mean(dim=1)
        feats.append(f.float())
    if was_training:
        student.train()
    return torch.cat(feats, dim=0)
