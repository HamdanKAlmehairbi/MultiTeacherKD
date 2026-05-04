from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset


@torch.no_grad()
def cache_probe_features(teacher, dataset, probe_indices, device, out_path,
                         batch_size=256, num_workers=0, teacher_ckpt_path=None):
    """Forward teacher on probe set; store penultimate global-pooled features as fp16.

    Uses `forward_features` (timm convention) and applies adaptive average pooling
    to collapse spatial dims. Output shape: (n_probe, feature_dim).
    """
    teacher.eval()
    sub = Subset(dataset, probe_indices)
    loader = DataLoader(sub, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    feats = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        f = teacher.forward_features(x)
        if f.dim() == 4:
            f = F.adaptive_avg_pool2d(f, 1).flatten(1)
        elif f.dim() == 3:  # transformer-style (B, T, D); pool tokens
            f = f.mean(dim=1)
        feats.append(f.to(torch.float16).cpu())
    feats = torch.cat(feats, dim=0)
    manifest = {
        "probe_indices": list(probe_indices),
        "n_probe": int(feats.size(0)),
        "feature_dim": int(feats.size(1)),
        "teacher_ckpt": str(teacher_ckpt_path) if teacher_ckpt_path else None,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"features": feats, "manifest": manifest}, out_path)
    return manifest
