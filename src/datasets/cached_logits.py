import torch
from torch.utils.data import Dataset


class CifarWithCachedLogits(Dataset):
    """Wraps a CIFAR-style base dataset and yields (x, y, logit_g, logit_s) per sample.

    Logits are indexed by the base dataset's sample order, which must match the
    order used when the cache was produced (via `scripts/cache_teacher_logits.py`).
    """

    def __init__(self, base, logits_g_path, logits_s_path):
        self.base = base
        lg = torch.load(logits_g_path, map_location="cpu", weights_only=False)
        ls = torch.load(logits_s_path, map_location="cpu", weights_only=False)
        self.logits_g = lg["logits"]  # (N, C) fp16
        self.logits_s = ls["logits"]
        if len(self.logits_g) != len(self.base) or len(self.logits_s) != len(self.base):
            raise ValueError(
                f"cache length mismatch: logits_g={len(self.logits_g)} "
                f"logits_s={len(self.logits_s)} base={len(self.base)}"
            )

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        return x, y, self.logits_g[i].float(), self.logits_s[i].float()
