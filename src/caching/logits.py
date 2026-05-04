import hashlib
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset


def _sha256_of_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def cache_logits(teacher, dataset, indices, augmentation_name, device, out_path,
                 batch_size=256, num_workers=0, teacher_ckpt_path=None):
    """Forward `teacher` over `dataset` (or a Subset on `indices`), store fp16 logits.

    NOTE: the dataset already carries the augmentation transform when constructed
    via build_cifar100_loaders. For augmentation-matched FKD-style caching, the
    caller is responsible for building the dataset with the same augmentation
    that the student will see during distillation. `augmentation_name` is recorded
    in the manifest for traceability.
    """
    teacher.eval()
    sub = dataset if indices is None else Subset(dataset, indices)
    loader = DataLoader(sub, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    out_chunks = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        out_chunks.append(teacher(x).to(torch.float16).cpu())
    logits = torch.cat(out_chunks, dim=0)
    manifest = {
        "augmentation": augmentation_name,
        "n_samples": int(logits.size(0)),
        "num_classes": int(logits.size(1)),
        "teacher_ckpt": str(teacher_ckpt_path) if teacher_ckpt_path else None,
        "teacher_ckpt_sha256": _sha256_of_file(teacher_ckpt_path) if teacher_ckpt_path else None,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"logits": logits, "manifest": manifest}, out_path)
    return manifest
