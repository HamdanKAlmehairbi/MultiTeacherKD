import math

import numpy as np


def build_probe_buffer(dataset, seed, n, num_classes):
    """Deterministic class-stratified probe buffer.

    Returns a sorted list of `n` indices into `dataset`, with class distribution
    balanced to within 1 sample per class.
    """
    rng = np.random.default_rng(seed)
    targets = np.asarray(dataset.targets if hasattr(dataset, "targets")
                         else [y for _, y in dataset])
    per_class = math.ceil(n / num_classes)
    chosen = []
    for c in range(num_classes):
        cls_idx = np.where(targets == c)[0]
        if len(cls_idx) < per_class:
            picks = rng.choice(cls_idx, size=per_class, replace=True)
        else:
            picks = rng.choice(cls_idx, size=per_class, replace=False)
        chosen.extend(picks.tolist())
    chosen = chosen[:n]
    chosen.sort()
    return chosen
