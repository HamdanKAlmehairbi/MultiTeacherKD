import sys
from pathlib import Path

import hydra
import timm
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.caching.probe_buffer import build_probe_buffer
from src.caching.probe_features import cache_probe_features
from src.training.utils import get_device, set_seed

CONFIG_DIR = str(Path(__file__).resolve().parent.parent / "configs")


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="teacher_config")
def main(cfg: DictConfig):
    teacher_ckpt = cfg.get("teacher_ckpt")
    out_path = cfg.get("out_path", "cache/probe.pt")
    probe_seed = int(cfg.get("probe_seed", 42))
    n = int(cfg.get("n", 4096))
    if not teacher_ckpt:
        raise SystemExit("teacher_ckpt=<path> required")

    set_seed(cfg.seed)
    device = get_device(cfg.device)

    sd = torch.load(teacher_ckpt, map_location=device, weights_only=False)
    inner_cfg = sd["cfg"]
    model = timm.create_model(inner_cfg["teacher"]["name"], pretrained=False,
                              num_classes=inner_cfg["teacher"]["num_classes"]).to(device)
    model.load_state_dict(sd["model"])

    # Build probe with the SAME augmentation policy as caching is supposed to use.
    # For probe features used in CKA, we want canonical (light/no aug) views, so
    # build a separate light-augmentation loader.
    train_loader, _ = instantiate(cfg.data, augmentation="light", sampler_weights=None)
    train_set = train_loader.dataset
    indices = build_probe_buffer(train_set, seed=probe_seed, n=n,
                                 num_classes=inner_cfg["teacher"]["num_classes"])
    manifest = cache_probe_features(model, train_set, indices, device, out_path,
                                    batch_size=cfg.data.batch_size,
                                    teacher_ckpt_path=teacher_ckpt)
    print(f"[probe] wrote {out_path}; n_probe={manifest['n_probe']}, dim={manifest['feature_dim']}")


if __name__ == "__main__":
    main()
