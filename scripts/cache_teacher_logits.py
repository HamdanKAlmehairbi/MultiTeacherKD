import os
import sys
from pathlib import Path

import hydra
import timm
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.caching.logits import cache_logits
from src.training.utils import get_device, set_seed

CONFIG_DIR = str(Path(__file__).resolve().parent.parent / "configs")


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="teacher_config")
def main(cfg: DictConfig):
    teacher_ckpt = cfg.get("teacher_ckpt")
    out_path = cfg.get("out_path", "cache/logits.pt")
    augmentation = cfg.get("augmentation", "light")
    if not teacher_ckpt:
        raise SystemExit("teacher_ckpt=<path> required")

    set_seed(cfg.seed)
    device = get_device(cfg.device)

    sd = torch.load(teacher_ckpt, map_location=device, weights_only=False)
    inner_cfg = sd["cfg"]
    model = timm.create_model(inner_cfg["teacher"]["name"], pretrained=False,
                              num_classes=inner_cfg["teacher"]["num_classes"]).to(device)
    model.load_state_dict(sd["model"])
    model.eval()

    train_loader, _ = instantiate(cfg.data, augmentation=augmentation, sampler_weights=None)
    train_set = train_loader.dataset

    manifest = cache_logits(model, train_set, indices=None, augmentation_name=augmentation,
                            device=device, out_path=out_path,
                            batch_size=cfg.data.batch_size, num_workers=0,
                            teacher_ckpt_path=teacher_ckpt)
    print(f"[cache] wrote {out_path}; manifest={manifest}")


if __name__ == "__main__":
    main()
