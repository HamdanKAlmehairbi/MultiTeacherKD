import json
import os
import sys
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.edge.profile import profile
from src.models.student import build_student
from src.training.utils import ensure_dir, get_device, set_seed

CONFIG_DIR = str(Path(__file__).resolve().parent.parent / "configs")


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="config")
def main(cfg: DictConfig):
    student_ckpt = cfg.get("student_ckpt")
    if not student_ckpt:
        raise SystemExit("student_ckpt=<path> required")

    set_seed(cfg.seed)
    _ = get_device("cpu")

    sd = torch.load(student_ckpt, map_location="cpu", weights_only=False)
    inner_cfg = sd["cfg"]
    model = build_student(inner_cfg["model"]["name"], inner_cfg["model"]["num_classes"])
    state = sd.get("student", sd.get("model"))
    model.load_state_dict(state)
    model.eval()

    report = profile(model, input_shape=(1, 3, 32, 32))
    print(f"[profile] params_total={report['params_total']:,}  "
          f"params_trainable={report['params_trainable']:,}  "
          f"MACs={report['macs']:,}")

    out_dir = ensure_dir(f"outputs/edge/{Path(student_ckpt).parent.name}")
    with open(os.path.join(out_dir, "profile.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"[profile] saved {out_dir}/profile.json")


if __name__ == "__main__":
    main()
