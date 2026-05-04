import json
import os
import sys
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.edge.export import export_to_onnx, verify_onnx_parity
from src.models.student import build_student
from src.training.utils import ensure_dir, get_device, set_seed

CONFIG_DIR = str(Path(__file__).resolve().parent.parent / "configs")


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="config")
def main(cfg: DictConfig):
    student_ckpt = cfg.get("student_ckpt")
    if not student_ckpt:
        raise SystemExit("student_ckpt=<path> required")

    set_seed(cfg.seed)
    device = get_device("cpu")  # export on CPU for determinism

    sd = torch.load(student_ckpt, map_location="cpu", weights_only=False)
    inner_cfg = sd["cfg"]
    model = build_student(inner_cfg["model"]["name"], inner_cfg["model"]["num_classes"])
    state = sd.get("student", sd.get("model"))
    model.load_state_dict(state)
    model.to(device).eval()

    out_dir = ensure_dir(f"outputs/edge/{Path(student_ckpt).parent.name}")
    onnx_path = os.path.join(out_dir, "student.onnx")
    sample = torch.zeros(1, 3, 32, 32)
    export_to_onnx(model, sample, onnx_path)
    diff = verify_onnx_parity(model, onnx_path, sample)
    print(f"[export] {onnx_path}  parity_max_abs_diff={diff:.6e}")

    with open(os.path.join(out_dir, "export.json"), "w") as f:
        json.dump({"onnx_path": onnx_path, "parity_max_abs_diff": diff}, f, indent=2)


if __name__ == "__main__":
    main()
