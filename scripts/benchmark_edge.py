# NOTE: Windows-CPU benchmarking is a proxy + consistency check for edge deployment.
# Real ARM Cortex-A latency requires ARM hardware (e.g., Raspberry Pi 5). Numbers
# here show int8 vs fp32 trade-off and that both models load and infer cleanly.

import json
import os
import sys
from pathlib import Path

import hydra
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.edge.benchmark import benchmark_cpu
from src.edge.quantize import quantize_dynamic_int8, verify_int8_agreement
from src.training.utils import ensure_dir, set_seed

CONFIG_DIR = str(Path(__file__).resolve().parent.parent / "configs")


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="config")
def main(cfg: DictConfig):
    fp32_path = cfg.get("student_onnx")
    if not fp32_path:
        raise SystemExit("student_onnx=<path> required")
    set_seed(cfg.seed)

    out_dir = ensure_dir(Path(fp32_path).parent)
    int8_path = str(Path(fp32_path).with_suffix("")) + ".int8.onnx"

    size_info = quantize_dynamic_int8(fp32_path, int8_path)

    # Reference batch from CIFAR-100 test split
    _, test_loader = instantiate(cfg.data, augmentation="light", sampler_weights=None)
    x_ref, _ = next(iter(test_loader))
    x_ref_np = x_ref.numpy().astype(np.float32)[:128]
    agree = verify_int8_agreement(fp32_path, int8_path, x_ref_np)
    print(f"[quantize] int8 vs fp32 top-1 agreement on 128-sample batch: {agree:.4f}")

    bench = {
        "fp32": benchmark_cpu(fp32_path),
        "int8": benchmark_cpu(int8_path),
    }

    # Markdown table
    rows = []
    for name in ("fp32", "int8"):
        r = bench[name]
        rows.append(
            f"| {name}  | {r[1]['mean_ms']:>11.3f} | {r[1]['p95_ms']:>11.3f} | "
            f"{r[8]['mean_ms']:>11.3f} | {r[8]['p95_ms']:>11.3f} |"
        )
    print()
    print("| Model | bs1 mean ms | bs1 p95 ms | bs8 mean ms | bs8 p95 ms |")
    print("|---    |---          |---         |---          |---         |")
    for row in rows:
        print(row)

    report = {
        "fp32_onnx": str(fp32_path),
        "int8_onnx": str(int8_path),
        "sizes": size_info,
        "top1_agreement": agree,
        "latency_ms": bench,
    }
    with open(os.path.join(out_dir, "benchmark.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[bench] saved {out_dir}/benchmark.json")


if __name__ == "__main__":
    main()
