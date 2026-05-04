from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic


def quantize_dynamic_int8(onnx_in, onnx_out):
    Path(onnx_out).parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(str(onnx_in), str(onnx_out), weight_type=QuantType.QInt8)
    in_size = Path(onnx_in).stat().st_size
    out_size = Path(onnx_out).stat().st_size
    print(f"[quantize] {onnx_in} ({in_size/1024:.1f} KB) -> {onnx_out} ({out_size/1024:.1f} KB)")
    return {"fp32_bytes": in_size, "int8_bytes": out_size}


def verify_int8_agreement(fp32_path, int8_path, reference_batch):
    """reference_batch: numpy array (N, 3, 32, 32) float32. Returns top-1 agreement fraction."""
    fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    fp32_out = fp32.run(None, {"input": reference_batch})[0]
    int8_out = int8.run(None, {"input": reference_batch})[0]
    agree = (fp32_out.argmax(axis=-1) == int8_out.argmax(axis=-1)).mean()
    return float(agree)
