from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch


def export_to_onnx(student, sample_input, out_path, opset=17):
    student.eval()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        student, sample_input, out_path,
        opset_version=opset,
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        do_constant_folding=True,
    )
    return str(out_path)


@torch.no_grad()
def verify_onnx_parity(student, onnx_path, sample_input, tol=1e-3):
    student.eval()
    pt_out = student(sample_input).cpu().numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"input": sample_input.cpu().numpy()})[0]
    diff = float(np.abs(pt_out - ort_out).max())
    if diff > tol:
        raise RuntimeError(f"ONNX parity failed: max-abs-diff={diff:.6e} > tol={tol}")
    return diff
