import time

import numpy as np
import onnxruntime as ort


def benchmark_cpu(onnx_path, batch_sizes=(1, 8), warmup=20, iters=100, input_shape=(3, 32, 32)):
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    results = {}
    for bs in batch_sizes:
        x = np.random.randn(bs, *input_shape).astype(np.float32)
        for _ in range(warmup):
            sess.run(None, {"input": x})
        times_ms = []
        for _ in range(iters):
            t0 = time.perf_counter_ns()
            sess.run(None, {"input": x})
            times_ms.append((time.perf_counter_ns() - t0) / 1e6)
        arr = np.asarray(times_ms)
        results[bs] = {
            "mean_ms": float(arr.mean()),
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "min_ms": float(arr.min()),
        }
    return results
