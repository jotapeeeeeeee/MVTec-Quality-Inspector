import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import ARTIFACTS_DIR
from .train_features import FeatureExtractor


class ONNXFeatureExtractor(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.extractor = FeatureExtractor()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features, _ = self.extractor(images)
        return features


def percentile(values: list[float], percentile: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))


def benchmark_pytorch(model: torch.nn.Module, input_tensor: torch.Tensor, iterations: int = 50) -> list[float]:
    model.eval()
    with torch.no_grad():
        for _ in range(5):
            model(input_tensor)
        timings = []
        for _ in range(iterations):
            started = time.perf_counter()
            model(input_tensor)
            timings.append((time.perf_counter() - started) * 1000.0)
    return timings


def benchmark_onnx(session, input_tensor: np.ndarray, iterations: int = 50) -> list[float]:
    input_name = session.get_inputs()[0].name
    for _ in range(5):
        session.run(None, {input_name: input_tensor})
    timings = []
    for _ in range(iterations):
        started = time.perf_counter()
        session.run(None, {input_name: input_tensor})
        timings.append((time.perf_counter() - started) * 1000.0)
    return timings


def print_benchmark(name: str, timings: list[float]) -> None:
    print(
        f"{name}: p50={percentile(timings, 50):.3f} ms "
        f"p95={percentile(timings, 95):.3f} ms "
        f"p99={percentile(timings, 99):.3f} ms"
    )


def main() -> None:
    try:
        import onnx
        import onnxruntime as ort
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError as exc:
        raise SystemExit(
            "Instala las dependencias: pip install onnx onnxruntime"
        ) from exc

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    fp32_path = ARTIFACTS_DIR / "resnet18_extractor.onnx"
    int8_path = ARTIFACTS_DIR / "resnet18_extractor_int8.onnx"

    model = ONNXFeatureExtractor().eval()
    dummy_input = torch.randn(1, 3, 256, 256, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy_input,
        str(fp32_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["features"],
        dynamic_axes={"input": {0: "batch"}, "features": {0: "batch"}},
    )
    onnx_model = onnx.load(str(fp32_path))
    onnx.checker.check_model(onnx_model)

    quantize_dynamic(
        str(fp32_path),
        str(int8_path),
        weight_type=QuantType.QInt8,
    )

    input_array = dummy_input.numpy()
    pytorch_times = benchmark_pytorch(model, dummy_input)
    fp32_session = ort.InferenceSession(
        str(fp32_path),
        providers=["CPUExecutionProvider"],
    )
    int8_session = ort.InferenceSession(
        str(int8_path),
        providers=["CPUExecutionProvider"],
    )
    fp32_times = benchmark_onnx(fp32_session, input_array)
    int8_times = benchmark_onnx(int8_session, input_array)

    print_benchmark("PyTorch FP32", pytorch_times)
    print_benchmark("ONNX FP32", fp32_times)
    print_benchmark("ONNX INT8", int8_times)
    print(f"ONNX FP32 guardado en: {fp32_path}")
    print(f"ONNX INT8 guardado en: {int8_path}")
    benchmark_path = ARTIFACTS_DIR.parent / "reports" / "cpu_benchmark_features.csv"
    benchmark_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {
            "backend": "pytorch_fp32",
            "p50_ms": percentile(pytorch_times, 50),
            "p95_ms": percentile(pytorch_times, 95),
            "p99_ms": percentile(pytorch_times, 99),
        },
        {
            "backend": "onnx_fp32",
            "p50_ms": percentile(fp32_times, 50),
            "p95_ms": percentile(fp32_times, 95),
            "p99_ms": percentile(fp32_times, 99),
        },
        {
            "backend": "onnx_int8",
            "p50_ms": percentile(int8_times, 50),
            "p95_ms": percentile(int8_times, 95),
            "p99_ms": percentile(int8_times, 99),
        },
    ]).to_csv(benchmark_path, index=False)
    print(f"Benchmark guardado en: {benchmark_path}")


if __name__ == "__main__":
    main()
