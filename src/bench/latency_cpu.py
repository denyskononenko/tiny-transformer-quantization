"""
Latency benchmarking on CPU.

Measures inference latency for FP32 vs INT8 models.
"""

from typing import Dict, Optional
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def benchmark_latency(
    model: nn.Module,
    dataloader: DataLoader,
    device: str = "cpu",
    n_runs: int = 10,
    warmup: int = 2,
) -> dict:
    """
    Benchmark inference latency.

    Args:
        model: PyTorch model.
        dataloader: DataLoader with test samples.
        device: Device to run on.
        n_runs: Number of runs for averaging.
        warmup: Number of warmup runs before measurement.

    Returns:
        Dictionary with latency statistics (in milliseconds).
    """
    model.eval()
    model = model.to(device)

    # Get first batch for warmup and measurement
    first_batch = None
    for tokens, _ in dataloader:
        first_batch = tokens.to(device)
        break

    if first_batch is None:
        return {}

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(first_batch)

    # Measure
    latencies = []
    with torch.no_grad():
        for _ in range(n_runs):
            start = time.perf_counter()
            _ = model(first_batch)
            end = time.perf_counter()
            latencies.append((end - start) * 1000)  # Convert to ms

    latencies = np.array(latencies)

    return {
        "mean_ms": float(latencies.mean()),
        "std_ms": float(latencies.std()),
        "min_ms": float(latencies.min()),
        "max_ms": float(latencies.max()),
        "median_ms": float(np.median(latencies)),
    }


def benchmark_batch_throughput(
    model: nn.Module,
    dataloader: DataLoader,
    device: str = "cpu",
    n_batches: int = 10,
) -> dict:
    """
    Benchmark throughput (samples per second).

    Args:
        model: PyTorch model.
        dataloader: DataLoader with batches.
        device: Device to run on.
        n_batches: Number of batches to process.

    Returns:
        Dictionary with throughput statistics.
    """
    model.eval()
    model = model.to(device)

    total_samples = 0
    total_time = 0.0

    with torch.no_grad():
        for i, (tokens, _) in enumerate(dataloader):
            if i >= n_batches:
                break

            tokens = tokens.to(device)
            batch_size = tokens.size(0)

            start = time.perf_counter()
            _ = model(tokens)
            end = time.perf_counter()

            total_samples += batch_size
            total_time += (end - start)

    throughput = total_samples / total_time if total_time > 0 else 0.0

    return {
        "samples_per_second": float(throughput),
        "total_samples": total_samples,
        "total_time_seconds": float(total_time),
    }


def report_latency(
    fp32_model: nn.Module,
    dataloader: DataLoader,
    device: str = "cpu",
    quantized_model: Optional[nn.Module] = None,
) -> dict:
    """
    Generate a latency comparison report.

    Args:
        fp32_model: FP32 baseline model.
        dataloader: Test dataloader.
        device: Device to run on.
        quantized_model: Quantized model (optional).

    Returns:
        Dictionary with latency comparison.
    """
    print("[Latency] Benchmarking FP32 model...")
    fp32_latency = benchmark_latency(fp32_model, dataloader, device, n_runs=20)

    report = {
        "fp32": fp32_latency,
    }

    if quantized_model is not None:
        print("[Latency] Benchmarking quantized model...")
        q_latency = benchmark_latency(quantized_model, dataloader, device, n_runs=20)
        report["quantized"] = q_latency

        # Compute speedup
        if fp32_latency and q_latency:
            speedup = fp32_latency["median_ms"] / q_latency["median_ms"]
            report["speedup"] = speedup
            print(f"[Latency] Speedup (FP32 / INT8): {speedup:.2f}x")

    return report
