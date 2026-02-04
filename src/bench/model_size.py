"""
Model size reporting (parameters and memory footprint).

Reports FP32 vs INT8 model size.
"""

from typing import Dict, Optional
import torch
import torch.nn as nn


def get_model_size_bytes(model: nn.Module, dtype: torch.dtype = torch.float32) -> int:
    """
    Calculate model size in bytes for a given dtype.

    Args:
        model: PyTorch model.
        dtype: Data type (torch.float32 or torch.int8).

    Returns:
        Size in bytes.
    """
    total_params = sum(p.numel() for p in model.parameters())

    if dtype == torch.float32:
        bytes_per_param = 4
    elif dtype == torch.float16:
        bytes_per_param = 2
    elif dtype == torch.int8:
        bytes_per_param = 1
    else:
        bytes_per_param = 4

    return total_params * bytes_per_param


def get_model_size_mb(model: nn.Module, dtype: torch.dtype = torch.float32) -> float:
    """Get model size in MB."""
    size_bytes = get_model_size_bytes(model, dtype)
    return size_bytes / (1024 * 1024)


def get_parameter_count(model: nn.Module) -> int:
    """Get total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_stats(model: nn.Module, model_name: str = "Model"):
    """Print model statistics."""
    total_params = sum(p.numel() for p in model.parameters())
    fp32_size_mb = get_model_size_mb(model, torch.float32)
    int8_size_mb = get_model_size_mb(model, torch.int8)

    print(f"\n{model_name} Statistics:")
    print(f"  Total Parameters: {total_params:,}")
    print(f"  FP32 Size: {fp32_size_mb:.4f} MB")
    print(f"  INT8 Size (estimated): {int8_size_mb:.4f} MB")
    print(f"  Compression Ratio (INT8 vs FP32): {fp32_size_mb / int8_size_mb:.2f}x")


def report_model_sizes(fp32_model: nn.Module, quantized_model: Optional[nn.Module] = None):
    """
    Generate a size comparison report.

    Args:
        fp32_model: FP32 baseline model.
        quantized_model: Quantized model (optional).

    Returns:
        Dictionary with size information.
    """
    fp32_params = sum(p.numel() for p in fp32_model.parameters())
    fp32_size_mb = get_model_size_mb(fp32_model, torch.float32)
    int8_estimated_mb = get_model_size_mb(fp32_model, torch.int8)

    report = {
        "fp32": {
            "parameters": fp32_params,
            "size_mb": fp32_size_mb,
        },
        "int8_estimated": {
            "parameters": fp32_params,
            "size_mb": int8_estimated_mb,
        },
        "compression_ratio": fp32_size_mb / int8_estimated_mb,
    }

    if quantized_model is not None:
        q_params = sum(p.numel() for p in quantized_model.parameters())
        q_size_mb = get_model_size_mb(quantized_model, torch.int8)
        report["int8_actual"] = {
            "parameters": q_params,
            "size_mb": q_size_mb,
        }

    return report
