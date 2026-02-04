"""
Post-Training Quantization (PTQ) to INT8.

Implements static quantization with calibration on a representative dataset.
Uses min-max quantization for weights and activations.
"""

from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


class QuantizedLinear(nn.Module):
    """Quantized linear layer (INT8 weights, INT8 activations)."""

    def __init__(self, original_layer: nn.Linear, scale: float, zero_point: int):
        super().__init__()
        self.in_features = original_layer.in_features
        self.out_features = original_layer.out_features

        # Quantize weights
        weight_fp32 = original_layer.weight.data
        self.weight_scale = scale
        self.weight_zero_point = zero_point

        # Store quantized weight as int8, but keep as float for computation
        weight_quantized = (
            (weight_fp32 / self.weight_scale + self.weight_zero_point)
            .round()
            .clamp(-128, 127)
        )
        self.register_buffer(
            "weight", weight_quantized
        )

        # Bias (keep in FP32)
        if original_layer.bias is not None:
            self.register_buffer("bias", original_layer.bias.data)
        else:
            self.register_buffer("bias", None)

        # Activation quantization parameters (will be set during calibration)
        self.act_scale = None
        self.act_zero_point = None

    def set_activation_quantization(self, scale: float, zero_point: int):
        """Set activation quantization parameters."""
        self.act_scale = scale
        self.act_zero_point = zero_point

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward with dequantized weights."""
        # Dequantize weights
        weight = (self.weight - self.weight_zero_point) * self.weight_scale
        return F.linear(x, weight, self.bias)


class QuantizedEmbedding(nn.Module):
    """Quantized embedding layer (INT8)."""

    def __init__(self, original_layer: nn.Embedding, scale: float, zero_point: int):
        super().__init__()
        self.num_embeddings = original_layer.num_embeddings
        self.embedding_dim = original_layer.embedding_dim

        # Quantize embeddings
        weight_fp32 = original_layer.weight.data
        self.weight_scale = scale
        self.weight_zero_point = zero_point

        weight_quantized = (
            (weight_fp32 / self.weight_scale + self.weight_zero_point)
            .round()
            .clamp(-128, 127)
        )
        self.register_buffer("weight", weight_quantized)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward with dequantized embeddings."""
        weight = (self.weight - self.weight_zero_point) * self.weight_scale
        return F.embedding(x, weight)


def quantize_model_ptq(
    model: nn.Module,
    calibration_loader: DataLoader,
    device: str = "cpu",
) -> nn.Module:
    """
    Apply PTQ (post-training quantization) to model.

    Calibrates weight and activation ranges using the calibration dataset.
    Quantizes Linear and Embedding layers to INT8.

    Args:
        model: Original FP32 model.
        calibration_loader: DataLoader for calibration.
        device: Device to run on.

    Returns:
        Quantized model.
    """
    model.eval()
    model = model.to(device)

    # Collect min/max statistics for weights and activations
    weight_stats = {}
    activation_stats = {}

    # First pass: collect weight statistics
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            weight_stats[name] = {
                "weight_min": module.weight.data.min().item(),
                "weight_max": module.weight.data.max().item(),
            }
        elif isinstance(module, nn.Embedding):
            weight_stats[name] = {
                "weight_min": module.weight.data.min().item(),
                "weight_max": module.weight.data.max().item(),
            }

    # Second pass: collect activation statistics
    activation_hooks = {}
    activation_min_max = {}

    def create_hook(layer_name):
        def hook(module, input, output):
            if layer_name not in activation_min_max:
                activation_min_max[layer_name] = {
                    "min": output.detach().min().item(),
                    "max": output.detach().max().item(),
                }
            else:
                activation_min_max[layer_name]["min"] = min(
                    activation_min_max[layer_name]["min"],
                    output.detach().min().item(),
                )
                activation_min_max[layer_name]["max"] = max(
                    activation_min_max[layer_name]["max"],
                    output.detach().max().item(),
                )
        return hook

    # Register hooks on Linear layers
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            activation_hooks[name] = module.register_forward_hook(
                create_hook(name)
            )

    # Run calibration
    print("[PTQ] Running calibration...")
    with torch.no_grad():
        for tokens, _ in calibration_loader:
            tokens = tokens.to(device)
            _ = model(tokens)

    # Remove hooks
    for hook in activation_hooks.values():
        hook.remove()

    print(f"[PTQ] Activation statistics collected for {len(activation_min_max)} layers")

    # Create quantized model by replacing layers
    quantized_model = _replace_with_quantized_modules(
        model, weight_stats, activation_min_max
    )

    return quantized_model


def _replace_with_quantized_modules(
    model: nn.Module,
    weight_stats: Dict,
    activation_min_max: Dict,
) -> nn.Module:
    """Replace Linear and Embedding layers with quantized versions."""

    # Create a copy of the model's structure
    quantized_model = type(model)(
        vocab_size=model.vocab_size,
        seq_len=model.seq_len,
        n_classes=model.n_classes,
        embed_dim=model.token_emb.embedding_dim,
        num_heads=len(model.blocks[0].attn.heads),
        num_layers=len(model.blocks),
        mlp_ratio=4,  # Assumes default, can be made configurable
        dropout=0.0,  # No dropout in inference
    )

    # Transfer state and replace layers
    state_dict = model.state_dict()

    for name, module in quantized_model.named_modules():
        original_module = dict(model.named_modules())[name]

        if isinstance(module, nn.Linear):
            # Quantize linear layer
            if name in weight_stats:
                w_min = weight_stats[name]["weight_min"]
                w_max = weight_stats[name]["weight_max"]
                w_scale = (w_max - w_min) / 255.0
                w_zero = -128 - int(w_min / w_scale)
                w_zero = max(-128, min(127, w_zero))

                quantized_module = QuantizedLinear(
                    original_module, w_scale, w_zero
                )

                # Set activation quantization if available
                if name in activation_min_max:
                    a_min = activation_min_max[name]["min"]
                    a_max = activation_min_max[name]["max"]
                    a_scale = (a_max - a_min) / 255.0
                    a_zero = -128 - int(a_min / a_scale)
                    a_zero = max(-128, min(127, a_zero))
                    quantized_module.set_activation_quantization(a_scale, a_zero)

                # Replace in parent module
                parent_name = ".".join(name.split(".")[:-1])
                attr_name = name.split(".")[-1]

                parent = quantized_model
                for part in parent_name.split("."):
                    if part:
                        parent = getattr(parent, part)

                setattr(parent, attr_name, quantized_module)

        elif isinstance(module, nn.Embedding):
            # Quantize embedding layer
            if name in weight_stats:
                w_min = weight_stats[name]["weight_min"]
                w_max = weight_stats[name]["weight_max"]
                w_scale = (w_max - w_min) / 255.0
                w_zero = -128 - int(w_min / w_scale)
                w_zero = max(-128, min(127, w_zero))

                quantized_module = QuantizedEmbedding(
                    original_module, w_scale, w_zero
                )

                parent_name = ".".join(name.split(".")[:-1])
                attr_name = name.split(".")[-1]

                parent = quantized_model
                for part in parent_name.split("."):
                    if part:
                        parent = getattr(parent, part)

                setattr(parent, attr_name, quantized_module)

    return quantized_model
