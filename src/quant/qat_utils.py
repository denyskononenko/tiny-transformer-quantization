"""
Quantization-Aware Training (QAT) utilities.

Implements fake quantization for training, using quantization-aware modules.
LayerNorm remains in FP32; Linear layers and embeddings are fake-quantized.
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class FakeQuantLinear(nn.Module):
    """Linear layer with fake quantization (simulates INT8)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

        # Quantization parameters
        self.register_buffer("weight_scale", torch.tensor(1.0))
        self.register_buffer("weight_zero_point", torch.tensor(0.0))
        self.register_buffer("activation_scale", torch.tensor(1.0))
        self.register_buffer("activation_zero_point", torch.tensor(0.0))

        self.is_calibrated = False

    def fake_quantize_weight(self, x: torch.Tensor) -> torch.Tensor:
        """Fake quantize tensor to INT8 range."""
        x_q = torch.round(
            x / self.weight_scale + self.weight_zero_point
        )
        x_q = torch.clamp(x_q, -128, 127)
        x_dq = (x_q - self.weight_zero_point) * self.weight_scale
        return x_dq

    def fake_quantize_activation(self, x: torch.Tensor) -> torch.Tensor:
        """Fake quantize activation to INT8 range."""
        x_q = torch.round(
            x / self.activation_scale + self.activation_zero_point
        )
        x_q = torch.clamp(x_q, -128, 127)
        x_dq = (x_q - self.activation_zero_point) * self.activation_scale
        return x_dq

    def calibrate(self):
        """Calibrate quantization parameters from weight statistics."""
        weight = self.linear.weight.data
        weight_min = weight.min().item()
        weight_max = weight.max().item()
        weight_range = weight_max - weight_min
        self.weight_scale.data = torch.tensor(weight_range / 255.0)
        self.weight_zero_point.data = torch.tensor(
            -128.0 - weight_min / self.weight_scale.item()
        )
        self.is_calibrated = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward with fake quantization."""
        # Fake quantize weights
        weight_q = self.fake_quantize_weight(self.linear.weight)

        # Forward with quantized weights
        out = F.linear(x, weight_q, self.linear.bias)

        # Fake quantize activation
        # out = self.fake_quantize_activation(out)

        return out


class FakeQuantEmbedding(nn.Module):
    """Embedding layer with fake quantization (simulates INT8)."""

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

        self.register_buffer("weight_scale", torch.tensor(1.0))
        self.register_buffer("weight_zero_point", torch.tensor(0.0))

        self.is_calibrated = False

    def fake_quantize_weight(self, x: torch.Tensor) -> torch.Tensor:
        """Fake quantize tensor to INT8 range."""
        x_q = torch.round(
            x / self.weight_scale + self.weight_zero_point
        )
        x_q = torch.clamp(x_q, -128, 127)
        x_dq = (x_q - self.weight_zero_point) * self.weight_scale
        return x_dq

    def calibrate(self):
        """Calibrate quantization parameters from weight statistics."""
        weight = self.embedding.weight.data
        weight_min = weight.min().item()
        weight_max = weight.max().item()
        weight_range = weight_max - weight_min
        self.weight_scale.data = torch.tensor(weight_range / 255.0)
        self.weight_zero_point.data = torch.tensor(
            -128.0 - weight_min / self.weight_scale.item()
        )
        self.is_calibrated = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward with fake quantization."""
        weight_q = self.fake_quantize_weight(self.embedding.weight)
        return F.embedding(x, weight_q)


def convert_to_qat_model(model: nn.Module) -> nn.Module:
    """
    Convert a standard model to QAT (quantization-aware training) model.

    Replaces Linear layers with FakeQuantLinear.
    Replaces Embedding layers with FakeQuantEmbedding.
    Keeps LayerNorm in FP32.

    Args:
        model: Original FP32 model.

    Returns:
        QAT version of the model.
    """
    qat_model = type(model)(
        vocab_size=model.vocab_size,
        seq_len=model.seq_len,
        n_classes=model.n_classes,
        embed_dim=model.token_emb.embedding_dim,
        num_heads=len(model.blocks[0].attn.heads),
        num_layers=len(model.blocks),
        mlp_ratio=4,
        dropout=0.1,
    )

    # Copy weights from original model
    original_state = model.state_dict()

    # Replace Linear layers with FakeQuantLinear
    for name, module in qat_model.named_modules():
        if isinstance(module, nn.Linear):
            parent_name = ".".join(name.split(".")[:-1])
            attr_name = name.split(".")[-1]

            original_module = dict(model.named_modules())[name]

            fake_quant_module = FakeQuantLinear(
                original_module.in_features,
                original_module.out_features,
                original_module.bias is not None,
            )
            fake_quant_module.linear.weight.data = original_module.weight.data.clone()
            if original_module.bias is not None:
                fake_quant_module.linear.bias.data = original_module.bias.data.clone()

            parent = qat_model
            for part in parent_name.split("."):
                if part:
                    parent = getattr(parent, part)
            setattr(parent, attr_name, fake_quant_module)

        elif isinstance(module, nn.Embedding):
            parent_name = ".".join(name.split(".")[:-1])
            attr_name = name.split(".")[-1]

            original_module = dict(model.named_modules())[name]

            fake_quant_module = FakeQuantEmbedding(
                original_module.num_embeddings,
                original_module.embedding_dim,
            )
            fake_quant_module.embedding.weight.data = original_module.weight.data.clone()

            parent = qat_model
            for part in parent_name.split("."):
                if part:
                    parent = getattr(parent, part)
            setattr(parent, attr_name, fake_quant_module)

    return qat_model


def calibrate_qat_model(model: nn.Module):
    """Calibrate all fake-quant modules in the model."""
    for module in model.modules():
        if isinstance(module, FakeQuantLinear):
            module.calibrate()
        elif isinstance(module, FakeQuantEmbedding):
            module.calibrate()
