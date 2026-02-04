#!/usr/bin/env python3
"""
ONNX Export Module

Exports quantized Transformer models to ONNX format for cross-platform deployment.

Supports:
- FP32 baseline model export
- PTQ INT8 quantized model export
- QAT INT8 quantized model export

ONNX advantages:
- Hardware-agnostic format
- Supported by ONNX Runtime (CPU, GPU, mobile, TPU)
- Model optimization (quantization, pruning) through onnxruntime
- Framework-independent (works with TensorFlow, JAX, etc.)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__) + '/../..')

import torch
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional

from src.models.tiny_transformer_classifier import TinyTransformerClassifier
from src.quant.ptq import quantize_model_ptq


def export_fp32_to_onnx(
    model: TinyTransformerClassifier,
    output_path: str = 'runs/fp32_model.onnx',
    opset_version: int = 14,
    verbose: bool = True
) -> None:
    """
    Export FP32 model to ONNX format.
    
    Args:
        model: TinyTransformerClassifier instance
        output_path: Path to save ONNX file
        opset_version: ONNX opset version (14+ recommended for transformers)
        verbose: Print export details
    """
    model.eval()
    
    # Create dummy input
    batch_size = 1
    seq_length = model.seq_len
    vocab_size = model.vocab_size
    dummy_input = torch.randint(0, vocab_size, (batch_size, seq_length))
    
    # Export to ONNX
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    torch.onnx.export(
        model,
        (dummy_input,),
        str(output_path),
        input_names=['input_ids'],
        output_names=['logits'],
        dynamic_axes={
            'input_ids': {0: 'batch_size', 1: 'seq_length'},
            'logits': {0: 'batch_size'}
        },
        opset_version=opset_version,
        do_constant_folding=True,
        verbose=False
    )
    
    if verbose:
        file_size_kb = output_path.stat().st_size / 1024
        print(f"✅ FP32 Model exported to ONNX")
        print(f"   Path: {output_path}")
        print(f"   Size: {file_size_kb:.1f} KB")
        print(f"   Input: input_ids (batch_size, seq_length)")
        print(f"   Output: logits (batch_size, num_classes)")


def export_ptq_to_onnx(
    fp32_model: TinyTransformerClassifier,
    calibration_data: torch.Tensor,
    output_path: str = 'runs/ptq_model.onnx',
    opset_version: int = 14,
    verbose: bool = True
) -> None:
    """
    Export PTQ INT8 model to ONNX format.
    
    Args:
        fp32_model: Pre-trained FP32 model
        calibration_data: Tensor of shape (N, seq_length) for calibration
        output_path: Path to save ONNX file
        opset_version: ONNX opset version
        verbose: Print export details
    """
    # Quantize model
    # Convert tensor to DataLoader format for calibration
    from torch.utils.data import TensorDataset, DataLoader
    # Create dummy labels for DataLoader compatibility
    dummy_labels = torch.zeros(len(calibration_data), dtype=torch.long)
    cal_dataset = TensorDataset(calibration_data, dummy_labels)
    cal_loader = DataLoader(cal_dataset, batch_size=32, shuffle=False)
    
    ptq_model = quantize_model_ptq(fp32_model, cal_loader)
    ptq_model.eval()
    
    # Create dummy input
    batch_size = 1
    seq_length = ptq_model.seq_len
    vocab_size = ptq_model.vocab_size
    dummy_input = torch.randint(0, vocab_size, (batch_size, seq_length))
    
    # Export to ONNX
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    torch.onnx.export(
        ptq_model,
        (dummy_input,),
        str(output_path),
        input_names=['input_ids'],
        output_names=['logits'],
        dynamic_axes={
            'input_ids': {0: 'batch_size', 1: 'seq_length'},
            'logits': {0: 'batch_size'}
        },
        opset_version=opset_version,
        do_constant_folding=True,
        verbose=False
    )
    
    if verbose:
        file_size_kb = output_path.stat().st_size / 1024
        print(f"✅ PTQ INT8 Model exported to ONNX")
        print(f"   Path: {output_path}")
        print(f"   Size: {file_size_kb:.1f} KB")
        print(f"   Calibration samples: {calibration_data.shape[0]}")


def export_qat_to_onnx(
    model: TinyTransformerClassifier,
    output_path: str = 'runs/qat_model.onnx',
    opset_version: int = 14,
    verbose: bool = True
) -> None:
    """
    Export QAT INT8 model to ONNX format.
    
    Note: ONNX represents fake quantization (FakeQuantLinear).
    For true INT8 execution, use ONNX Runtime's quantization tools.
    
    Args:
        model: QAT-trained model
        output_path: Path to save ONNX file
        opset_version: ONNX opset version
        verbose: Print export details
    """
    model.eval()
    
    # Create dummy input
    batch_size = 1
    seq_length = model.seq_len
    vocab_size = model.vocab_size
    dummy_input = torch.randint(0, vocab_size, (batch_size, seq_length))
    
    # Export to ONNX
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    torch.onnx.export(
        model,
        (dummy_input,),
        str(output_path),
        input_names=['input_ids'],
        output_names=['logits'],
        dynamic_axes={
            'input_ids': {0: 'batch_size', 1: 'seq_length'},
            'logits': {0: 'batch_size'}
        },
        opset_version=opset_version,
        do_constant_folding=True,
        verbose=False
    )
    
    if verbose:
        file_size_kb = output_path.stat().st_size / 1024
        print(f"✅ QAT INT8 Model exported to ONNX")
        print(f"   Path: {output_path}")
        print(f"   Size: {file_size_kb:.1f} KB")
        print(f"   Note: ONNX contains FakeQuant ops. For true INT8,")
        print(f"         use ONNX Runtime's quantization tools.")


def verify_onnx_model(onnx_path: str, test_input: torch.Tensor) -> Dict[str, np.ndarray]:
    """
    Verify ONNX model inference.
    
    Args:
        onnx_path: Path to ONNX model file
        test_input: Test input tensor of shape (batch_size, seq_length)
        
    Returns:
        Dictionary with output names as keys and numpy arrays as values
    """
    try:
        import onnxruntime as ort
    except ImportError:
        print("❌ onnxruntime not installed. Install with: pip install onnxruntime")
        return {}
    
    # Create ONNX Runtime session
    sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    
    # Prepare input
    input_name = sess.get_inputs()[0].name
    input_feed = {input_name: test_input.numpy()}
    
    # Run inference
    outputs = sess.run(None, input_feed)
    output_names = [output.name for output in sess.get_outputs()]
    
    return {name: output for name, output in zip(output_names, outputs)}


if __name__ == '__main__':
    print("\n" + "="*70)
    print("ONNX EXPORT MODULE - USAGE EXAMPLES")
    print("="*70 + "\n")
    
    # Example: Export FP32 model
    print("Example 1: Export FP32 Model")
    print("-" * 70)
    print("""
    from src.models.tiny_transformer_classifier import TinyTransformerClassifier
    from src.export.onnx_export import export_fp32_to_onnx
    
    # Load pre-trained FP32 model
    model = TinyTransformerClassifier(
        vocab_size=64, seq_length=32, num_classes=4,
        embed_dim=64, num_heads=2, num_layers=2
    )
    model.load_state_dict(torch.load('runs/fp32_model.pt'))
    
    # Export to ONNX
    export_fp32_to_onnx(model, output_path='runs/fp32_model.onnx')
    """)
    
    print("\nExample 2: Export PTQ INT8 Model")
    print("-" * 70)
    print("""
    from src.export.onnx_export import export_ptq_to_onnx
    
    # Load FP32 model and calibration data
    fp32_model = TinyTransformerClassifier(...)
    fp32_model.load_state_dict(torch.load('runs/fp32_model.pt'))
    
    # Prepare calibration data (e.g., from dataset)
    calibration_data = torch.randint(0, 64, (100, 32))  # 100 samples
    
    # Export PTQ model
    export_ptq_to_onnx(fp32_model, calibration_data, 
                       output_path='runs/ptq_model.onnx')
    """)
    
    print("\nExample 3: Verify ONNX Model Inference")
    print("-" * 70)
    print("""
    from src.export.onnx_export import verify_onnx_model
    
    # Test input
    test_input = torch.randint(0, 64, (1, 32))
    
    # Verify ONNX model
    outputs = verify_onnx_model('runs/fp32_model.onnx', test_input)
    
    print("ONNX Inference Outputs:")
    for name, output in outputs.items():
        print(f"  {name}: shape {output.shape}, dtype {output.dtype}")
    """)
    
    print("\nONNX Deployment Options:")
    print("-" * 70)
    print("""
    1. ONNX Runtime (Python):
       pip install onnxruntime
       sess = ort.InferenceSession('model.onnx')
       outputs = sess.run(None, {'input_ids': input_data})
    
    2. ONNX Runtime for Mobile (Android/iOS):
       - Use ONNX Runtime Mobile libs
       - Quantize with onnxruntime.transformers.onnx_model_bert
    
    3. ONNX for Web (JavaScript):
       pip install onnx-web
       - Convert .onnx → WebAssembly (.wasm)
       - Run inference in browser
    
    4. ONNX for Edge (Raspberry Pi, etc):
       - Install onnxruntime on target device
       - Deploy .onnx model + runtime
    """)
    
    print("\n" + "="*70 + "\n")
