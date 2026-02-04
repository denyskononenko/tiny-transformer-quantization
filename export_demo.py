#!/usr/bin/env python3
"""
Export Demo Script

Quick examples showing how to export quantized models to ONNX and TFLite formats.

Run: python export_demo.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import torch
from pathlib import Path

from src.models.tiny_transformer_classifier import TinyTransformerClassifier
from src.data.pattern_dataset import PatternInNoiseDataset
from src.export.onnx_export import export_fp32_to_onnx, export_ptq_to_onnx, export_qat_to_onnx, verify_onnx_model
from src.export.tflite_export import pytorch_to_tflite_fp32, pytorch_to_tflite_quantized, verify_tflite_model


def main():
    print("\n" + "="*70)
    print("EXPORT DEMO: ONNX & TFLITE")
    print("="*70 + "\n")
    
    # Create output directory
    runs_dir = Path('runs')
    runs_dir.mkdir(exist_ok=True)
    
    # Model configuration
    vocab_size = 64
    seq_length = 32
    num_classes = 4
    embed_dim = 64
    num_heads = 2
    num_layers = 2
    
    print("Step 1: Prepare Model & Data")
    print("-" * 70)
    
    # Create model
    model = TinyTransformerClassifier(
        vocab_size=vocab_size,
        seq_len=seq_length,
        n_classes=num_classes,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_layers=num_layers
    )
    model.eval()
    
    print(f"✓ Model created: {sum(p.numel() for p in model.parameters())} parameters")
    
    # Generate calibration/test data
    dataset = PatternInNoiseDataset(n_samples=200, vocab_size=vocab_size, 
                                    seq_len=seq_length, n_classes=num_classes, p_distract=0.0)
    calibration_data = torch.stack([dataset[i][0] for i in range(min(100, len(dataset)))])
    test_input = torch.randint(0, vocab_size, (1, seq_length))
    
    print(f"✓ Calibration data: {calibration_data.shape}")
    print(f"✓ Test input: {test_input.shape}")
    
    # ============================================================================
    print("\n\nStep 2: Export FP32 to ONNX")
    print("-" * 70)
    
    onnx_fp32_path = 'runs/fp32_model.onnx'
    export_fp32_to_onnx(model, onnx_fp32_path, opset_version=11)
    
    # Verify
    print("Verifying ONNX inference...")
    outputs_onnx = verify_onnx_model(onnx_fp32_path, test_input)
    
    if outputs_onnx:
        for name, output in outputs_onnx.items():
            print(f"  ✓ {name}: shape {output.shape}, dtype {output.dtype}")
    
    # ============================================================================
    print("\n\nStep 3: Export PTQ INT8 to ONNX")
    print("-" * 70)
    
    onnx_ptq_path = 'runs/ptq_model.onnx'
    export_ptq_to_onnx(model, calibration_data, onnx_ptq_path)
    
    # Verify
    print("Verifying PTQ ONNX inference...")
    outputs_ptq = verify_onnx_model(onnx_ptq_path, test_input)
    
    if outputs_ptq:
        for name, output in outputs_ptq.items():
            print(f"  ✓ {name}: shape {output.shape}, dtype {output.dtype}")
    
    # ============================================================================
    print("\n\nStep 4: Export QAT INT8 to ONNX")
    print("-" * 70)
    
    # Note: In a real scenario, you'd load a trained QAT model
    # For demo, we'll use the FP32 model (same export process)
    onnx_qat_path = 'runs/qat_model.onnx'
    export_qat_to_onnx(model, onnx_qat_path)
    
    # Verify
    print("Verifying QAT ONNX inference...")
    outputs_qat = verify_onnx_model(onnx_qat_path, test_input)
    
    if outputs_qat:
        for name, output in outputs_qat.items():
            print(f"  ✓ {name}: shape {output.shape}, dtype {output.dtype}")
    
    # ============================================================================
    print("\n\nStep 5: Compare ONNX Outputs (FP32 vs PTQ)")
    print("-" * 70)
    
    if outputs_onnx and outputs_ptq:
        logits_fp32 = outputs_onnx['logits'][0]
        logits_ptq = outputs_ptq['logits'][0]
        
        diff = (logits_fp32 - logits_ptq) ** 2
        mse = diff.mean()
        
        print(f"FP32 logits: {logits_fp32}")
        print(f"PTQ logits:  {logits_ptq}")
        print(f"MSE between outputs: {mse:.6f}")
        
        # Check if predictions are same
        pred_fp32 = logits_fp32.argmax()
        pred_ptq = logits_ptq.argmax()
        
        print(f"FP32 prediction: class {pred_fp32}")
        print(f"PTQ prediction:  class {pred_ptq}")
        print(f"✓ Predictions match: {pred_fp32 == pred_ptq}")
    
    # ============================================================================
    print("\n\nStep 6: TFLite Export (Optional)")
    print("-" * 70)
    
    try:
        print("Attempting TFLite export (requires tensorflow & onnx-tf)...")
        
        tflite_fp32_path = 'runs/fp32_model.tflite'
        success = pytorch_to_tflite_fp32(model, tflite_fp32_path)
        
        if success:
            print("✓ FP32 TFLite export successful")
            
            # Verify
            output = verify_tflite_model(tflite_fp32_path, test_input)
            if output is not None:
                print(f"  ✓ Inference successful: shape {output.shape}")
        else:
            print("⚠ TFLite export skipped (TensorFlow not available)")
            print("  Install with: pip install tensorflow onnx onnx-tf")
    
    except Exception as e:
        print(f"⚠ TFLite export skipped: {e}")
        print("  See docs/deployment_guide.md for setup instructions")
    
    # ============================================================================
    print("\n\nStep 7: File Sizes Summary")
    print("-" * 70)
    
    import os
    
    for path in [onnx_fp32_path, onnx_ptq_path, onnx_qat_path]:
        if os.path.exists(path):
            size_kb = os.path.getsize(path) / 1024
            name = Path(path).name
            print(f"{name:25s}: {size_kb:8.1f} KB")
    
    # ============================================================================
    print("\n\n" + "="*70)
    print("✅ EXPORT DEMO COMPLETE")
    print("="*70)
    
    print("\nNext Steps:")
    print("  1. Review generated ONNX models in runs/")
    print("  2. Deploy to your target platform:")
    print("     - Cloud/Server: Use ONNX Runtime")
    print("     - Mobile (iOS): Convert TFLite → CoreML")
    print("     - Mobile (Android): Use TFLite directly")
    print("     - Edge (RPi): Use ONNX Runtime + CPU")
    print("  3. See docs/deployment_guide.md for detailed instructions")
    
    print("\nModel Comparison:")
    print("  FP32:  Full precision, best accuracy, largest")
    print("  PTQ:   Post-training quantization, fast, smaller")
    print("  QAT:   Quantization-aware training, smallest, best for deployment")
    
    print("\n" + "="*70 + "\n")


if __name__ == '__main__':
    main()
