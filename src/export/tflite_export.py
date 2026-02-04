#!/usr/bin/env python3
"""
PyTorch Lite (TFLite) Export Module

Exports quantized Transformer models to TensorFlow Lite format
for mobile and embedded deployment on iOS, Android, and Edge devices.

Conversion path: PyTorch → ONNX → TensorFlow → TFLite

Note: TFLite is optimized for mobile/edge. For CPU deployment, ONNX Runtime
may be more efficient. For mobile, TFLite + XNNPACK provides best performance.

Supported quantization schemes:
- Dynamic range quantization (lighter, faster conversion)
- Full integer quantization (better accuracy, requires calibration data)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__) + '/../..')

import torch
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
import warnings

from src.models.tiny_transformer_classifier import TinyTransformerClassifier
from src.quant.ptq import quantize_model_ptq


def pytorch_to_tflite_fp32(
    model: TinyTransformerClassifier,
    output_path: str = 'runs/fp32_model.tflite',
    verbose: bool = True
) -> bool:
    """
    Convert FP32 PyTorch model to TensorFlow Lite format.
    
    Conversion pipeline:
    1. PyTorch model
    2. Export to ONNX
    3. Convert ONNX to TensorFlow SavedModel
    4. Convert SavedModel to TFLite
    
    Args:
        model: TinyTransformerClassifier instance
        output_path: Path to save .tflite file
        verbose: Print conversion details
        
    Returns:
        True if successful, False otherwise
    """
    try:
        import tensorflow as tf
        import onnx
        import onnx_tf.backend
    except ImportError:
        print("❌ Required packages not installed:")
        print("   pip install tensorflow onnx onnx-tf")
        return False
    
    model.eval()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Export to ONNX (intermediate format)
    onnx_path = output_path.with_suffix('.onnx')
    
    try:
        batch_size = 1
        seq_length = model.seq_len
        vocab_size = model.vocab_size
        dummy_input = torch.randint(0, vocab_size, (batch_size, seq_length))
        
        torch.onnx.export(
            model, (dummy_input,), str(onnx_path),
            input_names=['input_ids'],
            output_names=['logits'],
            opset_version=12,
            do_constant_folding=True,
            verbose=False
        )
        
        if verbose:
            print(f"   ✅ Step 1: Exported to ONNX ({onnx_path.stat().st_size / 1024:.1f} KB)")
    except Exception as e:
        print(f"❌ ONNX export failed: {e}")
        return False
    
    # Step 2: Convert ONNX to TensorFlow SavedModel
    try:
        onnx_model = onnx.load(str(onnx_path))
        onnx.checker.check_model(onnx_model)
        
        tf_model = onnx_tf.backend.prepare(onnx_model)
        saved_model_path = output_path.with_stem(output_path.stem + '_tf_model')
        tf_model.export_graph(str(saved_model_path))
        
        if verbose:
            print(f"   ✅ Step 2: Converted to TensorFlow SavedModel ({saved_model_path})")
    except Exception as e:
        print(f"❌ ONNX→TF conversion failed: {e}")
        print("   Reason: onnx-tf may have compatibility issues with certain ops")
        print("   Alternative: Use tf.lite.TFLiteConverter with PyTorch→TF direct conversion")
        return False
    
    # Step 3: Convert TensorFlow SavedModel to TFLite
    try:
        converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_path))
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS
        ]
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        tflite_model = converter.convert()
        
        with open(output_path, 'wb') as f:
            f.write(tflite_model)
        
        if verbose:
            file_size_kb = output_path.stat().st_size / 1024
            print(f"  ✅ Step 3: Converted to TFLite")
            print(f"\n✅ FP32 Model converted to TFLite")
            print(f"   Path: {output_path}")
            print(f"   Size: {file_size_kb:.1f} KB")
            
        # Cleanup ONNX and SavedModel
        import shutil
        os.remove(onnx_path)
        shutil.rmtree(saved_model_path, ignore_errors=True)
        
        return True
        
    except Exception as e:
        print(f"❌ TF→TFLite conversion failed: {e}")
        return False


def pytorch_to_tflite_quantized(
    model: TinyTransformerClassifier,
    calibration_data: torch.Tensor,
    output_path: str = 'runs/ptq_model.tflite',
    quantization_type: str = 'int8',  # 'int8' or 'dynamic'
    verbose: bool = True
) -> bool:
    """
    Convert quantized PyTorch model to TFLite with integer quantization.
    
    Args:
        model: TinyTransformerClassifier instance
        calibration_data: Tensor of shape (N, seq_length) for quantization
        output_path: Path to save .tflite file
        quantization_type: 'int8' (full) or 'dynamic' (faster conversion)
        verbose: Print conversion details
        
    Returns:
        True if successful, False otherwise
    """
    try:
        import tensorflow as tf
        import onnx
        import onnx_tf.backend
    except ImportError:
        print("❌ Required packages not installed:")
        print("   pip install tensorflow onnx onnx-tf")
        return False
    
    model.eval()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if verbose:
        print(f"Converting quantized model to TFLite ({quantization_type})...")
    
    # Step 1: Export quantized model to ONNX
    onnx_path = output_path.with_suffix('.onnx')
    
    try:
        batch_size = 1
        seq_length = model.seq_len
        vocab_size = model.vocab_size
        dummy_input = torch.randint(0, vocab_size, (batch_size, seq_length))
        
        torch.onnx.export(
            model, (dummy_input,), str(onnx_path),
            input_names=['input_ids'],
            output_names=['logits'],
            opset_version=12,
            do_constant_folding=True,
            verbose=False
        )
        
        if verbose:
            print(f"   ✅ Step 1: Exported quantized model to ONNX")
    except Exception as e:
        print(f"❌ ONNX export failed: {e}")
        return False
    
    # Step 2: Convert ONNX to TensorFlow
    try:
        onnx_model = onnx.load(str(onnx_path))
        onnx.checker.check_model(onnx_model)
        
        tf_model = onnx_tf.backend.prepare(onnx_model)
        saved_model_path = output_path.with_stem(output_path.stem + '_tf_model')
        tf_model.export_graph(str(saved_model_path))
        
        if verbose:
            print(f"   ✅ Step 2: Converted to TensorFlow SavedModel")
    except Exception as e:
        print(f"❌ ONNX→TF conversion failed: {e}")
        return False
    
    # Step 3: Convert with quantization
    try:
        converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_path))
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS
        ]
        
        if quantization_type == 'int8':
            # Full integer quantization
            def representative_data_gen():
                """Generator for calibration data."""
                for i in range(0, len(calibration_data), 32):
                    batch = calibration_data[i:i+32].numpy()
                    yield [batch.astype(np.int32)]
            
            converter.representative_dataset = representative_data_gen
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_ops = [
                tf.lite.OpsSet.TFLITE_BUILTINS_INT8
            ]
            converter.inference_input_type = tf.int8
            converter.inference_output_type = tf.float32
            
        elif quantization_type == 'dynamic':
            # Dynamic range quantization (faster)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        tflite_model = converter.convert()
        
        with open(output_path, 'wb') as f:
            f.write(tflite_model)
        
        if verbose:
            file_size_kb = output_path.stat().st_size / 1024
            print(f"  ✅ Step 3: Converted to TFLite with {quantization_type} quantization")
            print(f"\n✅ Quantized model converted to TFLite")
            print(f"   Path: {output_path}")
            print(f"   Size: {file_size_kb:.1f} KB")
            print(f"   Quantization: {quantization_type}")
            print(f"   Calibration samples: {len(calibration_data)}")
        
        # Cleanup
        import shutil
        os.remove(onnx_path)
        shutil.rmtree(saved_model_path, ignore_errors=True)
        
        return True
        
    except Exception as e:
        print(f"❌ Quantization conversion failed: {e}")
        return False


def verify_tflite_model(tflite_path: str, test_input: torch.Tensor) -> Optional[np.ndarray]:
    """
    Verify TFLite model inference.
    
    Args:
        tflite_path: Path to .tflite model file
        test_input: Test input tensor of shape (batch_size, seq_length)
        
    Returns:
        Output array if successful, None otherwise
    """
    try:
        import tensorflow as tf
    except ImportError:
        print("❌ tensorflow not installed. Install with: pip install tensorflow")
        return None
    
    try:
        # Load TFLite model
        interpreter = tf.lite.Interpreter(model_path=tflite_path)
        interpreter.allocate_tensors()
        
        # Get input/output details
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        # Prepare input
        input_data = test_input.numpy().astype(input_details[0]['dtype'])
        interpreter.set_tensor(input_details[0]['index'], input_data)
        
        # Run inference
        interpreter.invoke()
        
        # Get output
        output = interpreter.get_tensor(output_details[0]['index'])
        
        return output
        
    except Exception as e:
        print(f"❌ TFLite inference failed: {e}")
        return None


if __name__ == '__main__':
    print("\n" + "="*70)
    print("PYTORCH LITE EXPORT MODULE - USAGE EXAMPLES")
    print("="*70 + "\n")
    
    print("Note: PyTorch Lite (TFLite) requires TensorFlow conversion")
    print("Conversion path: PyTorch → ONNX → TensorFlow → TFLite\n")
    
    print("Example 1: Convert FP32 Model to TFLite")
    print("-" * 70)
    print("""
    from src.models.tiny_transformer_classifier import TinyTransformerClassifier
    from src.export.tflite_export import pytorch_to_tflite_fp32
    
    # Load FP32 model
    model = TinyTransformerClassifier(...)
    model.load_state_dict(torch.load('runs/fp32_model.pt'))
    
    # Convert to TFLite
    success = pytorch_to_tflite_fp32(
        model, 
        output_path='runs/fp32_model.tflite'
    )
    """)
    
    print("\nExample 2: Convert Quantized Model to TFLite")
    print("-" * 70)
    print("""
    from src.export.tflite_export import pytorch_to_tflite_quantized
    
    # Load model and calibration data
    model = TinyTransformerClassifier(...)
    model.load_state_dict(torch.load('runs/fp32_model.pt'))
    
    calibration_data = torch.randint(0, 64, (200, 32))
    
    # Convert quantized model
    success = pytorch_to_tflite_quantized(
        model,
        calibration_data,
        output_path='runs/ptq_model.tflite',
        quantization_type='int8'
    )
    """)
    
    print("\nExample 3: Verify TFLite Model")
    print("-" * 70)
    print("""
    from src.export.tflite_export import verify_tflite_model
    
    test_input = torch.randint(0, 64, (1, 32))
    output = verify_tflite_model('runs/fp32_model.tflite', test_input)
    
    if output is not None:
        print(f"TFLite inference output shape: {output.shape}")
        print(f"Output dtype: {output.dtype}")
    """)
    
    print("\nTFLite Deployment Options:")
    print("-" * 70)
    print("""
    1. Mobile (Android):
       - Copy .tflite file to Android assets
       - Use TensorFlow Lite Android SDK
       - Inference with gpu_delegate for faster compute
    
    2. Mobile (iOS):
       - Use CocoaPods: TensorFlowLiteSwift
       - Load model: MLModel(contentsOf: modelURL)
       - Optimize with CoreML + Metal acceleration
    
    3. Raspberry Pi / Edge:
       - Install: pip install tensorflow
       - Run inference locally with CPU or Coral TPU
       - 4x quantized models fit in ~64 KB RAM
    
    4. Embedded (RISC-V / ARM Cortex-M):
       - Use TensorFlow Lite for Microcontrollers (TFLM)
       - Compile for target architecture
       - <100 KB footprint for quantized model
    
    5. Server-side TFLite:
       - TensorFlow Serving with TFLite backend
       - Lightweight inference server
       - Better latency than full TensorFlow
    """)
    
    print("\nAlternatives to TFLite:")
    print("-" * 70)
    print("""
    For mobile/edge deployment, consider:
    
    1. ONNX Runtime (more portable, better performance):
       pip install onnxruntime
       - Supports Android, iOS, Web, Edge devices
       - Better CPU performance than TFLite
       - Single format for all platforms
    
    2. Core ML (iOS only, fastest):
       - Native iOS acceleration with Metal/Neural Engine
       - Convert: .pt → .onnx → .mlmodel
       - Requires macOS + Xcode
    
    3. TNNVM / TVM:
       - Compile to multiple backends (CUDA, ARM, WASM)
       - Optimizations: graph-level, operator fusion
       - Best for custom hardware
    """)
    
    print("\nInstallation Guide:")
    print("-" * 70)
    print("""
    For ONNX export (recommended):
    pip install torch onnx onnxruntime
    
    For TFLite conversion:
    pip install tensorflow onnx onnx-tf
    
    Optional (for mobile):
    pip install tensorflow-lite  # Lightweight TFLite interpreter
    """)
    
    print("\n" + "="*70 + "\n")
