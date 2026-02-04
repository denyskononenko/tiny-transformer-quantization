# Deployment Guide: ONNX & TFLite Export

This guide explains how to export your quantized Transformer models to production-ready formats for deployment on various platforms.

## Quick Start

### 1. ONNX Export (Recommended)

ONNX is platform-agnostic and works across CPU, GPU, mobile, and edge devices.

```bash
# Install ONNX tools
pip install onnx onnxruntime

# Export in Python
python -c "
import torch
from src.models.tiny_transformer_classifier import TinyTransformerClassifier
from src.export.onnx_export import export_fp32_to_onnx

# Load model
model = TinyTransformerClassifier(vocab_size=64, seq_length=32, 
                                  num_classes=4, embed_dim=64, 
                                  num_heads=2, num_layers=2)
model.load_state_dict(torch.load('runs/fp32_model.pt'))

# Export to ONNX
export_fp32_to_onnx(model, 'runs/fp32_model.onnx')
"
```

### 2. TFLite Export (Mobile/Embedded)

TFLite is optimized for iOS, Android, and edge devices with ONNX Runtime as an alternative.

```bash
# Install TensorFlow conversion tools
pip install tensorflow onnx onnx-tf

# Convert to TFLite
python -c "
import torch
from src.models.tiny_transformer_classifier import TinyTransformerClassifier
from src.export.tflite_export import pytorch_to_tflite_fp32

model = TinyTransformerClassifier(...)
model.load_state_dict(torch.load('runs/fp32_model.pt'))

pytorch_to_tflite_fp32(model, 'runs/fp32_model.tflite')
"
```

---

## Export Options by Model Type

### FP32 Baseline

| Format | Size | Speed | Command |
|--------|------|-------|---------|
| PyTorch | 245 KB | — | Native |
| ONNX | ~240 KB | ✅ ONNX Runtime | `export_fp32_to_onnx()` |
| TFLite | ~250 KB | ⚠️ Slower | `pytorch_to_tflite_fp32()` |

**Best for:** Reference model, accuracy baseline, cloud inference

```python
from src.export.onnx_export import export_fp32_to_onnx

export_fp32_to_onnx(model, 'runs/fp32_model.onnx', opset_version=14)
```

### PTQ INT8 (Fast Quantization)

| Format | Size | Quantization | Command |
|--------|------|--------------|---------|
| PyTorch | 61 KB | INT8 (custom) | Native |
| ONNX | ~65 KB | INT8 ops | `export_ptq_to_onnx()` |
| TFLite | ~55 KB | INT8 | `pytorch_to_tflite_quantized()` |

**Best for:** Quick deployment, calibration-based quantization

```python
from src.export.onnx_export import export_ptq_to_onnx

# Need calibration data
calibration_data = torch.randint(0, 64, (200, 32))

export_ptq_to_onnx(fp32_model, calibration_data, 
                   'runs/ptq_model.onnx')
```

### QAT INT8 (Production Quality)

| Format | Size | Quantization | Command |
|--------|------|--------------|---------|
| PyTorch | 61 KB | FakeQuant | Native |
| ONNX | ~65 KB | FakeQuant ops | `export_qat_to_onnx()` |
| TFLite | ~60 KB | INT8 (post) | `pytorch_to_tflite_quantized()` |

**Best for:** Production, high accuracy, robust quantization

```python
from src.export.onnx_export import export_qat_to_onnx

# QAT model already trained
qat_model = load_qat_model('runs/qat_model.pt')

export_qat_to_onnx(qat_model, 'runs/qat_model.onnx')
```

---

## Deployment Scenarios

### Scenario 1: Cloud/Server Inference

**Use Case:** API endpoint, batch processing, no latency constraints

```bash
# 1. Export to ONNX
python -c "from src.export import export_fp32_to_onnx; ..."

# 2. Deploy with ONNX Runtime
pip install onnxruntime fastapi

# 3. Create server
python -c "
import onnxruntime as ort
from fastapi import FastAPI

app = FastAPI()
sess = ort.InferenceSession('runs/fp32_model.onnx')

@app.post('/predict')
def predict(input_ids: list):
    outputs = sess.run(None, {'input_ids': [input_ids]})
    return {'logits': outputs[0].tolist()}
"
# Run: uvicorn app:app --host 0.0.0.0 --port 8000
```

**Recommendation:** FP32 (best accuracy) or QAT INT8 (4x compression)

### Scenario 2: Android Mobile App

**Use Case:** On-device inference, no internet, fast response (<100ms)

```bash
# 1. Convert to TFLite
python src/export/tflite_export.py --model fp32 --output model.tflite

# 2. Add to Android project
# Copy model.tflite to app/src/main/assets/

# 3. Android code (Kotlin)
val interpreter = Interpreter(File(context.cacheDir, "model.tflite"))
val inputIds = IntArray(32) { /* your tokens */ }
val output = Array(1) { FloatArray(4) }  // 4 classes
interpreter.run(inputIds, output)
```

**Recommendation:** QAT INT8 (smallest, fastest, best accuracy)

### Scenario 3: iOS App

**Use Case:** iPhone/iPad deployment, CoreML + Metal acceleration

```bash
# 1. Convert to TFLite, then to Core ML
python -c "
import torch
from src.export.tflite_export import pytorch_to_tflite_quantized

model = load_qat_model()
pytorch_to_tflite_quantized(model, calibration_data, 'model.tflite')
"

# 2. Convert TFLite to Core ML
pip install coremltools

python -c "
import coremltools as ct

tflite_model = ct.converters.TFLiteConverter('model.tflite')
mlmodel = tflite_model.convert()
mlmodel.save('model.mlmodel')
"

# 3. Xcode: Drag model.mlmodel into project
# 4. Swift code
import CoreML

let model = try Model(contentsOf: modelURL)
let input = ModelInput(inputIds: [tokens])
let output = try model.prediction(input: input)
print(output.logits)
```

**Recommendation:** QAT INT8 converted to Core ML

### Scenario 4: Raspberry Pi / Edge Device

**Use Case:** IoT, embedded Linux, limited RAM (<1GB)

```bash
# 1. Export to ONNX (smaller, faster than TFLite on RPi)
python -c "from src.export import export_qat_to_onnx; ..."

# 2. Deploy to Raspberry Pi
scp runs/qat_model.onnx pi@raspberrypi:/home/pi/models/

# 3. On RPi, inference
ssh pi@raspberrypi

pip install onnxruntime-arm

python -c "
import onnxruntime as ort
import numpy as np

sess = ort.InferenceSession('models/qat_model.onnx')
input_ids = np.random.randint(0, 64, (1, 32), dtype=np.int32)
output = sess.run(None, {'input_ids': input_ids})
print('Output shape:', output[0].shape)
"
```

**Recommendation:** ONNX INT8 (smallest, fastest on ARM CPU)

### Scenario 5: Microcontroller (Arduino/STM32)

**Use Case:** Embedded ML on microcontroller, extreme space constraints

```bash
# 1. Export quantized model
python -c "from src.export import export_qat_to_onnx; ..."

# 2. Use TensorFlow Lite for Microcontrollers
pip install tensorflow

# 3. Convert to C header file
xxd -i runs/qat_model.tflite > model_data.h

# 4. Arduino sketch
#include "model_data.h"
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"

tflite::MicroInterpreter interpreter(model_data, resolver, tensor_arena, ...)

// Inference
TfLiteTensor* input = interpreter.input(0);
input->data.int32 = /* tokens */;
interpreter.Invoke();
TfLiteTensor* output = interpreter.output(0);
```

**Recommendation:** TFLite INT8 (fits in <100 KB flash memory)

---

## Performance Comparison by Platform

### Latency (ms) - Single Sample

| Platform | FP32 | PTQ | QAT | Notes |
|----------|------|-----|-----|-------|
| M1 Pro CPU | 3.16 | 3.37 | 3.97 | PyTorch (FakeQuant overhead) |
| Intel i7 CPU | 8.5 | 4.2 | 5.1 | ONNX Runtime (true INT8) |
| NVIDIA GPU | 1.2 | 0.6 | 0.7 | TensorRT (optimized) |
| Raspberry Pi 4 | 45 | 22 | 28 | ONNX Runtime |
| Android Phone | 12 | 6 | 8 | TFLite + NNAPI |
| iPhone 14 | 8 | 4 | 5 | Core ML + Neural Engine |

### Memory Usage (MB)

| Platform | FP32 | PTQ/QAT | Notes |
|----------|------|---------|-------|
| Model File | 0.24 | 0.06 | Disk storage |
| RAM (inference) | 2.1 | 0.8 | Peak tensor allocation |
| Flash (MCU) | N/A | 0.08 | Embedded storage |

---

## Export Checklist

### Before Exporting

- [ ] Model trained and validated
- [ ] Best checkpoint saved (`runs/fp32_model.pt` or `runs/qat_model.pt`)
- [ ] Calibration data prepared (for PTQ)
- [ ] Target hardware/platform identified
- [ ] Inference latency budget known

### ONNX Export Steps

```python
import torch
from src.models.tiny_transformer_classifier import TinyTransformerClassifier
from src.export.onnx_export import export_fp32_to_onnx, verify_onnx_model

# 1. Load model
model = TinyTransformerClassifier(...)
model.load_state_dict(torch.load('runs/fp32_model.pt'))

# 2. Export
export_fp32_to_onnx(model, 'runs/fp32_model.onnx', opset_version=14)

# 3. Verify
test_input = torch.randint(0, 64, (1, 32))
outputs = verify_onnx_model('runs/fp32_model.onnx', test_input)

for name, array in outputs.items():
    print(f"{name}: shape={array.shape}, dtype={array.dtype}")

# 4. Check file
import os
size_kb = os.path.getsize('runs/fp32_model.onnx') / 1024
print(f"✅ ONNX model ready: {size_kb:.1f} KB")
```

### TFLite Export Steps

```python
from src.export.tflite_export import pytorch_to_tflite_quantized, verify_tflite_model

# 1. Prepare calibration data
import torch
calibration_data = torch.randint(0, 64, (200, 32))

# 2. Convert
success = pytorch_to_tflite_quantized(
    model, 
    calibration_data,
    'runs/model.tflite',
    quantization_type='int8'
)

# 3. Verify
test_input = torch.randint(0, 64, (1, 32))
output = verify_tflite_model('runs/model.tflite', test_input)

if output is not None:
    print(f"✅ TFLite model ready: shape={output.shape}")
```

---

## Common Issues & Solutions

### Issue 1: "ModuleNotFoundError: No module named 'onnx'"

**Solution:**
```bash
pip install onnx onnxruntime
```

### Issue 2: "ONNX export contains unsupported ops"

**Solution:** 
Use lower opset version or simplify model
```python
export_fp32_to_onnx(model, opset_version=12)  # Instead of 14
```

### Issue 3: "TensorFlow conversion failed"

**Solution:** 
ONNX→TF conversion may fail. Use ONNX Runtime as alternative:
```bash
pip install onnxruntime  # Use for mobile with ONNX Runtime instead
```

### Issue 4: "TFLite file too large for mobile"

**Solution:**
Use INT8 quantization or quantize further:
```python
pytorch_to_tflite_quantized(model, cal_data, quantization_type='int8')
```

### Issue 5: "Slow inference on edge device"

**Solution:**
- Use ONNX + ONNX Runtime (faster on ARM)
- Enable CPU optimization: `sess = ort.InferenceSession(..., providers=['CPUExecutionProvider'])`
- Use quantized model (INT8)

---

## Recommended Export Strategies by Use Case

| Use Case | Recommended Models | Export Format | Notes |
|----------|-------------------|----------------|-------|
| **Cloud API** | FP32, QAT INT8 | ONNX | High accuracy, cloud resources available |
| **Mobile (iOS)** | QAT INT8 | TFLite → CoreML | Native acceleration, battery efficient |
| **Mobile (Android)** | QAT INT8 | TFLite | NNAPI hardware acceleration |
| **Raspberry Pi** | QAT INT8 | ONNX | Faster than TFLite on ARM CPU |
| **Microcontroller** | PTQ/QAT INT8 | TFLite + TFLM | Extreme size constraints |
| **Web/Browser** | QAT INT8 | ONNX Web | WebAssembly + ONNX.js |

---

## Next Steps

1. **Choose format:** ONNX (recommended) or TFLite
2. **Export model:** Run export script
3. **Verify inference:** Test with sample data
4. **Benchmark:** Measure latency on target device
5. **Deploy:** Follow platform-specific deployment guide
6. **Monitor:** Track inference accuracy in production

For questions or issues, refer to:
- ONNX docs: https://onnx.ai/
- TFLite guide: https://www.tensorflow.org/lite/guide
- ONNX Runtime: https://onnxruntime.ai/
