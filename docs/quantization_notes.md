# Quantization Notes

## Overview

This document explains the quantization techniques implemented in this project: post-training quantization (PTQ) and quantization-aware training (QAT).

## Why Quantization?

Quantization converts floating-point models to lower-precision representations (e.g., FP32 → INT8), enabling:

1. **Reduced Memory Footprint:** 4x smaller models (61 KB vs. 245 KB)
2. **Faster Inference:** Integer arithmetic is cheaper than floating-point
3. **Lower Power Consumption:** Fewer memory accesses and simpler compute
4. **Embedded Deployment:** Fits on microcontrollers with limited RAM (e.g., 256 KB)

## Quantization Fundamentals

### Min-Max Quantization (Affine)

To quantize a floating-point value $x \in [x_{\min}, x_{\max}]$ to INT8 $\in [-128, 127]$:

$$\text{scale} = \frac{x_{\max} - x_{\min}}{255}$$

$$\text{zero\_point} = -128 - \frac{x_{\min}}{\text{scale}}$$

$$x_{\text{quantized}} = \text{round}\left(\frac{x}{\text{scale}} + \text{zero\_point}\right) \in [-128, 127]$$

$$x_{\text{dequantized}} = (x_{\text{quantized}} - \text{zero\_point}) \times \text{scale}$$

### Symmetric vs. Asymmetric

- **Symmetric:** $\text{zero\_point} = 0$; assumes $x \in [-|x_{\max}|, |x_{\max}|]$
- **Asymmetric:** Full range $[x_{\min}, x_{\max}]$; tighter fit but requires storing zero_point

**This project uses asymmetric quantization** for weights and activations.

## Post-Training Quantization (PTQ)

### Concept

Quantize a **pre-trained FP32 model** without retraining:

1. **Calibration:** Collect min/max statistics on representative data
2. **Quantize:** Apply quantization scheme to weights and activations
3. **Evaluate:** Measure accuracy drop and speedup

### Advantages

- ✅ **Fast:** No retraining required (minutes vs. hours)
- ✅ **Simple:** Minimal code changes
- ❌ Potential accuracy loss due to fixed quantization ranges

### Implementation in This Project

```python
from src.quant.ptq import quantize_model_ptq

# Load trained FP32 model
model_fp32 = TinyTransformerClassifier(...)
model_fp32.load_state_dict(torch.load("runs/fp32_model.pt"))

# Create calibration loader
calibration_loader = DataLoader(calibration_data, batch_size=32)

# Apply PTQ
model_int8 = quantize_model_ptq(model_fp32, calibration_loader)

# Evaluate
accuracy = evaluate(model_int8, test_loader)
```

### Calibration Strategy

For each Linear/Embedding layer:

1. **Collect statistics:**
   - Forward pass with calibration dataset
   - Track min/max of weights and activations
2. **Compute scale:**
   - Per-layer, symmetric or asymmetric
3. **Apply quantization:**
   - Store weights as INT8
   - Keep activations quantized on-the-fly

### Handling Distribution Shift

**Scenario:** Train on "easy" mode, test on "hard" mode.

**Mitigation:**
- Calibrate on data that resembles test distribution
- Use histogram-based methods (percentile clipping) instead of min/max extremes
- Consider ensemble calibration over multiple difficulty levels

## Quantization-Aware Training (QAT)

### Concept

Train with **fake quantization** to learn quantization-robust weights:

1. Replace Linear/Embedding with fake-quant modules
2. Forward: weights → quantize-dequantize → compute (simulates INT8)
3. Backward: gradients flow through dequantization; FP32 weights updated
4. Result: FP32 weights that, when quantized, perform well

### Advantages

- ✅ **Accuracy recovery:** Often recovers 90–99% of PTQ loss
- ✅ **Adaptive:** Learns to work within quantization constraints
- ❌ Requires full training pipeline (more time/compute)

### Implementation in This Project

#### FakeQuantLinear

```python
class FakeQuantLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.register_buffer("weight_scale", torch.tensor(1.0))
        self.register_buffer("weight_zero_point", torch.tensor(0.0))

    def fake_quantize_weight(self, x):
        x_q = round(x / scale + zero_point)
        x_q = clamp(x_q, -128, 127)
        x_dq = (x_q - zero_point) * scale
        return x_dq

    def forward(self, x):
        weight_q = self.fake_quantize_weight(self.linear.weight)
        return F.linear(x, weight_q, self.linear.bias)
```

#### Training Loop

```python
model_qat = convert_to_qat_model(model_fp32)
optimizer = optim.Adam(model_qat.parameters(), lr=0.001)

for epoch in range(num_epochs):
    for tokens, labels in train_loader:
        logits, loss = model_qat(tokens, labels)
        loss.backward()
        optimizer.step()
```

**Key insight:** The linear layer's weights are FP32 and updated via gradient descent, but the forward pass simulates INT8 quantization. This teaches the model to tolerate quantization noise.

## Design Choices in This Project

### 1. LayerNorm (LN) Stays FP32

**Why?**
- LayerNorm involves normalization and scaling; quantization hurts numerical stability
- LayerNorm has few parameters (~128 bytes for this model)
- FP32 LayerNorm cost is negligible compared to benefits

### 2. Pre-LN Architecture

**Why Pre-LN (over Post-LN)?**
- More stable gradients during QAT training
- Easier to quantize without accuracy loss

```
Pre-LN: x = x + attn(LN(x))      ← Preferred for QAT
Post-LN: x = LN(x + attn(x))     ← Less stable when quantized
```

### 3. Mean Pooling

**Why mean pooling (over learnable/attention pooling)?**
- Quantization-friendly: simple averaging, no learned parameters
- Robust to activation quantization
- Interpretable and reproducible

### 4. Symmetric Weight Quantization

**Why symmetric for weights?**
- Weights are typically zero-centered (post-training)
- Simpler to implement
- No asymmetry issues with symmetric activation distributions

## Calibration Sensitivity

### Easy → Easy (Matched Distribution)

Calibrate and test on similar "easy" data:

```
PTQ Accuracy: 94–95% (minimal drop from FP32)
QAT Accuracy: >95% (recovery via training)
```

### Easy → Hard (Distribution Shift)

Calibrate on "easy", test on "hard":

```
PTQ Accuracy: 80–85% (significant drop due to OOD)
QAT Accuracy: 87–92% (learns hard-mode features)
```

**Recommendation:** For robust calibration, include representative hard samples in calibration set.

## Benchmarking Notes

### Latency Measurement

```python
from src.bench.latency_cpu import benchmark_latency

results = benchmark_latency(model, test_loader, n_runs=20)
# Runs model 20 times, discards first 2 (warmup)
# Reports: mean, median, std, min, max latency
```

**Expected on CPU (B=32, T=32, C=64):**
- FP32: 20–40 ms
- INT8: 15–35 ms (sometimes similar or slightly slower due to overhead)

### Why INT8 Latency May Not Improve on CPU?

- CPU integer instructions are not always faster than FP32
- Memory bandwidth not fully utilized (INT8 requires more logic overhead)
- GPU or specialized hardware (e.g., ARM NEON, x86 AVX-512) shows bigger speedups

## Future Improvements

### Dynamic Quantization

Instead of per-layer, use **per-channel quantization** (different scale for each output channel). Typically improves accuracy by 1–3% with minimal computational overhead.

### Mixed-Precision QAT

- Quantize early layers to INT8 (higher tolerance to noise)
- Keep attention to FP16 (sensitive to quantization)
- Keep final layers in FP32 (high-precision needed)

### Int4 Quantization

Extend to 4-bit quantization for 8x compression at cost of accuracy.

### Knowledge Distillation

Train INT8 model with FP32 teacher to recover accuracy loss:

$$\mathcal{L} = \alpha \cdot \mathcal{L}_{\text{CE}} + (1-\alpha) \cdot \mathcal{L}_{\text{KD}}$$

where $\mathcal{L}_{\text{KD}} = \text{KL}(\text{student logits}, \text{teacher logits})$.

## References

- **Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference** (Jacob et al., CVPR 2018)
- **Quantization-Aware Training** (PyTorch official docs)
- **Post-Training Quantization** (TensorRT, TVM documentation)

---

**Key Takeaway:** PTQ is fast but can lose accuracy; QAT recovers accuracy at training cost. For embedded deployment, choose based on your latency/accuracy trade-off.
