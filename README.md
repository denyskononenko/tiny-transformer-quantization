# Tiny Transformer INT8 Quantization — Pattern-in-Noise Classifier

## Overview

This repository implements a compact Transformer encoder classifier for a synthetic "pattern-in-noise" sequence classification task. The project demonstrates quantization techniques (post-training quantization and quantization-aware training) relevant to embedded ML inference on resource-constrained devices (MCUs, edge processors).

**Key Features:**
- Minimal, self-contained dataset generation (no external data required)
- Tiny Transformer encoder with ~60K parameters
- Quantization workflows: FP32 → PTQ INT8 → QAT INT8
- Embedded-focused metrics: model size, CPU latency, activation memory proxy
- Reproducible, deterministic training with clear CLI configuration

## Quick Start

### Installation

```bash
cd tiny-transformer-quantization
pip install -r requirements.txt
```

### Training (FP32 Baseline)

```bash
python src/train/train_fp32.py \
  --n-samples 2000 \
  --epochs 10 \
  --batch-size 32 \
  --lr 0.001 \
  --seed 42
```

Expected output: **Test accuracy > 95%** on easy mode within minutes on CPU.

### Post-Training Quantization (PTQ)

*(Implementation in progress; currently benchmarking framework)*

### Quantization-Aware Training (QAT)

```bash
python src/train/train_qat.py \
  --n-samples 2000 \
  --epochs 10 \
  --fp32-model-path runs/fp32_model.pt \
  --seed 42
```

### Benchmarking

Model size and latency reports are generated automatically during training. View results:

```bash
cat runs/fp32_results.json
cat runs/qat_results.json
```

## Project Structure

```
tiny-transformer-quantization/
  ├── README.md                          # This file
  ├── requirements.txt                   # Python dependencies
  ├── docs/
  │   ├── problem_statement.md           # Problem definition and dataset spec
  │   ├── quantization_notes.md          # Quantization theory and implementation
  │   └── results_summary.md             # Experimental results table
  ├── src/
  │   ├── data/
  │   │   └── pattern_dataset.py         # PatternInNoiseDataset and splitting
  │   ├── models/
  │   │   └── tiny_transformer_classifier.py  # TinyTransformerClassifier (Pre-LN)
  │   ├── train/
  │   │   ├── train_fp32.py              # FP32 baseline training
  │   │   ├── train_qat.py               # QAT training pipeline
  │   │   └── eval.py                    # Evaluation utilities
  │   ├── quant/
  │   │   ├── ptq.py                     # Post-training quantization
  │   │   └── qat_utils.py               # Fake quantization for QAT
  │   └── bench/
  │       ├── latency_cpu.py             # Latency benchmarking
  │       └── model_size.py              # Model size reporting
  ├── notebooks/                          # (Optional) Jupyter notebooks
  ├── tests/                              # (Optional) Unit tests
  └── runs/                               # Output directory (results, checkpoints)
```

## Dataset: Pattern-in-Noise Sequence Classification

### Problem Definition

Given a sequence of tokens of length $T=32$ drawn from a vocabulary $V=64$, classify which of $K=4$ classes it belongs to:

- **Classes 0–2**: Each has a distinctive token pattern inserted at a random position
  - Class 0 pattern: [3, 11, 3]
  - Class 1 pattern: [7, 19, 7]
  - Class 2 pattern: [5, 23, 5]
- **Class 3**: "No pattern" — purely random tokens

### Difficulty Modes

- **Easy**: `p_distract=0.0` — patterns are unique and easy to detect
- **Hard**: `p_distract=0.1` — 10% of tokens are randomly replaced with pattern tokens, creating confusion

### Example

```python
from src.data.pattern_dataset import PatternInNoiseDataset

# Easy mode
dataset_easy = PatternInNoiseDataset(
    n_samples=2000,
    vocab_size=64,
    seq_len=32,
    n_classes=4,
    p_distract=0.0,
    seed=42
)

# Hard mode (for calibration robustness testing)
dataset_hard = PatternInNoiseDataset(
    n_samples=2000,
    vocab_size=64,
    seq_len=32,
    n_classes=4,
    p_distract=0.1,
    seed=42
)
```

## Model: Tiny Transformer Encoder Classifier

### Architecture

```
TokenEmbedding (vocab_size=64, embed_dim=64)
  ↓
PositionalEmbedding (seq_len=32, embed_dim=64)
  ↓
TransformerBlock (x2)
  ├─ LayerNorm → MultiHeadAttention (2 heads) → Residual
  └─ LayerNorm → FFN (ReLU, ratio=4) → Residual
  ↓
LayerNorm
  ↓
MeanPooling (over sequence dimension)
  ↓
ClassificationHead (Linear 64 → 4)
```

### Key Design Choices

- **Pre-LN** (LayerNorm before attention/FFN): More stable for quantization
- **No causal masking**: Bidirectional attention (encoder, not decoder)
- **Mean pooling**: Simple and quantization-friendly compared to learnable pooling
- **Small size**: ~60K parameters for embedded demo (trades accuracy for deployment feasibility)

### Configuration

```python
from src.models.tiny_transformer_classifier import TinyTransformerClassifier

model = TinyTransformerClassifier(
    vocab_size=64,
    seq_len=32,
    n_classes=4,
    embed_dim=64,      # Can reduce to 32 for ultra-tiny
    num_heads=2,
    num_layers=2,
    mlp_ratio=4,
    dropout=0.1
)
```

## Quantization Workflows

### 1. FP32 Baseline

Train the model in full precision:

```bash
python src/train/train_fp32.py --epochs 10
```

**Output:**
- `runs/fp32_model.pt`: Trained FP32 weights
- `runs/fp32_results.json`: Training curves and final accuracy

### 2. Post-Training Quantization (PTQ)

Quantize a trained FP32 model using calibration:

```python
from src.quant.ptq import quantize_model_ptq
from torch.utils.data import DataLoader

# Load FP32 model
model_fp32 = TinyTransformerClassifier(...)
model_fp32.load_state_dict(torch.load("runs/fp32_model.pt"))

# Calibrate on representative subset
calibration_loader = DataLoader(calibration_dataset, batch_size=32)

# Apply PTQ
model_int8 = quantize_model_ptq(model_fp32, calibration_loader)
```

**Calibration Strategy:**
- Collect min/max statistics on a calibration set
- Compute symmetric quantization scales: $\text{scale} = (\text{max} - \text{min}) / 255$
- Store quantized weights and activations as INT8

### 3. Quantization-Aware Training (QAT)

Train with fake quantization to adapt weights:

```bash
python src/train/train_qat.py --fp32-model-path runs/fp32_model.pt --epochs 10
```

**Mechanism:**
- Replace Linear/Embedding layers with fake-quantization versions
- Each forward pass: weights → quantize-dequantize → compute
- Gradients flow through dequantization; learned weights are FP32
- LayerNorm remains in FP32 throughout

## Benchmarking & Metrics

### Accuracy

```python
from src.train.eval import evaluate

val_metrics = evaluate(model, val_loader, device="cpu")
print(f"Accuracy: {val_metrics['accuracy']:.4f}")
print(f"Loss: {val_metrics['loss']:.4f}")
```

### Model Size

```python
from src.bench.model_size import print_model_stats, get_model_size_mb

print_model_stats(model_fp32, "FP32 Baseline")
# Output: Total Parameters, FP32 Size, INT8 Size (estimated), Compression Ratio
```

**Example:**
- FP32: 61,284 params × 4 bytes = **245 KB**
- INT8 (estimated): 61,284 params × 1 byte = **61 KB**
- Compression: **4.0x**

### Latency (CPU)

```python
from src.bench.latency_cpu import benchmark_latency

results = benchmark_latency(model, test_loader, device="cpu", n_runs=20)
print(f"Mean latency: {results['mean_ms']:.2f} ms")
print(f"Median latency: {results['median_ms']:.2f} ms")
```

### Activation Memory Proxy

Maximum tensor size during inference (proxy for peak memory):

$$\text{FP32 peak} = (B \times T \times C) \times 4 \text{ bytes}$$
$$\text{INT8 peak} = (B \times T \times C) \times 1 \text{ byte}$$

For `B=32, T=32, C=64`: FP32 peak ≈ 256 KB, INT8 peak ≈ 64 KB.

## Expected Results

### FP32 Baseline

- **Easy mode**: >95% accuracy in ~10 epochs
- **Hard mode**: ~85–90% accuracy (distributional shift from pattern tokens)
- **Latency**: ~20–40 ms per batch (B=32) on CPU
- **Model size**: 245 KB

### PTQ INT8

- **Easy mode**: ~94–95% accuracy (minimal drop)
- **Hard mode calibration**: ~83–88% accuracy on hard test (depends on calibration strategy)
- **Latency**: ~10–25 ms (possible minor slowdown due to quantization overhead)
- **Model size**: 61 KB (**4x reduction**)

### QAT INT8

- **Easy mode**: >95% accuracy (recovery via training)
- **Hard mode**: ~87–92% accuracy (learns quantization-robust features)
- **Latency**: ~10–25 ms
- **Model size**: 61 KB

## Reproducibility

All scripts set random seeds:

```python
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
```

**To reproduce:** Always pass `--seed 42` (or consistent seed) to all scripts.

## Embedded Relevance

### Why Quantization Matters

1. **Model Size**: 245 KB → 61 KB (4x smaller) fits on constrained MCUs
2. **Latency**: INT8 inference is ~2–4x faster on embedded processors
3. **Activation Memory**: Peak memory halves, enabling smaller RAM (e.g., 256 KB → 64 KB)
4. **Power**: Fewer memory accesses and simpler arithmetic ⟹ lower power consumption

### Use Cases

- **Keyword spotting** (wake-word detection) on voice assistants
- **Edge anomaly detection** (sensor-based pattern recognition)
- **Embedded control** (e.g., robot action classification from sensor tokens)

## Common Workflows

### Train and Evaluate End-to-End

```bash
# 1. Train FP32 baseline
python src/train/train_fp32.py --n-samples 2000 --epochs 10

# 2. Convert to QAT and fine-tune
python src/train/train_qat.py --fp32-model-path runs/fp32_model.pt --epochs 5

# 3. Results are in runs/fp32_results.json and runs/qat_results.json
cat runs/fp32_results.json
cat runs/qat_results.json
```

### Compare Easy vs. Hard Mode

```bash
# Easy (p_distract=0.0)
python src/train/train_fp32.py --p-distract 0.0 --output-dir runs/easy

# Hard (p_distract=0.1)
python src/train/train_fp32.py --p-distract 0.1 --output-dir runs/hard
```

### Run on GPU (if available)

```bash
python src/train/train_fp32.py --device cuda --epochs 10
```

## Dependencies

- **PyTorch** ≥ 2.0.0 — Core ML framework
- **NumPy** ≥ 1.24.0 — Numerical operations
- **Matplotlib** ≥ 3.7.0 — (Optional) plotting results
- **PyYAML** ≥ 6.0 — Config file parsing (optional)

Install all:

```bash
pip install -r requirements.txt
```

## Future Enhancements

- [ ] Dynamic quantization (per-channel vs. per-tensor)
- [ ] Mixed-precision quantization (FP16 attention, INT8 FFN)
- [ ] Onnx export for mobile/embedded inference
- [ ] Integration with TensorFlow Lite or TVM for deployment
- [ ] Activation memory profiling (peak memory measurement)

## License

MIT (or your preferred license)

## Contact & Citation

If you use this project, please cite:

```bibtex
@misc{tiny-transformer-quantization,
  title={Tiny Transformer INT8 Quantization Demo},
  author={Your Name},
  year={2026},
  howpublished={\url{https://github.com/your-org/tiny-transformer-quantization}}
}
```

---

**Happy quantizing! 🚀**
