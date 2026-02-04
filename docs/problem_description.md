# Problem Statement

## Objective

Design and implement a compact Transformer encoder for sequence classification on a synthetic "pattern-in-noise" dataset. Demonstrate quantization techniques (post-training quantization and quantization-aware training) to reduce model size and latency while maintaining accuracy, with a focus on embedded ML deployment.

## Dataset Specification

### Data Generation

**Input:** Sequences of discrete tokens

$$x = [x_1, x_2, \ldots, x_T], \quad x_i \in \{0, 1, \ldots, V-1\}$$

where:
- $T = 32$ (sequence length)
- $V = 64$ (vocabulary size)

**Output:** Class label

$$y \in \{0, 1, 2, 3\}$$

where classes 0–2 correspond to specific token patterns, and class 3 is "no pattern."

### Sampling Procedure

For each sample:

1. Initialize: $x \sim \text{Uniform}(\{0, \ldots, V-1\})^T$ (random tokens)
2. Sample label: $y \sim \text{Uniform}(\{0, \ldots, K-1\})$, where $K=4$
3. **If** $y \neq 3$ (i.e., a pattern class):
   - Define pattern: $p_y = (p_{y,1}, p_{y,2}, \ldots, p_{y,\ell})$
   - Sample insertion position: $\text{pos} \sim \text{Uniform}(\{0, \ldots, T - \ell\})$
   - Insert: $x[\text{pos}:\text{pos}+\ell] \leftarrow p_y$
4. **Optional (hard mode):** With probability $p_{\text{distract}}$, for each position $i$:
   - Replace $x_i$ with a random token from the union of all pattern tokens

### Default Patterns

- Class 0: $p_0 = [3, 11, 3]$
- Class 1: $p_1 = [7, 19, 7]$
- Class 2: $p_2 = [5, 23, 5]$
- Class 3: (no pattern; $y=3$ means all random tokens)

### Difficulty Modes

- **Easy:** $p_{\text{distract}} = 0.0$ — patterns are clean and easily distinguishable
- **Hard:** $p_{\text{distract}} = 0.1$ — 10% of all tokens are randomly replaced with pattern tokens, increasing confusion

## Task

**Goal:** Predict $y$ given $x$.

- **Input shape:** $(B, T)$ where $B$ is batch size
- **Output shape:** $(B, K)$ logits
- **Loss:** Cross-entropy
- **Metric:** Top-1 accuracy

## Model Specification

### Architecture: Tiny Transformer Encoder Classifier

**Components:**

1. **Token Embedding:** $\text{Embedding}(V, C)$ where $C = 64$ (embed_dim)
2. **Positional Embedding:** $\text{Embedding}(T, C)$ using absolute positions
3. **Transformer Blocks:** $N = 2$ blocks, each with:
   - Pre-LN (LayerNorm before attention/FFN)
   - Multi-head self-attention (2 heads, 32-dim per head)
   - Feed-forward network (ReLU, MLP ratio = 4)
   - Residual connections
4. **Final LayerNorm:** Applied after all blocks
5. **Mean Pooling:** Average over sequence dimension: $\text{pool} = \frac{1}{T} \sum_{t=1}^T x_t$
6. **Classification Head:** $\text{Linear}(C, K)$ to produce logits

**Parameter count:** ~61,284 parameters

### Forward Pass

```
x: (B, T) token IDs
  ↓
token_emb: (B, T, C)
pos_emb: (T, C)
x = token_emb + pos_emb: (B, T, C)
  ↓
for each block:
  x = x + attn(ln(x))
  x = x + ffn(ln(x))
  ↓
x = final_ln(x): (B, T, C)
  ↓
pooled = mean(x, dim=1): (B, C)
  ↓
logits = cls_head(pooled): (B, K)
```

### Design Rationale

- **Pre-LN:** More stable for training and quantization compared to post-LN
- **No causal mask:** This is a classifier (encoder), not an autoregressive model
- **Mean pooling:** Simple and quantization-robust (no learned/complex aggregation)
- **Small size:** ~60K parameters suitable for embedded demo; trades off accuracy for deployment constraints

## Quantization Requirements

### 1. FP32 Baseline

- Train model in full precision (float32)
- Target: **>95% accuracy** on easy mode within 10 epochs
- Establish reference latency and size metrics

### 2. Post-Training Quantization (PTQ)

- **Approach:** Static INT8 quantization with min-max calibration
- **Calibration:** Use a representative subset of training data to compute weight/activation ranges
- **Quantization scheme:** Symmetric per-layer quantization
- **Quantized layers:** Linear layers, Embedding layers
- **Frozen layers:** LayerNorm (remain in FP32)
- **Metrics:** Accuracy drop vs. calibration strategy, latency improvement

### 3. Quantization-Aware Training (QAT)

- **Approach:** Fake quantization during training
- **Mechanism:** 
  - Replace Linear/Embedding with fake-quant versions
  - Each forward: weights → quantize-dequantize cycle (simulates INT8 inference)
  - Gradients flow through dequantization; learned weights stay FP32
- **Frozen layers:** LayerNorm (FP32 throughout)
- **Goal:** Recover most of PTQ accuracy loss through training

## Evaluation Metrics

### Accuracy

$$\text{Accuracy} = \frac{\#\text{correct predictions}}{N}$$

Report for:
- **Training set:** Convergence indicator
- **Validation set:** Hyperparameter tuning
- **Test set:** Final performance metric

### Model Size

| Format | Formula | Example (61,284 params) |
|--------|---------|------------------------|
| FP32   | $\#\text{params} \times 4$ bytes | 245 KB |
| INT8   | $\#\text{params} \times 1$ byte | 61 KB |
| **Compression** | FP32 / INT8 | **4.0x** |

### Latency (CPU)

Measure inference time per batch on CPU:

$$\text{Latency}_{\text{median}} = \text{median}(\text{forward}\_\text{times}) \text{ over } N=20 \text{ runs}$$

Report:
- Median, mean, std, min, max (in milliseconds)
- Batch size, sequence length, device
- Speedup: $\text{FP32 latency} / \text{INT8 latency}$

### Activation Memory (Proxy)

Peak tensor size during forward pass (proxy for peak activation memory):

$$\text{Peak}_{\text{FP32}} = \max(\text{tensor shapes}) \times 4 \text{ bytes}$$
$$\text{Peak}_{\text{INT8}} = \max(\text{tensor shapes}) \times 1 \text{ byte}$$

Example (batch=32, seq=32, embed=64):
- FP32: $(32 \times 32 \times 64) \times 4 = 256$ KB
- INT8: $(32 \times 32 \times 64) \times 1 = 64$ KB
- Reduction: **4x**

## Reproducibility

- **Random seeds:** Fixed in all scripts (Python, NumPy, PyTorch)
- **Determinism:** CPU operations are deterministic; GPU may vary
- **Configuration:** All hyperparameters exposed via CLI argparse
- **Logging:** Training curves and results saved to JSON files

## Acceptance Criteria

The project is complete when:

1. ✅ FP32 training achieves **>95% accuracy** on easy mode within 10 epochs (few minutes on CPU)
2. ✅ PTQ implementation runs with **calibration**, producing accuracy and timing results
3. ✅ QAT implementation runs and **recovers most PTQ accuracy drop**
4. ✅ Results table exists in `docs/results_summary.md` with FP32 vs. PTQ vs. QAT comparisons
5. ✅ README includes **"How to run"** commands and embedded relevance explanation
6. ✅ Code is **readable, modular, and avoids unnecessary complexity**
7. ✅ All scripts accept config via **CLI flags** with consistent seed management

## Extended Experiments (Optional)

- Train on **hard mode** (p_distract=0.1) and measure robustness
- Calibrate on **easy**, evaluate on **hard** (out-of-distribution scenario)
- Reduce embed_dim to 32 for ultra-tiny model (trade accuracy for size)
- Profile activation memory during inference
- Export model to ONNX or TensorFlow Lite for deployment simulation

---

**This dataset and architecture are intentionally simple and deterministic, designed to teach quantization concepts without requiring external resources or GPUs.**
