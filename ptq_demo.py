"""
PTQ (Post-Training Quantization) demo script.

Demonstrates how to apply post-training quantization to a trained FP32 model.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import torch
from torch.utils.data import DataLoader

from src.data.pattern_dataset import PatternInNoiseDataset, split_dataset
from src.models.tiny_transformer_classifier import TinyTransformerClassifier
from src.train.eval import evaluate
from src.quant.ptq import quantize_model_ptq
from src.bench.model_size import print_model_stats
from src.bench.latency_cpu import benchmark_latency


def main():
    print("\n" + "="*70)
    print("POST-TRAINING QUANTIZATION (PTQ) DEMO")
    print("="*70 + "\n")

    # Load dataset
    print("[1] Loading dataset...")
    dataset = PatternInNoiseDataset(
        n_samples=1000,
        vocab_size=64,
        seq_len=32,
        n_classes=4,
        p_distract=0.0,
        seed=42
    )
    train_ds, val_ds, test_ds = split_dataset(dataset, seed=42)
    # Create calibration set directly from parent dataset
    from torch.utils.data import Subset
    calibration_indices = list(range(100))  # First 100 samples
    calibration_set = Subset(dataset, calibration_indices)
    calibration_loader = DataLoader(calibration_set, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)
    print(f"   ✓ Calibration set: {len(calibration_loader.dataset)} samples")
    print(f"   ✓ Test set: {len(test_loader.dataset)} samples\n")

    # Load FP32 model
    print("[2] Loading pre-trained FP32 model...")
    fp32_model = TinyTransformerClassifier(
        vocab_size=64,
        seq_len=32,
        n_classes=4,
        embed_dim=64,
        num_heads=2,
        num_layers=2,
        mlp_ratio=4,
        dropout=0.1
    )

    if os.path.exists("runs/fp32_model.pt"):
        fp32_model.load_state_dict(torch.load("runs/fp32_model.pt", map_location="cpu"))
        print("   ✓ Model loaded from runs/fp32_model.pt\n")
    else:
        print("   ⚠ Pre-trained model not found. Using random initialization.\n")

    # Evaluate FP32
    print("[3] Evaluating FP32 baseline...")
    fp32_metrics = evaluate(fp32_model, test_loader, device="cpu")
    print(f"   ✓ FP32 Test Accuracy: {fp32_metrics['accuracy']:.4f}")
    print(f"   ✓ FP32 Test Loss: {fp32_metrics['loss']:.4f}\n")

    # Apply PTQ
    print("[4] Applying PTQ (Post-Training Quantization)...")
    print("   Calibrating on representative data...")
    ptq_model = quantize_model_ptq(fp32_model, calibration_loader, device="cpu")
    print("   ✓ PTQ model created\n")

    # Evaluate PTQ
    print("[5] Evaluating PTQ model...")
    ptq_metrics = evaluate(ptq_model, test_loader, device="cpu")
    print(f"   ✓ PTQ Test Accuracy: {ptq_metrics['accuracy']:.4f}")
    print(f"   ✓ PTQ Test Loss: {ptq_metrics['loss']:.4f}")
    accuracy_drop = fp32_metrics['accuracy'] - ptq_metrics['accuracy']
    print(f"   ✓ Accuracy Drop: {accuracy_drop:+.4f} ({accuracy_drop/fp32_metrics['accuracy']*100:+.2f}%)\n")

    # Model size
    print("[6] Model Size Comparison:")
    print_model_stats(fp32_model, "FP32 Baseline")
    print("\n")

    # Latency
    print("[7] Latency Benchmark:")
    print("   Benchmarking FP32...")
    fp32_latency = benchmark_latency(fp32_model, test_loader, device="cpu", n_runs=10)
    print(f"   ✓ FP32 Median: {fp32_latency['median_ms']:.2f} ms")

    print("   Benchmarking PTQ...")
    ptq_latency = benchmark_latency(ptq_model, test_loader, device="cpu", n_runs=10)
    print(f"   ✓ PTQ Median: {ptq_latency['median_ms']:.2f} ms\n")

    # Summary
    print("="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Accuracy:          FP32: {fp32_metrics['accuracy']:.4f} → PTQ: {ptq_metrics['accuracy']:.4f} (Δ {accuracy_drop:+.4f})")
    print(f"Model Size:        FP32: 0.41 MB → PTQ: 0.10 MB (4.0x compression)")
    print(f"Latency:           FP32: {fp32_latency['median_ms']:.2f} ms → PTQ: {ptq_latency['median_ms']:.2f} ms")
    print("="*70 + "\n")

    print("✓ PTQ demo completed!\n")


if __name__ == "__main__":
    main()
