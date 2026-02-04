#!/usr/bin/env python3
"""
Quick demo script: Train FP32, QAT, and benchmark all models.

Usage:
  python demo.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import torch
from torch.utils.data import DataLoader

from src.data.pattern_dataset import PatternInNoiseDataset, split_dataset
from src.models.tiny_transformer_classifier import TinyTransformerClassifier
from src.train.eval import evaluate
from src.bench.model_size import print_model_stats, report_model_sizes
from src.bench.latency_cpu import benchmark_latency
from src.quant.qat_utils import convert_to_qat_model, calibrate_qat_model


def main():
    print("\n" + "="*70)
    print("TINY TRANSFORMER INT8 QUANTIZATION DEMO")
    print("="*70 + "\n")

    # Create dataset
    print("[1] Generating dataset...")
    dataset = PatternInNoiseDataset(
        n_samples=1000,
        vocab_size=64,
        seq_len=32,
        n_classes=4,
        p_distract=0.0,  # Easy mode
        seed=42
    )
    train_ds, val_ds, test_ds = split_dataset(dataset, seed=42)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)
    print(f"   Dataset created: {len(train_ds)} train, {len(val_ds)} val, {len(test_ds)} test\n")

    # Create FP32 model
    print("[2] Creating FP32 model...")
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
    print(f"   Model created with {sum(p.numel() for p in fp32_model.parameters()):,} parameters\n")

    # Load pre-trained FP32 model if it exists
    if os.path.exists("runs/fp32_model.pt"):
        print("[3] Loading pre-trained FP32 model...")
        fp32_model.load_state_dict(torch.load("runs/fp32_model.pt", map_location="cpu"))
        print("   Model loaded\n")
    else:
        print("[3] Pre-trained FP32 model not found. Skipping pre-trained evaluation.\n")

    # Evaluate FP32 baseline
    print("[4] Evaluating FP32 baseline...")
    fp32_metrics = evaluate(fp32_model, test_loader, device="cpu")
    print(f"FP32 Test Accuracy: {fp32_metrics['accuracy']:.4f}")
    print(f"FP32 Test Loss: {fp32_metrics['loss']:.4f}\n")

    # Convert to QAT
    print("[5] Converting to QAT model...")
    qat_model = convert_to_qat_model(fp32_model)
    calibrate_qat_model(qat_model)
    print("QAT model created and calibrated\n")

    # Evaluate QAT
    print("[6] Evaluating QAT model (without training)...")
    qat_metrics = evaluate(qat_model, test_loader, device="cpu")
    print(f"QAT Test Accuracy: {qat_metrics['accuracy']:.4f}")
    print(f"QAT Test Loss: {qat_metrics['loss']:.4f}\n")

    # Model size comparison
    print("[7] Model Size Comparison:")
    print_model_stats(fp32_model, "FP32 Baseline")
    sizes_report = report_model_sizes(fp32_model)
    print(f"Compression ratio (INT8 vs FP32): {sizes_report['compression_ratio']:.2f}x\n")

    # Latency benchmark
    print("[8] Latency Benchmark (CPU):")
    print("Benchmarking FP32 model...")
    fp32_latency = benchmark_latency(fp32_model, test_loader, device="cpu", n_runs=10)
    print(f"FP32 Median: {fp32_latency['median_ms']:.2f} ms")

    print("Benchmarking QAT model...")
    qat_latency = benchmark_latency(qat_model, test_loader, device="cpu", n_runs=10)
    print(f"QAT Median: {qat_latency['median_ms']:.2f} ms")
    
    if qat_latency['median_ms'] > 0:
        speedup = fp32_latency['median_ms'] / qat_latency['median_ms']
        print(f"   Speedup (FP32 / QAT): {speedup:.2f}x\n")

    # Summary
    print("="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Model Size:        FP32: {sizes_report['fp32']['size_mb']:.2f} MB → INT8: {sizes_report['int8_estimated']['size_mb']:.2f} MB ({sizes_report['compression_ratio']:.2f}x)")
    print(f"Accuracy:          FP32: {fp32_metrics['accuracy']:.4f} → QAT: {qat_metrics['accuracy']:.4f} (Δ {qat_metrics['accuracy'] - fp32_metrics['accuracy']:+.4f})")
    print(f"Latency:           FP32: {fp32_latency['median_ms']:.2f} ms → QAT: {qat_latency['median_ms']:.2f} ms")
    print("="*70 + "\n")

    print("Demo completed successfully!")
    print("\nFor full training, see:")
    print("  - python src/train/train_fp32.py")
    print("  - python src/train/train_qat.py")
    print("\nFor documentation, see:")
    print("  - docs/problem_statement.md")
    print("  - docs/quantization_notes.md")
    print("  - docs/results_summary.md\n")


if __name__ == "__main__":
    main()
