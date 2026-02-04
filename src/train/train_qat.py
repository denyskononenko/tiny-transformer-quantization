"""
QAT (Quantization-Aware Training) training script.

Trains with fake quantization to learn quantization-robust weights.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import argparse
import json
import random
import time

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from src.data.pattern_dataset import PatternInNoiseDataset, split_dataset
from src.models.tiny_transformer_classifier import TinyTransformerClassifier
from src.quant.qat_utils import convert_to_qat_model, calibrate_qat_model
from src.train.eval import evaluate


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
) -> float:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    total_samples = 0

    for tokens, labels in dataloader:
        tokens = tokens.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits, loss = model(tokens, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        total_samples += labels.size(0)

    avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
    return avg_loss


def main():
    parser = argparse.ArgumentParser(description="QAT training")
    parser.add_argument(
        "--n-samples", type=int, default=2000, help="Number of training samples"
    )
    parser.add_argument(
        "--vocab-size", type=int, default=64, help="Vocabulary size"
    )
    parser.add_argument(
        "--seq-len", type=int, default=32, help="Sequence length"
    )
    parser.add_argument(
        "--n-classes", type=int, default=4, help="Number of classes"
    )
    parser.add_argument(
        "--embed-dim", type=int, default=64, help="Embedding dimension"
    )
    parser.add_argument(
        "--num-heads", type=int, default=2, help="Number of attention heads"
    )
    parser.add_argument(
        "--num-layers", type=int, default=2, help="Number of transformer blocks"
    )
    parser.add_argument(
        "--mlp-ratio",
        type=int,
        default=4,
        help="MLP hidden dim / embed dim ratio",
    )
    parser.add_argument(
        "--dropout", type=float, default=0.1, help="Dropout rate"
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Batch size"
    )
    parser.add_argument(
        "--lr", type=float, default=0.001, help="Learning rate"
    )
    parser.add_argument(
        "--epochs", type=int, default=10, help="Number of epochs"
    )
    parser.add_argument(
        "--device", type=str, default="cpu", help="Device (cpu or cuda)"
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed"
    )
    parser.add_argument(
        "--p-distract",
        type=float,
        default=0.0,
        help="Distraction probability (0.0=easy, 0.1=hard)",
    )
    parser.add_argument(
        "--fp32-model-path",
        type=str,
        default="runs/fp32_model.pt",
        help="Path to FP32 model checkpoint to load",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="runs",
        help="Output directory for results",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="runs/qat_model.pt",
        help="Path to save trained QAT model",
    )

    args = parser.parse_args()
    set_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.model_path), exist_ok=True)

    print(f"[QAT Training] Device: {args.device}")
    device = torch.device(args.device)

    # Generate dataset
    print("[QAT Training] Generating dataset...")
    dataset = PatternInNoiseDataset(
        n_samples=args.n_samples,
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        n_classes=args.n_classes,
        p_distract=args.p_distract,
        seed=args.seed,
    )
    train_ds, val_ds, test_ds = split_dataset(dataset, seed=args.seed)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    # Create FP32 model and load if checkpoint exists
    print("[QAT Training] Creating FP32 model...")
    fp32_model = TinyTransformerClassifier(
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        n_classes=args.n_classes,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
    ).to(device)

    if os.path.exists(args.fp32_model_path):
        print(f"[QAT Training] Loading FP32 checkpoint from {args.fp32_model_path}")
        fp32_model.load_state_dict(torch.load(args.fp32_model_path, map_location=device))
    else:
        print(
            f"[QAT Training] Warning: FP32 checkpoint not found at {args.fp32_model_path}, "
            "training from scratch"
        )

    # Convert to QAT model
    print("[QAT Training] Converting to QAT model...")
    qat_model = convert_to_qat_model(fp32_model)
    qat_model = qat_model.to(device)

    # Calibrate quantization parameters
    print("[QAT Training] Calibrating QAT parameters...")
    calibrate_qat_model(qat_model)

    optimizer = optim.Adam(qat_model.parameters(), lr=args.lr)

    # Training loop
    print("[QAT Training] Starting training...")
    results = {
        "train_loss": [],
        "val_acc": [],
        "val_loss": [],
    }

    for epoch in range(args.epochs):
        train_loss = train_epoch(qat_model, train_loader, optimizer, device)
        val_metrics = evaluate(qat_model, val_loader, device)

        results["train_loss"].append(train_loss)
        results["val_acc"].append(val_metrics["accuracy"])
        results["val_loss"].append(val_metrics["loss"])

        if (epoch + 1) % 2 == 0 or epoch == 0:
            print(
                f"[Epoch {epoch + 1}/{args.epochs}] "
                f"train_loss={train_loss:.4f}, "
                f"val_acc={val_metrics['accuracy']:.4f}, "
                f"val_loss={val_metrics['loss']:.4f}"
            )

    # Evaluate on test set
    test_metrics = evaluate(qat_model, test_loader, device)
    print(f"[QAT Training] Test accuracy: {test_metrics['accuracy']:.4f}")

    # Save model
    torch.save(qat_model.state_dict(), args.model_path)
    print(f"[QAT Training] Model saved to {args.model_path}")

    # Save results
    results_file = os.path.join(args.output_dir, "qat_results.json")
    results["test_accuracy"] = test_metrics["accuracy"]
    results["test_loss"] = test_metrics["loss"]
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[QAT Training] Results saved to {results_file}")


if __name__ == "__main__":
    main()
