"""
Evaluation utilities for model accuracy and loss.
"""

import torch
from torch.utils.data import DataLoader


def evaluate(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: str = "cpu",
) -> dict:
    """
    Evaluate model on a dataset.

    Args:
        model: PyTorch model.
        dataloader: DataLoader with (tokens, labels).
        device: Device to run on.

    Returns:
        Dictionary with 'accuracy' and 'loss' keys.
    """
    model.eval()
    total_correct = 0
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for tokens, labels in dataloader:
            tokens = tokens.to(device)
            labels = labels.to(device)

            logits, loss = model(tokens, labels)
            total_loss += loss.item() * labels.size(0)

            predictions = logits.argmax(dim=1)
            total_correct += (predictions == labels).sum().item()
            total_samples += labels.size(0)

    accuracy = total_correct / total_samples if total_samples > 0 else 0.0
    avg_loss = total_loss / total_samples if total_samples > 0 else 0.0

    return {"accuracy": accuracy, "loss": avg_loss}
