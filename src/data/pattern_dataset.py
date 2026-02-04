"""
Pattern-in-Noise Sequence Classification Dataset.

Generates synthetic sequences where class-specific token patterns are inserted
into random noise, with optional "distraction" tokens for distribution shift.
"""

from typing import Optional, List
import numpy as np
import torch
from torch.utils.data import Dataset


class PatternInNoiseDataset(Dataset):
    """
    Generates token sequences of length seq_len from vocabulary of size vocab_size.
    Each sample is assigned a class label. For class k (where k < n_classes - 1),
    a class-specific token pattern is inserted at a random position.
    For class n_classes - 1 (the "none" class), no pattern is inserted.
    """

    def __init__(
        self,
        n_samples: int = 1000,
        vocab_size: int = 64,
        seq_len: int = 32,
        n_classes: int = 4,
        patterns: Optional[List] = None,
        p_distract: float = 0.0,
        seed: int = 42,
    ):
        """
        Args:
            n_samples: Number of samples to generate.
            vocab_size: Size of the token vocabulary.
            seq_len: Length of each sequence.
            n_classes: Number of classes (last one is "none" class).
            patterns: List of patterns, one per class (except "none").
                      If None, use defaults.
            p_distract: Probability of adding distraction tokens (drawn from
                        the union of pattern tokens).
            seed: Random seed for reproducibility.
        """
        self.n_samples = n_samples
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.n_classes = n_classes
        self.p_distract = p_distract

        # Set default patterns if not provided
        if patterns is None:
            patterns = [
                [3, 11, 3],      # class 0
                [7, 19, 7],      # class 1
                [5, 23, 5],      # class 2
            ]
        self.patterns = [tuple(p) for p in patterns]

        # Generate dataset
        np.random.seed(seed)
        self.tokens, self.labels = self._generate_data()

    def _generate_data(self):
        """Generate all sequences and labels."""
        tokens_list = []
        labels_list = []

        for _ in range(self.n_samples):
            label = np.random.randint(0, self.n_classes)
            seq = self._generate_sample(label)
            tokens_list.append(seq)
            labels_list.append(label)

        return np.array(tokens_list), np.array(labels_list)

    def _generate_sample(self, label: int) -> np.ndarray:
        """
        Generate a single sample.

        Args:
            label: Class label (0 to n_classes - 1).

        Returns:
            Sequence of tokens of length seq_len.
        """
        # Start with random tokens
        seq = np.random.randint(0, self.vocab_size, size=self.seq_len)

        # Insert pattern if not the "none" class
        if label < self.n_classes - 1:
            pattern = self.patterns[label]
            max_pos = self.seq_len - len(pattern)
            if max_pos >= 0:
                insert_pos = np.random.randint(0, max_pos + 1)
                seq[insert_pos : insert_pos + len(pattern)] = pattern

        # Add distraction tokens with probability p_distract
        if self.p_distract > 0.0:
            # Collect all tokens that appear in any pattern
            pattern_tokens = set()
            for pattern in self.patterns:
                pattern_tokens.update(pattern)
            pattern_tokens = list(pattern_tokens)

            # Randomly replace some positions with pattern tokens
            for i in range(self.seq_len):
                if np.random.rand() < self.p_distract:
                    seq[i] = np.random.choice(pattern_tokens)

        return seq

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        """Return (tokens, label) for sample idx."""
        tokens = torch.LongTensor(self.tokens[idx])
        label = torch.LongTensor([self.labels[idx]])
        return tokens, label.squeeze()


def split_dataset(
    dataset: PatternInNoiseDataset,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple:
    """
    Split dataset into train, val, test.

    Args:
        dataset: PatternInNoiseDataset instance.
        train_ratio: Fraction for training.
        val_ratio: Fraction for validation.
        test_ratio: Fraction for testing.
        seed: Random seed.

    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset).
    """
    assert train_ratio + val_ratio + test_ratio == 1.0

    np.random.seed(seed)
    indices = np.random.permutation(len(dataset))

    n_train = int(len(dataset) * train_ratio)
    n_val = int(len(dataset) * val_ratio)

    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]

    # Create subset datasets
    from torch.utils.data import Subset
    train_dataset = Subset(dataset, train_idx)
    val_dataset = Subset(dataset, val_idx)
    test_dataset = Subset(dataset, test_idx)

    return train_dataset, val_dataset, test_dataset
