"""
Online classifiers for streaming familiarity scoring.

Each classifier conforms to the OnlineClassifier protocol:
  - add_example(features, label) -> handle
  - classify(features) -> score
  - update(handle, label) -> None
"""

from typing import Protocol, runtime_checkable

import faiss
import numpy as np


@runtime_checkable
class OnlineClassifier(Protocol):
    def add_example(self, features: np.ndarray, label: float) -> int:
        """Store a feature vector with its label. Return an integer handle."""
        ...

    def classify(self, features: np.ndarray) -> float:
        """Return a familiarity score for the given feature vector."""
        ...

    def update(self, handle: int, label: float) -> None:
        """Update the label for a previously stored example."""
        ...


class FAISSOnlineClassifier:
    """k-NN classifier backed by a FAISS flat L2 index with mutable labels."""

    def __init__(self, dim: int, k: int = 5):
        self.index = faiss.IndexFlatL2(dim)
        self.labels: list[float] = []
        self.k = k

    def add_example(self, features: np.ndarray, label: float) -> int:
        vec = np.ascontiguousarray(features.reshape(1, -1), dtype=np.float32)
        handle = self.index.ntotal
        self.index.add(vec)
        self.labels.append(label)
        return handle

    def classify(self, features: np.ndarray) -> float:
        if self.index.ntotal == 0:
            return 0.0
        vec = np.ascontiguousarray(features.reshape(1, -1), dtype=np.float32)
        k = min(self.k, self.index.ntotal)
        _, indices = self.index.search(vec, k)
        neighbor_labels = [self.labels[i] for i in indices[0] if i >= 0]
        if not neighbor_labels:
            return 0.0
        return float(np.mean(neighbor_labels))

    def update(self, handle: int, label: float) -> None:
        self.labels[handle] = label
