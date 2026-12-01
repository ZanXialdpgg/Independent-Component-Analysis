"""Synthetic independent sources and linear mixing."""
from __future__ import annotations
import numpy as np


def generate_sources(n_samples: int = 5000, n_sources: int = 3,
                     random_state: int | None = 7) -> np.ndarray:
    """Generate independent, non-Gaussian source columns.

    Source distributions cycle through uniform, Laplace, centered exponential,
    and square-wave-like random variables. Each column is standardized to
    zero mean and unit variance. This is a statistical simulation, not a
    deterministic audio waveform generator.
    """
    if n_samples < 100:
        raise ValueError("Use at least 100 samples for a meaningful simulation.")
    if n_sources < 2:
        raise ValueError("n_sources must be at least 2.")

    rng = np.random.default_rng(random_state)
    cols = []
    for j in range(n_sources):
        kind = j % 4
        if kind == 0:
            x = rng.uniform(-np.sqrt(3), np.sqrt(3), n_samples)
        elif kind == 1:
            x = rng.laplace(0, 1 / np.sqrt(2), n_samples)
        elif kind == 2:
            x = rng.exponential(1, n_samples) - 1
        else:
            x = rng.choice([-1.0, 1.0], size=n_samples) + 0.15 * rng.normal(size=n_samples)
        x = (x - x.mean()) / x.std()
        cols.append(x)
    return np.column_stack(cols)


def mix_sources(S: np.ndarray, mixing_matrix: np.ndarray | None = None,
                random_state: int | None = 11):
    """Create observed mixtures X = S @ A.T and return (X, A)."""
    S = np.asarray(S, dtype=float)
    if S.ndim != 2 or S.shape[1] < 2:
        raise ValueError("S must have shape (n_samples, n_sources>=2).")
    m = S.shape[1]
    if mixing_matrix is None:
        rng = np.random.default_rng(random_state)
        while True:
            A = rng.uniform(-1.5, 1.5, size=(m, m))
            if abs(np.linalg.det(A)) > 0.25:
                break
    else:
        A = np.asarray(mixing_matrix, dtype=float)
        if A.shape != (m, m):
            raise ValueError("mixing_matrix must be square and match source count.")
        if abs(np.linalg.det(A)) < 1e-10:
            raise ValueError("mixing_matrix must be invertible.")
    X = S @ A.T
    return X, A
