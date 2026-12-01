"""Three-source ICA demonstration and source-alignment evaluation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
from ica import ICA, generate_sources, mix_sources

S = generate_sources(n_samples=6000, n_sources=3, random_state=21)
A = np.array([
    [1.0, 0.4, 0.2],
    [0.3, 1.0, 0.5],
    [0.2, 0.35, 1.0],
])
X, _ = mix_sources(S, A)
model = ICA(n_restarts=24, random_state=21, max_iter=2000).fit(X)
Shat = model.sources_

# ICA is identifiable only up to permutation, sign and scale.
corr = np.corrcoef(S.T, Shat.T)[:3, 3:]
rows, cols = linear_sum_assignment(-np.abs(corr))
aligned = np.zeros_like(Shat)
for source_idx, estimate_idx in zip(rows, cols):
    sign = np.sign(corr[source_idx, estimate_idx]) or 1.0
    aligned[:, source_idx] = sign * Shat[:, estimate_idx]

fig, axes = plt.subplots(3, 3, figsize=(14, 8), sharex=True)
for j in range(3):
    axes[0, j].plot(S[:, j], lw=0.7)
    axes[0, j].set_title(f"Original source {j+1}")
    axes[1, j].plot(X[:, j], lw=0.7)
    axes[1, j].set_title(f"Observed mixture {j+1}")
    axes[2, j].plot(aligned[:, j], lw=0.7)
    axes[2, j].set_title(f"Estimated source {j+1}")
for ax in axes.flat:
    ax.grid(alpha=0.25)
plt.tight_layout()
plt.show()

print("Absolute source/estimate correlation matrix:")
print(np.round(np.abs(corr), 3))
print("Matched absolute correlations:", np.round(np.abs(corr[rows, cols]), 3))
print("Kurtosis:", np.round(model.kurtosis_, 3))
print("Contrast K:", round(model.objective_, 4))
