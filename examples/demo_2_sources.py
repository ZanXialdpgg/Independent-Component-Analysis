"""Two-source ICA demonstration."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
from ica import ICA, generate_sources, mix_sources

S = generate_sources(n_samples=5000, n_sources=2, random_state=2)
A = [[1.0, 0.65], [0.35, 1.0]]
X, _ = mix_sources(S, A)

model = ICA(grid_size=8192).fit(X)
S_hat = model.sources_

fig, axes = plt.subplots(3, 2, figsize=(12, 7), sharex=True)
names = ["Source 1", "Source 2"]
for j in range(2):
    axes[0, j].plot(S[:, j], lw=0.8)
    axes[0, j].set_title(f"Original {names[j]}")
    axes[1, j].plot(X[:, j], lw=0.8)
    axes[1, j].set_title(f"Observed mixture {j+1}")
    axes[2, j].plot(S_hat[:, j], lw=0.8)
    axes[2, j].set_title(f"Estimated component {j+1}")
for ax in axes.flat:
    ax.grid(alpha=0.25)
plt.tight_layout()
plt.show()
print("Estimated excess kurtosis:", model.kurtosis_)
print("Contrast K:", model.objective_)
