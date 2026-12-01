"""Kurtosis-based Independent Component Analysis.

Data convention: X has shape (n_observations, n_sources/recorders).
The implementation follows the five-step summary in Section 9.3.4:
centering, covariance eigendecomposition/whitening, contrast maximization,
unmixing matrix construction, and source reconstruction.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize


def _as_2d_float(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array with shape (n_samples, n_features).")
    if X.shape[0] < 2 or X.shape[1] < 2:
        raise ValueError("X must contain at least 2 observations and 2 features.")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values.")
    return X


def center(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Center each observed variable; return (centered_data, column_means)."""
    X = _as_2d_float(X)
    mean = X.mean(axis=0)
    return X - mean, mean


def whiten(X_centered: np.ndarray, eps: float = 1e-10):
    """Whiten centered data using its covariance eigendecomposition.

    Returns Y, Q, eigenvalues D such that approximately
    cov(Y) = I and Y = X_centered @ Q @ diag(D**-1/2).
    """
    Xc = _as_2d_float(X_centered)
    covariance = (Xc.T @ Xc) / Xc.shape[0]
    eigenvalues, Q = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    Q = Q[:, order]

    if np.min(eigenvalues) <= eps:
        raise ValueError(
            "The observed variables are rank-deficient or nearly dependent; "
            "ICA requires an invertible covariance matrix."
        )

    D_inv_sqrt = np.diag(1.0 / np.sqrt(eigenvalues))
    Y = Xc @ Q @ D_inv_sqrt
    return Y, Q, eigenvalues


def kurtosis(Z: np.ndarray) -> np.ndarray:
    """Return excess kurtosis for each column (Gaussian reference value = 0)."""
    Z = _as_2d_float(Z)
    return np.mean(Z ** 4, axis=0) - 3.0


def contrast(Z: np.ndarray) -> float:
    """L1 kurtosis contrast K = sum_j |kappa_j|."""
    return float(np.sum(np.abs(kurtosis(Z))))


def _skew_from_parameters(params: np.ndarray, m: int) -> np.ndarray:
    """Build an m x m skew-symmetric matrix from m(m-1)/2 parameters."""
    A = np.zeros((m, m), dtype=float)
    k = 0
    for i in range(m):
        for j in range(i + 1, m):
            A[i, j] = params[k]
            A[j, i] = -params[k]
            k += 1
    return A


def _random_orthogonal(rng: np.random.Generator, m: int) -> np.ndarray:
    Q, R = np.linalg.qr(rng.normal(size=(m, m)))
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q


@dataclass
class ICA:
    """Kurtosis-maximization ICA for m observed mixtures.

    For two sources, a one-dimensional angle search is used. For m > 2,
    the orthogonal matrix is optimized through a skew-symmetric matrix
    exponential, with several random restarts.
    """
    n_restarts: int = 12
    random_state: int | None = 42
    max_iter: int = 1500
    grid_size: int = 4096
    eps: float = 1e-10

    def fit(self, X: np.ndarray) -> "ICA":
        X = _as_2d_float(X)
        self.n_features_in_ = X.shape[1]
        if X.shape[0] <= X.shape[1]:
            raise ValueError("Need more observations than recorded variables.")

        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        Y, self.Q_, self.eigenvalues_ = whiten(Xc, eps=self.eps)
        self.whitened_ = Y

        if self.n_features_in_ == 2:
            self.V_, self.objective_ = self._fit_two_sources(Y)
        else:
            self.V_, self.objective_ = self._fit_general(Y)

        D_inv_sqrt = np.diag(1.0 / np.sqrt(self.eigenvalues_))
        # Column-vector convention from the text: s = W x.
        self.W_ = self.V_ @ D_inv_sqrt @ self.Q_.T
        self.unmixing_matrix_ = self.W_
        self.sources_ = Xc @ self.W_.T
        self.kurtosis_ = kurtosis(self.sources_)
        return self

    def _fit_two_sources(self, Y: np.ndarray):
        # V(theta) = [[cos(theta), -sin(theta)],
        #             [sin(theta),  cos(theta)]]
        angles = np.linspace(0.0, 2.0 * np.pi, self.grid_size, endpoint=False)
        c, s = np.cos(angles), np.sin(angles)
        best_score, best_V = -np.inf, None
        for ci, si in zip(c, s):
            V = np.array([[ci, -si], [si, ci]])
            score = contrast(Y @ V.T)
            if score > best_score:
                best_score, best_V = score, V
        return best_V, best_score

    def _fit_general(self, Y: np.ndarray):
        m = Y.shape[1]
        n_params = m * (m - 1) // 2
        rng = np.random.default_rng(self.random_state)
        best_score = -np.inf
        best_V = np.eye(m)

        # Each start is a proper orthogonal matrix. Powell optimizes the
        # remaining rotation using V = V0 @ expm(skew(parameters)).
        for _ in range(max(1, self.n_restarts)):
            V0 = _random_orthogonal(rng, m)

            def objective(params):
                rotation = expm(_skew_from_parameters(params, m))
                V = V0 @ rotation
                return -contrast(Y @ V.T)

            result = minimize(
                objective,
                np.zeros(n_params),
                method="Powell",
                options={"maxiter": self.max_iter, "xtol": 1e-5, "ftol": 1e-7},
            )
            V = V0 @ expm(_skew_from_parameters(result.x, m))
            score = contrast(Y @ V.T)
            if score > best_score:
                best_score, best_V = score, V

        return best_V, best_score

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "W_"):
            raise RuntimeError("Call fit(X) before transform(X).")
        X = _as_2d_float(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features than fit data.")
        return (X - self.mean_) @ self.W_.T

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).sources_

    def get_params_summary(self) -> dict:
        if not hasattr(self, "W_"):
            raise RuntimeError("Model has not been fitted.")
        return {
            "n_sources": self.n_features_in_,
            "objective": float(self.objective_),
            "kurtosis": self.kurtosis_.copy(),
            "unmixing_matrix": self.W_.copy(),
        }
