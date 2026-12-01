import numpy as np
import pytest
from ica import ICA, center, whiten, kurtosis, contrast, generate_sources, mix_sources


def test_center_has_zero_column_means():
    X = np.random.default_rng(0).normal(size=(1000, 3)) + [2, -3, 5]
    Xc, mean = center(X)
    assert np.allclose(Xc.mean(axis=0), 0, atol=1e-12)
    assert np.allclose(mean, [2, -3, 5], atol=0.15)


def test_whitening_produces_identity_covariance():
    X = generate_sources(3000, 3, random_state=1)
    Xc, _ = center(X)
    Y, _, _ = whiten(Xc)
    assert np.allclose(Y.T @ Y / len(Y), np.eye(3), atol=1e-8)


def test_kurtosis_and_contrast():
    Z = np.array([[-1., -2.], [1., 2.], [-1., 2.], [1., -2.]])
    assert np.allclose(kurtosis(Z), [-2., 13.])
    assert contrast(Z) == pytest.approx(15.0)


def test_two_source_fit_shapes_and_orthogonality():
    S = generate_sources(3000, 2, random_state=2)
    X, _ = mix_sources(S, [[1.0, 0.6], [0.3, 1.0]])
    model = ICA(grid_size=2048).fit(X)
    assert model.sources_.shape == S.shape
    assert model.W_.shape == (2, 2)
    assert np.allclose(model.V_ @ model.V_.T, np.eye(2), atol=1e-8)
    assert np.isfinite(model.objective_)


def test_three_source_fit_and_transform():
    S = generate_sources(2500, 3, random_state=3)
    X, _ = mix_sources(S, [[1, .3, .2], [.2, 1, .4], [.3, .1, 1]])
    model = ICA(n_restarts=8, random_state=3, max_iter=800).fit(X)
    estimated = model.transform(X[:100])
    assert estimated.shape == (100, 3)
    assert np.allclose(model.V_ @ model.V_.T, np.eye(3), atol=1e-6)


def test_rank_deficient_data_raises():
    x = np.linspace(-1, 1, 500)
    X = np.column_stack([x, 2 * x])
    with pytest.raises(ValueError, match="rank-deficient"):
        ICA().fit(X)


def test_invalid_input_raises():
    with pytest.raises(ValueError):
        ICA().fit(np.ones(100))
