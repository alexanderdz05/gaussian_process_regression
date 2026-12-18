"""
Unit tests for the custom GPR implementation in src/gpr.py.
"""

import sys
import numpy as np
import pytest

sys.path.insert(0, "src")
from gpr import rbf_kernel, GaussianProcessRegression


# RBF Kernel Tests

def test_rbf_kernel_shape():
    x1 = np.random.randn(5, 3)
    x2 = np.random.randn(8, 3)
    K = rbf_kernel(x1, x2)
    assert K.shape == (5, 8), "Kernel output shape should be (n, m)"


def test_rbf_kernel_symmetric():
    X = np.random.randn(6, 2)
    K = rbf_kernel(X, X)
    assert np.allclose(K, K.T), "Kernel matrix must be symmetric"


def test_rbf_kernel_diagonal_equals_signal_variance():
    X = np.random.randn(4, 2)
    sigma_f = 2.5
    K = rbf_kernel(X, X, signalVariance=sigma_f)
    assert np.allclose(np.diag(K), sigma_f), "k(x, x) must equal signalVariance"


def test_rbf_kernel_positive_semidefinite():
    X = np.random.randn(10, 3)
    K = rbf_kernel(X, X)
    eigenvalues = np.linalg.eigvalsh(K)
    assert np.all(eigenvalues >= -1e-10), "Kernel matrix must be positive semi-definite"


# GPR Fit / Predict Tests

def test_gpr_fit_returns_self():
    X = np.random.randn(20, 2)
    y = np.random.randn(20)
    gpr = GaussianProcessRegression(optimize=False)
    result = gpr.fit(X, y)
    assert result is gpr, "fit() should return self"


def test_gpr_predict_shape():
    X_train = np.random.randn(30, 3)
    y_train = np.random.randn(30)
    X_test = np.random.randn(10, 3)
    gpr = GaussianProcessRegression(optimize=False)
    gpr.fit(X_train, y_train)
    mean, std = gpr.predict(X_test)
    assert mean.shape == (10,), "Predictive mean shape must match number of test points"
    assert std.shape == (10,), "Predictive std shape must match number of test points"


def test_gpr_std_nonnegative():
    X_train = np.random.randn(20, 2)
    y_train = np.random.randn(20)
    X_test = np.random.randn(15, 2)
    gpr = GaussianProcessRegression(optimize=False)
    gpr.fit(X_train, y_train)
    _, std = gpr.predict(X_test)
    assert np.all(std >= 0), "Predictive standard deviation must be non-negative"


def test_gpr_predict_before_fit_raises():
    gpr = GaussianProcessRegression()
    with pytest.raises(RuntimeError):
        gpr.predict(np.array([[1.0, 2.0]]))


def test_gpr_fit_mismatched_shapes_raises():
    gpr = GaussianProcessRegression(optimize=False)
    with pytest.raises(ValueError):
        gpr.fit(np.random.randn(10, 2), np.random.randn(5))


def test_gpr_memorizes_training_points():
    """GPR with zero noise should interpolate training points exactly."""
    np.random.seed(0)
    X_train = np.linspace(0, 5, 8).reshape(-1, 1)
    y_train = np.sin(X_train).ravel()
    gpr = GaussianProcessRegression(
        lengthScale=1.0, signalVariance=1.0, noiseVariance=1e-6, optimize=False
    )
    gpr.fit(X_train, y_train)
    mean, _ = gpr.predict(X_train)
    assert np.allclose(mean, y_train, atol=1e-3), \
        "GPR should interpolate training points when noise is near zero"


def test_gpr_uncertainty_higher_away_from_data():
    """Uncertainty should be higher for points far from training data."""
    X_train = np.linspace(0, 2, 15).reshape(-1, 1)
    y_train = np.sin(X_train).ravel()
    gpr = GaussianProcessRegression(
        lengthScale=1.0, signalVariance=1.0, noiseVariance=1e-4, optimize=False
    )
    gpr.fit(X_train, y_train)
    X_near = np.array([[1.0]])
    X_far = np.array([[10.0]])
    _, std_near = gpr.predict(X_near)
    _, std_far = gpr.predict(X_far)
    assert std_far[0] > std_near[0], \
        "Uncertainty must be higher for points far from training data"


# Metrics Tests

def test_rmse_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0])
    assert GaussianProcessRegression.rmse(y, y) == 0.0


def test_mae_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0])
    assert GaussianProcessRegression.mae(y, y) == 0.0


def test_r2_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0])
    assert GaussianProcessRegression.r2(y, y) == 1.0


def test_r2_mean_prediction_is_zero():
    y = np.array([1.0, 2.0, 3.0])
    y_pred = np.full_like(y, y.mean())
    assert abs(GaussianProcessRegression.r2(y, y_pred)) < 1e-10


def test_rmse_known_value():
    y_true = np.array([0.0, 0.0, 0.0])
    y_pred = np.array([1.0, 1.0, 1.0])
    assert np.isclose(GaussianProcessRegression.rmse(y_true, y_pred), 1.0)