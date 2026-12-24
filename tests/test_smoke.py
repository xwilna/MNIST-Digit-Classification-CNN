import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "main_module", ROOT / "MNIST-Digit-Classification-CNN.py")
mod = importlib.util.module_from_spec(_spec)
sys.modules["main_module"] = mod
_spec.loader.exec_module(mod)

import numpy as np


def test_conv_and_pool_shapes():
    x = np.random.default_rng(0).standard_normal((2, 1, 28, 28)).astype(np.float32)
    W = np.random.default_rng(1).standard_normal((4, 1, 3, 3)).astype(np.float32)
    out, cache = mod.conv_forward(x, W, np.zeros(4, np.float32))
    assert out.shape == (2, 4, 28, 28)
    dx, dW, db = mod.conv_backward(np.ones_like(out), cache)
    assert dx.shape == x.shape and dW.shape == W.shape and db.shape == (4,)
    pooled, pcache = mod.maxpool_forward(out)
    assert pooled.shape == (2, 4, 14, 14)
    assert mod.maxpool_backward(np.ones_like(pooled), pcache).shape == out.shape


def test_gradient_check():
    """Numerical vs analytic gradient for a few parameters."""
    rng = np.random.default_rng(0)
    model = mod.NumpyCNN(filters1=2, filters2=3, hidden=8, seed=0)
    x = rng.random((3, 1, 28, 28)).astype(np.float32)
    y = np.array([1, 4, 9])
    _, grads = model.loss_and_grads(x, y)
    eps = 1e-3
    for key, idx in [("W1", (0, 0, 0, 0)), ("W2", (1, 0, 2, 2)),
                     ("W3", (0, 0)), ("b4", (3,))]:
        orig = model.params[key][idx]
        model.params[key][idx] = orig + eps
        loss_plus, _ = model.loss_and_grads(x, y)
        model.params[key][idx] = orig - eps
        loss_minus, _ = model.loss_and_grads(x, y)
        model.params[key][idx] = orig
        numeric = (loss_plus - loss_minus) / (2 * eps)
        assert abs(numeric - grads[key][idx]) < 5e-3, (key, numeric, grads[key][idx])


def test_cnn_learns_on_synthetic():
    """Loss should drop when fitting a tiny synthetic dataset."""
    rng = np.random.default_rng(0)
    X = rng.random((64, 1, 28, 28)).astype(np.float32) * 0.1
    y = rng.integers(0, 10, 64)
    for i, label in enumerate(y):  # plant a class signal: bright block
        X[i, 0, label * 2:label * 2 + 2, :] += 0.9
    model = mod.NumpyCNN(filters1=4, filters2=8, hidden=32, seed=0)
    history = model.fit(X, y, epochs=6, batch_size=16, lr=3e-3, verbose=False)
    assert history["loss"][-1] < history["loss"][0]
    assert model.predict(X).shape == (64,)


def test_preprocess_and_subsample():
    X = np.full((5, 28, 28), 255, dtype=np.uint8)
    y = np.arange(5)
    assert mod.preprocess(X).shape == (5, 1, 28, 28)
    assert mod.preprocess(X).max() == 1.0
    Xs, ys = mod.subsample(X, y, 3, np.random.default_rng(0))
    assert len(Xs) == len(ys) == 3
