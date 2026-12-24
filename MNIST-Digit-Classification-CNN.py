"""MNIST digit classification with a convolutional neural network (CNN)
implemented from scratch in NumPy.

Architecture
------------
Input 28x28x1
  -> Conv(8 filters, 3x3, padding=1) -> ReLU -> MaxPool(2x2)   (14x14x8)
  -> Conv(16 filters, 3x3, padding=1) -> ReLU -> MaxPool(2x2)  (7x7x16)
  -> Flatten (784) -> Dense(64) -> ReLU -> Dense(10) -> Softmax

Convolutions use the im2col trick (sliding windows + matrix multiply),
max-pooling routes gradients to the argmax position, and all parameters
are trained with backpropagation and the Adam optimizer.  No deep-learning
framework (TensorFlow/PyTorch) is used -- only NumPy.

Data: the canonical MNIST split (60,000 train / 10,000 test) downloaded
once as ``mnist.npz`` and cached outside the repository.  Training uses a
subsample (see ``--train-size``) so the pure-NumPy run finishes in a
couple of minutes on a CPU; the exact sizes used are recorded in
``artifacts/metrics.json`` and in the README.

Usage:
    python MNIST-Digit-Classification-CNN.py                 # default run
    python MNIST-Digit-Classification-CNN.py --epochs 2 --train-size 4000
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
ROOT = Path(__file__).resolve().parent


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_mnist(cache_dir: str | Path | None = None):
    """Download (once) and load MNIST. Returns uint8 images and int labels."""
    cache = Path(
        cache_dir or os.environ.get("MNIST_DATA_HOME", Path.home() / ".cache" / "mnist")
    )
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "mnist.npz"
    if not path.exists():
        print(f"Downloading MNIST to {path} ...")
        urllib.request.urlretrieve(MNIST_URL, path)
    with np.load(path) as data:
        return data["x_train"], data["y_train"], data["x_test"], data["y_test"]


def subsample(X, y, n, rng):
    """Random subsample of ``n`` examples (without replacement)."""
    idx = rng.permutation(len(X))[:n]
    return X[idx], y[idx]


def preprocess(X):
    """uint8 (N, 28, 28) -> float32 (N, 1, 28, 28) in [0, 1]."""
    return (X.astype(np.float32) / 255.0)[:, None, :, :]


# --------------------------------------------------------------------------
# Layers (forward / backward)
# --------------------------------------------------------------------------
def conv_forward(x, W, b):
    """3x3 convolution, stride 1, zero padding 1.

    x: (N, C, H, W_in), W: (F, C, 3, 3), b: (F,) -> out: (N, F, H, W_in)
    """
    n, c, h, w = x.shape
    f = W.shape[0]
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    # sliding windows: (N, C, H, W, 3, 3) -> cols: (N*H*W, C*3*3)
    win = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(2, 3))
    cols = win.transpose(0, 2, 3, 1, 4, 5).reshape(n * h * w, c * 9)
    out = cols @ W.reshape(f, -1).T + b  # (N*H*W, F)
    out = out.reshape(n, h, w, f).transpose(0, 3, 1, 2)
    cache = (x.shape, cols, W)
    return out, cache


def conv_backward(dout, cache):
    """Gradient of conv_forward. dout: (N, F, H, W)."""
    (n, c, h, w), cols, W = cache
    f = W.shape[0]
    dout_2d = dout.transpose(0, 2, 3, 1).reshape(n * h * w, f)
    dW = (dout_2d.T @ cols).reshape(W.shape)
    db = dout_2d.sum(axis=0)
    dcols = dout_2d @ W.reshape(f, -1)  # (N*H*W, C*9)
    dwin = dcols.reshape(n, h, w, c, 3, 3).transpose(0, 3, 1, 2, 4, 5)
    dxp = np.zeros((n, c, h + 2, w + 2), dtype=dout.dtype)
    for i in range(3):
        for j in range(3):
            dxp[:, :, i : i + h, j : j + w] += dwin[:, :, :, :, i, j]
    dx = dxp[:, :, 1:-1, 1:-1]
    return dx, dW, db


def relu(x):
    return np.maximum(0.0, x)


def maxpool_forward(x):
    """2x2 max pooling, stride 2. x: (N, C, H, W) with even H, W."""
    n, c, h, w = x.shape
    xr = x.reshape(n, c, h // 2, 2, w // 2, 2)
    out = xr.max(axis=(3, 5))
    return out, (x.shape, xr, out)


def maxpool_backward(dout, cache):
    shape, xr, out = cache
    n, c, h, w = shape
    mask = xr == out[:, :, :, None, :, None]
    # In case of ties, split the gradient evenly among tied positions.
    dxr = mask * (dout[:, :, :, None, :, None] / mask.sum(axis=(3, 5), keepdims=True))
    return dxr.reshape(shape)


def softmax_cross_entropy(logits, y):
    """Mean cross-entropy loss and its gradient w.r.t. logits."""
    n = len(y)
    z = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(z)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    dlogits = probs
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n
    return float(loss), dlogits


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class NumpyCNN:
    """Small CNN: Conv-ReLU-Pool-Conv-ReLU-Pool-Dense-ReLU-Dense."""

    def __init__(self, filters1=8, filters2=16, hidden=64, seed=42):
        rng = np.random.default_rng(seed)
        self.filters1, self.filters2, self.hidden = filters1, filters2, hidden

        def he(*shape):
            fan_in = int(np.prod(shape[1:]))
            return (rng.standard_normal(shape) * np.sqrt(2.0 / fan_in)).astype(np.float32)

        flat = filters2 * 7 * 7
        self.params = {
            "W1": he(filters1, 1, 3, 3), "b1": np.zeros(filters1, np.float32),
            "W2": he(filters2, filters1, 3, 3), "b2": np.zeros(filters2, np.float32),
            "W3": he(hidden, flat), "b3": np.zeros(hidden, np.float32),
            "W4": he(10, hidden), "b4": np.zeros(10, np.float32),
        }

    def forward(self, x):
        """x: (N, 1, 28, 28) -> logits (N, 10); caches kept for backward."""
        p = self.params
        a1, c1 = conv_forward(x, p["W1"], p["b1"])
        r1 = relu(a1)
        s1, cp1 = maxpool_forward(r1)                    # (N, F1, 14, 14)
        a2, c2 = conv_forward(s1, p["W2"], p["b2"])
        r2 = relu(a2)
        s2, cp2 = maxpool_forward(r2)                    # (N, F2, 7, 7)
        flat = s2.reshape(len(x), -1)
        h_pre = flat @ p["W3"].T + p["b3"]
        h = relu(h_pre)
        logits = h @ p["W4"].T + p["b4"]
        self._cache = (c1, a1, cp1, c2, a2, cp2, s2.shape, flat, h_pre, h)
        return logits

    def loss_and_grads(self, x, y):
        p = self.params
        logits = self.forward(x)
        loss, dlogits = softmax_cross_entropy(logits, y)
        c1, a1, cp1, c2, a2, cp2, s2_shape, flat, h_pre, h = self._cache
        grads = {}
        grads["W4"] = dlogits.T @ h
        grads["b4"] = dlogits.sum(axis=0)
        dh = (dlogits @ p["W4"]) * (h_pre > 0)
        grads["W3"] = dh.T @ flat
        grads["b3"] = dh.sum(axis=0)
        ds2 = (dh @ p["W3"]).reshape(s2_shape)
        dr2 = maxpool_backward(ds2, cp2) * (a2 > 0)
        ds1, grads["W2"], grads["b2"] = conv_backward(dr2, c2)
        dr1 = maxpool_backward(ds1, cp1) * (a1 > 0)
        _, grads["W1"], grads["b1"] = conv_backward(dr1, c1)
        return loss, grads

    def predict(self, x, batch_size=256):
        preds = []
        for i in range(0, len(x), batch_size):
            preds.append(self.forward(x[i : i + batch_size]).argmax(axis=1))
        return np.concatenate(preds)

    def accuracy(self, x, y):
        return float((self.predict(x) == y).mean())

    def fit(self, X, y, X_val=None, y_val=None, epochs=4, batch_size=64,
            lr=1e-3, seed=42, verbose=True):
        """Train with Adam; returns per-epoch history dict of lists."""
        rng = np.random.default_rng(seed)
        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(v) for k, v in self.params.items()}
        beta1, beta2, eps, step = 0.9, 0.999, 1e-8, 0
        history = {"loss": [], "train_acc": [], "val_acc": []}
        for epoch in range(epochs):
            order = rng.permutation(len(X))
            losses = []
            for i in range(0, len(X), batch_size):
                idx = order[i : i + batch_size]
                loss, grads = self.loss_and_grads(X[idx], y[idx])
                losses.append(loss)
                step += 1
                for k in self.params:
                    g = grads[k].astype(np.float32)
                    m[k] = beta1 * m[k] + (1 - beta1) * g
                    v[k] = beta2 * v[k] + (1 - beta2) * g * g
                    m_hat = m[k] / (1 - beta1**step)
                    v_hat = v[k] / (1 - beta2**step)
                    self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)
            history["loss"].append(float(np.mean(losses)))
            history["train_acc"].append(self.accuracy(X[:2000], y[:2000]))
            if X_val is not None:
                history["val_acc"].append(self.accuracy(X_val, y_val))
            if verbose:
                msg = (f"epoch {epoch + 1}/{epochs}  loss={history['loss'][-1]:.4f}"
                       f"  train_acc(first 2000)={history['train_acc'][-1]:.4f}")
                if history["val_acc"]:
                    msg += f"  val_acc={history['val_acc'][-1]:.4f}"
                print(msg, flush=True)
        return history

    def save(self, path):
        np.savez(path, **self.params,
                 config=np.array([self.filters1, self.filters2, self.hidden]))

    @classmethod
    def load(cls, path):
        data = np.load(path)
        f1, f2, hidden = (int(v) for v in data["config"])
        model = cls(f1, f2, hidden)
        for k in model.params:
            model.params[k] = data[k]
        return model


# --------------------------------------------------------------------------
# Training entry point
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train-size", type=int, default=8000)
    parser.add_argument("--test-size", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    x_train, y_train, x_test, y_test = load_mnist()
    # Hold out the last 1,000 of the chosen train subsample as validation.
    X_pool, y_pool = subsample(x_train, y_train, args.train_size + 1000, rng)
    X_tr, y_tr = preprocess(X_pool[:-1000]), y_pool[:-1000].astype(int)
    X_val, y_val = preprocess(X_pool[-1000:]), y_pool[-1000:].astype(int)
    X_te_raw, y_te = subsample(x_test, y_test, args.test_size, rng)
    X_te, y_te = preprocess(X_te_raw), y_te.astype(int)
    print(f"train={len(X_tr)}  val={len(X_val)}  test={len(X_te)}"
          f"  (subsampled from 60,000 / 10,000)")

    model = NumpyCNN(seed=args.seed)
    start = time.time()
    history = model.fit(X_tr, y_tr, X_val, y_val, epochs=args.epochs,
                        batch_size=args.batch_size, lr=args.lr, seed=args.seed)
    runtime = time.time() - start
    test_acc = model.accuracy(X_te, y_te)
    train_acc = model.accuracy(X_tr[:2000], y_tr[:2000])
    print(f"test accuracy: {test_acc:.4f}   runtime: {runtime:.1f}s")

    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    model.save(artifacts / "model.npz")
    per_class = {
        str(d): round(float((model.predict(X_te[y_te == d]) == d).mean()), 4)
        for d in range(10)
    }
    metrics = {
        "model": "NumPy CNN: Conv(8,3x3)-ReLU-Pool-Conv(16,3x3)-ReLU-Pool-Dense(64)-Dense(10), Adam",
        "dataset": "MNIST canonical split (60,000 train / 10,000 test), subsampled as below",
        "train_size": int(len(X_tr)), "val_size": int(len(X_val)),
        "test_size": int(len(X_te)), "epochs": args.epochs,
        "batch_size": args.batch_size, "learning_rate": args.lr, "seed": args.seed,
        "history": {k: [round(v, 4) for v in vals] for k, vals in history.items()},
        "train_accuracy_first2000": round(train_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "per_class_test_accuracy": per_class,
        "runtime_seconds": round(runtime, 1),
    }
    (artifacts / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Wrote {artifacts / 'metrics.json'} and model.npz")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        epochs = range(1, args.epochs + 1)
        ax.plot(epochs, history["train_acc"], marker="o", label="train (first 2,000)")
        ax.plot(epochs, history["val_acc"], marker="s", label="validation")
        ax.set_xlabel("epoch"); ax.set_ylabel("accuracy"); ax.legend(); ax.grid(alpha=0.3)
        ax.set_title("NumPy CNN on MNIST")
        fig.tight_layout(); fig.savefig(artifacts / "training_curve.png", dpi=120)
    except ImportError:
        print("matplotlib not installed; skipping plot")


if __name__ == "__main__":
    main()
