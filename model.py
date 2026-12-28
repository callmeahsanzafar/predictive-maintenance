"""Logistic regression implemented with NumPy (no scikit-learn required).

scikit-learn was not available in the development environment, so the model
is implemented directly: feature standardisation, L2-regularised gradient
descent with class weighting (failures are rare), and a sigmoid output that
is interpreted as a risk score. Swapping in scikit-learn's LogisticRegression
or a gradient-boosted model later only requires replacing this module; the
feature and evaluation code stays the same.
"""
from __future__ import annotations

import numpy as np


class LogisticRegressionNumpy:
    def __init__(self, learning_rate: float = 0.1, epochs: int = 600,
                 l2: float = 1e-3, seed: int = 0):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.seed = seed
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.bias_: float = 0.0
        self.loss_history_: list[float] = []

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionNumpy":
        rng = np.random.default_rng(self.seed)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ < 1e-9] = 1.0
        Xs = (X - self.mean_) / self.std_
        n, d = Xs.shape
        self.weights_ = rng.normal(0, 0.01, d)
        self.bias_ = 0.0
        # Class weighting: positives are rare, so weight them up to balance.
        pos = max(int(y.sum()), 1)
        neg = max(n - pos, 1)
        sample_weight = np.where(y == 1, n / (2.0 * pos), n / (2.0 * neg))
        yf = y.astype(np.float64)
        for _ in range(self.epochs):
            p = self._sigmoid(Xs @ self.weights_ + self.bias_)
            error = (p - yf) * sample_weight
            grad_w = Xs.T @ error / n + self.l2 * self.weights_
            grad_b = error.sum() / n
            self.weights_ -= self.learning_rate * grad_w
            self.bias_ -= self.learning_rate * grad_b
            eps = 1e-12
            loss = -np.average(yf * np.log(p + eps)
                               + (1 - yf) * np.log(1 - p + eps),
                               weights=sample_weight)
            self.loss_history_.append(float(loss))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("Model is not fitted yet")
        Xs = (X - self.mean_) / self.std_
        return self._sigmoid(Xs @ self.weights_ + self.bias_)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    def top_features(self, feature_names: list[str], k: int = 8) -> list[dict]:
        order = np.argsort(-np.abs(self.weights_))[:k]
        return [{"feature": feature_names[i],
                 "weight": round(float(self.weights_[i]), 4)} for i in order]
