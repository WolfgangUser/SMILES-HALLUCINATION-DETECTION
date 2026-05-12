"""
probe.py — Hallucination probe classifier.

Architecture:
  - StandardScaler preprocessing
  - PCA dimensionality reduction (keeps 95% variance)
  - Ensemble: MLP + Logistic Regression, averaged probabilities
  - Threshold tuned on validation set (maximise F1)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler


# ── MLP definition ────────────────────────────────────────────────────────────

class _MLP(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# ── Main probe ────────────────────────────────────────────────────────────────

class HallucinationProbe(nn.Module):
    """Ensemble (MLP + Logistic Regression) hallucination probe."""

    def __init__(self) -> None:
        super().__init__()
        self._scaler = StandardScaler()
        self._pca: PCA | None = None
        self._mlp: _MLP | None = None
        self._lr: LogisticRegression | None = None
        self._threshold: float = 0.5
        # ensemble weights [mlp_weight, lr_weight] — tuned in fit()
        self._weights = np.array([0.6, 0.4])

    # ------------------------------------------------------------------
    def _build_network(self, input_dim: int) -> None:
        self._mlp = _MLP(input_dim)

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._mlp is None:
            raise RuntimeError("Call fit() before forward().")
        return self._mlp(x)

    # ------------------------------------------------------------------
    def _preprocess(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        """Scale → PCA."""
        if fit:
            X = self._scaler.fit_transform(X)
            n_components = min(X.shape[0] - 1, X.shape[1], 256)
            self._pca = PCA(n_components=n_components, random_state=42)
            X = self._pca.fit_transform(X)
        else:
            X = self._scaler.transform(X)
            X = self._pca.transform(X)
        return X

    # ------------------------------------------------------------------
    def _fit_mlp(
        self,
        X_t: torch.Tensor,
        y_t: torch.Tensor,
        pos_weight: torch.Tensor,
    ) -> None:
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(
            self._mlp.parameters(), lr=3e-4, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=400, eta_min=1e-5
        )

        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader  = torch.utils.data.DataLoader(
            dataset, batch_size=64, shuffle=True
        )

        self._mlp.train()
        for _ in range(400):
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = criterion(self._mlp(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self._mlp.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
        self._mlp.eval()

    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> "HallucinationProbe":
        """Train MLP + Logistic Regression ensemble."""
        X_proc = self._preprocess(X, fit=True)

        # -- Logistic Regression (fast, strong baseline on tabular data)
        n_pos = int(y.sum())
        n_neg = len(y) - n_pos
        cw = {0: 1.0, 1: n_neg / max(n_pos, 1)}
        self._lr = LogisticRegression(
            C=0.1,
            class_weight=cw,
            max_iter=2000,
            solver="lbfgs",
            random_state=42,
        )
        self._lr.fit(X_proc, y)

        # -- MLP
        self._build_network(X_proc.shape[1])
        X_t = torch.from_numpy(X_proc).float()
        y_t = torch.from_numpy(y.astype(np.float32))
        pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32)
        self._fit_mlp(X_t, y_t, pos_weight)

        return self

    # ------------------------------------------------------------------
    def fit_hyperparameters(
        self, X_val: np.ndarray, y_val: np.ndarray
    ) -> "HallucinationProbe":
        """Tune ensemble weights and decision threshold on validation set."""
        # Search ensemble weights
        best_f1 = -1.0
        best_w  = self._weights.copy()

        for alpha in np.linspace(0.0, 1.0, 11):
            self._weights = np.array([alpha, 1.0 - alpha])
            probs = self.predict_proba(X_val)[:, 1]
            for t in np.linspace(0.2, 0.8, 61):
                preds = (probs >= t).astype(int)
                score = f1_score(y_val, preds, zero_division=0)
                if score > best_f1:
                    best_f1 = score
                    best_w  = self._weights.copy()
                    self._threshold = float(t)

        self._weights = best_w
        return self

    # ------------------------------------------------------------------
    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= self._threshold).astype(int)

    # ------------------------------------------------------------------
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_proc = self._preprocess(X, fit=False)

        # MLP probabilities
        X_t = torch.from_numpy(X_proc).float()
        with torch.no_grad():
            logits = self._mlp(X_t)
            mlp_prob = torch.sigmoid(logits).numpy()  # (n,)

        # LR probabilities
        lr_prob = self._lr.predict_proba(X_proc)[:, 1]  # (n,)

        # Weighted ensemble
        w_mlp, w_lr = self._weights
        prob_pos = w_mlp * mlp_prob + w_lr * lr_prob
        return np.stack([1.0 - prob_pos, prob_pos], axis=1)