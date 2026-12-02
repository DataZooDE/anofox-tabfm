"""A float64 replica of what the engine feeds a `*_minimal` graph (src/tabfm_preprocess.cpp; same code as
tools/export_kumo/engine_ref.py), for the fixture's golden values: drop context-constant columns, z-score with the
population std + 1e-6, clip to +-100, two-stage 4-sigma bounds with the log1p soft clip; z-scored regression target."""

from __future__ import annotations

import numpy as np


def keep_columns(x_train: np.ndarray) -> np.ndarray:
    if x_train.shape[0] <= 1:
        return np.ones(x_train.shape[1], dtype=bool)
    return (x_train != x_train[:1]).any(axis=0)


def standardise_features(x: np.ndarray, s: int) -> np.ndarray:
    """x [T, H] float64, first s rows are the context -> [T, H'] float64 (constant columns dropped)."""
    x = np.asarray(x, dtype=np.float64)
    x = x[:, keep_columns(x[:s])]
    mean = x[:s].mean(axis=0)
    scale = np.sqrt(((x[:s] - mean) ** 2).mean(axis=0)) + 1e-6
    z = np.clip((x - mean) / scale, -100.0, 100.0)

    ddof1 = s > 1

    def mean_std(col, mask):
        vals = col[:s][~mask]
        m = vals.mean() if vals.size else 0.0
        var = ((vals - m) ** 2).sum()
        cnt = vals.size
        denom = (cnt - 1 if cnt > 1 else 1) if ddof1 else cnt
        return m, max(np.sqrt(var / (denom if denom else 1)), 1e-6)

    out = np.empty_like(z)
    for j in range(z.shape[1]):
        col = z[:, j]
        m1, s1 = mean_std(col, np.zeros(s, dtype=bool))
        masked = (col[:s] < m1 - 4 * s1) | (col[:s] > m1 + 4 * s1)
        m2, s2 = mean_std(col, masked)
        lo, hi = m2 - 4 * s2, m2 + 4 * s2
        v = np.maximum(-np.log1p(np.abs(col)) + lo, col)
        out[:, j] = np.minimum(np.log1p(np.abs(v)) + hi, v)
    return out


def standardise_target(y_train: np.ndarray) -> tuple[np.ndarray, float, float]:
    y = np.asarray(y_train, dtype=np.float64)
    mean = y.mean()
    std = np.sqrt(((y - mean) ** 2).mean())
    if std == 0.0:
        std = 1.0
    return (y - mean) / std, float(mean), float(std)


def engine_inputs(x, y_train, *, regression: bool):
    """(x [1,T,H'], y [1,S], (mean, std)) as float32, the two graph inputs, plus the target's inverse."""
    s = len(y_train)
    z = standardise_features(x, s).astype(np.float32)[None]
    if not regression:
        return z, np.asarray(y_train, dtype=np.float32)[None], (0.0, 1.0)
    yz, mean, std = standardise_target(y_train)
    return z, yz.astype(np.float32)[None], (mean, std)
