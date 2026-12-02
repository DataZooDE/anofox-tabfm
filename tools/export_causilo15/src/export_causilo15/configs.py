"""``real`` is the ``model`` block of nums-ai/causilo-1.5 @ c2109e22 classifier/ and regressor/config.json (the real-weight
test compares them); heads, latents and frequency counts are constants of upstream's code, so ``fixture`` only shrinks the
width and the depths."""

from __future__ import annotations

from dataclasses import dataclass

REVISION = "c2109e225b6cad0e827acf2e454c82fc550f5e7e"


@dataclass(frozen=True)
class ExportConfig:
    name: str
    task: str
    model: dict
    example: tuple = (24, 7, 15)                       # (T, H, S) for tracing
    parity_shapes: tuple = ((40, 10, 25), (33, 5, 20), (17, 1, 9), (12, 2, 11), (30, 3, 2))


def get(name: str, task: str) -> ExportConfig:
    dims = {"real": dict(width=256, column_depth=8, prediction_depth=24),
            "fixture": dict(width=8, column_depth=2, prediction_depth=2)}[name]
    return ExportConfig(name, task, dict(max_classes=10 if task == "classification" else 0, **dims))
