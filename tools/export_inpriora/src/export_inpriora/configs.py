"""Architecture dimensions: the published checkpoints' config.json, and a tiny random-init fixture.

``real`` is transcribed from ``ai-for-data/inpriora`` @ 8c41fb1a (classifier/config.json, regressor/config.json; the
real-weight test compares it with the files). ``fixture`` keeps every structural feature at tiny dims: two column blocks,
two row blocks (the last one is the read-out), several CLS tokens, and more than one ICL layer."""

from __future__ import annotations

from dataclasses import dataclass

REVISION = "8c41fb1a17dc775cf5c2d76bbe91097d55a040c9"

_COMMON = dict(column_gain_limit=4.0, icl_gain_limit=6.7415, gain_reference_log_n=7.761488250497735, rank_channel=True)
_REAL = dict(embed_dim=128, column_blocks=2, column_heads=8, column_inducing_points=128, row_blocks=3, row_heads=8,
             row_cls_tokens=4, icl_blocks=24, icl_heads=8, ff_factor=4.0, **_COMMON)
_FIXTURE = dict(embed_dim=16, column_blocks=2, column_heads=2, column_inducing_points=6, row_blocks=2, row_heads=2,
                row_cls_tokens=2, icl_blocks=2, icl_heads=2, ff_factor=2.0, **_COMMON)


@dataclass(frozen=True)
class ExportConfig:
    name: str
    task: str
    model: dict
    example: tuple = (24, 7, 15)                       # (T, H, S) for tracing
    # all different from `example`: odd / even H, H = 1, 2, 3 (the window count's edge cases), S close to T
    parity_shapes: tuple = ((40, 10, 25), (33, 5, 20), (17, 1, 9), (12, 2, 11), (30, 3, 2))


def get(name: str, task: str) -> ExportConfig:
    dims = {"real": _REAL, "fixture": _FIXTURE}[name]
    if task == "classification":
        head = dict(model_type="classifier", native_classes=10 if name == "real" else 3)
    else:
        head = dict(model_type="regressor", regression_buckets=5000 if name == "real" else 40)
    return ExportConfig(name, task, {**dims, **head})
