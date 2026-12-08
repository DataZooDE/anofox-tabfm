# q8 variant gates

Offline packing, frozen fixtures and gates for [the design](../../docs/Q8_VARIANTS.md).
Use `uv run` for Python. No tool here downloads weights or uploads artifacts.

```sh
# Generate the tiny synthetic F32/U8 safetensors pair using the adapter encoder:
uv run tools/q8_variants/make_tiny.py
# Verify the gate's fail-closed quality checks:
uv run --no-project python -m unittest discover -s tools/q8_variants -p test_gate.py -v
# Original production sources must be clean; committed test changes are fine:
TABFM_Q8_REAL_WEIGHTS=1 DATAZOO_DISABLE_TELEMETRY=1 uv run --no-project python tools/q8_variants/gate.py capture
# Stage 2: pack verified cached weights and copy pinned local license documents:
DATAZOO_DISABLE_TELEMETRY=1 uv run --offline tools/q8_variants/pack.py
uv run --offline tools/q8_variants/test_pack.py
# Candidate registration avoids exposing unapproved names in the built-in registry:
TABFM_Q8_REAL_WEIGHTS=1 DATAZOO_DISABLE_TELEMETRY=1 uv run --offline --no-project python tools/q8_variants/gate.py compare --candidate-root hf-staging/anofox-tabfm-models --out build/q8-stage2-gates
uv run --offline --no-project python tools/q8_variants/report.py
```

`capture --resume` verifies existing output hashes, source hashes, protocol and
binary identity before skipping completed cases; it never replaces an oracle.
`--models tabdpt` restricts an exploratory invocation; shipping requires all
cases/tasks and platform evidence. Default input weights are under
`~/.cache/anofox-tabfm`. `--cache` and `--duckdb` override those locations.

`generate` reproduces the committed synthetic inputs, using the fixed seeds.
Do not change them or the policy after seeing variant results. Each candidate
has 384 classification queries; all except Orion-BiX also have 384 regression
queries. Every task has a 1,024-context case. Labels/truth are excluded from the
query relation and only four named features enter inference.

Outputs under `build/q8-gates/` retain SQL logs, all process resource samples and
comparison results. Baseline CSVs and their provenance live under
`test/fixtures/q8_variants/fp32/`; they contain predictions, not model weights.
Capture resource numbers are not a performance comparison. Compare starts six
cold processes per case in AB/BA/AB order, reports medians and fails on any
quality, RSS or latency violation. The complete shipping decision also needs
platform evidence and staged download-size/license verification as specified in
the design; a partial `--models` run cannot establish those gates.

Stage 1 is complete: [recorded evidence](evidence/stage1.json) covers seven red
C++ cases, the red opt-in SQL/harness runs, 100 passing related C++ cases, four
passing harness tests, and all 27 original fp32 captures. See
[the orchestrator checkpoint](../../.codex-commits.md) for exact commands and the
build environment. The orchestrator committed Stage 1 as `1ef95f8`.

`pack.py` keeps non-matrix tensors in F32, folds static transposes, and uses the
adapter's q8_0 encoder for eligible MatMul/Gemm weights. Scalar rank is preserved.
All source weights and license documents must already exist locally with the
pinned hashes. `--out` permits an independent reproducibility run; compare every
file listed in the resulting manifests. No runtime quantization is performed.

The root staging manifest marks every entry as an unapproved candidate and
retains `PENDING_Q8_UPLOAD` until the orchestrator's pin commit. Files existing
in staging do not imply upload approval. Publication requires all gates,
including macOS arm64 and Windows amd64 execution evidence. Candidate latency
includes the manifest-registration call before the same SQL prediction workload.
