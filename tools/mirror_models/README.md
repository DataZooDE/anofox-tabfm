# Rebuild the TabFM model mirror

`rebuild.py` creates the complete upload tree for
[datazoo/anofox-tabfm-models](https://huggingface.co/datazoo/anofox-tabfm-models).
It never uploads. Python 3.11+ and a built anofox-tabfm DuckDB CLI are required;
PyTorch, safetensors and Hugging Face Python packages are not required.

```sh
python3 tools/mirror_models/rebuild.py \
  --duckdb build/release/duckdb \
  --source-cache "$HOME/.cache/anofox-tabfm" \
  --out /home/jr/Projects/datazoo/hf-staging/anofox-tabfm-models
```

The output must be outside this repository. A system-library build is also
supported (`--duckdb build/stage1/duckdb`). `--source-cache` is optional: missing
sources are fetched from the pinned upstream URLs. Existing source files are
hashed before reuse; a mismatch is fatal. The script never writes to the source
cache. It builds in a temporary directory beside staging and removes that work
directory when finished. Unexpected old staging files are rejected rather than
silently left in the upload.

`catalog.json` pins every upstream repository, commit, file, size and SHA-256,
and each final artifact's SHA-256, size and expected safetensors header hash.
Source hashes were verified against Hugging Face's LFS metadata at those exact
revisions. These are the current registry revisions, including Nori 1.5's Model
v3 revision `67cfc16070d439990522e2a394fbb4f19273baaa`; `nori-1-5-62m` pins the later
revision `91af7346989f7e00603561ae111909df64628622` of the same repository.

The script copies unchanged upstream safetensors byte-for-byte. For checkpoints,
it seeds an isolated cache with the verified upstream file and calls the
extension's native converter through `tabfm_download`. It does **not** copy an
existing converted cache. The existing aliases, float32 conversion, tensor
selection and deterministic header serialization are preserved. The final body
and header must match their pins; optimizer/training state is not shipped.
Shared TabDPT files appear once per model, serving both tasks.

`documents.json` pins the bytes and provenance of original model cards, licenses,
notices and supplementary license texts. Model cards declare the permissive
weight licenses at the pinned HF revisions. Where HF has no separate LICENSE,
the corresponding original-project license is retained from a pinned GitHub
commit, or the standard Apache-2.0 text is used. Nori's original NOTICE and its
referenced license collection are included. Each generated model card names the
original authors, task-specific source revision and conversion. `license_link`
is always an HTTPS URL.

The root manifest records sizes and SHA-256 for every other staged file; a
manifest cannot include its own hash. `hf_revision: null` intentionally denotes
an upload that has not happened yet. No model is quantized in this stage.

## Registry pins and publication handoff

The generated `src/include/tabfm_mirror_catalog.hpp` supplies only the eligible
models' download metadata; their upstream cache repository/revision stays the
same. The explicit `HF_MODEL_MIRROR_REVISION` placeholder has a TODO and never
uses `main`. Before an upload exists it yields a 404 and the downloader uses the
pinned upstream fallback. The generated header must agree with the catalog:

```sh
python3 tools/mirror_models/rebuild.py --write-header
```

After the orchestrator uploads and reviews the repository, replace `REVISION`
in the rebuild script with the uploaded commit, regenerate the header, rebuild
and validate. Do not select a moving branch. This script performs none of those
external publication operations. The runtime override
`SET anofox_tabfm_model_base_url = 'file:///path/to/staging';` points directly to
the directory containing the model subfolders; it does not change content hashes.

## Validation

[Recorded Stage 2 results](VALIDATION.md) include all functional checks, exact
prediction comparisons and the performance acceptance limitation. Raw samples
and controls are retained in `validation.json`.

The `[mirror]` C++ tests use a recording filesystem and small existing fixtures,
and run as part of the full extension C++ suite. They cover fallback, corruption,
cache migration, file URLs, pinned source selection, attribution and conversion-free
inference. The normal SQL and real-model accuracy tests remain applicable.

Preserve the unmodified baseline CLI before rebuilding the extension. The paired
validation uses the repository's 200-row fresh-download sample (150 context,
50 query), checks **all output columns exactly**, profiles warm calls with two
engine threads, and measures process peak RSS via `wait4` on Linux:

```sh
python3 tools/mirror_models/validate.py \
  --baseline build/reference/duckdb --duckdb build/stage1/duckdb \
  --staging /home/jr/Projects/datazoo/hf-staging/anofox-tabfm-models \
  --out build/mirror-validation
DATAZOO_DISABLE_TELEMETRY=1 ./build/stage1/test/unittest '[tabfm]'
DATAZOO_DISABLE_TELEMETRY=1 ./build/stage1/test/unittest 'test/*'
DATAZOO_DISABLE_TELEMETRY=1 TABFM_REAL_WEIGHTS=1 \
  ./build/stage1/test/unittest test/sql/tabfm_real_models.test
```

Validation first downloads every eligible default from staging into an empty
temporary cache beside the source cache (the same filesystem, not `/tmp`, which
may be tmpfs) and checks that no checkpoint exists. It checks every staged compute file
against the old cache's bytes, then compares predictions from those independent
cache paths. `results.json` contains timing samples and RSS, not only averages.
Run timings on an otherwise idle host; other workloads can dominate small
source-resolution changes. Use `--mirror-first` with a separate `--out` directory
to check execution-order drift, or `--models` to repeat a subset. Timing and RSS
ratios are measurements, not automatic pass/fail gates. The repository accuracy suite uses its full sample
and independently checks model-quality floors. GPU-specific tests require their
hardware and opt-in environment variables.

## Default artifact sizes

Exact bytes, summed across tasks with shared files counted once. All unchanged
safetensors and all converted outputs match the previous compute files byte for
byte. The upload tree also contains model cards and retained license documents.

| Model | Pinned upstream bytes | Mirror compute bytes |
|---|---:|---:|
| kumo-tabular-large | 1,717,759,293 | 1,717,537,116 |
| kumo-tabular-medium | 496,262,591 | 496,040,156 |
| kumo-tabular-small | 223,905,501 | 223,774,332 |
| mitra | 605,401,044 | 605,401,044 |
| mitra-v2 | 609,494,856 | 609,494,856 |
| nori-1-5 | 83,189,556 | 83,081,860 |
| nori-1-5-62m | 250,493,023 | 250,366,500 |
| nori-30m | 117,093,952 | 116,933,180 |
| orion-bix | 314,653,437 | 108,241,488 |
| orion-msp | 335,545,028 | 111,629,240 |
| tabdpt | 254,098,072 | 254,098,072 |
| tabdpt-v1-3 | 252,233,296 | 252,233,296 |
| tabicl-v2 | 224,692,632 | 224,479,604 |
