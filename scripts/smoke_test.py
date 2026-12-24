#!/usr/bin/env python3
"""Post-build smoke test: does the shipped artifact actually load and work?

Everything else in CI exercises ``build/release/duckdb`` -- a shell with the
extension *statically linked in*. That never loads the ``.duckdb_extension``
file users install, so it cannot catch an artifact that builds green but will
not instantiate. quack-oauth's wasm side-module is the standing example: it
"builds green but won't instantiate in the browser".

This downloads the OFFICIAL DuckDB CLI for the exact target version, installs
the artifact into it, loads it, and calls a real function -- which is what a
user does, and the only thing that proves the artifact works on this platform.

Usage:
    python3 scripts/smoke_test.py <extension_path> <duckdb_version> <arch>

    arch is the DuckDB arch name used by the build matrix, e.g. linux_amd64.
"""

from __future__ import annotations

import os
import platform
import subprocess
import urllib.error
import tarfile
import sys
import tempfile
import urllib.request
import zipfile

# ── Per-repo configuration ───────────────────────────────────────────────────
# The only two values that change between repositories.
EXTENSION_NAME = "anofox_tabfm"

# A function that must exist and be callable with no network, no credentials
# and no external service. Loading proves the shared object resolves; it does
# not prove the registered functions work, because symbols can resolve lazily
# and only fail when actually called. Verified against a real build of this
# extension before being committed.
SMOKE_QUERY = "SELECT count(*) AS n FROM anofox_tabfm_devices();"

# End-to-end inference on the shipped artifact. devices() proves functions are
# callable; it never touches the inference engine. This registers the committed
# weight-free fixture model (no network, no license gate) and runs a real
# classify through the ggml session — the code path a user hits first, and the
# one a green build has already shipped broken once (an artifact can resolve
# lazily and only fail at Run). The final SELECT is the house served-by proof:
# "it returned rows" is also what a silently wrong device prints.
_FIXTURES = "{fixtures}"  # substituted with an absolute path at runtime
INFERENCE_QUERY = f"""
CALL anofox_tabfm_register_model(
  id := 'smoke-fixture', base_dir := '{_FIXTURES}',
  classification_graph := 'graph_fixture.onnx',
  classification_weights := 'model.safetensors',
  classification_tensor_map := 'tensor_map_fixture.json',
  license := 'fixture-mit', preprocessing_profile := 'tabfm_v1_minimal');
SET anofox_tabfm_device = 'cpu';
CREATE TABLE smoke_t AS SELECT * FROM (VALUES
  (0.5, 1.0, 'c0'), (1.5, 0.2, 'c1'), (2.5, -1.0, 'c0'),
  (0.2, 0.8, 'c0'), (1.1, 0.4, 'c1'), (3.0, -0.5, 'c1'),
  (1.3, 0.3, NULL), (2.4, -0.2, NULL)) v(f1, f2, label);
SELECT count(*) FILTER (WHERE yhat IS NOT NULL) FROM anofox_tabfm_classify('smoke_t', 'label', model := 'smoke-fixture');
SELECT DISTINCT device FROM anofox_tabfm_models() WHERE model = 'smoke-fixture';
"""
# The CALL echoes a registration row first; the contract is the tail:
# non-NULL prediction count (a session emitting NaN/garbage still counts
# plain rows -- yhat must actually exist), then the serving device.
INFERENCE_EXPECT = ["8", "cpu"]

# DuckDB 2.0+ only: the `tabfm` SQL dialect, run on the same fixture model after
# the statements above. A dialect compiled out of the artifact fails here: the
# build stays green and its sqllogictests are skipped, so nothing else in the
# build matrix would notice.
DIALECT_QUERY = """
SET current_dialect = 'tabfm';
SELECT count(*) FILTER (WHERE yhat IS NOT NULL)
FROM (PREDICT CLASS label FROM smoke_t MODEL 'smoke-fixture');
"""
DIALECT_EXPECT = "8"
# ─────────────────────────────────────────────────────────────────────────────

ARCH_TO_CLI_ZIP: dict[str, str] = {
    "linux_amd64": "duckdb_cli-linux-amd64.zip",
    "linux_arm64": "duckdb_cli-linux-aarch64.zip",
    "linux_amd64_musl": "duckdb_cli-linux-amd64.zip",
    "osx_amd64": "duckdb_cli-osx-universal.zip",
    "osx_arm64": "duckdb_cli-osx-universal.zip",
    "windows_amd64": "duckdb_cli-windows-amd64.zip",
}


# DuckDB 2.0 renamed the release assets to hyphenated tarballs, e.g.
# duckdb-cli-linux-amd64.tar.gz. Releases before 2.0 only have the zips above.
ARCH_TO_CLI_TARBALL: dict[str, str] = {
    "linux_amd64": "duckdb-cli-linux-amd64.tar.gz",
    "linux_arm64": "duckdb-cli-linux-arm64.tar.gz",
    "linux_amd64_musl": "duckdb-cli-linux-amd64-musl.tar.gz",
    "osx_amd64": "duckdb-cli-osx-amd64.tar.gz",
    "osx_arm64": "duckdb-cli-osx-arm64.tar.gz",
    "windows_amd64": "duckdb-cli-windows-amd64.tar.gz",
}


def _download_duckdb_cli(version: str, arch: str, dest_dir: str) -> str:
    if arch not in ARCH_TO_CLI_ZIP:
        raise SystemExit(
            f"Unsupported arch '{arch}'. Supported: {sorted(ARCH_TO_CLI_ZIP)}"
        )

    # Try the 2.0+ tarball first, then the pre-2.0 zip; a release has only one.
    base = f"https://github.com/duckdb/duckdb/releases/download/{version}"
    candidates = [ARCH_TO_CLI_TARBALL[arch], ARCH_TO_CLI_ZIP[arch]]
    archive = None
    for name in candidates:
        url = f"{base}/{name}"
        path = os.path.join(dest_dir, name)
        print(f"Downloading official DuckDB {version} CLI ({arch}):\n  {url}")
        try:
            urllib.request.urlretrieve(url, path)
        except urllib.error.HTTPError as err:
            if err.code == 404:
                print(f"  not published ({err.code}), trying the next name")
                continue
            raise
        archive = path
        break
    if archive is None:
        raise SystemExit(f"No DuckDB CLI asset for {version}/{arch}: tried {candidates}")

    if archive.endswith(".zip"):
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(dest_dir)
    else:
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(dest_dir)

    bin_name = "duckdb.exe" if platform.system() == "Windows" else "duckdb"
    binary = os.path.join(dest_dir, bin_name)
    if not os.path.isfile(binary):
        raise SystemExit(
            f"DuckDB binary not found after extracting {os.path.basename(archive)}: {binary}"
        )

    if platform.system() != "Windows":
        os.chmod(binary, 0o755)
    return binary


def _run_sql(duckdb_bin: str, sql: str, home: str) -> subprocess.CompletedProcess:
    # An isolated HOME keeps the developer's real ~/.duckdb untouched, and
    # -unsigned is required because a locally built artifact is not signed.
    env = dict(os.environ)
    env["HOME"] = home
    env["USERPROFILE"] = home
    # No telemetry from CI, and no network dependence in the smoke path.
    env["DATAZOO_DISABLE_TELEMETRY"] = "1"
    return subprocess.run(
        [duckdb_bin, "-unsigned", "-noheader", "-list", "-c", sql],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )


def _fail(message: str, proc: subprocess.CompletedProcess | None = None) -> None:
    out = ""
    if proc is not None:
        out = f"\n  exit code : {proc.returncode}\n"
        if proc.stdout:
            out += f"  stdout    : {proc.stdout.strip()}\n"
        if proc.stderr:
            out += f"  stderr    : {proc.stderr.strip()}\n"
    raise SystemExit(f"Smoke test FAILED: {message}{out}")


def run_smoke_test(extension_path: str, duckdb_version: str, arch: str) -> None:
    if not os.path.isfile(extension_path):
        raise SystemExit(f"Smoke test FAILED: artifact not found: {extension_path}")

    # Forward slashes work in DuckDB SQL on every platform, Windows included.
    ext = extension_path.replace("\\", "/")

    with tempfile.TemporaryDirectory() as tmpdir:
        duckdb_bin = _download_duckdb_cli(duckdb_version, arch, tmpdir)
        home = os.path.join(tmpdir, "home")
        os.makedirs(home, exist_ok=True)

        print(
            f"\nSmoke test\n"
            f"  extension : {extension_path}\n"
            f"  duckdb    : {duckdb_version} ({arch})\n"
        )

        # 1. Install -- catches a truncated or wrong-platform artifact.
        print("[1/4] Installing the artifact into a stock CLI")
        proc = _run_sql(duckdb_bin, f"INSTALL '{ext}';", home)
        if proc.returncode != 0:
            _fail("the artifact is not installable on this platform", proc)

        # 2. Load, and confirm DuckDB itself agrees it loaded.
        print("[2/4] Loading and checking duckdb_extensions()")
        proc = _run_sql(
            duckdb_bin,
            f"LOAD {EXTENSION_NAME};\n"
            f"SELECT loaded FROM duckdb_extensions() "
            f"WHERE extension_name = '{EXTENSION_NAME}';",
            home,
        )
        if proc.returncode != 0:
            _fail(f"{EXTENSION_NAME} did not load", proc)
        if "true" not in (proc.stdout or "").lower():
            _fail(
                f"{EXTENSION_NAME} does not report loaded=true. An artifact that "
                f"builds green but will not instantiate is exactly what this "
                f"test exists to catch",
                proc,
            )

        # 3. Call a real function -- loading alone does not prove the registered
        #    functions work.
        print(f"[3/4] Calling a real function:\n      {SMOKE_QUERY}")
        proc = _run_sql(duckdb_bin, f"LOAD {EXTENSION_NAME};\n{SMOKE_QUERY}", home)
        if proc.returncode != 0:
            _fail("the smoke query failed", proc)
        if not (proc.stdout or "").strip():
            _fail("the smoke query returned no output", proc)
        print(f"      -> {proc.stdout.strip()}")

        # 4. Real inference through the ggml engine on the fixture model, plus the
        #    served-by proof that the CPU backend actually ran it.
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        fixtures = os.path.join(repo_root, "test", "fixtures").replace("\\", "/")
        if not os.path.isdir(fixtures):
            _fail(f"fixture directory not found: {fixtures}")
        sql = INFERENCE_QUERY.replace(_FIXTURES, fixtures)
        print("[4/4] CPU inference on the committed fixture model")
        proc = _run_sql(duckdb_bin, f"LOAD {EXTENSION_NAME};\n{sql}", home)
        if proc.returncode != 0:
            _fail("fixture-model inference failed", proc)
        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        if lines[-2:] != INFERENCE_EXPECT:
            _fail(
                f"inference output mismatch: expected {INFERENCE_EXPECT}, got {lines}. "
                f"The second value is the serving device — anything but 'cpu' "
                f"means the session was not served where claimed",
                proc,
            )
        print(f"      -> rows={lines[-2]} served_by={lines[-1]}")
        if int(duckdb_version.lstrip("v").split(".")[0]) >= 2:
            print("[dialect] A `tabfm` dialect statement on the same model")
            dialect = _run_sql(duckdb_bin, f"LOAD {EXTENSION_NAME};\n{sql}\n{DIALECT_QUERY}", home)
            rows = [ln.strip() for ln in (dialect.stdout or "").splitlines() if ln.strip()]
            if dialect.returncode != 0 or rows[-1:] != [DIALECT_EXPECT]:
                _fail("the `tabfm` SQL dialect did not work", dialect)
            print(f"      -> rows={rows[-1]}")
        # Regression guard: no onnx library is linked any more (the engine parses the graph itself). One that
        # registered the ONNX operator schemas at static-init time printed hundreds of "Schema error ... already
        # registered" lines on the first model run.
        noise = [ln for ln in (proc.stderr or "").splitlines() if "already registered" in ln]
        if noise:
            _fail(f"the first model run printed {len(noise)} ONNX schema registration error(s) on stderr, "
                  f"e.g. {noise[0][:200]!r}")

    print(f"\nSmoke test PASSED ({EXTENSION_NAME} on {arch})")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(
            f"Usage: {sys.argv[0]} <extension_path> <duckdb_version> <arch>"
        )
    run_smoke_test(
        extension_path=sys.argv[1],
        duckdb_version=sys.argv[2],
        arch=sys.argv[3],
    )
