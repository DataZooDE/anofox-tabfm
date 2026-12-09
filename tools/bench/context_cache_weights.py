"""Verify/fetch only #37's pinned mirror weights; no upstream fallback or TabPFN.

uv run python tools/bench/context_cache_weights.py --models orion-bix --download
Without --download this is a read-only provenance check of the existing cache.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import urllib.request

from context_cache import MODELS

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", default=",".join(MODELS[1:]))
    p.add_argument("--cache", type=Path, default=Path.home() / ".cache/anofox-tabfm")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    models = args.models.split(",")
    if set(models) - set(MODELS): p.error("model outside #37 scope")
    catalog = json.loads((ROOT / "tools/mirror_models/catalog.json").read_text())
    header = (ROOT / "src/include/tabfm_mirror_catalog.hpp").read_text()
    revision = re.search(r'HF_MODEL_MIRROR_REVISION = "([a-f0-9]+)"', header)[1]
    for model in models:
        for task, item in catalog["models"][model]["tasks"].items():
            path = args.cache / (item["repo"].replace("/", "__") + "@" + item["revision"]) / item["path"]
            url = f'https://huggingface.co/{catalog["repository"]}/resolve/{revision}/{item["mirror_path"]}'
            if not path.exists() and args.download:
                path.parent.mkdir(parents=True, exist_ok=True)
                partial = path.with_suffix(".part")
                urllib.request.urlretrieve(url, partial)
                with partial.open("rb") as f:
                    assert hashlib.file_digest(f, "sha256").hexdigest() == item["sha256"], f"digest mismatch: {url}"
                partial.replace(path)
            with path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            if digest != item["sha256"]: raise RuntimeError(f"digest mismatch: {path}")
            print(json.dumps({"model": model, "task": task, "mirror_url": url, "sha256": digest,
                              "bytes": path.stat().st_size}), flush=True)


if __name__ == "__main__":
    main()
