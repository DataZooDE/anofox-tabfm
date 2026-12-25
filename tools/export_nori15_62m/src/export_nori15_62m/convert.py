"""nori.pt -> model.safetensors, byte-identical to the file ``tabfm_download`` writes beside the checkpoint.

The CPU reads nori.pt natively; the GPU graph refers to this file by byte offset, so its layout is fixed: sorted keys,
contiguous float32, no metadata. ``ExpectedWeightsHeaderShaFor("nori-1-5-62m", "regression")`` pins its header.
"""

from __future__ import annotations

import argparse
import pathlib

import torch
from safetensors.torch import save_file


def convert(ckpt_path, out_path) -> int:
    obj = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if not isinstance(obj, dict) or "model_state_dict" not in obj:
        raise ValueError(f"{ckpt_path}: expected a dict with a 'model_state_dict' entry")
    state = {}
    for key in sorted(obj["model_state_dict"]):
        value = obj["model_state_dict"][key]
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"{ckpt_path}: model_state_dict[{key!r}] is {type(value).__name__}, not a tensor")
        state[key] = value.detach().to(torch.float32).contiguous()
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(state, str(out))
    return len(state)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="convert_nori15_62m_weights")
    ap.add_argument("ckpt")
    ap.add_argument("out")
    args = ap.parse_args(argv)
    n = convert(args.ckpt, args.out)
    print(f"[convert_nori15_62m_weights] {n} tensors -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
