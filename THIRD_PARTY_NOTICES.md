# Third-party notices

anofox-tabfm bundles weight-free model graphs (ONNX files in `resources/`, compiled into the extension
binary). Model weights are never bundled; `tabfm_download` fetches them from their publishers. Where a
model's licence asks whoever distributes part of the model to keep a notice or an agreement with it, that
text is listed here, and `tabfm_list_models()` shows it in the `attribution` column.

## NVIDIA Kumo-Tabular (`kumo-tabular-small`, `-medium`, `-large`)

Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

The weights are licensed under the OpenMDW License Agreement, version 1.1 (OpenMDW-1.1). The agreement
defines "Model Materials" to include a model's architecture, so the graphs bundled here, which encode
Kumo-Tabular's architecture without its parameters, may be a portion of the Model Materials. We distribute
them under that reading: the agreement is retained verbatim in
[`resources/license_openmdw_1_1_nvidia.txt`](resources/license_openmdw_1_1_nvidia.txt), copied from the
`LICENSE` file of [nvidia/Kumo-Tabular](https://huggingface.co/nvidia/Kumo-Tabular) at revision
`b2f5a9d6404e3574df6c30cc6ae66a30b8e4f06f` (SHA-256
`44b43ed7b8e0f987dc5e90fb6cb4b901eccf0b14dc9f17a9033951603851d37d`), and the binary carries the same text.
The Kumo-Tabular code is Apache-2.0 (NVIDIA/structured-data-models).

This file records how we comply; it is not legal advice.

## Inpriora (`inpriora`)

Copyright (c) Ant Group and the Inpriora authors. Code and weights are Apache-2.0
([ai-for-data/inpriora](https://github.com/ai-for-data/inpriora)). The bundled graphs are exported from that code, which is
based in part on TabICL (Copyright (c) 2025 Soda team @ Inria, BSD-3-Clause) and adapts its bucket distribution from TabPFN
3.5 (Copyright (c) 2026 Prior Labs GmbH, Apache-2.0); the full texts are in that repository's `LICENSE`, `NOTICE` and
`THIRD_PARTY_NOTICES.md`.

## Synthefy Nori (`nori-30m`, `nori-1-5`, `nori-1-5-62m`)

Copyright 2026 Synthefy. Code and weights are Apache-2.0 ([Synthefy/synthefy-nori](https://github.com/Synthefy/synthefy-nori)). The
bundled graphs are exported from that code, which originated as a fork of LimiX (Apache-2.0,
[limix-ldm-ai/LimiX](https://github.com/limix-ldm-ai/LimiX)); the full texts are in its `LICENSE`, `NOTICE` and `licenses/`.

## ggml (`vendor/ggml`)

Copyright (c) 2023-2026 The ggml authors. MIT License; the full text is in [`vendor/anofox-ggml-adapter/vendor/ggml/LICENSE`](vendor/anofox-ggml-adapter/vendor/ggml/LICENSE).
ggml is compiled into the extension as the CPU inference engine (static, CPU backend only). Its source is a pinned
git submodule of anofox-ggml-adapter (`vendor/anofox-ggml-adapter`, MIT, Copyright (c) 2026 DataZoo GmbH), whose engine
sources are compiled in with it; no model weights or graphs come from either.

## GPU backend plugins (not part of the extension binary, not distributed by this repository)

The GPU plugins are built and published by anofox-ggml-adapter, as assets of its own GitHub release, and that release is
their distributor; `tabfm_download_runtime` / `tabfm_accelerate` fetch them from there. What they contain is summarised here for
tabfm's users. No build of the extension or of any plugin links ONNX Runtime or MIGraphX any more.

- **ggml CUDA plugin** (`libanofox_ggml-cuda_plugin.so`): ggml (above) with its CUDA backend, plus the
  NVIDIA CUDA runtime (`cudart`) and cuBLAS / cuBLASLt from CUDA Toolkit 12.8, **linked statically**. These
  are components NVIDIA lets applications redistribute under the CUDA Toolkit End User License Agreement
  (Attachment A). The plugin loads the NVIDIA driver (`libcuda.so.1`) from the user's system and ships no
  driver code.
- **ggml ROCm plugin** (`libanofox_ggml-rocm_plugin.so`): ggml with its HIP backend. It links HIP,
  hipBLAS and rocBLAS dynamically from the user's ROCm installation and bundles none of them.
- **MLX plugin** (`libanofox_mlx_plugin.dylib`): links Apple's `libmlx` / `libmlxc` (MIT) dynamically
  from the user's installation (`brew install mlx mlx-c`) and bundles neither.
