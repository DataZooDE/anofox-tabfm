"""Export-friendly patches for Nori 1.5 62M (upstream code and weights Apache-2.0).

Upstream is ``synthefy-nori`` from PyPI, pinned in pyproject.toml and patched at RUNTIME; none of its source is copied.
Every patch keeps the original as ``_upstream_*`` so the tests can prove the replacement equal to it. The numbering
follows tools/export_nori, whose patches 3-6, 8 and 9 this encoder needs unchanged:

  1. ``FeaturesTransformer.forward``: regression only, no y-token embedding (computed and discarded upstream), the label
     pad taken as the tail of a T-long tensor, and circular feature groups by slicing a repeated table instead of
     ``torch.roll``, whose shift modulo a symbolic width does not export.
  2. ``QASSMaxScaling.forward``: log(S) from a symbolic sum instead of ``math.log(float(S))``; plus the ``gate_only`` mode.
  3. ``ValidFeatureEncoder.forward`` without ``int(eval_pos)``.
  4. ``NormalizationEncoder.forward`` without the ``std[:] = 1`` branch on a symbolic length (the export has S >= 2).
  5. ``PromptQuantilePLEEncoder.forward`` without ``int(eval_pos)``.
  6. ``nn.ReLU`` as ``clamp(min=0)`` (MLX has no Relu).
  7. ``_get_context_row_attention_update`` without Python branches on S: context rows scale by the fixed key count,
     query rows by log(S). Upstream's shortcut for S == 512 is the same function.
  8. the ramp code of tied bins by counting (ONNX has no cummax / cummin).
  9. the decimal exponent by comparisons (ONNX has no Log10).
 10. ``TwoPhaseEncoder.is_readback_projection_folded`` is always False: upstream folds two matrices into one above 171
     cells, a branch on the table size that only reassociates the same product.
 11. ``RenormalizedQKGain.forward`` written out, so the second norm is the RMS-norm pattern the engine already fuses.
"""

from __future__ import annotations

import torch

_APPLIED = False


def circular_groups(value: torch.Tensor, group: int, h) -> torch.Tensor:
    """Upstream's stack(roll(value, -2**i)) for i < group: token c holds columns c+1, c+2, c+4, ... modulo H. A slice of
    the table repeated 2**(group-1) + 1 times has the same columns for every H >= 1."""
    repeated = torch.cat([value] * (2 ** (group - 1) + 1), dim=-1)
    return torch.stack([repeated[:, :, 2**i:2**i + h] for i in range(group)], dim=-1)


def apply() -> None:
    """Idempotently install the export patches on the installed synthefy_nori."""
    global _APPLIED
    if _APPLIED:
        return
    import synthefy_nori.model.encoders as emod
    import synthefy_nori.model.layer as lmod
    import synthefy_nori.model.transformer as tmod

    # --- Patch 1: regression forward ----------------------------------------------------------------
    tmod.FeaturesTransformer._upstream_forward = tmod.FeaturesTransformer.forward

    def _forward(self, x, y, eval_pos, task_type="reg", **kwargs):
        if task_type != "reg":
            raise ValueError("the Nori export path is regression-only")
        num_feature = x.shape[2]
        fpg = self.features_per_group
        x_dict = {"data": x, "mask": (~torch.isfinite(x)).to(torch.int32).to(x.device)}
        for k in ("data", "mask"):
            x_dict[k] = circular_groups(x_dict[k], fpg, num_feature)
        x_dict["eval_pos"] = eval_pos

        preprocessed_x = self.x_preprocess(x_dict)
        preprocessed_x = self.process_4_x(preprocessed_x)
        x_emb_result = self.encoder_x(preprocessed_x)["data"]

        # Upstream pads y out to T rows with `nan * zeros(B, T - S, 1)`; the pad is taken instead as the
        # TAIL of a T-long NaN tensor, so its length is T - S by construction (LimiX-2M's export hit the
        # concretised pad length; see tools/export_limix).
        y_col = y.unsqueeze(-1)
        nan_rows = torch.full_like(x[:, :, :1], float("nan")).to(y_col.dtype)
        y_col = torch.cat((y_col, nan_rows[:, y_col.shape[1]:, :]), dim=1)
        target_aware_y = y_col.squeeze(-1).clone()
        seq_positions = torch.arange(y_col.shape[1], device=y_col.device)
        y_data_masked = torch.where(
            seq_positions.view(1, -1, 1) >= eval_pos,
            torch.tensor(float("nan"), device=y_col.device, dtype=y_col.dtype),
            y_col,
        )
        embedded_x = self.add_embeddings(x_emb_result)
        embedded_x = self.apply_target_aware_embedding(embedded_x, target_aware_y, task_type="reg", eval_pos=eval_pos)
        row_states, _ = self.transformer_encoder(embedded_x, y_data_masked.squeeze(-1), eval_pos)
        return self.reg_y_decoder(row_states[:, eval_pos:])

    tmod.FeaturesTransformer.forward = _forward

    # --- Patch 2: QASSMax temperature from a symbolic context length --------------------------------
    lmod.QASSMaxScaling._upstream_forward = lmod.QASSMaxScaling.forward

    def _qass_forward(self, q, key_len):
        # Upstream returns q unchanged for key_len <= 1. The export's Dim keeps S >= 2; the gate inside a row can see one key
        # (H = 1), where scaling the query cannot change a softmax over a single key.
        n = torch.ones(key_len, device=q.device, dtype=torch.float32).sum().clamp(min=2.0)
        log_n = torch.log(n).to(q.dtype)
        if self.qass_mode == "log_only":
            return q * log_n.view(1, 1, 1, 1)
        if self.qass_mode != "gate_only":
            raise ValueError(f"qass_mode {self.qass_mode!r} is not on the export path")
        return q * log_n.view(1, 1, 1, 1) * (1.0 + torch.tanh(self.gate_mlp(q)))

    lmod.QASSMaxScaling.forward = _qass_forward

    # --- Patch 3: ValidFeatureEncoder without int(eval_pos) ------------------------------------------
    emod.ValidFeatureEncoder._upstream_forward = emod.ValidFeatureEncoder.forward

    def _valid_forward(self, input):
        x = input[self.in_keys[0]]
        eval_pos = input["eval_pos"]
        context = x[:, :eval_pos]
        original_mask = input.get("mask")
        if self.in_keys[0] == "data" and isinstance(original_mask, torch.Tensor) and original_mask.shape == x.shape:
            context = torch.where(original_mask[:, :eval_pos].to(torch.bool),
                                  torch.full_like(context, float("nan")), context)
        finite = torch.isfinite(context)
        finite_count = finite.sum(dim=1)
        finite_min = torch.where(finite, context, torch.full_like(context, float("inf"))).amin(dim=1)
        finite_max = torch.where(finite, context, torch.full_like(context, float("-inf"))).amax(dim=1)
        valid_feature = (finite_count > 1) & (finite_min != finite_max)
        valid_feature_num = torch.clip(valid_feature.sum(-1).unsqueeze(-1), min=1)
        input["_valid_feature_num"] = valid_feature_num
        if self.nan_normalize:
            if self.sqrt_normalize:
                x = x * torch.sqrt(self.num_features / valid_feature_num).unsqueeze(1).expand_as(x)
            else:
                x = x * (self.num_features / valid_feature_num)
        zeros = torch.zeros(*x.shape[:-1], self.num_features - x.shape[-1], device=x.device, dtype=x.dtype)
        input[self.out_key] = torch.cat([x, zeros], -1)
        return input

    emod.ValidFeatureEncoder.forward = _valid_forward

    # --- Patch 4: NormalizationEncoder without module-attribute writes -------------------------------
    emod.NormalizationEncoder._upstream_forward = emod.NormalizationEncoder.forward

    def _norm_forward(self, input):
        x = input[self.in_keys[0]]
        eval_pos = input["eval_pos"]
        pos = eval_pos if self.train_only else x.shape[1]
        if self.remove_outliers:
            x, _, _ = emod.drop_outliers(x, eval_pos=pos, std_sigma=self.std_sigma)
        if self.normalize_x:
            x, mean, std = emod.normalize_mean0_std1(x, eval_pos=pos)
            input["_norm_mean"] = mean
            input["_norm_std"] = std
        input[self.out_key] = x
        return input

    emod.NormalizationEncoder.forward = _norm_forward

    # --- Patch 5: PromptQuantilePLEEncoder without int(eval_pos) -------------------------------
    # Upstream reads ``int(input["eval_pos"])`` to range-check the context prefix, which specialises the
    # symbolic context length S to the trace's (the export then insists T >= S_example), and validates the
    # reference's shape against a tuple of symbolic sizes. The reference is built from the context rows
    # only, exactly as upstream does; the checks are dropped (the export's Dim keeps 2 <= S <= T) and the
    # shape holds by construction: [B, groups, features, n_bins + 1].
    emod.PromptQuantilePLEEncoder._upstream_forward = emod.PromptQuantilePLEEncoder.forward

    def _ple_forward(self, input):
        x = input["data"]
        mask = input["mask"]
        frozen = input.get(self.frozen_reference_key)
        if frozen is not None:
            raise ValueError("the export path builds the PLE reference from the context; a frozen one is a "
                             "context-cache feature")
        valid = torch.isfinite(x) & ~mask.to(torch.bool)
        reference = self._build_reference(x, valid, input["eval_pos"])
        input[self.reference_key] = {"edges": reference["edges"].to(device=x.device, dtype=x.dtype)}
        return input

    emod.PromptQuantilePLEEncoder.forward = _ple_forward

    # --- Patch 7: the fixed context-label scale, without branches on S ---------------------------------------
    import synthefy_nori.model.two_phase as pmod
    from synthefy_nori.model.attention_policy import ContextLabelScale, RenormalizedQKGain

    pmod._upstream_context_update = pmod._get_context_row_attention_update

    def _context_update(module, policy, normalized, context_keys, row_start):
        if policy.context_label_scale == ContextLabelScale.LOG_LENGTH:
            return pmod._attend_to_keys(module, normalized, context_keys)
        if policy.context_label_scale != ContextLabelScale.FIXED or row_start != 0:
            raise ValueError("the export path supports the fixed context-label scale on the whole table only")
        s = context_keys.shape[2]
        return torch.cat((
            pmod._attend_to_keys(module, normalized[:, :, :s], context_keys, qassmax_scale_keys=policy.reference_keys),
            pmod._attend_to_keys(module, normalized[:, :, s:], context_keys)), dim=2)

    pmod._get_context_row_attention_update = _context_update

    # --- Patch 10: the read-back projection is never folded ----------------------------------------------------
    pmod.TwoPhaseEncoder._upstream_folded = pmod.TwoPhaseEncoder.is_readback_projection_folded
    pmod.TwoPhaseEncoder.is_readback_projection_folded = lambda self, n_cells: False

    # --- Patch 11: the renormalised Q/K gain, written out ------------------------------------------------------
    RenormalizedQKGain._upstream_forward = RenormalizedQKGain.forward

    def _renorm_forward(self, tensor):
        for weight in (self.weight, None):
            tensor = tensor * tensor.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
            tensor = tensor if weight is None else tensor * weight
        return tensor

    RenormalizedQKGain.forward = _renorm_forward

    # --- Patch 8: ramp coordinates of tied bins by counting, not cummax / cummin -----------------
    emod.PromptQuantilePLEEncoder._upstream_ramp = staticmethod(
        emod.PromptQuantilePLEEncoder._get_ramp_tied_coordinates)

    def _ramp(values, left, nonzero_width):
        tied = ~nonzero_width
        n_bins = left.shape[-1]
        same = tied.unsqueeze(-1) & tied.unsqueeze(-2) & (left.unsqueeze(-1) == left.unsqueeze(-2))   # [..., B, B]
        index = torch.arange(n_bins, device=left.device)
        before = index.unsqueeze(-1) > index            # [i, j]: bin j comes before bin i (no 4 KB constant in the graph)
        block_length = same.to(values.dtype).sum(dim=-1).clamp(min=1.0)
        offset = (same & before).to(values.dtype).sum(dim=-1)
        at_value = (1.0 - (offset + 0.5) / block_length).unsqueeze(-2)
        boundary = left.unsqueeze(-2)
        return torch.where(values > boundary, torch.ones_like(boundary),
                           torch.where(values == boundary, at_value, torch.zeros_like(boundary)))

    emod.PromptQuantilePLEEncoder._get_ramp_tied_coordinates = staticmethod(_ramp)

    _APPLIED = True


def quantile_mean(q: torch.Tensor) -> torch.Tensor:
    """Upstream's default point estimate (``quantile_collapse="mean"``), closed form, no sort.

    Upstream sorts the K quantiles and integrates the piecewise-linear quantile function on the grid
    tau_k = (k + 1) / (K + 1), extending the outer quantiles as constants to 0 and 1
    (``quantile_dist_mean_simple``). With that uniform grid (spacing d = 1 / (K + 1)):

        left  = tau_0 * q_(0)                     = d * min(q)
        right = (1 - tau_{K-1}) * q_(K-1)         = d * max(q)
        mid   = sum_k d * (q_(k) + q_(k+1)) / 2   = d * (sum(q) - min(q)/2 - max(q)/2)
        mean  = d * (sum(q) + min(q)/2 + max(q)/2)

    Every term is permutation-invariant except through min/max, so the sort is unnecessary and the
    result is upstream's to float rounding. (Sorting 999 values per row would be a TopK in the graph.)
    The MEAN, not the median, because it is upstream's default for ``NoriRegressor.predict`` and the
    number its benchmark R2 figures are computed from, and because the engine scores regression by
    squared error, for which the mean is the optimal point estimate.
    """
    k = q.shape[-1]
    d = 1.0 / (k + 1)
    return d * (q.sum(dim=-1) + 0.5 * q.amin(dim=-1) + 0.5 * q.amax(dim=-1))


class ExportWrapper(torch.nn.Module):
    """Pins Nori to a fixed 2-input ONNX signature (regression only).

    Inputs (B fixed to 1 -- one table per call):
      x  [1, T, H] float32   features (all rows; H is dynamic)
      y  [1, S]    float32   RAW training targets only (S = eval_pos <= T)
    Output:
      [1, T, 1]              a RAW-space point estimate for EVERY row; rows < S are in-context fitted
                             values (the context presented a second time as queries, as for LimiX-2M).

    Regression target: upstream's NoriRegressor z-scores y with numpy's population std (a std below
    1e-12 becomes 1), predicts, and inverts (api.py ``_predict_point``); the model never sees raw
    targets. The engine feeds raw targets and reads the output as raw, so both live in the graph.

    The 999-quantile head is reduced in-graph to the quantile-function mean (``quantile_mean``).
    """

    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, x, y):
        s = y.shape[1]
        # S <= T keeps every per-layer slice exact (without it each layer's Min(S, T) is re-simplified by
        # sympy and export time explodes with depth; tools/export_limix measured it). S >= 2 is upstream's
        # QASS regime (key_len <= 1 is a separate branch) and the minimum a std needs.
        torch._check(s <= x.shape[1])
        torch._check(s >= 2)
        mean_y = y.mean(dim=1, keepdim=True)
        std_y = ((y - mean_y) ** 2).mean(dim=1, keepdim=True).sqrt()
        std_y = torch.where(std_y < 1e-12, torch.ones_like(std_y), std_y)
        y_in = (y - mean_y) / std_y
        # [context ; all rows], eval_pos = S: rows >= S are every row of the table. Sample attention is
        # isolated (queries attend to the context only), so each query is independent of the others.
        table = torch.cat([x[:, :s], x], dim=1)
        q = self.m(table, y_in, eval_pos=s, task_type="reg")      # [1, T, K]
        point = quantile_mean(q).unsqueeze(-1)                   # [1, T, 1]
        return point * std_y.unsqueeze(-1) + mean_y.unsqueeze(-1)


def replace_relu(model) -> None:
    """Patch 6: every nn.ReLU instance computes ``clamp(x, min=0)`` instead (same as tools/export_limix, patch 7).

    The MLX interpreter's op table has no ``Relu``, so a one-node activation would get the whole model refused
    on MLX by name. ``clamp(x, min=0)`` is the same function (NaN stays NaN; only the sign of a zero may differ,
    and -0.0 == 0.0 cannot change a downstream value) and exports as ``Clip``, which the interpreter has.
    Per INSTANCE, not on ``nn.ReLU``: the class is shared with every other library in the process."""
    import types

    def _forward(self, input):
        return torch.clamp(input, min=0.0)

    for module in model.modules():
        if type(module) is torch.nn.ReLU:
            module.forward = types.MethodType(_forward, module)


def replace_decimal_exponent(model) -> None:
    """Patch 9: the number tokenizer's decimal exponent by comparisons, not ``floor(log10(x))``.

    ONNX has no Log10, so ``torch.log10`` exports as ``Log(x) / Log(10)``, which lands just below the integer at some
    exact powers of ten, and the floor then yields the wrong exponent (and mantissa 10.0 for 1.0). Standardised
    features are clipped to +-100, so this is not a corner case: every query value that differs from a column constant
    in the context is exactly 100. Counting the powers of ten that x reaches is exact.

    Per INSTANCE."""
    import types

    from synthefy_nori.model.encoders import RBFembedding

    def _decompose(self, x_work):
        max_exp = 10**self.exponent_digits - 1
        abs_x = torch.abs(x_work)
        is_zero = abs_x == 0
        safe = torch.where(is_zero, torch.ones_like(abs_x), abs_x)
        powers = torch.tensor([float(f"1e{k}") for k in range(-max_exp + 1, max_exp + 1)],
                              dtype=x_work.dtype, device=x_work.device)
        exp_i = (safe.unsqueeze(-1) >= powers).to(torch.int64).sum(dim=-1) - max_exp
        x_scaled = abs_x / (10.0 ** exp_i.to(x_work.dtype))
        return torch.where(is_zero, torch.zeros_like(x_scaled), x_scaled), exp_i

    for module in model.modules():
        if isinstance(module, RBFembedding):
            module._rbf_scientific_decompose = types.MethodType(_decompose, module)


def build_model(config: dict, seed: int = 0):
    """Random-weight Nori at the given config. No checkpoint bytes anywhere."""
    apply()
    from synthefy_nori.utils.loading import build_model as _build

    torch.manual_seed(seed)
    model = _build(dict(config))
    replace_relu(model)
    replace_decimal_exponent(model)
    return model.eval()


def set_tie_code(model, code: str) -> None:
    from synthefy_nori.model.encoders import MaskEmbEncoder

    encoders = [m for m in model.modules() if isinstance(m, MaskEmbEncoder)]
    assert encoders, "no quantile tokenizer to set the tie code on"
    for encoder in encoders:
        encoder.prompt_quantile_ple_tie_code = code


def load_real(ckpt_path: str):
    """The released checkpoint as upstream's load_model loads it, with the written-out RMSNorm the graph exports
    (``native_rms_norm=False``) and the ramp tie code (configs.py says why)."""
    from synthefy_nori.utils.loading import load_model

    apply()
    model = load_model(ckpt_path, mask_prediction=False, native_rms_norm=False)
    replace_relu(model)
    replace_decimal_exponent(model)
    set_tie_code(model, "ramp")
    return model.eval()


class unpatched:
    """Context manager: run upstream's own functions (the ``_upstream_*`` originals) inside the block."""

    def __enter__(self):
        import synthefy_nori.model.encoders as emod
        import synthefy_nori.model.layer as lmod
        import synthefy_nori.model.transformer as tmod
        import synthefy_nori.model.two_phase as pmod
        from synthefy_nori.model.attention_policy import RenormalizedQKGain

        apply()
        ple = emod.PromptQuantilePLEEncoder
        swaps = [(c, "forward", c._upstream_forward) for c in (
            tmod.FeaturesTransformer, lmod.QASSMaxScaling, emod.ValidFeatureEncoder, emod.NormalizationEncoder, ple,
            RenormalizedQKGain)]
        swaps += [(ple, "_get_ramp_tied_coordinates", staticmethod(ple._upstream_ramp)),
                  (pmod, "_get_context_row_attention_update", pmod._upstream_context_update),
                  (pmod.TwoPhaseEncoder, "is_readback_projection_folded", pmod.TwoPhaseEncoder._upstream_folded)]
        self._saved = [(owner, name, vars(owner)[name]) for owner, name, _ in swaps]
        for owner, name, value in swaps:
            setattr(owner, name, value)
        return self

    def __exit__(self, *exc):
        for owner, name, value in self._saved:
            setattr(owner, name, value)
        return False
