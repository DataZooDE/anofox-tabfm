# ggml lowering matrix (P1)

Generated from `vendor/anofox-ggml-adapter/include/anofox_ggml_adapter/ggml_ops.hpp` (`GgmlLoweringTable()`) and the 51 bundled CPU graphs (`resources/graph_*.onnx` without the ext variants); Regenerate with `uv run tools/ggml_parity/gen_lowering_doc.py`. Reasons were checked against the vendored `vendor/anofox-ggml-adapter/vendor/ggml/include/ggml.h`.

75 distinct ops over 51 graphs, 501503 nodes in total (Nori 1.5: 12808 nodes).

| kind | ops | nodes (all graphs) | nodes (Nori 1.5) | meaning |
|---|---|---|---|---|
| NATIVE | 25 | 215428 (43.0%) | 5615 (43.8%) | one ggml op plus views |
| COMPOSITE | 17 | 107029 (21.3%) | 2530 (19.8%) | a few ggml ops, or a native op with a workaround |
| CUSTOM | 25 | 17552 (3.5%) | 411 (3.2%) | no ggml op: host kernel inside the graph |
| HOST | 8 | 161494 (32.2%) | 4252 (33.2%) | never reaches ggml: folded by the shape pass |

## Cross-cutting caveats

- **Integer and bool tensors.** ggml has no bool type and its CPU kernels abort on I32/I64 for arithmetic. Integer values that derive from shapes are folded on the host (HOST); data-driven integer work (Gather/Slice/Mod on index tensors) runs as custom kernels or I32 masks.
- **NaN.** The graphs mask with NaN. Native ggml ops have their own NaN behaviour (clamp and min/max macros swallow it), so every NATIVE and COMPOSITE op needs a NaN-in golden in P3, not only the custom ones.
- **Rank.** ggml is 4-D at most; five- and six-dimensional tensors go through the rank-reduction pass (P2) and residual cases become custom ops.
- **Counts** below are nodes in the 45 bundled CPU graphs; they are generated, so reasons carry no numbers.

| op | kind | graphs | nodes | Nori 1.5 | how / why |
|---|---|---|---|---|---|
| Reshape | NATIVE | 51/51 | 77270 | 1995 | ggml_reshape_1d..4d; five- and six-dimensional shapes go through the rank-reduction pass first |
| Concat | NATIVE | 51/51 | 28487 | 984 | ggml_concat along the (permuted) axis |
| Mul | NATIVE | 51/51 | 27987 | 690 | ggml_mul; src1 broadcasts into src0, operands swapped when needed. Float tensors only: the ggml CPU kernels abort on I32/I64, so integer arithmetic is HOST (folded) or a custom kernel. |
| Transpose | NATIVE | 51/51 | 27402 | 681 | ggml_permute followed by ggml_cont where a contiguous layout is needed |
| Add | NATIVE | 51/51 | 24177 | 330 | ggml_add; src1 broadcasts into src0, so the lowering swaps operands when the larger one is on the right. Float tensors only: the ggml CPU kernels abort on I32/I64, so integer arithmetic is HOST (folded) or a custom kernel. |
| Sqrt | NATIVE | 51/51 | 12594 | 400 | ggml_sqrt |
| Unsqueeze | NATIVE | 51/51 | 5893 | 188 | a reshape view |
| Expand | NATIVE | 51/51 | 5081 | 84 | ggml_repeat to the broadcast shape |
| Log | NATIVE | 36/51 | 1485 | 61 | ggml_log |
| Tanh | NATIVE | 34/51 | 1482 | 1 | GGML_UNARY_OP_TANH |
| Squeeze | NATIVE | 51/51 | 1370 | 162 | a reshape view |
| Sigmoid | NATIVE | 20/51 | 864 | 33 | GGML_UNARY_OP_SIGMOID |
| Exp | NATIVE | 11/51 | 355 | 1 | GGML_UNARY_OP_EXP |
| Cos | NATIVE | 30/51 | 279 | 0 | ggml_cos |
| Sin | NATIVE | 30/51 | 279 | 0 | ggml_sin |
| Softplus | NATIVE | 4/51 | 168 | 0 | ggml_softplus |
| Neg | NATIVE | 26/51 | 155 | 1 | GGML_UNARY_OP_NEG on float tensors; integer negation is HOST or custom |
| CumSum | NATIVE | 14/51 | 30 | 0 | ggml_cumsum along dim 0; other axes permute first |
| Sign | NATIVE | 9/51 | 30 | 0 | ggml_sgn |
| Abs | NATIVE | 10/51 | 20 | 2 | GGML_UNARY_OP_ABS |
| Ceil | NATIVE | 9/51 | 12 | 1 | GGML_UNARY_OP_CEIL |
| Floor | NATIVE | 7/51 | 7 | 1 | GGML_UNARY_OP_FLOOR |
| Relu | NATIVE | 1/51 | 1 | 0 | GGML_UNARY_OP_RELU |
| GatedDeltaRule | NATIVE | 0/51 | 0 | 0 | ggml_gated_delta_net, the recurrence of Gated DeltaNet linear attention (Qwen3.5). Not an ONNX op: domain 'anofox', defined by the model-local function in tools/ggml_parity/gated_delta_rule.py, whose Scan body is what ONNX Runtime runs |
| Flatten | NATIVE | 0/51 | 0 | 0 | a reshape view to [prod(dims before axis), prod(dims from axis)] |
| Cast | COMPOSITE | 51/51 | 28436 | 451 | ggml_cast between F32/F16/I32; int64 and bool values live on the host or as I32 masks |
| Slice | COMPOSITE | 51/51 | 18181 | 415 | ggml_view_4d with strides, then ggml_cont; negative steps need a copy through a custom kernel |
| MatMul | COMPOSITE | 51/51 | 17731 | 416 | ggml_mul_mat on a transposed right operand; batch broadcast only where src0's batch divides src1's |
| CastLike | COMPOSITE | 51/51 | 13501 | 339 | same as Cast with the target dtype taken from the second operand |
| ReduceMean | COMPOSITE | 41/51 | 6072 | 216 | ggml_mean over dim 0 after permuting or merging the reduced axes |
| Div | COMPOSITE | 51/51 | 5810 | 74 | ggml_div; ggml_repeat of the left operand when the right one is the larger. Float tensors only: the ggml CPU kernels abort on I32/I64, so integer arithmetic is HOST (folded) or a custom kernel. |
| Reciprocal | COMPOSITE | 38/51 | 5745 | 215 | ggml_div of a constant ones tensor by x |
| Gather | COMPOSITE | 48/51 | 3285 | 248 | ggml_get_rows with I32 indices on dim 0 (int64 indices are cast first); other axes permute first |
| Softmax | COMPOSITE | 51/51 | 2453 | 61 | ggml_soft_max works on dim 0; other axes permute first |
| LayerNormalization | COMPOSITE | 30/51 | 1664 | 5 | ggml_norm, then ggml_mul by scale and ggml_add of bias |
| Gemm | COMPOSITE | 33/51 | 1404 | 0 | ggml_mul_mat + ggml_add bias, with alpha/beta/transA/transB handled by layout |
| ReduceSum | COMPOSITE | 49/51 | 1355 | 74 | ggml_sum_rows over dim 0 after permuting or merging the reduced axes |
| Sub | COMPOSITE | 41/51 | 859 | 15 | ggml_sub; ggml_repeat of the left operand when the right one is the larger. Float tensors only: the ggml CPU kernels abort on I32/I64, so integer arithmetic is HOST (folded) or a custom kernel. |
| Einsum | COMPOSITE | 11/51 | 476 | 0 | permutes + ggml_mul_mat for the equations the bundled graphs use (verified in P3) |
| Pad | COMPOSITE | 24/51 | 36 | 0 | ggml_pad_ext zero-fills only: a non-zero constant_value needs an added mask, and reflect/edge modes have no ggml op (modes in use checked in P3) |
| TopK | COMPOSITE | 13/51 | 21 | 1 | ggml_argsort_top_k plus ggml_get_rows for the values: ggml_top_k itself returns indices in no particular order (its CPU kernel swaps the first two) where ONNX TopK is sorted; tie order checked in P3 |
| Split | COMPOSITE | 0/51 | 0 | 0 | one strided view per output along the axis (the same cut as Slice); zero-size parts are not lowered |
| Pow | CUSTOM | 41/51 | 6117 | 219 | no ggml pow: constant exponents 2, 0.5 and 3 lower to sqr/sqrt/sqr*x (nearly all nodes), only the dynamic-exponent nodes need the kernel |
| Where | CUSTOM | 51/51 | 2458 | 26 | no ggml select; arithmetic emulation is wrong because masked values are NaN (NaN*0 = NaN) |
| Erf | CUSTOM | 47/51 | 2345 | 3 | only GGML_UNARY_OP_GELU_ERF exists (x*0.5*(1+erf(x/sqrt2)), singular to invert at 0) |
| Clip | CUSTOM | 49/51 | 1552 | 69 | ggml_clamp is MAX(MIN(x,hi),lo), which turns NaN into hi, while ONNX Clip passes NaN through and the graphs mask with NaN; the bounds are folded constants, the kernel keeps NaN |
| Less | CUSTOM | 38/51 | 718 | 6 | no ggml comparison ops; host kernel producing an I32 mask |
| And | CUSTOM | 36/51 | 704 | 18 | no ggml logical ops; host kernel over I32 masks (NaN-safe masks are the point of the graphs) |
| IsNaN | CUSTOM | 38/51 | 665 | 11 | no ggml predicate ops; host kernel producing an I32 mask |
| LessOrEqual | CUSTOM | 9/51 | 585 | 0 | no ggml comparison ops; host kernel producing an I32 mask |
| GatherElements | CUSTOM | 28/51 | 492 | 2 | no per-element gather along an axis in ggml; host kernel |
| Max | CUSTOM | 33/51 | 344 | 1 | tensor-tensor maximum has no ggml op; the scalar-constant form cannot use ggml_clamp either (NaN becomes the bound) |
| Greater | CUSTOM | 29/51 | 260 | 8 | no ggml comparison ops; host kernel producing an I32 mask |
| Not | CUSTOM | 40/51 | 252 | 20 | no ggml logical ops; host kernel over I32 masks |
| Min | CUSTOM | 31/51 | 201 | 1 | tensor-tensor minimum has no ggml op; the scalar-constant form cannot use ggml_clamp either (NaN becomes the bound) |
| IsInf | CUSTOM | 30/51 | 190 | 12 | no ggml predicate ops; host kernel producing an I32 mask |
| GreaterOrEqual | CUSTOM | 31/51 | 177 | 2 | no ggml comparison ops; host kernel producing an I32 mask |
| Equal | CUSTOM | 44/51 | 162 | 5 | no ggml comparison ops; host kernel producing an I32 mask |
| ScatterND | CUSTOM | 16/51 | 98 | 0 | no n-d scatter in ggml; host kernel |
| Mod | CUSTOM | 24/51 | 62 | 2 | no ggml modulo; ONNX integer Mod takes the sign of the divisor, host kernel |
| GatherND | CUSTOM | 10/51 | 54 | 0 | no n-d index gather in ggml; host kernel |
| ReduceMin | CUSTOM | 17/51 | 47 | 2 | ggml has no min reduction; host kernel |
| Or | CUSTOM | 11/51 | 25 | 2 | no ggml logical ops; host kernel over I32 masks |
| ScatterElements | CUSTOM | 11/51 | 19 | 0 | no scatter along an axis in ggml (ggml_set_rows covers rows only); host kernel |
| ReduceMax | CUSTOM | 10/51 | 13 | 2 | ggml has argmax but no max reduction; host kernel |
| Round | CUSTOM | 4/51 | 8 | 0 | ggml_round rounds half away from zero, ONNX rounds half to even |
| ReduceProd | CUSTOM | 4/51 | 4 | 0 | ggml has no product reduction; host kernel |
| Constant | HOST | 51/51 | 149306 | 4096 | folded into a constant tensor by the shape pass |
| Shape | HOST | 51/51 | 6418 | 143 | evaluated by the shape pass |
| Identity | HOST | 42/51 | 3311 | 7 | an alias, resolved while lowering |
| Range | HOST | 43/51 | 966 | 2 | folded: its bounds come from Shape values the shape pass knows |
| SequenceAt | HOST | 18/51 | 932 | 2 | sequences are resolved to views at lowering time |
| SplitToSequence | HOST | 18/51 | 412 | 1 | resolved to views at lowering time |
| ConstantOfShape | HOST | 13/51 | 137 | 1 | folded: the shape operand is known per input shape; above the fold cap filled on the device (ggml_fill) |
| Size | HOST | 2/51 | 12 | 0 | evaluated by the shape pass |
