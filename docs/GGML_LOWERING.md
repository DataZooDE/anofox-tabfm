# ggml lowering matrix (P1)

Generated from `vendor/anofox-ggml-adapter/include/anofox_ggml_adapter/ggml_ops.hpp` (`GgmlLoweringTable()`) and the 76 bundled CPU graphs (`resources/graph_*.onnx` without the ext variants); Regenerate with `uv run tools/ggml_parity/gen_lowering_doc.py`. Reasons were checked against the vendored `vendor/anofox-ggml-adapter/vendor/ggml/include/ggml.h`.

75 distinct ops over 76 graphs, 681755 nodes in total (Nori 1.5: 12808 nodes).

| kind | ops | nodes (all graphs) | nodes (Nori 1.5) | meaning |
|---|---|---|---|---|
| NATIVE | 25 | 291416 (42.7%) | 5615 (43.8%) | one ggml op plus views |
| COMPOSITE | 17 | 143551 (21.1%) | 2530 (19.8%) | a few ggml ops, or a native op with a workaround |
| CUSTOM | 25 | 23583 (3.5%) | 411 (3.2%) | no ggml op: host kernel inside the graph |
| HOST | 8 | 223205 (32.7%) | 4252 (33.2%) | never reaches ggml: folded by the shape pass |

## Cross-cutting caveats

- **Integer and bool tensors.** ggml has no bool type and its CPU kernels abort on I32/I64 for arithmetic. Integer values that derive from shapes are folded on the host (HOST); data-driven integer work (Gather/Slice/Mod on index tensors) runs as custom kernels or I32 masks.
- **NaN.** The graphs mask with NaN. Native ggml ops have their own NaN behaviour (clamp and min/max macros swallow it), so every NATIVE and COMPOSITE op needs a NaN-in golden in P3, not only the custom ones.
- **Rank.** ggml is 4-D at most; five- and six-dimensional tensors go through the rank-reduction pass (P2) and residual cases become custom ops.
- **Counts** below are nodes in the 45 bundled CPU graphs; they are generated, so reasons carry no numbers.

| op | kind | graphs | nodes | Nori 1.5 | how / why |
|---|---|---|---|---|---|
| Reshape | NATIVE | 76/76 | 102480 | 1995 | ggml_reshape_1d..4d; five- and six-dimensional shapes go through the rank-reduction pass first |
| Concat | NATIVE | 76/76 | 38947 | 984 | ggml_concat along the (permuted) axis |
| Mul | NATIVE | 76/76 | 38210 | 690 | ggml_mul; src1 broadcasts into src0, operands swapped when needed. Float tensors only: the ggml CPU kernels abort on I32/I64, so integer arithmetic is HOST (folded) or a custom kernel. |
| Transpose | NATIVE | 76/76 | 36438 | 681 | ggml_permute followed by ggml_cont where a contiguous layout is needed |
| Add | NATIVE | 76/76 | 32953 | 330 | ggml_add; src1 broadcasts into src0, so the lowering swaps operands when the larger one is on the right. Float tensors only: the ggml CPU kernels abort on I32/I64, so integer arithmetic is HOST (folded) or a custom kernel. |
| Sqrt | NATIVE | 76/76 | 17140 | 400 | ggml_sqrt |
| Unsqueeze | NATIVE | 76/76 | 9266 | 188 | a reshape view |
| Expand | NATIVE | 76/76 | 7443 | 84 | ggml_repeat to the broadcast shape |
| Log | NATIVE | 57/76 | 2122 | 61 | ggml_log |
| Squeeze | NATIVE | 76/76 | 1665 | 162 | a reshape view |
| Tanh | NATIVE | 47/76 | 1559 | 1 | GGML_UNARY_OP_TANH |
| Sigmoid | NATIVE | 29/76 | 1413 | 33 | GGML_UNARY_OP_SIGMOID |
| Cos | NATIVE | 46/76 | 469 | 0 | ggml_cos |
| Sin | NATIVE | 46/76 | 469 | 0 | ggml_sin |
| Exp | NATIVE | 14/76 | 358 | 1 | GGML_UNARY_OP_EXP |
| Neg | NATIVE | 31/76 | 204 | 1 | GGML_UNARY_OP_NEG on float tensors; integer negation is HOST or custom |
| Softplus | NATIVE | 4/76 | 168 | 0 | ggml_softplus |
| Abs | NATIVE | 15/76 | 30 | 2 | GGML_UNARY_OP_ABS |
| CumSum | NATIVE | 14/76 | 30 | 0 | ggml_cumsum along dim 0; other axes permute first |
| Sign | NATIVE | 9/76 | 30 | 0 | ggml_sgn |
| Ceil | NATIVE | 10/76 | 13 | 1 | GGML_UNARY_OP_CEIL |
| Floor | NATIVE | 8/76 | 8 | 1 | GGML_UNARY_OP_FLOOR |
| Relu | NATIVE | 1/76 | 1 | 0 | GGML_UNARY_OP_RELU |
| GatedDeltaRule | NATIVE | 0/76 | 0 | 0 | ggml_gated_delta_net, the recurrence of Gated DeltaNet linear attention (Qwen3.5). Not an ONNX op: domain 'anofox', defined by the model-local function in tools/ggml_parity/gated_delta_rule.py, whose Scan body is what ONNX Runtime runs |
| Flatten | NATIVE | 0/76 | 0 | 0 | a reshape view to [prod(dims before axis), prod(dims from axis)] |
| Cast | COMPOSITE | 76/76 | 37476 | 451 | ggml_cast between F32/F16/I32; int64 and bool values live on the host or as I32 masks |
| Slice | COMPOSITE | 76/76 | 25010 | 415 | ggml_view_4d with strides, then ggml_cont; negative steps need a copy through a custom kernel |
| MatMul | COMPOSITE | 76/76 | 24092 | 416 | ggml_mul_mat on a transposed right operand; batch broadcast only where src0's batch divides src1's |
| CastLike | COMPOSITE | 76/76 | 17802 | 339 | same as Cast with the target dtype taken from the second operand |
| ReduceMean | COMPOSITE | 64/76 | 8494 | 216 | ggml_mean over dim 0 after permuting or merging the reduced axes |
| Reciprocal | COMPOSITE | 59/76 | 8152 | 215 | ggml_div of a constant ones tensor by x |
| Div | COMPOSITE | 76/76 | 7428 | 74 | ggml_div; ggml_repeat of the left operand when the right one is the larger. Float tensors only: the ggml CPU kernels abort on I32/I64, so integer arithmetic is HOST (folded) or a custom kernel. |
| Gather | COMPOSITE | 68/76 | 4063 | 248 | ggml_get_rows with I32 indices on dim 0 (int64 indices are cast first); other axes permute first |
| Softmax | COMPOSITE | 76/76 | 3256 | 61 | ggml_soft_max works on dim 0; other axes permute first |
| LayerNormalization | COMPOSITE | 43/76 | 2741 | 5 | ggml_norm, then ggml_mul by scale and ggml_add of bias |
| ReduceSum | COMPOSITE | 70/76 | 1853 | 74 | ggml_sum_rows over dim 0 after permuting or merging the reduced axes |
| Gemm | COMPOSITE | 39/76 | 1436 | 0 | ggml_mul_mat + ggml_add bias, with alpha/beta/transA/transB handled by layout |
| Sub | COMPOSITE | 62/76 | 1152 | 15 | ggml_sub; ggml_repeat of the left operand when the right one is the larger. Float tensors only: the ggml CPU kernels abort on I32/I64, so integer arithmetic is HOST (folded) or a custom kernel. |
| Einsum | COMPOSITE | 15/76 | 524 | 0 | permutes + ggml_mul_mat for the equations the bundled graphs use (verified in P3) |
| Pad | COMPOSITE | 36/76 | 48 | 0 | ggml_pad_ext zero-fills only: a non-zero constant_value needs an added mask, and reflect/edge modes have no ggml op (modes in use checked in P3) |
| TopK | COMPOSITE | 16/76 | 24 | 1 | ggml_argsort_top_k plus ggml_get_rows for the values: ggml_top_k itself returns indices in no particular order (its CPU kernel swaps the first two) where ONNX TopK is sorted; tie order checked in P3 |
| Split | COMPOSITE | 0/76 | 0 | 0 | one strided view per output along the axis (the same cut as Slice); zero-size parts are not lowered |
| Pow | CUSTOM | 64/76 | 8582 | 219 | no ggml pow: constant exponents 2, 0.5 and 3 lower to sqr/sqrt/sqr*x (nearly all nodes), only the dynamic-exponent nodes need the kernel |
| Where | CUSTOM | 76/76 | 3160 | 26 | no ggml select; arithmetic emulation is wrong because masked values are NaN (NaN*0 = NaN) |
| Erf | CUSTOM | 72/76 | 3034 | 3 | only GGML_UNARY_OP_GELU_ERF exists (x*0.5*(1+erf(x/sqrt2)), singular to invert at 0) |
| Clip | CUSTOM | 70/76 | 2241 | 69 | ggml_clamp is MAX(MIN(x,hi),lo), which turns NaN into hi, while ONNX Clip passes NaN through and the graphs mask with NaN; the bounds are folded constants, the kernel keeps NaN |
| Less | CUSTOM | 61/76 | 1064 | 6 | no ggml comparison ops; host kernel producing an I32 mask |
| IsNaN | CUSTOM | 59/76 | 936 | 11 | no ggml predicate ops; host kernel producing an I32 mask |
| And | CUSTOM | 49/76 | 842 | 18 | no ggml logical ops; host kernel over I32 masks (NaN-safe masks are the point of the graphs) |
| LessOrEqual | CUSTOM | 9/76 | 585 | 0 | no ggml comparison ops; host kernel producing an I32 mask |
| GatherElements | CUSTOM | 41/76 | 530 | 2 | no per-element gather along an axis in ggml; host kernel |
| Min | CUSTOM | 42/76 | 476 | 1 | tensor-tensor minimum has no ggml op; the scalar-constant form cannot use ggml_clamp either (NaN becomes the bound) |
| Max | CUSTOM | 42/76 | 361 | 1 | tensor-tensor maximum has no ggml op; the scalar-constant form cannot use ggml_clamp either (NaN becomes the bound) |
| GreaterOrEqual | CUSTOM | 48/76 | 331 | 2 | no ggml comparison ops; host kernel producing an I32 mask |
| Not | CUSTOM | 60/76 | 328 | 20 | no ggml logical ops; host kernel over I32 masks |
| Greater | CUSTOM | 38/76 | 276 | 8 | no ggml comparison ops; host kernel producing an I32 mask |
| IsInf | CUSTOM | 39/76 | 218 | 12 | no ggml predicate ops; host kernel producing an I32 mask |
| Equal | CUSTOM | 61/76 | 207 | 5 | no ggml comparison ops; host kernel producing an I32 mask |
| ScatterND | CUSTOM | 32/76 | 138 | 0 | no n-d scatter in ggml; host kernel |
| ReduceMin | CUSTOM | 22/76 | 73 | 2 | ggml has no min reduction; host kernel |
| Mod | CUSTOM | 25/76 | 64 | 2 | no ggml modulo; ONNX integer Mod takes the sign of the divisor, host kernel |
| GatherND | CUSTOM | 10/76 | 54 | 0 | no n-d index gather in ggml; host kernel |
| Or | CUSTOM | 14/76 | 33 | 2 | no ggml logical ops; host kernel over I32 masks |
| ScatterElements | CUSTOM | 13/76 | 21 | 0 | no scatter along an axis in ggml (ggml_set_rows covers rows only); host kernel |
| ReduceMax | CUSTOM | 11/76 | 15 | 2 | ggml has argmax but no max reduction; host kernel |
| Round | CUSTOM | 4/76 | 8 | 0 | ggml_round rounds half away from zero, ONNX rounds half to even |
| ReduceProd | CUSTOM | 6/76 | 6 | 0 | ggml has no product reduction; host kernel |
| Constant | HOST | 76/76 | 205775 | 4096 | folded into a constant tensor by the shape pass |
| Shape | HOST | 76/76 | 8029 | 143 | evaluated by the shape pass |
| Identity | HOST | 59/76 | 4628 | 7 | an alias, resolved while lowering |
| SequenceAt | HOST | 31/76 | 1890 | 2 | sequences are resolved to views at lowering time |
| Range | HOST | 60/76 | 1646 | 2 | folded: its bounds come from Shape values the shape pass knows |
| SplitToSequence | HOST | 31/76 | 945 | 1 | resolved to views at lowering time |
| ConstantOfShape | HOST | 32/76 | 280 | 1 | folded: the shape operand is known per input shape; above the fold cap filled on the device (ggml_fill) |
| Size | HOST | 2/76 | 12 | 0 | evaluated by the shape pass |
