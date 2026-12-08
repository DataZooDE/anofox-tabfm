
## Context-cache pair (#37)

`uv run export_orion_msp --config real --out ../../resources --split-context`
exports the prepare/query pair and maps without replacing the combined graph.
The wrapper shares BiX's implementation in `tools/export_orion_bix/src/export_orion_bix/split.py`.
MSP's sparse feature attention stays entirely within a row; its Perceiver memory is
absent in the published configuration. State consists of column ISAB hidden states,
support-derived skip masks, ICL K/V and context logits.

PMA's number of feature tokens must use symbolic integer ceiling division. Converting
`ceil(H/group)` through a floating-point value can bake the trace width into a split
export, changing its sparse mask at other widths. The seeded random-link table remains
an inline code constant, verified byte-for-byte before normalizing its lifted name;
it is not a new checkpoint tensor. All weight initializers retain the mirrored names.

Shipping requires `[context_phase4_real]` with `TABFM_REAL_WEIGHTS=1` and
`TABFM_CONTEXT_MODEL=orion-msp`, the real SQL gate and the interleaved timing/RSS harness.
Keep Stage 1's combined fixtures frozen. See the BiX README for the state contract.
