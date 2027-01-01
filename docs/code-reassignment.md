# Fixed-byte VQ code reassignment for existing hybrids

`tensorforge.code_reassignment.reassign_hybrid_codes(source, codec, row_chunk=128, assignment_chunk=4096, sweeps=1)` updates only uint8 vector labels against a frozen low-rank correction. It accepts the existing input/output hybrid and indexed-scale hybrid types on CPU, with one or two VQ stages. `source` must expose the same ordered `[experts, out, in]` bank as the codec. The scale group must be a multiple of the vector block width; partial final input blocks are supported without counting padding in the objective.

For each expert and output-row tile, the target VQ approximation is the actual source rows minus the decoded frozen correction. For fixed scale and the other-stage codeword, candidate labels minimize normalized squared error in chunks. A two-stage update alternates stages; it never enumerates their Cartesian product. Each proposed label is accepted only if it reduces the actual FP32 deployed reconstruction error, evaluated in FP64. Equal error retains the existing index. An aggregate FP64 SSE check rejects the proposed codec unless it improves the full selected bank. The source must remain immutable throughout the operation.

The stored FP16 dictionaries, ordinary scales or exact indexed scale table and packed scale assignments, low-rank correction, code geometry, and metadata remain the same; only labels are cloned and updated. The report records old/candidate/accepted SSE, source energy, relative SSE, changed label count, and exact payload bytes. All source reads are bounded row intervals. The implementation materializes one decoded correction expert at a time and bounded distance matrices of at most `assignment_chunk * dictionary_size` entries. It allocates no dense decoded source bank or residual bank.

```python
from tensorforge.code_reassignment import reassign_hybrid_codes

updated, report = reassign_hybrid_codes(rows, hybrid, row_chunk=128, assignment_chunk=4096, sweeps=2)
assert updated.nbytes == hybrid.nbytes
```

This is a deterministic weight-space ablation. It measures reconstruction error for the selected source and makes no claim about full-model task quality. Next experiments can alternate this discrete reassignment with actual decoded-factor refitting and constrained scale-table/centroid optimization; activation-sensitive fitting and end-to-end QAT should then be evaluated on separate data, at the same measured serialized-byte budget. Additive learned codebooks and discrete/continuous optimization are related ideas in [AQLM](https://arxiv.org/abs/2401.06118) and [PV-Tuning](https://arxiv.org/abs/2405.14852). This simpler fixed-factor, fixed-dictionary routine is its own reference implementation.
