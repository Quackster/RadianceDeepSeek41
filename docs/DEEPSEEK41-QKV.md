# DeepSeek verification projection parity and timing

The linked gfx1201 implementation passed the four- and six-card comparisons with no differing BF16 words. The optimized time includes projection, padding, native gather and both output copies. Each number is the median time per layer in microseconds for the isolated projection sequence.

| Cards | Rows | Replicated | Sharded |
|---:|---:|---:|---:|
| 4 | 3 | 33.848 | 22.638 |
| 4 | 6 | 34.474 | 23.422 |
| 6 | 3 | 33.752 | 28.188 |
| 6 | 6 | 34.452 | 28.176 |

The comparison used the combined branch's full kernel library on RX 9070 XTs. A local AQL comparator replayed 37 layers with deterministic BF16 weights and activations. It compared the rank-local slices, the reconstructed interleaved buffers and the pitched query and KV output copies with full-width GEMMs. It checked the two padding ranks at TP6, guard regions, capture and replay, and outputs after timing.

The table covers the projection sequence. Overlap with other kernels, tuned GEMM reduction choices and full-model generation can change the result. The opt-in switch remains off by default.
