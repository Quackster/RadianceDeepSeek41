# DeepSeek TP6 router parity and timing

The RX 9070 XT comparison found no differing logits, selected IDs or weights at any of the four row counts. Padding and index validity checks passed. The row-sharded times include both gathers and the output copies.

| Rows | Column path (µs) | Row path (µs) |
|---:|---:|---:|
| 1,024 | 220.38 | 172.89 |
| 1,536 | 314.14 | 179.45 |
| 4,097 | 766.67 | 379.62 |
| 8,192 | 1,333.17 | 689.52 |

A local comparator exercised the combined gfx1201 plugin on six peer-connected RX 9070 XTs using the 1214 checkpoint's layer 10 FP32 router weights and correction bias with synthetic BF16 activations. It compared the original column split with the row split, including the uneven 4,097-row case. Each entry is the median of eleven paired HIP event samples after two warmups, taking the slowest rank per sample. The ratio measures one router invocation. It does not predict a full prefill speedup.
