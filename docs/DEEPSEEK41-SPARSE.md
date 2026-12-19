# DeepSeek sparse kernel measurements

On an RX 9070 XT (gfx1201), the combined branch at `4eba6530` was checked against `fb0b4a3c` using the same input buffers on the same card. A local harness linked both sparse HIP objects directly, ran the cases from `r4d_selftest.cpp` and compared output words. All paired outputs matched. This checks the kernels in isolation. It does not measure full-model speed, registry dispatch or TP6 communication.

The times below are microseconds per launch, measured with HIP events. The two implementations alternated run order over eight batches of 40 calls. The table gives medians after dropping the first batch. Chained cases had no predecessor waiting on a real graph.

## FP8 index scoring

| Rows | Width | Ratio | Chained | Base (µs) | Combined (µs) |
|---:|---:|---:|:---|---:|---:|
| 8 | 2,048 | 1 | no | 89.15 | 19.55 |
| 8 | 2,048 | 1 | yes | 78.66 | 21.21 |
| 8 | 2,048 | 2 | no | 54.58 | 19.61 |
| 8 | 2,048 | 2 | yes | 49.12 | 20.45 |
| 3 | 2,051 | 1 | no | 43.96 | 12.19 |
| 3 | 2,051 | 1 | yes | 41.28 | 13.73 |
| 3 | 2,051 | 2 | no | 27.03 | 12.02 |
| 3 | 2,051 | 2 | yes | 27.13 | 13.16 |

## Top-512 selection

| Rows | Width | Ratio | Chained | Base (µs) | Combined (µs) |
|---:|---:|---:|:---|---:|---:|
| 3 | 2,048 | 1 | no | 7.66 | 8.52 |
| 3 | 2,048 | 1 | yes | 7.73 | 8.64 |
| 3 | 8,191 | 1 | no | 13.03 | 10.78 |
| 3 | 8,191 | 1 | yes | 12.99 | 10.90 |
| 3 | 24,577 | 1 | no | 20.85 | 18.39 |
| 3 | 24,577 | 1 | yes | 21.72 | 18.77 |
| 3 | 131,072 | 1 | no | 26.91 | 22.55 |
| 3 | 131,072 | 1 | yes | 27.66 | 23.20 |

The measured register path was slower at width 2,048. The current dispatch keeps the original kernel at that width. The change to that cutoff followed this measurement.

## Cache checks

The same harness passed 216 checks with no skips, including the additional packed KV cases. The checks compare global and index entry bytes with the host packer, compare scaled sliding-window writes and compare attention and index outputs with BF16. A six-card end-to-end comparison is still needed.
