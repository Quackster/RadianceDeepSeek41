# DeepSeek sparse kernel measurements

On an RX 9070 XT (gfx1201), the combined branch at `4eba6530` was checked against `fb0b4a3c` using the same input buffers on the same card. A local harness linked both sparse HIP objects directly, ran the cases from `r4d_selftest.cpp` and compared output words. All paired outputs matched. This checks the kernels in isolation. It does not measure full-model speed, registry dispatch or TP6 communication.

The times below are microseconds per launch, measured with HIP events. The two implementations alternated run order over eight batches of 40 calls. The table gives medians after dropping the first batch. Chained cases had no predecessor waiting on a real graph.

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
