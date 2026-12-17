# DeepSeek distributed index selection on gfx1201

Four and six RX 9070 XTs produced identical selected positions and BF16 sparse attention outputs against replicated selection. Padding, buffer guards and the uneven 2,305-row fallback passed. At 8,192 rows the TP6 median fell from 26.14 to 8.13 ms for scoring, selection and communication. This measures the isolated schedule.

| TP | Rows | Pairs | Replicated ms | Candidate ms | Ratio | Faster pairs |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2048 | 5 | 0.9762 | 0.5116 | 1.908× | 5 |
| 4 | 4096 | 5 | 4.0984 | 1.5630 | 2.622× | 5 |
| 4 | 8192 | 5 | 26.1429 | 7.9899 | 3.272× | 5 |
| 4 | 2305 | 5 | 0.8674 | 0.8581 | 1.011× | 2 |
| 6 | 2048 | 5 | 0.9808 | 0.5716 | 1.716× | 5 |
| 6 | 4096 | 5 | 4.0905 | 1.5469 | 2.644× | 5 |
| 6 | 8192 | 5 | 26.1372 | 8.1325 | 3.214× | 5 |
| 6 | 2305 | 5 | 0.8350 | 0.8455 | 0.988× | 1 |

The comparator extracted the schedule from this branch and used the integration build's HIP libraries. Each sample took the slowest participating rank's event time, including fills and gathers. After two warmups we alternated execution order for five pairs. Ratio is replicated median divided by candidate median. Candidate mask generation and downstream attention were outside the timer. Attention was checked on all four attention ranks. TP6 also checked the two additional ranks' gathered IDs. The 2,305-row case ran the same fallback twice.
