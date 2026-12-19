# DeepSeek staged expert traffic on six RX 9070 XTs

With a switch from a ledger to Python, staging fell from 248.12 to 172.72 GB. With a switch to French prose it fell from 243.26 to 165.62 GB. All three uncached runs matched all 32 greedy token IDs. These are transfer savings. Mapped reads still use PCIe, and the timings do not establish a throughput gain.

DeepSeek V4.1 Flash 1214, mixed-rate trunk, U2 drafter, packed KV, TP6, 8 slots and 8,192 rows. The first run with the short-first flag served as a warm control because its staging threshold prevented any schedule change. Instrumentation confirmed zero altered chunks in that control and 951 rank/layer observations of skipped units with mapping enabled. A separate cold reference also matched the output IDs.

| Input tokens | Staged GB off / on | Host to device GB off / on | First token ms off / on |
|---:|---:|---:|---:|
| 10,498 | 80.54 / 80.54 | 116.11 / 116.09 | 6,217 / 6,185 |
| 23,067 | 248.35 / 172.72 | 289.08 / 213.46 | 13,575 / 13,498 |
| 23,344 | 243.46 / 165.62 | 272.60 / 194.85 | 9,281 / 9,257 |

The summary uses the separate cold reference for byte counts. The table uses the warm control for both time and bytes. Each request ended with an integer continuation. One observation per input and configuration, no prefix hits. Counters cover the entire request in decimal GB. The short input had no second chunk above the staging threshold.
