# Short-first prefill on six RX 9070 XTs

The staging ring armed at 4,097 rows, so the original half-budget guard excluded every split. The scheduler now checks both actual end chunks. Tracing confirmed a 7,168-row first chunk on two prompts. Both kept three steps and matched all 32 greedy token IDs. Request times changed from 14.310 to 14.275 s and 9.976 to 9.820 s. One pair per prompt is insufficient to establish a speedup. The option stays off by default.

The combined host scheduler suite passed 568,051 checks across 419 cases. The regression test exercises staging floors of 4,097, 7,168 and 7,169.

| Input tokens | First rows before / after | Steps | First token ms before / after |
|---:|---:|---:|---:|
| 10,498 | 8,192 / 8,192 | 2 | 6,217 / 6,196 |
| 23,067 | 8,192 / 7,168 | 3 | 13,575 / 13,530 |
| 23,344 | 8,192 / 7,168 | 3 | 9,281 / 9,155 |

The short case retained a full first chunk because the proposed 4,096 rows would miss staging. All three matched input hashes, output IDs and text with zero cache hits. The prompts contained a ledger, then optionally Python or French prose, ending in integer continuation. The control was the earlier build with the switch enabled and the original guard preventing every split. Both fresh processes used the 1214 U2 checkpoint, packed KV, 8 slots, nearest resume, a 65,536-token interval and an 8,192-token budget. The scheduler and stager had diagnostic prints to verify eligibility.
