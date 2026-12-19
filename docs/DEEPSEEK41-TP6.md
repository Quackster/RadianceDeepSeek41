# DeepSeek V4.1 Flash across tensor-parallel widths

These are experimental paths. Start with the default graph and a known-good checkpoint. Set environment variables consistently across all ranks before loading. Rebuild the graph after changing any switch.

## Expert placement

The loader probes trunk and draft expert encodings independently. Trellis, affine INT8 and MXFP4 experts select quantised inputs on a BF16 residual stream automatically for ordinary splits outside calibration. The existing `RADIANCE_DS41_EXPERT_RATES` override remains available for compatibility. The target and DSpark can have different rate distributions. Keep the original checkpoint IDs for all experts. Grouping must move router rows and correction vectors together, including vision corrections. Avoid custom expert splits on this path.

For the 40-layer, 384-expert trunk, `RADIANCE_DS41_EXPERT_ORDER` can name a binary file containing 40 consecutive rows of 384 little-endian 32-bit integers. Each row lists the original expert IDs in placement order and must be a permutation of 0 through 383. The mapping applies to the trunk only. The file carries no model identifier, so verify that the calibration matches your checkpoint.

Test dynamic placement separately using the [placement settings](GUIDE.md). Check resident counts, transfers, cache borrowing and return under sustained prefill, single-stream decode and a second request arriving mid-generation.

## Component checks

* Compare the stock graph against `RADIANCE_DS41_QKV_SHARD=1` and `RADIANCE_DS41_SPLIT_INDEX=1`, and check automatic row-split prefill routing separately. Include uneven batches and ranks with no attention work.
* Test the fused mHC post-collapse all-reduce on six peer-connected devices on the exact wire at 1, 32 and 33 rows. Compare every rank with the ordinary reduction and post-collapse normalization. Include fallback cases.
* Check the [libr4d dispatch tests](../libr4d/README.md) for packed prefill and short decode runs. Verify gate/up seams and expert offsets for both top-six and top-three routing.
* Compare the default fused Q-B norm, quantized activation reuse and DSpark post-collapse fusion against unfused logits and proposals where a fallback is available. For coupled verification use spechub with draft coupling enabled and dspark-walk disabled. The optional `RADIANCE_DS41_DSPARK_CAND` override must be even on multiple ranks and between 1 and 32.
* Use matched seeds for sampled output and compare proposal acceptance by position. Check greedy token IDs, restored prefixes and long-context retrieval. Measure cold prompt throughput separately from decode and exclude prefix reuse.

See the [single-card sparse kernel measurements](DEEPSEEK41-SPARSE.md) for output parity and timing data.

## Matched prefill and verification checks

Keep the checkpoint, expert order, prompt bytes, batch limits, seeds and cache layout identical between runs. With the optional paths disabled, record the cold baseline and a follow-up request reusing the prefix. Change one option per fresh process. Check that the cold request has zero cached prompt tokens and that the follow-up reused the expected prefix. Record token IDs, prefill time, decode time after the first token and transferred bytes per rank.

| Option | Exercise | Check |
|---|---|---|
| `--prefill-map-cold` | Two successive text chunks of at least 2,048 tokens. Change the subject of the second chunk so new experts can be selected. | Compare routes, staged bytes, device reads over the link and total prefill time. |
| Cold-chunk balance | With `--prefix-resume nearest`, a 65,536-token checkpoint interval and an 8,192-token budget, try 8,193, 16,384, 19,005 and 65,535 cold tokens. The first and final chunks balance automatically when a staging ring is active. | Compare step counts and outputs. Repeat from a saved prefix to exercise the fallback. |
| `RADIANCE_DS41_SPLIT_INDEX=1` | Compare 2,048, 4,096 and 8,192 rows against an ineligible uneven height. | Check selected positions after the gather and rank participation, including ranks 4 and 5. |
| Automatic row-split routing | Run 1,023, 1,024, 4,097 and 8,192 rows at TP2, TP4 and TP6. | Compare selected IDs and weights after removing rank padding. |
| `RADIANCE_DS41_QKV_SHARD=1` | Use three and six linear verification rows at TP4 and TP6, then repeat with multiple sequences. | Compare reconstructed projections, logits and verification time including the native gather and both pitched copies. |

## Reusing shared text prefixes

For a chat workload that repeatedly edits a short suffix, try `--prefill-tail-64` with `--prefix-resume nearest`. The option defaults off. On a 16-token linear-state grid with an interval of at least 8,192 and no spanning, it places a checkpoint 64 to 79 tokens before the end of chat history (before the generation prompt), or before the end of a plain text prompt. The history or plain prompt must be at least 2,112 tokens long. The aligned checkpoint must be at least one thirty-second of an interval past the previous boundary, capped at 2,048 tokens. It uses the existing snapshot and restore mechanism, including its window and prefix checks.

This can add a prefill step and consume a snapshot slot. Compare the first request and follow-ups with identical shared prefixes. On a 65,536-token interval, a 19,005-token prompt with an eight-token generation suffix checkpoints at 18,928. A 68,001-token prompt with the same suffix keeps the 65,536 snapshot and adds one at 67,920.

For prompts that share about 9,100 tokens and then diverge, use `--checkpoint-interval 8192 --prefill-tail-64 --prefix-resume nearest` with `--max-num-batched-tokens 8192`. Keep prefix caching and tail snapshots enabled. An 8,192-token interval allows a snapshot at 8,192 even if the next turn changes the rest of the prompt. A 17,789-token plain prompt can also leave a snapshot at 17,712, so an exact repeat processes only 77 tokens. A cache hit requires matching tokens, retained pages and a compatible state snapshot. Simultaneous cold requests can still compute the same prefix. More frequent snapshots cost host memory and extra copies.

## Reusing image embeddings

For repeated images in DeepSeek chat or tool histories, build with OpenSSL Crypto available and set `RADIANCE_DS41_VISION_MIB=1024` before starting the server. The value sets a per-model host memory ceiling in MiB from 1 through 1,024. An unset or invalid value disables reuse. Builds without Crypto always bypass the cache. The server retains at most 128 single-grid images per model, including their transformed pixels and embeddings. Entries expire after 30 minutes without a hit and are removed on access or model destruction. Budget for this memory separately from KV. The optional server setting `--keep-alive-timeout 30` keeps idle sockets open for 30 seconds.

Reuse requires matching transformed pixels, image layout, encoder, model request, endpoint, peer and identity fields. A stable session label such as `X-Session-Id` permits a reconnect. The first matching assistant tool call and tool result with a long call ID can also identify a conversation across sockets. Without either signal the cache is scoped to the connection. Adapter and control-vector requests bypass reuse.

Session and tool identifiers are client-supplied continuity hints. Keep authenticated identities separate at a trusted proxy. Clients with identical credentials, identity fields, conversation scope and pixels can observe reuse through timing. Leave reuse disabled where that is unacceptable. To check a deployment, repeat an image on a fresh connection with a stable session, then change the tenant or image. Only the matching request should skip encoding.

## Packed KV cache

Use matching builds of the architecture plugin and libr4d. With `--kv-cache-dtype fp8` on the 40-layer model (512 latent columns and 128 index columns), both caches use packed rows by default. The table shows the existing `RADIANCE_DS41_PACK_KV` overrides. Start with a fresh cache whenever the layout changes.

| Setting | Global latent row | Index row | Sliding window row, including DSpark |
|---|---|---|---|
| `0` | E4M3, 544 bytes | E4M3, 144 bytes | BF16, 1,024 bytes |
| `global` | E2M1, 288 bytes | E2M1, 80 bytes | BF16, 1,024 bytes |
| `window` | E4M3, 544 bytes | E4M3, 144 bytes | E4M3, 528 bytes |
| Unset or `1` | E2M1, 288 bytes | E2M1, 80 bytes | E4M3, 528 bytes |

The row sizes include block scales and padding. The global and index kernels unpack FP4 codes on read. Packed windows use a temporary BF16 view of the referenced rows, capped at 80 MiB of scratch per call. Measure resident expert counts and transfer volume alongside cache capacity because the runtime can lend idle cache pages to experts.

Run `deepseek41_test` for graph declarations and `ref_test` for host packing. Run these device comparisons from the build directory with a matching gfx1201 plugin.

```sh
for row in ds41_index_topk ds41_index_score_d128_bf16 ds41_attn_sparse_sink_d512_packed
do
    bin/r4d_selftest radiance_home/kernels/libr4d.so --case "$row" || exit 1
done
```

## Verification and drafting

One sequence with a seed and five proposals produces six verification rows on every participating rank. The paired BF16 router, U6 trellis projection and wave-local Hadamard quantizer select compatible tensors directly. The U6 projection starts decoding immutable weights before waiting for input activations. The decoder context gives its former tail padding an explicit zero value for replay.

For a 128-token packed window and 512 selected compressed keys, verification can stage key vectors while computing local scores. Each group handles up to 16 local heads. The first group alone writes the shared value stage. The launch checks the cache layout, strides, even head count and scratch capacity. Other shapes keep the previous attention implementation.

A single draft row uses cooperative proposal sampling with the existing temperature and ordered FP64 sums. The top-eight selector handles up to 65,536 columns per shard and the short merge handles up to eight shards. Wider inputs use the general kernels.

For a single coupled traversal of up to six rows with a sharded vocabulary, the sampler gathers 32 candidates per rank when every row requests top-k from 2 through 32. The normal candidate width stays available for logprobs, additional filters and larger or unrestricted top-k. The compact path uses the same draw and verification operators. At a width of 682, six rows and six ranks, the gathered plane shrinks from 196,416 bytes to 9,216 bytes.

The updated host tests cover TP2, TP4 and TP6 with automatic expert detection and cache selection. Run the packed attention check above and the following check on gfx1201 before relying on the new kernels. The added device cases cover both chain modes, 16/24/48 local heads and a 129,280-token vocabulary split across 2/4/6/8 ranks.

```sh
bin/r4d_selftest radiance_home/kernels/libgeneric.so --case rowtopk_f32
```

## Scope

Adaptive 2/3/5-position drafting, inline context projection, full-vocabulary sampled correction, custom six-card peer exchange and calibrated row retirement remain outside this port.

## Six-card integration checks on the earlier revision

The combined branch at `5eb7e348` built for gfx1201 with the architecture plugin, libr4d, libgeneric, libref, libavx and spechub. Keep libgeneric alongside libr4d when running the self-test. The three filter runs in this guide passed 132 checks in total, including the revised small-width top-k dispatch.

The checkpoint was DeepSeek V4.1 Flash 1214 with mixed 1/2/3-bit trunk experts (1.75 bpw), a three-stage 2-bit DSpark drafter and an INT8 output head. Six RX 9070 XTs ran exact TP6 with the calibrated trunk order and expert profile, eight sequences, 262,144 tokens per sequence, 8,192 batched tokens and five draft positions. Both runs used `RADIANCE_DS41_EXPERT_RATES=1` and `RADIANCE_DS41_PACK_KV=1`.

| Variant | Short checks | Sampled decode | Acceptance | 19,005 uncached prompt | Follow-up cache |
|---|---:|---:|---:|---:|---|
| Reference with mixed experts and packed KV | 9/9 | 37.18 tok/s | 36.63% | 528 tok/s | 0 tokens |
| Seven optional graph switches | 8/9 | stopped | — | — | — |

The reference pooled 24 single-stream requests over eight prose and code prompts with three seed sets. Decode excludes the first token. The response checks passed 21/24, missing the same bicycle-shop story check across all three seeds. The cold prompt retrieved the expected codeword. Both follow-ups answered correctly but failed the cache-reuse requirement. The checkpoint interval was 65,536 with nearest resume.

The second run enabled the DS41 switches for QKV sharding, split index, routing rows, fused all-reduce, DSpark fusion, QB normalization and Q deduplication. The original launcher wrote the active configuration before adding cold mapping and short-first prefill, so both were off. Two greedy outputs changed. On the Python task, the response reached 128 tokens before emitting the requested function. This run cannot establish which switch caused the difference or support an end-to-end speedup claim. Keep the options disabled by default.

## Follow-up validation on gfx1201

The linked device tests covered [four- and six-card verification projections](DEEPSEEK41-QKV.md), [six-card router logits, IDs and weights](DEEPSEEK41-ROUTER.md), and [distributed index selection and attention](DEEPSEEK41-PREFILL.md). The [staging comparison](DEEPSEEK41-STAGE.md) reports whole-request transfer counters. Kernel timings have different scopes and cannot be added to estimate generation speed.

The six-card PCN comparison checked capture and repeated replay, including the 33-row separate fallback. The 1,285,079,040 BF16 word comparisons across the junction buffers matched. At 32 rows the separate, default fused and forced-wide medians were 137.80, 63.70 and 154.09 µs. The default tail was faster than forced wide here. A separate QB normalization comparison used gains from 43 trunk and draft layers with synthetic BF16 inputs on all six cards. Normalized values, quantized codes and scales matched in ordinary and chained HIP launches. These checks do not isolate the earlier generation difference.

## Other tensor parallel widths

The loader supports automatic ordering. Host tests check expert IDs, router and correction permutations, trunk and draft declarations across TP2, TP4 and TP6. The DeepSeek suite passed 72,133 checks over 32 cases. The TP2 and TP4 fixture uses 384 synthetic experts with equal rate groups. TP2 has not been booted on this host: its cards are 16 GiB, while the target two-card deployment uses 32 GiB cards. The TP4 measurements below are on four RX 9070 16 GiB cards with the published 1214 container.

The calibrated order file and packed KV are already rank-general; the remaining four paths are now rank-general as well, and `--expert-fast-adapt` and `--expert-early-promote` operate independently of `--copyless-residents` and each other, each carrying a host test:

* Row-sharded routing splits the chunk's token rows, so a row belongs to exactly one rank and every selected id and weight is the replicated path's. It needs a world whose column split covers the expert columns: 384 gives that at 2, 3, 4, 6 and 8 and not at 5.
* Fast adaptation reads its window off the plan -- a contiguous whole-expert window, the same count in every trunk layer -- and prices each rate class's spare slots on how many of its own experts this rank holds, at the per-expert rate the pilot measured (9 slots per 896 narrow, 18 per 1408 medium, 8 per 256 wide, 3 per 60 draft). So the caps are 9/18/8/3 on the pilot's rank, 14/27/12/5 on a four-rank rank holding the same deal at 96 experts, 27/32/24/10 on a two-rank rank holding 192, and 19/16/20/5 on a rank whose rates were not dealt evenly (48 narrow, 32 medium, 16 wide). The published 1214 file's cohorts are 144/204/36 a layer, which fails the even-deal rule at four ranks (204 is not a multiple of 8), so a four-rank serve of it sorts each window and lands somewhere in that last family. Early promotion's step-side gate is the batch and the join barriers, one rank or eight alike.
* The low-rate packed and short-run IQR paths are bounded by the trunk's own 384 experts rather than a rank's window: the count sizes the run search and the map's entry bound, and the row thresholds are routed slots.

The verification projection and distributed index paths already support exact TP4. Fused PCN uses separate rank-specific collectives. The pilot numbers above were measured on six cards; the TP4 unlock measurements below are separate.

### TP4 unlock measurements (2026-12-18)

The proof rig pins `embedding-placement: ram` and uses a 2,048 MiB host margin. Without that pin, the default resolver moves the 315.62 MiB embedding between RAM and VRAM as `MemAvailable` changes, which changes the expert resident set and the model's numerics. Bit-exact comparisons use `deterministic: true` and `num-speculative-tokens: 0`; packed-KV arms leave exactly their KV saving unclaimed so the weights budget and resident set stay the baseline's. The fast-adapt/early-promote comparison uses the serving shape with five draft positions.

| Path | TP4 controlled result |
|---|---|
| `RADIANCE_DS41_PACK_KV=1` | Bit-identical token IDs and logprobs on all five probes; KV cache 433.80 → 225.77 MiB, weights budget unchanged at 10.11 GiB. |
| `RADIANCE_DS41_PACK_KV=global` | Bit-identical on all five probes; KV cache 433.80 → 383.80 MiB, weights budget unchanged. |
| Automatic row-split routing | Bit-identical on all five probes; the boot log declares world 4 with 96 columns per rank. |
| Automatic compact short-run decode | Bit-identical on all five probes; the TP4 window takes the short-run path. |
| Automatic packed low-rate map | With an 8,192-token checkpoint interval, the packed map engages at 33,366 routed rows with eight tiles. The packaged series is bit-identical on all five probes. One cold sample: prefill 1,674.99 → 1,702.13 tok/s, decode 15.38 → 15.60 tok/s. |
| `expert-fast-adapt` + `expert-early-promote` | Boots with 96 experts per rank, shadow caps 13/27/11/5 on rank 0, 2.10 GiB of seeded resident host copies and 0 B on disk. Early promotion engages at TP4 on step 1 with six decode rows; token IDs and logprobs match the five-draft baseline on all five probes. |
| `RADIANCE_DS41_PACK_KV=window` | Tokens match, but the largest logprob delta is 0.290 on the probes. This mode is not parity-safe on the published 1214 checkpoint; use `1` or `global` for the parity-preserving layouts. |

The packed-attention, index-top-k, index-score and `gemm_nt_f32` device self-tests pass on the four cards. The packed-IQR numbers above are a screen, not a closing quality measurement; a final candidate still needs the fixed-corpus KLD and longer speed runs.

## Full-model follow-up

With packed KV, row routing, split index, cold mapping and the 64-token tail checkpoint, the six-card integration run passed 17/17 request checks. This included nine short checks, three 19K requests, two concurrent requests and three 68K requests. Both follow-ups reused 18,928 tokens at 19K and 67,920 at 68K. Cold requests had zero hits. Both lengths passed retrieval and continuation checks.

Of 14 requests with reference results, 13 matched the output text and token IDs exactly. The Python response diverged in the docstring at token 84 and still contained the requested function. The 68K checks used expected answers without a paired reference. The short-first switch was enabled but blocked by the original staging floor in this run. The [separate scheduler rerun](DEEPSEEK41-LEADING.md) verified the final floor fix and exact greedy continuation on three prompts.

The earlier seven-switch configuration failed one Python check at the 128-token limit. Its cause is unresolved. Keep those options off by default. Results from isolated kernels and short requests do not establish sustained production throughput or parity for every combination.
