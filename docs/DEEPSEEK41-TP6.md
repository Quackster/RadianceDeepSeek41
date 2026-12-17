# DeepSeek V4.1 Flash on six ranks

These are experimental paths. Start with the default graph and a known-good checkpoint. Set environment variables consistently across all ranks before loading. Rebuild the graph after changing any switch.

## Expert placement

Set `RADIANCE_DS41_EXPERT_RATES=1` to probe mixed trellis weights and enable quantised expert inputs on a BF16 residual stream. The target and DSpark can have different rate distributions. Keep the original checkpoint IDs for all experts. Grouping must move router rows and correction vectors together, including vision corrections. Avoid custom expert splits on this path.

For the 40-layer, 384-expert trunk on six ranks, `RADIANCE_DS41_EXPERT_ORDER` can name a binary file containing 40 consecutive rows of 384 little-endian 32-bit integers. Each row lists the original expert IDs in placement order and must be a permutation of 0 through 383. The mapping applies to the trunk only. The file carries no model identifier, so verify that the calibration matches your checkpoint.

Test dynamic placement separately using the [placement settings](GUIDE.md). Check resident counts, transfers, cache borrowing and return under sustained prefill, single-stream decode and a second request arriving mid-generation.

## Component checks

* Compare the stock graph against each of `RADIANCE_DS41_QKV_SHARD=1`, `RADIANCE_DS41_SPLIT_INDEX=1` and `RADIANCE_DS41_ROUTE_ROWS=1` separately. Include uneven batches and ranks with no attention work.
* Test `RADIANCE_DS41_AR_PCN6=1` on six peer-connected devices at 1, 32 and 33 rows. Compare every rank with the ordinary reduction and post-collapse normalization. Include fallback cases.
* Check the [libr4d dispatch tests](../libr4d/README.md) for packed prefill and short decode runs. Verify gate/up seams and expert offsets for both top-six and top-three routing.
* Compare `RADIANCE_DS41_QB_NORM=1`, `RADIANCE_DS41_DEDUP_Q=1` and `RADIANCE_DS41_DSP_FUSE=1` against unfused logits and proposals. For coupled verification use spechub with draft coupling enabled and dspark-walk disabled. The optional `RADIANCE_DS41_DSPARK_CAND` override must be even on multiple ranks and between 1 and 32.
* Use matched seeds for sampled output and compare proposal acceptance by position. Check greedy token IDs, restored prefixes and long-context retrieval. Measure cold prompt throughput separately from decode and exclude prefix reuse.

## Scope

This branch does not implement adaptive 2/3/5-position drafting, inline context projection, full-vocabulary sampled correction, custom six-card peer exchange, calibrated row retirement, or a new packed FP4 cache. With FP8 cache selection, compressed latent and index entries use E4M3 storage and sliding windows use BF16. The model's precision round trip and the physical allocation are separate.
