# Radiance DeepSeek V4.1 Flash

This branch packages the DeepSeek-V4.1-Flash-1214 RDNA4 engine patch with example configs. The `upstream-pr/ds41-tp4-superopt` branch is engine-only for a single contribution to [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance). Packaging and GitHub CI stay here.

| Radeon AI PRO R9700 cards | Installed RAM presets |
|---|---|
| 1 (TP1) | [64 GiB](configs/ds41-tp1-64gib.yaml) · [96 GiB](configs/ds41-tp1-96gib.yaml) · [128 GiB](configs/ds41-tp1-128gib.yaml) · [192 GiB](configs/ds41-tp1-192gib.yaml) · [256 GiB](configs/ds41-tp1-256gib.yaml) |
| 2 (TP2) | [64 GiB](configs/ds41-tp2-64gib.yaml) · [96 GiB](configs/ds41-tp2-96gib.yaml) · [128 GiB](configs/ds41-tp2-128gib.yaml) · [192 GiB](configs/ds41-tp2-192gib.yaml) · [256 GiB](configs/ds41-tp2-256gib.yaml) |
| 3 (TP3) | [64 GiB](configs/ds41-tp3-64gib.yaml) · [96 GiB](configs/ds41-tp3-96gib.yaml) · [128 GiB](configs/ds41-tp3-128gib.yaml) · [192 GiB](configs/ds41-tp3-192gib.yaml) · [256 GiB](configs/ds41-tp3-256gib.yaml) |
| 4 (TP4) | [64 GiB](configs/ds41-tp4-64gib.yaml) · [96 GiB](configs/ds41-tp4-96gib.yaml) · [128 GiB](configs/ds41-tp4-128gib.yaml) · [192 GiB](configs/ds41-tp4-192gib.yaml) · [256 GiB](configs/ds41-tp4-256gib.yaml) |

Use the [RDNA4 setup guide](DEEPSEEK41_RDNA4.md) and [model download](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD). Every file in that table was booted with the container's memory capped at the RAM it names, on the cards it names, and measured; each file's header carries its own figures.

The [what did not work](docs/DEAD-ENDS.md) file lists the speed ideas we measured that did not ship, with numbers, setup and what would justify a retry. Read it before trying one again.

Each preset sets two paths you must edit before the server will start: `model:`, the `.rad` container, and `override-chat-template:`, the `deepseek41-1214-minja.jinja` file that sits beside the container in the [Hugging Face repo](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD/tree/main). The container carries no chat template of its own, so without that file `/v1/chat/completions` answers 501 with `no chat template in this container`. A path that does not exist is refused at boot instead, with `--override-chat-template <path>: cannot read the file`, and an empty file is refused the same way.

### Upgrading from the Dec 16 a.m. build

The plugin ABI is unchanged at **51** (`RAD_ABI_VERSION`), and this update changes no kernel source, so kernel and architecture plugins built for the Dec 16 a.m. build load without a rebuild. A plugin built against an older ABI is still refused at load by number, with `plugin ... was built against ABI version <n>; this engine is version 51`, rather than being copied and read past its end. Environment variables you already set keep working, and the six DeepSeek-V4.1 speed settings plus the prefill skip are defaults in this build, so the only DeepSeek variable left to set by hand is `RADIANCE_DS41_CHAIN=1`, a speed setting rather than a requirement: the server starts without it. A build started with no variables before this update produced different output, because `QKV_MULTI` is now on and the two drafting settings (`COUPLE_QTEMP`, `DSPARK_CAND`) have new default values (see the speed settings below). Two behaviour changes ride with them. A chat shorter than one `checkpoint-interval` is now snapshotted at the end of its history, so a follow-up turn resumes there instead of re-reading the conversation whole; longer chats keep the interval rule below, and a chat under 528 tokens or a build with the prefix cache off still re-reads. And one feature that measured flat ships off by default: `RADIANCE_DS41_EP_BALANCE=1` spreads the routed experts evenly over the ranks — measured flat, so it is not on. Nothing about load changes by default: `draft-max-lanes` is unset, so drafting runs for every request. `draft-max-lanes: N` turns drafting off while more than N requests decode, and on this build a gated step also skips the drafter's context pass instead of running it and throwing the result away; at N = 4 the Dec 16 a.m. build measured about 3.5% more at 16 requests, 209.1 tok/s against 202.1 with no flag, and on the bytes that ship the gate read 215.3 against 205.1, about 5%. At 1, 4 and 8 requests the flag changes nothing we can measure, and 4 requests is not gated at all at N = 4. Set it on a server that regularly sees 16 requests at once; it is not in the presets yet because one pass per row is thin evidence. One more difference is deliberate: a prompt whose last chunk used to end in a short tail chunk now keeps those last few tokens in the same chunk, because DeepSeek now saves a checkpoint inside a step instead of cutting the chunk for it. That prompt's own output can differ by a token or so from the Dec 16 a.m. build's; neither shape is closer to the model. The follow-up turns are the change worth upgrading for.

### Presets in this release

The twenty presets fall into three groups, and the chunk size decides whether the skip can engage at all:

- [TP4 / 256](configs/ds41-tp4-256gib.yaml), [TP4 / 192](configs/ds41-tp4-192gib.yaml), [TP4 / 128](configs/ds41-tp4-128gib.yaml), [TP3 / 256](configs/ds41-tp3-256gib.yaml), [TP3 / 192](configs/ds41-tp3-192gib.yaml), [TP3 / 128](configs/ds41-tp3-128gib.yaml), [TP2 / 256](configs/ds41-tp2-256gib.yaml), [TP2 / 192](configs/ds41-tp2-192gib.yaml), [TP2 / 128](configs/ds41-tp2-128gib.yaml): nine zero-NVMe presets running a 4,096-token chunk over `checkpoint-interval: 8192`, with `prefix-resume: nearest`, `weights-disk-tier: false`, right-sized `memory.host-mib`, and `place-shadow-slots: 8` / `place-turnover-floor: 8` (plus `draft-max-lanes: 6` on `TP4 / 256` and `TP4 / 192`). One chunk in two skips, and a follow-up turn resumes from a snapshot near the end of the chat history, so a chat under one interval resumes there instead of re-reading itself, or past one interval from the last 8,192-token boundary or from the prompt's own tail snapshot ([positions](#follow-up-turns)).
- The other eleven: a 2,048-token chunk over the same 8,192 interval, two chunks in four skip; they are the four-card, three-card and two-card files below 128 GiB (`64` and `96 GiB`) and all five one-card files.
- [TP1 / 64 GiB](configs/ds41-tp1-64gib.yaml): the only cell whose experts mostly stay on NVMe (73.2 GiB a rank, 53%), which is why it reads 5.3 / 5.2 / 9.9 tok/s and a 6,000-token follow-up takes 86 s. Its 2,048-token chunk on the 8,192 interval still skips two chunks in four, but the disk tail decides the figure. Run it if 64 GiB is what you have; every other size is several times faster.

A chunk skips only when at least 2,560 prompt tokens follow it and no checkpoint position sits within 2,560 tokens past its end, so `max-num-batched-tokens` decides whether a preset can skip at all, and `checkpoint-interval` decides how many chunks do and what a follow-up turn costs:

| Prompt chunk | `checkpoint-interval` | Chunks that skip |
|---:|---:|---|
| 2,048 | 4,096 | none (the chunk before every checkpoint is inside the margin) |
| 2,048 | 8,192 | 2 of 4 |
| 4,096 | 8,192 | 1 of 2 |
| 4,096 | 16,384 | 3 of 4 |
| 8,192 | 32,768 | 3 of 4 |
| 8,192 | 65,536 | 7 of 8; a chat under one interval resumes from its history end, a longer one from the last boundary |

An unset `checkpoint-interval` means 2,048, not "no checkpoints". The Dec 16 a.m. release gate compared the skip on and off at 2,048 / 8,192, 4,096 / 8,192, 4,096 / 10,000 and 4,096 / 16,384 — 44 cases, 6,852 generated tokens, all identical — all with `prefix-resume: nearest`; the other rows follow from the same distance rule and were not run.

#### Follow-up turns

A chat keeps a snapshot at the end of its history, so the next turn resumes from there instead of re-reading the prompt. The position is the history's end rounded down to the model's 16-token prefill quantum, taken inside the prompt's last chunk rather than by cutting it, and it is kept from 528 tokens of history up. Below that a slot costs more than the re-read.

| chat history | before | now resumes at |
|---|---|---|
| 3,000 tokens | nothing, all 3,078 re-read | 2,992 |
| 6,000 tokens | nothing, all 6,078 re-read | 5,984 |
| 9,000 tokens | 8,192 | 8,992 |
| 12,000 tokens | 11,984 | 11,984 |
| 26,000 tokens | 24,576 | 25,984 |

With both turns generating 32 tokens on a 26K chat, a follow-up that resumes from the history-end snapshot, at 25,888 of 25,916 tokens, starts its reply in 0.79 s against 5.49 s for a cold read of the same follow-up. Resuming from an interval boundary instead, at 24,576, takes 0.87 s against that same 5.49 s. A single 26,003-token prompt whose tail snapshot sits at 26,000 starts in 0.42 s against 7.44 s from a true cold read. In all three comparisons the resumed turn matches a cold prefill cut the same way in text, tokens and top-5 logprobs; only a first read cut into a different chunk grid can differ in its logprobs, which is the chunk-shape change the upgrade note describes.

What it costs: about 0.1 s on a 26K first turn, and one 27 MiB slot of pinned host memory per conversation, none of it on the card.

What still re-reads: a chat whose history is under 528 tokens keeps no snapshot, and a message edited earlier in the conversation invalidates the prefix from that point, so the next turn re-reads from there. Beyond one `checkpoint-interval` a chat also resumes from the last crossed boundary, or from a tail snapshot at least a quarter interval past it, which is what the preset table above is about.

A follow-up that resumes from a snapshot is identical to a cold prefill whose chunks end at the same position, so what can move is wording rather than state: a cold read of the whole conversation cuts a different chunk grid, and its continuation can differ slightly from the resumed one, as can the previous release's. Two cold prefills of one prompt that differ only in chunk size already differ by 1.65 in logprob, more than any resume difference measured, so neither shape is closer to the model.

#### Short answers

- **Do I need `RADIANCE_DS41_CED_SKIP=1`?** No. The prefill skip is on by default in this build; setting it to 1 changes nothing. Only `RADIANCE_DS41_CED_SKIP=0` has an effect, and it turns the skip off. Start with `RADIANCE_DS41_CHAIN=1` and nothing else.

#### Turning the skip on in a preset that cannot engage it

Three lines, in this order, in the model's block:

```yaml
    max-num-batched-tokens: 2048      # or more, memory permitting; not measured on the small presets
    checkpoint-interval: 8192         # or four times the chunk
    prefix-resume: nearest
```

The third line is not optional. `prefix-resume` defaults to `exact` when a prefix cache is on, and in exact mode every position where a cold run starts a chunk is also a possible snapshot, so a chunk below 2,560 tokens can never skip whatever the interval says. `nearest` resumes at the closest checkpoint instead.

Keep an interval four chunks wide with the largest chunk the preset's memory allows.

#### Measured: twenty presets on one, two, three and four cards

All twenty presets were booted with the container's memory capped at the host RAM the row names, on the cards the row names, and measured at 210 W on release 2b, Dec 16, 2026; `TP4 / 256`, `TP2 / 256` and `TP2 / 128` (now at a 4,096-token chunk) were re-measured on 2.10.1 on Dec 18, 2026 from a `0.0%` dropped n-gram page cache (see the marks under the table and [the release notes](docs/releases/ds41-2.10.1-release-notes.md)). Everything added in release 2b was probed at 6,000, 12,000 and 26,000 tokens rather than 3,000, so those rows leave the first follow-up cell blank; they reuse 5,984, 11,984 and 25,984 tokens like the rest.

| Cards | Preset | Context | Sequences | Code tok/s | Prose tok/s | Reasoning tok/s | 16K prefill tok/s | Follow-up 3K / 6K / 12K / 26K | Cached tokens |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 4 x 32 GiB, 256 GiB RAM | [TP4 / 256](configs/ds41-tp4-256gib.yaml) | 400,000 | 16 | 126.3 (weighted; code 146.5) † | 76.6 † | 99.1 † | 4,448 ‡ | — / 2.18 s / 2.34 s / 2.57 s § | — / 5,984 / 11,984 / 25,984 § |
| 4 x 32 GiB, 192 GiB RAM | [TP4 / 192](configs/ds41-tp4-192gib.yaml) | 131,072 | 8 | 141.2 | 65.6 | 135.4 | 4,869 | 2.41 s / 2.08 s / 2.51 s / 2.38 s | 2,992 / 5,984 / 11,984 / 25,984 |
| 4 x 32 GiB, 128 GiB RAM | [TP4 / 128](configs/ds41-tp4-128gib.yaml) | 131,072 | 6 | 139.5 | 65.6 | 135.9 | 4,571 | 2.38 s / 2.06 s / 2.49 s / 2.32 s | 2,992 / 5,984 / 11,984 / 25,984 |
| 4 x 32 GiB, 96 GiB RAM | [TP4 / 96](configs/ds41-tp4-96gib.yaml) ‡ | 65,536 | 4 | 138.0 | 65.3 | 135.3 | 4,677 | — / 2.24 s / 2.44 s / 2.65 s | — / 5,984 / 11,984 / 25,984 |
| 4 x 32 GiB, 64 GiB RAM | [TP4 / 64](configs/ds41-tp4-64gib.yaml) ‡ | 32,768 | 4 | 139.7 | 65.5 | 135.6 | 4,682 | — / 2.22 s / 2.43 s / 2.63 s | — / 5,984 / 11,984 / 25,984 |
| 3 x 32 GiB, 256 GiB RAM | [TP3 / 256](configs/ds41-tp3-256gib.yaml) | 262,144 | 6 | 106.4 | 49.8 | 101.8 | 2,972 | — / 4.46 s / 3.41 s / 3.09 s | — / 5,984 / 11,984 / 25,984 |
| 3 x 32 GiB, 192 GiB RAM | [TP3 / 192](configs/ds41-tp3-192gib.yaml) | 131,072 | 6 | 106.0 | 50.0 | 101.9 | 3,519 | — / 4.36 s / 3.35 s / 3.03 s | — / 5,984 / 11,984 / 25,984 |
| 3 x 32 GiB, 128 GiB RAM | [TP3 / 128](configs/ds41-tp3-128gib.yaml) | 131,072 | 4 | 106.5 | 50.4 | 102.3 | 2,314 | — / 4.26 s / 3.30 s / 3.00 s | — / 5,984 / 11,984 / 25,984 |
| 3 x 32 GiB, 96 GiB RAM | [TP3 / 96](configs/ds41-tp3-96gib.yaml) ‡ | 65,536 | 4 | 107.9 | 50.1 | 102.1 | 2,357 | — / 4.25 s / 3.30 s / 3.01 s | — / 5,984 / 11,984 / 25,984 |
| 3 x 32 GiB, 64 GiB RAM | [TP3 / 64](configs/ds41-tp3-64gib.yaml) † | 32,768 | 2 | 90.8 | 43.2 | 87.2 | 3,198 | — / 8.62 s / 4.87 s / 4.20 s | — / 5,984 / 11,984 / 25,984 |
| 2 x 32 GiB, 256 GiB RAM | [TP2 / 256](configs/ds41-tp2-256gib.yaml) | 131,072 | 6 | 51.8 (weighted; code 55.5) † | 36.1 † | 43.7 † | 2,298 § | 6.53 s / 5.43 s / 4.87 s / 5.04 s § | 2,992 / 5,984 / 11,984 / 25,984 § |
| 2 x 32 GiB, 192 GiB RAM | [TP2 / 192](configs/ds41-tp2-192gib.yaml) | 131,072 | 4 | 70.1 | 38.3 | 77.1 | 2,261 | 5.27 s / 5.56 s / 5.08 s / 5.42 s | 2,992 / 5,984 / 11,984 / 25,984 |
| 2 x 32 GiB, 128 GiB RAM | [TP2 / 128](configs/ds41-tp2-128gib.yaml) | 65,536 | 4 | 57.0 (weighted; code 66.8) † | 36.7 † | 49.1 † | 2,292 § | 6.47 s / 5.35 s / 4.79 s / — § | 2,992 / 5,984 / 11,984 / — § |
| 2 x 32 GiB, 96 GiB RAM | [TP2 / 96](configs/ds41-tp2-96gib.yaml) † | 65,536 | 2 | 62.7 | 34.1 | 68.1 | 2,864 | — / 8.33 s / 6.20 s / 6.16 s | — / 5,984 / 11,984 / 25,984 |
| 2 x 32 GiB, 64 GiB RAM | [TP2 / 64](configs/ds41-tp2-64gib.yaml) † | 32,768 | 2 | 58.2 | 33.3 | 65.4 | 1,921 | — / 22.64 s / 12.86 s / 10.77 s | — / 5,984 / 11,984 / 25,984 |
| 1 x 32 GiB, 256 GiB RAM | [TP1 / 256](configs/ds41-tp1-256gib.yaml) | 131,072 | 2 | 20.8 | 13.4 | 26.7 | 583 | — / 17.28 s / 15.22 s / 17.75 s | — / 5,984 / 11,984 / 25,984 |
| 1 x 32 GiB, 192 GiB RAM | [TP1 / 192](configs/ds41-tp1-192gib.yaml) | 65,536 | 2 | 20.7 | 13.4 | 26.4 | 583 | — / 17.38 s / 15.30 s / 17.86 s | — / 5,984 / 11,984 / 25,984 |
| 1 x 32 GiB, 128 GiB RAM | [TP1 / 128](configs/ds41-tp1-128gib.yaml) | 65,536 | 1 | 20.2 | 13.1 | 25.9 | 618 | — / 20.35 s / 16.52 s / 18.65 s | — / 5,984 / 11,984 / 25,984 |
| 1 x 32 GiB, 96 GiB RAM | [TP1 / 96](configs/ds41-tp1-96gib.yaml) † | 32,768 | 1 | 19.7 | 12.9 | 25.3 | 734 | — / 35.08 s / 22.46 s / 23.47 s | — / 5,984 / 11,984 / 25,984 |
| 1 x 32 GiB, 64 GiB RAM | [TP1 / 64](configs/ds41-tp1-64gib.yaml) † | 32,768 | 1 | 5.3 | 5.2 | 9.9 | 306 | — / 86.02 s / 56.00 s / 61.76 s | — / 5,984 / 11,984 / 25,984 |

**† Not representative of a real host: the disk tier was read from a warm host page cache.** This mark is on the five rows that put experts on NVMe (TP3 / 64, TP2 / 96, TP2 / 64, TP1 / 96, TP1 / 64). The measuring box has 251 GB of RAM and about 150 GB of it held pages from earlier runs, and the host cache was not dropped before these cells. The test container was capped with `docker --memory`, but under cgroup v2 a page is charged to the cgroup that first read it, so the capped container read from the host's page cache without paying for it. On a real host of that size the NVMe-tier experts come from the disk, and the n-gram table too. The two-card 64 GiB file places about 24 GiB a rank of experts on NVMe, and its own header says to expect single-digit tokens a second; the table's 58.2 tok/s does not fit that. Users report lower figures on real hardware: 10.92 tok/s decode on two R9700 cards with 64 GB of RAM at 8K context, and 21.5 tok/s decode with 1.79 s to first token and 786 tok/s prefill at 64K on another two-card 64 GB host (user reports on the public Discord, not measured by us). Per the presets' own headers, experts per rank on NVMe: TP3 / 64 10.3 GiB, TP2 / 96 7.9 GiB, TP2 / 64 23.8 GiB, TP1 / 96 41.2 GiB, TP1 / 64 73.2 GiB; TP3 / 96 0.1 GiB (a rounding margin), TP4 / 96 0.0 GiB and TP4 / 64 0.0 GiB. A remeasure with the host page cache dropped before each cell is pending, and these figures will be replaced by it. The rows stay so the placement and the relative cost between presets are visible.

**‡ Weaker mark: n-gram table reads came from the warm cache.** This mark is on TP4 / 64, TP4 / 96 and TP3 / 96, which keep every expert on the cards or in pinned host RAM, so there was no disk tier to read from cache. The 103 GiB n-gram table was still read from the host's page cache, so prefill and draft acceptance may read high on a real 64 or 96 GB host; decode is likely close. Not remeasured yet.

**The 128 GiB rows and prefill.** Cold prefill at every size reads the n-gram table, and the same warm cache helps it, so the 16K prefill figures of the 128 GiB rows (and of the 192 and 256 GiB rows, to a smaller degree) may be higher than a host that has not read the table recently. That effect measured 8 to 15% between two boots of one file on the measuring box. Decode on rows with no expert on NVMe is much less exposed.

† BetterBench 0.6.1 novel prompts (`TP4 / 256` and `TP2 / 256` at temperature 1.0, seed 42; `TP2 / 128` greedy), one pass from a `0.0%` dropped n-gram table; single-request decode swings between boots and BetterBench novel prompts run 15 to 35% below Dec 16's fifth-repeat warm-expert cell harness (compare `TP2 / 256` first-repeat `43 / 28 / 48 tok/s` vs fifth-repeat `70.5 / 38.1 / 76.7 tok/s` on Dec 16).

‡ BetterBench depth 16000, a prompt of 11,788 tokens, median of 8 runs, `0.0%` dropped n-gram table (`TP2 / 256` BetterBench depth 16000 / 32000 / 64000 medians read `2,078 / 2,378 / 2,290 tok/s`, and `TP2 / 128` read `2,118 / 2,413 tok/s` at 16K / 32K).

§ Single cold 16,000-token prefill and one run per turn from the release exactness probe on 2.10.1 (200 generated tokens, `0.0%` dropped n-gram table); the other 17 rows use the fifth-repeat cell harness of Dec 16 and were not re-run.

How the rows were measured: one request at a time, greedy, 400 generated tokens, and the figure in the table is the fifth repeat of the same prompt; the prefill column is a single cold 16,000-token prompt. The follow-up column is the whole second turn (200 generated tokens) after a first turn on a 3,000-, 6,000-, 12,000- and 26,000-token conversation, and the last column is how many of its prompt tokens the server reused from the first turn. Each server started with `RADIANCE_DS41_CHAIN=1` and no other variable, with its memory capped at the RAM the row names. The other 19 rows were measured on release 2b on Dec 16, 2026 and were not re-run on 2.10.1: their decode columns are that build's warm probe figures (the release 2b gate re-measured the decode step on that build and found it unchanged, 24.21 ms and 2.138 tokens a step against 24.17 and 2.132). The TP4 / 256 row was measured on Dec 17, 2026 on this build, on the shipping preset, max-num-seqs 16, by the 2.10.1 release gate (marks †, ‡ and § above), so it is not the fifth-repeat method of the other rows.

The first request on a new topic is 15 to 40% slower than the fifth repeat until the experts it needs are on the cards: on the same cells the first repeat ran at 105 / 56 / 119 tok/s (code / prose / reasoning) on TP4 / 192, 109 / 56 / 119 on TP4 / 128, and 43 / 28 / 48, 43 / 28 / 48 and 44 / 28 / 49 on TP2 / 256, TP2 / 192 and TP2 / 128.

The prefill column is one read and moves between runs: the same 4,096-token chunk over the same 8,192 interval gave 4,782, 3,950 and 4,456 tok/s on three cells of the Dec 16 a.m. build, partly because a cold read of the 103 GiB n-gram table depends on what the page cache already holds (that effect measured 11 to 17% on unseen text). Upgrading [TP2 / 128](configs/ds41-tp2-128gib.yaml) from a 2,048-token chunk to a 4,096-token chunk raised its single cold 16,000-token prefill from `1,326` to `2,292 tok/s` (`0.0%` dropped cache), and [TP4 / 128](configs/ds41-tp4-128gib.yaml) and [TP3 / 128](configs/ds41-tp3-128gib.yaml) now ship with a 4,096-token chunk as well.

Two things in the table are not accidents. **Prose accepts fewer drafts than code**: about 1.45 tokens a step against 3.05, which is why prose reads 65 against 141 tok/s on four cards and 38 against 70 on two. **The follow-up and cached-token columns are this build's.** The Dec 16 a.m. build had no resume point below 8,192 tokens, which is why its 6,000-token follow-up re-read everything in every cell while the 12,000- and 26,000-token ones resumed at 11,984 and 24,576. This build writes a snapshot at the end of the chat history, so a 3,078-token chat resumes at 2,992 and a 6,078-token one at 5,984 in every cell, and a 26,000-token chat at 25,984. On four cards the RAM tier buys context, not speed - the four TP4 cells measured with the same probe (64 to 192 GiB) are within 2.5% of each other, and none of them spills an expert to disk. The least host RAM that keeps every expert off NVMe is 192 GiB on one card, 128 GiB on two, 96 GiB on three and 64 GiB on four; below those sizes the disk share rises from 10% at TP1 / 128 to 53% at TP1 / 64.

**What the wider interval cost a short chat, on the Dec 16 a.m. build.** The published TP2 / 192 file wrote a checkpoint every 2,048 tokens, so its 6,078-token follow-up resumed at 4,096 and its reply began after an estimated 1 to 2 s. The new file re-read all 6,078 tokens: on two cards a first turn of 6,000 tokens plus 64 generated took 7.0 s, so a chat under 8,192 tokens waited about 5 to 6 s before each reply started (about 2 s on four cards) against an estimated 1 to 2 s before. The whole second turn, 6,078 tokens plus a 200-token reply, took 10.9 s against 7.8 s. A longer reply recovered the difference, because the new file generates faster: 38 tok/s on prose and 70 on code against about 27 tok/s estimated for the old file from its turn totals. A short reply in a short chat was simply slower there. Past 8,192 tokens it was quicker again (12,078 tokens: 5.3 s against 7.7 s). This build's chat-history snapshot removes that cost: on the two-card cells the whole 6,000-token follow-up now takes 5.61 s on TP2 / 256, 5.56 s on TP2 / 192 and 5.42 s on TP2 / 128, against 10.96, 10.89 and 11.44 s on the Dec 16 a.m. build, and each reuses 5,984 of the first turn's 6,000 tokens where the a.m. build reused none. The Dec 16 morning [TP2 / 192](https://github.com/Pearcenator/RadianceDeepSeek41/blob/a0620c6f/configs/ds41-tp2-192gib.yaml) and [TP2 / 128](https://github.com/Pearcenator/RadianceDeepSeek41/blob/a0620c6f/configs/ds41-tp2-128gib.yaml) files stay in the repository history for anyone who prefers the old trade. Do not reach for a larger `checkpoint-interval` instead: nothing above 8,192 was measured with the skip, and 16,384 was measured to lose the 12,078-token resume.

A variant of the TP4 / 256 file that keeps 8 sequences instead of 16 and puts 1.8 GiB a card more experts on the cards measured 143 tok/s on code and 65 on prose on release 2b on Dec 16. It is not a shipped file and was not re-run on 2.10.1; the shipped preset keeps 16 sequences.

#### A measured alternative for the TP4 / 256 GiB preset

The table below comes from a different method than the BetterBench figures above it and is not comparable with them number for number: one request each, novel text, the page cache warmed by a discarded pass, same build and same four cards, Dec 16, 2026. Only the `checkpoint-interval` line changes between rows; the chunk stays 4,096.

| `checkpoint-interval` | 15,698-token prompt | 31,378-token prompt | 62,738-token prompt |
|---|---:|---:|---:|
| skip off (`RADIANCE_DS41_CED_SKIP=0`) | 3,074 tok/s | 3,494 tok/s | 3,169 tok/s |
| 8,192 (shipped) | 3,999 tok/s | 4,199 tok/s | 3,528 tok/s |
| 16,384 | 5,024 tok/s | 5,785 tok/s | 4,524 tok/s |

Changing that one line to `checkpoint-interval: 16384` buys about 25 to 38% more cold prefill, and the price is that a follow-up turn re-reads up to 16,384 tokens instead of up to 8,192. On text the server has not read before, the first pass is slower again, because the 103 GiB n-gram table is read from NVMe until the page cache holds the rows it needs: 2,741 / 2,897 / 2,662 tok/s on the very first pass at those three depths with the skip off.

This release was gated on DeepSeek V4.1 Flash only; other model families were not re-run through these checks. Measured speed on the Dec 18, 2026 update (TP4, four R9700 cards at 210 W, 256 GiB host RAM, BetterBench 0.6.1, one pass, seed 42, temperature 1.0, `0.0%` dropped n-gram table; exactness against release 2b identical across every case): **126.3 tok/s** single-request decode (weighted task mix; `code 146.5`, `json 165.2`, `summarization 136.4`, `file_edit 126.0`, `reasoning 99.1`, `math 98.3`, `prose 76.6`, `chat 72.1`), **120.7 ms** time to first token (p50), **22.48 ms** mean decode step, **4,448 / 5,157 / 4,939 tok/s** cold prefill at 16K, 32K and 64K (median of 8, up +19.3% / +21.2% / +21.7% over Dec 17's 3,728 / 4,256 / 4,057 tok/s), and **92.1 / 155.4 / 200.6 / 235.5 tok/s** aggregate concurrency at 1 / 4 / 8 / 16 requests (up +14.3% at c16 over Dec 17's 206.0 tok/s). With `checkpoint-interval: 65536` (not a shipped chat preset), cold BetterBench prefill medians reach **5,158 / 6,307 / 6,549 tok/s** at 16K / 32K / 64K from a `0.0%` dropped n-gram table. The gate starts the [TP4 / 256 GiB preset](configs/ds41-tp4-256gib.yaml) with `RADIANCE_DS41_CHAIN=1` and no other variable, at the preset's 4,096-token chunk over `checkpoint-interval: 8192` with `draft-max-lanes: 6`. The preset as it ships has the `expert-profile` line active (the `ds41-1214-live-expert-profile-43l.json` file from the [Hugging Face repo](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD) must sit beside the model, or the server stops at boot), `vision-tower-placement: ram`, `place-shadow-slots: 8` and `place-turnover-floor: 8` (a smaller standing reserve in the expert slab, so more experts stay on the cards), `weights-disk-tier: false`, the chat template override and sampling defaults (`temp: 1.0`, `top-p: 0.95`, `top-k: 20`). All figures in this paragraph come from `0.0%` dropped-cache boots; prefill reads higher when the table is already in the page cache, so figures taken that way are not comparable with these.

These prefill figures are lower than the 5,752 tok/s quoted before release 2b, and the shape is why. That figure needed `RADIANCE_DS41_CED_SKIP=1` set by hand and a 65,536-token checkpoint interval, where seven prompt chunks in eight skip but a follow-up turn often re-reads the whole conversation. The shipped preset lets one chunk in two skip and resumes a follow-up from the nearest checkpoint at or below the end of the chat history — the release 2b gate's follow-up turns re-read 86 and 94 tokens at 3,000 and 12,000 where the release before it re-read 3,078 and 94; the 2.10.1 gate's re-read 94 at 6,000, 12,000 and 26,000. A build started with no settings read at about 3,300 tok/s cold before (what public users reported, and `RADIANCE_DS41_CED_SKIP=0` measured 3,144 to 3,449 tok/s on Dec 16 on other text), so the default path is faster than an unconfigured build, and the hand-tuned cold-read path is still there for anyone whose workload is long cold reads: set `checkpoint-interval: 65536` for its prefill, and note what it costs a chat: one under 65,536 tokens resumes from its history end, while a longer one resumes from its last 65,536 boundary, re-reading the rest. From a dropped n-gram table, the 2.10.1 gate read 3,661 / 4,196 / 4,015 tok/s at the 16K / 32K / 64K targets on the shipped preset (mean of two boots; the BetterBench pass above read 3,728 / 4,256 / 4,057), 4,416 / 5,282 / 5,510 with `checkpoint-interval: 65536` (two boots), and 5,176 / 6,283 / 6,080 with `RADIANCE_DS41_ENGRAM_GATHER_AHEAD=1` added to that; the 65,536 shapes are not shipped presets. On the shipped preset, that variable (off by default, not set by any preset) measured 4,231 / 4,881 / 4,339 tok/s against 3,714 / 4,250 / 4,057 without it, with bit-exact output (one measurement, four boots; see the release notes). Follow-up turns at 6,000, 12,000 and 26,000 tokens re-read 94 tokens in every arm of that gate, the 65,536-interval arms and release 2b included, so at those sizes the interval did not change a follow-up; longer conversations were not measured on 2.10.1.

Decode is one pass: 119.6 tok/s weighted. Single-request decode swings between 111 and 127 tok/s between boots of this build (the gate's single-stream medians), so no decode gain or loss is claimed against release 2b or any earlier build. Against release 2b, from the gate's like-for-like pairs (the same gate, the same method, two boots each, from a dropped n-gram table, the shipped checkpoint-interval of 8,192): the one-row decode step is 22.9 ms against 24.7 ms for release 2b, 7% shorter; prefill is about +2 to +3% (+2.3% at 11.8K, within one run-to-run spread of the 2b boots, +2.2% at 23.5K, +3.0% at 47.1K). The step difference is well outside the spreads between boots (0.3% for 2b, 1.0% for this build). On a fixed five-draft config an earlier build measured 111.4 tok/s with `RADIANCE_DS41_CHAIN=1` and 99.1 without it (BetterBench, one pass each), so the start flag matters. The [setup guide](DEEPSEEK41_RDNA4.md#wave-5-8-settings) has the interval's effect on follow-up turns, as measured on Dec 15 and 16.

### Gate status

- The first release's strict RDNA4 ISA audit (`radisa`, zero-spill policy) reported 125 findings, all in foundation kernels: `r4d_gemm_iqr.hip` (65 small scratch spills of 8 to 476 bytes, plus 2 `MISSING_ALU_WAIT`), `r4d_hc_bf16.hip` (36 `CHAIN_MISSING_DCACHE_INV`), `r4d_gemm_i8a8.hip` (10 spills), `r4d_mla_sink.hip` (9 spills) and `r4d_gemm_bf16_nt_m64.hip` (3 `CHAIN_MISSING_DCACHE_INV`). Those five units were unchanged until release 2b, so the findings were still there at that release (see Known issues); on 2.10.1 two of them changed, see the 2.10.1 entry below. `chain_scalar_audit --check` passes, and the CPU `radmath` tests pass (`scripts/ci/run_radmath_ci.sh`).
- Wave 5-8 update (2026-12-15): the ISA gate (`scripts/ci/run_radmath_ci.sh --stage 2 --strict`) passes on `libgeneric/gen_glm.hip`, `libr4d/r4d_ar_mhc_pcn.hip`, `libr4d/r4d_ds41_elem.hip` and `libr4d/r4d_ds41_sparse.hip`: 524 kernels, 0 hazard findings, 0 VGPR spills. 218 of those kernels spill SGPRs (216 into VGPR lanes only; two chained `ds41_attn_sparse_sink_kernel` variants also use 68 and 132 bytes of scratch per lane), which the gate does not fail. `plugin/glm/glm.hip` and `libr4d/r4d_ar_entry.hip` also changed in Wave 5 and have not been audited. `chain_scalar_audit --check` passes (241 chained kernels).
- Dec 16 update: no kernel source (`.hip`) changed since the Wave 5-8 update, so the `radisa` result above stands. `chain_scalar_audit --check` was re-run on the rebuilt tree and passes (3,741 chained kernels, 0 findings). The unit suites pass, and 44 exactness cases at four shapes (2,048 / 8,192, 4,096 / 8,192, 4,096 / 10,000 and 4,096 / 16,384) — cold prompts from 1,000 to 64,000 tokens, 13 lengths around the skip margin, follow-up turns, a second request arriving mid-read; 200 generated tokens each, 6,852 in total — give identical text, tokens and logprobs with the prefill skip on and off. The fork's CPU test list passed in the release tree, 14 of 14.
- Release 2 update (Dec 16, after the a.m. build): the plugin ABI stays 51 and no kernel source (`.hip`) changed since the Dec 16 a.m. build, so the earlier `radisa` result stands. The unit suites and the functional gates pass, CI stage 3 passes 11 of 11, and `chain_scalar_audit` reports 3,741 chained kernels with 0 findings. 36 exactness cases at three shapes (2,048 / 8,192, 4,096 / 8,192 and 4,096 / 10,000) give identical text, tokens and logprobs with the prefill skip on and off, 5,524 generated tokens in all, follow-up turns included, over the history-end snapshots and the drafter gate; the follow-ups resumed at 8,992 of 9,078 tokens, 11,984 of 12,078 and 25,984 of 26,078, where the Dec 16 a.m. build resumed at 8,192, 11,984 and 24,576. Compared with the Dec 16 a.m. build on the same prompts, the cold prompts for which that build cut a tail chunk differ after 10 to 29 generated tokens; with `prefill-tail-snapshot: off` on both builds every cold prompt is identical to the a.m. build. Decode is unchanged: 24.21 ms and 2.138 tokens a step against 24.17 ms and 2.132 on the a.m. build. Prefill reads 3,774 / 4,338 / 4,005 tok/s at 16K / 32K / 64K depth (prompts of 11,781 / 23,559 / 47,165 tokens) where the a.m. build read 3,558 / 4,151 / 3,894. A single weighted BetterBench pass reads 110.7 tok/s against release 1's 115.7; a single pass moves about 5% with what it happens to generate, and at one request the two builds are equal within noise, so that is not reported as a change. The TTFT p50 is 125 ms. As configured the two builds are level under load: 84.7 / 155.9 / 185.5 / 205.1 tok/s at 1 / 4 / 8 / 16 requests against 83.8 / 151.3 / 184.3 / 202.1, and with `draft-max-lanes: 4` these read 83.6 / 152.3 / 190.3 / 215.3 against 83.2 / 156.9 / 187.9 / 209.1, about 5% more at 16 requests.
- 2.10.1 update (Dec 17, 2026): the plugin ABI stays 51 and the unit tests pass. The ISA gate judged 44 gfx1201 units (21 changed units and 23 that include a changed header) against the release-2b base: 7,647 kernels, 0 failures; 402 waivers for entries identical to the base, and 5 waivers for cold spills outside any loop (listed). `chain_scalar_audit` covered 3,871 chained kernels and kept the cache invalidate in all of them. CI stage 3 passes. The release gate ran 12 arms from a dropped n-gram table and all 15 exactness pairs are identical, with identical same-build control pairs, the new build against release 2b among them.
- Dec 18, 2026 update: plugin ABI stays 51, 16 of 16 unit test suites pass, `radisa` passes on all 7 modified `.hip` units (0 hazard errors, 0 loop VGPR spills), and `chain_scalar_audit` passes across all 3,874 chained kernels (0 findings). Four 4-boot BAAB gates plus final TP4 (`256 GiB`) and TP2 (`256 GiB`, `128 GiB`) passes from a `0.0%` dropped n-gram table all verified bit-exact output (`0.000000` worst logprob difference). See [the 2.10.1 release notes](docs/releases/ds41-2.10.1-release-notes.md) for the full breakdown and upstream credits (`befcake`, `naghs`, `leo-3889`).

- Comparing builds: probes from this build are the reference for its own output. A prompt whose last chunk changed shape can differ from the Dec 16 a.m. build by a token or so, so a stored probe of that build is not a like-for-like reference even when the settings match. The nine unit suites pass.

### DeepSeek-V4.1 speed defaults

The DeepSeek-V4.1 plugin now defaults to the speed settings our TP4 gates measured. The plugin declaration note (`DS41 speed settings:`) records all seven states in the declared graph and dashboard notes. Each explicit variable still wins. Start a preset with chaining enabled:

```sh
RADIANCE_DS41_CHAIN=1 radiance --config configs/ds41-tp4-256gib.yaml
```

The ten settings below need no environment variables (each explicit `=0` still turns its flag off):

- `RADIANCE_DS41_CHAIN=1` (off: `0` or unset) enables chained DS41 decode rows. It stays opt-in because the shared `libr4d` row gate would also change other plugins' launches, and it is worth 62.4 tok/s against 58.7 on TP4, one request, no drafting; with drafting on (fixed five drafts) it reads 111.4 tok/s against 99.1 without it.
- `RADIANCE_DS41_STEP_TRIM=7` (off: `0`) trims step operations; measured identical (all three switched off together, drafting off, 5 cases).
- `RADIANCE_DS41_AR_PCN4=1` (off: `0`) fuses the four-rank all-reduce into post-collapse norm; TP4 only, measured identical (all three switched off together, drafting off, 5 cases).
- Quantized activation reuse between consecutive matching projections is always on (no switch); measured identical (all three switched off together, drafting off, 5 cases).
- `RADIANCE_DS41_QKV_MULTI=1` (off: `0`) fuses query and key/value projections for batches of at most 16 tokens. **It changes output:** greedy runs diverged after 29 to 42 tokens in all 5 cases against the switch off, and the chosen-token logprob differed by up to 0.40 (mean 0.006 to 0.037) before the first differing token, because float accumulation order differs between the fused launch and the separate chained rows and the int8 activation quantisers amplify it. Every figure published for this container was measured with it on; a build started with no variables before this update ran the other path, so its output changes with this update, and we have no measurement that either path is closer to the original model.
- `RADIANCE_DS41_FUSE_CONN=1` (off: `0`) fuses rotated int8 activation quantisation (`had_quant_act_i8g`) into `mhc_collapse_rmsnorm`, `mhc_post_collapse_rmsnorm` and 4-rank `ar_mhc_post_collapse_rmsnorm` for batches up to 16 rows; byte-identical across TP1..TP4 (`0.000000` worst logprob difference).
- `RADIANCE_DS41_ENGRAM_GATHER_AHEAD=1` (off: `0`) pre-gathers the next prefill chunk's Engram rows on a helper thread and copies them only on an exact ID match; bit-exact by construction.
- `RADIANCE_DS41_CED_COMPACT=1` (off: `0`) runs upper layers `21..39` only over the compact active window `[cw0, T)` on partial-skip tail chunks; measured bit-exact in BAAB (`0.000000`).
- `RADIANCE_DS41_SPLIT_INDEX=1` (off: `0`) distributes complete prefill `index_score` + `index_topk` runs across 4 attention ranks on TP4 (`tp-wire: exact`) and gathers the selected indices; measured bit-exact in BAAB (`0.000000`).
- `RADIANCE_DS41_COUPLE_QTEMP=0.95` (old value: `0.6`) sets the coupled DSpark draft sampling temperature; with drafting on, output can differ from the old default.
- `RADIANCE_DS41_DSPARK_CAND=32` (old value: `16`) sets the DSpark Markov walk's candidate count; with drafting on, output can differ from the old default.

Those two differences sit inside the drafter's proposal step. Every drafted token is still verified by the model, so the effect is a different distribution of accepted drafts, not an unchecked token: a run at a different temperature or candidate count can accept a different token where the top two candidates are nearly tied, in the same way speculative decoding differs from plain decoding at all.

See the [setup guide](DEEPSEEK41_RDNA4.md#speed-settings) for details.

### Known issues

- **The 64 and 96 GiB rows were measured with a warm host page cache.** See the † and ‡ notes under the measured table: the five rows with an NVMe tier († TP3 / 64, TP2 / 96, TP2 / 64, TP1 / 96, TP1 / 64) are not representative of a real host, and the three without (‡ TP4 / 64, TP4 / 96, TP3 / 96) may read high on prefill and draft acceptance. A remeasure with caches dropped before each cell is pending.
- **The RDNA4 foundation kernels still carry the first release's ISA findings (state at release 2b).** On 2.10.1 two of the five units, `r4d_gemm_i8a8.hip` and `r4d_hc_bf16.hip`, changed upstream, and the 2.10.1 ISA gate judged them against the upstream 2.10.1 base, so findings identical to that base were waived rather than fixed. At release 2b the 125 strict `radisa` findings above were unfixed, because none of those five units had changed since that release: 65 small scratch spills of 8 to 476 bytes and 2 `MISSING_ALU_WAIT` in `r4d_gemm_iqr.hip`, 36 `CHAIN_MISSING_DCACHE_INV` in `r4d_hc_bf16.hip`, 10 spills in `r4d_gemm_i8a8.hip`, 9 in `r4d_mla_sink.hip`, and 3 `CHAIN_MISSING_DCACHE_INV` in `r4d_gemm_bf16_nt_m64.hip`. Re-counting `r4d_gemm_i8a8.hip` on today's bytes still finds 10 kernels with scratch spills of 8 to 24 bytes and 1 to 5 VGPR each, for example `gemm_8a8_prefill_row_kernel` at 16 bytes and 3 VGPR. Fixing these is a prerequisite for an upstream PR, and the Wave 5-8 gate result above does not cover this library.
- **A long chat still re-reads from its last checkpoint.** Inside one `checkpoint-interval` a follow-up resumes from the snapshot at the end of its history, but above it the resume point is the last crossed boundary, or a tail snapshot at least a quarter interval past that boundary, and the prompt after the resume point is read through every layer again. With the shipped 4,096 over 8,192 that is at most two chunks; a 65,536 interval makes a long chat resume from its last 65,536 boundary and re-read the rest.
- **A very short chat still re-reads whole.** The history-end snapshot needs a chat of at least 528 tokens and the prefix cache on (`prefix-cache-mib`, 8,192 in the shipped preset); below that, or with the cache off, every turn re-reads the conversation from the start.
- **Builds before this update shipped presets without a chat template.** Those presets set no `override-chat-template`, and the container carries none, so `/v1/chat/completions` answered 501 with `no chat template in this container`. Add `override-chat-template: /models/deepseek41-1214-minja.jinja` under `model:` and put that file there, or set `--override-chat-template` on the command line.
- **All twenty presets were measured on release 2b (Dec 16, 2026), and nine of them are new files in that release.** [TP1 / 96](configs/ds41-tp1-96gib.yaml), [TP1 / 256](configs/ds41-tp1-256gib.yaml), [TP2 / 96](configs/ds41-tp2-96gib.yaml), [TP3 / 64](configs/ds41-tp3-64gib.yaml), [TP3 / 96](configs/ds41-tp3-96gib.yaml), [TP3 / 128](configs/ds41-tp3-128gib.yaml), [TP3 / 192](configs/ds41-tp3-192gib.yaml), [TP3 / 256](configs/ds41-tp3-256gib.yaml) and [TP4 / 64](configs/ds41-tp4-64gib.yaml) are new. [TP1 / 128](configs/ds41-tp1-128gib.yaml), [TP1 / 192](configs/ds41-tp1-192gib.yaml), [TP1 / 64](configs/ds41-tp1-64gib.yaml), [TP2 / 64](configs/ds41-tp2-64gib.yaml) and [TP4 / 96](configs/ds41-tp4-96gib.yaml) replace published files with different settings: a 2,048-token chunk on an 8,192-token interval, adaptive drafting at three verify tokens and the expert profile. The other six keep the settings they shipped with and gain measured headers, and the three two-card files among them take a one-word header fix. **The two-card files were slower than the ones they replaced on short chats in the Dec 16 a.m. build** because the published TP2 / 192 resumed a 6,078-token follow-up at 4,096 tokens while the new file re-read all of it; release 2b's chat-history snapshot removes that cost, so a 3,078-token chat resumes at 2,992 (measured on release 2b; the 2.10.1 probe covers 6,000 tokens and up). The Dec 16 morning TP2 files remain in the repository history at commit `a0620c6f` for users who prefer the old trade.
- **Prompts shorter than 6,656 tokens see no prefill gain at all.** The first chunk skips only when at least 2,560 tokens follow its end, so the floor is chunk + 2,560 — 6,656 tokens at the shipped 4,096 over 8,192. The general rule holds for any setting: a prompt must exceed its chunk size by 2,560 tokens before its first chunk can skip.
- **A request that carries several images can stop the model for every client.** The images of a request may share one encoder pass; the pass is limited by patch count, while the vision plugin also checks that the merged rows (each image rounded up) stay within one ninth of the patch limit (1,820 at the default), so a pair of 1274 x 1260 images, or by arithmetic from the planner four 1024 x 768 images on an idle server, fits one check and fails the other; the failed pass stops the model, which reloads (about 55 s with preload) and fails the requests in flight. Reported by a user and worked out from the code; not reproduced on a card here. One image per request, or smaller images, avoids it. The same code is in release 2b, 2.9.0 and upstream 2.10.1.
- **Every request re-encodes every image in its prompt.** There is no cache of encoded images between requests, so a long conversation that carries images pays the encoder cost on every turn. Same code in release 2b and upstream 2.10.1.
- Speculative decoding is not bit-identical to plain decoding (below); set `num-speculative-tokens: 0` if you need bit-identical output.

## Upstream Radiance overview

An inference server for AMD GPUs written in C++20 and HIP. It serves language and vision-language models, embeddings, rerankers, speech recognition, text-to-speech, music, image, video and 3D generation behind one process and one port.

Its HTTP and WebSocket API speaks OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/images/*`, `/v1/audio/*`, `/v1/videos`, `/v1/realtime`), Anthropic (`/v1/messages`), vLLM (`/v1/rerank`, `/v1/classify`, `/metrics`, `/tokenize`) and llama-server (`/completion`, `/infill`, `/props`). Architectures, kernel libraries and quantisers are `.so` plugins using a stable C ABI ([`docs/PLUGIN.md`](docs/PLUGIN.md)).

**Hardware support:**
- **AMD RDNA4** (`gfx1200`, `gfx1201`, `gfx12-generic`): `libr4d` and `plugin/glm` (EXL3-V3 plugins are maintained out of tree).
- **AMD RDNA3** (`gfx110x`, `gfx11-generic`): `libr3d`.
- **AMD RDNA2** (`gfx1030`..`gfx1036`, `gfx10-3-generic`): `libr2d` (wave32 VALU; the family has no matrix cores).
- **AMD RDNA3.5** (Strix Point `gfx1150`, Strix Halo `gfx1151`, `gfx1152`): `libhalo` (WMMA), with `libr3d` behind it.
- **AMD Vega 20** (`gfx906`, Instinct MI50/MI60, Radeon VII): `libv20`, built with `-DRAD_GPU_TARGETS=gfx906`.
- **AMD CDNA1** (`gfx908`, Instinct MI100): `libcdna`, built with `-DRAD_GPU_TARGETS=gfx908`.
- **Shared GPU fallback**: `libgeneric` supplies hardware-neutral HIP kernels behind every GPU kernel library.
- **CPU (x86-64)**: `libavx` (AVX-512 / AVX2+FMA / AVX / scalar) serves every model without a GPU.

Support development on [Patreon](https://patreon.com/StillDeadCode).

---

## Quick Start (Docker)

The host needs Docker and an `amdgpu` kernel driver supporting ROCm 10.1 (no host ROCm install required). Enable **Above 4G Decoding** and **Resizable BAR** in firmware for full performance.

The [`stilldeadcode/radiance`](https://hub.docker.com/r/stilldeadcode/radiance) image bundles kernels for `gfx1201`, `gfx12-generic`, `gfx11-generic`, `gfx1150` and `gfx1151`:

```sh
docker pull stilldeadcode/radiance
git clone https://codeberg.org/StillDeadcode/radiance.git
cp -r radiance/deploy/compose ~/radiance-compose && cd ~/radiance-compose
cp .env.example .env                 # set RADIANCE_MODELS, RADIANCE_API_KEY, device GIDs
docker compose -f tp2.yaml up -d     # tp1.yaml for 1 card, tp2.yaml for 2, tp4.yaml for 4
```

Each compose file serves multiple models behind one port, loading and swapping them on demand ([`docs/MULTIMODEL.md`](docs/MULTIMODEL.md)). Edit the matching `tp*.radiance.yaml` to keep only the models you have. See [`docs/DOCKER.md`](docs/DOCKER.md) for standalone `docker run` and custom `docker/build.sh` targets.

Send a request or open the web dashboard at `http://localhost:8000/`:

```sh
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"minicpm5-2b-iq8r","messages":[{"role":"user","content":"hi"}],"max_tokens":50}'
```

---

## Build from Source

Requires Linux, git, CMake 3.21+, Ninja, and C++20 (tested with the `clang` shipped in ROCm 10.1; ROCm 7.2 is also supported; set `ROCM_PATH` if not `/opt/rocm`).

```sh
git clone https://codeberg.org/StillDeadcode/radiance.git && cd radiance
./build.sh                                                 # build for attached GPUs + fast tests
./build.sh --no-hip                                        # host CPU backend only
cmake -S . -B build -G Ninja -DRAD_GPU_TARGETS='gfx1201'   # cross-compile for specific targets
```

To install, set `-DCMAKE_INSTALL_PREFIX=/opt/radiance` at initial configure time and run `cmake --install build`. (The compiled-in plugin search path comes from that prefix; from a build tree, set `RADIANCE_HOME=$PWD/build/radiance_home`.)

Create a `radiance.yaml` (see [`docs/GUIDE.md`](docs/GUIDE.md) and [`docs/MULTIMODEL.md`](docs/MULTIMODEL.md) for all keys):

```yaml
server:
  port: 8000
models:
  minicpm5-2b-iq8r:
    model: StillDeadcode/minicpm5-2b-iq8r   # local .rad, HF checkpoint dir, or HF repo id
```

```sh
export RADIANCE_HOME=$PWD/build/radiance_home
build/bin/radiance --config radiance.yaml --check
build/bin/radiance --config radiance.yaml
```

> Migrating from pre-2.0 CLI flags? Run `rad-yaml --model x.rad --tp 2 > radiance.yaml` to convert them.

---

## Supported Models

Radiance serves self-contained `.rad` containers (weights, tokenizer, chat template, and optional drafter/vision tower) as well as unquantised Hugging Face checkpoints directly. Ready-to-run containers and recipes are listed below; full architecture details live in [`docs/ARCHITECTURES.md`](docs/ARCHITECTURES.md).

### Text & Multimodal LLMs

| Family | Notable Models & Modalities | Pre-built Containers / Conversion |
|---|---|---|
| **Qwen3.5 / 3.6 / 3.8 / 4** | Qwen4-35B-A3B MoE (vision, DFlash2/MTP), Qwen3.8-27B (vision, DFlash2), Qwen3.6-35B-A3B MoE (MTP), Qwen3.8-Flash-Next MoE (vision, MTP), Qwen3-VL 32B | [Qwen4-35B-A3B IQ8R-RTN](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn) · [Qwen4-35B-A3B IQ6R + DFlash2](https://huggingface.co/gostar77/qwen4-35b-a3b-iq6r-df2) · [Qwen4-35B-A3B IQ5R + DFlash2](https://huggingface.co/gostar77/qwen4-35b-a3b-iq5r-df2) · [Flash-Next IQR-V4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4) · [Flash-Next IQ5R BF16-PLE](https://huggingface.co/gostar77/qwen3.8-flash-next-iq5r-v4-u5-w5-bf16ple) · [Flash-Next U4/W6NL BF16-PLE](https://huggingface.co/gostar77/qwen3.8-flash-next-u4-w6-bf16ple) · [Flash-Next Q5 W5DN64 BF16-PLE](https://huggingface.co/gostar77/qwen3.8-flash-next-radiance-q5-w5dn64-bf16ple) · [27B IQ8R](https://huggingface.co/StillDeadcode/qwen3.8-27b-iq8r-dflash) · [27B IQR-V4](https://huggingface.co/StillDeadcode/qwen3.8-27b-iqr-v4) · [Hemmingway-1.5 (27B fine-tune) IQ4R-S + MTP](https://huggingface.co/gostar77/hemmingway-1.5-iq4r-s-tool-tail-mtp-gptq) · [35B-A3B IQ8R](https://huggingface.co/StillDeadcode/qwen3.6-35b-a3b-iq8r) |
| **Gemma 3 & 4** | Gemma 4 12B / 26B-A4B MoE / 31B (vision, audio on E2B/E4B, DFlash2/MTP), TranslateGemma 27B | [31B EXL3-V3](https://huggingface.co/keptn/gemma4-31b-exl3) · [12B EXL3-V3](https://huggingface.co/keptn/gemma4-12b-exl3) · [TranslateGemma 27B](https://huggingface.co/StillDeadcode/translategemma-27b-i8) · [MedGemma 2 26B-A4B i8 TP2](https://huggingface.co/FrancyPantz/medgemma-2-26b-a4b-it-radiance-i8) |
| **GLM-5.3 / DeepSeek-V4.1 / ERNIE-5.5** | GLM-5.3-Flash (vision, MTP), DeepSeek-V4.1-Flash (vision, DSpark), ERNIE-5.5-Flash-Preview (DSpark) | [GLM-5.3 IQR-V4](https://huggingface.co/animusnull/glm-5.3-flash-iqr-v4) · [GLM-5.3 IQR-V4 + MTP](https://huggingface.co/AustinM731/glm-5.3-flash-iqr-v4-mtp) · [DeepSeek-V4.1-1017](https://huggingface.co/bakon3/DeepSeek-V4.1-Flash-1017-uncensored-rad) · [DeepSeek-V4.1-1214 IQ2_XXS + Vision + DSpark](https://huggingface.co/AustinM731/deepseek-v4.1-flash-1214-iq2xxs-vision-dspark) · [ERNIE-5.5 native + DSpark](https://huggingface.co/gostar77/ERNIE-5.5-Flash-Preview-radiance) · [ERNIE-5.5 IQ8R + DSpark](https://huggingface.co/gostar77/ernie-5.5-flash-iq8r-dspark-radiance) · `rad-convert` |
| **OpenAI GPT-OSS** | GPT-OSS 120B MoE (128E top-4), GPT-OSS 20B MoE (32E top-4), Harmony reasoning & tool calls | [120B IQ4R-V4](https://huggingface.co/AustinM731/gpt-oss-120b-iq4r-v4) · [20B IQ4R-V4](https://huggingface.co/AustinM731/gpt-oss-20b-iq4r-v4) · `tools/gptoss_prep.py` + `rad-convert` |
| **Nemotron / Ling / Inkling / Flint** | Nemotron-3.5-Bolt 74B-A9B & E4B, Ling-3.0-tiny, Inkling 2 Mini (vision, DFlash2), Recursive Flint | [Inkling 2 Mini IQR-V4](https://huggingface.co/StillDeadcode/inkling-2-mini-iq4r-v4) · [Bolt-E4B EXL3](https://huggingface.co/keptn/nemotron-3.5-bolt-e4b-exl3) · [Flint IQ8R](https://huggingface.co/StillDeadcode/flint-iq8r) · [Ling-3.0-tiny](https://huggingface.co/StillDeadcode/ling-3.0-tiny-iq8r) |
| **MiniCPM / Spark / Muse / LFM / Hy / Raon** | MiniCPM5-2B (DSpark), Spark X2.6 4B (DSpark), Meta Muse Glimmer 30B (vision/video, DFlash2), LFM2/LFM3, Hy-Memory-30B-A3B, Hy4-Flash (vision, DFlash2/MTP), KRAFTON Raon-1 mini 30B-A4B (DFlash2) | [MiniCPM5-2B IQ8R](https://huggingface.co/StillDeadcode/minicpm5-2b-iq8r) · [Muse Glimmer IQ8R](https://huggingface.co/StillDeadcode/muse-glimmer-30b-iq8r-dflash) · [Muse Glimmer IQ4R-V4](https://huggingface.co/gostar77/muse-glimmer-30b-iq4r-v4-radiance) · [Muse Glimmer IQ4R-S-V4](https://huggingface.co/gostar77/muse-glimmer-30b-iq4r-s-v4-radiance) · [Spark X2.6](https://huggingface.co/gostar77/spark-x2.6-4b-radiance) · [Hy-Memory](https://huggingface.co/gostar77/hy-memory-30b-a3b-radiance) · `rad-convert` |
| **OCR & Decision** | Unlimited-OCR, Cloudflare Clef (27B / Flash), Convai Laya, akivet Mica, Liquid AI D1, Qwen3.5 readout models (GLiDE, Meteor, Adjudex, pplx-decider), hindsight-ai hs-decide-1-flash | [Unlimited-OCR](https://huggingface.co/Aijuus/unlimited-ocr-bf16) · Clef (w8a8) · Laya (bf16) · Mica (w8a8) · D1 (w8a8) · hs-decide-1-flash (bf16, `--set decision.type=hsdecide`) · `rad-convert` |

### Image, Video, Audio & 3D Generation

| Modality | Models | Pre-built Containers / Conversion |
|---|---|---|
| **Image** (`/v1/images/*`) | Qwen-Image 2.1 / Turbo, Qwen-Image-Edit-2511, MOSS-Image, Krea 2 Raw / Turbo, FLUX.3 [klein], FLUX.2 [klein], MiniMax-H3-Image, SDXL & finetunes, Anima, Z-Image / Turbo | [Qwen-Image 2.1](https://huggingface.co/StillDeadcode/radiance-qwen-image-2.1-iq8r) · [Turbo](https://huggingface.co/StillDeadcode/radiance-qwen-image-2.1-turbo-iq8r) · [Krea 2 Turbo](https://huggingface.co/StillDeadcode/krea-2-turbo-radiance-iq8r) · [FLUX.3](https://huggingface.co/StillDeadcode/radiance-flux-3-klein-iq8r) · `data/recipes/minimax-h3-image-i8.recipe` |
| **Image Upscalers** (`/v1/images/edits`) | ESRGAN, RealPLKSR, DAT, Kandinsky ImageSR 2.0, SeedVR2 3B (clips too, through `/v1/videos`) | `rad-convert` (`data/recipes/*{esrgan,realplksr,dat,kandinsky-imagesr,seedvr2}*.recipe`) |
| **Video** (`/v1/videos`) | MiniMax-H3 / FastH3 (stereo audio), LTX-2.5 (stereo audio), Wan 2.2 TI2V-5B, FlashVSR+ (upscaling) | [MiniMax-H3](https://huggingface.co/StillDeadcode/minimax-h3-i8) · [FastH3](https://huggingface.co/StillDeadcode/fasth3-8-step-v2-i8) · [LTX-2.5 Distilled](https://huggingface.co/StillDeadcode/radiance-ltx-2.5-distilled-iq8r) |
| **Speech & Music** (`/v1/audio/speech`) | Breeze-TTS-2 (streaming + WS), Fish Audio drama-3, Ming-3.0-TTS 0.5B (streaming, voice design, zero-shot cloning), MiniMax-Music3 (44.1 kHz stereo) | [Breeze-TTS-2](https://huggingface.co/StillDeadcode/radiance-breeze-tts2-bf16) · [Music3](https://huggingface.co/StillDeadcode/minimax-music3-bf16) · [Ming-3.0-TTS 0.5B](https://huggingface.co/gostar77/ming-3.0-tts-0.5b-bf16-radiance) · `data/recipes/drama3-i8.recipe` · `data/recipes/ming3-tts-bf16.recipe` |
| **3D Shape** (`/generate`) | Hunyuan3D-2 | `rad-convert` |

### Embeddings, Rerankers & Speech Recognition

| Task | Models | Source |
|---|---|---|
| **Embeddings** (`/v1/embeddings`) | EmbeddingGemma 2 (text/image/video/audio), Qwen3-Embedding (0.6B/4B/8B), Nemotron-3.5-Embed (1B/8B), nomic-embed-text-v2-moe, ModernBERT | Serve HF checkpoints directly or `rad-convert` |
| **Rerankers** (`/v1/rerank`) | Qwen3-Reranker (0.6B/4B/8B), Nemotron-3.5-Rerank 8B, ModernBERT cross-encoders | Serve HF checkpoints directly; a ModernBERT classifier is declared one with `rad-convert --set retrieval.type=rerank` |
| **ASR** (`/v1/audio/transcriptions`, `/v1/realtime`) | Qwen3-ASR 1.7B (30 languages, live WebSocket) | [Qwen/Qwen3-ASR-1.7B-hf](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) |
| **Forced alignment** (`/v1/audio/align`, `timestamp_granularities` on speech) | Qwen3-ForcedAligner 0.6B (word times, 11 languages) | [Qwen/Qwen3-ForcedAligner-0.6B-hf](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B-hf) |

> **Format note:** Legacy block-FP8, MXFP4 trunk, M2XFP4 and ParoQuant containers from 1.x are refused at startup; use BF16, IQ8R, IQR-V4, EXL3-V3 or GGUF containers instead.

---

## Convert a Checkpoint

`rad-convert` packs a Hugging Face or GGUF checkpoint into a `.rad` container using recipes from `data/recipes/` (use `scripts/hfget.sh <org/repo> <dir>` to download):

```sh
# Pack as-is (BF16)
build/bin/rad-convert /srv/models/hf/XHToken-Spark-X2.6-4B -o spark-x2.6-4b-bf16.rad --max-ctx 4096

# Quantise with a recipe and bundle a drafter
build/bin/rad-convert /srv/models/hf/google/gemma-4-31B-it -o gemma4-31b-q8-df.rad \
  --recipe data/recipes/gemma4-31b-dense-bf16-q8-df.recipe \
  --set quantization_config.quant_method=compressed-tensors \
  --draft-model /srv/models/hf/z-lab/gemma-4-31B-it-DFlash

# Inside Docker (recipes live in /opt/radiance/share/radiance/recipes/)
docker run --rm -v /srv/models:/models --entrypoint rad-convert stilldeadcode/radiance ...
```

See [`docs/TOOLS.md`](docs/TOOLS.md) for all `rad-convert`, `rad-sidecar`, `rad-info`, `rad-kbench` and `rad-tune` options.

---

## Test

```sh
ctest --preset fast   # inner loop (<15 s); build.sh runs this
ctest --preset host   # all CPU/host tests (~5 min)
ctest --preset gpu    # GPU tests (require exclusive access to cards)
ctest --preset full   # host + gpu + out-of-tree plugin rebuild (oot)
```

---

## Documentation

| Document | Contents |
|---|---|
| [`docs/GUIDE.md`](docs/GUIDE.md) | Configuration keys, memory/TP/context/speculation tuning, HTTP & WS API reference, operations |
| [`docs/MULTIMODEL.md`](docs/MULTIMODEL.md) | Multi-model fleet serving, parking/eviction, pools, hot reload |
| [`docs/DOCKER.md`](docs/DOCKER.md) | Docker image, compose files, `docker run` flags, custom builds |
| [`docs/PREPARING_YOUR_RIG.md`](docs/PREPARING_YOUR_RIG.md) | Bare-metal setup guide for a multi-GPU AMD Linux host |
| [`docs/TOOLS.md`](docs/TOOLS.md) | CLI tools (`rad-convert`, `rad-info`, `rad-kbench`, `rad-tune`, `rad-sidecar`, `rad-yaml`, etc.) and recipe syntax |
| [`docs/ARCHITECTURES.md`](docs/ARCHITECTURES.md) | Supported model plugins, geometry and per-family notes |
| [`docs/PLUGIN.md`](docs/PLUGIN.md) | Writing kernel, architecture and quantiser `.so` plugins (ABI 51) |
| [`docs/IMPLEMENTATION.md`](docs/IMPLEMENTATION.md) | Contributor guide, layout and build conventions |
| [`docs/OPS.md`](docs/OPS.md) | Machine-checked op schema contract between arch plugins and kernel libraries |
| [`docs/KERNELS.md`](docs/KERNELS.md) | Kernel libraries and running `rad-kbench` verification/benchmarks |
| [`docs/DIAGNOSE.md`](docs/DIAGNOSE.md) | Built-in `diagnose` self-measurement and `--autodiagnose` verification modes |
| [`docs/DISAGG.md`](docs/DISAGG.md), [`docs/CPU-TAIL.md`](docs/CPU-TAIL.md) | Disaggregated prefill/decode pools and CPU-tail expert execution |
| [`docs/QWEN4-35B.md`](docs/QWEN4-35B.md) | Qwen4-35B-A3B conversion, calibration, DFlash2 and serving guide |
| [`docs/IQR.md`](docs/IQR.md), [`docs/MOE-W4.md`](docs/MOE-W4.md) | Low-bit quantisation formats (IQR-V1..V4, W4/W5/W6 MoE experts) |
| [`docs/KV-STREAMING.md`](docs/KV-STREAMING.md), [`docs/QSA.md`](docs/QSA.md), [`docs/YARN.md`](docs/YARN.md) | Long-context subsystems (host-streamed KV, QSA, YaRN) |
| [`docs/TP3.md`](docs/TP3.md), [`docs/LORA-ROTATED.md`](docs/LORA-ROTATED.md) | Arbitrary-world-size tensor parallelism (TP3/TP4) and rotated-trunk LoRA |
| [`spec.md`](spec.md) | Engine architecture specification |

---

## License

[Apache-2.0](LICENSE), copyright Deadcode and the radiance contributors. Keep [`NOTICE`](NOTICE) with any copy or derivative. Model weights retain their respective upstream licenses. The Docker image includes third-party libraries under their own licenses (listed in `/usr/share/doc/THIRD-PARTY` inside the image).
