/* deepseek41 -- DeepSeek-V4.1 (GGUF `general.architecture: deepseek41`, the layout llama.cpp's
 * converter writes): `hc` hyper-connection residual streams over latent attention layers that
 * attend a sliding window of raw keys plus, past the first layers, a two-level sparse top-k of
 * compressed keys; sqrt(softplus)-routed MoE with one shared expert; Engram n-gram lookups written
 * into the streams at a few layers. Every dimension comes from the checkpoint's metadata, so the
 * same graph serves the released model and any reduced one.
 *
 * The numerics follow the official inference/model.py (DeepSeek's release): the window keys, the
 * compressed keys and the index keys are quantised and dequantised exactly where the reference
 * does it (quant_roundtrip), so the bf16 caches hold the reference's values.
 *
 * Per layer, in issue order:
 *   engram (at ple layers)   token_map -> ngram_ids -> embed_lookup -> cast to the card -> gemm ->
 *                            stream_gate_add (every layer's ngram_ids issued before the first
 *                            block, see step())
 *   attention connection     mhc_mix (this layer's gates) ; mhc_collapse (the previous gates)
 *   attention                q path, window key into the window cache, the compressor at a
 *                            kv-source layer (qsa_work / softmax_pool, or one entry a token at
 *                            ratio 1), the indexer at an index-source layer, attn_sparse_sink,
 *                            the inverse rotation, the grouped output projection ; mhc_post
 *   ffn connection           mhc_mix ; mhc_collapse ; MoeQ (norm, router, experts) ; mhc_post
 * then mhc_collapse with the last gates, the final norm and the head.
 *
 * The checkpoint's DSpark drafter (mtp.0 .. mtp.{n-1}, when the container carries its stages as
 * blk.{n_layer}.. with `nextn_predict_layers`) runs on the block-drafter protocol: see struct Dsp.
 * Retired dense formats are refused by name, the drafter's
 * included; `num-speculative-tokens: 0` serves the model without the drafter. */
#include <arch/rad_block_moe_q.h>
#include "rad_deepseek41_chat.h"
#include <arch/rad_expert_split.h>
#include <rad_kv_fp8.h>
#include <rad_spechub.h>

#include "ds41_walk_geom.h"
#include "ds41_vision.h"
#include <arch/rad_block_vit.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace deepseek41 {
using namespace rad::arch;

/* RAD_ARCH_TRY that names the call that failed: a refused declaration otherwise surfaces only as
 * the plugin's return code. */
#define DS_TRY(e)                                                                                \
    do {                                                                                         \
        const int rc_ = (e);                                                                     \
        if (rc_ < 0) {                                                                           \
            fprintf(stderr, "radiance: deepseek41: %s refused (%d)\n", #e, rc_);                  \
            return rc_;                                                                          \
        }                                                                                        \
    } while (0)

/* ------------------------------------------------------------------ the configuration */
struct Cfg {
    int64_t n_layer = 0, n_embd = 0, n_head = 0, head_dim = 0, rope = 0, q_lora = 0;
    int64_t o_groups = 0, o_rank = 0, window = 0;
    int64_t n_expert = 0, top_k = 0, n_ff = 0, n_shared = 0;
    double  route_scale = 1.0, swiglu_limit = 0.0;
    int     norm_topk = 1;
    int64_t ih = 0, idim = 0, itopk = 0, cand = -1, cand_blocks = 0, cand_block = 0;
    int64_t hc = 0, hc_iters = 0;
    double  hc_eps = 0, eps = 0;
    double  theta = 0, comp_theta = 0, yarn_factor = 0, yarn_low = 0, yarn_high = 0;
    std::vector<int64_t> ratio, kv_src, idx_src, ple;
    int64_t ngram = 0, ple_heads = 0, ple_dim = 0, ple_rows = 0, pad = 0;
    int64_t n_vocab = 0;
    /* derived, per layer */
    std::vector<int> src_of, idx_of;
    bool is_src(int l) const { for (int64_t s : kv_src) if (s == l) return true; return false; }
    bool is_idx(int l) const { for (int64_t s : idx_src) if (s == l) return true; return false; }
    int  ple_index(int l) const {
        for (size_t i = 0; i < ple.size(); ++i) if (ple[i] == l) return (int)i;
        return -1;
    }
};

/* ------------------------------------------------------------------ compact prefill */
/* The rows [r0, r0 + rn) of a prefill chunk that the layers above the cut must run. rn == n_tok is
 * the whole chunk (the stock pass) and rn == 0 the whole-chunk skip (ced_skip_after_layer). */
struct CedWindow {
    int64_t r0 = 0, rn = 0;
};
static bool ced_compact_enabled();
static int64_t ced_compact_margin(const Cfg& c, int after);
static CedWindow ced_compact_range(const Cfg& c, const RadBatch* batch);

static std::string key(const char* k) { return std::string("deepseek41.") + k; }
/* DeepSeek's release states the same values in its config.json (text_config's keys, which the
 * core also reads bare). Each deepseek41.* key read here and the release's name for it; a key the
 * release does not state (the Engram's bucket sizes, derived from its primes) has none. */
static const char* release_key(const char* k) {
    static const struct { const char* gguf; const char* hf; } t[] = {
        { "rope.dimension_count", "qk_rope_head_dim" },
        { "attention.q_lora_rank", "q_lora_rank" },
        { "attention.output_group_count", "o_groups" },
        { "attention.output_lora_rank", "o_lora_rank" },
        { "attention.sliding_window", "sliding_window" },
        { "expert_feed_forward_length", "moe_intermediate_size" },
        { "expert_weights_scale", "routed_scaling_factor" },
        { "expert_weights_norm", "norm_topk_prob" },
        { "swiglu_clamp_exp", "swiglu_limit" },
        { "attention.indexer.head_count", "index_n_heads" },
        { "attention.indexer.key_length", "index_head_dim" },
        { "attention.indexer.top_k", "index_topk" },
        { "attention.indexer.candidate_source_layer", "candidate_source_layer_id" },
        { "attention.indexer.candidate_top_k_blocks", "candidate_topk_blocks" },
        { "attention.indexer.candidate_block_size", "candidate_block_size" },
        { "hyper_connection.count", "hc_mult" },
        { "hyper_connection.sinkhorn_iterations", "hc_sinkhorn_iters" },
        { "hyper_connection.epsilon", "hc_eps" },
        { "attention.compress_rope_freq_base", "compress_rope_theta" },
        { "attention.compress_ratios", "compress_ratios" },
        { "attention.kv_source_layers", "kv_source_layer_ids" },
        { "attention.indexer.source_layers", "index_source_layer_ids" },
        { "ple.layers", "engram_layer_ids" },
        { "ple.ngram_size", "engram_max_ngram_size" },
        { "ple.heads_per_ngram", "engram_n_heads" },
        { "embedding_length_per_layer_input", "engram_head_dim" },
        { "engram.pad_token_id", "engram_pad_token_id" },
        { "nextn_predict_layers", "num_nextn_predict_layers" },
        { "dspark.block_size", "dspark_block_size" },
        { "dspark.noise_token_id", "dspark_noise_token_id" },
        { "dspark.target_layers", "dspark_target_layer_ids" },
        { "dspark.markov_rank", "dspark_markov_rank" },
        { "dspark.expert_count", "dspark_n_routed_experts" },
        { "dspark.expert_used_count", "dspark_num_experts_per_tok" } };
    for (const auto& e : t)
        if (std::strcmp(e.gguf, k) == 0) return e.hf;
    return nullptr;
}
/* deepseek41.<k>, else the release's spelling of it, else the bare key; null when none is there.
 *
 * The bare key matters for a merged container: its free-form metadata is handed over unprefixed, so a
 * checkpoint that does carry the drafter answered nothing to the two lookups above and the arch dropped
 * it silently (`dspark.block_size` read as 0 means "no drafter"). */
static const char* gs(const RadModelMeta* m, const char* k) {
    const char* s = rad_meta_gets(m, key(k).c_str(), nullptr);
    if (!s)
        if (const char* r = release_key(k)) s = rad_meta_gets(m, r, nullptr);
    if (!s) s = rad_meta_gets(m, k, nullptr);
    return s;
}
static int64_t gi(const RadModelMeta* m, const char* k, int64_t d) {
    const char* s = gs(m, k);
    return s && *s ? std::strtoll(s, nullptr, 10) : d;
}
static double gf(const RadModelMeta* m, const char* k, double d) {
    const char* s = gs(m, k);
    return s && *s ? std::strtod(s, nullptr) : d;
}
/* Whether the checkpoint is DeepSeek's release (config.json, inference/model.py's tensor names)
 * rather than a GGUF in llama.cpp's names: it states no deepseek41.block_count. */
static bool is_release(const RadModelMeta* m) {
    return rad_meta_gets(m, key("block_count").c_str(), nullptr) == nullptr &&
           rad_meta_gets(m, "num_hidden_layers", nullptr) != nullptr;
}
/* An integer array spelled out, comma-separated (core/format/checkpoint.cpp, meta_from_gguf) or
 * space-separated (a config.json array). */
static std::vector<int64_t> int_list(const char* s) {
    std::vector<int64_t> v;
    if (!s || !*s || *s == '[') return v;
    while (*s) {
        char* e = nullptr;
        v.push_back(std::strtoll(s, &e, 10));
        if (e == s) return {};
        s = *e == ',' ? e + 1 : e;
    }
    return v;
}
static std::vector<int64_t> gl(const RadModelMeta* m, const char* k) { return int_list(gs(m, k)); }

static int read_cfg(Cfg& c, const RadModelMeta* m) {
    c.n_layer = m->n_layers;
    c.n_embd = m->n_embd;
    c.n_head = m->n_head;
    c.head_dim = m->head_dim;
    c.n_vocab = m->n_vocab;
    c.rope = gi(m, "rope.dimension_count", 0);
    c.q_lora = gi(m, "attention.q_lora_rank", 0);
    c.o_groups = gi(m, "attention.output_group_count", 0);
    c.o_rank = gi(m, "attention.output_lora_rank", 0);
    c.window = gi(m, "attention.sliding_window", 0);
    c.n_expert = m->n_expert;
    c.top_k = m->n_expert_used;
    c.n_ff = gi(m, "expert_feed_forward_length", 0);
    c.n_shared = m->n_expert_shared;
    c.route_scale = gf(m, "expert_weights_scale", 1.0);
    c.norm_topk = (int)gi(m, "expert_weights_norm", 1);
    {
        /* One clamp for every layer and arm; a per-layer schedule is refused. */
        const std::vector<int64_t> dummy;
        const char* s = gs(m, "swiglu_clamp_exp");
        c.swiglu_limit = s && *s && *s != '[' ? std::atof(s) : 10.0;
    }
    c.ih = gi(m, "attention.indexer.head_count", 0);
    c.idim = gi(m, "attention.indexer.key_length", 0);
    c.itopk = gi(m, "attention.indexer.top_k", 0);
    c.cand = gi(m, "attention.indexer.candidate_source_layer", -1);
    c.cand_blocks = gi(m, "attention.indexer.candidate_top_k_blocks", 0);
    c.cand_block = gi(m, "attention.indexer.candidate_block_size", 0);
    c.hc = gi(m, "hyper_connection.count", 0);
    c.hc_iters = gi(m, "hyper_connection.sinkhorn_iterations", 0);
    c.hc_eps = gf(m, "hyper_connection.epsilon", 0.0);
    c.eps = m->rms_eps;
    c.theta = m->rope_theta;
    c.comp_theta = gf(m, "attention.compress_rope_freq_base", 0.0);
    c.ratio = gl(m, "attention.compress_ratios");
    c.kv_src = gl(m, "attention.kv_source_layers");
    c.idx_src = gl(m, "attention.indexer.source_layers");
    c.ple = gl(m, "ple.layers");
    c.ngram = gi(m, "ple.ngram_size", 0);
    c.ple_heads = (c.ngram - 1) * gi(m, "ple.heads_per_ngram", 0);
    c.ple_dim = gi(m, "embedding_length_per_layer_input", 0);
    c.pad = gi(m, "engram.pad_token_id", -1);
    for (int64_t v : gl(m, "ple.head_vocab_sizes")) c.ple_rows += v;
    /* The release states each Engram table's rows; their sum is the joined table's. */
    if (!c.ple_rows)
        for (int64_t v : int_list(rad_meta_gets(m, "engram_num_embeddings", nullptr))) c.ple_rows += v;
    /* The compressed layers' rotary: YaRN with the bounds the reference derives from the
     * training length (model.py, precompute_freqs_cis). */
    c.yarn_factor = rad_meta_getf(m, "rope_scaling.factor", 0.0);
    const double orig = rad_meta_getf(m, "rope_scaling.original_max_position_embeddings", 0.0);
    const double bf = rad_meta_getf(m, "rope_scaling.beta_fast", 32.0);
    const double bs = rad_meta_getf(m, "rope_scaling.beta_slow", 1.0);
    if (c.yarn_factor > 1.0 && orig > 0 && c.comp_theta > 0 && c.rope > 0) {
        auto corr = [&](double r) {
            return (double)c.rope * std::log(orig / (r * 2.0 * M_PI)) / (2.0 * std::log(c.comp_theta));
        };
        c.yarn_low = std::max(std::floor(corr(bf)), 0.0);
        c.yarn_high = std::min(std::ceil(corr(bs)), (double)c.rope - 1);
    }

    const struct { const char* what; int64_t v; } need[] = {
        { "block_count", c.n_layer }, { "embedding_length", c.n_embd },
        { "attention.head_count", c.n_head }, { "attention.key_length", c.head_dim },
        { "rope.dimension_count", c.rope }, { "attention.q_lora_rank", c.q_lora },
        { "attention.output_group_count", c.o_groups }, { "attention.output_lora_rank", c.o_rank },
        { "attention.sliding_window", c.window }, { "expert_count", c.n_expert },
        { "expert_used_count", c.top_k }, { "expert_feed_forward_length", c.n_ff },
        { "hyper_connection.count", c.hc }, { "hyper_connection.sinkhorn_iterations", c.hc_iters },
        { "attention.indexer.head_count", c.ih }, { "attention.indexer.key_length", c.idim },
        { "attention.indexer.top_k", c.itopk } };
    for (const auto& n : need)
        if (n.v <= 0) {
            fprintf(stderr, "radiance: deepseek41: the checkpoint has no deepseek41.%s\n", n.what);
            return RAD_E_UNSUPPORTED;
        }
    /* The kv and index sources may be absent where no layer compresses (a model cut to its first
     * layers); a compressing layer without one is refused below. */
    if ((int64_t)c.ratio.size() < c.n_layer) {
        fprintf(stderr, "radiance: deepseek41: compress_ratios has %zu values for %lld layers\n",
                c.ratio.size(), (long long)c.n_layer);
        return RAD_E_UNSUPPORTED;
    }
    if (c.n_shared != 1 || c.head_dim % 2 || c.rope > c.head_dim || c.rope > c.idim ||
        (c.n_head * c.head_dim) % c.o_groups || c.n_expert % 2 || c.hc > 8) {
        fprintf(stderr, "radiance: deepseek41: unsupported geometry (shared experts %lld, head_dim "
                        "%lld, rope %lld, groups %lld, experts %lld, hc %lld)\n",
                (long long)c.n_shared, (long long)c.head_dim, (long long)c.rope,
                (long long)c.o_groups, (long long)c.n_expert, (long long)c.hc);
        return RAD_E_UNSUPPORTED;
    }
    /* Each compressing layer reads the latest kv source and index source at or below it; their
     * ratios must agree. */
    c.src_of.assign((size_t)c.n_layer, -1);
    c.idx_of.assign((size_t)c.n_layer, -1);
    int s = -1, x = -1;
    for (int l = 0; l < c.n_layer; ++l) {
        if (c.is_src(l)) s = l;
        if (c.is_idx(l)) x = l;
        const int64_t r = c.ratio[(size_t)l];
        if (r <= 0) continue;
        if (s < 0 || x < 0 || c.ratio[(size_t)s] != r || c.ratio[(size_t)x] != r ||
            c.head_dim % (2 * r) || c.idim % (2 * r)) {
            fprintf(stderr, "radiance: deepseek41: layer %d (ratio %lld) has no kv or index source "
                            "of its ratio\n", l, (long long)r);
            return RAD_E_UNSUPPORTED;
        }
        c.src_of[(size_t)l] = s;
        c.idx_of[(size_t)l] = x;
    }
    if (!c.ple.empty() && (c.ngram < 2 || c.ple_heads <= 0 || c.ple_dim <= 0 || c.pad < 0 ||
                           c.ple_rows <= 0)) {
        fprintf(stderr, "radiance: deepseek41: the Engram layout is incomplete\n");
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ the model */
struct Layer {
    std::vector<int32_t> expert_order;
    int l = 0;
    int64_t r = 0;            /* compress ratio, 0 for window only */
    bool src = false, idx = false;
    /* weights */
    rad_weight hc_a_fn = 0, hc_a_scale = 0, hc_a_base = 0, hc_f_fn = 0, hc_f_scale = 0,
               hc_f_base = 0;
    rad_weight attn_norm = 0, wq_a = 0, q_norm = 0, wq_b = 0, wkv = 0, kv_norm = 0, sinks = 0,
               wo_b = 0;
    std::vector<rad_weight> wo_a;
    rad_weight comp_w = 0, comp_norm = 0, ik_w = 0, ik_norm = 0, iq_w = 0, iproj = 0;
    rad_weight e_mult = 0, e_vsz = 0, e_off = 0, e_kv = 0, e_gate = 0;
    /* ops, in issue order */
    rad_op e_ids = 0, e_emb = 0, e_copy = 0, e_gemm = 0, e_gate_op = 0, e_back = 0;
    /* Over several ranks, a one-token step's GEMM over this rank's block of the weight's rows and
     * the all_gather that lays the blocks out in ekv (Model::e_cols). */
    rad_weight e_kv_rows = 0;
    rad_op e_gemm1 = 0, e_gath = 0;
    /* This Engram layer's row ids [T, heads]: one buffer a layer, since step() writes every
     * layer's ids before the first block runs (see there). */
    rad_buf ids = 0;
    /* The prompt after this chunk, hashed by the same ngram_ids (engram_ahead_on above). */
    rad_buf ids_ahead = 0;
    /* This layer's gathered rows when the gather runs on a thread (engram_async_on): both
     * layers' gathers start at the same flush, so they cannot share m.emb. 0 = use m.emb. */
    rad_buf emb = 0;
    rad_op mix_a = 0, col_a = 0, norm_a = 0;
    rad_op q_a = 0, q_an = 0, q_b = 0, q_rope = 0, qkv_multi = 0, qkv_multi_q = 0, qb_multi = 0, qb_multi_q = 0, qb_f = 0;
    bool qkv_multi_has_c = false;
    bool reuse_qa = false, reuse_kv = false, reuse_qb = false, reuse_context = false;
    rad_op qkv_part = 0, qkv_gather = 0, qkv_q = 0, qkv_kv = 0;
    rad_op kv_g = 0, kv_n = 0, kv_rope = 0, kv_q = 0, kv_st = 0;
    rad_op c_gemm = 0, c_work = 0, c_pool = 0, c_norm = 0, c_tab = 0;
    rad_op k_gemm = 0, k_norm = 0, k_rope = 0, k_q = 0, k_st = 0;
    rad_op l_rope = 0, l_q = 0, l_st = 0, c_tail = 0;
    rad_op i_join = 0, i_pad = 0;
    rad_op i_q = 0, i_rope = 0, i_qq = 0, i_w = 0, i_score = 0, i_cand = 0, i_topk = 0;
    /* RADIANCE_DS41_INDEX_SHORT=1: ds41_index_short_sel, issued in place of the query, weights,
     * scores, candidates and selection while every reachable position fits in topk (and every
     * candidate block is kept), where the full path selects them all. 0 unset or undeclared. */
    rad_op i_short = 0;
    /* index_score over run p of a step's rows (row_part p); i_runs[0] is i_score. */
    std::vector<rad_op> i_runs;
    rad_op attn = 0, o_rope = 0, o_q = 0, o_b = 0, post_a = 0, attn_fill = 0, ar_attn = 0;
    std::vector<rad_op> o_a, o_a_copy;
    /* The fused chains (fused()), each 0 where its chain above is declared instead: kv_n + kv_rope
     * + kv_q, k_norm + k_rope + k_q, o_rope + o_q, l_rope + l_q, i_rope + i_qq, col_a + norm_a,
     * col_f + norm_f. */
    rad_op kv_f = 0, k_f = 0, o_f = 0, l_f = 0, i_f = 0, cn_a = 0, cn_f = 0;
    /* mhc_post into the next sublayer's collapse + norm (post_collapse_norm()): pcn_f = post_a +
     * col_f + norm_f, issued for post_a; pcn_a = the previous layer's post_f + this layer's col_a +
     * norm_a, issued for that post_f (so before this layer's Engram-free tap and mix_a). */
    rad_op pcn_f = 0, pcn_a = 0;
    /* The four-rank fused form of pcn_a (ar_post_collapse_norm). Zero where the world is not
     * four (or three, opted in: ar_pcn_world). Declared beside pcn_a; the step takes it only
     * while the row count is inside its cap. */
    rad_op ar_pcn_a = 0;
    /* RADIANCE_DS41_FUSE_CONN=1 (conn_hq): cn_a, pcn_a and ar_pcn_a's had_quant_act_i8g forms,
     * which also write the int8 pair qkv_multi reads. 0 unset, unserved, or without qkv_multi;
     * a step takes them only at conn_rows or fewer. */
    rad_op cn_aq = 0, pcn_aq = 0, ar_pcn_aq = 0;
    int64_t conn_rows = 0;
    /* The same form for pcn_f at three ranks, opted in: the attention's all-reduce with it. */
    rad_op ar_pcn_f = 0;
    rad_weight ffn_norm = 0;
    rad_op mix_f = 0, col_f = 0, norm_f = 0, quant_f = 0, post_f = 0;
    MoeQ moe{};
    /* A DSpark target layer: the hc mean of its input streams (after its Engram) into column slice
     * `tap_col` of the drafter's source rows. */
    rad_op tap = 0;
    int tap_col = -1;
    /* A DSpark stage's context pass: its window key from the projected trunk rows. */
    rad_op d_kv = 0, d_kv_f = 0, d_kvn = 0, d_kvrope = 0, d_kvq = 0, d_kvst = 0;
    /* Weight prefetches into L3 cache behind TP all-reduces (decl_prefetch / prefetch_beside). */
    rad_op pf_f = 0, pf_a = 0;
    rad_weight pf_f_w = 0, pf_a_w = 0;
};

/* The DSpark block drafter (the checkpoint's mtp.0 .. mtp.{n-1}; official inference/model.py DSparkBlock,
 * forward_spec), on the engine's block-drafter protocol (docs/PLUGIN.md, RAD_DRAFT_BLOCK):
 *
 *   trunk step    each target layer's input streams (after its Engram) collapse to their hc mean
 *                 (mhc_contract) into one column slice of `src` [T, n_taps * D]: model.py's main_hiddens.
 *   context pass  one row per trunk row: main_x = main_norm(main_proj(src)); per stage the window key
 *                 kv_norm(wkv(main_x)), rotated at the row's position, fp8 round trip, into the stage's
 *                 layer of the drafter's window cache. The stages' blocks never run over the context
 *                 (DSparkBlock.forward at start_pos 0 only seeds the cache, and each decode step writes the
 *                 committed token's key from its main_x).
 *   query pass    `block` rows a sequence, [anchor, noise x (block - 1)] at the anchor's position on: the
 *                 trunk's embedding into hc copies, identity pre gates, then each stage a full V4 block
 *                 (hc mix, window-only latent attention, MoE) whose attention reads the last `window`
 *                 context keys before the anchor plus all `block` keys of its own rows, non-causal
 *                 (get_dspark_topk_idxs): attn_sparse_sink over the drafter's cache with window
 *                 `window + block` and every row placed at its block's last position (iota + add over
 *                 the positions), while rope uses each row's own. The head: hc collapse with the last
 *                 stage's ffn gates, the stage's norm, the trunk's lm_head; the Markov bias
 *                 W2 . W1[prev] walked greedily over the head's top `cand` (dflash_select, as
 *                 arch/common/rad_block_ernie_dspark.h) into the proposal buffer. Every row predicts the token
 *                 after it (forward_head: logits[i] + bias(output_ids[i]) -> output_ids[i + 1]), so the
 *                 block is the depth.
 *   not applied   the confidence head (adaptive block length; it changes no proposal), and, by default,
 *                 the bias from outside the head's top `cand` (the walk's only approximation, acceptance
 *                 only); dspark-walk walks the whole vocabulary instead (below). */
struct Dsp {
    rad_buf oa_group = 0, head_bf16 = 0;
    rad_op head_cast = 0;
    bool on = false;
    int base = 0, n_stage = 0;            /* stages at absolute layers base .. base + n_stage - 1 */
    int64_t block = 0, noise = -1, rank = 0, n_expert = 0, top_k = 0, cand = 0, Q = 0;
    int64_t ne_rank = 0, ne_base = 0;     /* this rank's routed experts [ne_base, ne_base + ne_rank) */
    std::vector<int64_t> taps;            /* target layers, ascending (main_hiddens' order) */
    rad_kvgroup kv = 0;
    int64_t kv_bs = 0;
    /* the trunk's taps and the context pass, max_tok rows */
    rad_buf src = 0, c = 0, cn = 0, ckv = 0, ckvn = 0;
    /* the query pass, Q rows */
    rad_buf x = 0, xn = 0, h0 = 0, h1 = 0, pre_a = 0, pre_f = 0, post = 0, comb = 0;
    rad_buf qr = 0, qrn = 0, q = 0, kv_ = 0, kvn = 0, o = 0, oa = 0, attn_out = 0, poff = 0, apos = 0;
    rad_buf fin = 0, rows = 0, logits = 0, cand_ = 0, unary = 0, pairs = 0, gath = 0, tokens = 0;
    ActQ act{};
    MoeQ::Wire mw{};
    MoeQ::Config moe_cfg0{};
    rad_weight fc = 0, main_norm = 0, norm = 0, mk1 = 0, mk2 = 0;
    rad_op c_tab = 0, c_fc = 0, c_norm = 0, sizing = 0;
    rad_op embed = 0, embed_ar = 0, expand = 0, pre0 = 0, pre1 = 0, shared_one = 0, q_tab = 0, poff_op = 0, apos_op = 0;
    rad_op contract = 0, fnorm = 0, cn_fin = 0, pcn_fin = 0, ar_pcn_fin = 0, gather = 0, head = 0, topk = 0, pgather = 0, merge = 0, select = 0;
    /* The coupled block walk uses the engine's existing per-sequence draw and per-round
     * verification state. A greedy request keeps the tokens written by select. */
    rad_buf draws = 0, state = 0;
    rad_op propose = 0;
    double q_temp = 0.6;
    bool fuse_post = false;
    /* The full-vocabulary walk (dspark-walk; dsp_walk_form). world > 1: a
     * dspark_walk_step a step (wstep[0 .. block - 1], at `wform`) + the last merge (wstep[block]); the
     * keys a step [block * wseqs, 4] f32 (a u64 in a 16-byte slot, ds41_walk_geom.h) zeroed by wfill and
     * gathered by wag into wgath [block * wseqs, world * 4]. world 1: dflash_markov_greedy_f32 (wmarkov)
     * with its tile scratch. All zero: the walk over the head's top `cand`. */
    int64_t wseqs = 0;
    int wform = 0;
    rad_buf wkeys = 0, wgath = 0, wts = 0, wtt = 0;
    rad_op wfill = 0, wag = 0, wmarkov = 0;
    std::vector<rad_op> wstep;
    std::vector<Layer> st;
    /* Last trunk step's tap slice [last_tap_r0, last_tap_r0 + last_tap_rn) out of last_tap_T. */
    int64_t last_tap_r0 = 0, last_tap_rn = 0, last_tap_T = 0;
};

/* A dense linear's quantiser and the code and scale planes consumed by its GEMM. */
struct IqrQOp {
    rad_op op = 0;
    rad_buf codes = 0, scales = 0;
    bool rotated = false;
};

/* The step's trims (Model::trim), none of which changes a byte of the output: the shared arm's first
 * stage goes under the router's projection (MoeQ::sh_router_rows), each layer's router writes its
 * own row of the routing table, and the shared arm's ones plane is filled once a step instead of once
 * a layer. Declare applies step_trims (RADIANCE_DS41_STEP_TRIM overrides); a test sets 0 for the
 * untrimmed program. pearce: kTrimShRouter is ours (2.10 dropped it); default is all three bits. */
enum { kTrimShRouter = 1, kTrimRouteTable = 2, kTrimOnes = 4 };
static int step_trims = kTrimShRouter | kTrimRouteTable | kTrimOnes;

struct Model {
    bool ar_pcn6 = false;
    bool custom_split = false;
    std::vector<int32_t> trunk_order;
    Names nm{};
    Geom g{};
    Cfg c{};
    std::vector<Layer> layers;
    int64_t work = 0, cmax = 0;
    /* --calib-layers, hi exclusive. Both 0: the tap is off. */
    int calib_lo = 0, calib_hi = 0;
    /* The indexer scores a step's rows in runs of at most `irows` rows into one [irows, cmax] score
     * plane (index_runs()), at most `iparts` runs a step; `kwords` is index_candidates' keep, a bit
     * a block of the candidate layer's width, i32 words a row (0: the model has no candidates). */
    int64_t irows = 0, iparts = 0, kwords = 0;
    /* The attention world (geometry()): attention ranks [0, aw), this rank's index `ar` in it and
     * its `gr` output groups; `zero` for an attention-zero rank. */
    int aw = 1, ar = 0;
    int64_t gr = 0;
    bool zero = false;
    /* This rank's columns [sh_lo, sh_hi) of the shared expert when its width does not split
     * evenly into whole blocks (shared_slice); 0, 0 is the even split. */
    int64_t sh_lo = 0, sh_hi = 0;
    /* This rank's routed experts [ne_base, ne_base + ne_rank) of the model's numbering (rad_expert_split). */
    int64_t ne_rank = 0, ne_base = 0;
    /* buffers */
    rad_buf h0 = 0, h1 = 0, xcol = 0, xn = 0, pre_a = 0, pre_f = 0, post = 0, comb = 0;
    rad_buf qr = 0, qrn = 0, q = 0, kv = 0, kvn = 0, o = 0, oa = 0, attn_out = 0;
    rad_buf qkv_slice = 0, qkv_all = 0;
    rad_buf kvs = 0, stage = 0, page = 0, bpos = 0, nc = 0, pooled = 0, lat = 0, latn = 0,
            ik = 0, ikn = 0;
    rad_buf sel_part = 0;
    rad_buf iq = 0, iw = 0, score = 0, keep = 0, sel = 0, cs_a = 0, cs_b = 0;
    rad_buf ctok = 0, emb = 0, embd = 0, ekv = 0, ekv_part = 0;
    rad_buf final_hidden = 0, logit_input = 0, logits = 0;
    /* The row pitch every activation buffer was declared with, by handle: compact prefill slices
     * rows off these with brow_slice/bcol_at, whose offset is in elements (buffers() records it). */
    std::vector<int64_t> rp;
    int64_t rp_at(rad_buf h) const { return (size_t)h < rp.size() ? rp[(size_t)h] : 0; }
    /* An IQ8R head (headq_declare): its own wide-group int8 pair, a bf16 GEMM output and the f32 cast. */
    bool head_iq8r = false;
    rad_buf head_q8 = 0, head_s8 = 0;
    ActQ act{};
    MoeQ::Wire mw{};
    MoeQ::Config moe_cfg0{};
    std::vector<std::vector<int32_t>> ep_order;
    /* KV groups */
    rad_kvgroup win = 0, tok = 0;
    std::map<int64_t, rad_kvgroup> comp, index, tail;
    /* --kv-cache-dtype fp8: the compressed latent and index-key entries as block-scaled E4M3
     * (rad_kv_fp8.h; kv_fmt()), the very values the bf16 cache holds. 0 keeps them bf16. */
    int lat_kvf = 0, idx_kvf = 0;
    bool packed_window = false;
    const char* window_type() const { return packed_window ? "e4m3_ue8m0_32" : "bf16"; }
    /* The GGUF type of each linear weight the model ships in llama.cpp's blocks (lw()). */
    std::map<rad_weight, const char*> wty;
    /* IQR dense weights: lw()'s code view is `w`, its scale view `wsc`; `wdt` is the GEMM's dtype
     * (`i8a8h`, or an asymmetric rotated form) and `wrb` a trellis's rows per int8 scale. */
    std::map<rad_weight, rad_weight>   wsc;
    std::map<rad_weight, const char*>  wdt;
    std::map<rad_weight, int64_t>      wrb, wgroup;
    std::map<std::pair<int64_t, int64_t>, std::pair<rad_buf, rad_buf>> dense_pairs;
    /* The vision tower (config's vision_config): its encoder pass writes `vis.out` rows, which the
     * processor stages into the image-span token rows. Declared at TP1, replicated, like every
     * 0.9 GiB tower. */
    Ds41Vision vis;
    /* The quantiser each dense GEMM waits for (linear()). */
    std::map<rad_op, IqrQOp>           qops;
    bool fuse_qb = false, dedup_q = true;
    rad_buf iqr_q8 = 0, iqr_s8 = 0;   /* [max_tok, widest K] i8; [max_tok, widest K / 128] f32 */
    rad_buf qm_q8_d = 0, qm_s8_d = 0, qm_q8_ql = 0, qm_s8_ql = 0;
    int64_t win_bs = 0;
    /* model-wide weights and ops */
    rad_weight token = 0, head = 0, final_gain = 0, tmap = 0, ple_table = 0;
    /* The Engram table stored as affine planes (a GGUF's IQ4_NL, the 1214 release's E4M3): views
     * gathered in place by embed_lookup_planes, `ple_group` values a scale; 0 for a plain bf16
     * table. */
    rad_weight ple_codes = 0, ple_scale = 0, ple_tab = 0;
    int64_t ple_group = 0;
    rad_op embed = 0, expand = 0, pre0 = 0, pre1 = 0, rope_a = 0, rope_b_step = 0, tok_map = 0;
    /* The encoder rows overwrite the token lookup before its reduction (MediaRows). */
    MediaRows mrows{};
    rad_op contract = 0, fnorm = 0, gather = 0, head_op = 0, embed_ar = 0;
    rad_buf oa_group = 0, head_bf16 = 0;
    rad_op head_cast = 0;
    rad_op cn_fin = 0;   /* contract + fnorm fused (fused()), or 0 */
    rad_op pcn_fin = 0;  /* the last post_f + contract + fnorm fused, or 0 */
    rad_op ar_pcn_fin = 0; /* four-rank all-reduce + last post_f + contract + fnorm fused, or 0 */
    Dsp dsp{};
    /* The checkpoint is DeepSeek's release (is_release): the name map reads its tensors by
     * inference/model.py's names (ckpt_name), `n_stage` DSpark stages (mtp.*) after the trunk. */
    bool release = false;
    /* Images are served (the engine found the tower's weights, mm-max-patches > 0), so the routers
     * need the image-span corrections (bias_vl / exp_probs_b_vl). A container converted without
     * the tower keeps vision_config in its metadata but carries neither, and serves text. */
    bool vl = false;
    int n_stage = 0;
    /* Over several ranks a one-token step row-shards each Engram projection (buffers()): a rank
     * computes its block of the (hc + 1) * D output columns, e_n of them, from its own block of the
     * weight's rows into ekv_part, and a row-interleaved all_gather lays the blocks out as ekv's
     * row. Every block is e_cols wide; where the ranks do not split the width into whole 16-byte
     * words (three ranks), e_cols rounds up to 16 columns, the last rank computes the e_n < e_cols
     * columns left, and ekv's rows end in world * e_cols - (hc + 1) * D columns nothing reads.
     * Wider steps run the replicated projection. 0 at one rank. */
    int64_t e_cols = 0, e_n = 0;
    /* Tested speed defaults (RADIANCE_DS41_* unset = on); an explicit value still wins, and
     * RADIANCE_DS41_AR_PCN4=0 / RADIANCE_DS41_DEDUP_Q=0 / RADIANCE_DS41_QKV_MULTI=0 /
     * RADIANCE_DS41_FUSE_CONN=0 / RADIANCE_DS41_ENGRAM_GATHER_AHEAD=0 /
     * RADIANCE_DS41_SPLIT_INDEX=0 / RADIANCE_DS41_CED_COMPACT=0 turn each off. */
    bool ar_pcn4 = true;
    bool qkv_multi = true;
    bool idx_short = false;
    bool fuse_conn = true;
    bool gather_ahead = true;
    bool split_index = true;
    /* RADIANCE_DS41_STEP_TRIM: a bit for each trim of the step's op program (kTrim*), none of
     * which changes a byte of the output. Default 7 (all bits: step_trims); 0 is the stock program.
     * shortcut: an environment variable read at declare; a config key if it becomes the default. */
    int trim = 7;
    /* RADIANCE_DS41_DSPARK_CAND (1..32, default 32) and RADIANCE_DS41_COUPLE_QTEMP (0 < v <= 1e6,
     * default 0.95): read at declare so the boot note below states their effective values. */
    int dsp_cand = 32;
    double couple_qtemp = 0.95;
    /* kTrimOnes: the shared arm's ones plane filled once a step, not once a layer. */
    rad_op shared_one = 0;
};
static std::unique_ptr<Model> models[MAX_RANKS];
/* A sizing declare's model (RadBuildCtx::shape_probe): the core declares again at smaller step sizes
 * to lend the activation arena above them to the expert slab, and the step keeps reading the real
 * declare's model, so a sizing declare writes here (one per thread: the core runs the levels and
 * ranks in parallel). */
static thread_local std::unique_ptr<Model> probe_model;
/* The model whose name map is being declared (declare() on this thread). */
static thread_local Model* naming = nullptr;

/* The checkpoint tensor a declared weight is read from. The declared names are llama.cpp's GGUF
 * names (`blk.N.attn_q_a.weight`, the drafter's stages as blk.{n_layer + s}), which a GGUF ships as
 * they are. DeepSeek's release ships the same tensors under inference/model.py's names, and
 * llama.cpp's converter (conversion/deepseek41.py, DeepseekV4Model._map_dsv4_tensor_name) only
 * renames them: no permutation, split or transpose. So this is a table of renames; the joins and
 * products the converter makes (the experts' stacks, the Engram tables, the Engram gate) are maps
 * of their own at their call sites. A name the table does not know is returned unchanged. */
static const char* ckpt_name(const char* declared) {
    Model* m = naming;
    if (!m || !m->release) return declared;
    static const struct { const char* gguf; const char* rel; } layer_t[] = {
        { "attn_norm.weight", "attn_norm.weight" },
        { "ffn_norm.weight", "ffn_norm.weight" },
        { "hc_attn_fn.weight", "hc_attn_fn" }, { "hc_attn_base.weight", "hc_attn_base" },
        { "hc_attn_scale.weight", "hc_attn_scale" }, { "hc_ffn_fn.weight", "hc_ffn_fn" },
        { "hc_ffn_base.weight", "hc_ffn_base" }, { "hc_ffn_scale.weight", "hc_ffn_scale" },
        { "attn_sinks.weight", "attn.attn_sink" },
        { "attn_q_a.weight", "attn.wq_a.weight" },
        { "attn_q_a_norm.weight", "attn.q_norm.weight" },
        { "attn_q_b.weight", "attn.wq_b.weight" },
        { "attn_kv.weight", "attn.wkv.weight" },
        { "attn_kv_a_norm.weight", "attn.kv_norm.weight" },
        { "attn_output_a.weight", "attn.wo_a.weight" },
        { "attn_output_b.weight", "attn.wo_b.weight" },
        { "attn_compressor_kv.weight", "attn.compressor.wkv.weight" },
        { "attn_compressor_gate.weight", "attn.compressor.wgate.weight" },
        { "attn_compressor_norm.weight", "attn.compressor.norm.weight" },
        { "indexer.attn_k.weight", "attn.indexer.wk.weight" },
        { "indexer.k_norm.weight", "attn.indexer.k_norm.weight" },
        { "indexer.attn_q_b.weight", "attn.indexer.wq_b.weight" },
        { "indexer.proj.weight", "attn.indexer.weights_proj.weight" },
        { "ffn_gate_inp.weight", "ffn.gate.weight" },
        { "exp_probs_b.bias", "ffn.gate.bias" },
        { "exp_probs_b_vl.bias", "ffn.gate.bias_vl" },
        { "ffn_gate_shexp.weight", "ffn.shared_experts.w1.weight" },
        { "ffn_up_shexp.weight", "ffn.shared_experts.w3.weight" },
        { "ffn_down_shexp.weight", "ffn.shared_experts.w2.weight" },
        { "engram_kv.weight", "engram.wkv.weight" } };
    const int last = m->n_stage - 1;
    const std::string d = declared;
    if (d == "token_embd.weight") return "embed.weight";
    if (d == "output.weight") return "head.weight";
    if (d == "output_norm.weight") return "norm.weight";
    if (d == "deepseek41.engram.token_map") return "engram.token_map";
    if (d == "dspark.fc.weight") return "mtp.0.main_proj.weight";
    if (d == "dspark.enc.output_norm.weight") return "mtp.0.main_norm.weight";
    if (d == "dspark.output_norm.weight") return m->nm.ckpt("mtp.%d.norm.weight", last);
    if (d == "dspark.markov_w1.weight") return m->nm.ckpt("mtp.%d.markov_head.embed.weight", last);
    if (d == "dspark.markov_w2.weight") return m->nm.ckpt("mtp.%d.markov_head.head.weight", last);
    int l = -1, at = 0;
    if (std::sscanf(declared, "blk.%d.%n", &l, &at) != 1 || at <= 0) return declared;
    const char* suffix = declared + at;
    for (const auto& e : layer_t)
        if (std::strcmp(e.gguf, suffix) == 0)
            return l < m->c.n_layer ? m->nm.ckpt("layers.%d.%s", l, e.rel)
                                    : m->nm.ckpt("mtp.%d.%s", l - (int)m->c.n_layer, e.rel);
    return declared;
}

/* Set while a tailed source (ratio > 1) declares the compressor's per-row ops
 * (pool, norm, angles, the index key's and the latent's norm/rope/round trip and stores): their
 * declared row range is pinned at m.work, so each keeps the kernel that m.work selects while step()
 * issues them over ceil(T / ratio) + sequences rows, the most work items qsa_work can fill. A row's
 * bytes then don't depend on how many rows run. The index key GEMM is declared unpinned and issued
 * over the same rows: a bf16 GEMM's rows are byte-identical to one another (one WMMA per 16 K in
 * ascending order into each of the split's slices, the slices summed in order from zero) and its
 * split count comes from N and K, not from the rows, so its rows keep their bytes too. */
static thread_local bool t_pin_rows = false;
static int64_t m_lo(int64_t rows) { return t_pin_rows ? rows : 1; }
struct PinRows {
    explicit PinRows(bool on) { t_pin_rows = on; }
    ~PinRows() { t_pin_rows = false; }
    PinRows(const PinRows&) = delete;
    PinRows& operator=(const PinRows&) = delete;
};

static rad_op op(RadBuilder* b, const char* name, std::vector<RadParam> ps,
                 std::vector<rad_weight> ws, std::initializer_list<rad_buf> rd,
                 std::initializer_list<rad_buf> wr) {
    const rad_op h = rad_decl_op(b, name, ps.data(), (int)ps.size(),
                                 ws.empty() ? nullptr : ws.data(), (int)ws.size());
    return rw(b, h, rd, wr);
}
static rad_weight wt(RadBuilder* b, const char* name, uint32_t dt,
                     std::initializer_list<int64_t> shape, RadWeightGroup grp,
                     int access = RAD_ACCESS_PER_TOKEN) {
    if (map_copy(b, name, ckpt_name(name)) != RAD_OK) return 0;
    return decl_w(b, name, dt, shape, access, RAD_SHARD_NONE, grp);
}
/* A weight split over the ranks: this rank's [lo, hi) of its split dimension (rows for
 * RAD_SHARD_ROW, columns for RAD_SHARD_COL), declared at `shape`, which must already be that
 * extent. An explicit span because the attention world can be smaller than the world. */
static rad_weight wts(RadBuilder* b, const Geom& g, const char* name, uint32_t dt,
                      std::initializer_list<int64_t> shape, RadWeightGroup grp, int shard, int64_t lo,
                      int64_t hi, int access = RAD_ACCESS_PER_TOKEN) {
    if (map_copy(b, name, ckpt_name(name)) != RAD_OK) return 0;
    const rad_weight w = decl_w(b, name, dt, shape, access, g.world > 1 ? shard : RAD_SHARD_NONE, grp);
    if (!w) {
        fprintf(stderr, "radiance: deepseek41: weight %s refused\n", name);
        return 0;
    }
    if (g.world > 1 && rad_weight_shard_span(b, w, lo, hi) != RAD_OK) {
        fprintf(stderr, "radiance: deepseek41: %s's span [%lld, %lld) refused\n", name, (long long)lo,
                (long long)hi);
        return 0;
    }
    return w;
}
/* A linear's weight, [n, k] at this rank's extents: llama.cpp's blocks when the model ships it
 * so (a GGUF weight, imported as its type's planes; rad_ggml.h), declared at the codes' dtype and
 * read by gemm_nt_ggml, else bf16. A block's values run along k, so k and a column span must cut
 * whole blocks. With `shard` and a world above one, this rank holds [lo, hi) of the split
 * dimension. With `src`, the weight is a second view of the one declared as `src` and is read from
 * that weight's entry in the model, so it needs no entry or name map of its own. */
static rad_weight lw(RadBuilder* b, Model& m, const char* name, int64_t n, int64_t k,
                     RadWeightGroup grp, int shard = RAD_SHARD_NONE, int64_t lo = 0, int64_t hi = 0,
                     bool mapped = false, int access = RAD_ACCESS_PER_TOKEN,
                     const char* src = nullptr) {
    if (!mapped && !src && map_copy(b, name, ckpt_name(name)) != RAD_OK) return 0;
    RadEncoding e{};
    int64_t blk = 0;
    const bool known = weight_enc(b, src ? src : name, &e);
    /* Block fp8 and MXFP4 have no GEMM in this build: such a weight is refused by name rather than
     * declared at a dtype it is not stored at. */
    if (const char* gone = known ? linear_retired(e) : nullptr) {
        linear_refuse_retired(name, gone);
        return 0;
    }
    const char* ty = known ? ggml_type_of(e, &blk) : nullptr;
    const bool split = m.g.world > 1 && shard != RAD_SHARD_NONE;
    const W8hForm form = known ? linear_w8h_form(e) : W8hForm::None;
    const bool w8 = known && linear_is_w8(e);
    const bool wnh = known && linear_is_wnh(e);
    /* A rotated or int8 narrow weight: lw()'s codes are a view of the stored planes, its scale
     * plane a second view; the GEMM decodes them where it reads them (libr4d's IQR rows). */
    if (form != W8hForm::None || w8 || wnh) {
        const bool trellis = form == W8hForm::Trellis;
        const RadEncPlane* tpl = trellis ? rad_enc_plane(&e, "trellis") : nullptr;
        const int64_t wb = trellis && tpl ? tpl->block[1] : 0;
        const int64_t group = linear_w8h_group(e);
        if ((n % 16) || (k % (trellis ? 256 : group))) {
            fprintf(stderr, "radiance: deepseek41: %s is an IQR weight; a dense IQR GEMM takes rows in "
                            "16s and K in whole 256s, this rank reads %lldx%lld\n",
                    name, (long long)n, (long long)k);
            return 0;
        }
        if (split && shard == RAD_SHARD_COL && (lo % group || hi % group)) {
            fprintf(stderr, "radiance: deepseek41: %s is an IQR weight, and this rank's column slice "
                            "[%lld, %lld) cuts a %lld-column scale group\n",
                    name, (long long)lo, (long long)hi, (long long)group);
            return 0;
        }
        const char* cv = form == W8hForm::Zero    ? "codes,zero"
                       : form == W8hForm::Table ? "codes,table"
                       : form == W8hForm::Grid  ? "codes,grid"
                       : form == W8hForm::Trellis
                             ? (linear_w8h_mad(e) ? "codes,trellis,trellis.mad" : "codes,trellis")
                       : wnh                    ? "codes,zero"
                                                : "codes";
        std::string base(name);
        const bool suffix = base.size() > 6 && base.compare(base.size() - 6, 6, ".weight") == 0;
        if (suffix) base.resize(base.size() - 6);
        const char* sn = m.nm.f("%s.scale", base.c_str());
        const bool rowf = form != W8hForm::None && linear_w8h_rowf(e);
        /* IQ8R (`i8 * u8[1x256] * bf16[1x*] / fwht128`, a head): scale and scale.1, the scale at u8 */
        const bool iq8r = form != W8hForm::None && linear_is_iq8r(e);
        const bool two = (form != W8hForm::None && linear_w8h_scale2(e)) || iq8r;
        const char* sv = wnh ? "scale,zero" : rowf ? "scale,scale.col" : two ? "scale,scale.1" : "scale";
        const uint32_t sdt = wnh ? (uint32_t)RAD_F16 : rowf ? (uint32_t)RAD_F32
                           : two ? (uint32_t)(iq8r ? RAD_U8 : RAD_F8E4M3) : (uint32_t)RAD_BF16;
        const bool logical = wnh || rowf || two;
        const rad_weight w = decl_view(b, name, src, cv, e.plane[0].dtype, { n, k }, access,
                                       split ? shard : RAD_SHARD_NONE, grp);
        const rad_weight ws = decl_view(b, sn, src ? src : name, sv, sdt,
                                        { n, logical ? k : k / RAD_SCALE_GROUP }, access,
                                        split ? shard : RAD_SHARD_NONE, grp);
        if (!w || !ws) {
            fprintf(stderr, "radiance: deepseek41: IQR weight %s refused\n", name);
            return 0;
        }
        if (split && (rad_weight_shard_span(b, w, lo, hi) != RAD_OK ||
                      rad_weight_shard_span(b, ws, logical || shard == RAD_SHARD_ROW ? lo : lo / RAD_SCALE_GROUP,
                                            logical || shard == RAD_SHARD_ROW ? hi : hi / RAD_SCALE_GROUP) != RAD_OK)) {
            fprintf(stderr, "radiance: deepseek41: %s's IQR span [%lld, %lld) refused\n",
                    name, (long long)lo, (long long)hi);
            return 0;
        }
        m.wsc[w] = ws;
        m.wdt[w] = wnh ? (e.plane[0].dtype == RAD_U5 ? "w5a8i8" : "w4a8i8_asym")
                       : form != W8hForm::None ? "i8a8h" : "i8a8";
        m.wrb[w] = wb;
        m.wgroup[w] = group;
        return w;
    }
    const bool split_ggml = split;
    if (ty && (k % blk || (split_ggml && shard == RAD_SHARD_COL && (lo % blk || hi % blk)))) {
        fprintf(stderr, "radiance: deepseek41: %s is GGUF %s, whose blocks cover %lld of K; this rank "
                        "reads %lld columns%s\n", name, ty, (long long)blk, (long long)k,
                split_ggml && shard == RAD_SHARD_COL ? " of a slice" : "");
        return 0;
    }
    const rad_weight w = decl_view(b, name, src, nullptr, ty ? ggml_codes_dtype(e) : (uint32_t)RAD_BF16,
                                   { n, k }, access, split_ggml ? shard : RAD_SHARD_NONE, grp);
    if (!w) {
        fprintf(stderr, "radiance: deepseek41: weight %s refused\n", name);
        return 0;
    }
    if (split_ggml && rad_weight_shard_span(b, w, lo, hi) != RAD_OK) {
        fprintf(stderr, "radiance: deepseek41: %s's span [%lld, %lld) refused\n", name, (long long)lo,
                (long long)hi);
        return 0;
    }
    if (ty) m.wty[w] = ty;
    return w;
}
/* y = x . w^T over lw()'s weight: for a GGUF block it is gemm_nt_ggml, for an IQR view gemm_nt_q
 * at the weight's code dtype over a rotated int8 activation pair, otherwise gemm_nt at bf16. */
static rad_op linear(RadBuilder* b, Model& m, int64_t rows, rad_weight w, int64_t n,
                     int64_t k, rad_buf x, rad_buf y) {
    if (!w || !x || !y) return 0;
    const auto s = m.wsc.find(w);
    if (s != m.wsc.end()) {
        const char* qdt = m.wdt.at(w);
        const bool rot = std::strcmp(qdt, "i8a8") != 0;
        const int64_t group = m.wgroup.at(w);
        /* The activation width can exceed the trunk's (Engram and DSpark context).
         * A 256-column IQ8R scale also needs a different pitch from a 128-column scale.
         * Share only exact-shaped, dense pairs across these sequential GEMMs. */
        auto& pair = m.dense_pairs[{ k, group }];
        if (!pair.first) {
            const auto& g = m.g;
            const int64_t height = std::max({ g.max_tok + g.max_seqs, g.max_logit_rows, m.dsp.Q });
            pair.first = decl_b(b, m.nm.f("dense_i8_%lld_%lld", (long long)k, (long long)group),
                                RAD_I8, { height, k });
            pair.second = decl_b(b, m.nm.f("dense_scale_%lld_%lld", (long long)k, (long long)group),
                                 RAD_F32, { height, k / group });
        }
        if (!pair.first || !pair.second) return 0;
        const rad_op qop = decl_quant_act(b, rot ? "had_quant_act_i8g" : "quant_act_i8g", rows,
                                          k, (int)group, x, pair.first, pair.second);
        if (!qop) return 0;
        std::vector<RadParam> ps = { RAD_RANGE("M", 1, rows), RAD_INT("N", n), RAD_INT("K", k),
                                     RAD_INT("group", group), RAD_STR("dtype", qdt) };
        const int64_t wrb = m.wrb.at(w);
        if (wrb > 1) ps.push_back(RAD_INT("w_rb", wrb));
        std::vector<rad_weight> wts = { w, s->second };
        const rad_op h = op(b, "gemm_nt_q", ps, wts, { pair.first, pair.second }, { y });
        if (h) m.qops[h] = IqrQOp{ qop, pair.first, pair.second, rot };
        return h;
    }
    const auto t = m.wty.find(w);
    if (t != m.wty.end())
        return op(b, "gemm_nt_ggml",
                  { RAD_RANGE("M", 1, rows), RAD_INT("N", n), RAD_INT("K", k), RAD_STR("type", t->second),
                    RAD_STR("dtype", m.g.dtype) },
                  { w }, { x }, { y });
    return op(b, "gemm_nt",
              { RAD_RANGE("M", 1, rows), RAD_INT("N", n), RAD_INT("K", k), RAD_STR("dtype", m.g.dtype) },
              { w }, { x }, { y });
}
/* Quantised GEMMs take both activation planes and both weight planes. */
static void lin_issue(RadCtx* x, Model& m, rad_op h, int64_t rows, RadOperand a, rad_weight w,
                      RadOperand y, bool reuse = false) {
    const auto q = m.qops.find(h);
    if (q != m.qops.end()) {
        const auto& p = q->second;
        if (!reuse) RAD_ISSUE_N(x, p.op, rows, a, brows(p.codes, rows), brows(p.scales, rows));
        RAD_ISSUE_N(x, h, rows, brows(p.codes, rows), brows(p.scales, rows), RAD_W(w),
                    RAD_W(m.wsc.at(w)), y, RAD_NONE, RAD_NONE);
        return;
    }
    RAD_ISSUE_N(x, h, rows, a, RAD_W(w), y);
}

/* An IQ8R head (`i8 * u8[1x256] * bf16[1x*] / fwht128`, libquant's output.weight): logits_gemm has
 * no row for it, so it is read the way ernie55's is -- a rotated int8 activation pair at the wide
 * scale group, gemm_nt_q at i8a8h into a bf16 buffer, then a cast to the f32 logits. A head stored
 * any other way declares exactly the ops it always did. */
static bool head_is_iq8r(RadBuilder* b, Model& m) {
    RadEncoding e{};
    return weight_enc(b, m.nm.f("output.weight"), &e) && linear_is_iq8r(e);
}
/* The most rows one launch of an IQ8R head takes. libr4d serves the wide-group i8a8h GEMM at M <= 64
 * (gemm_iq8r_nt_m16) or at any M but only for N % 128 (gemm_iq8r_tiled), and the head's N is the vocab
 * shard (129,280 / 4 = 32,320 at TP4, 64 past a multiple of 128). A head declared over more rows has
 * a band, M in (64, rows], with no device kernel, and the engine refuses to start (published16:
 * 16 seqs x 6 = 96 trunk logit rows, 80 for the drafter). So the quantiser, GEMM and cast are declared
 * at M <= 64 and issued in slices of at most that many rows, rows [first, first + n) of every buffer
 * (brow_slice); a step of 64 or fewer rows issues exactly one of each, on the whole-buffer operands. */
static constexpr int64_t kHeadSliceRows = 64;
/* A quantised head uses gemm_nt_q, whose output is BF16. The sampler and DSpark's
 * selector both consume FP32 logits at the local vocabulary width. */
static rad_op logits_head(RadBuilder* b, Model& m, int64_t rows, rad_buf input, rad_buf output,
                          const char* scratch, rad_buf& temp, rad_op& cast) {
    const int64_t n = m.g.n_vocab, k = m.c.n_embd;
    const auto ws = m.wsc.find(m.head);
    const bool quant = ws != m.wsc.end() &&
                       (m.head_iq8r || (m.wdt.count(m.head) && !std::strcmp(m.wdt.at(m.head), "i8a8")));
    if (quant) {
        temp = decl_b(b, m.nm.f("%s", scratch), RAD_BF16, { rows, n });
        if (!temp) return 0;
        if (m.head_iq8r) {
            const int64_t R = std::min(rows, kHeadSliceRows);
            const rad_op qa = op(b, "had_quant_act_i8g",
                                 { RAD_RANGE("M", 1, R), RAD_INT("n", k), RAD_INT("group", RAD_I8_GROUP_WIDE),
                                   RAD_STR("dtype", "bf16") },
                                 {}, { input }, { m.head_q8, m.head_s8 });
            const rad_op gemm = op(b, "gemm_nt_q",
                                   { RAD_RANGE("M", 1, R), RAD_INT("N", n), RAD_INT("K", k),
                                     RAD_INT("group", RAD_I8_GROUP_WIDE), RAD_STR("dtype", "i8a8h") },
                                   { m.head, m.wsc.at(m.head) }, { m.head_q8, m.head_s8 }, { temp });
            if (!qa || !gemm) return 0;
            m.qops[gemm] = IqrQOp{ qa, m.head_q8, m.head_s8, true };
            cast = cast_op(b, R, n, "bf16", "f32", temp, output);
            return cast ? gemm : 0;
        }
        const rad_op gemm = linear(b, m, rows, m.head, n, k, input, temp);
        if (!gemm) return 0;
        cast = cast_op(b, rows, n, "bf16", "f32", temp, output);
        return cast ? gemm : 0;
    }
    const auto ht = m.wty.find(m.head);
    if (ht != m.wty.end())
        return op(b, "logits_gemm_ggml",
                  { RAD_RANGE("M", 1, rows), RAD_INT("n_vocab", n), RAD_INT("n_embd", k),
                    RAD_STR("type", ht->second), RAD_STR("dtype", "bf16") },
                  { m.head }, { input }, { output });
    return op(b, "logits_gemm",
              { RAD_RANGE("M", 1, rows), RAD_INT("n_vocab", n), RAD_INT("n_embd", k), RAD_STR("dtype", "bf16") },
              { m.head }, { input }, { output });
}

static void issue_head(RadCtx* x, Model& m, rad_op gemm, int64_t rows, rad_buf input, rad_buf output,
                       rad_buf temp, rad_op cast) {
    if (m.head_iq8r) {
        const auto& p = m.qops.at(gemm);
        const int64_t D = m.c.n_embd, V = m.g.n_vocab;
        for (int64_t first = 0; first < rows; first += kHeadSliceRows) {
            const int64_t n = std::min(kHeadSliceRows, rows - first);
            const RadOperand aq = brow_slice(p.codes, first, n, D),
                             as = brow_slice(p.scales, first, n, D / RAD_I8_GROUP_WIDE),
                             bf = brow_slice(temp, first, n, V);
            RAD_ISSUE_N(x, p.op, n, brow_slice(input, first, n, D), aq, as);
            RAD_ISSUE_N(x, gemm, n, aq, as, RAD_W(m.head), RAD_W(m.wsc.at(m.head)), bf, RAD_NONE, RAD_NONE);
            RAD_ISSUE_N(x, cast, n, bf, brow_slice(output, first, n, V));
        }
        return;
    }
    lin_issue(x, m, gemm, rows, brows(input, rows), m.head, brows(cast ? temp : output, rows));
    if (cast) RAD_ISSUE_N(x, cast, rows, brows(temp, rows), brows(output, rows));
}

/* gemm_nt_q reads pitched activation rows through its quantiser, but its output
 * must be dense (r4d_quant_args.h). Copy each such group into the strided result. */
static int output_group(RadBuilder* b, Model& m, Layer& L, int64_t rows, int64_t width,
                        rad_weight w, rad_buf input, rad_buf output, rad_buf& temp, const char* name) {
    const bool pack = m.gr > 1 && m.wsc.count(w);
    if (pack && !temp) temp = decl_b(b, m.nm.f("%s", name), RAD_BF16, { rows, m.c.o_rank });
    const rad_op gemm = linear(b, m, rows, w, m.c.o_rank, width, input, pack ? temp : output);
    if (!gemm) return RAD_E_INVAL;
    const rad_op copy = pack ? cast_op(b, rows, m.c.o_rank, "bf16", "bf16", temp, output) : 0;
    if (pack && !copy) return RAD_E_INVAL;
    L.o_a.push_back(gemm);
    L.o_a_copy.push_back(copy);
    return RAD_OK;
}

static void issue_output_groups(RadCtx* x, Model& m, const Layer& L, int64_t rows, int64_t width,
                                rad_buf input, rad_buf output, rad_buf temp) {
    for (size_t j = 0; j < L.o_a.size(); ++j) {
        const auto y = m.gr == 1 ? brows(output, rows) : bcol(output, j * m.c.o_rank, m.c.o_rank, rows);
        lin_issue(x, m, L.o_a[j], rows, bcol(input, j * width, width, rows), L.wo_a[j],
                  L.o_a_copy[j] ? brows(temp, rows) : y, false);
        if (L.o_a_copy[j]) RAD_ISSUE_N(x, L.o_a_copy[j], rows, brows(temp, rows), y);
    }
}
static rad_op rmsnorm(RadBuilder* b, const Model& m, int64_t rows, rad_weight w, int64_t n,
                      rad_buf x, rad_buf y) {
    return op(b, "rmsnorm",
              { RAD_RANGE("M", m_lo(rows), rows), RAD_INT("n", n), RAD_F64("eps", m.c.eps),
                RAD_STR("dtype", "bf16") },
              { w }, { x }, { y });
}
static rad_op rope_rows(RadBuilder* b, const Model& m, int64_t rows, int64_t heads, int64_t hd,
                        int inverse, rad_buf x, rad_buf cs) {
    return op(b, "ds41_rope_rows",
              { RAD_RANGE("M", m_lo(rows), rows), RAD_INT("n_head", heads), RAD_INT("head_dim", hd),
                RAD_INT("rot", m.c.rope), RAD_INT("off", hd - m.c.rope), RAD_STR("mode", "gptj"),
                RAD_INT("inverse", inverse), RAD_STR("dtype", "bf16") },
              {}, { x, cs }, { x });
}
static rad_op roundtrip(RadBuilder* b, int64_t rows, int64_t n, int64_t block, const char* fmt,
                        const char* scale, rad_buf x) {
    return op(b, "quant_roundtrip",
              { RAD_RANGE("M", m_lo(rows), rows), RAD_INT("n", n), RAD_INT("block", block),
                RAD_STR("format", fmt), RAD_STR("scale", scale), RAD_STR("dtype", "bf16") },
              {}, { x }, { x });
}
static rad_op entry_store(RadBuilder* b, int64_t rows, int64_t n, int64_t bs, rad_buf x,
                          rad_buf page, const char* format) {
    std::vector<RadParam> ps = { RAD_RANGE("M", m_lo(rows), rows), RAD_INT("n", n), RAD_INT("block_size", bs),
                                 RAD_STR("dtype", "bf16") };
    if (format) ps.push_back(RAD_STR("format", format));
    return op(b, "entry_store", ps, {}, { x, page }, {});
}

/* ---- fused chains (docs/OPS.md rmsnorm_rope_roundtrip, rope_rows_roundtrip,
 * mhc_collapse_rmsnorm): one launch for a chain of two or three dependent ops on the same rows,
 * the same bytes as the chain (a kernel library's `replaces`). A decode step pays a fixed cost per
 * dependent launch, so this is most of what the small ops cost there. They are device-only (libr4d
 * declares them; libref has no row): each declares the fused op only where a loaded library
 * declares and serves it, and returns 0 otherwise, and the caller then declares the chain. */
static rad_op fused(RadBuilder* b, const char* name, std::vector<RadParam> ps,
                    std::vector<rad_weight> ws, std::initializer_list<rad_buf> rd,
                    std::initializer_list<rad_buf> wr) {
    if (!rad_op_declared(b, name)) return 0;
    const rad_op h = rad_decl_op(b, name, ps.data(), (int)ps.size(),
                                 ws.empty() ? nullptr : ws.data(), (int)ws.size());
    if (!h || !rad_op_resolved(b, h)) return 0;
    return rw(b, h, rd, wr);
}
/* The fused norm writes both outputs of the unfused chain. The indexer can
 * still read the unrotated, rounded BF16 query while Q-B reads the codes. */
static rad_op query_norm_pair(RadBuilder* b, const Model& m, const Layer& L, int64_t rows,
                              rad_buf input, rad_buf output) {
    const auto q = m.qops.find(L.q_b);
    if (!m.fuse_qb || q == m.qops.end() || !q->second.rotated) return 0;
    const auto& p = q->second;
    return fused(b, "rmsnorm_had_quant_i8g",
                 { RAD_RANGE("M", 1, rows), RAD_INT("n", m.c.q_lora), RAD_F64("eps", m.c.eps),
                   RAD_INT("group", m.wgroup.at(L.wq_b)), RAD_STR("dtype", "bf16"), RAD_F64("wadd", 0.0) },
                 { L.q_norm }, { input }, { p.codes, p.scales, output });
}

static void issue_query_norm(RadCtx* x, const Model& m, const Layer& L, int64_t rows,
                             rad_buf input, rad_buf output) {
    if (L.qb_f) {
        const auto& p = m.qops.at(L.q_b);
        RAD_ISSUE_N(x, L.qb_f, rows, brows(input, rows), RAD_NONE, RAD_W(L.q_norm),
                    brows(p.codes, rows), brows(p.scales, rows), brows(output, rows));
    } else
        RAD_ISSUE_N(x, L.q_an, rows, brows(input, rows), RAD_W(L.q_norm), brows(output, rows));
}

static void plan_query_pairs(Model& m) {
    if (!m.fuse_qb && !m.dedup_q) return;
    /* Only consecutive consumers of the same input share a pair. Pair identity
     * checks K and scale group. Plain and Hadamard-rotated inputs never mix. */
    const auto share = [&](rad_op a, rad_op b) {
        if (!m.dedup_q) return false;
        const auto x = m.qops.find(a), y = m.qops.find(b);
        return x != m.qops.end() && y != m.qops.end() && x->second.codes == y->second.codes &&
               x->second.scales == y->second.scales && x->second.rotated == y->second.rotated;
    };
    for (auto& L : m.layers) {
        /* The compressor, Q-A and KV consume xn. The index projection issues
         * between query norm and Q-B, so its quantiser may overwrite the pair. */
        L.reuse_qa = L.src && share(L.c_gemm, L.q_a);
        L.reuse_kv = share(L.q_a, L.kv_g);
        if (L.i_score && m.qops.count(L.i_q)) {
            L.qb_f = 0;
            L.reuse_qb = share(L.i_q, L.q_b);
        }
    }
    rad_op previous = 0;
    for (auto& L : m.dsp.st) {
        /* Unlike the trunk, DSpark issues Q-B between Q-A and KV. All context
         * projections read a single, unchanged set of normalized tap rows. */
        const auto qb = m.qops.find(L.q_b);
        L.reuse_kv = share(L.q_a, L.kv_g) &&
                     (qb == m.qops.end() || m.qops.at(L.q_a).codes != qb->second.codes);
        L.reuse_context = share(previous, L.d_kv);
        previous = L.d_kv;
    }
}

/* rmsnorm (x, w -> y) then rope_rows and roundtrip over y, as one op: one head of n columns. */
static rad_op norm_rope_rt(RadBuilder* b, const Model& m, int64_t rows, rad_weight w, int64_t n,
                           int64_t block, const char* fmt, const char* scale, rad_buf x, rad_buf y,
                           rad_buf cs) {
    return fused(b, "rmsnorm_rope_roundtrip",
                 { RAD_RANGE("M", m_lo(rows), rows), RAD_INT("n", n), RAD_F64("eps", m.c.eps),
                   RAD_INT("n_head", 1), RAD_INT("head_dim", n), RAD_INT("rot", m.c.rope),
                   RAD_INT("off", n - m.c.rope), RAD_STR("mode", "gptj"), RAD_INT("inverse", 0),
                   RAD_INT("block", block), RAD_STR("format", fmt), RAD_STR("scale", scale),
                   RAD_STR("dtype", "bf16") },
                 { w }, { x, cs }, { y });
}
/* rope_rows then roundtrip over all heads * hd columns of x, in place, as one op. */
static rad_op rope_rt(RadBuilder* b, const Model& m, int64_t rows, int64_t heads, int64_t hd,
                      int inverse, int64_t block, const char* fmt, const char* scale, rad_buf x,
                      rad_buf cs) {
    return fused(b, "rope_rows_roundtrip",
                 { RAD_RANGE("M", m_lo(rows), rows), RAD_INT("n_head", heads), RAD_INT("head_dim", hd),
                   RAD_INT("rot", m.c.rope), RAD_INT("off", hd - m.c.rope), RAD_STR("mode", "gptj"),
                   RAD_INT("inverse", inverse), RAD_INT("block", block), RAD_STR("format", fmt),
                   RAD_STR("scale", scale), RAD_STR("dtype", "bf16") },
                 {}, { x, cs }, { x });
}
/* mhc_collapse (h, pre -> x) then rmsnorm (x, w -> y), as one op. */
static rad_op collapse_norm(RadBuilder* b, const Model& m, int64_t rows, rad_weight w, rad_buf h,
                            rad_buf pre, rad_buf x, rad_buf y) {
    return fused(b, "mhc_collapse_rmsnorm",
                 { RAD_RANGE("M", 1, rows), RAD_INT("n", m.c.n_embd), RAD_INT("hc", m.c.hc),
                   RAD_F64("eps", m.c.eps), RAD_STR("dtype", "bf16") },
                 { w }, { h, pre }, { x, y });
}
/* mhc_post (in, h, post, comb -> out), mhc_collapse (out, pre -> x), rmsnorm (x, w -> y), as one
 * op. */
static rad_op post_collapse_norm(RadBuilder* b, const Model& m, int64_t rows, rad_weight w,
                                 rad_buf in, rad_buf h, rad_buf out, rad_buf pre, rad_buf x,
                                 rad_buf y, rad_buf post_b = 0, rad_buf comb_b = 0) {
    return fused(b, "mhc_post_collapse_rmsnorm",
                 { RAD_RANGE("M", 1, rows), RAD_INT("n", m.c.n_embd), RAD_INT("hc", m.c.hc),
                   RAD_F64("eps", m.c.eps), RAD_STR("dtype", "bf16") },
                 { w }, { in, h, post_b ? post_b : m.post, comb_b ? comb_b : m.comb, pre },
                 { out, x, y });
}

/* Row cap of libr4d's ar_mhc_post_collapse_rmsnorm (up to 16 concurrent sequences * 6 verify rows = 96).
 * Declaration and the row the MoE block hands off share this bound, so a prefill wider than it
 * keeps the separate all-reduce. Tunable via RADIANCE_DS41_AR_PCN_MAX_ROWS (1..96) so high-concurrency
 * decode can cross over to coded_u4 twoshot_coded all-reduce earlier. */
static constexpr int64_t kArPcnMaxRows = 96;
static int64_t ar_pcn_max_rows(int64_t world = 0) {
    const int64_t cap = world == 6 ? 32 : kArPcnMaxRows;
    if (const char* e = std::getenv("RADIANCE_DS41_AR_PCN_MAX_ROWS")) {
        const int64_t x = std::strtoll(e, nullptr, 10);
        if (x >= 1 && x <= cap) return x;
    }
    return cap;
}

static int64_t ds41_prefetch_bytes() {
    if (const char* e = std::getenv("RADIANCE_DS41_PREFETCH_KB")) {
        const int64_t kb = std::strtoll(e, nullptr, 10);
        return kb > 0 ? kb * 1024 : 0;
    }
    return 0;
}

/* DSpark attends only over its sliding window (c.window context keys before the anchor); on a
 * single-sequence long prefill chunk without a mid-step checkpoint cut, rows before the final
 * (c.window + 32) suffix are immediately evicted from the window and never read. */
static void dsp_context_span(const Cfg& c, const RadBatch* batch, int64_t* r0_out, int64_t* rn_out) {
    const int64_t T = batch ? batch->n_tok : 0;
    const int64_t keep = c.window > 0 ? c.window + 32 : 0;
    if (batch && keep > 0 && batch->n_seq == 1 && T > keep && batch->ckpt_cut <= 0) {
        *r0_out = T - keep;
        *rn_out = keep;
    } else {
        *r0_out = 0;
        *rn_out = T;
    }
}

/* The worlds the fused form below runs at: four, and three on the exact wire (the three-rank row
 * has no lossy form, and its fold is the three-rank all_reduce's). A test clears ar_pcn3 for the
 * separate all-reduce at three ranks. */
static bool ar_pcn3 = true;
static bool ar_pcn_world(const Model& m) {
    return m.ar_pcn6 || m.g.world == 4 || (m.g.world == 3 && ar_pcn3 && m.g.wire_exact);
}

/* Four-rank all_reduce fused into mhc_post_collapse_rmsnorm (`in` is read and written): wire 0
 * is the exact sum, wire 6 the tiered int8 one. Zero where the world is not ar_pcn_world's, or the
 * shape is outside the kernel's. The plain post_collapse_norm stays declared beside it and is what
 * runs when this one is not taken. */
static rad_op ar_post_collapse_norm(RadBuilder* b, const Model& m, int64_t rows, int wire,
                                    rad_weight w, rad_buf in, rad_buf h, rad_buf post, rad_buf comb,
                                    rad_buf out, rad_buf pre, rad_buf x, rad_buf y) {
    if (!ar_pcn_world(m) || rows < 1 || m.c.n_embd < 16 || m.c.n_embd > 16384 ||
        (m.c.n_embd % 16) != 0 || m.c.hc < 2 || m.c.hc > 8)
        return 0;
    if (wire == 6 && (m.g.world != 4 || m.g.wire_exact || m.c.n_embd < 128 ||
                      (m.c.n_embd % 32) != 0))
        return 0;
    if (wire == 0 && ar_wide_write_rows(m.g) < 1) return 0;
    const int64_t ar_rows = std::min<int64_t>(rows, ar_pcn_max_rows(m.g.world));
    if (ar_rows < 1) return 0;
    return fused(b, "ar_mhc_post_collapse_rmsnorm",
                 { RAD_RANGE("M", 1, ar_rows), RAD_INT("n", m.c.n_embd), RAD_INT("hc", m.c.hc),
                   RAD_F64("eps", m.c.eps), RAD_INT("world_size", m.g.world),
                   RAD_STR("dtype", "bf16"), RAD_INT("wire", wire) },
                 { w }, { in, h, post, comb, pre }, { out, in, x, y });
}

/* RADIANCE_DS41_FUSE_CONN=1: the had_quant_act_i8g forms of a layer's cn_a, pcn_a and ar_pcn_a,
 * declared at qkv_multi's rows beside the plain forms (which wider steps keep). Each also writes
 * the attention input's int8 pair (qm_q8_d, qm_s8_d) byte for byte as qkv_multi_q would, so a
 * step that issues one skips that quantiser. The all-reduce form is a collective: it is declared
 * only where every rank has heads (no attention-zero rank keeps the plain form) and on the exact
 * wire its row serves, so every rank takes the same kernel on a step. */
static void conn_hq(RadBuilder* b, const Model& m, Layer& L, int64_t rows, rad_buf in, rad_buf h1,
                    rad_buf post, rad_buf comb, rad_buf h0, rad_buf pre, rad_buf xc, rad_buf xn) {
    if (!m.fuse_conn || m.zero || !L.qkv_multi || !L.qkv_multi_q || !L.attn_norm || rows < 1) return;
    if ((m.c.n_embd % RAD_SCALE_GROUP) != 0) return;
    const std::vector<RadParam> ps = { RAD_RANGE("M", 1, rows), RAD_INT("n", m.c.n_embd),
                                       RAD_INT("hc", m.c.hc), RAD_F64("eps", m.c.eps),
                                       RAD_STR("dtype", "bf16"), RAD_INT("group", RAD_SCALE_GROUP) };
    if (L.cn_a)
        L.cn_aq = fused(b, "mhc_collapse_rmsnorm_had_quant_i8g", ps, { L.attn_norm }, { h0, pre },
                        { xc, m.qm_q8_d, m.qm_s8_d, xn });
    if (L.pcn_a)
        L.pcn_aq = fused(b, "mhc_post_collapse_rmsnorm_had_quant_i8g", ps, { L.attn_norm },
                         { in, h1, post, comb, pre }, { h0, xc, m.qm_q8_d, m.qm_s8_d, xn });
    if (L.ar_pcn_a && m.g.wire_exact && m.g.attn_world == m.g.world) {
        const int64_t ar_rows = std::min<int64_t>(rows, ar_pcn_max_rows(m.g.world));
        if (ar_rows >= 1)
            L.ar_pcn_aq = fused(b, "ar_mhc_post_collapse_rmsnorm_had_quant_i8g",
                                { RAD_RANGE("M", 1, ar_rows), RAD_INT("n", m.c.n_embd),
                                  RAD_INT("hc", m.c.hc), RAD_F64("eps", m.c.eps),
                                  RAD_INT("world_size", m.g.world), RAD_STR("dtype", "bf16"),
                                  RAD_INT("wire", 0), RAD_INT("group", RAD_SCALE_GROUP) },
                                { L.attn_norm }, { in, h1, post, comb, pre },
                                { h0, in, xc, m.qm_q8_d, m.qm_s8_d, xn });
    }
    if (L.cn_aq || L.pcn_aq || L.ar_pcn_aq) L.conn_rows = rows;
}
/* The row the connection's had_quant form serves to: conn_rows, and ar_pcn_max_rows for the
 * all-reduce one. */
static bool conn_hq_rows(const Layer& L, int64_t T, bool ar) {
    return T >= 1 && T <= L.conn_rows && (!ar || T <= ar_pcn_max_rows());
}

/* The shared expert is split by width, and a rank's K slice of its down projection must fall on
 * the encoding's block boundary along K: 256 columns for the GGUF k- and i-quant superblocks, 128 for
 * block fp8, 32 for legacy GGUF, 1 for bf16. A slice on a 256-column boundary is on every
 * one's. The even split is kept wherever each rank's share is whole 256-column blocks (and wherever
 * the width is no whole number of them, where the encoding decides at declare); otherwise
 * the width splits by whole blocks, the first nb % world ranks one block more. DeepSeek-V4.1-Flash's
 * 2304 columns are nine blocks: three ranks take three each, and four ranks 768/512/512/512 where
 * the even 576 would cut a superblock. Each rank computes its gate/up columns and K slice of down,
 * and the all-reduce sums the partials (MoeQ::Config::shared_lo). */
static constexpr int64_t kSharedBlock = 256;

static void shared_slice(int64_t n_ff, int world, int rank, int64_t* lo, int64_t* hi) {
    *lo = *hi = 0;
    if (world <= 1 || n_ff % kSharedBlock) return;
    if (n_ff % world == 0 && (n_ff / world) % kSharedBlock == 0) return;
    const int64_t nb = n_ff / kSharedBlock, base = nb / world, extra = nb % world;
    const int64_t b0 = rank * base + std::min<int64_t>(rank, extra);
    *lo = b0 * kSharedBlock;
    *hi = (b0 + base + (rank < extra ? 1 : 0)) * kSharedBlock;
}

static int geometry(Model& m, const RadBuildCtx* ctx) {
    auto& g = m.g;
    const auto& c = m.c;
    g.n_layer = c.n_layer;
    g.n_embd = c.n_embd;
    g.head_dim = c.head_dim;
    const int world = ctx->world_size ? ctx->world_size : 1;
    g.world = world;
    g.rank = ctx->rank;
    /* The attention world: the largest d <= world that divides both the output groups and the
     * heads; the ranks past it are attention-zero (Geom::attn_world). There is one latent KV head,
     * so geom_from's KV-head rule does not apply: three ranks attend on two, four on four. */
    int aw = 1;
    for (int d = world; d >= 1; --d)
        if (c.o_groups % d == 0 && c.n_head % d == 0) {
            aw = d;
            break;
        }
    g.attn_world = aw;
    g.attn_zero = ctx->rank >= aw;
    g.attn_rank = g.attn_zero ? aw - 1 : ctx->rank;
    m.aw = aw;
    m.ar = g.attn_rank;
    m.zero = g.attn_zero;
    m.gr = c.o_groups / aw;
    g.n_head_all = c.n_head;
    g.n_head = c.n_head / aw;
    g.n_head_kv = g.n_head_kv_all = 1;
    /* Routed experts are expert-parallel: each rank holds n_expert / world whole experts, an even
     * count (the grouped GEMM takes two parity tables), and the router stays replicated. Whole
     * experts are what the bf16 and quantised expert paths both serve, at any world (an expert's
     * width split into whole quant blocks holds at three ranks but not at four). The shared expert
     * is split by width. */
    int64_t sh_lo = 0, sh_hi = 0;
    shared_slice(c.n_ff, world, ctx->rank, &sh_lo, &sh_hi);
    /* The routed experts a rank holds: n_expert / world each, or the expert-split list
     * (RadBuildCtx::expert_split, rad_expert_split.h). Even counts: the grouped GEMM takes two
     * tables by parity. */
    bool split_given = false;
    if (!rad_expert_split(c.n_expert, world, ctx->rank, 2, ctx->expert_split, &m.ne_rank, &m.ne_base,
                          &split_given)) {
        if (split_given)
            fprintf(stderr, "radiance: deepseek41: expert-split %s does not split %lld experts over "
                            "%d ranks (one even count a rank, comma-separated, summing to the model's)\n",
                    ctx->expert_split, (long long)c.n_expert, world);
        else
            fprintf(stderr, "radiance: deepseek41: %lld experts do not split over %d ranks (an even count of "
                            "whole experts each)\n", (long long)c.n_expert, world);
        return RAD_E_UNSUPPORTED;
    }
    if (sh_hi == 0 && c.n_ff % world) {
        fprintf(stderr, "radiance: deepseek41: the shared expert's width %lld does not split over %d ranks\n",
                (long long)c.n_ff, world);
        return RAD_E_UNSUPPORTED;
    }
    m.custom_split = split_given;
    const char* rates = std::getenv("RADIANCE_DS41_EXPERT_RATES");
    const char* order = std::getenv("RADIANCE_DS41_EXPERT_ORDER");
    if ((!rates || !std::strcmp(rates, "1")) && order && *order) {
        // The 1214 cook emits a little-endian int32 matrix, one permutation
        // per trunk layer. Validate it in full before declaring any experts.
        if (c.n_layer != 40 || c.n_expert != 384 || split_given)
            return RAD_E_UNSUPPORTED;
        std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(order, "rb"), std::fclose);
        if (!file) return RAD_E_IO;
        uint8_t row[384 * 4];
        for (int l = 0; l < 40; ++l) {
            if (std::fread(row, 1, sizeof row, file.get()) != sizeof row) return RAD_E_IO;
            bool seen[384]{};
            for (int i = 0; i < 384; ++i) {
                const uint8_t* q = row + 4 * i;
                const int id = q[0] + 256 * q[1];
                if (q[2] || q[3] || id >= 384 || seen[id]) return RAD_E_FORMAT;
                seen[id] = true;
                m.trunk_order.push_back(id);
            }
        }
        if (std::fgetc(file.get()) != EOF || std::ferror(file.get())) return RAD_E_FORMAT;
    }
    g.n_ff_all = c.n_ff;
    /* This rank's width of the shared expert (its buffers and the MoE block's n_ff_shared). */
    g.n_ff = sh_hi ? sh_hi - sh_lo : c.n_ff / world;
    m.sh_lo = sh_lo;
    m.sh_hi = sh_hi;
    g.n_vocab_all = c.n_vocab;
    g.n_vocab = shard_extent(c.n_vocab, world, ctx->rank);
    g.vocab_off = shard_begin(c.n_vocab, world, ctx->rank);
    g.max_tok = ctx->max_tok;
    g.max_ctx = ctx->max_ctx;
    g.max_seqs = ctx->max_seqs;
    g.max_spec = ctx->max_spec;
    g.max_logit_rows = std::min<int64_t>(g.max_tok, g.max_seqs * (g.max_spec + 1));
    if (ctx->max_out_rows > g.max_logit_rows) g.max_logit_rows = ctx->max_out_rows;
    g.eps = (float)c.eps;
    g.theta = (float)c.theta;
    g.dtype = "bf16";
    g.act_dtype = RAD_BF16;
    g.w_bf16 = true;
    /* The all-reduce wire is exact unless --tp-wire wht6 asks for the lossy one (libr4d has the
     * tiered-int8 two-shot at three and four ranks and the rotated 6-bit at two, for bf16 messages
     * from --tp-wire-min-kb up, which here are the prefill chunks'). A world or a message libr4d has
     * no lossy row for stops the start by name. */
    g.wire_exact = ctx->tp_wire_lossy ? 0 : 1;
    const char* pcn6 = std::getenv("RADIANCE_DS41_AR_PCN6");
    m.ar_pcn6 = g.world == 6 && g.wire_exact && pcn6 && !std::strcmp(pcn6, "1");
    g.wire_min_bytes = ctx->tp_wire_min_bytes;
    return g.max_tok < 1 || g.max_ctx < 1 || g.max_seqs < 1 ? RAD_E_INVAL : RAD_OK;
}

/* index_candidates' keep words a row (docs/OPS.md): a bit a block of `block` positions. */
static int64_t keep_words(int64_t width, int64_t block) {
    return block < 1 || width < 1 ? 0 : ((width + block - 1) / block + 31) / 32;
}

/* The indexer's score plane is a row's score of every compressed position, [rows, cmax] f32 with
 * cmax = max_ctx / (the smallest ratio) + 1: at ratio 1, 8192-row chunks and 256k of context a
 * whole step's plane would be 8 GiB, and the candidates' mask (live from the candidate layer to the
 * last that reads it) as much again. So a step is scored in runs of rows into one plane of at most
 * kScorePlane bytes (but never fewer than kScoreRunMin rows), each run selected from before the next
 * overwrites it, and the mask is a bit a block (index_candidates).
 *
 * A step of T rows takes n = ceil(T / irows) runs of R = ceil(T / n) rows. Rows are independent,
 * so every run is the unsplit op's rows bit for bit, provided each run is scored by the kernel the
 * whole step would have taken: kernels pick their form by the pass height (libr4d's index_score
 * runs WMMA above 48 rows, a different dot order from the decode form's), and a run of a split
 * step is over irows / 2 >= 128 rows, as tall as any form's threshold. A step of at most irows
 * rows is one run, the unsplit op. */
static constexpr int64_t kScorePlane = 256ll << 20;
static constexpr int64_t kScoreRunMin = 256;
static void index_runs(Model& m) {
    const auto& g = m.g;
    const auto& c = m.c;
    m.irows = std::min(g.max_tok, std::max(kScoreRunMin, kScorePlane / (4 * m.cmax)));
    m.iparts = (g.max_tok + m.irows - 1) / m.irows;
    m.kwords = 0;
    if (c.cand >= 0 && c.cand < c.n_layer && c.cand_block > 0 && c.ratio[(size_t)c.cand] > 0)
        m.kwords = keep_words(g.max_ctx / c.ratio[(size_t)c.cand] + 1, c.cand_block);
}

static void moe_names(Model& m, int l, MoeQ::Src* s);
static bool moe_int8_arm(const MoeQ::Config& mc) {
    if (mc.expert_iqr || mc.expert_i8) return true;
    return mc.expert_rot && mc.expert_w4 && !mc.expert_w5 && !mc.expert_w6 &&
           (!mc.expert_nl || mc.expert_g64);
}
static void copy_probed_moe(const MoeQ::Config& from, MoeQ::Config* to) {
    to->probed_layer     = from.probed_layer;
    to->probed_expert    = from.probed_expert;
    to->probed_count     = from.probed_count;
    to->expert_w4        = from.expert_w4;
    to->expert_rot       = from.expert_rot;
    to->expert_i8        = from.expert_i8;
    to->expert_iqr       = from.expert_iqr;
    to->expert_nl        = from.expert_nl;
    to->expert_g64       = from.expert_g64;
    to->expert_w5        = from.expert_w5;
    to->expert_w6        = from.expert_w6;
    to->expert_bf16      = from.expert_bf16;
    to->expert_ggml      = from.expert_ggml;
    to->expert_mx        = from.expert_mx;
    to->expert_f32_scale = from.expert_f32_scale;
}

/* Rate-first and heat-ordered expert dealing across ranks (mirroring arch/ernie55's ep_order):
 * single-rate layers without attention-free ranks keep stock checkpoint numbering untouched;
 * multi-rate layers deal even pairs of each rate cohort across ranks so every rank's owned slice
 * holds contiguous even-sized cohorts and GlmRouter reorders its rows to match. */
static int ep_order_build(RadBuilder* b, Model& m, const char* split_spec) {
    m.ep_order.clear();
    const Geom& g = m.g;
    const auto& c = m.c;
    const int world = g.world;
    Names nm = m.nm;
    std::vector<int64_t> base((size_t)world), count((size_t)world);
    for (int r = 0; r < world; ++r) {
        bool given = false;
        if (!rad_expert_split(c.n_expert, world, r, 2, split_spec, &count[(size_t)r],
                              &base[(size_t)r], &given))
            return RAD_E_INVAL;
    }
    std::vector<float> share((size_t)c.n_expert);
    bool any = false;
    /* RADIANCE_DS41_EP_BALANCE=1 (EPLB-lite): a single-rate layer with an --expert-profile deals
     * its experts by load instead of keeping the contiguous blocks, so each rank's summed share
     * is as even as whole experts allow (DeepInfer's EPLB without replicas). Routing selects the
     * same experts; only the rank that computes each one moves, so the all-reduce adds different
     * partial sums: prove it with the probe compare before calling it lossless. */
    bool balance_env = false;
    if (const char* s = std::getenv("RADIANCE_DS41_EP_BALANCE")) balance_env = !std::strcmp(s, "1");
    double lb_before = 0.0, lb_after = 0.0;
    int lb_layers = 0;
    for (int l = 0; l < (int)c.n_layer; ++l) {
        std::vector<int> rate((size_t)c.n_expert, 0);
        DS_TRY(MoeQ::rate_groups(b, nm, l, c.n_expert, &rate));
        size_t n_rate = 0;
        for (int t : rate) n_rate = std::max(n_rate, (size_t)t + 1);
        const bool balance = balance_env && n_rate < 2 && world >= 2 && g.attn_world >= world;
        if (n_rate < 2 && (world < 2 || g.attn_world >= world) && !balance) continue;
        /* At TP1 without attention-free ranks MoeQ::declare's own relabel handles multi-rate. */
        if (world < 2) continue;
        const int st = rad_expert_profile(b, l, share.data(), (int)c.n_expert);
        if (st == RAD_E_NOTFOUND && n_rate < 2) continue;
        if (st < 0 && st != RAD_E_NOTFOUND) return st;
        if (st == RAD_E_NOTFOUND) std::fill(share.begin(), share.end(), 0.0f);
        if (balance) {
            /* Longest-processing-time dealing: hottest first, each to the least-loaded rank that
             * still has room for its split count. Within a rank the experts keep checkpoint order. */
            std::vector<int32_t> by_heat((size_t)c.n_expert);
            for (int32_t e = 0; e < (int32_t)c.n_expert; ++e) by_heat[(size_t)e] = e;
            std::stable_sort(by_heat.begin(), by_heat.end(), [&](int32_t a, int32_t d) {
                return share[(size_t)a] > share[(size_t)d];
            });
            std::vector<std::vector<int32_t>> held((size_t)world);
            std::vector<double> load((size_t)world, 0.0);
            for (int32_t e : by_heat) {
                int pick = -1;
                for (int r = 0; r < world; ++r) {
                    if ((int64_t)held[(size_t)r].size() >= count[(size_t)r]) continue;
                    if (pick < 0 || load[(size_t)r] < load[(size_t)pick]) pick = r;
                }
                if (pick < 0) return RAD_E_INVAL;
                held[(size_t)pick].push_back(e);
                load[(size_t)pick] += share[(size_t)e];
            }
            double tot = 0.0, mx_new = 0.0, mx_old = 0.0;
            for (int r = 0; r < world; ++r) {
                std::sort(held[(size_t)r].begin(), held[(size_t)r].end());
                tot += load[(size_t)r];
                mx_new = std::max(mx_new, load[(size_t)r]);
                double old = 0.0;
                for (int64_t e = base[(size_t)r]; e < base[(size_t)r] + count[(size_t)r]; ++e)
                    old += share[(size_t)e];
                mx_old = std::max(mx_old, old);
            }
            if (tot > 0.0) {
                lb_before += mx_old * world / tot;
                lb_after += mx_new * world / tot;
                ++lb_layers;
            }
            if (m.ep_order.empty()) m.ep_order.assign((size_t)c.n_layer, {});
            std::vector<int32_t>& o = m.ep_order[(size_t)l];
            o.assign((size_t)c.n_expert, -1);
            for (int r = 0; r < world; ++r)
                for (size_t i = 0; i < held[(size_t)r].size(); ++i)
                    o[(size_t)(base[(size_t)r] + (int64_t)i)] = held[(size_t)r][i];
            any = true;
            continue;
        }
        std::vector<double> tsum(n_rate, 0.0);
        for (int32_t e = 0; e < (int32_t)c.n_expert; ++e)
            tsum[(size_t)rate[(size_t)e]] += share[(size_t)e];
        std::vector<size_t> tord(n_rate);
        for (size_t t = 0; t < n_rate; ++t) tord[t] = t;
        std::stable_sort(tord.begin(), tord.end(),
                         [&](size_t x, size_t y) { return tsum[x] > tsum[y]; });
        std::vector<int32_t> hot;
        hot.reserve((size_t)c.n_expert);
        for (size_t t : tord) {
            const size_t begin = hot.size();
            for (int32_t e = 0; e < (int32_t)c.n_expert; ++e)
                if ((size_t)rate[(size_t)e] == t) hot.push_back(e);
            std::stable_sort(hot.begin() + (long)begin, hot.end(), [&](int32_t a, int32_t d) {
                return share[(size_t)a] > share[(size_t)d];
            });
        }
        std::vector<std::vector<int32_t>> held((size_t)world);
        size_t next = 0;
        for (int r = g.attn_world; r < world; ++r)
            while ((int64_t)held[(size_t)r].size() < count[(size_t)r])
                held[(size_t)r].push_back(hot[next++]);
        auto pick_rank = [&](int64_t need) {
            int pick = -1;
            for (int r = 0; r < g.attn_world; ++r) {
                const int64_t have = (int64_t)held[(size_t)r].size();
                if (have + need > count[(size_t)r]) continue;
                if (pick < 0 || have * count[(size_t)pick] <
                                    (int64_t)held[(size_t)pick].size() * count[(size_t)r])
                    pick = r;
            }
            return pick;
        };
        for (; next < hot.size();) {
            const bool pair = n_rate >= 2 && next + 1 < hot.size() &&
                              rate[(size_t)hot[next]] == rate[(size_t)hot[next + 1]];
            int64_t take = pair ? 2 : 1;
            int pick = pick_rank(take);
            if (pick < 0 && take == 2) { take = 1; pick = pick_rank(1); }
            if (pick < 0) return RAD_E_INVAL;
            for (int64_t k = 0; k < take; ++k) held[(size_t)pick].push_back(hot[next++]);
        }
        if (m.ep_order.empty()) m.ep_order.assign((size_t)c.n_layer, {});
        std::vector<int32_t>& o = m.ep_order[(size_t)l];
        o.assign((size_t)c.n_expert, -1);
        for (int r = 0; r < world; ++r)
            for (size_t i = 0; i < held[(size_t)r].size(); ++i)
                o[(size_t)(base[(size_t)r] + (int64_t)i)] = held[(size_t)r][i];
        any = true;
    }
    if (lb_layers > 0 && m.g.rank == 0)
        fprintf(stderr, "radiance: deepseek41: ep balance on %d layers, profile moe_lb %.3f -> %.3f "
                        "(slowest rank / mean)\n",
                lb_layers, lb_before / lb_layers, lb_after / lb_layers);
    if (!any) m.ep_order.clear();
    return RAD_OK;
}

/* RADIANCE_DS41_ENGRAM_AHEAD=1: ngram_ids also hashes the prompt that follows a prefill chunk into
 * an `ahead` buffer (the kernel takes it at operand 10 and hashes `A` rows past the chunk's own,
 * with no state of its own), and the layer's gather walker reads those rows off the step path, so
 * the pages the next chunk gathers are already resident when it asks for them. A hint and nothing
 * more: no output depends on it, and with the flag off nothing is declared, issued or walked. Off
 * by default. */
static bool engram_ahead_on() {
    static const bool on = [] {
        const char* v = std::getenv("RADIANCE_DS41_ENGRAM_AHEAD");
        return v && *v && std::strcmp(v, "0") != 0;
    }();
    return on;
}

/* RADIANCE_DS41_ENGRAM_GATHER_AHEAD (default on; =0 turns it off): during chunk k, a helper thread
 * gathers chunk k+1's Engram rows into a persistent runtime buffer, using the ahead ids ngram_ids
 * already hashes for it. At chunk k+1 the host gather compares the chunk's ids with the ids the
 * helper used and, on an exact match, copies those rows instead of gathering them; on any mismatch
 * it gathers normally. The ids buffer and operand are the same ones engram_ahead_on declares, so
 * the runtime can find the ahead ids through the gather's ahead_buf param. Bit-exact by
 * construction. Read at declare() onto Model::gather_ahead. */
static bool engram_ids_ahead_on(const Model& m) { return engram_ahead_on() || m.gather_ahead; }

/* core/sched/batch.cpp's k_ahead_chunks: how many chunks of the following prompt RadBatch::n_ahead
 * may name, and so how many rows of ids an ahead buffer must have room for. */
static constexpr int64_t kAheadChunks = 2;

/* Whether the Engram projection is row-sharded over several ranks (Model::e_cols); a test clears it
 * for the replicated projection. */
static bool engram_split = true;

static int buffers(RadBuilder* b, Model& m) {
    auto& g = m.g;
    auto& nm = m.nm;
    const auto& c = m.c;
    const int64_t T = g.max_tok, D = c.n_embd, W = m.work;
    const int64_t HN = c.hc * D, HD = g.n_head * c.head_dim;
    m.rp.clear();
    auto db = [&](const char* n, uint32_t dt, std::initializer_list<int64_t> s,
                  int kind = RAD_BUF_TRANSIENT, int dom = RAD_DOMAIN_DEVICE) {
        const rad_buf h = decl_b(b, n, dt, s, kind, dom);
        int64_t pitch = 1;
        int i = 0;
        for (int64_t v : s)
            if (i++ > 0) pitch *= v;
        if ((size_t)h >= m.rp.size()) m.rp.resize((size_t)h + 1, 0);
        m.rp[(size_t)h] = pitch;
        return h;
    };
    auto bf = [&](const char* n, std::initializer_list<int64_t> s) {
        return db(nm.f("%s", n), RAD_BF16, s);
    };
    m.h0 = bf("streams", { T, HN });
    m.h1 = bf("streams_next", { T, HN });
    m.xcol = bf("collapsed", { T, D });
    m.xn = bf("normed", { T, D });
    m.pre_a = db(nm.f("pre_attn"), RAD_F32, { T, c.hc });
    m.pre_f = db(nm.f("pre_ffn"), RAD_F32, { T, c.hc });
    m.post = db(nm.f("post"), RAD_F32, { T, c.hc });
    m.comb = db(nm.f("comb"), RAD_F32, { T, c.hc * c.hc });
    const char* shard = std::getenv("RADIANCE_DS41_QKV_SHARD");
    if (shard && !std::strcmp(shard, "1") && g.wire_exact && (g.world == 4 || g.world == 6) &&
        m.aw == 4 && c.n_layer == 40 && D == 5120 && c.q_lora == 1280 && c.head_dim == 512) {
        const auto n = std::min<int64_t>(T, 6);
        m.qkv_slice = bf("qkv_slice", { n, 448 });
        m.qkv_all = bf("qkv_all", { n, 448 * g.world });
        if (!m.qkv_slice || !m.qkv_all) return RAD_E_INVAL;
    }
    m.qr = bf("q_lora", { T, c.q_lora });
    m.qrn = bf("q_lora_normed", { T, c.q_lora });
    m.q = bf("q", { T, HD });
    m.kv = bf("window_kv", { T, c.head_dim });
    m.kvn = bf("window_kv_normed", { T, c.head_dim });
    m.o = bf("attn_o", { T, HD });
    m.oa = bf("attn_o_lora", { T, m.gr * c.o_rank });
    m.attn_out = bf("attn_out", { T, D });
    m.kvs = db(nm.f("comp_kv_score"), RAD_F32, { T, 2 * c.head_dim });
    m.stage = db(nm.f("comp_stage"), RAD_F32, { 2 * W, 2 * c.head_dim });
    m.page = db(nm.f("comp_page"), RAD_I32, { W });
    m.bpos = db(nm.f("comp_bpos"), RAD_I32, { W });
    m.nc = db(nm.f("comp_nc"), RAD_I32, { g.max_seqs });
    const int64_t LR = std::max(T, W);
    m.pooled = bf("comp_pooled", { LR, c.head_dim });
    m.lat = bf("comp_latent", { LR, c.head_dim });
    m.latn = bf("comp_latent_normed", { LR, c.head_dim });
    m.ik = bf("index_k", { LR, c.idim });
    m.ikn = bf("index_k_normed", { LR, c.idim });
    m.iq = bf("index_q", { T, c.ih * c.idim });
    m.iw = bf("index_w", { T, c.ih });
    m.score = db(nm.f("index_score"), RAD_F32, { m.irows, m.cmax });
    if (m.kwords > 0) m.keep = db(nm.f("index_keep"), RAD_I32, { T, m.kwords });
    /* A gather moves up to 2 MiB per rank. Its first aw shards hold the selected
     * indices in token order. Any further shards are padding from ranks without
     * attention. A second gather can overwrite that padding. */
    int64_t extra = 0;
    if (m.split_index && g.wire_exact &&
        (g.world == 4 || g.world == 6) && m.aw == 4 && c.itopk == 512) {
        const int64_t part = std::min<int64_t>(1024, (T + 3) / 4);
        m.sel_part = db(nm.f("index_sel_part"), RAD_I32, { part, c.itopk });
        if (!m.sel_part) return RAD_E_INVAL;
        extra = (g.world - m.aw) * part;
    }
    m.sel = db(nm.f("index_sel"), RAD_I32, { T + extra, c.itopk });
    /* Attention-zero ranks never read either table, including in DSpark. */
    if (!m.zero) {
        m.cs_a = db(nm.f("rope_window"), RAD_F32, { g.max_ctx, c.rope }, RAD_BUF_PERSIST);
        m.cs_b = db(nm.f("rope_compressed"), RAD_F32, { g.max_ctx, c.rope }, RAD_BUF_PERSIST);
    }
    if (!c.ple.empty()) {
        m.ctok = db(nm.f("engram_tokens"), RAD_I32,
                    { engram_ids_ahead_on(m) ? T * (1 + kAheadChunks) : T });
        /* The gathered rows are host domain, as rad_block_ple.h's: a host gather (the table on the
         * disk or RAM tier) whose operands are all host-arena buffers joins on the last device op
         * that touched the host arena, where a device-domain operand drains the stream
         * (core/runtime/issue.cpp). A cast copies them onto the card for the GEMM, which reads
         * each row band once per column block. */
        m.emb = db(nm.f("engram_rows"), RAD_BF16, { T, c.ple_heads * c.ple_dim },
                   RAD_BUF_TRANSIENT, RAD_DOMAIN_HOST);
        m.embd = bf("engram_rows_dev", { T, c.ple_heads * c.ple_dim });
        /* Each column is the same dot product on the same kernel (the GGML forms sum a column over K
         * alone, whatever the row count), and the gather moves bytes, so every value is the
         * replicated projection's. The gather interleaves the same count of whole 16-byte words
         * from each rank; rounded up, the blocks are in 16s, as a dense IQR GEMM takes rows.
         * Only a one-token step splits: there the GEMM is bound by the weight's bytes, and reading a
         * block of its rows saves more than gathering one row costs. A wider step reuses each weight
         * row across its rows while the gather grows with them (split at every step, an 8K-token
         * prefill over three ranks ran 2% slower), so it keeps the replicated weight, and each rank
         * holds its block of rows besides: 1 / world of the weight more. */
        const int64_t E = (c.hc + 1) * D, R = m.g.world;
        m.e_cols = m.e_n = 0;
        if (engram_split && R > 1) {
            const int64_t cols = E % R == 0 && (E / R * 2) % 16 == 0 ? E / R : ((E + R - 1) / R + 15) / 16 * 16;
            if (E - (R - 1) * cols > 0) {
                m.e_cols = cols;
                m.e_n = std::min(cols, E - m.g.rank * cols);
            }
        }
        m.ekv = bf("engram_kv", { T, m.e_cols ? R * m.e_cols : E });
        if (m.e_cols) m.ekv_part = bf("engram_kv_part", { 1, m.e_cols });
    }
    /* The routed FFN's wires (rad_block_moe_q.h), bf16 throughout. */
    /* bf16 linears: each ActQ carries only its activation (`x`); the plugin norms the FFN input
     * itself (MoeQ's external-input form) and the block leaves its delta in `act.x`. */
    m.act.x = bf("ffn_normed", { T, D });
    /* The shared expert's input pair is independent of the dense projections' pairs. */
    const int64_t QK = D;
    m.iqr_q8 = db(nm.f("iqr_q8"), RAD_I8, { T, QK });
    m.iqr_s8 = db(nm.f("iqr_s8"), RAD_F32, { T, scale_groups(QK) });
    /* The shared expert's input is the same normed activation; its own quantiser writes the pair. */
    m.act.q8 = m.iqr_q8;
    m.act.s8 = m.iqr_s8;
    if (m.qkv_multi && !m.zero) {
        const int64_t QR = std::max(LR, m.dsp.on ? m.dsp.Q : (int64_t)0);
        const int64_t qmr = std::max<int64_t>(1, std::min<int64_t>(QR, 16));
        const int64_t qmt = std::max<int64_t>(1, std::min<int64_t>(T, 16));
        m.qm_q8_d = db(nm.f("qm_q8_d"), RAD_I8, { qmr, D });
        m.qm_s8_d = db(nm.f("qm_s8_d"), RAD_F32, { qmr, scale_groups(D) });
        m.qm_q8_ql = db(nm.f("qm_q8_ql"), RAD_I8, { qmt, c.q_lora });
        m.qm_s8_ql = db(nm.f("qm_s8_ql"), RAD_F32, { qmt, scale_groups(c.q_lora) });
    }
    if (m.moe_cfg0.expert_mx) {
        m.act.group = RAD_MX_GROUP;
        m.act.q = db(nm.f("ffn_normed.q"), RAD_F8E4M3, { T, D });
        m.act.s = db(nm.f("ffn_normed.s"), RAD_F32, { T, D / RAD_MX_GROUP });
    }
    auto& mw = m.mw;
    mw.x = m.xcol;
    mw.h = m.act;
    if (moe_int8_arm(m.moe_cfg0)) {
        mw.hr.q8 = db(nm.f("ffn_rot_q8"), RAD_I8, { T, D });
        mw.hr.s8 = db(nm.f("ffn_rot_s8"), RAD_F32, { T, scale_groups(D) });
        mw.hr.g8 = RAD_SCALE_GROUP;
        mw.hr.q8_fed = mw.hr.q8_rot = true;
    } else if (m.moe_cfg0.expert_rot) {
        mw.hr.q = db(nm.f("ffn_rot.q"), RAD_F8E4M3, { T, D });
        mw.hr.s = db(nm.f("ffn_rot.s"), RAD_F32, { T, scale_groups(D) });
    }
    mw.logits = db(nm.f("router_logits"), RAD_F32, { T, c.n_expert });
    mw.ids = db(nm.f("expert_ids"), RAD_I32, { T, c.top_k });
    mw.ew = db(nm.f("expert_weights"), RAD_F32, { T, c.top_k });
    mw.eoff = db(nm.f("expert_offsets"), RAD_I32, { c.n_expert + 1 });
    if ((m.trim & kTrimRouteTable) && !m.dsp.on) {
        /* The model's routing table (rad_route_table): each layer's router writes its own row at
         * the model's expert count, so its report copies nothing. Not with the drafter, whose
         * stages report as layers past the trunk from a wire of their own. */
        mw.ecnt = db(nm.f("expert_counts"), RAD_I32, { c.n_layer, c.n_expert },
                     RAD_BUF_PERSIST);
        DS_TRY(rad_route_table(b, mw.ecnt));
        mw.ecnt_pitch = c.n_expert;
    } else {
        /* Persistent, not transient: the routing counts are what the file stager reads at each routed
         * layer's first expert op (Ctx::route_counts_device), and a transient buffer moves with the
         * arena level and shares its bytes by liveness (no declared op reads it after the experts), so
         * the core refuses it and the stager reads every routed layer's file-tier experts whole on
         * every step -- on DeepSeek-V4.1 IQ3_XXS at tp 2 the whole 48.7 GiB a rank on disk per decode
         * step instead of the experts the step routes. One buffer every layer's router rewrites, read
         * at each layer's trigger in stream order, as glm5next shares its own. */
        mw.ecnt = db(nm.f("expert_counts"), RAD_I32, { c.n_expert }, RAD_BUF_PERSIST);
    }
    mw.sorted = db(nm.f("expert_sorted"), RAD_I32, { T * c.top_k });
    mw.egu = bf("expert_gate_up", { T * c.top_k, 2 * c.n_ff });
    mw.eff.x = bf("expert_ff", { T * c.top_k, c.n_ff });
    if (moe_int8_arm(m.moe_cfg0)) {
        mw.eff.q8 = db(nm.f("expert_ff.q8"), RAD_I8, { T * c.top_k, c.n_ff });
        mw.eff.s8 = db(nm.f("expert_ff.s8"), RAD_F32, { T * c.top_k, scale_groups(c.n_ff) });
        mw.eff.g8 = RAD_SCALE_GROUP;
        mw.eff.q8_fed = mw.eff.q8_rot = true;
    } else if (m.moe_cfg0.expert_mx) {
        mw.eff.group = RAD_MX_GROUP;
        mw.eff.q = db(nm.f("expert_ff.q"), RAD_F8E4M3, { T * c.top_k, c.n_ff });
        mw.eff.s = db(nm.f("expert_ff.s"), RAD_F32, { T * c.top_k, c.n_ff / RAD_MX_GROUP });
    } else if (!m.moe_cfg0.expert_bf16 && !m.moe_cfg0.expert_ggml) {
        mw.eff.q = db(nm.f("expert_ff.q"), RAD_F8E4M3, { T * c.top_k, c.n_ff });
        mw.eff.s = db(nm.f("expert_ff.s"), RAD_F32, { T * c.top_k, scale_groups(c.n_ff) });
    }
    mw.edn = bf("expert_down", { T * c.top_k, D });
    /* the shared expert: this rank's width; none where its slice is empty (shared_slice) */
    if (g.n_ff > 0) {
        mw.sgu = bf("shared_gate_up", { T, 2 * g.n_ff });
        mw.sff.x = bf("shared_ff", { T, g.n_ff });
        mw.sff.q8 = db(nm.f("shared_ff.q8"), RAD_I8, { T, g.n_ff });
        mw.sff.s8 = db(nm.f("shared_ff.s8"), RAD_F32, { T, scale_groups(g.n_ff) });
    }
    mw.sout = bf("shared_out", { T, D });
    mw.sgate = bf("shared_one", { T, 1 });
    m.final_hidden = db(nm.f("final_hidden"), RAD_BF16, { T, D }, RAD_BUF_PERSIST);
    m.logit_input = bf("logit_input", { g.max_logit_rows, D });
    m.logits = db(nm.f("logits"), RAD_F32, { g.max_logit_rows, g.n_vocab });
    return rad_declare_logits(b, m.logits);
}

/* The caches. The window holds the whole rotated latent per slot (K then V halves); a compressed or
 * index group holds one entry a block of `ratio` slots (entry_store fixes the block size); the
 * compressor's tail is a per-sequence ring of r + max_spec f32 rows. Declared identically on every
 * rank (an attention-zero rank zeroes them). */
static rad_kvgroup win_group(RadBuilder* b, Model& m) {
    RadKVGroupDecl d{};
    d.kind = RAD_KV_WINDOW;
    d.dtype = m.packed_window ? RAD_F8E4M3 : RAD_BF16;
    d.window = m.c.window + m.g.max_spec;
    d.n_head_kv = 1;
    d.head_dim = m.packed_window ? rad_kvf_bytes(RAD_KVF_E4M3_UE8M0_32, m.c.head_dim) / 2
                                 : m.c.head_dim / 2;
    return rad_decl_kv_group(b, m.nm.f("kv_window"), &d);
}
static rad_kvgroup tail_group(RadBuilder* b, Model& m, int64_t r) {
    RadKVGroupDecl d{};
    d.kind = RAD_KV_LINEAR;
    d.dtype = RAD_F32;
    d.n_head_kv = 1;
    d.state_dim[0] = r + m.g.max_spec;
    d.state_dim[1] = 2 * m.c.head_dim;
    return rad_decl_kv_group(b, m.nm.f("kv_comp_tail_r%lld", (long long)r), &d);
}
/* An entry format `kvf` (rad_kv_fp8.h) for a group of n values one entry a block of r slots: kvf
 * when its bytes fill the r slots' K and V halves evenly, else 0 (bf16). */
static int kv_fmt(int kvf, int64_t n, int64_t r) {
    if (kvf <= 0 || r < 1) return 0;
    const int64_t e = rad_kvf_bytes(kvf, n);
    return e % (2 * r) == 0 ? kvf : 0;
}
static const char* kv_fmt_name(int kvf) {
    if (kvf == RAD_KVF_E2M1_E4M3_16) return "e2m1_e4m3_16";
    if (kvf == RAD_KVF_E2M1_UE8M0_32) return "e2m1_ue8m0_32";
    return kvf == RAD_KVF_E4M3_E4M3_16 ? "e4m3_e4m3_16" : (kvf == RAD_KVF_E4M3_UE8M0_32 ? "e4m3_ue8m0_32" : nullptr);
}
/* A compressed or index group: bf16 rows of n values, or (kvf) E4M3 rows of the entry's bytes. */
static rad_kvgroup full_group(RadBuilder* b, Model& m, const char* fmt, int64_t n, int64_t r, int kvf) {
    RadKVGroupDecl d{};
    d.kind = RAD_KV_FULL;
    d.dtype = kvf ? RAD_F8E4M3 : RAD_BF16;
    d.n_head_kv = 1;
    d.head_dim = (kvf ? rad_kvf_bytes(kvf, n) : n) / r / 2;
    return rad_decl_kv_group(b, m.nm.f(fmt, (long long)r), &d);
}

/* The routed FFN's checkpoint tensors at (absolute) layer `l`: a GGUF's stacks (ffn_gate_exps,
 * ffn_up_exps, ffn_down_exps, each [n_expert, ...]), or the release's experts one by one
 * (`<layer>.ffn.experts.<e>.w1/w3/w2`, gate/up/down as model.py's Expert names them). */
static void moe_names(Model& m, int l, MoeQ::Src* s) {
    auto& nm = m.nm;
    s->router = ckpt_name(nm.f("blk.%d.ffn_gate_inp.weight", l));
    s->router_bias = ckpt_name(nm.f("blk.%d.exp_probs_b.bias", l));
    s->router_bias_vl = !m.vl ? nullptr
        : m.release ? (l < m.c.n_layer ? nm.ckpt("layers.%d.ffn.gate.bias_vl", l)
                                       : nm.ckpt("mtp.%d.ffn.gate.bias_vl", l - (int)m.c.n_layer))
                    : ckpt_name(nm.f("blk.%d.exp_probs_b_vl.bias", l));
    s->shared_mlp_gate = ckpt_name(nm.f("blk.%d.ffn_gate_shexp.weight", l));
    s->shared_mlp_up = ckpt_name(nm.f("blk.%d.ffn_up_shexp.weight", l));
    s->shared_mlp_down = ckpt_name(nm.f("blk.%d.ffn_down_shexp.weight", l));
    if (m.release) {
        s->experts = l < m.c.n_layer ? nm.ckpt("layers.%d.ffn.experts", l)
                                     : nm.ckpt("mtp.%d.ffn.experts", l - (int)m.c.n_layer);
        s->expert_gate = "w1";
        s->expert_up = "w3";
        s->expert_down = "w2";
        return;
    }
    s->experts_gate = nm.f("blk.%d.ffn_gate_exps.weight", l);
    s->experts_up = nm.f("blk.%d.ffn_up_exps.weight", l);
    s->experts_down = nm.f("blk.%d.ffn_down_exps.weight", l);
}

/* RADIANCE_DS41_ENGRAM_ASYNC=1: the engram gather's host read-ahead leaves the lane (core runtime,
 * kTapeFlush and TapeHost::async in runtime/ctx.h). The ids op of the last engram layer asks for a
 * submission boundary, so a play posts the pre-gather stretch there and runs both gathers -- same
 * join, same read-ahead over the same rows, same kernel into the same buffer -- on a thread under
 * the dispatches of layers 0 and up instead of stalling an empty lane at seq 55. Off by default;
 * with it on the tokens, the logprobs and the step's output bytes are unchanged. */
static bool engram_async_on() {
    static const bool on = [] {
        const char* v = std::getenv("RADIANCE_DS41_ENGRAM_ASYNC");
        return v && *v && std::strcmp(v, "0") != 0;
    }();
    return on;
}

/* ------------------------------------------------------------------ one layer */
/* The participation test must be identical on every rank: even ranks
 * without attention heads issue the gather, contributing zero padding. */
static bool qkv_verify(const RadBatch* b) {
    const auto n = b->n_tok;
    return b->phase == RAD_PHASE_DECODE && !b->draft_pass && (n == 3 || n == 6) &&
           b->n_seq == 1 && b->n_seq_decode == 1 && b->n_tok_decode == n && b->n_out == n &&
           b->n_spec == n - 1 && !b->spec_parent && !b->n_bidi && !b->n_mm_rows && !b->vl_mask &&
           !b->gen && !b->score_only && !b->control_vector && !b->lora_slot && !b->n_plugin_words &&
           !b->enc_n_patch && !b->enc && !b->n_checkpoints && !b->ckpt_cut;
}

static int qkv_ops(RadBuilder* b, Model& m, Layer& L) {
    if (!m.qkv_slice || L.l < 3) return RAD_OK;
    const auto n = std::min<int64_t>(m.g.max_tok, 6);
    if (m.zero) {
        L.qkv_part = op(b, "fill", { RAD_RANGE("M", 1, n), RAD_INT("n", 448),
                                    RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0) },
                        {}, {}, { m.qkv_slice });
    } else {
        if (m.wty.count(L.wq_a) || m.wsc.count(L.wq_a) || m.wty.count(L.wkv) || m.wsc.count(L.wkv))
            return RAD_E_UNSUPPORTED;
        L.qkv_part = fused(b, "ds41_qkv_slice", { RAD_RANGE("M", 1, n), RAD_STR("dtype", "bf16") },
                           { L.wq_a, L.wkv }, { m.xn }, { m.qkv_slice });
    }
    L.qkv_gather = op(b, "all_gather", { RAD_INT("world_size", m.g.world),
                       RAD_RANGE("numel", 448, 448 * n), RAD_STR("dtype", "bf16"), RAD_INT("row", 448) },
                      {}, { m.qkv_slice }, { m.qkv_all });
    if (!L.qkv_part || !L.qkv_gather) return RAD_E_UNSUPPORTED;
    if (!m.zero) {
        auto copy = [&](int cols, rad_buf out) {
            return op(b, "cast", { RAD_RANGE("M", 1, n), RAD_INT("n", cols),
                                  RAD_STR("from", "bf16"), RAD_STR("to", "bf16") },
                      {}, { m.qkv_all }, { out });
        };
        L.qkv_q = copy(1280, m.qr);
        L.qkv_kv = copy(512, m.kv);
        if (!L.qkv_q || !L.qkv_kv) return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

// The router is replicated. Build the same label permutation on every rank,
// then hand just the local interval to the expert loader. Equal splits can
// deal each rate evenly. With uneven splits, preserve rank ownership.
static int expert_labels(RadBuilder* b, Names& nm, int l, Layer& L, MoeQ::Config& cfg,
                         int world, bool draft, const std::vector<int32_t>* local_order = nullptr) {
    std::vector<int> rate;
    const int64_t n = cfg.n_expert_all;
    DS_TRY(MoeQ::rate_groups(b, nm, l, n, &rate));
    if (*std::max_element(rate.begin(), rate.end()) == 0) return RAD_OK;
    auto& ids = L.expert_order;
    ids.resize(n);
    for (int64_t i = 0; i < n; ++i) ids[i] = (int32_t)i;
    std::map<int, std::vector<int32_t>> groups;
    for (auto id : ids) groups[rate[id]].push_back(id);
    bool deal = !draft && n % world == 0;
    for (const auto& group : groups)
        if (group.second.size() % (2 * world)) deal = false;
    if (deal) {
        auto dst = ids.begin();
        for (int rank = 0; rank < world; ++rank)
            for (const auto& group : groups) {
                const auto len = group.second.size() / world;
                const auto first = group.second.begin() + rank * len;
                dst = std::copy_n(first, len, dst);
            }
    } else if (!draft && local_order && local_order->size() == (size_t)n) {
        ids = *local_order;
    } else {
        const int64_t per = (n / world) & ~int64_t(1);
        int64_t start = 0;
        for (int rank = 0; rank < world; ++rank) {
            const int64_t len = draft ? per + (rank * 2 < n - per * world ? 2 : 0)
                                      : n / world;
            std::stable_sort(ids.begin() + start, ids.begin() + start + len,
                             [&](int32_t i, int32_t j) { return rate[i] < rate[j]; });
            start += len;
        }
    }
    cfg.expert_ids = ids.data() + cfg.expert_base;
    cfg.probed_expert = cfg.expert_ids[0];
    return RAD_OK;
}

// DeepSeek's residual stream is BF16. A quantised expert needs its
// own activation pair, even when all the surrounding linears use BF16.
static int declare_experts(RadBuilder* b, Model& m, Layer& L, int l, MoeQ::Src& src,
                           MoeQ::Wire& w, bool draft) {
    auto& cfg = src.cfg;
    auto& nm = m.nm;
    const auto& g = m.g;
    const char* opt = std::getenv("RADIANCE_DS41_EXPERT_RATES");
    // Inspect checkpoint metadata before choosing a producer. Trunk and draft
    // may have different encodings. Probe the same checkpoint ID on every rank.
    bool enabled = opt && !std::strcmp(opt, "1");
    if (!opt && !cfg.calib && (draft || !m.custom_split)) {
        RadEncoding enc{};
        if (weight_enc(b, nm.f("blk.%d.ffn_gate_up_exps.0.weight", l), &enc)) {
            const auto* codes = rad_enc_plane(&enc, "codes");
            enabled = rad_enc_is(&enc, "trellis") ||
                      (rad_enc_is(&enc, "affine") && codes &&
                       (codes->dtype == RAD_FP4E2M1 || codes->dtype == RAD_I8));
        }
        if (!draft && !m.trunk_order.empty()) enabled = true;
    }
    if (enabled) {
        if (!draft && m.custom_split) return RAD_E_UNSUPPORTED;
        if (cfg.calib) return RAD_E_UNSUPPORTED;
        if (!draft && !m.trunk_order.empty()) {
            const auto first = m.trunk_order.begin() + l * cfg.n_expert_all;
            L.expert_order.assign(first, first + cfg.n_expert_all);
            cfg.expert_ids = L.expert_order.data() + cfg.expert_base;
            cfg.probed_expert = cfg.expert_ids[0];
        } else {
            const std::vector<int32_t>* local = ((size_t)l < m.ep_order.size() && !m.ep_order[(size_t)l].empty())
                                                    ? &m.ep_order[(size_t)l]
                                                    : nullptr;
            DS_TRY(expert_labels(b, nm, l, L, cfg, g.world, draft, local));
        }
        cfg.allow_mxfp4 = 1;
    }
    if (!draft && l == 0 && m.moe_cfg0.probed_layer == 0)
        copy_probed_moe(m.moe_cfg0, &cfg);
    else if (draft && l == m.dsp.base && m.dsp.moe_cfg0.probed_layer == m.dsp.base)
        copy_probed_moe(m.dsp.moe_cfg0, &cfg);
    else
        DS_TRY(MoeQ::probe(b, nm, l, src, &cfg));
    if (enabled) {
        Geom gx = g;
        gx.w_bf16 = false;
        const char* tag = draft ? "dspark_moe" : "moe";
        const int64_t rows = cfg.rows;
        const bool i8 = cfg.expert_iqr || cfg.expert_i8;
        if (i8 || cfg.expert_mx) {
            cfg.quantize_expert_input = 1;
            ActQ& input = i8 ? w.hr : w.h;
            if (cfg.expert_mx) {
                input.group = w.eff.group = RAD_MX_GROUP;
                input.ue8m0 = w.eff.ue8m0 = true;
            }
            if (!(i8 ? input.q8 : input.q)) {
                DS_TRY(input.declare_qs(b, nm, gx, nm.f("%s_input", tag), g.n_embd,
                                        rows, i8, !i8));
                DS_TRY(w.eff.declare_qs(b, nm, gx, nm.f("%s_ff", tag), cfg.n_ff_exp,
                                        rows * cfg.top_k, i8, !i8));
            }
            input.q8_fed = input.q8_rot = w.eff.q8_fed = w.eff.q8_rot = i8;
        }
        if (g.n_ff > 0) {
            DS_TRY(L.moe.sh_gate_up.probe(b, nm, g, nm.f("blk.%d.ffn_gate_up_shexp", l),
                                          {src.shared_mlp_gate, src.shared_mlp_up}));
            DS_TRY(L.moe.sh_down.probe(b, nm, g, nm.f("blk.%d.ffn_down_shexp", l),
                                       {src.shared_mlp_down}));
            auto shared = [&](ActQ& input, int64_t width, const char* part, const LinearQ& linear) {
                if (!linear.probed_i8) return int(RAD_OK);
                const auto block = linear.probed_g8;
                if (!block || width % block) return int(RAD_E_DTYPE);
                if (input.q8) return int(input.g8 == block ? RAD_OK : RAD_E_DTYPE);
                return input.declare_qs(b, nm, gx, nm.f("%s_%s", tag, part), width,
                                        rows, true, false, block);
            };
            DS_TRY(shared(w.h, g.n_embd, "shared_in", L.moe.sh_gate_up));
            DS_TRY(shared(w.sff, g.n_ff, "shared_ff", L.moe.sh_down));
        }
    }
    if (cfg.expert_mx) {
        L.quant_f = decl_quant_act_ex(b, "quant_act_fp8", cfg.rows, g.n_embd, w.h.group, "bf16", true,
                                      w.h.x, w.h.q, w.h.s);
        if (!L.quant_f) return RAD_E_INVAL;
    }
    DS_TRY(L.moe.declare(b, nm, g, l, w, src, false, false));
    if (!L.expert_order.empty()) {
        const auto& r = L.moe.glm_router;
        for (rad_weight weight : {r.projection, r.correction, r.correction_vl_w})
            if (weight)
                DS_TRY(rad_weight_row_order(b, weight, L.expert_order.data(), cfg.n_expert_all));
    }
    return RAD_OK;
}
static int layer(RadBuilder* b, Model& m, Layer& L, int l) {
    auto& g = m.g;
    auto& nm = m.nm;
    const auto& c = m.c;
    const int64_t T = g.max_tok, D = c.n_embd, HD = g.n_head * c.head_dim, W = m.work;
    const int64_t hd = c.head_dim, mix = c.hc * (c.hc + 2);
    const auto grp = grp_layer(l);
    L.l = l;
    L.r = c.ratio[(size_t)l];
    L.src = c.is_src(l);
    L.idx = c.is_idx(l);
    auto w = [&](const char* fmt, uint32_t dt, std::initializer_list<int64_t> shape) {
        return wt(b, nm.f(fmt, l), dt, shape, grp);
    };

    /* ---- Engram, on the streams in front of the block */
    const int pi = c.ple_index(l);
    if (pi >= 0) {
        const int64_t H = c.ple_heads;
        /* The hash constants: GGUF metadata arrays (llama.cpp's converter computes them), or the
         * release's, which the core derives from its config.json and tokenizer as
         * inference/engram.py does at load (core/format/engram.h). One layout either way. */
        const char* tab = m.release ? "engram." : "deepseek41.ple.";
        /* The GGUF carries these three as flattened arrays (one row a bucket a layer); the
         * release lays one layer's values in the row at its own index, so the piece is one row
         * (the declared weight's own shape), not the ngram/heads of rows the GGUF packs. */
        const int mult0 = m.release ? (int)pi : (int)(pi * c.ngram);
        const int64_t multn = m.release ? 1 : c.ngram;
        const int head0 = m.release ? (int)pi : (int)(pi * H);
        const int64_t headn = m.release ? 1 : H;
        DS_TRY(map_rows(b, nm.f("blk.%d.engram_mult", l),
                        { { nm.ckpt("%slayer_multipliers", tab), mult0, multn } }));
        DS_TRY(map_rows(b, nm.f("blk.%d.engram_vsz", l),
                        { { nm.ckpt("%shead_vocab_sizes", tab), head0, headn } }));
        DS_TRY(map_rows(b, nm.f("blk.%d.engram_off", l),
                        { { nm.ckpt("%shead_offsets", tab), head0, headn } }));
        L.e_mult = decl_w(b, nm.f("blk.%d.engram_mult", l), RAD_I64, { c.ngram },
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        L.e_vsz = decl_w(b, nm.f("blk.%d.engram_vsz", l), RAD_I64, { H }, RAD_ACCESS_PER_TOKEN,
                         RAD_SHARD_NONE, grp);
        L.e_off = decl_w(b, nm.f("blk.%d.engram_off", l), RAD_I64, { H }, RAD_ACCESS_PER_TOKEN,
                         RAD_SHARD_NONE, grp);
        L.e_kv = lw(b, m, nm.f("blk.%d.engram_kv.weight", l), (c.hc + 1) * D, H * c.ple_dim, grp);
        if (m.e_cols) {
            /* The same weight again, as this rank's block of rows (Model::e_cols). */
            const int64_t lo = m.g.rank * m.e_cols;
            L.e_kv_rows = lw(b, m, nm.f("blk.%d.engram_kv_rows.weight", l), m.e_n, H * c.ple_dim, grp,
                             RAD_SHARD_ROW, lo, lo + m.e_n, false, RAD_ACCESS_PER_TOKEN,
                             nm.f("blk.%d.engram_kv.weight", l));
            if (!L.e_kv_rows) return RAD_E_INVAL;
        }
        if (m.release) {
            /* The release ships the gate as two factors, k_weight and q_weight, that the model only
             * multiplies (model.py Engram): one gain, as llama.cpp's converter folds it. */
            const char* gn = nm.f("blk.%d.engram_gate.weight", l);
            DS_TRY(map_mul(b, gn, nm.ckpt("layers.%d.engram.q_weight", l),
                           nm.ckpt("layers.%d.engram.k_weight", l)));
            L.e_gate = decl_w(b, gn, RAD_F32, { c.hc * D }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        } else {
            L.e_gate = w("blk.%d.engram_gate.weight", RAD_F32, { c.hc * D });
        }
        if (!m.tok) {
            RadKVGroupDecl d{};
            d.kind = RAD_KV_CONV;
            d.dtype = RAD_I32;
            d.conv_width = c.ngram;
            d.n_head_kv = 1;
            d.head_dim = 1;
            m.tok = rad_decl_kv_group(b, nm.f("kv_engram_tokens"), &d);
            if (!m.tok) return RAD_E_INVAL;
        }
        DS_TRY(rad_bind_layer_kv(b, l, m.tok));
        /* Host domain, like the rows (see m.emb), and persistent rather than liveness-shared:
         * liveness runs over the declared op order, and step() writes these ids before the first
         * block, far ahead of this layer's gather. */
        L.ids = decl_b(b, nm.f("blk.%d.engram_ids", l), RAD_I32, { T, H }, RAD_BUF_PERSIST,
                       RAD_DOMAIN_HOST);
        /* One chunk's worth past this one, room for the two the core may name (kAheadChunks). Its
         * rows are the next chunk's gather, and the walker reads them, so it lives as long as the
         * ids do and on the host side of the arena. */
        const bool ids_ahead = engram_ids_ahead_on(m);
        if (ids_ahead)
            L.ids_ahead = decl_b(b, nm.f("blk.%d.engram_ahead", l), RAD_I32, { kAheadChunks * T, H },
                                 RAD_BUF_PERSIST, RAD_DOMAIN_HOST);
        std::vector<RadParam> eid_p{ RAD_RANGE("M", 1, ids_ahead ? T * (1 + kAheadChunks) : T),
                                     RAD_INT("heads", H),
                                     RAD_INT("ngram", c.ngram), RAD_INT("eos", c.pad) };
        /* The last engram layer's ids are the last device op of the step's opening loop, so the cut
         * they ask for is the one that leaves both layers' ids behind it and the gathers in front
         * (engram_async_on above). */
        if (engram_async_on() && c.ple_index(l + 1) < 0)
            eid_p.push_back(RAD_STR("tape_flush", "1"));
        /* The ahead buffer this layer hashes into, so the runtime knows how many ids there are to
         * walk when the gather issues (RowPrefetch::ahead_rows). */
        if (ids_ahead) eid_p.push_back(RAD_INT("ahead_buf", (int64_t)L.ids_ahead));
        L.e_ids = op(b, "ngram_ids", eid_p, { L.e_mult, L.e_vsz, L.e_off }, { m.ctok },
                     ids_ahead ? std::initializer_list<rad_buf>{ L.ids, L.ids_ahead }
                               : std::initializer_list<rad_buf>{ L.ids });
        std::vector<RadParam> emb_base{ RAD_RANGE("M", 1, T * H), RAD_INT("n_embd", c.ple_dim),
                                        RAD_INT("n_vocab", c.ple_rows) };
        if (engram_async_on()) emb_base.push_back(RAD_STR("host_async", "1"));
        /* The ahead ids name the gather's table, so the walker needs this layer's buffer, not just a
         * row list: it goes in as a param the runtime reads as a buffer handle and walks off the
         * step path (core/runtime/issue.cpp, RowPrefetch::ahead_buf). A hint: the gather itself never
         * reads it, so no operand and no schema changes. */
        if (ids_ahead) emb_base.push_back(RAD_INT("ahead_buf", (int64_t)L.ids_ahead));
        /* Asynchronous, every Engram layer's gather starts at the one flush and writes while the
         * blocks before its own run: into m.emb, the second layer's rows would land on the first's
         * before the first layer's cast had read them, and a liveness-shared buffer could be
         * another op's scratch at that point. So each layer gets its own, persistent. */
        if (engram_async_on())
            L.emb = decl_b(b, nm.f("blk.%d.engram_rows", l), RAD_BF16, { T, H * c.ple_dim },
                           RAD_BUF_PERSIST, RAD_DOMAIN_HOST);
        const rad_buf rows = L.emb ? L.emb : m.emb;
        if (m.ple_group > 0 && m.ple_tab) {
            std::vector<RadParam> p = emb_base;
            p.push_back(RAD_INT("group", m.ple_group));
            p.push_back(RAD_STR("dtype", "bf16"));
            L.e_emb = op(b, "embed_lookup_planes", p, { m.ple_codes, m.ple_scale, m.ple_tab },
                         { L.ids },
                         { rows });
        } else if (m.ple_group > 0) {
            std::vector<RadParam> p = emb_base;
            p.push_back(RAD_INT("group", m.ple_group));
            p.push_back(RAD_STR("dtype", "bf16"));
            L.e_emb = op(b, "embed_lookup_planes", p, { m.ple_codes, m.ple_scale },
                         { L.ids },
                         { rows });
        } else {
            std::vector<RadParam> p = emb_base;
            p.push_back(RAD_STR("dtype", "bf16"));
            L.e_emb = op(b, "embed_lookup", p, { m.ple_table }, { L.ids }, { rows });
        }
        L.e_copy = op(b, "cast",
                      { RAD_RANGE("M", 1, T), RAD_INT("n", H * c.ple_dim), RAD_STR("from", "bf16"),
                        RAD_STR("to", "bf16") },
                      {}, { rows }, { m.embd });
        L.e_gemm = linear(b, m, T, L.e_kv, (c.hc + 1) * D, H * c.ple_dim, m.embd, m.ekv);
        if (m.e_cols) {
            L.e_gemm1 = linear(b, m, 1, L.e_kv_rows, m.e_n, H * c.ple_dim, m.embd, m.ekv_part);
            L.e_gath = op(b, "all_gather",
                          { RAD_INT("world_size", m.g.world), RAD_RANGE("numel", m.e_cols, m.e_cols),
                            RAD_STR("dtype", "bf16"), RAD_INT("row", m.e_cols) },
                          {}, { m.ekv_part }, { m.ekv });
            if (!L.e_gemm1 || !L.e_gath) return RAD_E_INVAL;
        }
        L.e_gate_op = op(b, "stream_gate_add",
                         { RAD_RANGE("M", 1, T), RAD_INT("n", D), RAD_INT("hc", c.hc),
                           RAD_F64("eps", c.eps), RAD_F64("gate_eps", 1e-6),
                           RAD_STR("dtype", "bf16") },
                         { L.e_gate }, { m.h0, m.ekv }, { m.h1 });
        /* The block reads the streams from h0: the gated streams go back there. */
        L.e_back = op(b, "cast",
                      { RAD_RANGE("M", 1, T), RAD_INT("n", c.hc * D), RAD_STR("from", "bf16"),
                        RAD_STR("to", "bf16") },
                      {}, { m.h1 }, { m.h0 });
    }

    /* ---- a DSpark target: the attention input's hc mean (model.py main_hiddens), after the Engram */
    if (m.dsp.on && !m.zero)   /* the context pass is an attention rank's */
        for (size_t j = 0; j < m.dsp.taps.size(); ++j)
            if (m.dsp.taps[j] == l) {
                L.tap_col = (int)j;
                L.tap = op(b, "mhc_contract",
                           { RAD_RANGE("M", 1, T), RAD_INT("n", D), RAD_INT("hc", c.hc), RAD_STR("dtype", "bf16") },
                           {}, { m.h0 }, { m.dsp.src });
                if (!L.tap) return RAD_E_INVAL;
            }

    /* ---- the attention connection */
    L.hc_a_fn = w("blk.%d.hc_attn_fn.weight", RAD_F32, { mix, c.hc * D });
    L.hc_a_scale = w("blk.%d.hc_attn_scale.weight", RAD_F32, { 3 });
    L.hc_a_base = w("blk.%d.hc_attn_base.weight", RAD_F32, { mix });
    const std::vector<RadParam> mixp = { RAD_RANGE("M", 1, T), RAD_INT("n", D), RAD_INT("hc", c.hc),
                                         RAD_INT("iterations", c.hc_iters), RAD_F64("eps", c.eps),
                                         RAD_F64("hc_eps", c.hc_eps), RAD_STR("dtype", "bf16") };
    const std::vector<RadParam> hcp = { RAD_RANGE("M", 1, T), RAD_INT("n", D), RAD_INT("hc", c.hc),
                                        RAD_STR("dtype", "bf16") };
    L.mix_a = op(b, "mhc_mix", mixp, { L.hc_a_fn, L.hc_a_scale, L.hc_a_base }, { m.h0 },
                 { m.pre_a, m.post, m.comb });
    if (!m.zero) {
        L.attn_norm = w("blk.%d.attn_norm.weight", RAD_F32, { D });
        /* The previous layer's post_f writes h0 straight into this collapse unless an Engram
         * block (above) rewrites h0 between them. */
        if (l > 0 && !L.e_ids)
            L.pcn_a = post_collapse_norm(b, m, T, L.attn_norm, m.act.x, m.h1, m.h0, m.pre_f,
                                         m.xcol, m.xn);
        if (l > 0 && !L.e_ids && ar_pcn_world(m)) {
            const int wmode = (!g.wire_exact && g.world == 4) ? 6 : 0;
            L.ar_pcn_a = ar_post_collapse_norm(b, m, T, wmode, L.attn_norm, m.act.x, m.h1, m.post,
                                               m.comb, m.h0, m.pre_f, m.xcol, m.xn);
        }
        if (!L.pcn_a) L.cn_a = collapse_norm(b, m, T, L.attn_norm, m.h0, m.pre_f, m.xcol, m.xn);
    } else if (l > 0 && !L.e_ids && (m.ar_pcn6 || m.g.world == 3) && ar_pcn_world(m)) {
        /* The fused form is a collective: every rank launches that kernel or none does. Every
         * attention-zero rank declares it too, with the attention norm's gain it otherwise
         * never loads; nothing on this rank reads the xn it writes, and its collapse stands in
         * for col_a on the steps that take it (col_a stays for the wider ones). */
        L.attn_norm = w("blk.%d.attn_norm.weight", RAD_F32, { D });
        L.ar_pcn_a = ar_post_collapse_norm(b, m, T, 0, L.attn_norm, m.act.x, m.h1, m.post, m.comb,
                                           m.h0, m.pre_f, m.xcol, m.xn);
    }
    if (!L.cn_a && !L.pcn_a) L.col_a = op(b, "mhc_collapse", hcp, {}, { m.h0, m.pre_f }, { m.xcol });
    /* Keep the candidate-producing layer replicated. Its mask is needed
     * in full on each attention rank by later layers. */
    const bool distribute = m.sel_part && L.idx && l != c.cand;
    const auto join_index = [&]() {
        /* The gather copies opaque 32-bit words using the f32 transport. */
        L.i_join = op(b, "all_gather",
                      { RAD_INT("world_size", g.world), RAD_RANGE("numel", 512, 1024 * 512),
                        RAD_STR("dtype", "f32") }, {}, { m.sel_part }, { m.sel });
        return L.i_join != 0;
    };
    if (m.zero) {
        if (distribute) {
            L.i_pad = op(b, "fill", { RAD_RANGE("M", 1, 1024), RAD_INT("n", c.itopk),
                                      RAD_STR("dtype", "i32"), RAD_F64("value", 0.0) },
                         {}, {}, { m.sel_part });
            if (!L.i_pad || !join_index()) return RAD_E_INVAL;
        }
        /* Attention-zero (Geom::attn_world): no heads on this rank. Its caches are declared and
         * bound as on an attention rank, the weightless stores that fix their block sizes declared
         * but never issued, then zeroed (rad_kv_group_zero); the block's output is a fill of zeros
         * the all-reduce adds. */
        if (!m.win && !(m.win = win_group(b, m))) return RAD_E_INVAL;
        L.kv_st = op(b, "kv_store",
                     { RAD_RANGE("M", 1, T), RAD_INT("head_dim", hd / 2), RAD_INT("n_head_kv", 1),
                       RAD_INT("block_size", 16), RAD_STR("kv_dtype", m.window_type()) },
                     {}, { m.kvn }, {});
        if (!m.win_bs && (m.win_bs = rad_kv_block_size(b, m.win)) < 1) return RAD_E_INVAL;
        DS_TRY(rad_bind_layer_kv(b, l, m.win));
        DS_TRY(rad_kv_group_zero(b, m.win));
        const int64_t r = L.r;
        if (L.src) {
            const int64_t rows = r > 1 ? W : T;
            PinRows pin(r > 1);
            if (r > 1) {
                if (!m.tail.count(r) && !(m.tail[r] = tail_group(b, m, r))) return RAD_E_INVAL;
                /* Per-sequence state is kept on every rank (only paged groups zero): this rank's
                 * copy of the ring is small and never written. */
                DS_TRY(rad_bind_layer_kv(b, l, m.tail[r]));
            }
            const int ikf = kv_fmt(m.idx_kvf, c.idim, r), lkf = kv_fmt(m.lat_kvf, hd, r);
            if (!m.index.count(r) && !(m.index[r] = full_group(b, m, "kv_index_r%lld", c.idim, r, ikf))) return RAD_E_INVAL;
            L.k_st = entry_store(b, rows, c.idim, r, m.ikn, m.page, kv_fmt_name(ikf));
            if (rad_kv_block_size(b, m.index[r]) != r) return RAD_E_INVAL;
            DS_TRY(rad_bind_layer_kv(b, l, m.index[r]));
            DS_TRY(rad_kv_group_zero(b, m.index[r]));
            if (!m.comp.count(r) && !(m.comp[r] = full_group(b, m, "kv_compressed_r%lld", hd, r, lkf))) return RAD_E_INVAL;
            L.l_st = entry_store(b, rows, hd, r, m.lat, m.page, kv_fmt_name(lkf));
            if (rad_kv_block_size(b, m.comp[r]) != r) return RAD_E_INVAL;
            DS_TRY(rad_bind_layer_kv(b, l, m.comp[r]));
            DS_TRY(rad_kv_group_zero(b, m.comp[r]));
        }
        DS_TRY(qkv_ops(b, m, L));
        L.attn_fill = op(b, "fill", { RAD_RANGE("M", 1, T), RAD_INT("n", D), RAD_STR("dtype", "bf16"),
                                      RAD_F64("value", 0.0) },
                         {}, {}, { m.attn_out });
    } else {
        if (!L.cn_a && !L.pcn_a) L.norm_a = rmsnorm(b, m, T, L.attn_norm, D, m.xcol, m.xn);

        /* ---- attention: the query, the window key */
        L.wq_a = lw(b, m, nm.f("blk.%d.attn_q_a.weight", l), c.q_lora, D, grp);
        L.q_norm = w("blk.%d.attn_q_a_norm.weight", RAD_F32, { c.q_lora });
        L.wq_b = lw(b, m, nm.f("blk.%d.attn_q_b.weight", l), HD, c.q_lora, grp, RAD_SHARD_ROW,
                    m.ar * HD, (m.ar + 1) * HD);
        L.q_a = linear(b, m, T, L.wq_a, c.q_lora, D, m.xn, m.qr);
        L.q_an = rmsnorm(b, m, T, L.q_norm, c.q_lora, m.qr, m.qrn);
        L.q_b = linear(b, m, T, L.wq_b, HD, c.q_lora, m.qrn, m.q);
        L.qb_f = query_norm_pair(b, m, L, T, m.qr, m.qrn);
        const rad_buf cs = L.r > 0 ? m.cs_b : m.cs_a;
        L.q_rope = rope_rows(b, m, T, g.n_head, hd, 0, m.q, cs);
        L.wkv = lw(b, m, nm.f("blk.%d.attn_kv.weight", l), hd, D, grp);
        L.kv_norm = w("blk.%d.attn_kv_a_norm.weight", RAD_F32, { hd });
        L.kv_g = linear(b, m, T, L.wkv, hd, D, m.xn, m.kv);
        DS_TRY(qkv_ops(b, m, L));
        L.kv_f = norm_rope_rt(b, m, T, L.kv_norm, hd, 32, "fp8_e4m3", "ue8m0", m.kv, m.kvn, cs);
        if (!L.kv_f) {
            L.kv_n = rmsnorm(b, m, T, L.kv_norm, hd, m.kv, m.kvn);
            L.kv_rope = rope_rows(b, m, T, 1, hd, 0, m.kvn, cs);
            L.kv_q = roundtrip(b, T, hd, 32, "fp8_e4m3", "ue8m0", m.kvn);
        }
        if (!m.win && !(m.win = win_group(b, m))) return RAD_E_INVAL;
        L.kv_st = op(b, "kv_store",
                     { RAD_RANGE("M", 1, T), RAD_INT("head_dim", hd / 2), RAD_INT("n_head_kv", 1),
                       RAD_INT("block_size", 16), RAD_STR("kv_dtype", m.window_type()) },
                     {}, { m.kvn }, {});
        if (!m.win_bs) {
            m.win_bs = rad_kv_block_size(b, m.win);
            if (m.win_bs < 1) return RAD_E_INVAL;
        }
        DS_TRY(rad_bind_layer_kv(b, l, m.win));

        /* ---- the compressor and the index keys, at a kv source */
        const int64_t r = L.r;
        if (L.src) {
            const int64_t rows = r > 1 ? W : T;
            PinRows pin(r > 1);
            L.comp_norm = w("blk.%d.attn_compressor_norm.weight", RAD_F32, { hd });
            if (r > 1) {
                const char* cn = nm.f("blk.%d.attn_compressor_kvg.weight", l);
                DS_TRY(map_concat(b, cn, { ckpt_name(nm.f("blk.%d.attn_compressor_kv.weight", l)),
                                           ckpt_name(nm.f("blk.%d.attn_compressor_gate.weight", l)) }));
                /* Held as the container's bf16, not a widened f32 copy: the kernel widens each
                 * value where it loaded an f32 before and runs the same sums at the same tile, so
                 * the scores do not change, and the weight is half the bytes to read. */
                L.comp_w = decl_w(b, cn, RAD_BF16, { 2 * hd, D }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                                  grp);
                L.c_gemm = op(b, "gemm_nt_f32",
                              { RAD_RANGE("M", 1, T), RAD_INT("N", 2 * hd), RAD_INT("K", D),
                                RAD_STR("dtype", "bf16"), RAD_STR("w_dtype", "bf16") },
                              { L.comp_w }, { m.xn }, { m.kvs });
                if (!m.tail.count(r) && !(m.tail[r] = tail_group(b, m, r))) return RAD_E_INVAL;
                DS_TRY(rad_bind_layer_kv(b, l, m.tail[r]));
                L.c_work = op(b, "qsa_work",
                              { RAD_RANGE("M", 1, T), RAD_INT("n", 2 * hd), RAD_INT("ratio", r),
                                RAD_INT("ring", r + g.max_spec), RAD_INT("seqs", g.max_seqs),
                                RAD_INT("work", W), RAD_STR("dtype", "f32") },
                              {}, { m.kvs }, { m.stage, m.page, m.bpos, m.nc });
                L.c_pool = op(b, "softmax_pool",
                              { RAD_RANGE("M", m_lo(W), W), RAD_INT("n", hd), RAD_INT("ratio", r),
                                RAD_STR("dtype", "bf16") },
                              {}, { m.stage, m.page }, { m.pooled });
                L.c_norm = rmsnorm(b, m, W, L.comp_norm, hd, m.pooled, m.lat);
            } else {
                L.comp_w = lw(b, m, nm.f("blk.%d.attn_compressor_kv.weight", l), hd, D, grp);
                L.c_gemm = linear(b, m, T, L.comp_w, hd, D, m.xn, m.pooled);
                L.c_norm = rmsnorm(b, m, T, L.comp_norm, hd, m.pooled, m.lat);
            }
            /* The compressed rows' angles, at each entry's first-token position. */
            L.c_tab = op(b, "rope_table",
                         { RAD_RANGE("M", m_lo(rows), rows), RAD_INT("rot", c.rope), RAD_F64("theta", c.comp_theta),
                           RAD_F64("scale", 1.0), RAD_STR("dtype", "f32"),
                           RAD_F64("yarn_factor", c.yarn_factor > 1.0 ? c.yarn_factor : 0.0),
                           RAD_F64("yarn_low", c.yarn_low), RAD_F64("yarn_high", c.yarn_high),
                           RAD_F64("yarn_magnitude", 1.0) },
                         {}, { m.bpos }, { m.cs_b });
            /* Index keys from the unrotated latent, then the latent itself rotated and quantised. */
            L.ik_w = lw(b, m, nm.f("blk.%d.indexer.attn_k.weight", l), c.idim, hd, grp);
            L.ik_norm = w("blk.%d.indexer.k_norm.weight", RAD_F32, { c.idim });
            t_pin_rows = false;
            L.k_gemm = linear(b, m, rows, L.ik_w, c.idim, hd, m.lat, m.ik);
            t_pin_rows = r > 1;
            L.k_f = norm_rope_rt(b, m, rows, L.ik_norm, c.idim, 32, "fp4_e2m1", "ue8m0", m.ik, m.ikn,
                                 m.cs_b);
            if (!L.k_f) {
                L.k_norm = rmsnorm(b, m, rows, L.ik_norm, c.idim, m.ik, m.ikn);
                L.k_rope = rope_rows(b, m, rows, 1, c.idim, 0, m.ikn, m.cs_b);
                L.k_q = roundtrip(b, rows, c.idim, 32, "fp4_e2m1", "ue8m0", m.ikn);
            }
            const int ikf = kv_fmt(m.idx_kvf, c.idim, r), lkf = kv_fmt(m.lat_kvf, hd, r);
            if (!m.index.count(r) && !(m.index[r] = full_group(b, m, "kv_index_r%lld", c.idim, r, ikf))) return RAD_E_INVAL;
            L.k_st = entry_store(b, rows, c.idim, r, m.ikn, m.page, kv_fmt_name(ikf));
            if (rad_kv_block_size(b, m.index[r]) != r) return RAD_E_INVAL;
            DS_TRY(rad_bind_layer_kv(b, l, m.index[r]));
            L.l_f = rope_rt(b, m, rows, 1, hd, 0, 16, "fp4_e2m1", "e4m3", m.lat, m.cs_b);
            if (!L.l_f) {
                L.l_rope = rope_rows(b, m, rows, 1, hd, 0, m.lat, m.cs_b);
                L.l_q = roundtrip(b, rows, hd, 16, "fp4_e2m1", "e4m3", m.lat);
            }
            if (!m.comp.count(r) && !(m.comp[r] = full_group(b, m, "kv_compressed_r%lld", hd, r, lkf))) return RAD_E_INVAL;
            L.l_st = entry_store(b, rows, hd, r, m.lat, m.page, kv_fmt_name(lkf));
            if (rad_kv_block_size(b, m.comp[r]) != r) return RAD_E_INVAL;
            DS_TRY(rad_bind_layer_kv(b, l, m.comp[r]));
            if (r > 1)
                L.c_tail = op(b, "qsa_tail_store",
                              { RAD_RANGE("M", 1, T), RAD_INT("n", 2 * hd), RAD_INT("ratio", r),
                                RAD_INT("ring", r + g.max_spec), RAD_INT("seqs", g.max_seqs),
                                RAD_STR("dtype", "f32") },
                              {}, { m.kvs }, {});
        }

        /* ---- the indexer, at an index source */
        if (L.idx && r > 0) {
            L.iq_w = lw(b, m, nm.f("blk.%d.indexer.attn_q_b.weight", l), c.ih * c.idim, c.q_lora, grp);
            L.iproj = lw(b, m, nm.f("blk.%d.indexer.proj.weight", l), c.ih, D, grp);
            L.i_q = linear(b, m, T, L.iq_w, c.ih * c.idim, c.q_lora, m.qrn, m.iq);
            L.i_f = rope_rt(b, m, T, c.ih, c.idim, 0, 32, "fp4_e2m1", "ue8m0", m.iq, m.cs_b);
            if (!L.i_f) {
                L.i_rope = rope_rows(b, m, T, c.ih, c.idim, 0, m.iq, m.cs_b);
                L.i_qq = roundtrip(b, T, c.ih * c.idim, 32, "fp4_e2m1", "ue8m0", m.iq);
            }
            L.i_w = linear(b, m, T, L.iproj, c.ih, D, m.xn, m.iw);
            const int64_t width = g.max_ctx / r + 1, IR = m.irows;
            /* One index_score a run of rows (index_runs()): run p scores step rows [p R, p R + R)
             * into the score plane's first R rows. */
            const char* ikf = kv_fmt_name(kv_fmt(m.idx_kvf, c.idim, r));
            for (int64_t p = 0; p < m.iparts; ++p) {
                std::vector<RadParam> ps = { RAD_RANGE("M", 1, IR), RAD_INT("heads", c.ih), RAD_INT("dim", c.idim),
                                             RAD_INT("ratio", r), RAD_INT("width", width),
                                             RAD_F64("wscale", 1.0 / std::sqrt((double)c.idim * (double)c.ih)),
                                             RAD_STR("dtype", "bf16"), RAD_INT("row_part", p) };
                if (ikf) ps.push_back(RAD_STR("key_format", ikf));
                const rad_op h = op(b, "index_score", ps, {}, { m.iq, m.iw }, { m.score });
                if (!h) return RAD_E_INVAL;
                L.i_runs.push_back(h);
            }
            L.i_score = L.i_runs[0];
            if (l == c.cand) {
                if (!m.keep) return RAD_E_INVAL;
                L.i_cand = op(b, "index_candidates",
                              { RAD_RANGE("M", 1, IR), RAD_INT("width", width),
                                RAD_INT("block", c.cand_block), RAD_INT("topk_blocks", c.cand_blocks),
                                RAD_INT("ratio", r) },
                              {}, { m.score }, { m.keep });
                if (!L.i_cand) return RAD_E_INVAL;
            }
            const bool uses = c.cand >= 0 && c.cand < l;
            if (uses && (!m.keep || c.ratio[(size_t)c.cand] != r)) {
                fprintf(stderr, "radiance: deepseek41: layer %d reads the candidate layer's blocks at "
                                "another ratio (%lld) or there are none\n", l, (long long)r);
                return RAD_E_UNSUPPORTED;
            }
            std::vector<RadParam> tp = { RAD_RANGE("M", 1, IR), RAD_INT("width", width),
                                         RAD_INT("topk", c.itopk), RAD_INT("ratio", r) };
            if (uses) tp.push_back(RAD_INT("block", c.cand_block));
            L.i_topk = op(b, "index_topk", tp, {},
                          uses ? std::initializer_list<rad_buf>{ m.score, m.keep }
                               : std::initializer_list<rad_buf>{ m.score },
                          distribute ? std::initializer_list<rad_buf>{ m.sel, m.sel_part }
                                     : std::initializer_list<rad_buf>{ m.sel });
            if (!L.i_topk || (distribute && !join_index())) return RAD_E_INVAL;
            if (m.idx_short && c.idim == 128 && r <= 16 && rad_op_declared(b, "ds41_index_short_sel")) {
                std::vector<RadParam> sp = { RAD_RANGE("M", 1, T), RAD_INT("dim", c.idim), RAD_INT("ratio", r),
                                             RAD_INT("width", width), RAD_INT("topk", c.itopk),
                                             RAD_STR("dtype", "bf16") };
                if (ikf) sp.push_back(RAD_STR("key_format", ikf));
                L.i_short = op(b, "ds41_index_short_sel", sp, {}, {}, { m.sel });
            }
        }

        /* ---- the sparse attention and the output projection */
        if (m.qkv_multi && rad_op_declared(b, "gemm_nt_q_multi")) {
            auto plain_i8h = [&](const char* wn, rad_weight wt, int64_t nn, int64_t kk) {
                RadEncoding enc{};
                return wt && m.wsc.count(wt) && m.qops.count(wt == L.wq_a ? L.q_a : wt == L.wkv ? L.kv_g : wt == L.comp_w ? L.c_gemm : wt == L.iq_w ? L.i_q : L.q_b) &&
                       (nn % 16) == 0 && (kk % RAD_SCALE_GROUP) == 0 &&
                       weight_enc(b, wn, &enc) && lora_plain_view_enc(enc);
            };
            const int64_t m_hi = std::min<int64_t>(T, 16);
            if (m_hi >= 1 &&
                plain_i8h(nm.f("blk.%d.attn_q_a.weight", l), L.wq_a, c.q_lora, D) &&
                plain_i8h(nm.f("blk.%d.attn_kv.weight", l), L.wkv, hd, D)) {
                const bool has_c = L.src && r == 1 &&
                                   plain_i8h(nm.f("blk.%d.attn_compressor_kv.weight", l), L.comp_w, hd, D);
                std::vector<RadParam> mp = {
                    RAD_RANGE("M", 1, m_hi), RAD_INT("K", D), RAD_INT("group", RAD_SCALE_GROUP),
                    RAD_STR("dtype", "i8a8h"), RAD_INT("N0", c.q_lora), RAD_INT("N1", hd),
                    RAD_INT("src0", 0), RAD_INT("src1", 0)
                };
                std::vector<rad_weight> mwts = { L.wq_a, m.wsc.at(L.wq_a), L.wkv, m.wsc.at(L.wkv) };
                if (has_c) {
                    mp.push_back(RAD_INT("N2", hd));
                    mp.push_back(RAD_INT("src2", 0));
                    mwts.push_back(L.comp_w);
                    mwts.push_back(m.wsc.at(L.comp_w));
                    L.qkv_multi = fused(b, "gemm_nt_q_multi", mp, mwts,
                                        { m.qm_q8_d, m.qm_s8_d }, { m.qr, m.kv, m.pooled });
                } else {
                    L.qkv_multi = fused(b, "gemm_nt_q_multi", mp, mwts,
                                        { m.qm_q8_d, m.qm_s8_d }, { m.qr, m.kv });
                }
                if (L.qkv_multi) {
                    L.qkv_multi_has_c = has_c;
                    L.qkv_multi_q = op(b, "had_quant_act_i8g",
                                       { RAD_RANGE("M", 1, m_hi), RAD_INT("n", D),
                                         RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", "bf16") },
                                       {}, { m.xn }, { m.qm_q8_d, m.qm_s8_d });
                    conn_hq(b, m, L, m_hi, m.act.x, m.h1, m.post, m.comb, m.h0, m.pre_f, m.xcol, m.xn);
                }
            }
            if (m_hi >= 1 && L.i_score &&
                plain_i8h(nm.f("blk.%d.indexer.attn_q_b.weight", l), L.iq_w, c.ih * c.idim, c.q_lora) &&
                plain_i8h(nm.f("blk.%d.attn_q_b.weight", l), L.wq_b, HD, c.q_lora)) {
                L.qb_multi = fused(
                    b, "gemm_nt_q_multi",
                    { RAD_RANGE("M", 1, m_hi), RAD_INT("K", c.q_lora), RAD_INT("group", RAD_SCALE_GROUP),
                      RAD_STR("dtype", "i8a8h"), RAD_INT("N0", c.ih * c.idim), RAD_INT("N1", HD),
                      RAD_INT("src0", 0), RAD_INT("src1", 0) },
                    { L.iq_w, m.wsc.at(L.iq_w), L.wq_b, m.wsc.at(L.wq_b) },
                    { m.qm_q8_ql, m.qm_s8_ql }, { m.iq, m.q });
                if (L.qb_multi)
                    L.qb_multi_q = op(b, "had_quant_act_i8g",
                                      { RAD_RANGE("M", 1, m_hi), RAD_INT("n", c.q_lora),
                                        RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", "bf16") },
                                      {}, { m.qrn }, { m.qm_q8_ql, m.qm_s8_ql });
            }
        }
        L.sinks = wts(b, g, nm.f("blk.%d.attn_sinks.weight", l), RAD_F32, { g.n_head }, grp, RAD_SHARD_ROW,
                      m.ar * g.n_head, (m.ar + 1) * g.n_head);
        std::vector<RadParam> aps = { RAD_RANGE("M", 1, T), RAD_INT("heads", g.n_head), RAD_INT("dim", hd),
                                      RAD_INT("window", c.window), RAD_INT("ratio", r),
                                      RAD_INT("topk", r > 0 ? c.itopk : 0),
                                      RAD_F64("scale", 1.0 / std::sqrt((double)hd)), RAD_STR("dtype", "bf16") };
        if (const char* lkf = r > 0 ? kv_fmt_name(kv_fmt(m.lat_kvf, hd, r)) : nullptr)
            aps.push_back(RAD_STR("latent_format", lkf));
        if (m.packed_window) aps.push_back(RAD_STR("window_format", m.window_type()));
        L.attn = op(b, m.packed_window ? "attn_sparse_sink_packed" : "attn_sparse_sink", aps,
                    { L.sinks },
                    r > 0 ? std::initializer_list<rad_buf>{ m.q, m.sel }
                          : std::initializer_list<rad_buf>{ m.q },
                    { m.o });
        L.o_f = rope_rt(b, m, T, g.n_head, hd, 1, 32, "fp8_e4m3", "ue8m0", m.o, cs);
        if (!L.o_f) {
            L.o_rope = rope_rows(b, m, T, g.n_head, hd, 1, m.o, cs);
            L.o_q = roundtrip(b, T, HD, 32, "fp8_e4m3", "ue8m0", m.o);
        }
        /* This rank's output groups, each a block of the block-diagonal wo_a. */
        const int64_t gd = HD / m.gr;
        for (int j = 0; j < m.gr; ++j) {
            const int gi_ = (int)(m.ar * m.gr + j);
            const char* n = nm.f("blk.%d.attn_output_a.g%d.weight", l, gi_);
            DS_TRY(map_rows(b, n, { { ckpt_name(nm.f("blk.%d.attn_output_a.weight", l)), (int)(gi_ * c.o_rank),
                                            c.o_rank } }));
            L.wo_a.push_back(lw(b, m, n, c.o_rank, gd, grp, RAD_SHARD_NONE, 0, 0, true));
            if (!L.wo_a.back()) return RAD_E_INVAL;
            DS_TRY(output_group(b, m, L, T, gd, L.wo_a.back(), m.o, m.oa, m.oa_group, "oa_group"));
        }
        const int64_t ok = m.gr * c.o_rank;
        L.wo_b = lw(b, m, nm.f("blk.%d.attn_output_b.weight", l), D, ok, grp, RAD_SHARD_COL,
                    m.ar * ok, (m.ar + 1) * ok);
        L.o_b = linear(b, m, T, L.wo_b, D, ok, m.oa, m.attn_out);
    }
    /* The heads' partial outputs (zeros on an attention-zero rank) summed over every rank. */
    if (g.world > 1)
        L.ar_attn = op(b, "all_reduce",
                       { RAD_INT("world_size", g.world), RAD_RANGE("numel", D, T * D),
                         RAD_STR("dtype", "bf16"), RAD_INT("exact", g.wire_exact),
                         RAD_INT("min_bytes", g.wire_min_bytes) },
                       {}, { m.attn_out }, { m.attn_out });
    L.post_a = op(b, "mhc_post", hcp, {}, { m.attn_out, m.h0, m.post, m.comb }, { m.h1 });

    /* ---- the ffn connection and the MoE */
    L.hc_f_fn = w("blk.%d.hc_ffn_fn.weight", RAD_F32, { mix, c.hc * D });
    L.hc_f_scale = w("blk.%d.hc_ffn_scale.weight", RAD_F32, { 3 });
    L.hc_f_base = w("blk.%d.hc_ffn_base.weight", RAD_F32, { mix });
    L.mix_f = op(b, "mhc_mix", mixp, { L.hc_f_fn, L.hc_f_scale, L.hc_f_base }, { m.h1 },
                 { m.pre_f, m.post, m.comb });
    L.ffn_norm = w("blk.%d.ffn_norm.weight", RAD_F32, { D });
    L.pcn_f = post_collapse_norm(b, m, T, L.ffn_norm, m.attn_out, m.h0, m.h1, m.pre_a, m.xcol,
                                 m.act.x);
    /* Three ranks, opted in (ar_pcn_world), the attention's all-reduce goes into it as the MoE's
     * goes into ar_pcn_a. Every rank declares pcn_f, so every rank declares this collective.
     * Not at four ranks, whose program stays the stock one. */
    if (L.pcn_f && L.ar_attn && (g.world == 3 || (g.world == 4 && m.ar_pcn4) || m.ar_pcn6)) {
        const int wmode = (!g.wire_exact && g.world == 4) ? 6 : 0;
        L.ar_pcn_f = ar_post_collapse_norm(b, m, T, wmode, L.ffn_norm, m.attn_out, m.h0, m.post,
                                           m.comb, m.h1, m.pre_a, m.xcol, m.act.x);
    }
    if (!L.pcn_f) L.cn_f = collapse_norm(b, m, T, L.ffn_norm, m.h1, m.pre_a, m.xcol, m.act.x);
    if (!L.pcn_f && !L.cn_f) {
        L.col_f = op(b, "mhc_collapse", hcp, {}, { m.h1, m.pre_a }, { m.xcol });
        L.norm_f = rmsnorm(b, m, T, L.ffn_norm, D, m.xcol, m.act.x);
    }
    const int32_t* ord = ((size_t)l < m.ep_order.size() && !m.ep_order[(size_t)l].empty())
                             ? m.ep_order[(size_t)l].data()
                             : nullptr;
    MoeQ::Src s;
    s.norm = nullptr;
    moe_names(m, l, &s);
    s.cfg.n_expert_all = c.n_expert;
    s.cfg.n_expert = m.ne_rank;
    s.cfg.expert_base = m.ne_base;
    s.cfg.expert_ids = ord ? ord + m.ne_base : nullptr;
    s.cfg.router_order = ord;
    s.cfg.probed_expert = ord ? ord[m.ne_base] : s.cfg.expert_base;
    s.cfg.allow_mxfp4 = 1;
    s.cfg.top_k = c.top_k;
    s.cfg.n_ff_exp = c.n_ff;
    s.cfg.n_ff_shared = g.n_ff;
    s.cfg.shared_lo = m.sh_lo;
    s.cfg.shared_hi = m.sh_hi;
    s.cfg.rows = T;
    s.cfg.norm_topk = c.norm_topk;
    s.cfg.sigmoid_router = 1;
    s.cfg.router_score = "sqrtsoftplus";
    s.cfg.route_scale = c.route_scale;
    s.cfg.swiglu_limit = c.swiglu_limit;
    s.cfg.shared_ungated = 1;
    s.cfg.shared_one_external = m.shared_one != 0;
    const char* row_router = std::getenv("RADIANCE_DS41_ROUTE_ROWS");
    s.cfg.router_prefill_rows = row_router && !std::strcmp(row_router, "1") &&
                                g.n_vocab_all == 129280 && g.n_layer == 40;
    s.cfg.calib = (m.calib_hi > m.calib_lo && l >= m.calib_lo && l < m.calib_hi) ? 1 : 0;
    DS_TRY(declare_experts(b, m, L, l, s, m.mw, false));
    /* The coded routed gate_up fills the card on its own at decode, so the shared gate_up and
     * mix_f go under the router's projection instead (MoeQ::sh_router_rows). The fused collapse's
     * row cap is the decode bound here too. */
    if (m.trim & kTrimShRouter) L.moe.sh_router_rows = ar_pcn_max_rows(g.world);
    L.post_f = op(b, "mhc_post", hcp, {}, { m.act.x, m.h1, m.post, m.comb }, { m.h0 });
    return RAD_OK;
}

/* ------------------------------------------------------------------ the DSpark drafter (Dsp) */
/* Whether this checkpoint and deployment get the drafter (m.dsp.on); an error only for a serve the
 * drafter cannot run as asked. The checkpoint states it by `nextn_predict_layers` (the stages ship as
 * blk.{n_layer}.. ) beside DeepSeek-V4.1-Flash-1017's `dspark.*` keys; the published UD GGUFs carry the
 * keys but no stages, and get no drafter. The official checkpoint's own stages (mtp.*, fp8 / MXFP4) reach a
 * GGUF trunk as one more split shard in these names, re-spelled value for value (BF16 linears, Q8_0
 * experts) by an external tool, so they arrive here as any GGUF weight does. MXFP4 routed experts are detected
 * from the checkpoint. Unsupported dense formats are refused by name, with
 * `num-speculative-tokens: 0` as the way to serve the model without them. */
static int dsp_config(RadBuilder* b, Model& m, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    auto& d = m.dsp;
    const auto& c = m.c;
    const auto& g = m.g;
    const int64_t ns = gi(meta, "nextn_predict_layers", 0), blk = gi(meta, "dspark.block_size", 0);
    if (blk <= 0) return RAD_OK;
    if (ns <= 0) {
        rad_note(b, "the checkpoint names a DSpark drafter (dspark.block_size %lld) but carries none of its "
                    "stages (no nextn_predict_layers): no drafter", (long long)blk);
        return RAD_OK;
    }
    if (!rad_ctx_draft_head(ctx)) return RAD_OK;   /* no speculation, or prompt lookup alone */
    if (ctx->max_spec < blk) {
        fprintf(stderr, "radiance: deepseek41: the DSpark drafter proposes a whole block of %lld tokens "
                        "(dspark.block_size, the length it was trained at) and this serve asks for %d; run "
                        "--num-speculative-tokens %lld (or auto)\n", (long long)blk, ctx->max_spec, (long long)blk);
        return RAD_E_UNSUPPORTED;
    }
    d.n_expert = gi(meta, "dspark.expert_count", c.n_expert);
    d.top_k = gi(meta, "dspark.expert_used_count", c.top_k);
    d.rank = gi(meta, "dspark.markov_rank", 0);
    d.noise = gi(meta, "dspark.noise_token_id", -1);
    d.cand = gi(meta, "dspark.markov_top_k", m.dsp_cand);
    if (const char* value = std::getenv("RADIANCE_DS41_DSPARK_CAND")) {
        char* end = nullptr;
        const long n = std::strtol(value, &end, 10);
        /* Each candidate occupies eight bytes in a gather of 16-byte units. */
        if (end == value || *end || n < 1 || n > 32 || (g.world > 1 && n % 2)) {
            rad_note(b, "RADIANCE_DS41_DSPARK_CAND must be 1..32, even on multiple ranks");
            return RAD_E_INVAL;
        }
        d.cand = n;
        m.dsp_cand = (int)n;
    }
    d.q_temp = m.couple_qtemp;
    if (ctx->draft_coupling) {
        if (ctx->dspark_walk) {
            rad_note(b, "DSpark coupling requires the candidate walk. Disable dspark-walk.");
            return RAD_E_UNSUPPORTED;
        }
        if (const char* value = std::getenv("RADIANCE_DS41_COUPLE_QTEMP")) {
            char* end = nullptr;
            const double temp = std::strtod(value, &end);
            if (end == value || *end || !(temp >= 1e-6 && temp <= 1e6)) {
                rad_note(b, "RADIANCE_DS41_COUPLE_QTEMP must be a finite value in [1e-6, 1e6]");
                return RAD_E_INVAL;
            }
            d.q_temp = temp;
            m.couple_qtemp = temp;
        }
    }
    if (const char* value = std::getenv("RADIANCE_DS41_DSP_FUSE"))
        d.fuse_post = !std::strcmp(value, "1");
    d.taps = gl(meta, "dspark.target_layers");
    std::sort(d.taps.begin(), d.taps.end());
    bool ok = !d.taps.empty() && d.noise >= 0 && d.noise < c.n_vocab && d.rank > 0 && d.rank % 32 == 0 &&
              d.rank <= 512 && d.cand >= 1 && d.cand <= 32 && d.n_expert > 0 && d.top_k > 0 &&
              d.top_k <= d.n_expert;
    for (int64_t t : d.taps) ok = ok && t >= 0 && t < c.n_layer;
    if (!ok) {
        fprintf(stderr, "radiance: deepseek41: the dspark.* configuration does not describe a drafter this "
                        "plugin runs (target layers %zu, noise id %lld, markov rank %lld (a multiple of 32 up "
                        "to 512), candidates %lld (1..32), experts %lld top-%lld)\n",
                d.taps.size(), (long long)d.noise, (long long)d.rank, (long long)d.cand,
                (long long)d.n_expert, (long long)d.top_k);
        return RAD_E_UNSUPPORTED;
    }
    /* Experts are expert-parallel as in the trunk, an even count of whole experts a rank (the grouped GEMM
     * takes two parity tables), but not necessarily the same count: DeepSeek-V4.1-Flash-1017's 128 over
     * three ranks are 44 / 42 / 42 (the even floor of the share each, then two more to the first ranks
     * until all are placed). The router is replicated, so routing needs no agreement on the split. */
    {
        const int64_t per = (d.n_expert / g.world) & ~(int64_t)1;
        int64_t rem = d.n_expert - per * g.world, base = 0;
        for (int r = 0; r <= g.rank; ++r) {
            const int64_t n = per + (rem >= 2 ? 2 : 0);
            rem -= rem >= 2 ? 2 : 0;
            if (r == g.rank) {
                d.ne_rank = n;
                d.ne_base = base;
            }
            base += n;
        }
    }
    if (d.n_expert % 2 || d.ne_rank < 2) {
        fprintf(stderr, "radiance: deepseek41: the DSpark drafter's %lld experts do not split over %d ranks "
                        "(an even count of whole experts each); serving without it\n",
                (long long)d.n_expert, g.world);
        rad_note(b, "DSpark drafter NOT declared: %lld experts over %d ranks", (long long)d.n_expert, g.world);
        d.taps.clear();
        return RAD_OK;
    }
    if (d.ne_rank * g.world != d.n_expert)
        rad_note(b, "DSpark drafter experts split unevenly: rank %d holds %lld of %lld from %lld", g.rank,
                 (long long)d.ne_rank, (long long)d.n_expert, (long long)d.ne_base);
    d.block = blk;
    d.base = (int)c.n_layer;
    d.n_stage = (int)ns;
    d.Q = std::min<int64_t>(g.max_seqs * blk, g.max_tok);
    d.on = d.Q >= blk;
    return RAD_OK;
}

/* One stage's weights (blk.{base + s}.*, the trunk's suffixes) and its context-pass key ops. */
static int dsp_stage_weights(RadBuilder* b, Model& m, Layer& L, int s) {
    auto& g = m.g;
    auto& nm = m.nm;
    const auto& c = m.c;
    const int l = m.dsp.base + s;
    const int64_t D = c.n_embd, HD = g.n_head * c.head_dim, hd = c.head_dim, mix = c.hc * (c.hc + 2);
    const auto grp = grp_layer(l);
    L.l = l;
    L.r = 0;
    auto w = [&](const char* fmt, uint32_t dt, std::initializer_list<int64_t> shape) {
        return wt(b, nm.f(fmt, l), dt, shape, grp);
    };
    L.hc_a_fn = w("blk.%d.hc_attn_fn.weight", RAD_F32, { mix, c.hc * D });
    L.hc_a_scale = w("blk.%d.hc_attn_scale.weight", RAD_F32, { 3 });
    L.hc_a_base = w("blk.%d.hc_attn_base.weight", RAD_F32, { mix });
    L.hc_f_fn = w("blk.%d.hc_ffn_fn.weight", RAD_F32, { mix, c.hc * D });
    L.hc_f_scale = w("blk.%d.hc_ffn_scale.weight", RAD_F32, { 3 });
    L.hc_f_base = w("blk.%d.hc_ffn_base.weight", RAD_F32, { mix });
    L.ffn_norm = w("blk.%d.ffn_norm.weight", RAD_F32, { D });
    if (!L.hc_a_fn || !L.hc_a_scale || !L.hc_a_base || !L.hc_f_fn || !L.hc_f_scale || !L.hc_f_base || !L.ffn_norm)
        return RAD_E_INVAL;
    if (m.zero) return RAD_OK;
    L.attn_norm = w("blk.%d.attn_norm.weight", RAD_F32, { D });
    L.wq_a = lw(b, m, nm.f("blk.%d.attn_q_a.weight", l), c.q_lora, D, grp);
    L.q_norm = w("blk.%d.attn_q_a_norm.weight", RAD_F32, { c.q_lora });
    L.wq_b = lw(b, m, nm.f("blk.%d.attn_q_b.weight", l), HD, c.q_lora, grp, RAD_SHARD_ROW, m.ar * HD,
                (m.ar + 1) * HD);
    L.wkv = lw(b, m, nm.f("blk.%d.attn_kv.weight", l), hd, D, grp);
    L.kv_norm = w("blk.%d.attn_kv_a_norm.weight", RAD_F32, { hd });
    L.sinks = wts(b, g, nm.f("blk.%d.attn_sinks.weight", l), RAD_F32, { g.n_head }, grp, RAD_SHARD_ROW,
                  m.ar * g.n_head, (m.ar + 1) * g.n_head);
    const int64_t gd = HD / m.gr;
    for (int j = 0; j < m.gr; ++j) {
        const int gi_ = (int)(m.ar * m.gr + j);
        const char* n = nm.f("blk.%d.attn_output_a.g%d.weight", l, gi_);
        DS_TRY(map_rows(b, n, { { ckpt_name(nm.f("blk.%d.attn_output_a.weight", l)), (int)(gi_ * c.o_rank), c.o_rank } }));
        L.wo_a.push_back(lw(b, m, n, c.o_rank, gd, grp, RAD_SHARD_NONE, 0, 0, true));
        if (!L.wo_a.back()) return RAD_E_INVAL;
    }
    const int64_t ok = m.gr * c.o_rank;
    L.wo_b = lw(b, m, nm.f("blk.%d.attn_output_b.weight", l), D, ok, grp, RAD_SHARD_COL, m.ar * ok,
                (m.ar + 1) * ok);
    return L.attn_norm && L.wq_a && L.q_norm && L.wq_b && L.wkv && L.kv_norm && L.sinks && L.wo_b ? RAD_OK
                                                                                                  : RAD_E_INVAL;
}

/* One stage's query-pass block: Layer::layer()'s window-only path over the drafter's rows, its
 * attention over the drafter's cache. */
static int dsp_stage_ops(RadBuilder* b, Model& m, Layer& L, int st_idx) {
    auto& g = m.g;
    auto& nm = m.nm;
    const auto& c = m.c;
    auto& d = m.dsp;
    const int l = L.l;
    const int64_t Q = d.Q, D = c.n_embd, HD = g.n_head * c.head_dim, hd = c.head_dim;
    const std::vector<RadParam> mixp = { RAD_RANGE("M", 1, Q), RAD_INT("n", D), RAD_INT("hc", c.hc),
                                         RAD_INT("iterations", c.hc_iters), RAD_F64("eps", c.eps),
                                         RAD_F64("hc_eps", c.hc_eps), RAD_STR("dtype", "bf16") };
    const std::vector<RadParam> hcp = { RAD_RANGE("M", 1, Q), RAD_INT("n", D), RAD_INT("hc", c.hc),
                                        RAD_STR("dtype", "bf16") };
    L.mix_a = op(b, "mhc_mix", mixp, { L.hc_a_fn, L.hc_a_scale, L.hc_a_base }, { d.h0 }, { d.pre_a, d.post, d.comb });
    if (!m.zero) {
        if (st_idx > 0)
            L.pcn_a = post_collapse_norm(b, m, Q, L.attn_norm, d.act.x, d.h1, d.h0, d.pre_f,
                                         d.x, d.xn, d.post, d.comb);
        if (st_idx > 0 && L.pcn_a && g.world == 4 && m.ar_pcn4) {
            const int wmode = (!g.wire_exact && g.world == 4) ? 6 : 0;
            L.ar_pcn_a = ar_post_collapse_norm(b, m, Q, wmode, L.attn_norm, d.act.x, d.h1, d.post,
                                               d.comb, d.h0, d.pre_f, d.x, d.xn);
        }
        if (!L.pcn_a) L.cn_a = collapse_norm(b, m, Q, L.attn_norm, d.h0, d.pre_f, d.x, d.xn);
    }
    if (!L.cn_a && !L.pcn_a) L.col_a = op(b, "mhc_collapse", hcp, {}, { d.h0, d.pre_f }, { d.x });
    if (m.zero) {
        L.attn_fill = op(b, "fill", { RAD_RANGE("M", 1, Q), RAD_INT("n", D), RAD_STR("dtype", "bf16"),
                                      RAD_F64("value", 0.0) },
                         {}, {}, { d.attn_out });
    } else {
        if (!L.cn_a && !L.pcn_a) L.norm_a = rmsnorm(b, m, Q, L.attn_norm, D, d.x, d.xn);
        L.q_a = linear(b, m, Q, L.wq_a, c.q_lora, D, d.xn, d.qr);
        L.q_an = rmsnorm(b, m, Q, L.q_norm, c.q_lora, d.qr, d.qrn);
        L.q_b = linear(b, m, Q, L.wq_b, HD, c.q_lora, d.qrn, d.q);
        L.qb_f = query_norm_pair(b, m, L, Q, d.qr, d.qrn);
        L.q_rope = rope_rows(b, m, Q, g.n_head, hd, 0, d.q, m.cs_a);
        L.kv_g = linear(b, m, Q, L.wkv, hd, D, d.xn, d.kv_);
        if (m.qkv_multi && rad_op_declared(b, "gemm_nt_q_multi")) {
            RadEncoding eq{}, ek{};
            const int64_t m_hi = std::min<int64_t>(Q, 16);
            if (m_hi >= 1 && m.wsc.count(L.wq_a) && m.wsc.count(L.wkv) &&
                m.qops.count(L.q_a) && m.qops.count(L.kv_g) &&
                (c.q_lora % 16) == 0 && (hd % 16) == 0 && (D % RAD_SCALE_GROUP) == 0 &&
                weight_enc(b, nm.f("blk.%d.attn_q_a.weight", l), &eq) && lora_plain_view_enc(eq) &&
                weight_enc(b, nm.f("blk.%d.attn_kv.weight", l), &ek) && lora_plain_view_enc(ek)) {
                L.qkv_multi = fused(
                    b, "gemm_nt_q_multi",
                    { RAD_RANGE("M", 1, m_hi), RAD_INT("K", D), RAD_INT("group", RAD_SCALE_GROUP),
                      RAD_STR("dtype", "i8a8h"), RAD_INT("N0", c.q_lora), RAD_INT("N1", hd),
                      RAD_INT("src0", 0), RAD_INT("src1", 0) },
                    { L.wq_a, m.wsc.at(L.wq_a), L.wkv, m.wsc.at(L.wkv) },
                    { m.qm_q8_d, m.qm_s8_d }, { d.qr, d.kv_ });
                if (L.qkv_multi) {
                    L.qkv_multi_q = op(b, "had_quant_act_i8g",
                                       { RAD_RANGE("M", 1, m_hi), RAD_INT("n", D),
                                         RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", "bf16") },
                                       {}, { d.xn }, { m.qm_q8_d, m.qm_s8_d });
                    conn_hq(b, m, L, m_hi, d.act.x, d.h1, d.post, d.comb, d.h0, d.pre_f, d.x, d.xn);
                }
            }
        }
        L.kv_f = norm_rope_rt(b, m, Q, L.kv_norm, hd, 32, "fp8_e4m3", "ue8m0", d.kv_, d.kvn, m.cs_a);
        if (!L.kv_f) {
            L.kv_n = rmsnorm(b, m, Q, L.kv_norm, hd, d.kv_, d.kvn);
            L.kv_rope = rope_rows(b, m, Q, 1, hd, 0, d.kvn, m.cs_a);
            L.kv_q = roundtrip(b, Q, hd, 32, "fp8_e4m3", "ue8m0", d.kvn);
        }
        L.kv_st = op(b, "kv_store",
                     { RAD_RANGE("M", 1, Q), RAD_INT("head_dim", hd / 2), RAD_INT("n_head_kv", 1),
                       RAD_INT("block_size", d.kv_bs), RAD_STR("kv_dtype", m.window_type()) },
                     {}, { d.kvn }, {});
        /* The window of `c.window` context keys before the anchor plus the block's own `block` keys,
         * for every row: each row is placed at its block's last position (apos). */
        std::vector<RadParam> dsp_attn = { RAD_RANGE("M", 1, Q), RAD_INT("heads", g.n_head), RAD_INT("dim", hd),
                      RAD_INT("window", c.window + d.block), RAD_INT("ratio", 0), RAD_INT("topk", 0),
                      RAD_F64("scale", 1.0 / std::sqrt((double)hd)), RAD_STR("dtype", "bf16") };
        if (m.packed_window) dsp_attn.push_back(RAD_STR("window_format", m.window_type()));
        L.attn = op(b, m.packed_window ? "attn_sparse_sink_packed" : "attn_sparse_sink", dsp_attn,
                    { L.sinks }, { d.q, d.apos }, { d.o });
        L.o_f = rope_rt(b, m, Q, g.n_head, hd, 1, 32, "fp8_e4m3", "ue8m0", d.o, m.cs_a);
        if (!L.o_f) {
            L.o_rope = rope_rows(b, m, Q, g.n_head, hd, 1, d.o, m.cs_a);
            L.o_q = roundtrip(b, Q, HD, 32, "fp8_e4m3", "ue8m0", d.o);
        }
        const int64_t gd = HD / m.gr;
        for (const auto w : L.wo_a)
            DS_TRY(output_group(b, m, L, Q, gd, w, d.o, d.oa, d.oa_group, "dspark_oa_group"));
        L.o_b = linear(b, m, Q, L.wo_b, D, m.gr * c.o_rank, d.oa, d.attn_out);
        if ((!L.norm_a && !L.cn_a && !L.pcn_a) || !L.q_a || !L.q_an || !L.q_b || !L.q_rope || !L.kv_g ||
            (!L.kv_f && (!L.kv_n || !L.kv_rope)) || !L.kv_st || !L.attn || (!L.o_f && !L.o_rope) || !L.o_b)
            return RAD_E_INVAL;
    }
    if (g.world > 1)
        L.ar_attn = op(b, "all_reduce",
                       { RAD_INT("world_size", g.world), RAD_RANGE("numel", D, Q * D), RAD_STR("dtype", "bf16"),
                         RAD_INT("exact", g.wire_exact), RAD_INT("min_bytes", g.wire_min_bytes) },
                       {}, { d.attn_out }, { d.attn_out });
    /* DSpark has its own streams and gates, including on attention-zero ranks. The post
     * consumes the attention gates before mix_f can overwrite them. */
    if (d.fuse_post)
        L.pcn_f = fused(b, "mhc_post_collapse_rmsnorm",
                        { RAD_RANGE("M", 1, Q), RAD_INT("n", D), RAD_INT("hc", c.hc),
                          RAD_F64("eps", c.eps), RAD_STR("dtype", "bf16") },
                        { L.ffn_norm }, { d.attn_out, d.h0, d.post, d.comb, d.pre_a }, { d.h1, d.x, d.act.x });
    if (!L.pcn_f) L.pcn_f = post_collapse_norm(b, m, Q, L.ffn_norm, d.attn_out, d.h0, d.h1, d.pre_a,
                                               d.x, d.act.x, d.post, d.comb);
    if (!L.pcn_f) L.post_a = op(b, "mhc_post", hcp, {}, { d.attn_out, d.h0, d.post, d.comb }, { d.h1 });
    L.mix_f = op(b, "mhc_mix", mixp, { L.hc_f_fn, L.hc_f_scale, L.hc_f_base }, { d.h1 }, { d.pre_f, d.post, d.comb });
    if (L.pcn_f && L.ar_attn && g.world == 4 && m.ar_pcn4) {
        const int wmode = (!g.wire_exact && g.world == 4) ? 6 : 0;
        L.ar_pcn_f = ar_post_collapse_norm(b, m, Q, wmode, L.ffn_norm, d.attn_out, d.h0, d.post,
                                           d.comb, d.h1, d.pre_a, d.x, d.act.x);
    }
    if (!L.pcn_f) L.cn_f = collapse_norm(b, m, Q, L.ffn_norm, d.h1, d.pre_a, d.x, d.act.x);
    if (!L.pcn_f && !L.cn_f) {
        L.col_f = op(b, "mhc_collapse", hcp, {}, { d.h1, d.pre_a }, { d.x });
        L.norm_f = rmsnorm(b, m, Q, L.ffn_norm, D, d.x, d.act.x);
    }
    MoeQ::Src s;
    s.norm = nullptr;
    moe_names(m, l, &s);
    s.cfg.n_expert_all = d.n_expert;
    s.cfg.n_expert = d.ne_rank;
    s.cfg.expert_base = d.ne_base;
    s.cfg.probed_expert = s.cfg.expert_base;
    s.cfg.top_k = d.top_k;
    s.cfg.n_ff_exp = c.n_ff;
    s.cfg.n_ff_shared = g.n_ff;
    s.cfg.shared_lo = m.sh_lo;
    s.cfg.shared_hi = m.sh_hi;
    s.cfg.rows = Q;
    s.cfg.norm_topk = c.norm_topk;
    s.cfg.sigmoid_router = 1;
    s.cfg.router_score = "sqrtsoftplus";
    s.cfg.route_scale = c.route_scale;
    s.cfg.swiglu_limit = c.swiglu_limit;
    s.cfg.shared_ungated = 1;
    s.cfg.shared_one_external = d.shared_one != 0;
    DS_TRY(declare_experts(b, m, L, l, s, d.mw, true));
    if (m.trim & kTrimShRouter) L.moe.sh_router_rows = ar_pcn_max_rows(g.world);
    L.post_f = op(b, "mhc_post", hcp, {}, { d.act.x, d.h1, d.post, d.comb }, { d.h0 });
    if (!L.mix_a || (!L.cn_a && !L.col_a && !L.pcn_a) || !L.mix_f || !L.post_f ||
        (!L.pcn_f && (!L.post_a || (!L.cn_f && (!L.col_f || !L.norm_f)))))
        return RAD_E_INVAL;
    return RAD_OK;
}

/* Everything of the drafter past the trunk's head (declaration order is the buffer planner's
 * liveness: the drafter's passes run after the whole trunk step, as arch/llama_fp8 declares its own). */
/* The DSpark Markov walk over the whole vocabulary (libr4d dspark_walk_step, r4d_ds41_walk.hip), as the
 * reference implementation walks, in place of the re-rank of the head's top `cand` (RadBuildCtx::dspark_walk,
 * the `dspark-walk` setting). The kernel's form 0: a thread reads its succ row. The drafter only proposes and the
 * trunk verifies, so the greedy text does not depend on it; returns -1 for the re-rank, else the kernel form. */
static int dsp_walk_form(const RadBuildCtx* ctx) { return ctx->dspark_walk ? 0 : -1; }

static int dsp_declare(RadBuilder* b, Model& m, const RadBuildCtx* ctx) {
    auto& g = m.g;
    auto& nm = m.nm;
    const auto& c = m.c;
    auto& d = m.dsp;
    const int64_t T = g.max_tok, Q = d.Q, D = c.n_embd, HD = g.n_head * c.head_dim, hd = c.head_dim;
    const int64_t R = d.cand;
    auto bf = [&](const char* n, std::initializer_list<int64_t> s) { return decl_b(b, nm.f("%s", n), RAD_BF16, s); };

    /* ---- buffers: the context pass (a trunk step's rows), the query pass (Q rows), the head */
    d.c = bf("dspark_main", { T, D });
    d.cn = bf("dspark_main_normed", { T, D });
    d.ckv = bf("dspark_ctx_kv", { T, hd });
    d.ckvn = bf("dspark_ctx_kv_normed", { T, hd });
    d.x = bf("dspark_collapsed", { Q, D });
    d.xn = bf("dspark_normed", { Q, D });
    d.h0 = bf("dspark_streams", { Q, c.hc * D });
    d.h1 = bf("dspark_streams_next", { Q, c.hc * D });
    d.pre_a = decl_b(b, nm.f("dspark_pre_attn"), RAD_F32, { Q, c.hc });
    d.pre_f = decl_b(b, nm.f("dspark_pre_ffn"), RAD_F32, { Q, c.hc });
    d.post = decl_b(b, nm.f("dspark_post"), RAD_F32, { Q, c.hc });
    d.comb = decl_b(b, nm.f("dspark_comb"), RAD_F32, { Q, c.hc * c.hc });
    d.qr = bf("dspark_q_lora", { Q, c.q_lora });
    d.qrn = bf("dspark_q_lora_normed", { Q, c.q_lora });
    d.q = bf("dspark_q", { Q, HD });
    d.kv_ = bf("dspark_kv", { Q, hd });
    d.kvn = bf("dspark_kv_normed", { Q, hd });
    d.o = bf("dspark_attn_o", { Q, HD });
    d.oa = bf("dspark_attn_o_lora", { Q, m.gr * c.o_rank });
    d.attn_out = bf("dspark_attn_out", { Q, D });
    d.poff = decl_b(b, nm.f("dspark_pos_offset"), RAD_I32, { Q, 1 });
    d.apos = decl_b(b, nm.f("dspark_attn_pos"), RAD_I32, { Q, 1 });
    {
        MoeQ::Src s0{};
        moe_names(m, d.base, &s0);
        s0.cfg.n_expert_all = d.n_expert;
        s0.cfg.n_expert = d.ne_rank;
        s0.cfg.expert_base = d.ne_base;
        s0.cfg.probed_expert = d.ne_base;
        s0.cfg.allow_mxfp4 = 1;
        d.moe_cfg0 = s0.cfg;
        DS_TRY(MoeQ::probe(b, nm, d.base, s0, &d.moe_cfg0));
    }
    d.act.x = bf("dspark_ffn_normed", { Q, D });
    d.act.q8 = decl_b(b, nm.f("dspark_ffn_act_q8"), RAD_I8, { Q, D });
    d.act.s8 = decl_b(b, nm.f("dspark_ffn_act_s8"), RAD_F32, { Q, scale_groups(D) });
    if (d.moe_cfg0.expert_mx) {
        d.act.group = RAD_MX_GROUP;
        d.act.q = decl_b(b, nm.f("dspark_ffn_normed.q"), RAD_F8E4M3, { Q, D });
        d.act.s = decl_b(b, nm.f("dspark_ffn_normed.s"), RAD_F32, { Q, D / RAD_MX_GROUP });
    }
    auto& mw = d.mw;
    mw.x = d.x;
    mw.h = d.act;
    if (moe_int8_arm(d.moe_cfg0)) {
        mw.hr.q8 = decl_b(b, nm.f("dspark_ffn_rot_q8"), RAD_I8, { Q, D });
        mw.hr.s8 = decl_b(b, nm.f("dspark_ffn_rot_s8"), RAD_F32, { Q, scale_groups(D) });
        mw.hr.g8 = RAD_SCALE_GROUP;
        mw.hr.q8_fed = mw.hr.q8_rot = true;
    } else if (d.moe_cfg0.expert_rot) {
        mw.hr.q = decl_b(b, nm.f("dspark_ffn_rot.q"), RAD_F8E4M3, { Q, D });
        mw.hr.s = decl_b(b, nm.f("dspark_ffn_rot.s"), RAD_F32, { Q, scale_groups(D) });
    }
    mw.logits = decl_b(b, nm.f("dspark_router_logits"), RAD_F32, { Q, d.n_expert });
    mw.ids = decl_b(b, nm.f("dspark_expert_ids"), RAD_I32, { Q, d.top_k });
    mw.ew = decl_b(b, nm.f("dspark_expert_weights"), RAD_F32, { Q, d.top_k });
    mw.eoff = decl_b(b, nm.f("dspark_expert_offsets"), RAD_I32, { d.n_expert + 1 });
    /* Persistent for the same reason as the trunk's (expert_counts above). */
    mw.ecnt = decl_b(b, nm.f("dspark_expert_counts"), RAD_I32, { d.n_expert }, RAD_BUF_PERSIST);
    mw.sorted = decl_b(b, nm.f("dspark_expert_sorted"), RAD_I32, { Q * d.top_k });
    mw.egu = bf("dspark_expert_gate_up", { Q * d.top_k, 2 * c.n_ff });
    mw.eff.x = bf("dspark_expert_ff", { Q * d.top_k, c.n_ff });
    if (moe_int8_arm(d.moe_cfg0)) {
        mw.eff.q8 = decl_b(b, nm.f("dspark_expert_ff.q8"), RAD_I8, { Q * d.top_k, c.n_ff });
        mw.eff.s8 = decl_b(b, nm.f("dspark_expert_ff.s8"), RAD_F32,
                           { Q * d.top_k, scale_groups(c.n_ff) });
        mw.eff.g8 = RAD_SCALE_GROUP;
        mw.eff.q8_fed = mw.eff.q8_rot = true;
    } else if (d.moe_cfg0.expert_mx) {
        mw.eff.group = RAD_MX_GROUP;
        mw.eff.q = decl_b(b, nm.f("dspark_expert_ff.q"), RAD_F8E4M3, { Q * d.top_k, c.n_ff });
        mw.eff.s = decl_b(b, nm.f("dspark_expert_ff.s"), RAD_F32,
                          { Q * d.top_k, c.n_ff / RAD_MX_GROUP });
    } else if (!d.moe_cfg0.expert_bf16 && !d.moe_cfg0.expert_ggml) {
        mw.eff.q = decl_b(b, nm.f("dspark_expert_ff.q"), RAD_F8E4M3, { Q * d.top_k, c.n_ff });
        mw.eff.s = decl_b(b, nm.f("dspark_expert_ff.s"), RAD_F32,
                          { Q * d.top_k, scale_groups(c.n_ff) });
    }
    mw.edn = bf("dspark_expert_down", { Q * d.top_k, D });
    if (g.n_ff > 0) {
        mw.sgu = bf("dspark_shared_gate_up", { Q, 2 * g.n_ff });
        mw.sff.x = bf("dspark_shared_ff", { Q, g.n_ff });
        mw.sff.q8 = decl_b(b, nm.f("dspark_shared_ff.q8"), RAD_I8, { Q, g.n_ff });
        mw.sff.s8 = decl_b(b, nm.f("dspark_shared_ff.s8"), RAD_F32, { Q, scale_groups(g.n_ff) });
    }
    mw.sout = bf("dspark_shared_out", { Q, D });
    mw.sgate = bf("dspark_shared_one", { Q, 1 });
    d.fin = bf("dspark_final", { Q, D });
    d.rows = bf("dspark_head_in", { Q, D });
    d.logits = decl_b(b, nm.f("dspark_logits"), RAD_F32, { Q, g.n_vocab });
    d.cand_ = decl_b(b, nm.f("dspark_cand"), RAD_I32, { Q, R });
    d.unary = decl_b(b, nm.f("dspark_unary"), RAD_F32, { Q, R });
    if (g.world > 1) {
        d.pairs = decl_b(b, nm.f("dspark_pairs"), RAD_F32, { Q, R, 2 });
        d.gath = decl_b(b, nm.f("dspark_pairs_all"), RAD_F32, { Q, (int64_t)g.world * R, 2 });
    }
    /* The proposal buffer (RadDrafterDecl::proposal), `block` tokens a sequence. */
    d.tokens = decl_b(b, nm.f("dspark_tokens"), RAD_I32, { g.max_seqs, d.block });
    if (!d.c || !d.cn || !d.ckv || !d.ckvn || !d.x || !d.h0 || !d.logits || !d.tokens) return RAD_E_INVAL;

    /* ---- weights */
    d.st.resize((size_t)d.n_stage);
    for (int s = 0; s < d.n_stage; ++s) DS_TRY(dsp_stage_weights(b, m, d.st[(size_t)s], s));
    const int64_t nt = (int64_t)d.taps.size();
    /* The context pass runs on the attention ranks only (an attention-zero rank keeps no keys). */
    if (!m.zero) {
        d.fc = lw(b, m, nm.f("dspark.fc.weight"), D, nt * D, grp_model());
        d.main_norm = wt(b, nm.f("dspark.enc.output_norm.weight"), RAD_F32, { D }, grp_model());
        if (!d.fc || !d.main_norm) return RAD_E_INVAL;
    }
    d.norm = wt(b, nm.f("dspark.output_norm.weight"), RAD_F32, { D }, grp_model());
    /* The Markov head's tables, [vocab, rank] each and replicated: the walk gathers rows by global id. */
    d.mk1 = wt(b, nm.f("dspark.markov_w1.weight"), RAD_BF16, { c.n_vocab, d.rank }, grp_model(), RAD_ACCESS_VOCAB);
    d.mk2 = wt(b, nm.f("dspark.markov_w2.weight"), RAD_BF16, { c.n_vocab, d.rank }, grp_model(), RAD_ACCESS_VOCAB);
    if (!d.norm || !d.mk1 || !d.mk2) return RAD_E_INVAL;

    /* ---- the context pass, and the drafter's window cache: the context keys of every committed
     * position plus, past them, the block keys a query pass writes (the next context pass overwrites
     * them). Declared right before the first store, whose block_size fixes the group's. */
    RadKVGroupDecl kd{};
    kd.kind = RAD_KV_WINDOW;
    kd.dtype = m.packed_window ? RAD_F8E4M3 : RAD_BF16;
    kd.window = c.window + d.block + g.max_spec;
    kd.n_head_kv = 1;
    kd.head_dim = m.packed_window ? rad_kvf_bytes(RAD_KVF_E4M3_UE8M0_32, hd) / 2 : hd / 2;
    const std::vector<RadParam> stp = { RAD_RANGE("M", 1, T), RAD_INT("head_dim", hd / 2), RAD_INT("n_head_kv", 1),
                                        RAD_INT("block_size", 16), RAD_STR("kv_dtype", m.window_type()) };
    if (m.zero) {
        if (!(d.kv = rad_decl_kv_group(b, nm.f("kv_dspark"), &kd))) return RAD_E_INVAL;
        d.sizing = op(b, "kv_store", stp, {}, { d.ckvn }, {});   /* fixes the block size; never issued */
    } else {
        d.c_tab = op(b, "rope_table",
                     { RAD_RANGE("M", 1, T), RAD_INT("rot", c.rope), RAD_F64("theta", c.theta),
                       RAD_F64("scale", 1.0), RAD_STR("dtype", "f32") },
                     {}, {}, { m.cs_a });
        d.c_fc = linear(b, m, T, d.fc, D, nt * D, d.src, d.c);
        d.c_norm = rmsnorm(b, m, T, d.main_norm, D, d.c, d.cn);
        for (auto& L : d.st) {
            L.d_kv = linear(b, m, T, L.wkv, hd, D, d.cn, d.ckv);
            /* Context uses trunk rows, query uses block rows. Resolve the two shapes independently. */
            L.d_kv_f = norm_rope_rt(b, m, T, L.kv_norm, hd, 32, "fp8_e4m3", "ue8m0", d.ckv, d.ckvn, m.cs_a);
            if (!L.d_kv_f) {
                L.d_kvn = rmsnorm(b, m, T, L.kv_norm, hd, d.ckv, d.ckvn);
                L.d_kvrope = rope_rows(b, m, T, 1, hd, 0, d.ckvn, m.cs_a);
                L.d_kvq = roundtrip(b, T, hd, 32, "fp8_e4m3", "ue8m0", d.ckvn);
            }
            if (!d.kv && !(d.kv = rad_decl_kv_group(b, nm.f("kv_dspark"), &kd))) return RAD_E_INVAL;
            L.d_kvst = op(b, "kv_store", stp, {}, { d.ckvn }, {});
            if (!L.d_kv || (!L.d_kv_f && (!L.d_kvn || !L.d_kvrope)) || !L.d_kvst) return RAD_E_INVAL;
        }
        if (!d.c_tab || !d.c_fc || !d.c_norm) return RAD_E_INVAL;
    }
    d.kv_bs = rad_kv_block_size(b, d.kv);
    if (d.kv_bs < 1) return RAD_E_INVAL;
    for (const auto& L : d.st) DS_TRY(rad_bind_layer_kv(b, L.l, d.kv));
    if (m.zero) DS_TRY(rad_kv_group_zero(b, d.kv));

    /* ---- the query pass: [anchor, noise ...] embedded by the trunk's table into hc copies */
    const auto tt = m.wty.find(m.token);
    if (tt != m.wty.end())
        d.embed = op(b, "embed_lookup_ggml",
                     { RAD_RANGE("M", 1, Q), RAD_INT("n_embd", D), RAD_INT("n_vocab", g.n_vocab),
                       RAD_STR("type", tt->second), RAD_STR("dtype", "bf16"), RAD_INT("vocab_offset", g.vocab_off) },
                     { m.token }, {}, { d.x });
    else
        d.embed = op(b, "embed_lookup",
                     { RAD_RANGE("M", 1, Q), RAD_INT("n_embd", D), RAD_INT("n_vocab", g.n_vocab),
                       RAD_STR("dtype", "bf16"), RAD_INT("vocab_offset", g.vocab_off) },
                     { m.token }, {}, { d.x });
    if (g.world > 1)
        d.embed_ar = op(b, "all_reduce",
                        { RAD_INT("world_size", g.world), RAD_RANGE("numel", D, Q * D), RAD_STR("dtype", "bf16"),
                          RAD_INT("exact", 1) },
                        {}, { d.x }, { d.x });
    d.expand = op(b, "cast", { RAD_RANGE("M", 1, Q), RAD_INT("n", D), RAD_STR("from", "bf16"), RAD_STR("to", "bf16") },
                  {}, { d.x }, { d.h0 });
    d.pre0 = op(b, "fill", { RAD_RANGE("M", 1, Q), RAD_INT("n", c.hc), RAD_STR("dtype", "f32"), RAD_F64("value", 0.0) },
                {}, {}, { d.pre_f });
    d.pre1 = op(b, "fill", { RAD_RANGE("M", 1, Q), RAD_INT("n", 1), RAD_STR("dtype", "f32"), RAD_F64("value", 1.0) },
                {}, {}, { d.pre_f });
    if ((m.trim & kTrimOnes) && g.n_ff > 0)
        d.shared_one = op(b, "fill", { RAD_RANGE("M", 1, Q), RAD_INT("n", 1),
                                       RAD_STR("dtype", g.dtype), RAD_F64("value", 1.0) },
                          {}, {}, { d.mw.sgate });
    if (!m.zero) {
        d.q_tab = op(b, "rope_table",
                     { RAD_RANGE("M", 1, Q), RAD_INT("rot", c.rope), RAD_F64("theta", c.theta), RAD_F64("scale", 1.0),
                       RAD_STR("dtype", "f32") },
                     {}, {}, { m.cs_a });
    }
    /* apos = position + (block - 1 - row % block): each row at its block's last position. */
    d.poff_op = op(b, "iota", { RAD_RANGE("M", 1, Q), RAD_INT("start", d.block - 1), RAD_INT("step", -1),
                                RAD_INT("period", d.block) },
                   {}, {}, { d.poff });
    d.apos_op = op(b, "add", { RAD_RANGE("M", 1, Q), RAD_INT("n", 1), RAD_STR("dtype", "i32") }, {}, { d.poff },
                   { d.apos });
    if (!d.embed || !d.expand || !d.pre0 || !d.pre1 || (!m.zero && !d.q_tab) || !d.poff_op || !d.apos_op) return RAD_E_INVAL;
    for (size_t si = 0; si < d.st.size(); ++si) DS_TRY(dsp_stage_ops(b, m, d.st[si], (int)si));

    /* ---- the head: the last stage's ffn gates collapse the streams, its norm, the trunk's lm_head */
    if (!d.st.empty()) {
        d.pcn_fin = post_collapse_norm(b, m, Q, d.norm, d.act.x, d.h1, d.h0, d.pre_f, d.x,
                                       d.fin, d.post, d.comb);
        if (d.pcn_fin && !m.zero && g.world == 4 && m.ar_pcn4) {
            const int wmode = (!g.wire_exact && g.world == 4) ? 6 : 0;
            d.ar_pcn_fin = ar_post_collapse_norm(b, m, Q, wmode, d.norm, d.act.x, d.h1, d.post,
                                                 d.comb, d.h0, d.pre_f, d.x, d.fin);
        }
    }
    if (!d.pcn_fin) d.cn_fin = collapse_norm(b, m, Q, d.norm, d.h0, d.pre_f, d.x, d.fin);
    if (!d.pcn_fin && !d.cn_fin) {
        d.contract = op(b, "mhc_collapse", { RAD_RANGE("M", 1, Q), RAD_INT("n", D), RAD_INT("hc", c.hc), RAD_STR("dtype", "bf16") },
                        {}, { d.h0, d.pre_f }, { d.x });
        d.fnorm = rmsnorm(b, m, Q, d.norm, D, d.x, d.fin);
    }
    if (!m.zero && g.world == 4 && m.ar_pcn4) {
        const bool ti8 = !g.wire_exact && g.world == 4;
        const int64_t ar_cap = std::min<int64_t>(Q, ar_pcn_max_rows(g.world));
        for (size_t si = 0; si < d.st.size(); ++si) {
            const bool has_next_ar = (si + 1 < d.st.size()) ? (d.st[si + 1].ar_pcn_a != 0)
                                                            : (d.ar_pcn_fin != 0);
            if (!has_next_ar) continue;
            d.st[si].moe.ar_out = true;
            d.st[si].moe.ar_out_take = ti8 ? kArOutBoth : kArOutExact;
            d.st[si].moe.ar_out_rows = ar_cap;
        }
    }
    if (!m.zero && g.world > 1 && !ctx->weight_prefetch_off) {
        const int64_t pf_bytes = ds41_prefetch_bytes();
        if (pf_bytes > 0) {
            for (size_t si = 0; si < d.st.size(); ++si) {
                auto& L = d.st[si];
                L.pf_f_w = L.moe.sh_gate_up.w ? L.moe.sh_gate_up.w : L.moe.glm_router.projection;
                if (L.pf_f_w) L.pf_f = decl_prefetch(b, L.pf_f_w, pf_bytes);
                L.pf_a_w = (si + 1 < d.st.size()) ? d.st[si + 1].wq_a : m.head;
                if (L.pf_a_w) L.pf_a = decl_prefetch(b, L.pf_a_w, pf_bytes);
            }
        }
    }
    d.gather = op(b, "gather_rows", { RAD_RANGE("M", 1, Q), RAD_INT("n", D), RAD_STR("dtype", "bf16") }, {},
                  { d.fin }, { d.rows });
    d.head = logits_head(b, m, Q, d.rows, d.logits, "dspark_head_bf16", d.head_bf16, d.head_cast);
    /* The candidates: this rank's top-R of its vocabulary shard, merged to the global top-R across
     * ranks (ties to the lower id, as an unsharded top-R). */
    if (g.world > 1) {
        d.topk = op(b, "row_topk", { RAD_RANGE("M", 1, Q), RAD_INT("N", g.n_vocab), RAD_INT("R", R),
                                     RAD_INT("vocab_off", g.vocab_off), RAD_STR("dtype", "f32") },
                    {}, { d.logits }, { d.cand_, d.unary, d.pairs });
        d.pgather = op(b, "all_gather", { RAD_INT("world_size", g.world), RAD_INT("numel", Q * R * 2),
                                          RAD_STR("dtype", "f32"), RAD_INT("row", R * 2) },
                       {}, { d.pairs }, { d.gath });
        d.merge = op(b, "row_topk_merge", { RAD_RANGE("M", 1, Q), RAD_INT("R", R), RAD_INT("world_size", g.world),
                                            RAD_STR("dtype", "f32") },
                     {}, { d.gath }, { d.cand_, d.unary });
        if (!d.pgather || !d.merge) return RAD_E_INVAL;
    } else {
        d.topk = op(b, "row_topk", { RAD_RANGE("M", 1, Q), RAD_INT("N", g.n_vocab), RAD_INT("R", R), RAD_STR("dtype", "f32") },
                    {}, { d.logits }, { d.cand_, d.unary });
    }
    /* The Markov walk: logits[i] + W2 . W1[prev(i)], prev(0) the anchor, greedily (dflash_select with no
     * hidden projection is exactly that bigram over the candidates). */
    d.select = op(b, "dflash_select",
                  { RAD_RANGE("M", 1, g.max_seqs), RAD_INT("steps", d.block), RAD_INT("top_k", R),
                    RAD_INT("rank", d.rank), RAD_INT("n_vocab", c.n_vocab), RAD_INT("anchor_stride", d.block),
                    RAD_STR("dtype", "bf16") },
                  { d.mk1, d.mk2 }, { d.cand_, d.unary }, { d.tokens });
    if ((!d.pcn_fin && !d.cn_fin && (!d.contract || !d.fnorm)) || !d.gather || !d.head || !d.topk || !d.select)
        return RAD_E_INVAL;
    if (ctx->draft_coupling) {
        /* One state per predicted token, including the anchor's prediction. DSpark
         * predicts block tokens, whereas a conventional masked block predicts block - 1. */
        if (d.block > RAD_MTP_COUPLE_MAX_ROUNDS || R > RAD_DFLASH_COUPLE_MAX_K ||
            d.rank > RAD_DFLASH_COUPLE_MAX_R || d.rank % RAD_DFLASH_EDGE_PARTS ||
            !rad_op_declared(b, "dflash_couple_propose")) {
            rad_note(b, "--draft-coupling on: DSpark's coupled walk takes at most %d drafts, %d "
                        "candidates and a Markov rank that is a multiple of %d up to %d",
                     RAD_MTP_COUPLE_MAX_ROUNDS, RAD_DFLASH_COUPLE_MAX_K, RAD_DFLASH_EDGE_PARTS,
                     RAD_DFLASH_COUPLE_MAX_R);
            return RAD_E_UNSUPPORTED;
        }
        d.draws = decl_b(b, nm.f("mtp_couple_draws"), RAD_U32,
                         { g.max_seqs, RAD_MTP_COUPLE_DRAW_WORDS }, RAD_BUF_PERSIST);
        d.state = decl_b(b, nm.f("mtp_couple_state"), RAD_U32,
                         { d.block, g.max_seqs, RAD_MTP_COUPLE_STATE_WORDS }, RAD_BUF_PERSIST);
        if (!d.draws || !d.state) return RAD_E_INVAL;
        d.propose = op(b, "dflash_couple_propose",
                       { RAD_RANGE("M", 1, g.max_seqs), RAD_INT("steps", d.block), RAD_INT("top_k", R),
                         RAD_INT("rank", d.rank), RAD_INT("n_vocab", c.n_vocab), RAD_INT("anchor_stride", d.block),
                         RAD_INT("max_rounds", d.block), RAD_F64("q_temp", d.q_temp) },
                       { d.mk1, d.mk2 }, { d.cand_, d.unary, d.draws, d.tokens }, { d.tokens, d.state });
        if (!d.propose || !rad_op_resolved(b, d.propose)) return RAD_E_UNSUPPORTED;
        rad_note(b, "DSpark coupled walk over %lld candidates, draft temperature %g. "
                    "Sampling preserves the target distribution but can change fixed-seed tokens.",
                 (long long)R, d.q_temp);
    }
    /* The full-vocabulary walk beside it, under dspark-walk (dsp_walk_form). Every
     * rank scores its own vocabulary shard (the head's logits are vocab-sharded) and the ranks agree on each
     * step's token through one all_gather of a u64 key (in a 16-byte slot) a sequence: the score's ordered bits
     * and the id's complement, ties to the lower id, so every rank derives the same token from the same gathered
     * bytes. A step costs a shard scan and a gather; the last merge writes the last token. One rank: the
     * reference op dflash_markov_greedy_f32 over the whole vocabulary. Declared after the top-K walk, so the
     * planner keeps the logits live to the last step. Where no loaded kernel serves it, nothing is issued and
     * the top-K walk runs. */
    if (!ctx->draft_coupling) if (const int wform = dsp_walk_form(ctx); wform >= 0) {
        d.wseqs = Q / d.block;
        d.wform = wform;
        const int64_t KR = ds41walk::plane_rows(d.block, d.wseqs);
        bool wok = d.wseqs >= 1;
        if (wok && g.world > 1 && !rad_op_declared(b, "dspark_walk_step")) {
            wok = false;   /* no loaded kernel plugin declares it (libr4d does) */
        } else if (wok && g.world > 1) {
            /* 16-byte key slots (ds41_walk_geom.h): the card's all-gather moves whole 16-byte words a row. */
            d.wkeys = decl_b(b, nm.f("dspark_walk_keys"), RAD_F32, { KR, ds41walk::keys_cols() });
            d.wgath = decl_b(b, nm.f("dspark_walk_keys_all"), RAD_F32, { KR, ds41walk::gath_cols(g.world) });
            d.wfill = op(b, "fill", { RAD_RANGE("M", 1, KR), RAD_INT("n", ds41walk::keys_cols()), RAD_STR("dtype", "f32"),
                                      RAD_F64("value", 0.0) },
                         {}, {}, { d.wkeys });
            d.wag = op(b, "all_gather", { RAD_INT("world_size", g.world), RAD_INT("numel", ds41walk::gather_numel(d.wseqs)),
                                          RAD_STR("dtype", "f32"), RAD_INT("row", ds41walk::gather_row()) },
                       {}, { d.wkeys }, { d.wgath });
            for (int64_t l = 0; l <= d.block; ++l) {
                const rad_op w = op(b, "dspark_walk_step",
                                    { RAD_RANGE("M", 1, d.wseqs), RAD_INT("step", l), RAD_INT("steps", d.block),
                                      RAD_INT("rank", d.rank), RAD_INT("n_vocab", c.n_vocab), RAD_INT("N", g.n_vocab),
                                      RAD_INT("vocab_off", g.vocab_off), RAD_INT("world", g.world),
                                      RAD_INT("anchor_stride", d.block), RAD_STR("dtype", "f32"),
                                      RAD_INT("form", wform) },
                                    { d.mk1, d.mk2 }, { d.logits, d.wgath, d.wkeys }, { d.wkeys, d.tokens });
                wok = wok && w && rad_op_resolved(b, w);   /* declared, and a kernel serves it on this device */
                d.wstep.push_back(w);
            }
            wok = wok && d.wkeys && d.wgath && d.wfill && d.wag && rad_op_resolved(b, d.wfill) &&
                  rad_op_resolved(b, d.wag);
        } else if (wok) {
            const int64_t tiles = (c.n_vocab + 63) / 64;
            d.wts = decl_b(b, nm.f("dspark_walk_tile_scores"), RAD_F32, { d.wseqs, tiles });
            d.wtt = decl_b(b, nm.f("dspark_walk_tile_tokens"), RAD_I32, { d.wseqs, tiles });
            d.wmarkov = op(b, "dflash_markov_greedy_f32",
                           { RAD_RANGE("M", 1, d.wseqs), RAD_INT("steps", d.block), RAD_INT("rank", d.rank),
                             RAD_INT("n_vocab", c.n_vocab), RAD_INT("anchor_stride", d.block), RAD_STR("dtype", "bf16") },
                           { d.mk1, d.mk2 }, { d.logits }, { d.wts, d.wtt, d.tokens });
            wok = d.wts && d.wtt && d.wmarkov && rad_op_resolved(b, d.wmarkov);
        }
        if (wok) {
            rad_note(b, "DSpark: the full-vocabulary Markov walk (%s, form %d), %lld sequences a pass",
                     d.wfill ? "a dspark_walk_step a step on the rank's shard + an all_gather of the keys"
                             : "dflash_markov_greedy_f32", wform, (long long)d.wseqs);
            if (ctx->rank == 0)
                fprintf(stderr, "radiance: deepseek41: DSpark: the full-vocabulary Markov walk (%s over %d "
                                "rank(s), form %d, %lld sequences a pass; dspark-walk)\n",
                        d.wfill ? "dspark_walk_step a step + all_gather" : "dflash_markov_greedy_f32", g.world, wform,
                        (long long)d.wseqs);
        } else {
            /* Anything declared stays unissued: the top-K walk runs. */
            d.wfill = d.wag = d.wmarkov = 0;
            d.wstep.clear();
            rad_note(b, "DSpark full-vocabulary walk not declared: no kernel serves %s; the top-%lld walk only",
                     g.world > 1 ? "dspark_walk_step" : "dflash_markov_greedy_f32", (long long)R);
            if (ctx->rank == 0)
                fprintf(stderr, "radiance: deepseek41: dspark-walk is on but no loaded kernel serves %s: "
                                "the walk stays the head's top %lld\n",
                        g.world > 1 ? "dspark_walk_step" : "dflash_markov_greedy_f32", (long long)R);
        }
    }

    RadDrafterDecl drf{};
    drf.name = "dspark";
    drf.kind = RAD_DRAFT_BLOCK;
    drf.depth = (int)d.block;
    drf.block = d.block;
    drf.proposal = d.tokens;
    drf.proposal_pitch = d.block;
    /* The query block's first row reads back `window` keys before itself. */
    drf.window = c.window + 1;
    drf.mask_token = (int32_t)d.noise;
    DS_TRY(rad_declare_drafter(b, &drf));
    rad_note(b, "DSpark drafter: %d stages at absolute layers %d..%d (window-only V4 blocks, %lld experts top-%lld), "
                "taps before %zu trunk layer(s), one pass over [anchor, noise %lld x %lld] proposes %lld tokens; "
                "attention over %lld context keys + the block's own; Markov rank %lld walked over the head's top %lld; "
                "the confidence head is not applied",
             d.n_stage, d.base, d.base + d.n_stage - 1, (long long)d.n_expert, (long long)d.top_k, d.taps.size(),
             (long long)d.noise, (long long)(d.block - 1), (long long)d.block, (long long)c.window,
             (long long)d.rank, (long long)R);
    return RAD_OK;
}

/* ------------------------------------------------------------------ declare */
/* The CED prefill skip's two switches, read here so declare() can say which way they point and the
 * step can honour them. See the comment over ced_skip_after_layer for what the skip is. */
static bool ced_skip_enabled() {
    const char* s = std::getenv("RADIANCE_DS41_CED_SKIP");
    return !(s && s[0] == '0' && s[1] == '\0');
}

/* The layer the skip cuts after: the last layer that writes a global compressed/index KV, or -1
 * when this model has none (nothing below it covers a chunk's tail). */
static int ced_skip_layer(const Cfg& c) {
    int max_src = -1;
    for (int64_t s : c.kv_src)
        if ((int)s > max_src) max_src = (int)s;
    if (max_src < 0 || max_src + 1 >= c.n_layer) return -1;
    /* An Engram layer above it reads n-gram tables the skip would leave unwritten. */
    for (int64_t p : c.ple)
        if (p > max_src) return -1;
    return max_src;
}

/* The prompt tokens a chunk must have after it for the skip to be exact, and the tokens of the chain
 * a snapshot or a logits row needs behind it.
 *
 * A query at row t reads the sliding window's keys over [t - window, t] (drf.window = window + 1,
 * deepseek41.cpp:2672), so each layer above the source costs one window per row it carries. A
 * snapshot at P carries layer n_layer-1's window rows over [P-128, P), and the last row's logits read
 * layer n_layer-1's input at n-1, one row past the window: after the chunk that started at s ran
 * layers 0..`after`, the missing chain is (n_layer - 1 - after) windows plus that one row, so
 * (n_layer - after) windows covers it with a spare window for the quantum the tail snapshot snaps to.
 * `after` is the last layer the chunks below a snapshot run, which is the KV source layer. */
static int64_t ced_skip_margin(const Cfg& c, int after) {
    bool replay = false;
    if (const char* s = std::getenv("RADIANCE_DS41_CED_REPLAY"))
        if (!std::strcmp(s, "1")) replay = true;
    return replay ? c.window : (c.n_layer - after) * c.window;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->is_draft || ctx->rank < 0 || ctx->rank >= MAX_RANKS)
        return RAD_E_INVAL;
    /* fp8: the compressed latent and index-key entries as block-scaled E4M3 (rad_kv_fp8.h). Each
     * holds quant_roundtrip's values (e2m1 codes x an E4M3 scale a 16; x a power of two a 32), which
     * E4M3 codes and a scale byte a block hold exactly, so the attention reads the bf16 cache's
     * bits. The window, the compressor's tail, the Engram and the drafter stay as they are. */
    if (ctx->kv_dtype && ctx->kv_dtype != RAD_BF16 && ctx->kv_dtype != RAD_F8E4M3) {
        fprintf(stderr, "radiance: deepseek41: --kv-cache-dtype %s; its caches hold bf16, or with "
                        "fp8 the compressed latent and index keys as exact E4M3 entries\n",
                rad_dtype_name(ctx->kv_dtype));
        return RAD_E_UNSUPPORTED;
    }
    /* A sizing declare (shape_probe) runs after the real one and leaves it in place; see
     * probe_model. */
    const Model* real = ctx->shape_probe ? models[ctx->rank].get() : nullptr;
    if (ctx->shape_probe && !real) return RAD_E_STATE;
    auto& slot = ctx->shape_probe ? probe_model : models[ctx->rank];
    slot = std::make_unique<Model>();
    auto& m = *slot;
    if (ctx->kv_dtype == RAD_F8E4M3) {
        m.lat_kvf = RAD_KVF_E4M3_E4M3_16;
        m.idx_kvf = RAD_KVF_E4M3_UE8M0_32;
    }
    m.nm = Names(ctx->scope);
    auto& nm = m.nm;
    DS_TRY(read_cfg(m.c, meta));
    // Cache row formats depend on the head dimensions, independent of sharding.
    const bool packed_layout = ctx->kv_dtype == RAD_F8E4M3 && m.c.head_dim == 512 &&
                               m.c.idim == 128 && m.c.n_layer == 40;
    const char* pack = std::getenv("RADIANCE_DS41_PACK_KV");
    if (!pack && packed_layout) pack = "1";
    if (pack && std::strcmp(pack, "0")) {
        if (!packed_layout) return RAD_E_UNSUPPORTED;
        const bool both = !std::strcmp(pack, "1");
        m.packed_window = both || !std::strcmp(pack, "window");
        if (both || !std::strcmp(pack, "global")) {
            m.lat_kvf = RAD_KVF_E2M1_E4M3_16;
            m.idx_kvf = RAD_KVF_E2M1_UE8M0_32;
        } else if (!m.packed_window) return RAD_E_INVAL;
        rad_note(b, "DS41 packed KV v1, row bytes latent=%lld index=%lld window=%lld",
                 (long long)rad_kvf_bytes(m.lat_kvf,512), (long long)rad_kvf_bytes(m.idx_kvf,128),
                 (long long)(m.packed_window ? 528 : 1024));
    }
    m.trim = step_trims;
    if (const char* s = std::getenv("RADIANCE_DS41_AR_PCN4")) m.ar_pcn4 = !std::strcmp(s, "1");
    if (const char* s = std::getenv("RADIANCE_DS41_DEDUP_Q")) m.dedup_q = !std::strcmp(s, "1");
    if (const char* s = std::getenv("RADIANCE_DS41_QKV_MULTI")) m.qkv_multi = !std::strcmp(s, "1");
    if (const char* s = std::getenv("RADIANCE_DS41_INDEX_SHORT")) m.idx_short = !std::strcmp(s, "1");
    if (const char* s = std::getenv("RADIANCE_DS41_FUSE_CONN"))
        m.fuse_conn = !*s || std::strcmp(s, "0") != 0;
    if (const char* s = std::getenv("RADIANCE_DS41_ENGRAM_GATHER_AHEAD"))
        m.gather_ahead = !*s || std::strcmp(s, "0") != 0;
    if (const char* s = std::getenv("RADIANCE_DS41_SPLIT_INDEX"))
        m.split_index = !*s || std::strcmp(s, "0") != 0;
    if (const char* s = std::getenv("RADIANCE_DS41_STEP_TRIM")) m.trim = std::atoi(s) & 7;
    if (const char* s = std::getenv("RADIANCE_DS41_DSPARK_CAND")) {
        const int v = std::atoi(s);
        if (v >= 1 && v <= 32) m.dsp_cand = v;
    }
    if (const char* s = std::getenv("RADIANCE_DS41_COUPLE_QTEMP")) {
        const double v = std::atof(s);
        if (v > 0.0 && v <= 1e6) m.couple_qtemp = v;
    }
    if (const char* value = std::getenv("RADIANCE_DS41_QB_NORM")) m.fuse_qb = !std::strcmp(value, "1");
    m.release = is_release(meta);
    m.vl = ctx->max_enc_patches > 0;
    m.n_stage = (int)gi(meta, "nextn_predict_layers", 0);
    naming = &m;
    DS_TRY(geometry(m, ctx));
    DS_TRY(dsp_config(b, m, meta, ctx));
    const auto& c = m.c;
    auto& g = m.g;
    int64_t rmin = 0;
    for (int l = 0; l < c.n_layer; ++l)
        if (c.ratio[(size_t)l] > 0 && (rmin == 0 || c.ratio[(size_t)l] < rmin)) rmin = c.ratio[(size_t)l];
    m.work = g.max_tok + g.max_seqs;
    /* What a sizing declare keeps at the real declare's height, because the step issues it there
     * whatever the step's rows (every other activation is addressed by the step's own rows, T):
     * - the compressor's work rows (comp_stage, comp_page, comp_bpos and the compressed rows after
     *   them: comp_pooled, comp_latent, index_k ...), issued at m.work at a tailed source;
     * - the DSpark drafter's query-pass planes, Q rows (block rows a drafting sequence), and the
     *   walk's planes sized from Q. A query pass runs at the level that holds its rows, and the core
     *   lends nothing below max_seqs * (1 + depth) rows, so these are the real ones at every level
     *   anyway; kept explicit so a level never declares them shorter. The context pass's rows
     *   (dspark_src, dspark_main, dspark_ctx_kv) are the trunk step's rows and follow T like the
     *   trunk's: the trunk step writes dspark_src and its context pass reads it at the same level. */
    if (real) {
        m.work = real->work;
        if (m.dsp.on && real->dsp.on) m.dsp.Q = real->dsp.Q;
    }
    m.cmax = g.max_ctx / std::max<int64_t>(rmin, 1) + 1;
    index_runs(m);
    /* Keep the real number of index_score ops so every level declares the same
     * graph. index_runs already caps the plane at min(max_tok, real->irows):
     * no run can score more rows than the step has. */
    if (real) m.iparts = real->iparts;
    DS_TRY(ep_order_build(b, m, ctx->expert_split));
    if (c.n_layer > 0) {
        const int32_t* ord0 = (!m.ep_order.empty() && !m.ep_order[0].empty())
                                  ? m.ep_order[0].data()
                                  : nullptr;
        MoeQ::Src s0{};
        moe_names(m, 0, &s0);
        s0.cfg.n_expert_all = c.n_expert;
        s0.cfg.n_expert = m.ne_rank;
        s0.cfg.expert_base = m.ne_base;
        s0.cfg.expert_ids = ord0 ? ord0 + m.ne_base : nullptr;
        s0.cfg.probed_expert = ord0 ? ord0[m.ne_base] : m.ne_base;
        s0.cfg.allow_mxfp4 = 1;
        m.moe_cfg0 = s0.cfg;
        DS_TRY(MoeQ::probe(b, nm, 0, s0, &m.moe_cfg0));
    }
    DS_TRY(buffers(b, m));
    /* The drafter's source rows, one hc-mean row a target layer, written by the trunk step. */
    if (m.dsp.on && !m.zero &&
        !(m.dsp.src = decl_b(b, nm.f("dspark_src"), RAD_BF16, { g.max_tok, (int64_t)m.dsp.taps.size() * c.n_embd })))
        return RAD_E_INVAL;

    const int64_t T = g.max_tok, D = c.n_embd;
    /* The vocabulary is split over the ranks (shard_extent): the lookup gives zeros outside this
     * rank's rows and an all-reduce completes it; the head's logits stay sharded for the sampler. */
    const int64_t v0 = g.vocab_off, v1 = g.vocab_off + g.n_vocab;
    m.token = lw(b, m, nm.f("token_embd.weight"), g.n_vocab, D, grp_model(), RAD_SHARD_ROW, v0, v1,
                 false, RAD_ACCESS_VOCAB);
    m.head = lw(b, m, nm.f("output.weight"), g.n_vocab, D, grp_model(), RAD_SHARD_ROW, v0, v1, false,
                RAD_ACCESS_VOCAB);
    if (!m.token || !m.head) return RAD_E_INVAL;
    if (head_is_iq8r(b, m)) {
        /* shared by the trunk's head and the drafter's: one pair at the wide group, sized for either */
        const int64_t HR = std::max<int64_t>(g.max_logit_rows, m.dsp.on ? m.dsp.Q : 0);
        m.head_iq8r = true;
        m.head_q8 = decl_b(b, nm.f("head_q8"), RAD_I8, { HR, D });
        m.head_s8 = decl_b(b, nm.f("head_s8"), RAD_F32, { HR, D / RAD_I8_GROUP_WIDE });
        if (!m.head_q8 || !m.head_s8) return RAD_E_INVAL;
    }
    m.final_gain = wt(b, nm.f("output_norm.weight"), RAD_F32, { D }, grp_model());
    /* A GGUF's table in llama.cpp's blocks is gathered from them (embed_lookup_ggml). */
    const auto tt = m.wty.find(m.token);
    if (tt != m.wty.end())
        m.embed = op(b, "embed_lookup_ggml",
                     { RAD_RANGE("M", 1, T), RAD_INT("n_embd", D), RAD_INT("n_vocab", g.n_vocab),
                       RAD_STR("type", tt->second), RAD_STR("dtype", "bf16"),
                       RAD_INT("vocab_offset", g.vocab_off) },
                     { m.token }, {}, { m.xcol });
    else
        m.embed = op(b, "embed_lookup",
                     { RAD_RANGE("M", 1, T), RAD_INT("n_embd", D), RAD_INT("n_vocab", g.n_vocab),
                       RAD_STR("dtype", "bf16"), RAD_INT("vocab_offset", g.vocab_off) },
                     { m.token }, {}, { m.xcol });
    /* The encoder's rows overwrite the lookup before its reduction, so the all-reduce counts
     * each image row once (rank 0 holds them, the others zeros). */
    if (ctx->max_enc_patches > 0) RAD_ARCH_TRY(m.mrows.declare(b, T, D, m.xcol));
    if (g.world > 1)
        m.embed_ar = op(b, "all_reduce",
                        { RAD_INT("world_size", g.world), RAD_RANGE("numel", D, T * D),
                          RAD_STR("dtype", "bf16"), RAD_INT("exact", 1) },
                        {}, { m.xcol }, { m.xcol });
    m.expand = op(b, "cast",
                  { RAD_RANGE("M", 1, T), RAD_INT("n", D), RAD_STR("from", "bf16"),
                    RAD_STR("to", "bf16") },
                  {}, { m.xcol }, { m.h0 });
    /* Layer 0's attention collapses with one-hot gates: stream 0. */
    m.pre0 = op(b, "fill", { RAD_RANGE("M", 1, T), RAD_INT("n", c.hc), RAD_STR("dtype", "f32"),
                             RAD_F64("value", 0.0) },
                {}, {}, { m.pre_f });
    m.pre1 = op(b, "fill", { RAD_RANGE("M", 1, T), RAD_INT("n", 1), RAD_STR("dtype", "f32"),
                             RAD_F64("value", 1.0) },
                {}, {}, { m.pre_f });
    /* Every layer's shared arm reads the same ones plane and nothing else writes it, so one
     * fill serves the step (MoeQ::Config::shared_one_external). A rank without shared width has
     * no arm. */
    if ((m.trim & kTrimOnes) && g.n_ff > 0)
        m.shared_one = op(b, "fill", { RAD_RANGE("M", 1, T), RAD_INT("n", 1),
                                       RAD_STR("dtype", g.dtype), RAD_F64("value", 1.0) },
                          {}, {}, { m.mw.sgate });
    if (!m.zero) {
        m.rope_a = op(b, "rope_table",
                      { RAD_RANGE("M", 1, T), RAD_INT("rot", c.rope), RAD_F64("theta", c.theta),
                        RAD_F64("scale", 1.0), RAD_STR("dtype", "f32") },
                      {}, {}, { m.cs_a });
        m.rope_b_step = op(b, "rope_table",
                           { RAD_RANGE("M", 1, T), RAD_INT("rot", c.rope), RAD_F64("theta", c.comp_theta),
                             RAD_F64("scale", 1.0), RAD_STR("dtype", "f32"),
                             RAD_F64("yarn_factor", c.yarn_factor > 1.0 ? c.yarn_factor : 0.0),
                             RAD_F64("yarn_low", c.yarn_low), RAD_F64("yarn_high", c.yarn_high),
                             RAD_F64("yarn_magnitude", 1.0) },
                           {}, {}, { m.cs_b });
    }
    if (!c.ple.empty()) {
        m.tmap = wt(b, "deepseek41.engram.token_map", RAD_I32, { c.n_vocab }, grp_model());
        /* Bf16, or a single-level affine encoding (codes, a scale per group, an optional
         * codebook: a GGUF's IQ4_NL, Q8_0, Q4_0, or the 1214 release's E4M3 codes with an e8m0
         * scale per 32) read in place from its stored planes, since the table (103 GiB in
         * DeepSeek-V4.1-Flash-1017) is too large to relayout or copy; it stays on whatever tier
         * holds the container's bytes. */
        const char* tn = nm.f("per_layer_token_embd.weight");
        if (m.release) {
            /* Every Engram layer's table, joined in layer order (the GGUF's one table). */
            for (size_t i = 0; i < c.ple.size(); i += 8) {
                std::vector<const char*> parts;
                for (size_t k = i; k < c.ple.size() && k < i + 8; ++k)
                    parts.push_back(nm.ckpt("layers.%lld.engram.embed.weight", (long long)c.ple[k]));
                RadNameMap mp = map_base(tn, RAD_MAP_CONCAT);
                for (const char* p : parts) mp.src[mp.n_src++] = p;
                DS_TRY(rad_decl_name_map(b, &mp));
            }
        } else {
            DS_TRY(map_copy(b, tn, tn));
        }
        RadEncoding te{};
        const bool known = weight_enc(b, tn, &te);
        if (!known || (rad_enc_is(&te, "plain") && te.n_planes == 1)) {
            m.ple_table = decl_w(b, tn, RAD_BF16, { c.ple_rows, c.ple_dim }, RAD_ACCESS_VOCAB,
                                 RAD_SHARD_NONE, grp_model());
            if (!m.ple_table) return RAD_E_INVAL;
        } else {
            const RadEncPlane* cp = rad_enc_plane(&te, "codes");
            const RadEncPlane* sp = rad_enc_plane(&te, "scale");
            const RadEncPlane* tp = rad_enc_plane(&te, "table");
            const int64_t G = sp ? sp->block[1] : 0;
            if (!rad_enc_is(&te, "affine") || te.transform[0] || !cp || !sp || cp->block[0] != 1 ||
                cp->block[1] != 1 || sp->block[0] != 1 || G <= 0 || c.ple_dim % G ||
                te.n_planes != 2 + (tp ? 1 : 0)) {
                char en[256];
                rad_enc_format(&te, en, sizeof en);
                fprintf(stderr, "radiance: deepseek41: the Engram table is %s; it is read as bf16 or "
                                "as codes with one scale per group of a row and an optional "
                                "codebook\n", en);
                return RAD_E_DTYPE;
            }
            m.ple_group = G;
            m.ple_codes = decl_view(b, tn, nullptr, "codes", cp->dtype, { c.ple_rows, c.ple_dim },
                                    RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
            m.ple_scale = decl_view(b, nm.f("per_layer_token_embd.scale"), tn, "scale", sp->dtype,
                                    { c.ple_rows, c.ple_dim / G }, RAD_ACCESS_VOCAB, RAD_SHARD_NONE,
                                    grp_model());
            if (tp)
                m.ple_tab = decl_view(b, nm.f("per_layer_token_embd.table"), tn, "table", tp->dtype,
                                      { tp->extent[0], tp->extent[1] }, RAD_ACCESS_PER_TOKEN,
                                      RAD_SHARD_NONE, grp_model());
            if (!m.ple_codes || !m.ple_scale || (tp && !m.ple_tab)) return RAD_E_INVAL;
        }
        m.tok_map = op(b, "token_map",
                       { RAD_RANGE("M", 1, engram_ids_ahead_on(m) ? T * (1 + kAheadChunks) : T),
                         RAD_INT("n_vocab", c.n_vocab) },
                       { m.tmap }, {}, { m.ctok });
    }
    m.layers.resize((size_t)c.n_layer);
    if (ctx->calib_dir && ctx->calib_dir[0]) {
        m.calib_lo = ctx->calib_layer_lo;
        m.calib_hi = ctx->calib_layer_hi > ctx->calib_layer_lo ? ctx->calib_layer_hi : (int)c.n_layer;
    }
    for (int l = 0; l < c.n_layer; ++l) DS_TRY(layer(b, m, m.layers[(size_t)l], l));
    /* A layer whose next consumer declared the fused form can hand it the sum. The MoE block
     * skips its own all-reduce only while the step is inside that form's row cap, so a wide
     * prefill still reduces on its own and the plain post_collapse_norm runs. */
    m.pcn_fin = post_collapse_norm(b, m, T, m.final_gain, m.act.x, m.h1, m.h0, m.pre_f, m.xcol,
                                   m.final_hidden);
    if (m.pcn_fin && !m.layers.empty() && !m.zero && g.world == 4 && m.ar_pcn4) {
        const int wmode = (!g.wire_exact && g.world == 4) ? 6 : 0;
        m.ar_pcn_fin = ar_post_collapse_norm(b, m, T, wmode, m.final_gain, m.act.x, m.h1, m.post,
                                             m.comb, m.h0, m.pre_f, m.xcol, m.final_hidden);
    }
    if (ar_pcn_world(m)) {
        const bool ti8 = !m.g.wire_exact && m.g.world == 4;
        const int64_t ar_cap = std::min<int64_t>(T, ar_pcn_max_rows(g.world));
        for (size_t i = 0; i + 1 < m.layers.size(); ++i) {
            if (!m.layers[i + 1].ar_pcn_a) continue;
            m.layers[i].moe.ar_out = true;
            m.layers[i].moe.ar_out_take = ti8 ? kArOutBoth : kArOutExact;
            m.layers[i].moe.ar_out_rows = ar_cap;
        }
        if (!m.layers.empty() && m.ar_pcn_fin) {
            m.layers.back().moe.ar_out = true;
            m.layers.back().moe.ar_out_take = ti8 ? kArOutBoth : kArOutExact;
            m.layers.back().moe.ar_out_rows = ar_cap;
        }
    }
    if (!m.zero && g.world > 1 && !ctx->weight_prefetch_off) {
        const int64_t pf_bytes = ds41_prefetch_bytes();
        if (pf_bytes > 0) {
            for (size_t i = 0; i < m.layers.size(); ++i) {
                auto& L = m.layers[i];
                L.pf_f_w = L.moe.sh_gate_up.w ? L.moe.sh_gate_up.w : L.moe.glm_router.projection;
                if (L.pf_f_w) L.pf_f = decl_prefetch(b, L.pf_f_w, pf_bytes);
                L.pf_a_w = (i + 1 < m.layers.size()) ? m.layers[i + 1].wq_a : m.head;
                if (L.pf_a_w) L.pf_a = decl_prefetch(b, L.pf_a_w, pf_bytes);
            }
        }
    }
    if (!m.pcn_fin)
        m.cn_fin = collapse_norm(b, m, T, m.final_gain, m.h0, m.pre_f, m.xcol, m.final_hidden);
    if (!m.pcn_fin && !m.cn_fin) {
        m.contract = op(b, "mhc_collapse",
                        { RAD_RANGE("M", 1, T), RAD_INT("n", D), RAD_INT("hc", c.hc), RAD_STR("dtype", "bf16") },
                        {}, { m.h0, m.pre_f }, { m.xcol });
        m.fnorm = rmsnorm(b, m, T, m.final_gain, D, m.xcol, m.final_hidden);
    }
    m.gather = op(b, "gather_rows",
                  { RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", D), RAD_STR("dtype", "bf16") },
                  {}, { m.final_hidden }, { m.logit_input });
    m.head_op = logits_head(b, m, g.max_logit_rows, m.logit_input, m.logits, "head_bf16", m.head_bf16, m.head_cast);
    if (!m.head_op) return RAD_E_INVAL;
    /* The drafter after everything the trunk step issues (llama_fp8's rule: declaration order is
     * liveness, and its passes run behind the step). */
    if (m.dsp.on) DS_TRY(dsp_declare(b, m, ctx));
    /* One line for each explicitly requested graph flag, so a run shows which layers took the form. */
    if (!ctx->shape_probe && ctx->rank == 0 &&
        (m.idx_short || std::getenv("RADIANCE_DS41_FUSE_CONN") != nullptr)) {
        int ish = 0, cq = 0, pq = 0, aq = 0, dq = 0;
        for (const auto& L : m.layers) {
            ish += L.i_short != 0;
            cq += L.cn_aq != 0;
            pq += L.pcn_aq != 0;
            aq += L.ar_pcn_aq != 0;
        }
        for (const auto& L : m.dsp.st) dq += (L.cn_aq || L.pcn_aq || L.ar_pcn_aq);
        fprintf(stderr,
                "radiance: deepseek41: rows %lld: index_short %d of %zu layers; fuse_conn cn %d pcn %d "
                "ar_pcn %d, draft stages %d of %zu\n",
                (long long)T, ish, m.layers.size(), cq, pq, aq, dq, m.dsp.st.size());
    }
    plan_query_pairs(m);
    /* The vision tower last: its blocks are separate movement units after every language layer. */
    DS_TRY(m.vis.declare(b, meta, ctx, nm, c.n_embd, (int)c.n_layer));
    rad_note(b, "DeepSeek-V4.1: %lld layers, hc %lld, window %lld, %zu kv sources, %zu index "
                "sources, %lld experts top-%lld, Engram at %zu layers",
             (long long)c.n_layer, (long long)c.hc, (long long)c.window, c.kv_src.size(),
             c.idx_src.size(), (long long)c.n_expert, (long long)c.top_k, c.ple.size());
    {
        const char* chain = std::getenv("RADIANCE_DS41_CHAIN");
        const bool chain_on = chain && !std::strcmp(chain, "1");
        rad_note(b, "DS41 speed settings: chain %s, step_trim %d, ar_pcn4 %s, dedup_q %s, "
                    "qkv_multi %s, couple_qtemp %g, dspark_cand %d, fuse_conn %s, gather_ahead %s, "
                    "split_index %s, ced_compact %s",
                 chain_on ? "on" : "off (RADIANCE_DS41_CHAIN=1 turns it on)", m.trim,
                 m.ar_pcn4 ? "on" : "off",
                 m.dedup_q ? "on" : "off", m.qkv_multi ? "on" : "off", m.couple_qtemp, m.dsp_cand,
                 m.fuse_conn ? "on" : "off", m.gather_ahead ? "on" : "off",
                 m.split_index ? "on" : "off", ced_compact_enabled() ? "on" : "off");
    }
    if (m.lat_kvf == RAD_KVF_E4M3_E4M3_16 && !m.packed_window)
        rad_note(b, "KV cache fp8: the compressed latent (E4M3, an E4M3 scale a 16) and the index keys "
                    "(E4M3, a power-of-two scale a 32) as exact entries; the window and the compressor's "
                    "tail stay bf16 / f32");
    if (g.world > 1 && m.ne_rank * g.world != c.n_expert)
        rad_note(b, "routed experts split unevenly (expert-split): rank %d holds %lld of %lld a layer, from %lld",
                 g.rank, (long long)m.ne_rank, (long long)c.n_expert, (long long)m.ne_base);
    /* The CED prefill skip's state at startup, in the log and on the graph's notes: on unless the
     * deployment set RADIANCE_DS41_CED_SKIP=0, and -- where the shapes rule it out -- why it can
     * never engage, since that is the difference between the README's prefill and a third of it. */
    {
        const bool on = ced_skip_enabled();
        const int after = ced_skip_layer(c);
        const int64_t margin = after >= 0 ? ced_skip_margin(c, after) : 0;
        /* RadBatch::n_ahead holds core/sched/batch.cpp's k_ahead_chunks steps of the following
         * prompt, so this is the most lookahead any chunk of this deployment can see. */
        const int64_t ahead = 2 * ctx->max_tok;
        const bool starved = on && after >= 0 && ahead < margin;
        rad_note(b, "CED prefill skip %s: a prompt chunk runs layers 0..%d and stops, when at least "
                    "%lld tokens of the prompt follow it%s",
                 on ? "on" : "off (RADIANCE_DS41_CED_SKIP=0)", after, (long long)margin,
                 starved ? ": never at this --max-num-batched-tokens (its lookahead is below that)" : "");
        if (!ctx->shape_probe && ctx->rank == 0) {
            if (after < 0)
                fprintf(stderr, "radiance: deepseek41: the CED prefill skip is off: this model has no "
                                "layer whose KV covers a prompt chunk's tail\n");
            else if (!on)
                fprintf(stderr, "radiance: deepseek41: the CED prefill skip is off "
                                "(RADIANCE_DS41_CED_SKIP=0): cold prefill runs every layer, about half "
                                "the speed of the default\n");
            else if (starved)
                fprintf(stderr,
                        "radiance: deepseek41: the CED prefill skip cannot engage at "
                        "--max-num-batched-tokens %lld: a prompt chunk needs %lld tokens of prompt "
                        "after it, and the lookahead is at most %lld; set --max-num-batched-tokens to "
                        "%lld or more\n",
                        (long long)ctx->max_tok, (long long)margin, (long long)ahead,
                        (long long)((margin + 1) / 2));
            else
                fprintf(stderr, "radiance: deepseek41: the CED prefill skip is on: a prompt chunk runs "
                                "layers 0..%d and stops when at least %lld tokens of prompt follow it "
                                "(RADIANCE_DS41_CED_SKIP=0 turns it off); a chunk that writes a "
                                "checkpoint runs every layer, and so do the chunks in the %lld tokens "
                                "below one\n",
                        after, (long long)margin, (long long)margin);
        }
    }
    {
        const bool on = ced_compact_enabled();
        const int after = ced_skip_layer(c);
        const int64_t margin = after >= 0 ? ced_compact_margin(c, after) : 0;
        if (on && after >= 0)
            rad_note(b, "compact prefill on (RADIANCE_DS41_CED_COMPACT): in a prefill chunk that is not "
                        "skipped, layers %d..%lld run on the last %lld rows only, or on none when no "
                        "reader reaches into the chunk",
                     after + 1, (long long)c.n_layer - 1, (long long)margin);
        else if (on)
            rad_note(b, "compact prefill on (RADIANCE_DS41_CED_COMPACT), but this model has no layer "
                        "whose KV covers a prompt chunk's tail: every layer runs on every row");
        if (!ctx->shape_probe && ctx->rank == 0 && on && after >= 0)
            fprintf(stderr, "radiance: deepseek41: compact prefill is on: layers %d..%lld run on a "
                            "prefill chunk's last %lld rows only, bit-exact against the full run\n",
                    after + 1, (long long)c.n_layer - 1, (long long)margin);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ step */
/* Layer-20 CED (Causal Encoder-Decoder) non-final prefill early exit.
 * In DeepSeek-V4.1, every global compressed KV cache and index-K cache is written at or below
 * max(kv_src) (layer 20); layers above it write only the 128-token sliding window and DSpark taps.
 * On a single-sequence non-final prefill chunk with no logits and no checkpoint snapshot, exiting
 * right after max(kv_src)'s KV/index-K write skips ~49% of layers (L20 attn+MoE and L21..39).
 *   - On unless RADIANCE_DS41_CED_SKIP=0 (the A/B escape hatch: a deployment that sets it to 0 gets
 *     the stock prompt path back on the same image).
 *   - RADIANCE_DS41_CED_REPLAY=0 (default): requires n_ahead >=
 *     (n_layer - max_kv_src) * window (2560 tokens on 40-layer DS4.1: nineteen windows of 128 for the
 *     chain behind a window row plus one spare window), 100% bit-exact (0.0000 KLD).
 *   - RADIANCE_DS41_CED_REPLAY=1: requires n_ahead >= window (128 tokens), matching DeepSeek-V4.1
 *     §3.2.2 Decoder SWA Bounded Replay.
 * A chunk is also skipped only when at least `margin` tokens of the prompt follow it, so the prompt's
 * last `margin` tokens -- including the tail snapshot the next turn resumes from -- always run
 * through all n_layer layers; and only when `RadBatch::ckpt_next` says no snapshot of this sequence
 * lies within `margin` tokens past the chunk's end, so the chunk that writes a snapshot -- wherever
 * the scheduler puts it, on the interval grid or not, in a resumed turn or after a chunk another
 * sequence shortened -- carries the whole window chain its snapshot needs. A chunk that writes a
 * checkpoint itself runs every layer as well. The lookahead n_ahead is bounded by
 * core/sched/batch.cpp's k_ahead_chunks (2) x max-num-batched-tokens, so a deployment below
 * max-num-batched-tokens 1280 can never engage the skip; declare() says so at startup. */
static int ced_skip_after_layer(const Cfg& c, const RadBatch* batch) {
    if (!ced_skip_enabled()) return -1;
    if (!batch || batch->phase != RAD_PHASE_PREFILL || batch->n_seq != 1 || batch->n_tok <= 16 ||
        batch->n_out != 0)
        return -1;
    /* A chunk that writes a checkpoint runs every layer: the snapshot carries the window pages
     * behind it, which only a chunk of this run writes. */
    if (batch->n_checkpoints != 0 || batch->ckpt_cut > 0) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            fprintf(stderr, "radiance: deepseek41: the CED skip is not taken on a chunk that writes a "
                            "checkpoint; --checkpoint-interval above the chunk width lets the chunks "
                            "between two checkpoints skip\n");
        return -1;
    }
    const int max_src = ced_skip_layer(c);
    if (max_src < 0) return -1;
    const int64_t margin = ced_skip_margin(c, max_src);
    if (batch->n_ahead < margin) return -1;
    /* A snapshot carries the window rows behind its position, and those rows are exact only when
     * the chunk that writes the snapshot began at least `margin` tokens earlier: layer L's window
     * at a row is built from layer L's window over the rows before it, so a chunk that skipped
     * leaves a hole `(L - max_src) * window` deep, one layer deeper per layer. RadBatch::ckpt_next
     * is the distance to the nearest position at which this sequence could write one; 0 means the
     * core cannot say, and anything under the margin means the chunk runs every layer. */
    if (batch->ckpt_next >= 0 && batch->ckpt_next < margin) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            fprintf(stderr, "radiance: deepseek41: the CED skip stands down while a checkpoint is %lld "
                            "tokens away: a snapshot needs the %lld tokens behind it computed by "
                            "chunks that ran every layer (--checkpoint-interval wider than the "
                            "chunk, and a multiple of it, keeps most chunks skipping)\n",
                    (long long)batch->ckpt_next, (long long)margin);
        return -1;
    }
    static std::atomic<bool> said{false};
    if (!said.exchange(true))
        fprintf(stderr, "radiance: deepseek41: the CED skip engaged: %lld-token prompt chunks run "
                        "layers 0..%d only, with at least %lld tokens of prompt behind them\n",
                (long long)batch->n_tok, max_src, (long long)batch->n_ahead);
    return max_src;
}

/* ------------------------------------------------------------------ compact prefill */
/* RADIANCE_DS41_CED_COMPACT: layers above the KV-source cut run on a non-skipped prefill chunk's
 * trailing rows [r0, T) only (the rows reachable by logits, window KV, snapshots, or drafter taps).
 * On by default after two-run card BAAB confirmation; RADIANCE_DS41_CED_COMPACT=0 turns it off. */
static bool ced_compact_enabled() {
    const char* s = std::getenv("RADIANCE_DS41_CED_COMPACT");
    return !(s && s[0] == '0' && s[1] == '\0');
}

static int64_t ced_compact_margin(const Cfg& c, int after) {
    const int64_t w = c.window;
    const int64_t chain = c.n_layer - after - 1;
    int64_t need = chain * (w - 1) + 1;
    if (chain > 0) {
        const int64_t snap = w + (chain - 1) * (w - 1);
        if (snap > need) need = snap;
    }
    if (chain >= 3) {
        const int64_t tap = (w + 32) + (chain - 3) * (w - 1);
        if (tap > need) need = tap;
    }
    const int64_t base = ced_skip_margin(c, after);
    return base > need ? base : need;
}

static CedWindow ced_compact_range(const Cfg& c, const RadBatch* batch) {
    const int64_t T = batch ? batch->n_tok : 0;
    if (!ced_compact_enabled() || !batch || T <= 0) return CedWindow{0, T};
    const int after = ced_skip_layer(c);
    const CedWindow whole{0, T};
    if (after < 0 || c.window <= 0) return whole;
    /* Refuse if any Engram layer sits above the cut (ple layers run on the whole chunk). */
    for (int64_t pl : c.ple)
        if (pl > after) return whole;
    if (batch->phase != RAD_PHASE_PREFILL || batch->n_seq != 1 || T <= 16) return whole;
    if (batch->ckpt_cut > 0 || batch->n_checkpoints > 1 || batch->n_out > 1) return whole;
    int64_t Dn = 0, DT = 0;
    batch_split(batch, &Dn, &DT);
    if (Dn != 0) return whole;

    const int64_t margin = ced_compact_margin(c, after);
    const int64_t w = c.window;
    const int64_t chain = c.n_layer - after - 1;
    const int64_t ends = T + batch->n_ahead;
    int64_t r0 = T;
    auto take = [&](int64_t need) {
        const int64_t r = need - margin + 1;
        if (r < r0) r0 = r;
    };
    take(ends - 1);
    if (chain >= 3) take(ends - (w + 32));
    if (batch->n_checkpoints > 0) take(T - w);
    if (batch->ckpt_next == 0) take(T - w);
    else if (batch->ckpt_next > 0) take(T + batch->ckpt_next - w);
    if (r0 <= 0) return whole;
    if (r0 >= T) return CedWindow{0, 0};
    return CedWindow{r0, T - r0};
}

/* The drafter's context pass (draft_pass < 0): the trunk step's rows, in order. */
static void dsp_context(RadCtx* x, Model& m, const RadBatch* batch) {
    const auto& d = m.dsp;
    const auto& g = m.g;
    const int64_t T = batch->n_tok, hd = m.c.head_dim;
    if (T <= 0 || m.zero) return;   /* an attention-zero rank keeps no keys (its cache is zeroed) */
    const auto* kb = kv_batch(batch, d.kv);
    if (!kb || !kb->slot_mapping) {
        rad_step_fail(x, "deepseek41: the DSpark cache has no slots on a context pass");
        return;
    }
    int64_t r0 = 0, rn = T;
    if (d.last_tap_T == T && d.last_tap_rn > 0 && d.last_tap_r0 + d.last_tap_rn <= T) {
        r0 = d.last_tap_r0;
        rn = d.last_tap_rn;
    }
    const RadOperand pos = praw(batch->positions + r0, RAD_I32, rn);
    RAD_ISSUE_N(x, d.c_tab, rn, pos, brows(m.cs_a, g.max_ctx));
    lin_issue(x, m, d.c_fc, rn, brows(d.src, rn), d.fc, brows(d.c, rn));
    RAD_ISSUE_N(x, d.c_norm, rn, brows(d.c, rn), RAD_W(d.main_norm), brows(d.cn, rn));
    for (const auto& L : d.st) {
        lin_issue(x, m, L.d_kv, rn, brows(d.cn, rn), L.wkv, brows(d.ckv, rn), L.reuse_context);
        if (L.d_kv_f) {
            RAD_ISSUE_N(x, L.d_kv_f, rn, brows(d.ckv, rn), RAD_W(L.kv_norm), brows(d.ckvn, rn),
                        brows(m.cs_a, g.max_ctx), pos);
        } else {
            RAD_ISSUE_N(x, L.d_kvn, rn, brows(d.ckv, rn), RAD_W(L.kv_norm), brows(d.ckvn, rn));
            RAD_ISSUE_N(x, L.d_kvrope, rn, brows(d.ckvn, rn), brows(m.cs_a, g.max_ctx), pos);
            if (L.d_kvq) RAD_ISSUE_N(x, L.d_kvq, rn, brows(d.ckvn, rn));
        }
        RAD_ISSUE_N(x, L.d_kvst, rn, bcol(d.ckvn, 0, hd / 2, rn), bcol(d.ckvn, hd / 2, hd / 2, rn),
                    praw(kb->slot_mapping + r0, RAD_I32, rn), kv_cache(d.kv, L.l));
    }
}

struct DspMixBeside {
    const Layer* L;
    const Dsp* d;
    int64_t T;
};
static void dsp_mix_f_beside(RadCtx* x, void* a) {
    const DspMixBeside& p = *(const DspMixBeside*)a;
    const Layer& L = *p.L;
    const Dsp& d = *p.d;
    const int64_t T = p.T;
    RAD_ISSUE_N(x, L.mix_f, T, brows(d.h1, T), RAD_W(L.hc_f_fn), RAD_W(L.hc_f_scale),
                RAD_W(L.hc_f_base), brows(d.pre_f, T), brows(d.post, T), brows(d.comb, T));
}

/* The drafter's query pass (draft_pass > 0): `block` rows a drafting sequence, the anchor first. */
static void dsp_query(RadCtx* x, Model& m, const RadBatch* batch) {
    const auto& d = m.dsp;
    const auto& c = m.c;
    const auto& g = m.g;
    const int64_t T = batch->n_tok, S = batch->n_seq, D = c.n_embd;
    const int64_t HD = g.n_head * c.head_dim, hd = c.head_dim;
    if (T <= 0 || S <= 0) return;
    if (T != S * d.block || T > d.Q) {
        rad_step_fail(x, "deepseek41: a DSpark query pass staged at a block this drafter has no ops for");
        return;
    }
    if (d.propose && batch->n_out != T) {
        rad_step_fail(x, "deepseek41: coupled DSpark needs a whole block and a sequence ID per drafting row");
        return;
    }
    const RadOperand pos = praw(batch->positions, RAD_I32, T);
    const RadOperand cu = praw(batch->cu_seqlens, RAD_I32, S + 1);
    const auto* kb = kv_batch(batch, d.kv);
    if (!m.zero && (!kb || !kb->slot_mapping || !kb->block_table || !kb->seqused)) {
        rad_step_fail(x, "deepseek41: the DSpark cache has no block table on a query pass");
        return;
    }

    RAD_ISSUE_N(x, d.embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.token), brows(d.x, T));
    if (d.embed_ar) RAD_ISSUE_N(x, d.embed_ar, T * D, brows(d.x, T), RAD_NONE);
    for (int64_t i = 0; i < c.hc; ++i) RAD_ISSUE_N(x, d.expand, T, brows(d.x, T), bcol(d.h0, i * D, D, T));
    RAD_ISSUE_N(x, d.pre0, T, brows(d.pre_f, T));
    RAD_ISSUE_N(x, d.pre1, T, bcol(d.pre_f, 0, 1, T));
    if (d.shared_one) RAD_ISSUE_N(x, d.shared_one, T, brows(d.mw.sgate, T));
    if (!m.zero) RAD_ISSUE_N(x, d.q_tab, T, pos, brows(m.cs_a, g.max_ctx));
    RAD_ISSUE_N(x, d.poff_op, T, brows(d.poff, T));
    RAD_ISSUE_N(x, d.apos_op, T, pos, brows(d.poff, T), brows(d.apos, T));

    /* Set where the previous stage's tail issued a connection's had_quant form (conn_hq). */
    bool conn_fed = false;
    for (size_t si = 0; si < d.st.size(); ++si) {
        const auto& L = d.st[si];
        bool fed_q = conn_fed;
        conn_fed = false;
        const bool late = !m.zero;
        const auto mix_a = [&] {
            RAD_ISSUE_N(x, L.mix_a, T, brows(d.h0, T), RAD_W(L.hc_a_fn), RAD_W(L.hc_a_scale),
                        RAD_W(L.hc_a_base), brows(d.pre_a, T), brows(d.post, T), brows(d.comb, T));
        };
        if (L.cn_aq && conn_hq_rows(L, T, false)) {
            RAD_ISSUE_N(x, L.cn_aq, T, brows(d.h0, T), brows(d.pre_f, T), brows(d.x, T),
                        RAD_W(L.attn_norm), brows(m.qm_q8_d, T), brows(m.qm_s8_d, T), brows(d.xn, T));
            fed_q = true;
        } else if (L.cn_a) {
            RAD_ISSUE_N(x, L.cn_a, T, brows(d.h0, T), brows(d.pre_f, T), brows(d.x, T),
                        RAD_W(L.attn_norm), brows(d.xn, T));
            fed_q = false;
        }
        else if (L.col_a)
            RAD_ISSUE_N(x, L.col_a, T, brows(d.h0, T), brows(d.pre_f, T), brows(d.x, T));
        if (!late) mix_a();
        if (m.zero) {
            RAD_ISSUE_N(x, L.attn_fill, T, brows(d.attn_out, T));
        } else {
            if (L.norm_a) {
                RAD_ISSUE_N(x, L.norm_a, T, brows(d.x, T), RAD_W(L.attn_norm), brows(d.xn, T));
                fed_q = false;
            }
            if (L.qkv_multi && L.qkv_multi_q && T <= 16) {
                const RadOperand aq = brows(m.qm_q8_d, T);
                const RadOperand as = brows(m.qm_s8_d, T);
                if (!fed_q) RAD_ISSUE_N(x, L.qkv_multi_q, T, brows(d.xn, T), aq, as);
                RAD_ISSUE_N(x, L.qkv_multi, T, aq, as, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                            RAD_W(L.wq_a), RAD_W(m.wsc.at(L.wq_a)), RAD_W(L.wkv), RAD_W(m.wsc.at(L.wkv)),
                            RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                            brows(d.qr, T), brows(d.kv_, T), RAD_NONE, RAD_NONE, RAD_NONE);
                if (!L.reuse_kv && m.qops.count(L.kv_g)) {
                    const auto& kq = m.qops.at(L.kv_g);
                    RAD_ISSUE_N(x, kq.op, T, brows(d.xn, T), brows(kq.codes, T), brows(kq.scales, T));
                }
                issue_query_norm(x, m, L, T, d.qr, d.qrn);
                lin_issue(x, m, L.q_b, T, brows(d.qrn, T), L.wq_b, brows(d.q, T), L.qb_f != 0);
                RAD_ISSUE_N(x, L.q_rope, T, brows(d.q, T), brows(m.cs_a, g.max_ctx), pos);
            } else {
                lin_issue(x, m, L.q_a, T, brows(d.xn, T), L.wq_a, brows(d.qr, T), L.reuse_qa);
                issue_query_norm(x, m, L, T, d.qr, d.qrn);
                lin_issue(x, m, L.q_b, T, brows(d.qrn, T), L.wq_b, brows(d.q, T), L.qb_f || L.reuse_qb);
                RAD_ISSUE_N(x, L.q_rope, T, brows(d.q, T), brows(m.cs_a, g.max_ctx), pos);
                lin_issue(x, m, L.kv_g, T, brows(d.xn, T), L.wkv, brows(d.kv_, T), L.reuse_kv);
            }
            if (L.kv_f) {
                RAD_ISSUE_N(x, L.kv_f, T, brows(d.kv_, T), RAD_W(L.kv_norm), brows(d.kvn, T),
                            brows(m.cs_a, g.max_ctx), pos);
            } else {
                RAD_ISSUE_N(x, L.kv_n, T, brows(d.kv_, T), RAD_W(L.kv_norm), brows(d.kvn, T));
                RAD_ISSUE_N(x, L.kv_rope, T, brows(d.kvn, T), brows(m.cs_a, g.max_ctx), pos);
                if (L.kv_q) RAD_ISSUE_N(x, L.kv_q, T, brows(d.kvn, T));
            }
            /* The block's keys past the committed end; the next context pass overwrites them. */
            RAD_ISSUE_N(x, L.kv_st, T, bcol(d.kvn, 0, hd / 2, T), bcol(d.kvn, hd / 2, hd / 2, T),
                        praw(kb->slot_mapping, RAD_I32, T), kv_cache(d.kv, L.l));
            RAD_ISSUE_N(x, L.attn, T, brows(d.q, T), kv_cache(d.kv, L.l),
                        praw2(kb->block_table, RAD_I32, S, kb->block_table_pitch), praw(kb->seqused, RAD_I32, S),
                        RAD_NONE, RAD_NONE, RAD_NONE, brows(d.apos, T), cu, RAD_W(L.sinks), brows(d.o, T));
            if (L.o_f) {
                RAD_ISSUE_N(x, L.o_f, T, brows(d.o, T), brows(m.cs_a, g.max_ctx), pos);
            } else {
                RAD_ISSUE_N(x, L.o_rope, T, brows(d.o, T), brows(m.cs_a, g.max_ctx), pos);
                if (L.o_q) RAD_ISSUE_N(x, L.o_q, T, brows(d.o, T));
            }
            const int64_t gd = HD / m.gr;
            issue_output_groups(x, m, L, T, gd, d.o, d.oa, d.oa_group);
            if (late) mix_a();
            lin_issue(x, m, L.o_b, T, brows(d.oa, T), L.wo_b, brows(d.attn_out, T));
        }
        const bool ar_f = L.ar_pcn_f && T <= ar_pcn_max_rows(g.world);
        if (L.pf_f && (L.ar_attn || ar_f)) prefetch_beside(x, L.pf_f, L.pf_f_w, T);
        if (L.ar_attn && !ar_f) RAD_ISSUE_N(x, L.ar_attn, T * D, brows(d.attn_out, T), RAD_NONE);
        if (ar_f)
            RAD_ISSUE_N(x, L.ar_pcn_f, T, brows(d.attn_out, T), brows(d.h0, T), brows(d.post, T),
                        brows(d.comb, T), brows(d.h1, T), brows(d.pre_a, T), brows(d.x, T),
                        RAD_W(L.ffn_norm), brows(d.act.x, T));
        else if (L.pcn_f)
            RAD_ISSUE_N(x, L.pcn_f, T, brows(d.attn_out, T), brows(d.h0, T), brows(d.post, T),
                        brows(d.comb, T), brows(d.h1, T), brows(d.pre_a, T), brows(d.x, T),
                        RAD_W(L.ffn_norm), brows(d.act.x, T));
        else {
            RAD_ISSUE_N(x, L.post_a, T, brows(d.attn_out, T), brows(d.h0, T), brows(d.post, T),
                        brows(d.comb, T), brows(d.h1, T));
            if (L.cn_f) {
                RAD_ISSUE_N(x, L.cn_f, T, brows(d.h1, T), brows(d.pre_a, T), brows(d.x, T),
                            RAD_W(L.ffn_norm), brows(d.act.x, T));
            } else {
                RAD_ISSUE_N(x, L.col_f, T, brows(d.h1, T), brows(d.pre_a, T), brows(d.x, T));
                RAD_ISSUE_N(x, L.norm_f, T, brows(d.x, T), RAD_W(L.ffn_norm), brows(d.act.x, T));
            }
        }
        if (L.quant_f)
            RAD_ISSUE_N(x, L.quant_f, T, brows(d.act.x, T), brows(d.act.q, T), brows(d.act.s, T));
        DspMixBeside dmb{ &L, &d, T };
        MoeQ::Beside dbs;
        dbs.fn = dsp_mix_f_beside;
        dbs.arg = &dmb;
        L.moe.step(x, batch, dbs);
        const Layer* nx = si + 1 < d.st.size() ? &d.st[si + 1] : nullptr;
        const bool hand_ar = L.moe.ar_out && T <= L.moe.ar_out_rows;
        if (L.pf_a && hand_ar) prefetch_beside(x, L.pf_a, L.pf_a_w, T);
        if (nx && nx->ar_pcn_a && hand_ar && nx->ar_pcn_aq && conn_hq_rows(*nx, T, true)) {
            RAD_ISSUE_N(x, nx->ar_pcn_aq, T, brows(d.act.x, T), brows(d.h1, T), brows(d.post, T),
                        brows(d.comb, T), brows(d.h0, T), brows(d.pre_f, T), brows(d.x, T),
                        RAD_W(nx->attn_norm), brows(m.qm_q8_d, T), brows(m.qm_s8_d, T), brows(d.xn, T));
            conn_fed = true;
        } else if (nx && nx->ar_pcn_a && hand_ar)
            RAD_ISSUE_N(x, nx->ar_pcn_a, T, brows(d.act.x, T), brows(d.h1, T), brows(d.post, T),
                        brows(d.comb, T), brows(d.h0, T), brows(d.pre_f, T), brows(d.x, T),
                        RAD_W(nx->attn_norm), brows(d.xn, T));
        else if (nx && nx->pcn_aq && conn_hq_rows(*nx, T, false)) {
            RAD_ISSUE_N(x, nx->pcn_aq, T, brows(d.act.x, T), brows(d.h1, T), brows(d.post, T),
                        brows(d.comb, T), brows(d.h0, T), brows(d.pre_f, T), brows(d.x, T),
                        RAD_W(nx->attn_norm), brows(m.qm_q8_d, T), brows(m.qm_s8_d, T), brows(d.xn, T));
            conn_fed = true;
        } else if (nx && nx->pcn_a)
            RAD_ISSUE_N(x, nx->pcn_a, T, brows(d.act.x, T), brows(d.h1, T), brows(d.post, T),
                        brows(d.comb, T), brows(d.h0, T), brows(d.pre_f, T), brows(d.x, T),
                        RAD_W(nx->attn_norm), brows(d.xn, T));
        else if (!nx && d.ar_pcn_fin && hand_ar)
            RAD_ISSUE_N(x, d.ar_pcn_fin, T, brows(d.act.x, T), brows(d.h1, T), brows(d.post, T),
                        brows(d.comb, T), brows(d.h0, T), brows(d.pre_f, T), brows(d.x, T),
                        RAD_W(d.norm), brows(d.fin, T));
        else if (!nx && d.pcn_fin)
            RAD_ISSUE_N(x, d.pcn_fin, T, brows(d.act.x, T), brows(d.h1, T), brows(d.post, T),
                        brows(d.comb, T), brows(d.h0, T), brows(d.pre_f, T), brows(d.x, T),
                        RAD_W(d.norm), brows(d.fin, T));
        else
            RAD_ISSUE_N(x, L.post_f, T, brows(d.act.x, T), brows(d.h1, T), brows(d.post, T),
                        brows(d.comb, T), brows(d.h0, T));
    }

    if (d.pcn_fin) {
    } else if (d.cn_fin) {
        RAD_ISSUE_N(x, d.cn_fin, T, brows(d.h0, T), brows(d.pre_f, T), brows(d.x, T),
                    RAD_W(d.norm), brows(d.fin, T));
    } else {
        RAD_ISSUE_N(x, d.contract, T, brows(d.h0, T), brows(d.pre_f, T), brows(d.x, T));
        RAD_ISSUE_N(x, d.fnorm, T, brows(d.x, T), RAD_W(d.norm), brows(d.fin, T));
    }
    const int64_t N = batch->n_out;
    if (N <= 0) return;
    RAD_ISSUE_N(x, d.gather, N, brows(d.fin, T), praw(batch->out_ids, RAD_I32, N), brows(d.rows, N));
    issue_head(x, m, d.head, N, d.rows, d.logits, d.head_bf16, d.head_cast);
    /* The full-vocabulary walk when declared (dspark-walk) and the pass is whole blocks
     * of at most wseqs sequences; otherwise the top-K walk below. */
    if ((!d.wstep.empty() || d.wmarkov) && N == S * d.block && S <= d.wseqs) {
        const RadOperand anchor = praw(batch->token_ids, RAD_I32, T);
        if (d.wmarkov) {
            RAD_ISSUE_N(x, d.wmarkov, S, brows(d.logits, N), anchor, RAD_W(d.mk1), RAD_W(d.mk2), brows(d.wts, S),
                        brows(d.wtt, S), brows(d.tokens, S));
            return;
        }
        const int64_t WS = d.wseqs, KC = ds41walk::keys_cols(), GW = ds41walk::gath_cols(g.world);
        const int64_t KR = ds41walk::plane_rows(d.block, WS);
        RAD_ISSUE_N(x, d.wfill, KR, brows(d.wkeys, KR));
        for (int64_t l = 0; l < d.block; ++l) {
            const int64_t r0 = ds41walk::step_row(l, WS);
            RAD_ISSUE_N(x, d.wstep[(size_t)l], S, brows(d.logits, N), anchor,
                        l ? brow_slice(d.wgath, ds41walk::step_row(l - 1, WS), S, GW) : RAD_NONE, RAD_W(d.mk1),
                        RAD_W(d.mk2), brow_slice(d.wkeys, r0, S, KC), brows(d.tokens, S));
            RAD_ISSUE(x, d.wag, brow_slice(d.wkeys, r0, S, KC), brow_slice(d.wgath, r0, S, GW));
        }
        RAD_ISSUE_N(x, d.wstep[(size_t)d.block], S, brows(d.logits, N), anchor,
                    brow_slice(d.wgath, ds41walk::step_row(d.block - 1, WS), S, GW), RAD_W(d.mk1), RAD_W(d.mk2),
                    RAD_NONE, brows(d.tokens, S));
        return;
    }
    if (d.merge) {
        RAD_ISSUE_N(x, d.topk, N, brows(d.logits, N), brows(d.cand_, N), brows(d.unary, N), brows(d.pairs, N));
        RAD_ISSUE(x, d.pgather, brows(d.pairs, N), brows(d.gath, N));
        RAD_ISSUE_N(x, d.merge, N, brows(d.gath, N), brows(d.cand_, N), brows(d.unary, N));
    } else {
        RAD_ISSUE_N(x, d.topk, N, brows(d.logits, N), brows(d.cand_, N), brows(d.unary, N), RAD_NONE);
    }
    RAD_ISSUE_N(x, d.select, S, brows(d.cand_, N), brows(d.unary, N), RAD_NONE, praw(batch->token_ids, RAD_I32, T),
                RAD_W(d.mk1), RAD_W(d.mk2), brows(d.tokens, S));
    if (d.propose)
        RAD_ISSUE_N(x, d.propose, S, brows(d.cand_, N), brows(d.unary, N), RAD_NONE,
                    praw(batch->token_ids, RAD_I32, T), RAD_W(d.mk1), RAD_W(d.mk2),
                    praw(batch->seq_ids, RAD_I32, S), brows(d.draws, S), brows(d.tokens, S), RAD_B(d.state));
}

/* The ffn connection's mix, issued by the MoE block behind its routed gate_up (MoeQ::Beside). */
struct MixBeside {
    const Layer* L;
    const Model* m;
    int64_t T;
    int64_t r0 = 0;
    int64_t rn = 0;
};
static void mix_f_beside(RadCtx* x, void* a) {
    const MixBeside& p = *(const MixBeside*)a;
    const Layer& L = *p.L;
    const Model& m = *p.m;
    const int64_t T = p.T;
    const bool part = p.rn > 0 && p.rn < T;
    const auto rr = [&](rad_buf h) {
        return part ? brow_slice(h, p.r0, p.rn, m.rp_at(h)) : brows(h, T);
    };
    RAD_ISSUE_N(x, L.mix_f, part ? p.rn : T, rr(m.h1), RAD_W(L.hc_f_fn), RAD_W(L.hc_f_scale),
                RAD_W(L.hc_f_base), rr(m.pre_f), rr(m.post), rr(m.comb));
}

static void step(RadCtx* x, const RadBatch* batch) {
    auto& m = *models[rad_rank(x)];
    /* A drafter pass: the sign gives the kind (rad_runtime.h); zero is a trunk step. */
    if (batch->draft_pass != 0) {
        if (!m.dsp.on) {
            rad_step_fail(x, "deepseek41: a drafter pass and no DSpark drafter is declared (the checkpoint "
                             "carries none, or declare ran at max_spec 0)");
            return;
        }
        if (batch->draft_pass > 0) dsp_query(x, m, batch);
        else dsp_context(x, m, batch);
        return;
    }
    /* An encoder pass: one image's patches through the tower, no text tokens and no KV. */
    if (batch->enc_n_patch > 0) {
        if (!m.vis.on) {
            rad_step_fail(x, "deepseek41: an encoder pass and no vision tower is declared (the "
                             "container carries no vision_config, or declare ran at max_enc_patches 0)");
            return;
        }
        m.vis.step(x, batch);
        return;
    }
    const auto& c = m.c;
    const auto& g = m.g;
    const int64_t T = batch->n_tok, S = batch->n_seq, D = c.n_embd;
    const int64_t HD = g.n_head * c.head_dim, hd = c.head_dim;
    const RadOperand pos_all = praw(batch->positions, RAD_I32, T);
    const RadOperand cu = praw(batch->cu_seqlens, RAD_I32, S + 1);
    const auto* wb = kv_batch(batch, m.win);
    if (!wb || !wb->block_table || !wb->slot_mapping) {
        rad_step_fail(x, "deepseek41: the window group has no block table");
        return;
    }
    const RadOperand wbt = praw2(wb->block_table, RAD_I32, S, wb->block_table_pitch);
    /* The window group's table is rebased at the sequence's first held block; its seqused counts
     * from there, and attn_sparse_sink recovers the base from it (docs/OPS.md). */
    const RadOperand wused = praw(wb->seqused, RAD_I32, S);

    RAD_ISSUE_N(x, m.embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.token), brows(m.xcol, T));
    m.mrows.step(x, batch, m.xcol, T);
    if (m.embed_ar) RAD_ISSUE_N(x, m.embed_ar, T * D, brows(m.xcol, T), RAD_NONE);
    for (int64_t i = 0; i < c.hc; ++i)
        RAD_ISSUE_N(x, m.expand, T, brows(m.xcol, T), bcol(m.h0, i * D, D, T));
    RAD_ISSUE_N(x, m.pre0, T, brows(m.pre_f, T));
    RAD_ISSUE_N(x, m.pre1, T, bcol(m.pre_f, 0, 1, T));
    if (m.shared_one) RAD_ISSUE_N(x, m.shared_one, T, brows(m.mw.sgate, T));
    if (!m.zero) {
        RAD_ISSUE_N(x, m.rope_a, T, pos_all, brows(m.cs_a, g.max_ctx));
        RAD_ISSUE_N(x, m.rope_b_step, T, pos_all, brows(m.cs_b, g.max_ctx));
    }
    /* The prompt past this prefill chunk, when the core has staged one (RadBatch::n_ahead, up to
     * kAheadChunks chunks): ngram_ids hashes it into the ahead buffer and the gather walks its
     * rows, so the next chunk finds them. Zero on a decode step and on the last chunk. */
    const int64_t ahead_rows =
        engram_ids_ahead_on(m) && batch->n_ahead > 0
            ? std::min<int64_t>(batch->n_ahead, kAheadChunks * T)
            : 0;
    if (m.tok_map)
        RAD_ISSUE_N(x, m.tok_map, T + ahead_rows,
                    praw(batch->token_ids, RAD_I32, T + ahead_rows), RAD_W(m.tmap),
                    brows(m.ctok, T + ahead_rows));

    /* The Engram's row ids are a function of the batch's tokens alone (token_map, each Engram
     * layer's token history), never of an activation, so every Engram layer's ngram_ids is issued
     * here, before the first block, each into its own host buffer (rad_block_ple.h's ids() does
     * the same). A host-site gather (the table on the disk or RAM tier) joins on the last device
     * op that touched the host arena: these few ops, or the previous Engram layer's copy of its
     * rows. It then reads its rows while the device runs the blocks the host has already issued;
     * ngram_ids issued at its own layer (or device-domain rows) would make the device drain before
     * every gather and idle through it. */
    for (auto& L : m.layers) {
        if (!L.e_ids) continue;
        const int l = L.l;
        const auto* tk = kv_batch(batch, m.tok);
        const int32_t* tk_idx = tk ? tk->state_index : nullptr;
        int64_t Dn = 0, DT = 0;
        batch_split(batch, &Dn, &DT);
        const int64_t P = S - Dn;
        if (Dn > 0)
            RAD_ISSUE_N(x, L.e_ids, DT, brows(m.ctok, DT), kv_cache(m.tok, l),
                        praw(batch->cu_seqlens, RAD_I32, Dn + 1), RAD_W(L.e_mult),
                        RAD_W(L.e_vsz), RAD_W(L.e_off), praw(tk_idx, RAD_I32, Dn),
                        praw(batch->ctx_lens, RAD_I32, Dn),
                        praw(batch->num_accepted, RAD_I32, Dn), brows(L.ids, DT), RAD_NONE);
        if (P > 0) {
            /* A checkpoint inside the step (RadBatch::ckpt_cut): this token history is state the
             * rows past the cut continue from, so it is written in two pieces with the layer's
             * snapshot between them, each piece exactly what a chunk of those rows hashes
             * (rad_block_ple.h's ids() splits the same way). ckpt_cu holds the pieces' absolute
             * row offsets, so the token and ids operands stay at their base, and the piece after
             * the cut reads the history the piece before it wrote. */
            const int64_t ck = batch->ckpt_cut;
            if (P == 1 && Dn == 0 && ck > 0 && ck < T && batch->ckpt_cu) {
                for (int64_t p = 0; p < 2; ++p) {
                    const int64_t r0 = p == 0 ? 0 : ck, n = p == 0 ? ck : T - ck;
                    RAD_ISSUE_N(x, L.e_ids, n, brows(m.ctok, T), kv_cache(m.tok, l),
                                praw(batch->ckpt_cu + p, RAD_I32, 2), RAD_W(L.e_mult),
                                RAD_W(L.e_vsz), RAD_W(L.e_off), praw(tk_idx, RAD_I32, 1),
                                praw(p == 0 ? batch->ctx_lens : batch->positions + r0, RAD_I32, 1),
                                RAD_NONE, brows(L.ids, T), RAD_NONE);
                    if (p == 0) rad_ckpt_snap(x, m.tok, l);
                }
            } else
                /* The prompt past the chunk rides along when the core staged it (ahead_rows above);
                 * a step cut by a checkpoint hashes none, since the hint is only worth it on a
                 * plain chunk. */
                RAD_ISSUE_N(x, L.e_ids, T + ahead_rows, brows(m.ctok, T + ahead_rows),
                            kv_cache(m.tok, l),
                            praw(batch->cu_seqlens + Dn, RAD_I32, P + 1), RAD_W(L.e_mult),
                            RAD_W(L.e_vsz), RAD_W(L.e_off),
                            praw(tk_idx ? tk_idx + Dn : nullptr, RAD_I32, P),
                            praw(batch->ctx_lens + Dn, RAD_I32, P), RAD_NONE, brows(L.ids, T),
                            ahead_rows > 0 ? brows(L.ids_ahead, ahead_rows) : RAD_NONE);
        }
    }

    const int ced_skip_after = ced_skip_after_layer(c, batch);
    int64_t tap_r0 = 0, tap_rn = T;
    if (m.dsp.on && !m.zero) {
        /* Under a CED skip too: the context pass's batch carries no n_ahead, so its recording key
         * cannot tell a skipped chunk from a full one, and it must issue the same span either
         * way. The rows it then stores from taps the skip left unwritten lie in the chunk's last
         * window + 32 positions, with >= (n_layer - max_kv_src) * window prompt tokens still to
         * come before any draft reads the drafter's window: never read, as the trunk's own
         * skipped window KV. */
        dsp_context_span(c, batch, &tap_r0, &tap_rn);
        m.dsp.last_tap_r0 = tap_r0;
        m.dsp.last_tap_rn = tap_rn;
        m.dsp.last_tap_T  = T;
    }

    /* Set where the previous layer's tail issued a connection's had_quant form (conn_hq). */
    bool conn_fed = false;
    const CedWindow cwin = ced_compact_range(c, batch);
    const int64_t cw0 = cwin.r0;
    const bool cpart = cwin.rn > 0 && cwin.rn < T;
    const int32_t* const cpositions = batch->positions + (intptr_t)cw0;
    const auto bpitch = [&](rad_buf h) {
        const int64_t p = m.rp_at(h);
        if (p <= 0)
            rad_step_fail(x, "deepseek41: the compact prefill window met a buffer with no row pitch");
        return p;
    };
    const auto rw = [&](bool p, rad_buf h) {
        return p ? brow_slice(h, cw0, cwin.rn, bpitch(h)) : brows(h, T);
    };
    const auto cw = [&](bool p, rad_buf h, int64_t first, int64_t width) {
        return p ? bcol_at(h, cw0, bpitch(h), first, width, cwin.rn) : bcol(h, first, width, T);
    };
    const int ccut = ced_skip_layer(c);
    for (auto& L : m.layers) {
        const int l = L.l;
        const int64_t r = L.r;
        const bool part = cpart && l > ccut;
        const int64_t N = part ? cwin.rn : T;
        const int32_t* const lpos = part ? cpositions : batch->positions;
        const RadOperand pos = praw(lpos, RAD_I32, N);
        const RadOperand slot = part ? praw(wb->slot_mapping + cw0, RAD_I32, N)
                                     : praw(wb->slot_mapping, RAD_I32, T);
        bool fed_q = conn_fed;
        conn_fed = false;
        /* The short selection only where the full path keeps every reachable position: the live
         * width (keyed through max_ctx_len and max_q_len, as i_score's) within topk and, under a
         * candidate layer, within its kept blocks. Layers at the candidate's ratio decide alike,
         * so none reads a keep mask the candidate layer skipped. */
        bool i_short = false;
        if (L.i_short && r > 0) {
            const int64_t live = std::min<int64_t>(
                g.max_ctx / r + 1, ((int64_t)batch->max_ctx_len + batch->max_q_len) / r + 1);
            i_short = live <= c.itopk &&
                      (c.cand < 0 || c.cand_block <= 0 ||
                       (live + c.cand_block - 1) / c.cand_block <= c.cand_blocks);
        }
        if (L.e_ids) {
            const int64_t H = c.ple_heads;
            const rad_buf rows = L.emb ? L.emb : m.emb;   /* see Layer::emb */
            /* T rows of operands; the gather's band is T * H, one table row per head per token,
             * read through the ids and rows as flat (rad_block_ple.h does the same). */
            if (m.ple_group > 0)
                RAD_ISSUE_N(x, L.e_emb, T * H, brows(L.ids, T), RAD_W(m.ple_codes), RAD_W(m.ple_scale),
                            m.ple_tab ? RAD_W(m.ple_tab) : RAD_NONE, brows(rows, T));
            else
                RAD_ISSUE_N(x, L.e_emb, T * H, brows(L.ids, T), RAD_W(m.ple_table), brows(rows, T));
            RAD_ISSUE_N(x, L.e_copy, T, brows(rows, T), brows(m.embd, T));
            if (L.e_gath && T == 1) {
                lin_issue(x, m, L.e_gemm1, 1, brows(m.embd, 1), L.e_kv_rows,
                          m.e_n < m.e_cols ? bcol(m.ekv_part, 0, m.e_n, 1) : brows(m.ekv_part, 1));
                RAD_ISSUE_N(x, L.e_gath, m.e_cols, brows(m.ekv_part, 1), brows(m.ekv, 1));
            } else {
                /* A column view only where ekv's rows are padded past (hc + 1) * D (three ranks):
                 * gemm_nt_q writes its rows at pitch N, so a whole-width y stays a plain row view. */
                const bool e_pad = m.e_cols && m.g.world * m.e_cols != (c.hc + 1) * D;
                lin_issue(x, m, L.e_gemm, T, brows(m.embd, T), L.e_kv,
                          e_pad ? bcol(m.ekv, 0, (c.hc + 1) * D, T) : brows(m.ekv, T));
            }
            /* Image-span rows shut the Engram gate (model.py: engram_mask = ~image_mask). */
            if (batch->vl_mask)
                RAD_ISSUE_N(x, L.e_gate_op, T, brows(m.h0, T), bcol(m.ekv, 0, c.hc * D, T),
                            bcol(m.ekv, c.hc * D, D, T), RAD_W(L.e_gate), brows(m.h1, T),
                            praw(batch->vl_mask, RAD_I32, T));
            else
                RAD_ISSUE_N(x, L.e_gate_op, T, brows(m.h0, T), bcol(m.ekv, 0, c.hc * D, T),
                            bcol(m.ekv, c.hc * D, D, T), RAD_W(L.e_gate), brows(m.h1, T));
            RAD_ISSUE_N(x, L.e_back, T, brows(m.h1, T), brows(m.h0, T));
        }
        if (L.tap) {
            if (tap_r0 == 0 && tap_rn == T)
                RAD_ISSUE_N(x, L.tap, T, brows(m.h0, T), bcol(m.dsp.src, L.tap_col * D, D, T));
            else
                RAD_ISSUE_N(x, L.tap, tap_rn, brow_slice(m.h0, tap_r0, tap_rn, c.hc * D),
                            bcol(m.dsp.src, L.tap_col * D, D, tap_rn));
        }
        /* Issue order of the connections' mixes (Ctx::haz_mark: a recorded pass leaves a dispatch
         * unordered when it touches nothing in flight). Each connection's collapse reads the gates
         * the previous connection's mix wrote, never what its own mix writes, and nothing reads a
         * mix's output before the next mhc_post. So, same kernels on the same operands:
         * - the collapse goes first. Where it is its own op (no fused mhc_post before it: the
         *   first layer, after an Engram block, the attention-zero rank) the mix's second launch,
         *   ordered anyway, is then the barrier the norm needs;
         * - on an attention rank the attention mix goes between the output projection's groups
         *   and attn_output_b, where its launches overlap those GEMVs instead of running nearly
         *   alone at the layer's start; on the attention-zero rank it follows the collapse. */
        const bool late = !m.zero;
        const auto mix_a = [&] {
            RAD_ISSUE_N(x, L.mix_a, N, rw(part, m.h0), RAD_W(L.hc_a_fn), RAD_W(L.hc_a_scale),
                        RAD_W(L.hc_a_base), rw(part, m.pre_a), rw(part, m.post), rw(part, m.comb));
        };
        const auto col_a = [&] {
            if (L.cn_aq && conn_hq_rows(L, T, false)) {
                RAD_ISSUE_N(x, L.cn_aq, N, rw(part, m.h0), rw(part, m.pre_f), rw(part, m.xcol),
                            RAD_W(L.attn_norm), brows(m.qm_q8_d, N), brows(m.qm_s8_d, N), rw(part, m.xn));
                fed_q = true;
            } else if (L.cn_a) {
                RAD_ISSUE_N(x, L.cn_a, N, rw(part, m.h0), rw(part, m.pre_f), rw(part, m.xcol),
                            RAD_W(L.attn_norm), rw(part, m.xn));
                fed_q = false;
            }
            /* 0 under pcn_a: issued for the previous post_f. The attention-zero rank's fused
             * form (three ranks, opted in) has collapsed already on the steps that took it. */
            else if (L.col_a && !(m.zero && L.ar_pcn_a && T <= ar_pcn_max_rows(g.world)))
                RAD_ISSUE_N(x, L.col_a, N, rw(part, m.h0), rw(part, m.pre_f), rw(part, m.xcol));
        };
        const bool ced_stop = ced_skip_after >= 0 && l == ced_skip_after;
        /* Split whole existing score runs only. Every rank makes the same
         * decision, including ranks with no attention. Keep the original run
         * height, row_part, and absolute position and candidate offsets. */
        const int64_t runs = L.idx ? (N + m.irows - 1) / m.irows : 1;
        const int64_t passes = N > 4096 ? 2 : 1;
        const bool split = L.i_join && batch->phase == RAD_PHASE_PREFILL && S == 1 && !i_short &&
                           N >= 2048 && N <= 8192 && N % runs == 0 &&
                           runs % (passes * m.aw) == 0 && !batch->n_bidi && !batch->n_mm_rows &&
                           !batch->lora_slot && !batch->control_vector && !batch->vl_mask;
        const int64_t split_rows = split ? N / (passes * m.aw) : 0;
        const auto gather = [&](int64_t start) {
            RAD_ISSUE_N(x, L.i_join, split_rows * c.itopk, brows(m.sel_part, split_rows),
                        brow_slice(m.sel, (part ? cw0 : 0) + start, split_rows * g.world, c.itopk));
        };
        col_a();
        if (!late && !ced_stop) mix_a();
        if (m.zero) {
            if (ced_stop) break;
            if (L.qkv_gather && qkv_verify(batch)) {
                RAD_ISSUE_N(x, L.qkv_part, T, brows(m.qkv_slice, T));
                RAD_ISSUE_N(x, L.qkv_gather, T * 448, brows(m.qkv_slice, T), brows(m.qkv_all, T));
            }
            if (split) {
                RAD_ISSUE_N(x, L.i_pad, split_rows, brows(m.sel_part, split_rows));
                for (int64_t i = 0; i < passes; ++i) gather(i * split_rows * m.aw);
            }
            RAD_ISSUE_N(x, L.attn_fill, N, rw(part, m.attn_out));
        } else {
            if (L.norm_a) {
                RAD_ISSUE_N(x, L.norm_a, N, rw(part, m.xcol), RAD_W(L.attn_norm), rw(part, m.xn));
                fed_q = false;
            }
            const rad_buf cs = r > 0 ? m.cs_b : m.cs_a;
            /* The compressor (at a kv source) and the indexer (at an index source) read xn and qrn
             * as the query and key chains do, and their only order with them is the compressed
             * angles: c_tab rewrites cs_b after the query and the window key read it, and at a
             * source the index query's rope reads it after. Each of their ops goes between the
             * query/key pairs at the first point its inputs are issued, so a recorded pass overlaps
             * three or four chains instead of running the compressor and the indexer alone after
             * the window key. Same kernels on the same operands. */
            const bool ctail = L.src && r > 1;
            int64_t rows = T, tpitch = 1;
            RadOperand page = RAD_NONE, bpos = pos;
            const auto* cb = L.src ? kv_batch(batch, m.comp[r]) : nullptr;
            const auto* tb = ctail ? kv_batch(batch, m.tail[r]) : nullptr;
            if (L.src) {
                const auto* ib = kv_batch(batch, m.index[r]);
                if (!cb || !ib || !cb->block_table || !ib->block_table) {
                    rad_step_fail(x, "deepseek41: a compressed group has no block table");
                    return;
                }
                page = praw(cb->slot_mapping, RAD_I32, T);
                if (ctail) {
                    if (!tb || !tb->state_index) {
                        rad_step_fail(x, "deepseek41: the compressor tail has no state slots");
                        return;
                    }
                    tpitch = tb->state_index_pitch > 0 ? tb->state_index_pitch : 1;
                    rows = std::min<int64_t>(m.work, (T + r - 1) / r + S);   /* the most work items */
                    page = brows(m.page, rows);
                    bpos = brows(m.bpos, rows);
                }
            }
            /* The query and key chains share only xn. Issued alternately, each op's predecessor
             * is in the other chain, so a recorded pass can leave it unordered behind it (the
             * tape's hazard check) and the two chains' dispatches overlap; one after the other,
             * every op but kv_g waits for the one before. Same kernels on the same operands. */
            const auto q_a = [&] {
                lin_issue(x, m, L.q_a, N, rw(part, m.xn), L.wq_a, rw(part, m.qr), L.reuse_qa);
            };
            const auto q_an = [&] {
                if (L.qb_f) {
                    const auto& p = m.qops.at(L.q_b);
                    RAD_ISSUE_N(x, L.qb_f, N, rw(part, m.qr), RAD_NONE, RAD_W(L.q_norm),
                                brows(p.codes, N), brows(p.scales, N), rw(part, m.qrn));
                } else
                    RAD_ISSUE_N(x, L.q_an, N, rw(part, m.qr), RAD_W(L.q_norm), rw(part, m.qrn));
            };
            const auto q_b = [&] {
                lin_issue(x, m, L.q_b, N, rw(part, m.qrn), L.wq_b, rw(part, m.q), L.qb_f || L.reuse_qb);
            };
            const auto q_rope = [&] { RAD_ISSUE_N(x, L.q_rope, N, rw(part, m.q), brows(cs, g.max_ctx), pos); };
            const auto kv_g = [&] {
                lin_issue(x, m, L.kv_g, N, rw(part, m.xn), L.wkv, rw(part, m.kv), L.reuse_kv);
            };
            /* The window key's norm, rope and round trip: one op (kv_f) where declared, else
             * kv_n here and kv_rope / kv_q at the next two points. */
            const auto kv_n = [&] {
                if (L.kv_f)
                    RAD_ISSUE_N(x, L.kv_f, N, rw(part, m.kv), RAD_W(L.kv_norm), rw(part, m.kvn),
                                brows(cs, g.max_ctx), pos);
                else
                    RAD_ISSUE_N(x, L.kv_n, N, rw(part, m.kv), RAD_W(L.kv_norm), rw(part, m.kvn));
            };
            const auto kv_rope = [&] {
                if (!L.kv_f) RAD_ISSUE_N(x, L.kv_rope, N, rw(part, m.kvn), brows(cs, g.max_ctx), pos);
            };
            const auto kv_q = [&] {
                if (L.kv_q) RAD_ISSUE_N(x, L.kv_q, N, rw(part, m.kvn));
            };
            const auto kv_st = [&] {
                RAD_ISSUE_N(x, L.kv_st, N, cw(part, m.kvn, 0, hd / 2), cw(part, m.kvn, hd / 2, hd / 2),
                            slot, kv_cache(m.win, l));
            };
            const auto c_gemm = [&] {
                if (L.src)
                    lin_issue(x, m, L.c_gemm, N, rw(part, m.xn), L.comp_w,
                              rw(part, ctail ? m.kvs : m.pooled));
            };
            const auto c_work = [&] {
                if (ctail)
                    RAD_ISSUE_N(x, L.c_work, T, brows(m.kvs, T), pos, cu, kv_cache(m.tail[r], l),
                                praw2(tb->state_index, RAD_I32, S, tpitch),
                                praw2(cb->block_table, RAD_I32, S, cb->block_table_pitch), RAD_NONE,
                                brows(m.stage, rows * r), brows(m.page, rows), brows(m.bpos, rows),
                                brows(m.nc, S));
            };
            const auto c_pool = [&] {
                if (ctail)
                    RAD_ISSUE_N(x, L.c_pool, rows, brows(m.stage, rows * r), brows(m.pooled, rows),
                                brows(m.page, rows));
            };
            const auto c_norm = [&] {
                if (L.src)
                    RAD_ISSUE_N(x, L.c_norm, rows, brows(m.pooled, rows), RAD_W(L.comp_norm),
                                brows(m.lat, rows));
            };
            const auto c_tab = [&] {
                if (L.src) RAD_ISSUE_N(x, L.c_tab, rows, bpos, brows(m.cs_b, g.max_ctx));
            };
            const auto k_gemm = [&] {
                if (L.src) lin_issue(x, m, L.k_gemm, rows, brows(m.lat, rows), L.ik_w, brows(m.ik, rows));
            };
            /* The index key's norm, rope and round trip (k_f where declared); the latent's rope and
             * round trip (l_f where declared); the index query's (i_f where declared). Each part
             * function issues the fused op at the chain's first point and nothing at the others. */
            const auto k_norm = [&] {
                if (!L.src) return;
                if (L.k_f)
                    RAD_ISSUE_N(x, L.k_f, rows, brows(m.ik, rows), RAD_W(L.ik_norm), brows(m.ikn, rows),
                                brows(m.cs_b, g.max_ctx), bpos);
                else
                    RAD_ISSUE_N(x, L.k_norm, rows, brows(m.ik, rows), RAD_W(L.ik_norm), brows(m.ikn, rows));
            };
            const auto k_rope = [&] {
                if (L.src && !L.k_f) RAD_ISSUE_N(x, L.k_rope, rows, brows(m.ikn, rows), brows(m.cs_b, g.max_ctx), bpos);
            };
            const auto k_q = [&] {
                if (L.src && L.k_q) RAD_ISSUE_N(x, L.k_q, rows, brows(m.ikn, rows));
            };
            const auto k_st = [&] {
                if (L.src) RAD_ISSUE_N(x, L.k_st, rows, brows(m.ikn, rows), page, kv_cache(m.index[r], l));
            };
            const auto l_rope = [&] {
                if (!L.src) return;
                if (L.l_f)
                    RAD_ISSUE_N(x, L.l_f, rows, brows(m.lat, rows), brows(m.cs_b, g.max_ctx), bpos);
                else
                    RAD_ISSUE_N(x, L.l_rope, rows, brows(m.lat, rows), brows(m.cs_b, g.max_ctx), bpos);
            };
            const auto l_q = [&] {
                if (L.src && L.l_q) RAD_ISSUE_N(x, L.l_q, rows, brows(m.lat, rows));
            };
            const auto l_st = [&] {
                if (L.src) RAD_ISSUE_N(x, L.l_st, rows, brows(m.lat, rows), page, kv_cache(m.comp[r], l));
            };
            const auto c_tail = [&] {
                if (!ctail || !L.c_tail) return;
                /* A checkpoint inside the step (RadBatch::ckpt_cut): the compressor's tail ring is
                 * the state the rows past the cut continue from, so the store is issued in two
                 * pieces with the snapshot between them. Each piece writes its own last `ring`
                 * rows, which is what a chunk of those rows writes: the piece after the cut
                 * rewrites the ring rows the piece before it wrote whose slots its own rows reach
                 * (they hold the same tokens, one ring further on), so the state after the whole
                 * chunk is the state one unsplit store leaves. Only the last cold prefill chunk
                 * is cut (batch.cpp), so the cut divides one sequence's rows. */
                const int64_t ck = batch->ckpt_cut;
                if (S == 1 && ck > 0 && ck < T && batch->ckpt_cu) {
                    for (int64_t p = 0; p < 2; ++p) {
                        const int64_t n = p == 0 ? ck : T - ck;
                        RAD_ISSUE_N(x, L.c_tail, n, brows(m.kvs, T), pos, praw(batch->ckpt_cu + p, RAD_I32, 2),
                                    kv_cache(m.tail[r], l), praw2(tb->state_index, RAD_I32, 1, tpitch));
                        if (p == 0) rad_ckpt_snap(x, m.tail[r], l);
                    }
                } else
                    RAD_ISSUE_N(x, L.c_tail, T, brows(m.kvs, T), pos, cu, kv_cache(m.tail[r], l),
                                praw2(tb->state_index, RAD_I32, S, tpitch));
            };
            const auto i_q = [&] {
                if (L.i_score && !i_short) lin_issue(x, m, L.i_q, N, rw(part, m.qrn), L.iq_w, rw(part, m.iq));
            };
            const auto i_rope = [&] {
                if (!L.i_score || i_short) return;
                if (L.i_f)
                    RAD_ISSUE_N(x, L.i_f, N, rw(part, m.iq), brows(m.cs_b, g.max_ctx), pos);
                else
                    RAD_ISSUE_N(x, L.i_rope, N, rw(part, m.iq), brows(m.cs_b, g.max_ctx), pos);
            };
            const auto i_qq = [&] {
                if (L.i_score && L.i_qq && !i_short) RAD_ISSUE_N(x, L.i_qq, N, rw(part, m.iq));
            };
            const auto i_w = [&] {
                if (L.i_score && !i_short) lin_issue(x, m, L.i_w, N, rw(part, m.xn), L.iproj, rw(part, m.iw));
            };
            const auto i_score = [&] {   /* the scores, the candidates and the selection */
                if (!L.i_score) return;
                const int src = c.src_of[(size_t)l];
                const auto* ib = kv_batch(batch, m.index[r]);
                if (i_short) {
                    RAD_ISSUE_N(x, L.i_short, N, kv_cache(m.index[r], src),
                                praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch), pos, cu,
                                brow_slice(m.sel, part ? cw0 : 0, N, c.itopk));
                    return;
                }
                const int64_t live = std::min<int64_t>(
                    g.max_ctx / r + 1, ((int64_t)batch->max_ctx_len + batch->max_q_len) / r + 1);
                const int64_t kw = keep_words(live, c.cand_block);
                const bool uses = c.cand >= 0 && c.cand < l;
                /* Run by run (index_runs()): score R rows into the plane, then select from them
                 * before the next run overwrites it. Rows are independent, so each row's score,
                 * candidates and selection are the whole step's. */
                const int64_t R = (N + runs - 1) / runs;
                const auto score = [&](int64_t p, rad_buf out, int64_t base) {
                    const int64_t r0 = p * R, rows = std::min(R, N - r0);
                    const int64_t abs_r0 = (part ? cw0 : 0) + r0;
                    const RadOperand prow = praw(lpos + r0, RAD_I32, rows);
                    RAD_ISSUE_N(x, L.i_runs[(size_t)p], R, rw(part, m.iq), rw(part, m.iw),
                                kv_cache(m.index[r], src),
                                praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch), pos, cu,
                                bcol(m.score, 0, live, R));
                    if (L.i_cand)
                        RAD_ISSUE_N(x, L.i_cand, rows, bcol(m.score, 0, live, rows), prow,
                                    bcol_at(m.keep, abs_r0, m.kwords, 0, kw, rows));
                    RAD_ISSUE_N(x, L.i_topk, rows, bcol(m.score, 0, live, rows),
                                uses ? bcol_at(m.keep, abs_r0, m.kwords, 0, kw, rows) : RAD_NONE, prow,
                                brow_slice(out, out == m.sel_part ? (r0 - base) : abs_r0, rows, c.itopk));
                };
                if (!split) {
                    for (int64_t p = 0; p * R < N; ++p) score(p, m.sel, 0);
                    return;
                }
                for (int64_t i = 0; i < passes; ++i) {
                    const int64_t start = i * split_rows * m.aw, base = start + g.rank * split_rows;
                    for (int64_t p = base / R; p < (base + split_rows) / R; ++p)
                        score(p, m.sel_part, base);
                    gather(start);
                }
            };

            if (ced_stop && L.c_gemm) {
                /* Final KV-source layer on a non-final prefill chunk: write only the global
                 * compressed latent + index keys, then exit before L20 attention/MoE and L21..39. */
                c_gemm();
                c_work();
                c_pool();
                c_tail();
                c_norm();
                k_gemm();
                c_tab();
                k_norm();
                l_rope(); k_rope();
                l_q(); k_q(); l_st(); k_st();
                break;
            }
            /* The fused window-key op (kv_f) is one workgroup that outlasts q_an several times
             * over. Beside q_an it would hold up q_b, which is ordered behind q_an and so waits for
             * every dispatch in flight; issued after q_b it joins q_b's dispatches and runs under
             * that GEMV instead. The unfused key norm stays beside q_an, which it does not outlast. */
            const bool use_qkv_m = L.qkv_multi && L.qkv_multi_q && T <= 16;
            const bool use_qb_m = L.qb_multi && L.qb_multi_q && T <= 16;
            if (use_qkv_m) {
                if (L.src && !L.qkv_multi_has_c) c_gemm();
                const RadOperand aq = brows(m.qm_q8_d, N);
                const RadOperand as = brows(m.qm_s8_d, N);
                if (!fed_q) RAD_ISSUE_N(x, L.qkv_multi_q, N, rw(part, m.xn), aq, as);
                RAD_ISSUE_N(x, L.qkv_multi, N, aq, as, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                            RAD_W(L.wq_a), RAD_W(m.wsc.at(L.wq_a)), RAD_W(L.wkv), RAD_W(m.wsc.at(L.wkv)),
                            L.qkv_multi_has_c ? RAD_W(L.comp_w) : RAD_NONE,
                            L.qkv_multi_has_c ? RAD_W(m.wsc.at(L.comp_w)) : RAD_NONE,
                            RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                            rw(part, m.qr), rw(part, m.kv),
                            L.qkv_multi_has_c ? rw(part, m.pooled) : RAD_NONE,
                            RAD_NONE, RAD_NONE);
            } else {
                c_gemm();
                if (L.qkv_gather && qkv_verify(batch)) {
                    RAD_ISSUE_N(x, L.qkv_part, T, brows(m.xn, T), RAD_W(L.wq_a), RAD_W(L.wkv),
                                brows(m.qkv_slice, T));
                    RAD_ISSUE_N(x, L.qkv_gather, T * 448, brows(m.qkv_slice, T), brows(m.qkv_all, T));
                    RAD_ISSUE_N(x, L.qkv_q, T, bcol(m.qkv_all, 0, 1280, T), brows(m.qr, T));
                    RAD_ISSUE_N(x, L.qkv_kv, T, bcol(m.qkv_all, 1280, 512, T), brows(m.kv, T));
                } else {
                    q_a(); kv_g();
                }
            }
            i_w(); c_work();
            q_an();
            if (!L.kv_f) kv_n();
            if (use_qb_m) {
                c_pool();
                const RadOperand aq = brows(m.qm_q8_ql, N);
                const RadOperand as = brows(m.qm_s8_ql, N);
                RAD_ISSUE_N(x, L.qb_multi_q, N, rw(part, m.qrn), aq, as);
                RAD_ISSUE_N(x, L.qb_multi, N, aq, as, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                            RAD_W(L.iq_w), RAD_W(m.wsc.at(L.iq_w)), RAD_W(L.wq_b), RAD_W(m.wsc.at(L.wq_b)),
                            RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                            rw(part, m.iq), rw(part, m.q), RAD_NONE, RAD_NONE, RAD_NONE);
            } else {
                i_q(); c_pool();
                q_b();
            }
            if (L.kv_f) kv_n();
            kv_rope();
            if (!L.src) i_rope();   /* at a source it reads the angles c_tab rewrites */
            c_tail(); c_norm();
            q_rope(); kv_q();
            if (!L.src) i_qq();
            k_gemm(); c_tab();
            kv_st();
            k_norm();
            if (L.src) i_rope();
            l_rope(); k_rope();
            if (L.src) i_qq();
            l_q(); k_q(); l_st(); k_st(); i_score();

            if (r > 0) {
                const int src = c.src_of[(size_t)l];
                const auto* cb = kv_batch(batch, m.comp[r]);
                RAD_ISSUE_N(x, L.attn, N, rw(part, m.q), kv_cache(m.win, l), wbt, wused,
                            kv_cache(m.comp[r], src),
                            praw2(cb->block_table, RAD_I32, S, cb->block_table_pitch),
                            part ? brow_slice(m.sel, cw0, N, c.itopk) : brows(m.sel, N),
                            pos, cu, RAD_W(L.sinks), rw(part, m.o));
            } else {
                RAD_ISSUE_N(x, L.attn, N, rw(part, m.q), kv_cache(m.win, l), wbt, wused, RAD_NONE,
                            RAD_NONE, RAD_NONE, pos, cu, RAD_W(L.sinks), rw(part, m.o));
            }
            if (L.o_f) {
                RAD_ISSUE_N(x, L.o_f, N, rw(part, m.o), brows(cs, g.max_ctx), pos);
            } else {
                RAD_ISSUE_N(x, L.o_rope, N, rw(part, m.o), brows(cs, g.max_ctx), pos);
                if (L.o_q) RAD_ISSUE_N(x, L.o_q, N, rw(part, m.o));
            }
            const int64_t gd = HD / m.gr;
            for (int j = 0; j < m.gr; ++j) {
                const RadOperand oaj = m.gr == 1 ? rw(part, m.oa) : cw(part, m.oa, j * c.o_rank, c.o_rank);
                const RadOperand oj = cw(part, m.o, j * gd, gd);
                if (L.o_a_copy[(size_t)j]) {
                    const RadOperand t = brows(m.oa_group, N);
                    lin_issue(x, m, L.o_a[(size_t)j], N, oj, L.wo_a[(size_t)j], t);
                    RAD_ISSUE_N(x, L.o_a_copy[(size_t)j], N, t, oaj);
                } else {
                    lin_issue(x, m, L.o_a[(size_t)j], N, oj, L.wo_a[(size_t)j], oaj);
                }
            }
            if (late) mix_a();
            lin_issue(x, m, L.o_b, N, rw(part, m.oa), L.wo_b, rw(part, m.attn_out));
        }
        /* A wider step keeps the separate all-reduce, on every rank alike (ar_pcn_max_rows). */
        const bool ar_f = L.ar_pcn_f && T <= ar_pcn_max_rows(g.world);
        if (L.pf_f && (L.ar_attn || ar_f))
            prefetch_beside(x, L.pf_f, L.pf_f_w, batch->phase == RAD_PHASE_DECODE ? T : INT64_MAX);
        if (L.ar_attn && !ar_f) RAD_ISSUE_N(x, L.ar_attn, N * D, rw(part, m.attn_out), RAD_NONE);
        if (ar_f)
            RAD_ISSUE_N(x, L.ar_pcn_f, N, rw(part, m.attn_out), rw(part, m.h0), rw(part, m.post),
                        rw(part, m.comb), rw(part, m.h1), rw(part, m.pre_a), rw(part, m.xcol),
                        RAD_W(L.ffn_norm), rw(part, m.act.x));
        else if (L.pcn_f)   /* post_a, col_f and norm_f in one */
            RAD_ISSUE_N(x, L.pcn_f, N, rw(part, m.attn_out), rw(part, m.h0), rw(part, m.post),
                        rw(part, m.comb), rw(part, m.h1), rw(part, m.pre_a), rw(part, m.xcol),
                        RAD_W(L.ffn_norm), rw(part, m.act.x));
        else
            RAD_ISSUE_N(x, L.post_a, N, rw(part, m.attn_out), rw(part, m.h0), rw(part, m.post),
                        rw(part, m.comb), rw(part, m.h1));

        /* The ffn connection's mix is likewise needed first by the next mhc_post, so the MoE block
         * issues it (MoeQ::Beside) behind its routed and shared gate_up, where a recorded pass
         * overlaps it with those GEMMs instead of with the collapse and the norm (or, under the
         * fused post, with nothing). It reads h1 and writes what post_a (fused or not) has read. */
        const auto col_f = [&] {
            if (L.pcn_f) {
            } else if (L.cn_f) {
                RAD_ISSUE_N(x, L.cn_f, N, rw(part, m.h1), rw(part, m.pre_a), rw(part, m.xcol),
                            RAD_W(L.ffn_norm), rw(part, m.act.x));
            } else {
                RAD_ISSUE_N(x, L.col_f, N, rw(part, m.h1), rw(part, m.pre_a), rw(part, m.xcol));
                RAD_ISSUE_N(x, L.norm_f, N, rw(part, m.xcol), RAD_W(L.ffn_norm), rw(part, m.act.x));
            }
        };
        col_f();
        if (L.quant_f)
            RAD_ISSUE_N(x, L.quant_f, N, rw(part, m.act.x), rw(part, m.act.q), rw(part, m.act.s));
        MixBeside mb{ &L, &m, T, part ? cw0 : 0, N };
        MoeQ::Beside bs;
        bs.fn = mix_f_beside;
        bs.arg = &mb;
        if (!part)
            L.moe.step(x, batch, bs);
        else {
            L.moe.vl_mask_ = batch->vl_mask;
            bs.fn(x, bs.arg);
            for (int64_t mr = cw0; mr < T; mr += L.moe.c.rows)
                L.moe.pass(x, T, mr, std::min(L.moe.c.rows, T - mr), true, nullptr, false);
            L.moe.route_report(x);
        }
        /* post_f, or post_f with the next collapse + norm (the next layer's pcn_a, or pcn_fin). */
        const Layer* nx = L.l + 1 < c.n_layer ? &m.layers[(size_t)L.l + 1] : nullptr;
        const bool hand_ar = L.moe.ar_out && T <= L.moe.ar_out_rows;
        if (L.pf_a && hand_ar)
            prefetch_beside(x, L.pf_a, L.pf_a_w, batch->phase == RAD_PHASE_DECODE ? T : INT64_MAX);
        /* The fused form only while the step fits its cap, matching L.moe.issues_ar(T) identically. */
        if (nx && nx->ar_pcn_a && hand_ar && nx->ar_pcn_aq && conn_hq_rows(*nx, T, true) &&
            !(cpart && l == ccut)) {
            RAD_ISSUE_N(x, nx->ar_pcn_aq, N, rw(part, m.act.x), rw(part, m.h1), rw(part, m.post),
                        rw(part, m.comb), rw(part, m.h0), rw(part, m.pre_f), rw(part, m.xcol),
                        RAD_W(nx->attn_norm), brows(m.qm_q8_d, N), brows(m.qm_s8_d, N), rw(part, m.xn));
            conn_fed = true;
        } else if (nx && nx->ar_pcn_a && hand_ar)
            RAD_ISSUE_N(x, nx->ar_pcn_a, N, rw(part, m.act.x), rw(part, m.h1), rw(part, m.post),
                        rw(part, m.comb), rw(part, m.h0), rw(part, m.pre_f), rw(part, m.xcol),
                        RAD_W(nx->attn_norm), rw(part, m.xn));
        else if (nx && nx->pcn_aq && conn_hq_rows(*nx, T, false) && !(cpart && l == ccut)) {
            RAD_ISSUE_N(x, nx->pcn_aq, N, rw(part, m.act.x), rw(part, m.h1), rw(part, m.post),
                        rw(part, m.comb), rw(part, m.h0), rw(part, m.pre_f), rw(part, m.xcol),
                        RAD_W(nx->attn_norm), brows(m.qm_q8_d, N), brows(m.qm_s8_d, N), rw(part, m.xn));
            conn_fed = true;
        } else if (nx && nx->pcn_a)
            RAD_ISSUE_N(x, nx->pcn_a, N, rw(part, m.act.x), rw(part, m.h1), rw(part, m.post),
                        rw(part, m.comb), rw(part, m.h0), rw(part, m.pre_f), rw(part, m.xcol),
                        RAD_W(nx->attn_norm), rw(part, m.xn));
        else if (!nx && m.ar_pcn_fin && hand_ar)
            RAD_ISSUE_N(x, m.ar_pcn_fin, N, rw(part, m.act.x), rw(part, m.h1), rw(part, m.post),
                        rw(part, m.comb), rw(part, m.h0), rw(part, m.pre_f), rw(part, m.xcol),
                        RAD_W(m.final_gain), rw(part, m.final_hidden));
        else if (!nx && m.pcn_fin)
            RAD_ISSUE_N(x, m.pcn_fin, N, rw(part, m.act.x), rw(part, m.h1), rw(part, m.post),
                        rw(part, m.comb), rw(part, m.h0), rw(part, m.pre_f), rw(part, m.xcol),
                        RAD_W(m.final_gain), rw(part, m.final_hidden));
        else
            RAD_ISSUE_N(x, L.post_f, N, rw(part, m.act.x), rw(part, m.h1), rw(part, m.post),
                        rw(part, m.comb), rw(part, m.h0));
    }
    if (ced_skip_after >= 0) return;
    const int64_t N_t = cpart ? cwin.rn : T;
    if (m.pcn_fin) {
    } else if (m.cn_fin) {
        RAD_ISSUE_N(x, m.cn_fin, N_t, rw(cpart, m.h0), rw(cpart, m.pre_f), rw(cpart, m.xcol),
                    RAD_W(m.final_gain), rw(cpart, m.final_hidden));
    } else {
        RAD_ISSUE_N(x, m.contract, N_t, rw(cpart, m.h0), rw(cpart, m.pre_f), rw(cpart, m.xcol));
        RAD_ISSUE_N(x, m.fnorm, N_t, rw(cpart, m.xcol), RAD_W(m.final_gain),
                    rw(cpart, m.final_hidden));
    }
    if (batch->n_out > 0) {
        RAD_ISSUE_N(x, m.gather, batch->n_out, brows(m.final_hidden, T),
                    praw(batch->out_ids, RAD_I32, batch->n_out), brows(m.logit_input, batch->n_out));
        issue_head(x, m, m.head_op, batch->n_out, m.logit_input, m.logits, m.head_bf16, m.head_cast);
    }
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    /* --kv-cache-dtype fp8: the compressed latent and index keys as exact E4M3 entries (declare) */
    out->kv_fp8_ok = 1;
    /* A DSpark drafter proposes the block it was trained at, every row predicting (block = depth). */
    const int64_t ns = gi(meta, "nextn_predict_layers", 0), blk = gi(meta, "dspark.block_size", 0);
    if (ns > 0 && blk > 0) {
        out->draft_depth = (int)blk;
        out->draft_depth_fixed = 1;
    }
    /* The tower downsamples 3x3 patches into one row, so a media pass stages whole rows: the
     * engine and rad-convert trim --mm-max-patches to a multiple of merge*merge (9). */
    const int64_t vd = rad_meta_geti(meta, "vision_config.downsample_ratio", 0);
    if (vd > 1 && vd <= 8) out->enc_merge = (int)(vd * vd);
    /* declare() honours shape_probe (probe_model): the core sizes the activation arena again at
     * smaller steps and lends the rest to the expert slab while steps are that small. */
    out->shape_probe_ok = 1;
    /* A chat history snapshot lands inside the prompt's last cold prefill chunk rather than at a
     * chunk's end (Scheduler::history_checkpoint), so the engine needs the linear state at a row
     * inside a step: this plugin writes its two stateful groups -- the Engram token history
     * (kv_engram_tokens, a conv group) and each compressor tail ring (kv_comp_tail_r*, linear) --
     * in two pieces with rad_ckpt_snap between them when RadBatch::ckpt_cut is set, and leaves
     * them unsplit otherwise. */
    out->ckpt_snap_ok = 1;
    /* Chained launches: the decode step's kernels have chained forms. libr4d chains the rows only
     * this plugin issues, and the ones it shares with other plugins at RADIANCE_DS41_CHAIN=1
     * (rad_kernel_chain). */
    out->chain_pays = RAD_CHAIN_ALWAYS;
    return RAD_OK;
}

/* DSML tool calls with typed argument tags, which the template analysis cannot state. */
static const RadChatFormat* chat_format(const RadModelMeta*) { return rad::arch::deepseek41_chat_format(); }
}  // namespace deepseek41

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(deepseek41)
RAD_ARCH_CHAT_FORMAT(deepseek41)
RAD_ARCH_PLUGIN(deepseek41, "deepseek41", "", "0.1.0",
                "DeepSeek-V4.1: hyper-connection streams, window + sparse compressed latent "
                "attention, sqrt(softplus) MoE, Engram")
#endif
