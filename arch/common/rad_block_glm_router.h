/* GLM noaux_tc router. Correction bias changes selection only; mixture weights
 * come from the uncorrected probabilities -- sigmoid, or the score Config::score names
 * (DeepSeek-V4's sqrt(softplus)). All routing arithmetic is F32. With `groups`
 * above 1 the selection is group-limited (router_sigmoid_group_topk, Ling-3.0's 8 groups, 4 kept). */
#ifndef RAD_BLOCK_GLM_ROUTER_H
#define RAD_BLOCK_GLM_ROUTER_H
#include "rad_glm_tp.h"
#include <cmath>
#include <cstring>

namespace rad {
namespace arch {
struct GlmRouter {
    struct Config {
        int64_t experts = 288, top_k = 8, rows = 32, groups = 1, topk_groups = 1;
        int norm = 1;
        double route_scale = 2.5;
        /* The score function by name (router_scored_topk: "sqrtsoftplus" for DeepSeek-V4); null is
         * GLM's sigmoid (router_sigmoid_topk). */
        const char* score = nullptr;
        /* Image-span routing: with `vl` set, `Src::correction_vl` (bias_vl) is the correction on
         * rows whose mask (RadBatch::vl_mask) is 1 and `correction` on the rest
         * (router_scored_topk_vl). Selection only, weights as on the text rows. */
        int vl = 0;
        /* Opt in to splitting prefill routing by rows on exact TP6. */
        bool prefill_rows = false;
    };
    struct Src {
        const char *weight = nullptr, *correction = nullptr;
        const char *correction_vl = nullptr;
    };
    struct Wire {
        rad_buf input = 0, logits = 0, ids = 0, weights = 0;
    };
    Geom g{};
    Config c{};
    Wire w{};
    rad_weight projection = 0, correction = 0, correction_vl_w = 0;
    rad_op op_project = 0, op_select = 0, op_select_vl = 0;
    SplitF32Proj split{};

    /* Each rank selects the top six from all 384 experts for its contiguous
     * run. Join just IDs and weights, 12 words per row instead of 384.
     * Keep the existing full projection and selection (including correction
     * and normalization). A run of eight rows fills both a GEMM tile and
     * whole 16-byte gather words. Only the last run can have padding. */
    rad_buf row_ids = 0, row_weights = 0;
    rad_op zero_ids = 0, zero_weights = 0, gather_ids = 0, gather_weights = 0;
    rad_op copy_ids = 0, copy_weights = 0;

    static int64_t row_pitch(int64_t n) { return ((n + 47) / 48) * 8; }

    int declare_rows(RadBuilder* b, Names& nm, const char* name) {
        if (!c.prefill_rows || g.world != 6 || !g.wire_exact || g.n_embd != 5120 ||
            c.experts != 384 || c.top_k != 6 || c.groups != 1 || !c.score ||
            std::strcmp(c.score, "sqrtsoftplus") || split.cols != 64)
            return RAD_OK;
        /* The sizing declarations include bands below the runtime threshold.
         * Keep the same handles in all bands, with views bounded by each band. */
        const int64_t n = std::min<int64_t>(c.rows, 8192);
        const int64_t pitch = std::min(n, row_pitch(n));
        row_ids = decl_b(b, nm.f("%s.row_ids", name), RAD_I32, { 6 * pitch, 6 });
        row_weights = decl_b(b, nm.f("%s.row_weights", name), RAD_F32, { 6 * pitch, 6 });
        if (!row_ids || !row_weights) return RAD_E_INVAL;
        auto zero = [&](rad_buf dst, const char* dtype) {
            return rw(b, RAD_OP(b, "fill", RAD_PARAMS(RAD_RANGE("M", 1, pitch), RAD_INT("n", 6),
                           RAD_STR("dtype", dtype), RAD_F64("value", 0.0)), RAD_NOWEIGHTS),
                      {}, { dst });
        };
        auto gather = [&](rad_buf src, rad_buf dst) {
            /* all_gather moves bytes. f32 specifies the wire word size for
             * both payloads. The IDs stay i32 through selection and copy. */
            return rw(b, RAD_OP(b, "all_gather", RAD_PARAMS(RAD_INT("world_size", 6),
                           RAD_RANGE("numel", 6, pitch * 6), RAD_STR("dtype", "f32")), RAD_NOWEIGHTS),
                      { src }, { dst });
        };
        zero_ids = zero(w.ids, "i32");
        zero_weights = zero(w.weights, "f32");
        gather_ids = gather(w.ids, row_ids);
        gather_weights = gather(w.weights, row_weights);
        copy_ids = cast_op(b, n, 6, "i32", "i32", row_ids, w.ids);
        copy_weights = cast_op(b, n, 6, "f32", "f32", row_weights, w.weights);
        return zero_ids && zero_weights && gather_ids && gather_weights && copy_ids && copy_weights
                   ? RAD_OK : RAD_E_INVAL;
    }

    bool step_rows(RadCtx* ctx, int64_t first, int64_t rows, int64_t output_first) const {
        if (!gather_ids || rows < 1024 || rows > 8192 || rows > c.rows || first || output_first)
            return false;
        const auto* b = rad_batch(ctx);
        if (!b || b->phase != RAD_PHASE_PREFILL || b->n_seq != 1 || b->n_tok != rows ||
            b->n_seq_decode || b->n_tok_decode || b->draft_pass || b->n_spec || b->n_bidi ||
            b->n_mm_rows || b->vl_mask || b->gen || b->score_only || b->control_vector ||
            b->lora_slot || b->n_plugin_words || b->enc_n_patch || b->enc || b->ckpt_cut ||
            b->n_checkpoints)
            return false;
        /* At least 1024 rows puts every rank above the 64-row tile
         * threshold, even after trimming the final rank's run. Both
         * projection widths use the same 8-by-4 FP32 reduction. */
        const int64_t pitch = row_pitch(rows), off = g.rank * pitch;
        const int64_t count = std::min(pitch, rows - off);
        RAD_ISSUE_N(ctx, op_project, count, brow_slice(w.input, off, count, g.n_embd),
                    RAD_W(projection), brows(w.logits, count));
        if (count < pitch) {
            RAD_ISSUE_N(ctx, zero_ids, pitch, brows(w.ids, pitch));
            RAD_ISSUE_N(ctx, zero_weights, pitch, brows(w.weights, pitch));
        }
        select(ctx, count);
        RAD_ISSUE_N(ctx, gather_ids, pitch * 6, brows(w.ids, pitch), brows(row_ids, 6 * pitch));
        RAD_ISSUE_N(ctx, gather_weights, pitch * 6, brows(w.weights, pitch), brows(row_weights, 6 * pitch));
        RAD_ISSUE_N(ctx, copy_ids, rows, brows(row_ids, rows), brows(w.ids, rows));
        RAD_ISSUE_N(ctx, copy_weights, rows, brows(row_weights, rows), brows(w.weights, rows));
        return true;
    }

    int declare(RadBuilder* b, Names& nm, const Geom& geom, int layer, const char* name,
                const Config& cfg, const Wire& wire, const Src& src) {
        g = geom;
        c = cfg;
        w = wire;
        if (!b || !name || !src.weight || !src.correction || g.n_embd < 1 || c.experts < 1 ||
            c.experts > 512 || c.top_k < 1 || c.top_k > c.experts || c.rows < 1 ||
            c.rows > g.max_tok || !std::isfinite(c.route_scale) || c.route_scale <= 0 ||
            c.groups < 1 || c.experts % c.groups || c.topk_groups < 1 || c.topk_groups > c.groups ||
            !w.input || !w.logits || !w.ids || !w.weights || w.logits == w.weights)
            return RAD_E_INVAL;
        const char *pn = nm.f("%s.weight", name), *cn = nm.f("%s.correction", name);
        RAD_ARCH_TRY(map_copy(b, pn, src.weight));
        RAD_ARCH_TRY(map_copy(b, cn, src.correction));
        projection = decl_w(b, pn, RAD_F32, { c.experts, g.n_embd }, RAD_ACCESS_PER_TOKEN,
                            RAD_SHARD_NONE, grp_layer(layer));
        correction = decl_w(b, cn, RAD_F32, { c.experts }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                            grp_layer(layer));
        if (!projection || !correction) return RAD_E_INVAL;
        op_project = rw(b,
                        RAD_OP(b, "gemm_nt_f32",
                               RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", c.experts),
                                          RAD_INT("K", g.n_embd), RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(projection)),
                        { w.input }, { w.logits });
        RAD_ARCH_TRY(split.declare(b, nm, g, name, c.rows, c.experts, g.n_embd, projection, w.input,
                                   w.logits));
        if (c.score)
            op_select =
                rw(b,
                   RAD_OP(b, "router_scored_topk",
                          RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n_expert", c.experts),
                                     RAD_INT("top_k", c.top_k), RAD_INT("norm", c.norm),
                                     RAD_F64("route_scale", c.route_scale),
                                     RAD_STR("score", c.score), RAD_STR("dtype", "f32")),
                          RAD_WEIGHTS(correction)),
                   { w.logits }, { w.ids, w.weights });
        else if (c.groups > 1)
            op_select =
                rw(b,
                   RAD_OP(b, "router_sigmoid_group_topk",
                          RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n_expert", c.experts),
                                     RAD_INT("top_k", c.top_k), RAD_INT("n_group", c.groups),
                                     RAD_INT("topk_group", c.topk_groups), RAD_INT("norm", c.norm),
                                     RAD_F64("route_scale", c.route_scale), RAD_STR("dtype", "f32")),
                          RAD_WEIGHTS(correction)),
                   { w.logits }, { w.ids, w.weights });
        else
            op_select =
                rw(b,
                   RAD_OP(b, "router_sigmoid_topk",
                          RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n_expert", c.experts),
                                     RAD_INT("top_k", c.top_k), RAD_INT("norm", c.norm),
                                     RAD_F64("route_scale", c.route_scale), RAD_STR("dtype", "f32")),
                          RAD_WEIGHTS(correction)),
                   { w.logits }, { w.ids, w.weights });
        if (c.vl) {
            if (!src.correction_vl || !c.score) return RAD_E_INVAL;
            const char* vn = nm.f("%s.correction_vl", name);
            RAD_ARCH_TRY(map_copy(b, vn, src.correction_vl));
            correction_vl_w = decl_w(b, vn, RAD_F32, { c.experts }, RAD_ACCESS_PER_TOKEN,
                                     RAD_SHARD_NONE, grp_layer(layer));
            if (!correction_vl_w) return RAD_E_INVAL;
            op_select_vl =
                rw(b,
                   RAD_OP(b, "router_scored_topk_vl",
                          RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n_expert", c.experts),
                                     RAD_INT("top_k", c.top_k), RAD_INT("norm", c.norm),
                                     RAD_F64("route_scale", c.route_scale),
                                     RAD_STR("score", c.score), RAD_STR("dtype", "f32")),
                          RAD_WEIGHTS(correction, correction_vl_w)),
                   { w.logits }, { w.ids, w.weights });
            if (!op_select_vl) return RAD_E_INVAL;
        }
        RAD_ARCH_TRY(declare_rows(b, nm, name));
        return op_project && op_select ? RAD_OK : RAD_E_INVAL;
    }
    bool masked() const { return op_select_vl != 0; }
    /* The masked select: same projection, then the vl op with the row mask (RadBatch::vl_mask;
     * 1 inside an image span). */
    void step_masked(RadCtx* ctx, int64_t first, int64_t rows, int64_t output_first,
                     RadOperand mask) const {
        project(ctx, first, rows, output_first);
        RAD_ISSUE_N(ctx, op_select_vl, rows, brow_slice(w.logits, output_first, rows, c.experts),
                    RAD_W(correction), RAD_W(correction_vl_w), mask,
                    brow_slice(w.ids, output_first, rows, c.top_k),
                    brow_slice(w.weights, output_first, rows, c.top_k));
    }
    void project(RadCtx* ctx, int64_t first, int64_t rows, int64_t output_first = 0) const {
        if (split.takes(rows))
            split.step(ctx, rows, brow_slice(w.input, first, rows, g.n_embd), projection,
                       brow_slice(w.logits, output_first, rows, c.experts));
        else
            RAD_ISSUE_N(ctx, op_project, rows, brow_slice(w.input, first, rows, g.n_embd),
                        RAD_W(projection), brow_slice(w.logits, output_first, rows, c.experts));
    }
    /* step()'s second half, for a caller that issues other work behind the projection. */
    void select(RadCtx* ctx, int64_t rows, int64_t output_first = 0) const {
        RAD_ISSUE_N(ctx, op_select, rows, brow_slice(w.logits, output_first, rows, c.experts),
                    RAD_W(correction), brow_slice(w.ids, output_first, rows, c.top_k),
                    brow_slice(w.weights, output_first, rows, c.top_k));
    }
    void step(RadCtx* ctx, int64_t first, int64_t rows, int64_t output_first = 0) const {
        if (step_rows(ctx, first, rows, output_first)) return;
        project(ctx, first, rows, output_first);
        select(ctx, rows, output_first);
    }
};
}
} // namespace rad::arch
#endif
