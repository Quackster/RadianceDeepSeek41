/* deepseek41_test.cpp -- DeepSeek-V4.1's declared caches under --kv-cache-dtype, asserted statically
 * against the recording builder of arch_fakes.h. */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"
#include "../libr4d/r4d_ds41_qkv.h"

#include <cmath>
#include <cstring>
#include <map>
#include <string>

/* ==================================================================== the plugin under test */

/* The step and the chat format are not exercised here. */
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "../arch/deepseek41/deepseek41.cpp"
#pragma GCC diagnostic pop

namespace {

/* A small DeepSeek-V4.1 in llama.cpp's GGUF keys: three layers at compress ratios 0, r, r (the kv
 * and index source at layer 1), the 512-wide latent and 128-wide index keys the kernels serve,
 * everything else narrow (an expert whole 128 x 128 scale blocks on each of three ranks). Two
 * output groups, so a third rank is attention-zero. One ratio a model: the recording builder has
 * one block size for every group, and a compressed group's must be its ratio. */
struct Ds41Meta {
    std::vector<std::string> k, v;
    std::vector<const char*> kp, vp;
    RadModelMeta meta{};
    /* `vision_cfg`: the config's vision_config stated, as in a container converted without the
     * tower's weights. `dspark`: by default one stage (blk.3) proposing blocks of 3, fed from layers
     * 1 and 2. `n_layer`: layers at ratios 0, r, r, ... (the decode-switch tests take 4).
     * `engram`: an Engram block at layer 1 (2-grams and 3-grams, two heads each, 32 wide). */
    explicit Ds41Meta(int r, bool vision_cfg = false, bool dspark = false, int n_layer = 3,
                      bool engram = false, int stages = 1, int block = 3) {
        std::string ratios = "0";
        for (int l = 1; l < n_layer; ++l) ratios += "," + std::to_string(r);
        const std::string layers = std::to_string(n_layer);
        const std::pair<const char*, const char*> kv[] = {
            { "deepseek41.block_count", layers.c_str() },
            { "deepseek41.embedding_length", "256" },
            { "deepseek41.attention.head_count", "4" },
            { "deepseek41.attention.key_length", "512" },
            { "deepseek41.rope.dimension_count", "64" },
            { "deepseek41.attention.q_lora_rank", "64" },
            { "deepseek41.attention.output_group_count", "2" },
            { "deepseek41.attention.output_lora_rank", "64" },
            { "deepseek41.attention.sliding_window", "128" },
            { "deepseek41.expert_count", "12" },
            { "deepseek41.expert_used_count", "2" },
            { "deepseek41.expert_feed_forward_length", "384" },
            { "deepseek41.hyper_connection.count", "4" },
            { "deepseek41.hyper_connection.sinkhorn_iterations", "3" },
            { "deepseek41.hyper_connection.epsilon", "1e-6" },
            { "deepseek41.attention.indexer.head_count", "4" },
            { "deepseek41.attention.indexer.key_length", "128" },
            { "deepseek41.attention.indexer.top_k", "64" },
            { "deepseek41.attention.compress_rope_freq_base", "160000" },
            { "deepseek41.attention.compress_ratios", ratios.c_str() },
            { "deepseek41.attention.kv_source_layers", "1" },
            { "deepseek41.attention.indexer.source_layers", "1" },
        };
        for (const auto& e : kv) { k.push_back(e.first); v.push_back(e.second); }
        if (vision_cfg) { k.push_back("vision_config.hidden_size"); v.push_back("1152"); }
        if (dspark) {
            const std::string ns = std::to_string(stages), size = std::to_string(block);
            const std::pair<const char*, const char*> dk[] = {
                { "deepseek41.nextn_predict_layers", ns.c_str() },
                { "deepseek41.dspark.block_size", size.c_str() },
                { "deepseek41.dspark.noise_token_id", "5" },
                { "deepseek41.dspark.target_layers", "1,2" },
                { "deepseek41.dspark.markov_rank", "32" },
            };
            for (const auto& e : dk) { k.push_back(e.first); v.push_back(e.second); }
        }
        if (engram) {
            const std::pair<const char*, const char*> ek[] = {
                { "deepseek41.ple.layers", "1" },
                { "deepseek41.ple.ngram_size", "3" },
                { "deepseek41.ple.heads_per_ngram", "2" },
                { "deepseek41.embedding_length_per_layer_input", "32" },
                { "deepseek41.engram.pad_token_id", "0" },
                { "deepseek41.ple.head_vocab_sizes", "16,16,16,16" },
            };
            for (const auto& e : ek) { k.push_back(e.first); v.push_back(e.second); }
        }
        for (size_t i = 0; i < k.size(); ++i) { kp.push_back(k[i].c_str()); vp.push_back(v[i].c_str()); }
        meta.arch_id = "deepseek41";
        meta.n_layers = n_layer;
        meta.n_embd = 256;
        meta.n_head = 4;
        meta.n_head_kv = 1;
        meta.head_dim = 512;
        meta.n_vocab = 1200;
        meta.n_expert = 12;
        meta.n_expert_used = 2;
        meta.n_expert_shared = 1;
        meta.rms_eps = 1e-6f;
        meta.rope_theta = 10000.0f;
        meta.n_kv = (int)kp.size();
        meta.kv_key = kp.data();
        meta.kv_val = vp.data();
    }
};

/* The routed experts as plain bf16 planes: the bf16 grouped GEMMs on the bf16 activation. */
void ds41_encs(RadBuilder& b) {
    const RadEncoding plain = rad_enc_plain(RAD_BF16);
    b.encs = { { "ffn_gate_up_exps", plain }, { "ffn_down_exps", plain } };
}

RadBuildCtx ds41_ctx(int kv_dtype, int rank, int world) {
    RadBuildCtx c{};
    c.rank = rank;
    c.world_size = world;
    c.max_tok = 64;
    c.max_seqs = 2;
    c.max_ctx = 4096;
    c.max_spec = 0;
    c.kv_dtype = kv_dtype;
    return c;
}

/* Ops of a sizing declare at `R` tokens that differ from the real declare's: another op at the same
 * index, or a fixed parameter that moved (a capacity -- qsa_work's work -- may only be no larger),
 * as the core checks them. Each is printed. */
int ops_differing(const RadBuilder& full, const RadBuilder& small, int64_t R) {
    if (small.ops.size() != full.ops.size()) {
        fprintf(stderr, "    R %lld: %zu ops, real %zu\n", (long long)R, small.ops.size(), full.ops.size());
        return 1;
    }
    int differ = 0;
    for (size_t i = 0; i < full.ops.size(); ++i) {
        if (small.ops[i].op != full.ops[i].op) {
            fprintf(stderr, "    R %lld: op %zu is '%s', real '%s'\n", (long long)R, i, small.ops[i].op.c_str(),
                    full.ops[i].op.c_str());
            ++differ;
            continue;
        }
        if (small.ops[i].p.size() != full.ops[i].p.size()) {
            ++differ;
            continue;
        }
        for (size_t k = 0; k < full.ops[i].p.size(); ++k) {
            const RecParam& a = full.ops[i].p[k];
            const RecParam& b = small.ops[i].p[k];
            if (a.kind == RAD_P_RANGE) continue;
            if (full.ops[i].op == "qsa_work" && a.key == "work" && b.ival <= a.ival) continue;
            if (a.ival != b.ival || a.sval != b.sval || a.dval != b.dval) {
                fprintf(stderr, "    R %lld: op %zu '%s' param '%s': %lld real, %lld small\n", (long long)R, i,
                        full.ops[i].op.c_str(), a.key.c_str(), a.ival, b.ival);
                ++differ;
            }
        }
    }
    return differ;
}

}  // namespace

/* --kv-cache-dtype fp8 narrows the compressed latent and index-key groups alone to block-scaled
 * E4M3 entries: each group is E4M3 at the entry's bytes (544 latent, 144 index keys, over 2r halves
 * of the r slots of a block), every entry_store packs in its group's format and every reader
 * (attn_sparse_sink at ratio > 0, index_score) names it. The window and the compressor's tail keep
 * bf16 and f32, and bf16 (or no dtype) declares the bf16 groups with no format anywhere. The
 * attention-zero rank (rank 2 of 3: two output groups) declares the same groups and stores. */
TEST(ds41_fp8_kv_cache_narrows_the_latent_and_index_groups_only) {
    for (int r : { 1, 2 })
    for (int world : { 1, 3 })
        for (int kv_dtype : { (int)RAD_DT_INVALID, (int)RAD_BF16, (int)RAD_F8E4M3 }) {
            Ds41Meta dm(r);
            const bool narrow = kv_dtype == RAD_F8E4M3;
            const int rank = world - 1;
            RadBuilder b;
            b.kv_block = r;
            ds41_encs(b);
            const RadBuildCtx build = ds41_ctx(kv_dtype, rank, world);
            int rc = RAD_OK;
            const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
            if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
            REQUIRE_EQ(rc, RAD_OK);
            std::map<std::string, const RecKV*> groups;
            for (const auto& g : b.kv_groups) groups[g.name] = &g;
            {
                const std::string cn = "kv_compressed_r" + std::to_string(r);
                const std::string in = "kv_index_r" + std::to_string(r);
                REQUIRE(groups.count(cn) && groups.count(in));
                const RecKV* cg = groups[cn];
                const RecKV* ig = groups[in];
                CHECK_EQ(cg->d.dtype, narrow ? (uint32_t)RAD_F8E4M3 : (uint32_t)RAD_BF16);
                CHECK_EQ(cg->d.head_dim, (narrow ? 544 : 512) / r / 2);
                CHECK_EQ(ig->d.dtype, narrow ? (uint32_t)RAD_F8E4M3 : (uint32_t)RAD_BF16);
                CHECK_EQ(ig->d.head_dim, (narrow ? 144 : 128) / r / 2);
            }
            REQUIRE(groups.count("kv_window"));
            CHECK_EQ(groups["kv_window"]->d.dtype, (uint32_t)RAD_BF16);
            if (r > 1) {           /* the compressor's ring of a ratio above 1 */
                REQUIRE(groups.count("kv_comp_tail_r2"));
                CHECK_EQ(groups["kv_comp_tail_r2"]->d.dtype, (uint32_t)RAD_F32);
            }
            int lat_st = 0, idx_st = 0, attn_c = 0, attn_w = 0, scores = 0, bad = 0;
            for (const auto& o : b.ops) {
                if (o.op == "entry_store") {
                    const long long n = pint(&o, "n");
                    const std::string want = !narrow ? "<absent>" : (n == 512 ? "e4m3_e4m3_16" : "e4m3_ue8m0_32");
                    lat_st += n == 512;
                    idx_st += n == 128;
                    if (pstr(&o, "format") != want) ++bad;
                } else if (o.op == "attn_sparse_sink") {
                    const bool comp = pint(&o, "ratio") > 0;
                    (comp ? attn_c : attn_w) += 1;
                    if (pstr(&o, "latent_format") != (narrow && comp ? "e4m3_e4m3_16" : "<absent>")) ++bad;
                } else if (o.op == "index_score") {
                    ++scores;
                    if (pstr(&o, "key_format") != (narrow ? "e4m3_ue8m0_32" : "<absent>")) ++bad;
                }
            }
            CHECK_EQ(bad, 0);
            CHECK_EQ(lat_st, 1);   /* one store a kv source (layer 1) */
            CHECK_EQ(idx_st, 1);
            if (rank == 0) {       /* an attention rank reads them: 2 compressing layers, 1 window-only,
                                    * the index source's runs of rows scored */
                CHECK_EQ(attn_c, 2);
                CHECK_EQ(attn_w, 1);
                CHECK(scores >= 1);
            }
            bool noted = false;
            for (const auto& n : b.notes) noted |= n.find("KV cache fp8") != std::string::npos;
            CHECK_EQ(noted, narrow);
        }
}

/* Text-only serving (max_enc_patches 0, which the engine sets when the container has no tower's
 * weights) declares no image-span router correction, even when the metadata states a
 * vision_config: such a container carries no exp_probs_b_vl, and its routers read the text bias. */
TEST(ds41_text_only_serving_declares_no_image_span_router_bias) {
    for (bool vision_cfg : { false, true }) {
        Ds41Meta dm(2, vision_cfg);
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(RAD_BF16, 0, 1);
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
        if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
        REQUIRE_EQ(rc, RAD_OK);
        int text = 0, image = 0;
        for (const auto& w : b.weights) {
            const std::string& n = w.name;
            const auto ends = [&](const char* t) {
                const size_t m = std::strlen(t);
                return n.size() >= m && n.compare(n.size() - m, m, t) == 0;
            };
            text += ends(".glm_router.correction");
            image += ends(".glm_router.correction_vl");
        }
        CHECK(text > 0);
        CHECK_EQ(image, 0);
    }
}

/* The file stager reads a routed layer's file-tier experts by the layer's routing counts, copied
 * back at its first expert op from the buffer the last route report named. It takes them only from
 * a RAD_BUF_PERSIST buffer, whose address is the same in every pass (Ctx::route_counts_device), and
 * reads every layer whole otherwise: all of a rank's on-disk experts, every decode step. The trunk's
 * counts are declared persistent, at one rank and at three. */
TEST(ds41_routing_counts_are_persistent_so_the_file_stager_reads_only_what_routes) {
    for (int world : { 1, 3 }) {
        Ds41Meta dm(2);
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(RAD_BF16, world - 1, world);
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
        if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
        REQUIRE_EQ(rc, RAD_OK);
        int n = 0;
        for (const auto& buf : b.bufs) {
            const std::string& s = buf.name;
            const std::string tail = "expert_counts";
            if (s.size() < tail.size() || s.compare(s.size() - tail.size(), tail.size(), tail) != 0)
                continue;
            CHECK_EQ(buf.d.kind, (int)RAD_BUF_PERSIST);
            ++n;
        }
        CHECK(n >= 1);
    }
}

/* Only bf16 and fp8 caches are served; the probe says fp8 is one. */
TEST(ds41_kv_cache_dtypes_other_than_bf16_and_fp8_are_refused) {
    Ds41Meta dm(2);
    for (int kv_dtype : { (int)RAD_I8, (int)RAD_F16 }) {
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(kv_dtype, 0, 1);
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
        CHECK_EQ(rc, RAD_E_UNSUPPORTED);
        CHECK(err.find("--kv-cache-dtype") != std::string::npos);
    }
    RadArchProbe pb{};
    REQUIRE_EQ(deepseek41::probe(&dm.meta, &pb), RAD_OK);
    CHECK_EQ(pb.kv_fp8_ok, 1);
}

/* The engine's arena levels declare again at a smaller max_tok (RadBuildCtx::shape_probe): the
 * plugin offers it (probe), a sizing declare leaves the real declare's model in place (the step
 * reads it), names the same buffers with the same widths and no more rows, and keeps the
 * compressor's work rows (comp_stage, comp_page, comp_bpos and the compressed rows the step issues
 * at the real m.work) at their full height. */
TEST(ds41_sizing_declares_keep_the_real_model_and_the_work_rows) {
    {
        Ds41Meta dm(2);
        RadArchProbe pb{};
        REQUIRE_EQ(deepseek41::probe(&dm.meta, &pb), RAD_OK);
        CHECK_EQ(pb.shape_probe_ok, 1);
    }
    for (int world : { 1, 3 }) {
        Ds41Meta dm(2);
        const int rank = world - 1;
        RadBuildCtx c = ds41_ctx(RAD_BF16, rank, world);
        c.max_tok = 512;
        RadBuilder full;
        full.kv_block = 2;
        ds41_encs(full);
        REQUIRE_EQ(deepseek41::declare(&full, &dm.meta, &c), RAD_OK);
        const deepseek41::Model* real = deepseek41::models[rank].get();
        REQUIRE(real != nullptr);
        const int64_t work = real->work;
        CHECK_EQ(work, (int64_t)(512 + 2));
        for (int64_t R : { 64, 256 }) {
            RadBuildCtx q = c;
            q.max_tok = R;
            q.shape_probe = 1;
            RadBuilder small;
            small.kv_block = 2;
            ds41_encs(small);
            REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &q), RAD_OK);
            CHECK(deepseek41::models[rank].get() == real);
            CHECK_EQ(real->work, work);
            CHECK_EQ(real->g.max_tok, (int64_t)512);
            REQUIRE_EQ(small.bufs.size(), full.bufs.size());
            int smaller = 0;
            for (size_t i = 0; i < full.bufs.size(); ++i) {
                const RecBuf& a = full.bufs[i];
                const RecBuf& b = small.bufs[i];
                CHECK_EQ(a.name, b.name);
                CHECK_EQ(a.d.rank, b.d.rank);
                CHECK_EQ(a.d.kind, b.d.kind);
                for (uint32_t d = 1; d < a.d.rank; ++d) CHECK_EQ(b.d.shape[d], a.d.shape[d]);
                if (a.d.rank > 0) {
                    CHECK(b.d.shape[0] <= a.d.shape[0]);
                    smaller += b.d.shape[0] < a.d.shape[0];
                }
                for (const char* w : { "comp_stage", "comp_page", "comp_bpos", "comp_pooled", "comp_latent",
                                       "comp_latent_normed", "index_k", "index_k_normed" })
                    if (a.name.find(w) != std::string::npos && a.name.size() - a.name.find(w) == std::strlen(w))
                        CHECK_EQ(b.d.shape[0], a.d.shape[0]);
            }
            CHECK(smaller > 0);
        }
        /* the step still runs on the real model after the sizing declares */
        auto k = kit(full, { 1, 1 }, { 30 });
        auto passes = run_passes(full, deepseek41::step, { k.get() }, rank, world);
        CHECK(steps_ok(passes));
    }
}

namespace {
struct Ds41Option {
    const char* name;
    bool set = std::getenv(name) != nullptr;
    std::string old = set ? std::getenv(name) : "";
    Ds41Option(const char* key, const char* value) : name(key) { if (value) setenv(name, value, 1); else unsetenv(name); }
    ~Ds41Option() { if (set) setenv(name, old.c_str(), 1); else unsetenv(name); }
};
}  /* namespace */

TEST(ds41_trunk_order_checks_every_layer_and_rejects_malformed_files) {
    radtest::TempDir dir("ds41_order");
    REQUIRE(dir.ok());
    const std::string path = dir / "order";
    Ds41Option enabled("RADIANCE_DS41_EXPERT_RATES", nullptr);
    Ds41Option order("RADIANCE_DS41_EXPERT_ORDER", path.c_str());
    Ds41Meta dm(2, false, false, 40);
    dm.meta.n_expert = 384;
    for (size_t i = 0; i < dm.k.size(); ++i) {
        if (dm.k[i] == "deepseek41.expert_count") dm.vp[i] = "384";
        if (dm.k[i] == "deepseek41.expert_feed_forward_length") dm.vp[i] = "2304";
    }
    std::vector<uint8_t> bytes;
    std::vector<int32_t> expected;
    for (int l = 0; l < 40; ++l)
        for (int e = 0; e < 384; ++e) {
            const int id = (l + e) % 384;
            expected.push_back(id);
            bytes.insert(bytes.end(), { (uint8_t)id, (uint8_t)(id >> 8), 0, 0 });
        }
    auto check = [&](int rc) {
        FILE* f = std::fopen(path.c_str(), "wb");
        REQUIRE(f);
        const size_t n = std::fwrite(bytes.data(), 1, bytes.size(), f);
        REQUIRE_EQ(std::fclose(f), 0);
        REQUIRE_EQ(n, bytes.size());
        for (int world : {2, 4, 6}) {
            const auto ctx = ds41_ctx(RAD_F8E4M3, 0, world);
            deepseek41::Model m{};
            REQUIRE_EQ(deepseek41::read_cfg(m.c, &dm.meta), RAD_OK);
            CHECK_EQ(deepseek41::geometry(m, &ctx), rc);
            if (rc == RAD_OK) CHECK(m.trunk_order == expected);
        }
    };
    check(RAD_OK);
    bytes.push_back(0);
    check(RAD_E_FORMAT);
    bytes.pop_back();
    bytes.back() = 1;
    check(RAD_E_FORMAT);
    bytes.back() = 0;
    bytes[bytes.size() - 4] = bytes[bytes.size() - 8];
    check(RAD_E_FORMAT);
    bytes.pop_back();
    check(RAD_E_IO);
}

TEST(ds41_packed_cache_declares_separate_row_widths) {
    struct Env {
        const char* key = "RADIANCE_DS41_PACK_KV";
        bool existed = std::getenv(key) != nullptr;
        std::string old = existed ? std::getenv(key) : "";
        ~Env() { if (existed) setenv(key, old.c_str(), 1); else unsetenv(key); }
    } env;
    unsetenv(env.key);
    for (int world : {2, 4, 6}) {
        Ds41Meta dm(2, false, true, 40, false, 3, 5);
        dm.meta.n_expert = 384;
        for (size_t i = 0; i < dm.k.size(); ++i)
            if (dm.k[i] == "deepseek41.expert_count") dm.vp[i] = "384";
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        auto c = ds41_ctx(RAD_F8E4M3, 0, world);
        c.max_spec = 5;
        REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);
        std::map<std::string, const RecKV*> groups;
        for (const auto& g : b.kv_groups) groups[g.name] = &g;
        for (const char* key : { "kv_compressed_r2", "kv_index_r2", "kv_window", "kv_dspark" }) {
            REQUIRE(groups.count(key));
            CHECK_EQ(groups[key]->d.dtype, (uint32_t)RAD_F8E4M3);
        }
        CHECK_EQ(groups["kv_compressed_r2"]->d.head_dim, 288 / 2 / 2);
        CHECK_EQ(groups["kv_index_r2"]->d.head_dim, 80 / 2 / 2);
        CHECK_EQ(groups["kv_window"]->d.head_dim, 528 / 2);
        CHECK_EQ(groups["kv_dspark"]->d.head_dim, 528 / 2);
        int count = 0;
        for (const auto& o : b.ops) {
            if (o.op == "attn_sparse_sink_packed") ++count;
            CHECK(o.op != "attn_sparse_sink");
        }
        CHECK(count >= 43);
    }
}

static RadEncoding ds41_trellis(int bits) {
    RadEncoding e{};
    rad_enc_copy_str(e.scheme, "trellis");
    rad_enc_add_plane(&e, "codes", bits == 1 ? RAD_U1 : bits == 2 ? RAD_U2 : RAD_U3, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_F32, 1, 0);
    const int t = rad_enc_add_table(&e, "trellis", RAD_I8, 1 << (bits == 3 ? 16 : 15), 1);
    e.plane[t].block[0] = 512;
    rad_enc_add_table(&e, "trellis.mad", RAD_U32, 2, 1);
    rad_enc_add_plane(&e, "scale.col", RAD_F32, 0, 128);
    rad_enc_copy_str(e.transform, "fwht128");
    return e;
}

TEST(ds41_mixed_experts_keep_corrections_and_checkpoint_ids_together) {
    struct Env {
        const char* key = "RADIANCE_DS41_EXPERT_RATES";
        bool existed = std::getenv(key) != nullptr;
        std::string old = existed ? std::getenv(key) : "";
        ~Env() { if (existed) setenv(key, old.c_str(), 1); else unsetenv(key); }
    } env;
    unsetenv(env.key);
    Ds41Option order("RADIANCE_DS41_EXPERT_ORDER", "");
    for (int world : { 2, 4, 6 }) for (bool mx : { false, true }) for (int rank = 0; rank < world; ++rank) {
        // Each rate gets an even number per rank, including the smaller TP6 fixture.
        const int total = world == 6 ? 72 : 384;
        const int local = total / world;
        const int per_rate = local / 3;
        Ds41Meta dm(2, false, true);
        dm.meta.n_expert = total;
        for (size_t i = 0; i < dm.k.size(); ++i) {
            if (dm.k[i] == "deepseek41.expert_count") dm.vp[i] = world == 6 ? "72" : "384";
            if (dm.k[i] == "deepseek41.expert_feed_forward_length") dm.vp[i] = "2304";
        }
        RadBuildCtx c = ds41_ctx(RAD_F8E4M3, rank, world);
        c.max_spec = 3;
        RadBuilder b;
        b.kv_block = 2;
        if (mx) {
            const auto e = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
            b.encs.emplace_back("blk.3.ffn_gate_up_exps", e);
            b.encs.emplace_back("blk.3.ffn_down_exps", e);
        }
        b.encs.emplace_back("ffn_gate_up_shexp", rad_enc_affine(RAD_I8, RAD_BF16, 1, 128));
        b.encs.emplace_back("ffn_down_shexp", rad_enc_affine(RAD_I8, RAD_BF16, 1, 128));
        for (int i = 0; i < total; ++i)
            b.encs.emplace_back("_exps." + std::to_string(i) + ".weight", ds41_trellis(1 + i % 3));
        REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);
        const auto& m = *deepseek41::models[rank];
        REQUIRE(m.dsp.on);
        for (const auto* layer : { &m.layers[0], &m.dsp.st[0] }) {
            const auto& moe = layer->moe;
            if (mx && layer == &m.dsp.st[0]) {
                CHECK(layer->expert_order.empty());
                CHECK(moe.op_hq != 0);
                CHECK(moe.gq_exp.op_quant != 0);
                CHECK_EQ(moe.gin_g, rad::arch::RAD_MX_GROUP);
                continue;
            }
            REQUIRE_EQ(layer->expert_order.size(), (size_t)total);
            for (rad_weight h : {moe.glm_router.projection, moe.glm_router.correction}) {
                REQUIRE(h && h <= b.weights.size());
                CHECK(b.weights[h - 1].row_order == layer->expert_order);
            }
            REQUIRE_EQ(moe.cohorts.size(), (size_t)3);
            CHECK(moe.op_hq != 0);
            CHECK(moe.gq_exp.op_quant != 0);
            for (int i = 0; i < local; ++i) {
                const int id = local * rank + 3 * (i % per_rate) + i / per_rate;
                CHECK_EQ(moe.gid(i), id);
            }
        }
    }
}

TEST(ds41_tp6_uneven_draft_shards_preserve_checkpoint_ids_independently_of_trunk) {
    Ds41Option enabled("RADIANCE_DS41_EXPERT_RATES", nullptr);
    // The 1214 drafter has 128 experts split 22/22/22/22/20/20. Give every
    // stage its own rates, independently of the 384-expert trunk.
    auto promoted = [](int stage, int id) {
        return stage == 1 ? id % 4 >= 2 : stage == 2 && id % 8 >= 6;
    };
    for (int rank = 0; rank < 6; ++rank) {
        Ds41Meta dm(2, false, true, 3, false, 3, 5);
        dm.meta.n_expert = 384;
        for (size_t i = 0; i < dm.k.size(); ++i) {
            if (dm.k[i] == "deepseek41.expert_count") dm.vp[i] = "384";
            if (dm.k[i] == "deepseek41.expert_feed_forward_length") dm.vp[i] = "2304";
        }
        dm.kp.push_back("deepseek41.dspark.expert_count");
        dm.vp.push_back("128");
        ++dm.meta.n_kv;
        dm.meta.kv_key = dm.kp.data();
        dm.meta.kv_val = dm.vp.data();
        RadBuildCtx c = ds41_ctx(RAD_F8E4M3, rank, 6);
        c.max_spec = 5;
        RadBuilder b;
        b.kv_block = 2;
        for (int stage = 0; stage < 3; ++stage) {
            const auto prefix = "blk." + std::to_string(3 + stage) + ".ffn_";
            for (const char* part : { "gate_up_exps", "down_exps" }) {
                if (!stage) b.encs.emplace_back(prefix + part, ds41_trellis(2));
                else for (int i = 0; i < 128; ++i)
                    b.encs.emplace_back(prefix + part + "." + std::to_string(i) + ".weight",
                                        ds41_trellis(2 + promoted(stage, i)));
            }
        }
        for (int i = 0; i < 384; ++i)
            b.encs.emplace_back("_exps." + std::to_string(i) + ".weight", ds41_trellis(1 + i % 3));
        REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);
        const auto& m = *deepseek41::models[rank];
        REQUIRE(m.dsp.on);
        REQUIRE_EQ(m.layers[0].expert_order.size(), (size_t)384);
        const int base = rank < 4 ? rank * 22 : 88 + (rank - 4) * 20;
        const int count = rank < 4 ? 22 : 20;
        CHECK_EQ(m.dsp.ne_base, base);
        CHECK_EQ(m.dsp.ne_rank, count);
        for (int stage = 0; stage < 3; ++stage) {
            const auto& layer = m.dsp.st[stage];
            const auto& moe = layer.moe;
            if (!stage) {
                // A uniform two-bit stage retains its original shard order.
                CHECK(layer.expert_order.empty());
                for (int i = 0; i < count; ++i) CHECK_EQ(moe.gid(i), base + i);
                continue;
            }
            REQUIRE_EQ(layer.expert_order.size(), (size_t)128);
            for (rad_weight h : {moe.glm_router.projection, moe.glm_router.correction}) {
                REQUIRE(h && h <= b.weights.size());
                CHECK(b.weights[h - 1].row_order == layer.expert_order);
            }
            int local = 0;
            for (int group = 0; group < 2; ++group)
                for (int id = base; id < base + count; ++id)
                    if (promoted(stage, id) == group)
                        CHECK_EQ(moe.gid(local++), id);
            CHECK_EQ(local, count);
        }
    }
}

/* The core compares a sizing declare's ops with the real declare's: the same op at every index, and
 * the same fixed parameters (a capacity -- qsa_work's work -- may only be no larger). At a deep
 * context the indexer scores a step in several runs, one index_score op each; a smaller max_tok must
 * name the same runs. */
TEST(ds41_sizing_declares_name_the_real_graph_at_a_deep_context) {
    Ds41Meta dm(2);
    const int world = 1, rank = 0;
    RadBuildCtx c = ds41_ctx(RAD_BF16, rank, world);
    c.max_tok = 1024;
    c.max_ctx = 524288;   /* 262145 compressed rows: 256-row index runs, four a 1024-token step */
    RadBuilder full;
    full.kv_block = 2;
    ds41_encs(full);
    REQUIRE_EQ(deepseek41::declare(&full, &dm.meta, &c), RAD_OK);
    CHECK(deepseek41::models[rank]->iparts > 1);
    for (int64_t R : { 256, 512 }) {
        RadBuildCtx q = c;
        q.max_tok = R;
        q.shape_probe = 1;
        RadBuilder small;
        small.kv_block = 2;
        ds41_encs(small);
        REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &q), RAD_OK);
        CHECK_EQ(ops_differing(full, small, R), 0);
        REQUIRE_EQ(small.bufs.size(), full.bufs.size());
        for (size_t i = 0; i < full.bufs.size(); ++i) {
            for (uint32_t d = 1; d < full.bufs[i].d.rank; ++d)
                CHECK_EQ(small.bufs[i].d.shape[d], full.bufs[i].d.shape[d]);
            if (full.bufs[i].d.rank > 0) CHECK(small.bufs[i].d.shape[0] <= full.bufs[i].d.shape[0]);
        }
    }
}

/* With 65537 compressed positions the real score plane holds 1023 rows. A
 * smaller step fits in one run, but must still declare the full op list. */
TEST(ds41_split_index_preserves_run_ownership_and_gather_order) {
    struct Env {
        const char* key = "RADIANCE_DS41_SPLIT_INDEX";
        bool existed = std::getenv(key) != nullptr;
        std::string old = existed ? std::getenv(key) : "";
        ~Env() { if (existed) setenv(key, old.c_str(), 1); else unsetenv(key); }
    } env;
    for (int world : { 4, 6 }) for (int rank = 0; rank < world; ++rank) {
        Ds41Meta dm(1);
        dm.meta.n_expert = 24;
        for (size_t i = 0; i < dm.k.size(); ++i) {
            if (dm.k[i] == "deepseek41.attention.output_group_count") dm.vp[i] = "4";
            if (dm.k[i] == "deepseek41.expert_count") dm.vp[i] = "24";
            if (dm.k[i] == "deepseek41.attention.indexer.top_k") dm.vp[i] = "512";
        }
        RadBuildCtx c = ds41_ctx(RAD_F8E4M3, rank, world);
        c.max_tok = 8192;
        c.max_ctx = 262144;
        RadBuilder off_b;
        off_b.kv_block = 1;
        ds41_encs(off_b);
        setenv(env.key, "0", 1);
        REQUIRE_EQ(deepseek41::declare(&off_b, &dm.meta, &c), RAD_OK);
        CHECK(!deepseek41::models[rank]->sel_part);
        CHECK(!deepseek41::models[rank]->layers[1].i_join);

        RadBuilder b;
        b.kv_block = 1;
        ds41_encs(b);
        unsetenv(env.key);
        REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);
        const auto& m = *deepseek41::models[rank];
        const auto& L = m.layers[1];
        REQUIRE(L.i_join && m.sel_part);
        REQUIRE_EQ(m.irows, 256);
        RadBuildCtx probe = c;
        probe.max_tok = 256;
        probe.shape_probe = 1;
        RadBuilder small;
        small.kv_block = 1;
        ds41_encs(small);
        REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &probe), RAD_OK);
        CHECK_EQ(ops_differing(b, small, 256), 0);
        for (int t : { 1024, 2048, 2049, 4096, 8192 }) {
            auto k = kit(b, {}, { t }, 0);
            const auto steps = run_passes(b, deepseek41::step, { k.get() }, rank, world);
            REQUIRE(steps_ok(steps));
            const int passes = t == 8192 ? 2 : t == 2048 || t == 4096 ? 1 : 0;
            const int part = passes ? t / (4 * passes) : 0;
            int joins = 0, scores = 0, selected = 0;
            for (const auto& issue : steps[0]->issues) {
                if (issue.op == L.i_join) {
                    CHECK_EQ(issue.n, part * 512);
                    CHECK_EQ(issue.opd[1].offset, joins * part * 4 * 512);
                    CHECK_EQ(issue.opd[1].rows, world * part);
                    if (rank < 4) CHECK_EQ(selected, (joins + 1) * part);
                    ++joins;
                }
                if (passes && rank < 4 && issue.op == L.i_topk) {
                    CHECK_EQ(issue.opd.back().handle, m.sel_part);
                    CHECK_EQ(issue.opd.back().offset, (selected % part) * 512);
                    selected += (int)issue.n;
                }
                if (std::find(L.i_runs.begin(), L.i_runs.end(), issue.op) != L.i_runs.end()) {
                    if (passes) {
                        const int p = (joins * 4 + rank) * (part / 256) + scores % (part / 256);
                        REQUIRE(p < (int)L.i_runs.size());
                        CHECK_EQ(issue.op, L.i_runs[(size_t)p]);
                    }
                    ++scores;
                }
            }
            CHECK_EQ(joins, passes);
            CHECK_EQ(scores, rank >= 4 ? 0 : passes ? t / 1024 : (t + 255) / 256);
        }
    }
}

TEST(ds41_score_plane_follows_the_arena_level_up_to_one_run) {
    Ds41Meta dm(2);
    RadBuildCtx c = ds41_ctx(RAD_F8E4M3, 0, 1);
    c.max_tok = 4096;
    c.max_ctx = 131072;
    RadBuilder full;
    full.kv_block = 2;
    ds41_encs(full);
    REQUIRE_EQ(deepseek41::declare(&full, &dm.meta, &c), RAD_OK);
    const auto* real = deepseek41::models[0].get();
    REQUIRE(real && real->iparts > 1 && real->irows > 256);
    const RecBuf* plane = find_b(full, "index_score");
    REQUIRE(plane);
    CHECK_EQ(plane->d.shape[0], real->irows);
    for (int64_t rows : { 256, 1024 }) {
        RadBuildCtx q = c;
        q.max_tok = rows;
        q.shape_probe = 1;
        RadBuilder small;
        small.kv_block = 2;
        ds41_encs(small);
        REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &q), RAD_OK);
        CHECK_EQ(ops_differing(full, small, rows), 0);
        const RecBuf* score = find_b(small, "index_score");
        REQUIRE(score);
        CHECK_EQ(score->d.shape[0], std::min(rows, real->irows));
        CHECK_EQ(score->d.shape[1], plane->d.shape[1]);
        CHECK(deepseek41::models[0].get() == real);
    }
}

/* With the DSpark drafter on, sizing declares are taken too. The query pass's planes (block rows a
 * drafting sequence, Q of them) keep the real height at every level the core asks for (none is
 * below max_seqs * (1 + depth) rows, so none is below Q); the context pass's planes follow the
 * step's rows like the trunk's; and the graph is the real one. */
TEST(ds41_sizing_declares_with_the_drafter_keep_its_query_planes) {
    for (int world : { 1, 3 }) {
        Ds41Meta dm(2, false, true);
        const int rank = world - 1;
        RadBuildCtx c = ds41_ctx(RAD_BF16, rank, world);
        /* Q = 32 x 3 = 96 query rows. The levels are the ones the core asks for here: from
         * max_seqs * (1 + depth) = 128 rows rounded up to a power of two, at least 256, then x4
         * below max_tok (Engine::probe_arena_levels); a level below Q never comes. */
        c.max_tok = 2048;
        c.max_seqs = 32;
        c.max_spec = 3;
        RadBuilder full;
        full.kv_block = 2;
        ds41_encs(full);
        REQUIRE_EQ(deepseek41::declare(&full, &dm.meta, &c), RAD_OK);
        const deepseek41::Model* real = deepseek41::models[rank].get();
        REQUIRE(real != nullptr);
        REQUIRE(real->dsp.on);
        CHECK_EQ(real->dsp.Q, (int64_t)96);
        for (int64_t R : { 256, 1024 }) {
            RadBuildCtx q = c;
            q.max_tok = R;
            q.shape_probe = 1;
            RadBuilder small;
            small.kv_block = 2;
            ds41_encs(small);
            REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &q), RAD_OK);
            CHECK(deepseek41::models[rank].get() == real);
            REQUIRE(deepseek41::probe_model != nullptr);
            CHECK(deepseek41::probe_model->dsp.on);
            CHECK_EQ(deepseek41::probe_model->dsp.Q, real->dsp.Q);
            CHECK_EQ(ops_differing(full, small, R), 0);
            REQUIRE_EQ(small.bufs.size(), full.bufs.size());
            int query = 0, context = 0;
            for (size_t i = 0; i < full.bufs.size(); ++i) {
                const RecBuf& a = full.bufs[i];
                const RecBuf& b = small.bufs[i];
                CHECK_EQ(a.name, b.name);
                for (uint32_t d = 1; d < a.d.rank; ++d) CHECK_EQ(b.d.shape[d], a.d.shape[d]);
                if (a.d.rank == 0 || a.name.find("dspark_") == std::string::npos) continue;
                bool ctx_rows = false;
                for (const char* w : { "dspark_src", "dspark_main", "dspark_main_normed", "dspark_ctx_kv",
                                       "dspark_ctx_kv_normed" })
                    ctx_rows = ctx_rows || (a.name.size() >= std::strlen(w) &&
                                            a.name.compare(a.name.size() - std::strlen(w), std::strlen(w), w) == 0);
                if (ctx_rows) {
                    CHECK_EQ(b.d.shape[0], (int64_t)R);
                    ++context;
                } else {
                    CHECK_EQ(b.d.shape[0], a.d.shape[0]);
                    ++query;
                }
            }
            CHECK(query > 0);
            CHECK(context > 0);
        }
    }
}

/* DSpark's context and query use different row ranges. Expand the device-only chains back to
 * their single ops and compare both passes with the separate-op trace, including every row
 * count. Exercise missing declarations (libref), resolution failures, and partial coverage. */
TEST(ds41_dspark_fuses_only_resolved_chains_and_preserves_all_rows) {
    const char* names[] = { "rmsnorm_rope_roundtrip", "rope_rows_roundtrip", "mhc_collapse_rmsnorm" };
    using Trace = std::vector<std::pair<std::string, int64_t>>;
    for (int world : { 1, 3, 6 }) {
        for (int rank = 0; rank < world; ++rank) {
            Trace stock[2];
            const int stages = world == 6 ? 3 : 1, block = world == 6 ? 5 : 3;
            for (int mask : { 0, 1, 2, 4, 7, 8 }) {
                Ds41Meta dm(2, false, true, 3, false, stages, block);
                RadBuilder b;
                b.kv_block = 2;
                ds41_encs(b);
                /* This matrix isolates the three original chains. The post + collapse
                 * fusion has its own test, even when enabled in the environment. */
                b.undeclared.insert("mhc_post_collapse_rmsnorm");
                for (int i = 0; i < 3; ++i) {
                    if (mask == 8) b.refuse.insert(names[i]);
                    else if (!(mask & (1 << i))) b.undeclared.insert(names[i]);
                }
                auto c = ds41_ctx(RAD_BF16, rank, world);
                c.max_spec = block;
                REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);
                const auto& m = *deepseek41::models[rank];
                REQUIRE(m.dsp.on);
                const auto trunk = kit(b, {}, { 12, 8 }, 0);
                const auto context = context_pass(b, *trunk);
                const auto query = query_pass(b, 2, block, block);
                const auto passes = run_passes(b, deepseek41::step, { context.get(), query.get() }, rank, world);
                REQUIRE(steps_ok(passes));
                for (int pass : { 0, 1 }) {
                    Trace expanded;
                    int fused[3]{};
                    for (const auto& issue : passes[pass]->issues) {
                        const RecOp* op = b.op_of(issue.op);
                        REQUIRE(op && op->resolved);
                        const auto emit = [&](const char* name) { expanded.emplace_back(name, issue.n); };
                        if (op->op == names[0] || op->op == names[1]) {
                            const bool key = op->op == names[0];
                            ++fused[key ? 0 : 1];
                            CHECK_EQ(issue.n, pass ? 2 * block : 20);
                            REQUIRE(param(op, "M") != nullptr);
                            CHECK_EQ(param(op, "M")->ihi, pass ? m.dsp.Q : c.max_tok);
                            CHECK_EQ(pint(op, "inverse"), key ? 0 : 1);
                            REQUIRE_EQ(issue.opd.size(), key ? (size_t)5 : (size_t)3);
                            const auto& d = m.dsp;
                            CHECK_EQ(issue.opd[0].handle, !key ? d.o : pass ? d.kv_ : d.ckv);
                            if (key) CHECK_EQ(issue.opd[2].handle, pass ? d.kvn : d.ckvn);
                            CHECK(issue.opd.back().raw == passes[pass]->batch->positions);
                            CHECK_EQ(pint(op, "block"), 32);
                            CHECK(pstr(op, "format") == "fp8_e4m3");
                            CHECK(pstr(op, "scale") == "ue8m0");
                            if (key) emit("rmsnorm");
                            emit("ds41_rope_rows");
                            emit("quant_roundtrip");
                        } else if (op->op == names[2]) {
                            ++fused[2];
                            CHECK_EQ(issue.n, 2 * block);
                            REQUIRE_EQ(issue.opd.size(), (size_t)5);
                            const auto& d = m.dsp;
                            const bool ffn = issue.opd[4].handle == d.act.x;
                            CHECK_EQ(issue.opd[0].handle, ffn ? d.h1 : d.h0);
                            CHECK_EQ(issue.opd[1].handle, ffn ? d.pre_a : d.pre_f);
                            CHECK_EQ(issue.opd[2].handle, d.x);
                            emit("mhc_collapse");
                            emit("rmsnorm");
                        } else {
                            emit(op->op.c_str());
                        }
                    }
                    CHECK_EQ(fused[0], !m.zero && (mask & 1) ? stages : 0);
                    CHECK_EQ(fused[1], pass && !m.zero && (mask & 2) ? stages : 0);
                    CHECK_EQ(fused[2], pass && (mask & 4) ? (m.zero ? stages : 2 * stages) + 1 : 0);
                    if (mask == 0) stock[pass] = expanded;
                    else CHECK(expanded == stock[pass]);
                }
            }
        }
    }
}


TEST(ds41_dspark_couples_all_predictions_and_preserves_greedy_tokens) {
    Ds41Option cand("RADIANCE_DS41_DSPARK_CAND", "32");
    Ds41Option temp("RADIANCE_DS41_COUPLE_QTEMP", "0.7");
    Ds41Option fuse("RADIANCE_DS41_DSP_FUSE", "1");
    for (int world : { 1, 6 }) for (int rank = 0; rank < world; ++rank) {
        Ds41Meta dm(2, false, true, 3, false, 3, 5);
        auto c = ds41_ctx(RAD_F8E4M3, rank, world);
        c.max_spec = 5;
        c.draft_coupling = 1;
        c.max_tok = 1024;
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);
        const auto& d = deepseek41::models[rank]->dsp;
        REQUIRE(d.propose && d.draws && d.state);
        const auto& draw = b.bufs[d.draws - 1];
        const auto& state = b.bufs[d.state - 1];
        CHECK_EQ(draw.name, "mtp_couple_draws");
        CHECK_EQ(state.name, "mtp_couple_state");
        CHECK_EQ(draw.d.kind, RAD_BUF_PERSIST);
        CHECK_EQ(state.d.kind, RAD_BUF_PERSIST);
        CHECK_EQ(draw.d.dtype, (uint32_t)RAD_U32);
        CHECK_EQ(state.d.dtype, (uint32_t)RAD_U32);
        CHECK_EQ(draw.d.shape[0], c.max_seqs);
        CHECK_EQ(draw.d.shape[1], (int64_t)RAD_MTP_COUPLE_DRAW_WORDS);
        CHECK_EQ(state.d.shape[0], 5);
        CHECK_EQ(state.d.shape[1], c.max_seqs);
        CHECK_EQ(state.d.shape[2], (int64_t)RAD_MTP_COUPLE_STATE_WORDS);
        CHECK_EQ(b.drafter.proposal_pitch, 5);
        const auto* op = b.op_of(d.propose);
        REQUIRE(op && op->op == "dflash_couple_propose");
        CHECK_EQ(pint(op, "steps"), 5);
        CHECK_EQ(pint(op, "anchor_stride"), 5);
        CHECK_EQ(pint(op, "max_rounds"), 5);
        CHECK_EQ(pint(op, "top_k"), 32);
        CHECK_EQ(pint(op, "n_vocab"), dm.meta.n_vocab);
        REQUIRE(param(op, "q_temp"));
        CHECK_EQ(param(op, "q_temp")->dval, 0.7);

        RadBuilder small;
        small.kv_block = 2;
        ds41_encs(small);
        c.max_tok = 64;
        c.shape_probe = 1;
        REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &c), RAD_OK);
        CHECK_EQ(ops_differing(b, small, 64), 0);
        for (int rows : { 1, 2 }) {
            auto query = query_pass(b, rows, 5, 5);
            query->b.seq_ids = query->sidx.data();
            const auto pass = run_passes(b, deepseek41::step, { query.get() }, rank, world);
            REQUIRE(steps_ok(pass));
            const auto& issued = pass[0]->issues;
            REQUIRE(issued.size() >= 2);
            CHECK_EQ(issued[issued.size() - 2].op, d.select);
            const auto& proposal = issued.back();
            CHECK_EQ(proposal.op, d.propose);
            CHECK_EQ(proposal.n, rows);
            REQUIRE_EQ(proposal.opd.size(), 10u);
            const auto& args = proposal.opd;
            CHECK_EQ(args[0].handle, d.cand_);
            CHECK_EQ(args[0].rows, rows * 5);
            CHECK_EQ(args[1].handle, d.unary);
            CHECK_EQ(args[2].handle, 0u);
            CHECK(args[3].raw == query->b.token_ids);
            CHECK_EQ(args[4].handle, d.mk1);
            CHECK_EQ(args[5].handle, d.mk2);
            CHECK(args[6].raw == query->b.seq_ids);
            CHECK_EQ(args[7].handle, d.draws);
            CHECK_EQ(args[7].rows, rows);
            CHECK_EQ(args[8].handle, d.tokens);
            CHECK_EQ(args[8].rows, rows);
            CHECK_EQ(args[9].handle, d.state);
            for (const auto& layer : d.st) {
                REQUIRE(layer.pcn_f && !layer.post_a && !layer.cn_f);
                auto index = [&](rad_op h) {
                    size_t n = 0;
                    while (n < issued.size() && issued[n].op != h) ++n;
                    return n;
                };
                const size_t post = index(layer.pcn_f), mix = index(layer.mix_f);
                REQUIRE(post < mix && mix < index(layer.post_f));
                CHECK_EQ(issued[post].n, 5 * rows);
                CHECK_EQ(issued[mix].n, 5 * rows);
                REQUIRE_EQ(issued[post].opd.size(), 9u);
                CHECK_EQ(issued[post].opd[2].handle, d.post);
                CHECK_EQ(issued[post].opd[3].handle, d.comb);
                CHECK_EQ(issued[post].opd[4].handle, d.h1);
                CHECK_EQ(issued[post].opd[5].handle, d.pre_a);
                CHECK_EQ(issued[post].opd[8].handle, d.act.x);
            }
        }
        auto short_query = query_pass(b, 1, 5, 3);
        short_query->b.seq_ids = short_query->sidx.data();
        const auto bad = run_passes(b, deepseek41::step, { short_query.get() }, rank, world);
        CHECK(!bad[0]->step_fail.empty());
        CHECK(bad[0]->issues.empty());
    }
}

TEST(ds41_dspark_coupling_fails_closed_but_missing_post_fusion_is_optional) {
    Ds41Option fuse("RADIANCE_DS41_DSP_FUSE", "1");
    Ds41Meta dm(2, false, true);
    auto c = ds41_ctx(RAD_BF16, 0, 3);
    c.max_spec = 3;
    c.draft_coupling = 1;
    for (int mode = 0; mode < 4; ++mode) {
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        if (mode == 0) b.undeclared.insert("dflash_couple_propose");
        if (mode == 1) b.refuse.insert("dflash_couple_propose");
        if (mode == 2) b.refuse.insert("mhc_post_collapse_rmsnorm");
        c.dspark_walk = mode == 3;
        if (mode == 2) {
            REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);
            const auto& layer = deepseek41::models[0]->dsp.st.front();
            CHECK(layer.post_a && layer.cn_f && !layer.pcn_f);
        } else CHECK_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_E_UNSUPPORTED);
    }
    c.dspark_walk = 0;
    for (const auto& p : { std::make_pair("RADIANCE_DS41_COUPLE_QTEMP", "nan"),
                           std::make_pair("RADIANCE_DS41_COUPLE_QTEMP", "0"),
                           std::make_pair("RADIANCE_DS41_DSPARK_CAND", "17"),
                           std::make_pair("RADIANCE_DS41_DSPARK_CAND", "34") }) {
        Ds41Option bad(p.first, p.second);
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        CHECK_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_E_INVAL);
    }
}

TEST(ds41_quantised_heads_use_gemm_weight_planes_and_return_fp32_logits) {
    Ds41Meta dm(2, false, true, 3, false, 3, 5);
    dm.meta.n_vocab = 129280;
    for (int group : { 128, 256 }) for (int rank = 0; rank < 6; ++rank) {
        auto c = ds41_ctx(RAD_BF16, rank, 6);
        c.max_spec = 5;
        c.max_tok = 1024;
        c.max_out_rows = 128;
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        const auto weight = group == 128 ? rad_enc_affine(RAD_I8, RAD_BF16, 1, 128) : rad_enc_iq8r();
        b.encs.emplace_back("output.weight", weight);
        b.encs.emplace_back("dspark.fc.weight", weight);
        REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);
        const auto& m = *deepseek41::models[rank];
        const auto& d = m.dsp;
        REQUIRE(d.on && d.head_cast && m.head_cast && m.wsc.count(m.head));
        const auto& scale = b.weights[m.wsc.at(m.head) - 1];
        const auto& codes = b.weights[m.head - 1];
        CHECK_EQ(codes.d.dtype, (uint32_t)RAD_I8);
        CHECK_EQ(scale.d.dtype, (uint32_t)(group == 128 ? RAD_BF16 : RAD_U8));
        CHECK_EQ(scale.d.shape[1], group == 128 ? 2 : 256);
        CHECK_EQ(std::string(scale.d.planes), group == 128 ? "scale" : "scale,scale.1");
        CHECK_EQ(scale.span_lo, codes.span_lo);
        CHECK_EQ(scale.span_hi, codes.span_hi);
        CHECK_EQ(scale.span_lo, m.g.vocab_off);
        CHECK_EQ(scale.span_hi, m.g.vocab_off + m.g.n_vocab);
        CHECK_EQ(m.g.n_vocab, rank == 5 ? 21120 : 21632);
        CHECK_EQ(b.bufs[m.head_bf16 - 1].d.shape[0], 128);
        CHECK_EQ(b.bufs[d.head_bf16 - 1].d.shape[0], d.Q);
        RadBuilder small;
        small.kv_block = 2;
        small.encs = b.encs;
        c.max_tok = 64;
        c.shape_probe = 1;
        REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &c), RAD_OK);
        CHECK_EQ(ops_differing(b, small, 64), 0);
        REQUIRE_EQ(b.bufs.size(), small.bufs.size());
        for (size_t j = 0; j < b.bufs.size(); ++j) {
            CHECK_EQ(b.bufs[j].name, small.bufs[j].name);
            CHECK(b.bufs[j].d.shape[0] >= small.bufs[j].d.shape[0]);
        }
        const auto trunk = kit(b, { 3 }, {});
        const auto context = context_pass(b, *trunk);
        const auto query = query_pass(b, 2, 5, 5);
        const auto steps = run_passes(b, deepseek41::step, { trunk.get(), context.get(), query.get() }, rank, 6);
        REQUIRE(steps_ok(steps));
        for (int p : { 0, 1, 2 }) {
            const auto& issues = steps[p]->issues;
            const rad_op gemm = p == 0 ? m.head_op : p == 1 ? d.c_fc : d.head;
            if (p == 1 && m.zero) { CHECK(issues.empty()); continue; }
            const int64_t rows = p == 2 ? 10 : 3;
            const int64_t k = p == 1 ? 512 : 256;
            const auto w = p == 1 ? d.fc : m.head;
            REQUIRE(m.qops.count(gemm));
            const auto& wire = m.qops.at(gemm);
            const auto* op = b.op_of(gemm);
            REQUIRE(op && op->op == "gemm_nt_q");
            CHECK_EQ(pint(op, "group"), group);
            CHECK_EQ(pint(op, "K"), k);
            CHECK_EQ(pint(op, "N"), p == 1 ? 256 : m.g.n_vocab);
            CHECK_EQ(b.bufs[wire.codes - 1].d.shape[1], k);
            CHECK_EQ(b.bufs[wire.scales - 1].d.shape[1], k / group);
            CHECK(b.bufs[wire.codes - 1].d.shape[0] >= rows);
            size_t i = 0;
            while (i < issues.size() && issues[i].op != gemm) ++i;
            REQUIRE(i > 0 && i < issues.size());
            CHECK_EQ(issues[i - 1].op, wire.op);
            CHECK_EQ(issues[i].n, rows);
            const auto& args = issues[i].opd;
            REQUIRE_EQ(args.size(), 7u);
            CHECK_EQ(args[0].handle, wire.codes);
            CHECK_EQ(args[1].handle, wire.scales);
            CHECK_EQ(args[2].handle, w);
            CHECK_EQ(args[3].handle, m.wsc.at(w));
            CHECK_EQ(args[4].handle, p == 0 ? m.head_bf16 : p == 1 ? d.c : d.head_bf16);
            if (p == 1) continue;
            REQUIRE(i + 1 < issues.size());
            const auto& cast = issues[i + 1];
            CHECK_EQ(cast.op, p == 0 ? m.head_cast : d.head_cast);
            CHECK_EQ(cast.n, rows);
            CHECK_EQ(pstr(b.op_of(cast.op), "to"), "f32");
            REQUIRE_EQ(cast.opd.size(), 2u);
            CHECK_EQ(cast.opd[0].handle, args[4].handle);
            CHECK_EQ(cast.opd[1].handle, p == 0 ? m.logits : d.logits);
        }
    }
}

TEST(ds41_quantised_grouped_output_writes_dense_tiles_then_copies_with_the_actual_stride) {
    Ds41Meta dm(2, false, true);
    RadBuilder b;
    b.kv_block = 2;
    ds41_encs(b);
    b.encs.emplace_back("attn_output_a.", rad_enc_iq8r());
    auto c = ds41_ctx(RAD_BF16, 0, 1);
    c.max_spec = 3;
    REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);
    const auto& m = *deepseek41::models[0];
    REQUIRE_EQ(m.gr, 2);
    REQUIRE(m.oa_group && m.dsp.oa_group);
    const auto trunk = kit(b, { 3 }, {});
    const auto query = query_pass(b, 1, 3, 3);
    auto steps = run_passes(b, deepseek41::step, { trunk.get(), query.get() });
    REQUIRE(steps_ok(steps));
    for (int pass : { 0, 1 }) {
        const auto& ops = steps[pass]->issues;
        const auto& layers = pass ? m.dsp.st : m.layers;
        const auto group = pass ? m.dsp.oa_group : m.oa_group;
        for (const auto& layer : layers) for (size_t j = 0; j < 2; ++j) {
            size_t i = 0;
            while (i < ops.size() && ops[i].op != layer.o_a[j]) ++i;
            REQUIRE(i > 0 && i + 1 < ops.size());
            CHECK_EQ(ops[i - 1].opd[0].offset, (int64_t)j * 1024);
            CHECK_EQ(ops[i - 1].opd[0].cols, 1024);
            CHECK_EQ(ops[i].opd[4].handle, group);
            CHECK_EQ(ops[i].opd[4].cols, 0);
            const auto& copy = ops[i + 1];
            CHECK_EQ(copy.op, layer.o_a_copy[j]);
            CHECK_EQ(copy.opd[0].handle, group);
            CHECK_EQ(copy.opd[1].handle, pass ? m.dsp.oa : m.oa);
            CHECK_EQ(copy.opd[1].offset, (int64_t)j * m.c.o_rank);
            CHECK_EQ(copy.opd[1].cols, m.c.o_rank);
        }
    }
}

TEST(ds41_query_quantiser_reuse_obeys_input_rotation_group_and_intervening_writes) {
    Ds41Option fuse("RADIANCE_DS41_QB_NORM", "1");
    Ds41Option reuse("RADIANCE_DS41_DEDUP_Q", "1");
    const auto plain = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    auto rot = plain;
    rad_enc_copy_str(rot.transform, "fwht128");
    for (int mode = 0; mode < 6; ++mode) {
        /* Q-A and KV share a 256-wide input. A Q-B of the same width and group
         * overwrites it in DSpark, where KV runs after Q-B. */
        const bool same_width = mode == 1, indexed = mode == 2;
        const bool unrotated = mode == 3, refused = mode == 4, wide = mode == 5;
        Ds41Meta dm(2, false, true, 3, false, 3, 5);
        for (size_t i = 0; i < dm.k.size(); ++i)
            if (dm.k[i] == "deepseek41.attention.q_lora_rank")
                dm.vp[i] = same_width || wide ? "256" : "128";
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        b.encs.emplace_back("attn_q_a.weight", rot);
        b.encs.emplace_back("attn_kv.weight", unrotated ? plain : rot);
        for (int l = 0; l < 6; ++l)
            b.encs.emplace_back("blk." + std::to_string(l) + ".attn_q_b.weight", wide ? rad_enc_iq8r() : rot);
        if (indexed) b.encs.emplace_back("indexer.attn_q_b.weight", rot);
        if (refused) b.refuse.insert("rmsnorm_had_quant_i8g");
        auto c = ds41_ctx(RAD_BF16, 0, 6);
        c.max_spec = 5;
        REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);
        const auto& m = *deepseek41::models[0];
        const auto& d = m.dsp;
        const auto trunk = kit(b, { 3 }, {});
        const auto ctx = context_pass(b, *trunk);
        const auto query = query_pass(b, 1, 5, 5);
        const auto steps = run_passes(b, deepseek41::step, { trunk.get(), ctx.get(), query.get() }, 0, 6);
        REQUIRE(steps_ok(steps));
        const auto count = [&](int pass, rad_op op) {
            int n = 0;
            for (const auto& i : steps[pass]->issues) if (i.op == op) ++n;
            return n;
        };
        REQUIRE(m.layers[1].i_score);
        for (int pass : { 0, 2 }) {
            const auto& layers = pass ? d.st : m.layers;
            for (const auto& l : layers) {
                const bool idx = indexed && l.i_score;
                const bool fused = !idx && !refused;
                CHECK_EQ(l.qb_f != 0, fused);
                CHECK_EQ(l.reuse_kv, !unrotated && (!pass || !same_width));
                CHECK_EQ(l.reuse_qb, idx);
                CHECK_EQ(count(pass, l.q_an), fused ? 0 : 1);
                CHECK_EQ(count(pass, m.qops.at(l.kv_g).op), l.reuse_kv ? 0 : 1);
                CHECK_EQ(count(pass, m.qops.at(l.q_b).op), fused || idx ? 0 : 1);
                if (fused) {
                    CHECK_EQ(count(pass, l.qb_f), 1);
                    CHECK_EQ(pint(b.op_of(l.qb_f), "group"), wide ? 256 : 128);
                    for (const auto& issue : steps[pass]->issues) if (issue.op == l.qb_f) {
                        REQUIRE_EQ(issue.opd.size(), 6u);
                        CHECK_EQ(issue.opd[3].handle, m.qops.at(l.q_b).codes);
                        CHECK_EQ(issue.opd[4].handle, m.qops.at(l.q_b).scales);
                        CHECK_EQ(issue.opd[5].handle, pass ? d.qrn : m.qrn);
                    }
                }
            }
        }
        for (size_t i = 0; i < d.st.size(); ++i) {
            CHECK_EQ(count(1, d.st[i].d_kv), 1);
            CHECK_EQ(count(1, m.qops.at(d.st[i].d_kv).op), i == 0 ? 1 : 0);
        }
    }
}

RAD_TEST_MAIN()

/* ==================================================================== opt-in decode switches */
namespace {

/* A declare of the 4-layer model (kv and index source at layer 1) on `rank` of `world`, and a decode
 * and a prefill step over it. */
struct StepRun {
    RadBuilder b;
    int rc = RAD_OK;
    std::unique_ptr<Kit> dec, pre;
    std::vector<std::unique_ptr<RadCtx>> steps;
    StepRun(int rank, int world, int64_t max_tok = 64, bool quant_q = false, bool engram = false) {
        Ds41Meta dm(2, false, false, 4, engram);
        MetaKV mk(dm.meta);   /* an even count of whole experts a rank */
        if (world == 4) { mk.set("deepseek41.expert_count", "16"); mk.m.n_expert = 16; }
        b.kv_block = 2;
        ds41_encs(b);
        if (quant_q) {
            RadEncoding i8h = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
            b.encs.push_back({ "attn_q_a.weight", i8h });
            b.encs.push_back({ "attn_kv.weight", i8h });
        }
        RadBuildCtx build = ds41_ctx(RAD_BF16, rank, world);
        build.max_tok = max_tok;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, mk.meta(), &build); });
        if (rc != RAD_OK) { std::fprintf(stderr, "%s", err.c_str()); return; }
        dec = kit(b, { 1, 1 }, {});
        pre = kit(b, {}, { 8 }, 0);
        steps = run_passes(b, deepseek41::step, { dec.get(), pre.get() }, rank, world);
    }
    uint64_t hash() const { return graph_hash(b) ^ issue_hash(b, steps, { dec.get(), pre.get() }); }
    /* The step lint's findings with every number dropped: the stock step already has some under
     * the recording builder, so a switch is held to adding no new kind. */
    std::set<std::string> lint() const {
        std::set<std::string> out;
        for (std::string f : lint_step(b, view(steps))) {
            f.erase(std::remove_if(f.begin(), f.end(), [](char ch) { return ch >= '0' && ch <= '9'; }), f.end());
            out.insert(f);
        }
        return out;
    }
};
/* Findings in `got` that `stock` does not have, printed; their count. */
size_t new_lint(const std::set<std::string>& got, const std::set<std::string>& stock) {
    size_t n = 0;
    for (const auto& f : got)
        if (!stock.count(f) && ++n <= 12) std::fprintf(stderr, "    new lint: %s\n", f.c_str());
    return n;
}

}  // namespace

/* Two output groups leave the third rank without any attention heads.
 * Neither its trunk nor its block drafter reads rotary positions. */
TEST(ds41_attention_zero_omits_rotary_tables) {
    for (int rank : { 0, 2 }) {
        Ds41Meta dm(2, false, true);
        RadBuildCtx c = ds41_ctx(RAD_BF16, rank, 3);
        c.max_spec = 3;
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);
        const bool attention = rank == 0;
        CHECK_EQ(find_b(b, "rope_window") != nullptr, attention);
        CHECK_EQ(find_b(b, "rope_compressed") != nullptr, attention);
        auto trunk = kit(b, {}, { 8 }, 0);
        auto ctx = context_pass(b, *trunk);
        auto query = query_pass(b, 1, 3, 3);
        auto passes = run_passes(b, deepseek41::step, { trunk.get(), ctx.get(), query.get() }, rank, 3);
        REQUIRE(steps_ok(passes));
        REQUIRE_EQ(passes.size(), (size_t)3);
        for (const auto& pass : passes)
            CHECK_EQ(issue_of(b, *pass, "rope_table") != nullptr, attention);
    }
}

/* The fused all-reduce + post + collapse at three ranks, against the separate all-reduce (ar_pcn3
 * cleared): every world but three declares and issues the same program either way, and four ranks
 * fuse either way. On three ranks the fused op is declared on the layers a four-rank declare has it on, on every
 * rank (a collective: the attention-zero rank launches it too); the layer before each hands it its
 * MoE all-reduce on every step inside the fused row cap, so such a step issues one launch a fused
 * layer fewer (two on the attention-zero rank, whose post and collapse it also is), and a wider
 * prefill issues the stock ops. Every layer's attention all-reduce goes the same way into the
 * ffn side's post + collapse + norm, on every rank: one more launch a layer fewer. */
TEST(ds41_ar_pcn3_fuses_at_three_ranks_where_tp4_does) {
    struct Pcn3 {
        explicit Pcn3(bool on) { deepseek41::ar_pcn3 = on; }
        ~Pcn3() { deepseek41::ar_pcn3 = true; }
    };
    const std::string fused = "ar_mhc_post_collapse_rmsnorm", plain = "mhc_post_collapse_rmsnorm";

    /* four ranks: where the fused op is declared, and that the three-rank choice changes nothing there */
    bool tp4[4] = {};
    uint64_t hash4[2] = {};
    for (int on = 0; on < 2; ++on) {
        Pcn3 p(on != 0);
        Ds41Meta dm(2, false, false, 4);
        MetaKV mk(dm.meta);   /* an even count of whole experts a rank */
        mk.set("deepseek41.expert_count", "16");
        mk.m.n_expert = 16;
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(RAD_BF16, 0, 4);
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, mk.meta(), &build); });
        if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
        REQUIRE_EQ(rc, RAD_OK);
        hash4[on] = graph_hash(b);
        const auto& m = *deepseek41::models[0];
        for (int l = 0; l < 4; ++l) {
            tp4[l] = m.layers[(size_t)l].ar_pcn_a != 0;
            /* Wave 4 declares the MoE hand-off's row cap on four ranks too (was 0 there):
             * the next layer's fused op takes it, capped at min(max_tok 64, 96). */
            const bool hands4 = l + 1 < 4 ? m.layers[(size_t)(l + 1)].ar_pcn_a != 0
                                         : m.ar_pcn_fin != 0;
            CHECK_EQ(m.layers[(size_t)l].moe.ar_out_rows, (int64_t)(hands4 ? 64 : 0));
        }
    }
    CHECK_EQ(hash4[0], hash4[1]);
    CHECK(!tp4[0] && tp4[1] && tp4[2] && tp4[3]);

    for (int world : { 1, 3 }) {
        for (int rank = 0; rank < world; ++rank) {
            uint64_t stock = 0;
            std::vector<std::string> stock_dec, stock_wide;
            int stock_ar = 0;
            {
                Pcn3 p(false);
                StepRun s(rank, world, 256);
                REQUIRE_EQ(s.rc, RAD_OK);
                stock = s.hash();
                stock_dec = issued_ops(s.b, *s.steps[0]);
                stock_ar = count_issued(stock_dec, "all_reduce");
                CHECK_EQ(count_op(s.b, fused), 0);
                auto wide = kit(s.b, {}, { 128 }, 0);
                const auto ws = run_passes(s.b, deepseek41::step, { wide.get() }, rank, world);
                CHECK(steps_ok(ws));
                stock_wide = issued_ops(s.b, *ws[0]);
            }
            StepRun s(rank, world, 256);   /* as declared outside tests: fused at three ranks */
            REQUIRE_EQ(s.rc, RAD_OK);
            CHECK(steps_ok(s.steps));
            if (world != 3) { CHECK_EQ(s.hash(), stock); continue; }
            CHECK(s.hash() != stock);
            const auto& m = *deepseek41::models[rank];
            int n_fused = 0, n_f = 0;
            for (int l = 0; l < 4; ++l) {
                const bool has = m.layers[(size_t)l].ar_pcn_a != 0;
                CHECK_EQ(has, tp4[l]);
                n_fused += has;
                CHECK(m.layers[(size_t)l].ar_pcn_f != 0);
                n_f += m.layers[(size_t)l].ar_pcn_f != 0;
                const bool hands = l + 1 < 4 && tp4[l + 1];
                CHECK_EQ(m.layers[(size_t)l].moe.ar_out, hands);
                CHECK_EQ(m.layers[(size_t)l].moe.ar_out_rows,
                         (int64_t)(hands ? deepseek41::kArPcnMaxRows : 0));
            }
            /* the decode step and the 8-row prefill: inside the cap */
            for (const auto& c : s.steps) {
                const auto got = issued_ops(s.b, *c);
                CHECK_EQ(count_issued(got, fused), n_fused + n_f);
                if (c == s.steps[0]) {
                    CHECK_EQ(count_issued(got, "all_reduce"), stock_ar - n_fused - n_f);
                    /* pcn_a's plain form goes with ar_pcn_a (the attention-zero rank has none:
                     * its post and collapse go), pcn_f's with ar_pcn_f on every rank */
                    CHECK_EQ(count_issued(got, plain),
                             count_issued(stock_dec, plain) - (m.zero ? 0 : n_fused) - n_f);
                    for (const char* gone : { "mhc_post", "mhc_collapse" })
                        CHECK_EQ(count_issued(got, gone),
                                 count_issued(stock_dec, gone) - (m.zero ? n_fused : 0));
                    CHECK_EQ(got.size(),
                             stock_dec.size() - (size_t)(m.zero ? 2 : 1) * n_fused - (size_t)n_f);
                }
            }
            /* 128 rows: past the cap, so the MoE block reduces and the plain op runs, as stock */
            auto wide = kit(s.b, {}, { 128 }, 0);
            const auto ws = run_passes(s.b, deepseek41::step, { wide.get() }, rank, world);
            CHECK(steps_ok(ws));
            CHECK(issued_ops(s.b, *ws[0]) == stock_wide);
        }
    }
}

TEST(ds41_exact_tp6_fuses_both_reductions_on_every_rank_only_for_short_steps) {
    struct Env {
        const char* key = "RADIANCE_DS41_AR_PCN6";
        bool existed = std::getenv(key) != nullptr;
        std::string old = existed ? std::getenv(key) : "";
        ~Env() { if (existed) setenv(key, old.c_str(), 1); else unsetenv(key); }
    } env;
    for (int rank = 0; rank < 6; ++rank) {
        for (bool exact : {false, true}) for (bool enabled : {false, true}) {
            setenv(env.key, enabled ? "1" : "0", 1);
            Ds41Meta dm(2, false, false, 4);
            RadBuilder b;
            b.kv_block = 2;
            ds41_encs(b);
            auto ctx = ds41_ctx(RAD_BF16, rank, 6);
            ctx.tp_wire_lossy = !exact;
            REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &ctx), RAD_OK);
            for (int rows : {1, 32, 33}) {
                auto batch = kit(b, {}, {rows}, 0);
                auto passes = run_passes(b, deepseek41::step, {batch.get()}, rank, 6);
                REQUIRE(steps_ok(passes));
                auto ops = issued_ops(b, *passes[0]);
                CHECK_EQ(count_issued(ops, "ar_mhc_post_collapse_rmsnorm"),
                         exact && enabled && rows <= 32 ? 7 : 0);
            }
        }
    }
}

/* Over several ranks a one-token step row-shards each Engram projection (Model::e_cols): a rank
 * keeps the replicated weight and also declares its block of the (hc + 1) * D = 1280 output rows,
 * the blocks tile the width in rank order, and at one token the rank's GEMM writes its block before
 * one all_gather lays the blocks out as engram_kv's row: one op more than the replicated
 * projection (deepseek41::engram_split cleared). Wider steps, decode and prefill, issue the
 * replicated projection's ops, and no new kind of lint finding appears. Three ranks do not split
 * 1280 into whole 16-byte words: blocks of 432 (16s), the last rank's GEMM 416 columns of its
 * block, 16 columns nothing reads at the end of the row. One rank declares and issues the
 * replicated program. */
TEST(ds41_engram_projection_is_row_sharded_at_one_token_steps) {
    struct Split {
        explicit Split(bool on) { deepseek41::engram_split = on; }
        ~Split() { deepseek41::engram_split = true; }
    };
    /* StepRun's steps (two decode rows, an 8-row prefill), then a one-token step. */
    struct Run {
        StepRun s;
        std::unique_ptr<Kit> one;
        uint64_t hash = 0;
        Run(int rank, int world) : s(rank, world, 64, false, true) {
            if (s.rc != RAD_OK) return;
            hash = s.hash();
            one = kit(s.b, { 1 }, {});
            for (auto& c : run_passes(s.b, deepseek41::step, { one.get() }, rank, world))
                s.steps.push_back(std::move(c));
        }
    };
    const int64_t E = 1280;
    for (int world : { 1, 2, 3 }) {
        int64_t next = 0;
        for (int rank = 0; rank < world; ++rank) {
            uint64_t stock = 0;
            int stock_gath = 0;
            std::set<std::string> stock_lint;
            std::vector<std::vector<std::string>> stock_ops;
            {
                Split off(false);
                Run r(rank, world);
                REQUIRE_EQ(r.s.rc, RAD_OK);
                CHECK(steps_ok(r.s.steps));
                CHECK_EQ(deepseek41::models[rank]->e_cols, (int64_t)0);
                stock = r.hash;
                stock_gath = count_op(r.s.b, "all_gather");
                stock_lint = r.s.lint();
                for (const auto& c : r.s.steps) stock_ops.push_back(issued_ops(r.s.b, *c));
            }
            Run r(rank, world);
            REQUIRE_EQ(r.s.rc, RAD_OK);
            CHECK(steps_ok(r.s.steps));
            const auto& m = *deepseek41::models[rank];
            const RecWeight* full = find_w(r.s.b, "blk.1.engram_kv.weight");
            REQUIRE(full != nullptr);
            CHECK_EQ(full->d.shape[0], E);
            CHECK_EQ(full->d.shard, (int)RAD_SHARD_NONE);
            const RecWeight* w = find_w(r.s.b, "blk.1.engram_kv_rows.weight");
            if (world == 1) {
                CHECK_EQ(m.e_cols, (int64_t)0);
                CHECK(w == nullptr);
                CHECK_EQ(r.hash, stock);
                continue;
            }
            const int64_t cols = world == 3 ? 432 : E / world;
            CHECK_EQ(m.e_cols, cols);
            CHECK_EQ(m.e_n, std::min(cols, E - rank * cols));
            REQUIRE(w != nullptr);
            CHECK(w->d.source && std::string(w->d.source) == "blk.1.engram_kv.weight");
            CHECK(find_map(r.s.b, "blk.1.engram_kv_rows.weight") == nullptr);
            CHECK_EQ(w->d.shard, (int)RAD_SHARD_ROW);
            CHECK_EQ(w->d.shape[0], m.e_n);
            if (w->span_set) {
                CHECK_EQ(w->span_lo, rank * cols);
                CHECK_EQ(w->span_hi, rank * cols + m.e_n);
            }
            CHECK_EQ(rank * cols, next);
            next += m.e_n;
            const RecBuf* kv = find_b(r.s.b, "engram_kv");
            REQUIRE(kv != nullptr);
            CHECK_EQ(kv->d.shape[1], world * cols);
            CHECK_EQ(count_op(r.s.b, "all_gather"), stock_gath + 1);
            REQUIRE_EQ(r.s.steps.size(), stock_ops.size());
            for (size_t i = 0; i < r.s.steps.size(); ++i) {
                const auto got = issued_ops(r.s.b, *r.s.steps[i]);
                const int more = i + 1 == r.s.steps.size() ? 1 : 0;
                CHECK_EQ(count_issued(got, "all_gather"), count_issued(stock_ops[i], "all_gather") + more);
                CHECK_EQ(got.size(), stock_ops[i].size() + (size_t)more);
            }
            CHECK_EQ(new_lint(r.s.lint(), stock_lint), (size_t)0);
        }
        if (world > 1) CHECK_EQ(next, E);
    }
}

/* RADIANCE_DS41_STEP_TRIM is a bit a trim, each off by default: unset or 0, every rank of one and
 * of three declares and issues the stock program. Bit 4 fills the shared arm's ones plane once a
 * step, so a step issues a fill a layer fewer and one more. Bit 2 declares the routing table, a
 * persistent [layers, experts] i32 buffer the routers write by row, and issues what stock does.
 * Bit 1 issues stock's ops in another order: each layer's ffn mix (and the shared gate_up ahead
 * of it) before the router's selection, on a step inside the row bound; a wider prefill keeps
 * stock's order. No bit adds a kind of lint finding, alone or together. All seven bits are the
 * default; RADIANCE_DS41_STEP_TRIM=0 selects the stock program. */
TEST(ds41_step_trim_defaults_to_all_bits_and_each_changes_only_its_own_ops) {
    struct TrimEnv {
        explicit TrimEnv(const char* v) {
            if (v) setenv("RADIANCE_DS41_STEP_TRIM", v, 1);
            else unsetenv("RADIANCE_DS41_STEP_TRIM");
        }
        ~TrimEnv() { unsetenv("RADIANCE_DS41_STEP_TRIM"); }
    };
    const std::string select = "router_scored_topk", mix = "mhc_mix";
    const auto no_fill = [](std::vector<std::string> v) {
        v.erase(std::remove(v.begin(), v.end(), std::string("fill")), v.end());
        return v;
    };
    /* what is issued right before each selection */
    const auto before_select = [&](const std::vector<std::string>& v) {
        std::vector<std::string> out;
        for (size_t i = 1; i < v.size(); ++i)
            if (v[i] == select) out.push_back(v[i - 1]);
        return out;
    };
    for (int world : { 1, 3 }) {
        for (int rank = 0; rank < world; ++rank) {
            uint64_t stock = 0;
            size_t stock_routed = 0;
            std::vector<std::string> stock_dec, stock_wide;
            std::set<std::string> stock_lint;
            {
                TrimEnv env("0");
                StepRun s(rank, world, 256);
                REQUIRE_EQ(s.rc, RAD_OK);
                stock = s.hash();
                stock_lint = s.lint();
                stock_dec = issued_ops(s.b, *s.steps[0]);
                stock_routed = s.steps[0]->routed_layers.size();
                CHECK_EQ(stock_routed, (size_t)4);
                CHECK_EQ(s.b.route_table, (rad_buf)0);
                CHECK_EQ(count_issued(before_select(stock_dec), mix), 0);
                auto wide = kit(s.b, {}, { 128 }, 0);
                const auto ws = run_passes(s.b, deepseek41::step, { wide.get() }, rank, world);
                CHECK(steps_ok(ws));
                stock_wide = issued_ops(s.b, *ws[0]);
            }
            uint64_t default_trim = 0;
            {
                TrimEnv env(nullptr);
                StepRun s(rank, world, 256);
                REQUIRE_EQ(s.rc, RAD_OK);
                CHECK(steps_ok(s.steps));
                default_trim = s.hash();
                CHECK(default_trim != stock);
                const auto& m = *deepseek41::models[rank];
                CHECK_EQ(m.trim, 7);
                CHECK(m.shared_one != 0);
                CHECK(s.b.route_table != 0);
            }
            {
                TrimEnv env("0");
                StepRun s(rank, world, 256);
                REQUIRE_EQ(s.rc, RAD_OK);
                CHECK_EQ(s.hash(), stock);
            }
            for (int bits : { 1, 2, 4, 7 }) {
                TrimEnv env(std::to_string(bits).c_str());
                StepRun s(rank, world, 256);
                REQUIRE_EQ(s.rc, RAD_OK);
                CHECK(steps_ok(s.steps));
                CHECK(s.hash() != stock);
                if (bits == 7) CHECK_EQ(s.hash(), default_trim);
                CHECK_EQ(new_lint(s.lint(), stock_lint), (size_t)0);
                const auto& m = *deepseek41::models[rank];
                REQUIRE(m.g.n_ff > 0);   /* every rank of this model holds shared width */
                const auto got = issued_ops(s.b, *s.steps[0]);
                auto wide = kit(s.b, {}, { 128 }, 0);
                const auto ws = run_passes(s.b, deepseek41::step, { wide.get() }, rank, world);
                CHECK(steps_ok(ws));
                const auto got_wide = issued_ops(s.b, *ws[0]);

                /* bit 4: four layers' fills become one */
                const int fewer = (bits & 4) ? 4 - 1 : 0;
                CHECK_EQ((m.shared_one != 0), (bits & 4) != 0);
                CHECK_EQ(count_issued(got, "fill"), count_issued(stock_dec, "fill") - fewer);
                CHECK_EQ(got.size(), stock_dec.size() - (size_t)fewer);
                CHECK_EQ(got_wide.size(), stock_wide.size() - (size_t)fewer);

                /* bit 2: the table, and every layer still reports */
                CHECK_EQ(s.b.route_table != 0, (bits & 2) != 0);
                CHECK_EQ(m.mw.ecnt_pitch, (int64_t)((bits & 2) ? 12 : 0));
                if (bits & 2) {
                    CHECK_EQ(s.b.route_table, m.mw.ecnt);
                    const RadBufDecl& d = s.b.bufs[s.b.route_table - 1].d;
                    CHECK_EQ((int)d.kind, (int)RAD_BUF_PERSIST);
                    CHECK_EQ(d.dtype, (uint32_t)RAD_I32);
                    CHECK_EQ(d.rank, (uint32_t)2);
                    CHECK_EQ(d.shape[0], (int64_t)4);
                    CHECK_EQ(d.shape[1], (int64_t)12);
                }
                CHECK_EQ(s.steps[0]->routed_layers.size(), stock_routed);

                /* bit 1: stock's ops, the mix ahead of each selection; not on the wide step */
                CHECK(no_fill(got_wide) == no_fill(stock_wide));
                for (int l = 0; l < 4; ++l)
                    CHECK_EQ(m.layers[(size_t)l].moe.sh_router_rows,
                             (int64_t)((bits & 1) ? deepseek41::kArPcnMaxRows : 0));
                if (!(bits & 1)) {
                    CHECK(no_fill(got) == no_fill(stock_dec));
                } else {
                    auto a = no_fill(got), e = no_fill(stock_dec);
                    CHECK(a != e);
                    std::sort(a.begin(), a.end());
                    std::sort(e.begin(), e.end());
                    CHECK(a == e);
                    const auto prev = before_select(got);
                    CHECK_EQ(prev.size(), (size_t)4);
                    CHECK_EQ(count_issued(prev, mix), 4);
                }
            }
        }
    }
}

/* The seven settings our TP4 speed gates ran with are the plugin defaults after this change:
 * RADIANCE_DS41_STEP_TRIM=7, AR_PCN4=1, DEDUP_Q=1, QKV_MULTI=1, COUPLE_QTEMP=0.95 and DSPARK_CAND=32
 * turn on with nothing in the environment; RADIANCE_DS41_CHAIN stays opt-in. Every variable still
 * wins when set, and each of the six defaults has an explicit off value. */
namespace {

/* Saves and clears the seven speed variables so each case starts with none set, and restores them
 * after. */
struct SpeedEnv {
    struct Saved {
        const char* name;
        std::string val;
        bool set;
    };
    std::vector<Saved> saved;
    SpeedEnv() {
        for (const char* n : { "RADIANCE_DS41_CHAIN", "RADIANCE_DS41_STEP_TRIM",
                               "RADIANCE_DS41_AR_PCN4", "RADIANCE_DS41_DEDUP_Q",
                               "RADIANCE_DS41_QKV_MULTI", "RADIANCE_DS41_COUPLE_QTEMP",
                               "RADIANCE_DS41_DSPARK_CAND", "RADIANCE_DS41_FUSE_CONN",
                               "RADIANCE_DS41_ENGRAM_GATHER_AHEAD", "RADIANCE_DS41_SPLIT_INDEX",
                               "RADIANCE_DS41_CED_COMPACT" }) {
            const char* v = std::getenv(n);
            saved.push_back({ n, v ? v : "", v != nullptr });
            unsetenv(n);
        }
    }
    void set(const char* n, const char* v) { setenv(n, v, 1); }
    ~SpeedEnv() {
        for (const auto& s : saved) {
            if (s.set) setenv(s.name, s.val.c_str(), 1);
            else unsetenv(s.name);
        }
    }
};

struct SpeedDecl {
    int rc = RAD_OK;
    bool ar_pcn4 = false, dedup_q = false, qkv_multi = false, fuse_conn = false, gather_ahead = false;
    bool split_index = false, ced_compact = false;
    int trim = -1, dsp_cand = -1, dsp_dcand = -1;
    double couple_qtemp = 0.0, op_qtemp = 0.0;
    bool has_couple = false;
    std::vector<std::string> notes;
    uint64_t graph = 0;
};

/* A declare with the drafter and coupled proposal on, so all seven settings are exercised. */
SpeedDecl declare_speed(int rank, int world) {
    Ds41Meta dm(2, false, true, 3);
    MetaKV mk(dm.meta);   /* an even count of whole experts a rank */
    if (world == 4) { mk.set("deepseek41.expert_count", "16"); mk.m.n_expert = 16; }
    RadBuilder b;
    b.kv_block = 2;
    ds41_encs(b);
    RadBuildCtx c = ds41_ctx(RAD_BF16, rank, world);
    c.max_spec = 3;
    c.draft_coupling = 1;
    SpeedDecl r;
    r.rc = deepseek41::declare(&b, mk.meta(), &c);
    if (r.rc != RAD_OK) return r;
    const auto& m = *deepseek41::models[rank];
    r.ar_pcn4 = m.ar_pcn4;
    r.dedup_q = m.dedup_q;
    r.qkv_multi = m.qkv_multi;
    r.fuse_conn = m.fuse_conn;
    r.gather_ahead = m.gather_ahead;
    r.split_index = m.split_index;
    r.ced_compact = deepseek41::ced_compact_enabled();
    r.trim = m.trim;
    r.dsp_cand = m.dsp_cand;
    r.dsp_dcand = (int)m.dsp.cand;
    r.couple_qtemp = m.couple_qtemp;
    for (const auto& o : b.ops)
        if (o.op == "dflash_couple_propose") {
            r.has_couple = true;
            r.op_qtemp = pflt(&o, "q_temp");
        }
    r.notes = b.notes;
    r.graph = graph_hash(b);
    return r;
}

bool note_has(const SpeedDecl& r, const std::string& text) {
    for (const auto& n : r.notes)
        if (n.find(text) != std::string::npos) return true;
    return false;
}

int notes_matching(const SpeedDecl& r, const std::string& text) {
    int n = 0;
    for (const auto& s : r.notes)
        if (s.find(text) != std::string::npos) ++n;
    return n;
}

}  // namespace

TEST(ds41_tested_speed_settings_are_defaults_at_tp1_tp2_tp4) {
    for (int world : { 1, 2, 4 }) {
        for (int rank = 0; rank < world; ++rank) {
            SpeedEnv env;
            const SpeedDecl r = declare_speed(rank, world);
            REQUIRE_EQ(r.rc, RAD_OK);
            CHECK(r.ar_pcn4);
            CHECK(r.dedup_q);
            CHECK(r.qkv_multi);
            CHECK(r.fuse_conn);
            CHECK(r.gather_ahead);
            CHECK(r.split_index);
            CHECK(r.ced_compact);
            CHECK_EQ(r.trim, 7);
            CHECK_EQ(r.dsp_cand, 32);
            CHECK_EQ(r.dsp_dcand, 32);
            CHECK(std::fabs(r.couple_qtemp - 0.95) < 1e-12);
            REQUIRE(r.has_couple);
            CHECK(std::fabs(r.op_qtemp - 0.95) < 1e-12);
            CHECK_EQ(notes_matching(r, "DS41 speed settings:"), 1);
            CHECK(note_has(r, "DS41 speed settings: chain off"));
            CHECK(note_has(r, "step_trim 7"));
            CHECK(note_has(r, "ar_pcn4 on"));
            CHECK(note_has(r, "dedup_q on"));
            CHECK(note_has(r, "qkv_multi on"));
            CHECK(note_has(r, "couple_qtemp 0.95"));
            CHECK(note_has(r, "dspark_cand 32"));
            CHECK(note_has(r, "fuse_conn on"));
            CHECK(note_has(r, "gather_ahead on"));
            CHECK(note_has(r, "split_index on"));
            CHECK(note_has(r, "ced_compact on"));
        }
        {
            SpeedEnv env;
            const SpeedDecl base = declare_speed(0, world);
            REQUIRE_EQ(base.rc, RAD_OK);
            env.set("RADIANCE_DS41_CHAIN", "1");
            env.set("RADIANCE_DS41_STEP_TRIM", "7");
            env.set("RADIANCE_DS41_AR_PCN4", "1");
            env.set("RADIANCE_DS41_DEDUP_Q", "1");
            env.set("RADIANCE_DS41_QKV_MULTI", "1");
            env.set("RADIANCE_DS41_COUPLE_QTEMP", "0.95");
            env.set("RADIANCE_DS41_DSPARK_CAND", "32");
            env.set("RADIANCE_DS41_FUSE_CONN", "1");
            env.set("RADIANCE_DS41_ENGRAM_GATHER_AHEAD", "1");
            env.set("RADIANCE_DS41_SPLIT_INDEX", "1");
            env.set("RADIANCE_DS41_CED_COMPACT", "1");
            const SpeedDecl r = declare_speed(0, world);
            REQUIRE_EQ(r.rc, RAD_OK);
            CHECK_EQ(r.graph, base.graph);
            CHECK_EQ(r.ar_pcn4, base.ar_pcn4);
            CHECK_EQ(r.dedup_q, base.dedup_q);
            CHECK_EQ(r.qkv_multi, base.qkv_multi);
            CHECK_EQ(r.fuse_conn, base.fuse_conn);
            CHECK_EQ(r.gather_ahead, base.gather_ahead);
            CHECK_EQ(r.split_index, base.split_index);
            CHECK_EQ(r.ced_compact, base.ced_compact);
            CHECK_EQ(r.trim, base.trim);
            CHECK_EQ(r.dsp_cand, base.dsp_cand);
            CHECK_EQ(r.dsp_dcand, base.dsp_dcand);
            CHECK_EQ(r.couple_qtemp, base.couple_qtemp);
            CHECK_EQ(r.op_qtemp, base.op_qtemp);
            CHECK(note_has(r, "DS41 speed settings: chain on"));
        }
    }
    /* Since 2.10.0 the probe asks for chaining always (upstream's form). RADIANCE_DS41_CHAIN=1 now
     * only opts in the rows deepseek41 shares with other plugins (r4d_rows.cpp kChainedDs41Shared). */
    {
        SpeedEnv env;
        Ds41Meta dm(2);
        RadArchProbe pb{};
        REQUIRE_EQ(deepseek41::probe(&dm.meta, &pb), RAD_OK);
        CHECK_EQ(pb.chain_pays, RAD_CHAIN_ALWAYS);
        env.set("RADIANCE_DS41_CHAIN", "0");
        pb = RadArchProbe{};
        REQUIRE_EQ(deepseek41::probe(&dm.meta, &pb), RAD_OK);
        CHECK_EQ(pb.chain_pays, RAD_CHAIN_ALWAYS);
        env.set("RADIANCE_DS41_CHAIN", "1");
        pb = RadArchProbe{};
        REQUIRE_EQ(deepseek41::probe(&dm.meta, &pb), RAD_OK);
        CHECK_EQ(pb.chain_pays, RAD_CHAIN_ALWAYS);
    }
}

TEST(ds41_each_speed_setting_has_a_working_off_switch) {
    struct Off {
        const char* env;
        const char* val;
        const char* note;
    };
    const Off offs[] = {
        { "RADIANCE_DS41_AR_PCN4", "0", "ar_pcn4 off" },
        { "RADIANCE_DS41_DEDUP_Q", "0", "dedup_q off" },
        { "RADIANCE_DS41_QKV_MULTI", "0", "qkv_multi off" },
        { "RADIANCE_DS41_STEP_TRIM", "0", "step_trim 0" },
        { "RADIANCE_DS41_COUPLE_QTEMP", "0.6", "couple_qtemp 0.6" },
        { "RADIANCE_DS41_DSPARK_CAND", "16", "dspark_cand 16" },
        { "RADIANCE_DS41_FUSE_CONN", "0", "fuse_conn off" },
        { "RADIANCE_DS41_ENGRAM_GATHER_AHEAD", "0", "gather_ahead off" },
        { "RADIANCE_DS41_SPLIT_INDEX", "0", "split_index off" },
        { "RADIANCE_DS41_CED_COMPACT", "0", "ced_compact off" },
    };
    {
        SpeedEnv env;
        StepRun s(0, 4, 256);
        REQUIRE_EQ(s.rc, RAD_OK);
        CHECK(steps_ok(s.steps));
    }
    for (const Off& o : offs) {
        const auto is = [&](const char* n) { return !std::strcmp(o.env, n); };
        for (int world : { 1, 2, 4 }) {
            SpeedEnv env;
            const SpeedDecl base = declare_speed(0, world);
            REQUIRE_EQ(base.rc, RAD_OK);
            env.set(o.env, o.val);
            const SpeedDecl r = declare_speed(0, world);
            REQUIRE_EQ(r.rc, RAD_OK);
            CHECK_EQ(r.ar_pcn4, !is("RADIANCE_DS41_AR_PCN4"));
            CHECK_EQ(r.dedup_q, !is("RADIANCE_DS41_DEDUP_Q"));
            CHECK_EQ(r.qkv_multi, !is("RADIANCE_DS41_QKV_MULTI"));
            CHECK_EQ(r.fuse_conn, !is("RADIANCE_DS41_FUSE_CONN"));
            CHECK_EQ(r.gather_ahead, !is("RADIANCE_DS41_ENGRAM_GATHER_AHEAD"));
            CHECK_EQ(r.split_index, !is("RADIANCE_DS41_SPLIT_INDEX"));
            CHECK_EQ(r.ced_compact, !is("RADIANCE_DS41_CED_COMPACT"));
            CHECK_EQ(r.trim, is("RADIANCE_DS41_STEP_TRIM") ? 0 : 7);
            CHECK_EQ(r.dsp_cand, is("RADIANCE_DS41_DSPARK_CAND") ? 16 : 32);
            CHECK_EQ(r.dsp_dcand, r.dsp_cand);
            const double qtemp = is("RADIANCE_DS41_COUPLE_QTEMP") ? 0.6 : 0.95;
            CHECK(std::fabs(r.couple_qtemp - qtemp) < 1e-12);
            REQUIRE(r.has_couple);
            CHECK(std::fabs(r.op_qtemp - qtemp) < 1e-12);
            CHECK_EQ(notes_matching(r, "DS41 speed settings:"), 1);
            CHECK(note_has(r, o.note));
            /* The declare graph changes except for settings that only reorder, schedule or pick
             * step launches (DEDUP_Q, ENGRAM_GATHER_AHEAD, AR_PCN4 below four ranks, FUSE_CONN on
             * bf16 weights). */
            if (is("RADIANCE_DS41_DEDUP_Q") || is("RADIANCE_DS41_FUSE_CONN") ||
                is("RADIANCE_DS41_ENGRAM_GATHER_AHEAD") || is("RADIANCE_DS41_SPLIT_INDEX") ||
                is("RADIANCE_DS41_CED_COMPACT"))
                CHECK_EQ(r.graph, base.graph);
            else if (is("RADIANCE_DS41_AR_PCN4") && world != 4) CHECK_EQ(r.graph, base.graph);
            else CHECK(r.graph != base.graph);
        }
        if (is("RADIANCE_DS41_FUSE_CONN")) {
            /* On bf16 weights FUSE_CONN=0 changes the issued step ops (col+norm vs pcn). */
            SpeedEnv env;
            StepRun on(0, 4, 256, true);
            REQUIRE_EQ(on.rc, RAD_OK);
            CHECK(steps_ok(on.steps));
            env.set(o.env, o.val);
            StepRun off(0, 4, 256, true);
            REQUIRE_EQ(off.rc, RAD_OK);
            CHECK(steps_ok(off.steps));
            CHECK(on.hash() != off.hash());
        }
        if (is("RADIANCE_DS41_DEDUP_Q")) {
            /* Decode takes the qkv_multi launch while QKV_MULTI is on, so exercise the
             * quantiser reuse path with QKV_MULTI=0 and compare DEDUP_Q on against off. */
            SpeedEnv env;
            env.set("RADIANCE_DS41_QKV_MULTI", "0");
            StepRun on(0, 4, 256, true);
            REQUIRE_EQ(on.rc, RAD_OK);
            CHECK(steps_ok(on.steps));
            env.set(o.env, o.val);
            StepRun off(0, 4, 256, true);
            REQUIRE_EQ(off.rc, RAD_OK);
            CHECK(steps_ok(off.steps));
            CHECK(on.hash() != off.hash());
        }
    }
    /* All old values at once (the settings before this change) and strict numeric parsing. */
    {
        SpeedEnv env;
        for (const Off& o : offs) env.set(o.env, o.val);
        env.set("RADIANCE_DS41_CHAIN", "0");
        const SpeedDecl r = declare_speed(0, 4);
        REQUIRE_EQ(r.rc, RAD_OK);
        CHECK(!r.ar_pcn4);
        CHECK(!r.dedup_q);
        CHECK(!r.qkv_multi);
        CHECK(!r.fuse_conn);
        CHECK(!r.gather_ahead);
        CHECK_EQ(r.trim, 0);
        CHECK_EQ(r.dsp_cand, 16);
        CHECK_EQ(r.dsp_dcand, 16);
        CHECK(std::fabs(r.couple_qtemp - 0.6) < 1e-12);
        CHECK(std::fabs(r.op_qtemp - 0.6) < 1e-12);
        CHECK(note_has(r, "chain off"));
        CHECK(note_has(r, "step_trim 0"));
        CHECK(note_has(r, "ar_pcn4 off"));
        CHECK(note_has(r, "dedup_q off"));
        CHECK(note_has(r, "qkv_multi off"));
        CHECK(note_has(r, "couple_qtemp 0.6"));
        CHECK(note_has(r, "dspark_cand 16"));
        CHECK(note_has(r, "fuse_conn off"));
        CHECK(note_has(r, "gather_ahead off"));
    }
    {
        SpeedEnv env;
        env.set("RADIANCE_DS41_STEP_TRIM", "9");
        const SpeedDecl r = declare_speed(0, 4);
        REQUIRE_EQ(r.rc, RAD_OK);
        CHECK_EQ(r.trim, 1);
    }
}

namespace {
struct RouteRun {
    RadBuilder b;
    rad::arch::GlmRouter router;
    RadBatch batch{};
    RadCtx ctx;
    int rc;
    RouteRun(int rank, int rows, bool opt = true, int world = 6, bool exact = true) {
        using namespace rad::arch;
        Names nm("");
        Geom g{};
        g.world = world;
        g.rank = rank;
        g.wire_exact = exact;
        g.n_embd = 5120;
        g.max_tok = rows;
        GlmRouter::Config cfg{};
        cfg.prefill_rows = opt;
        cfg.score = "sqrtsoftplus";
        cfg.experts = 384;
        cfg.top_k = 6;
        cfg.rows = rows;
        GlmRouter::Wire w{};
        w.input = decl_b(&b, "input", RAD_BF16, { rows, 5120 });
        w.logits = decl_b(&b, "logits", RAD_F32, { rows, 384 });
        w.ids = decl_b(&b, "ids", RAD_I32, { rows, 6 });
        w.weights = decl_b(&b, "weights", RAD_F32, { rows, 6 });
        rc = router.declare(&b, nm, g, 3, "router", cfg, w,
                            { "blk.3.ffn_gate_inp.weight", "blk.3.exp_probs_b.bias" });
        batch.phase = RAD_PHASE_PREFILL;
        batch.n_seq = 1;
        batch.n_tok = rows;
        ctx.b = &b;
        ctx.batch = &batch;
        ctx.world = world;
        ctx.rank = rank;
    }
};
} // namespace

TEST(ds41_tp6_router_declares_the_same_gathers_in_all_bands) {
    /* Worlds 2, 3, 4, 6 and 8 all split 384 expert columns evenly, so all of them get the row
     * split; five does not (384 % 5), and that one is the negative below. */
    for (const int world : { 2, 3, 4, 6, 8 })
    for (int rows : { 1, 64, 256, 1024, 4096, 8192, 16384 }) {
        RouteRun run(world - 1, rows, true, world);
        REQUIRE_EQ(run.rc, RAD_OK);
        const auto& r = run.router;
        REQUIRE(r.gather_ids && r.gather_weights);
        CHECK_EQ(count_op(run.b, "all_gather"), 3);
        /* One block of `pitch` rows a rank, each row top_k words; pitch is the rank's share
         * rounded up to a whole 8-row run, so the blocks cover every row. */
        const int pitch = std::min(rows, ((std::min(rows, 8192) + 8 * world - 1) / (8 * world)) * 8);
        const int padded = pitch * world;
        CHECK_EQ(run.b.bufs[r.row_ids - 1].d.shape[0], padded);
        CHECK_EQ(run.b.bufs[r.row_ids - 1].d.shape[1], 6);
        CHECK_EQ(run.b.bufs[r.row_weights - 1].d.shape[0], padded);
        CHECK_EQ(run.b.bufs[r.row_weights - 1].d.shape[1], 6);
        CHECK_EQ(run.b.bufs[r.row_ids - 1].d.dtype, RAD_I32);
        CHECK_EQ(run.b.bufs[r.row_weights - 1].d.dtype, RAD_F32);
        for (const auto op : { r.gather_ids, r.gather_weights }) {
            const auto* p = param(run.b.op_of(op), "numel");
            REQUIRE(p);
            CHECK_EQ(p->ihi, pitch * 6);
            const auto* wp = param(run.b.op_of(op), "world_size");
            REQUIRE(wp);
            CHECK_EQ(wp->ival, (int64_t)world);
        }
    }
    CHECK(!RouteRun(0, 8192, false).router.gather_ids);
    CHECK(!RouteRun(0, 8192, true, 1).router.gather_ids);      /* nothing to join with */
    CHECK(!RouteRun(0, 8192, true, 5).router.gather_ids);      /* 384 columns do not split over 5 */
    CHECK(!RouteRun(0, 8192, true, 6, false).router.gather_ids);
}

TEST(ds41_tp6_router_joins_only_selected_rows_in_rank_order) {
    using rad::arch::GlmRouter;
    for (const int world : { 4, 6 })
        for (int n = 1024; n <= 8192; ++n) {
            const auto pitch = GlmRouter::row_pitch(n, world);
            REQUIRE(pitch % 8 == 0 && pitch * world >= n && n - (world - 1) * pitch >= 64);
        }
    for (const int world : { 4, 6 })
    for (int n : { 1024, 1025, 1041, 1201, 2632, 3915, 7528, 7639, 8160, 8192 }) {
        const auto pitch = GlmRouter::row_pitch(n, world);
        int64_t next = 0;
        for (int rank = 0; rank < world; ++rank) {
            RouteRun run(rank, 8192, true, world);
            REQUIRE_EQ(run.rc, RAD_OK);
            run.batch.n_tok = n;
            const auto& r = run.router;
            r.step(&run.ctx, 0, n);
            const auto& issued = run.ctx.issues;
            const int64_t count = std::min(pitch, n - next);
            REQUIRE_EQ(issued.size(), count < pitch ? 8u : 6u);
            CHECK_EQ(issued[0].op, r.op_project);
            CHECK_EQ(issued[0].opd[0].offset, next * 5120);
            CHECK_EQ(issued[0].opd[0].rows, count);
            CHECK_EQ(issued[0].opd[1].handle, r.projection);
            CHECK_EQ(issued[0].opd[1].offset, 0);
            if (count < pitch) {
                CHECK_EQ(issued[1].op, r.zero_ids);
                CHECK_EQ(issued[2].op, r.zero_weights);
                CHECK_EQ(issued[1].n, pitch);
                CHECK_EQ(issued[2].n, pitch);
            }
            const auto i = issued.size() - 5;
            CHECK_EQ(issued[i].op, r.op_select);
            CHECK_EQ(issued[i].n, count);
            CHECK_EQ(issued[i + 1].op, r.gather_ids);
            CHECK_EQ(issued[i + 2].op, r.gather_weights);
            CHECK_EQ(issued[i + 3].op, r.copy_ids);
            CHECK_EQ(issued[i + 4].op, r.copy_weights);
            for (int j : { 1, 2 }) {
                /* Every rank contributes pitch rows of top_k words and reads back the whole
                 * world * pitch joined buffer, then copies the n rows it is a stand-in for. */
                CHECK_EQ(issued[i + j].n, pitch * 6);
                CHECK_EQ(issued[i + j].opd[1].rows, pitch * world);
                CHECK_EQ(issued[i + j + 2].n, n);
                CHECK_EQ(issued[i + j + 2].opd[0].rows, n);
                CHECK_EQ(issued[i + j + 2].opd[1].handle, issued[i + j].opd[0].handle);
            }
            next += count;
        }
        CHECK_EQ(next, n);
    }
}

TEST(ds41_tp6_router_falls_back_to_stock_on_other_steps) {
    RouteRun run(2, 16384);
    REQUIRE_EQ(run.rc, RAD_OK);
    const auto& r = run.router;
    auto stock = [&](RadBatch batch, int offset = 0) {
        RadCtx ctx;
        ctx.batch = &batch;
        r.step(&ctx, offset, batch.n_tok, offset);
        return ctx.issues.size() == 3 && ctx.issues[0].op == r.split.op_part &&
               ctx.issues[1].op == r.split.op_gather && ctx.issues[2].op == r.op_select;
    };
    CHECK(stock(run.batch));
    run.batch.n_tok = 1023;
    CHECK(stock(run.batch));
    run.batch.n_tok = 4096;
    CHECK(stock(run.batch, 1));
    auto b = run.batch;
    b.n_seq = 2;
    CHECK(stock(b));
    b = run.batch;
    b.draft_pass = 1;
    CHECK(stock(b));
    b = run.batch;
    b.phase = RAD_PHASE_MIXED;
    CHECK(stock(b));
    b = run.batch;
    b.n_mm_rows = 1;
    CHECK(stock(b));
    run.batch.n_tok = 6;
    run.batch.phase = RAD_PHASE_DECODE;
    r.step(&run.ctx, 0, 6);
    REQUIRE_EQ(run.ctx.issues.size(), 2u);
    CHECK_EQ(run.ctx.issues[0].op, r.op_project);
    CHECK_EQ(run.ctx.issues[1].op, r.op_select);
}

/* A decode step issues the fused window-key op (kv_f: the window key's norm, rope and round trip)
 * right behind the query's second projection (q_b) on every attention layer, so it runs under
 * that GEMV. Beside the query norm it was ordered ahead of q_b, which waits for every dispatch in
 * flight, and held it up. Checked on every rank of one and of three. */
TEST(ds41_fused_window_key_op_is_issued_right_behind_q_b_so_it_runs_under_that_gemv) {
    for (int world : { 1, 3 }) {
        int seen = 0;
        for (int rank = 0; rank < world; ++rank) {
            StepRun s(rank, world);
            REQUIRE_EQ(s.rc, RAD_OK);
            const auto& is = s.steps[0]->issues;
            for (const auto& L : deepseek41::models[rank]->layers) {
                if (!L.kv_f) continue;
                for (size_t i = 0; i < is.size(); ++i) {
                    if (is[i].op != L.kv_f) continue;
                    REQUIRE(i > 0);
                    CHECK_EQ(is[i - 1].op, L.q_b);
                    ++seen;
                }
            }
        }
        CHECK(seen > 0);
    }
}

/* Multi-rate IQR-V4 trellis experts (u2/u3/u4 scrambled out of order) with GlmRouter (including
 * image-span correction_vl), i8a8h dense/shared/Engram projections (K > D), and native MXFP4
 * DSpark drafter experts (a_group 32, ue8m0 activation quantiser) declare, pass shape_probe, and
 * step cleanly at TP1 and TP4. */
TEST(ds41_multirate_iqr_v4_tp4_and_mxfp4_dspark_declare_and_step_cleanly) {
    auto enc_trellis = [](uint32_t cdt, int64_t rows) {
        RadEncoding e{};
        rad_enc_clear(&e);
        rad_enc_copy_str(e.scheme, "trellis");
        rad_enc_add_plane(&e, "codes", cdt, 1, 1);
        rad_enc_add_plane(&e, "scale", RAD_F32, 1, 0);
        const int t = rad_enc_add_table(&e, "trellis", RAD_I8, 1 << (cdt == RAD_U2 ? 15 : 16), 1);
        e.plane[t].block[0] = rows;
        rad_enc_add_table(&e, "trellis.mad", RAD_U32, 2, 1);
        rad_enc_add_plane(&e, "scale.col", RAD_F32, 0, 128);
        rad_enc_copy_str(e.transform, "fwht128");
        return e;
    };
    RadEncoding i8h = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    rad_enc_copy_str(i8h.transform, "fwht128");
    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);

    /* 16 trunk experts (4 u4, 4 u3, 8 u2 interleaved so stock order is non-contiguous) and 8
     * MXFP4 DSpark experts across 4 ranks, 4 output groups, 4 heads, 512-wide Engram > 256 D. */
    Ds41Meta dm(2, false, true, 3);
    auto set_kv = [&](const char* key, const char* val) {
        for (size_t i = 0; i < dm.k.size(); ++i)
            if (dm.k[i] == key) { dm.v[i] = val; dm.vp[i] = dm.v[i].c_str(); return; }
        dm.k.push_back(key);
        dm.v.push_back(val);
        dm.kp.clear(); dm.vp.clear();
        for (size_t i = 0; i < dm.k.size(); ++i) {
            dm.kp.push_back(dm.k[i].c_str());
            dm.vp.push_back(dm.v[i].c_str());
        }
        dm.meta.n_kv = (int)dm.kp.size();
        dm.meta.kv_key = dm.kp.data();
        dm.meta.kv_val = dm.vp.data();
    };
    set_kv("deepseek41.attention.output_group_count", "4");
    set_kv("deepseek41.attention.q_lora_rank", "128");
    set_kv("deepseek41.attention.output_lora_rank", "128");
    set_kv("deepseek41.expert_count", "16");
    set_kv("deepseek41.expert_feed_forward_length", "256");
    set_kv("deepseek41.dspark.expert_count", "8");
    set_kv("deepseek41.dspark.expert_used_count", "2");
    set_kv("deepseek41.ple.layers", "1");
    set_kv("deepseek41.ple.ngram_size", "3");
    set_kv("deepseek41.ple.heads_per_ngram", "2");
    set_kv("deepseek41.embedding_length_per_layer_input", "128");
    set_kv("deepseek41.engram.pad_token_id", "2");
    set_kv("engram_num_embeddings", "4096");
    set_kv("vision_config.hidden_size", "256");
    set_kv("vision_config.num_attention_heads", "4");
    set_kv("vision_config.intermediate_size", "512");
    set_kv("vision_config.num_hidden_layers", "1");
    set_kv("vision_config.patch_size", "14");
    set_kv("vision_config.downsample_ratio", "3");
    set_kv("vision_config.rope_theta", "10000");
    dm.meta.n_expert = 16;

    auto setup_builder = [&](RadBuilder& b) {
        b.kv_block = 2;
        /* First match in b.encs wins (arch_fakes.h: substring match in order). */
        b.encs.clear();
        b.encs.push_back({ "blk.3.ffn_gate_up_exps", mx });
        b.encs.push_back({ "blk.3.ffn_down_exps", mx });
        /* Layer 1: interleaved u2/u3/u4 experts (4 u4, 4 u3, 8 u2). */
        for (int e = 0; e < 16; ++e) {
            const uint32_t gu_dt = (e % 2 == 0) ? RAD_U2 : RAD_U3;
            const uint32_t dn_dt = (e % 4 == 1) ? RAD_U4 : gu_dt;
            b.encs.push_back({ "blk.1.ffn_gate_up_exps." + std::to_string(e) + ".weight",
                               enc_trellis(gu_dt, 256) });
            b.encs.push_back({ "blk.1.ffn_down_exps." + std::to_string(e) + ".weight",
                               enc_trellis(dn_dt, 256) });
        }
        b.encs.push_back({ "ffn_gate_up_exps", enc_trellis(RAD_U2, 256) });
        b.encs.push_back({ "ffn_down_exps", enc_trellis(RAD_U2, 256) });
        b.encs.push_back({ "ffn_gate_up_shexp", i8h });
        b.encs.push_back({ "ffn_down_shexp", i8h });
        b.encs.push_back({ "engram_kv.weight", i8h });
        b.encs.push_back({ "attn_q_a.weight", i8h });
        b.encs.push_back({ "attn_q_b.weight", i8h });
        b.encs.push_back({ "attn_kv.weight", i8h });
        b.encs.push_back({ "attn_compressor_kv.weight", i8h });
        b.encs.push_back({ "indexer.attn_q_b.weight", i8h });
        b.encs.push_back({ "attn_output_a.", i8h });
        b.encs.push_back({ "attn_output_b.weight", i8h });
        b.encs.push_back({ "dspark.fc.weight", i8h });
        std::vector<float> prof(16);
        for (int e = 0; e < 16; ++e) prof[(size_t)e] = (float)(e + 1);
        b.expert_profile[1] = prof;
    };

    for (int world : { 1, 2, 4 }) {
        std::vector<int32_t> rank0_order;
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            setup_builder(b);
            RadBuildCtx c = ds41_ctx(RAD_F8E4M3, rank, world);
            c.max_spec = 3;
            c.max_enc_patches = 36;
            c.draft_coupling = 1;
            setenv("RADIANCE_DS41_AR_PCN4", "1", 1);
            setenv("RADIANCE_DS41_DEDUP_Q", "1", 1);
            setenv("RADIANCE_DS41_QKV_MULTI", "1", 1);
            REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);

            const auto& m = *deepseek41::models[rank];
            /* Layer 1 has 3 distinct cohorts (u2/u2, u3/u4, u3/u3): at world <= 2 every rank gets
             * all 3 cohorts (even lengths); at world == 4 the 4 u4 and 4 u3 split as pairs across
             * 2 ranks each while u2 spans the rest, so every rank has >= 1 even cohort. */
            const auto& coh = m.layers[1].moe.cohorts;
            CHECK(coh.size() >= (world <= 2 ? (size_t)3 : (size_t)1));
            int64_t sum_len = 0;
            for (const auto& co : coh) {
                CHECK_EQ(co.len % 2, (int64_t)0);
                sum_len += co.len;
            }
            CHECK_EQ(sum_len, (int64_t)(16 / world));

            /* GlmRouter reorders projection, correction, and correction_vl identically across ranks. */
            const RecWeight* rw_ = nullptr;
            const RecWeight* rc_ = nullptr;
            const RecWeight* rv_ = nullptr;
            for (const auto& w : b.weights) {
                if (w.name == "blk.1.glm_router.weight") rw_ = &w;
                if (w.name == "blk.1.glm_router.correction") rc_ = &w;
                if (w.name == "blk.1.glm_router.correction_vl") rv_ = &w;
            }
            REQUIRE(rw_ != nullptr);
            REQUIRE(rc_ != nullptr);
            REQUIRE(rv_ != nullptr);
            CHECK_EQ(rw_->row_order.size(), (size_t)16);
            CHECK(rw_->row_order == rc_->row_order);
            CHECK(rw_->row_order == rv_->row_order);
            if (rank == 0) rank0_order = rw_->row_order;
            else CHECK(rw_->row_order == rank0_order);

            /* DSpark stage blk.3 uses native MXFP4 (mxfp4a8 at a_group 32). */
            REQUIRE_EQ(m.dsp.st.size(), (size_t)1);
            REQUIRE_EQ(m.dsp.st[0].moe.cohorts.size(), (size_t)1);
            const RecOp* mgu = b.op_of(m.dsp.st[0].moe.cohorts[0].op[0]);
            const RecOp* mdn = b.op_of(m.dsp.st[0].moe.cohorts[0].op[1]);
            REQUIRE(mgu != nullptr);
            REQUIRE(mdn != nullptr);
            CHECK_EQ(pstr(mgu, "dtype"), std::string("mxfp4a8"));
            CHECK_EQ(pint(mgu, "a_group"), (int64_t)32);
            CHECK_EQ(pstr(mdn, "dtype"), std::string("mxfp4a8"));
            CHECK_EQ(pint(mdn, "a_group"), (int64_t)32);

            /* Sizing declare (shape_probe) matches the full graph op-for-op. */
            RadBuilder small;
            setup_builder(small);
            RadBuildCtx sc = c;
            sc.max_tok = 8;
            sc.shape_probe = 1;
            REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &sc), RAD_OK);
            unsetenv("RADIANCE_DS41_AR_PCN4");
            unsetenv("RADIANCE_DS41_DEDUP_Q");
            unsetenv("RADIANCE_DS41_QKV_MULTI");
            CHECK_EQ(ops_differing(b, small, 8), 0);

            /* Trunk decode + prefill + DSpark context + DSpark query step cleanly. */
            auto dec = kit(b, { 4 }, {}, 0);
            auto pre = kit(b, {}, { 12 }, 0);
            auto dctx = context_pass(b, *dec);
            auto dqry = query_pass(b, 1, 3, 3);
            const auto steps = run_passes(
                b, deepseek41::step, { dec.get(), pre.get(), dctx.get(), dqry.get() }, rank, world);
            CHECK(steps_ok(steps));
            for (const std::string& lf : lint_step(b, view(steps))) {
                CHECK(lf.find("gemm_nt_q") == std::string::npos);
                CHECK(lf.find("had_quant_act_i8g") == std::string::npos);
            }
            int n_gemm_q = 0, n_qkv_multi = 0, n_couple = 0, n_ar_pcn = 0;
            for (const auto& st : steps) {
                for (const auto& is : st->issues) {
                    const RecOp* ro = b.op_of(is.op);
                    if (ro && ro->op == "gemm_nt_q") {
                        CHECK_EQ((int)is.opd.size(), 7);
                        /* libr4d's gemm_nt_q writes C[r*N + c] with no output pitch, so y (operand 4)
                         * must span every column of its destination buffer even when m.gr > 1. */
                        CHECK_EQ(is.opd[4].cols, (int64_t)0);
                        ++n_gemm_q;
                    } else if (ro && ro->op == "gemm_nt_q_multi") {
                        CHECK_EQ((int)is.opd.size(), 21);
                        ++n_qkv_multi;
                    } else if (ro && ro->op == "dflash_couple_propose") {
                        CHECK_EQ((int)is.opd.size(), 10);
                        ++n_couple;
                    } else if (ro && (ro->op == "ar_mhc_post_collapse_rmsnorm" ||
                                      ro->op == "ar_mhc_post_collapse_rmsnorm_had_quant_i8g")) {
                        ++n_ar_pcn;
                    }
                }
            }
            CHECK(n_gemm_q > 0);
            CHECK(n_qkv_multi >= 4);
            CHECK_EQ(n_couple, 1);
            if (world == 4) CHECK(n_ar_pcn >= 5);
        }
    }
}

/* The HF vision checkpoint stores vision.patch_embed.proj.weight at 3*14*14 = 588 columns, while
 * gemm_nt_bias requires 8-aligned K = 592. v.patch.weight must declare a RAD_MAP_PAD name map along
 * dim 1 to patch_dim so rad-convert zero-pads the 4 tail columns automatically. */
TEST(ds41_vision_patch_weight_declares_column_pad_to_multiple_of_eight) {
    Ds41Meta dm(2);
    const std::pair<const char*, const char*> vkv[] = {
        { "vision_config.hidden_size", "1024" },
        { "vision_config.num_attention_heads", "16" },
        { "vision_config.intermediate_size", "2816" },
        { "vision_config.num_hidden_layers", "2" },
        { "vision_config.patch_size", "14" },
        { "vision_config.downsample_ratio", "3" },
        { "vision_config.rope_theta", "10000" },
    };
    for (const auto& e : vkv) { dm.k.push_back(e.first); dm.v.push_back(e.second); }
    dm.kp.clear();
    dm.vp.clear();
    for (size_t i = 0; i < dm.k.size(); ++i) {
        dm.kp.push_back(dm.k[i].c_str());
        dm.vp.push_back(dm.v[i].c_str());
    }
    dm.meta.n_kv = (int)dm.kp.size();
    dm.meta.kv_key = dm.kp.data();
    dm.meta.kv_val = dm.vp.data();

    RadBuilder b;
    b.kv_block = 2;
    ds41_encs(b);
    RadBuildCtx build = ds41_ctx(RAD_BF16, 0, 1);
    build.max_enc_patches = 81;
    int rc = RAD_OK;
    const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
    if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
    REQUIRE_EQ(rc, RAD_OK);

    const RecMap* patch_map = nullptr;
    for (const auto& mp : b.maps) {
        if (mp.declared == "v.patch.weight") patch_map = &mp;
    }
    REQUIRE(patch_map != nullptr);
    CHECK_EQ(patch_map->mode, (int)RAD_MAP_PAD);
    /* pearce: the .rad's already-padded name first, the HF name second (map_pad_alt). */
    REQUIRE_EQ(patch_map->src.size(), (size_t)2);
    CHECK_EQ(patch_map->src[0], std::string("engram.vision_patch_embed_padded"));
    CHECK_EQ(patch_map->src[1], std::string("vision.patch_embed.proj.weight"));
    CHECK_EQ(patch_map->concat_dim, 1);
    CHECK_EQ(patch_map->src_rows[0], (int64_t)592);

    const RecWeight* patch_w = nullptr;
    for (const auto& w : b.weights) {
        if (w.name == "v.patch.weight") patch_w = &w;
    }
    REQUIRE(patch_w != nullptr);
    CHECK_EQ(patch_w->d.rank, (uint32_t)2);
    CHECK_EQ(patch_w->d.shape[0], (int64_t)1024);
    CHECK_EQ(patch_w->d.shape[1], (int64_t)592);
}

/* ==================================================================== the CED prefill skip */

/* A prompt chunk shaped as ced_skip_after_layer reads one: one sequence, no logits, no checkpoint. */
namespace {
RadBatch prefill_chunk(int64_t n_tok, int64_t n_ahead) {
    RadBatch b{};
    b.phase = RAD_PHASE_PREFILL;
    b.n_seq = 1;
    b.n_tok = n_tok;
    b.n_ahead = n_ahead;
    /* No snapshot lies before the prompt's end (RadBatch::ckpt_next), so the lookahead test alone
     * decides: the shape of a chunk in the prompt's last stretch. */
    b.ckpt_next = -1;
    return b;
}
}  // namespace

/* RADIANCE_DS41_CED_SKIP is open by default -- unset, or anything but "0", skips -- and closed only
 * for the exact value "0"; RADIANCE_DS41_CED_REPLAY stays the narrow window (128) margin. A chunk is
 * skipped only with the full (n_layer - max_kv_src - 1) * window lookahead behind it, no output row,
 * one sequence, more than 16 tokens, and no checkpoint written. */
TEST(ds41_ced_skip_is_on_by_default_and_gated_by_lookahead_and_checkpoints) {
    Ds41Meta dm(2, false, false, 4);
    RadBuilder b;
    b.kv_block = 2;
    ds41_encs(b);
    RadBuildCtx build = ds41_ctx(RAD_BF16, 0, 1);
    build.max_tok = 4096;
    REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &build), RAD_OK);
    const deepseek41::Model* m = deepseek41::models[0].get();
    REQUIRE(m != nullptr);
    /* Four layers, the kv and index source at layer 1: the cut is after layer 1, and the lookahead
     * it needs is (4 - 1) * 128 = 384 tokens. */
    CHECK_EQ(deepseek41::ced_skip_layer(m->c), 1);
    CHECK_EQ(deepseek41::ced_skip_margin(m->c, 1), 384);

    unsetenv("RADIANCE_DS41_CED_SKIP");
    unsetenv("RADIANCE_DS41_CED_REPLAY");
    RadBatch chunk = prefill_chunk(32, 384);
    CHECK(deepseek41::ced_skip_enabled());
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, &chunk), 1);   /* unset: on */

    setenv("RADIANCE_DS41_CED_SKIP", "1", 1);
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, &chunk), 1);

    setenv("RADIANCE_DS41_CED_SKIP", "0", 1);
    CHECK(!deepseek41::ced_skip_enabled());
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, &chunk), -1);  /* "0": off */

    setenv("RADIANCE_DS41_CED_SKIP", "off", 1);                     /* only "0" turns it off */
    CHECK(deepseek41::ced_skip_enabled());

    unsetenv("RADIANCE_DS41_CED_SKIP");
    /* One token under the margin, and the chunk stays a full pass. */
    RadBatch short_ahead = prefill_chunk(32, 383);
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, &short_ahead), -1);
    /* A chunk that writes a checkpoint, or holds one inside it, runs every layer. */
    RadBatch ckpt = prefill_chunk(32, 384);
    ckpt.n_checkpoints = 1;
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, &ckpt), -1);
    RadBatch cut = prefill_chunk(32, 384);
    cut.ckpt_cut = 8;
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, &cut), -1);
    /* Rows of logits, a second sequence, a short chunk and a decode step never skip. */
    RadBatch out = prefill_chunk(32, 384);
    out.n_out = 1;
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, &out), -1);
    RadBatch two = prefill_chunk(32, 384);
    two.n_seq = 2;
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, &two), -1);
    RadBatch tiny = prefill_chunk(16, 384);
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, &tiny), -1);
    RadBatch dec = prefill_chunk(32, 384);
    dec.phase = RAD_PHASE_DECODE;
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, &dec), -1);
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, nullptr), -1);

    /* RadBatch::ckpt_next: a snapshot within the margin past the chunk's end needs the chunks
     * under it to have run every layer, so the skip stands down there; 0 is "cannot say", which
     * is a refusal too, and -1 (no snapshot before the prompt ends) leaves n_ahead to decide. */
    RadBatch at_ckpt = prefill_chunk(32, 384);
    at_ckpt.ckpt_next = 0;
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, &at_ckpt), -1);
    RadBatch near_ckpt = prefill_chunk(32, 384);
    near_ckpt.ckpt_next = 383;   /* one under the margin */
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, &near_ckpt), -1);
    RadBatch clear_ckpt = prefill_chunk(32, 384);
    clear_ckpt.ckpt_next = 384;
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, &clear_ckpt), 1);

    /* RADIANCE_DS41_CED_REPLAY=1 keeps the released model's narrow margin: one window. */
    setenv("RADIANCE_DS41_CED_REPLAY", "1", 1);
    CHECK_EQ(deepseek41::ced_skip_margin(m->c, 1), 128);
    RadBatch window_wide = prefill_chunk(32, 128);
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, &window_wide), 1);
    unsetenv("RADIANCE_DS41_CED_REPLAY");
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, &window_wide), -1);
}

/* ==================================================================== the head's stored encoding */
namespace {

RadEncoding ds41_head_iq8r() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_add_plane(&e, "codes", RAD_I8, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_U8, 1, 256);
    rad_enc_add_plane(&e, "scale.1", RAD_BF16, 1, 0);
    rad_enc_copy_str(e.transform, "fwht128");
    return e;
}

/* One launch of an IQ8R head's op as the step issued it: `n` rows, and the offset and row count of the
 * operands that carry the rows (the activation in, the bf16 out, or the f32 logits out). */
struct HeadLaunch {
    std::string op;
    int64_t n = 0;
    long long off_in = 0, off_out = 0;
    int64_t rows_in = 0, rows_out = 0;
};

struct HeadDecl {
    int rc = RAD_OK;
    RadBuilder b;
    uint64_t graph = 0;
    int logits_gemm = 0, head_q = 0, head_quant = 0, head_cast = 0, issued_head_q = 0;
    int issued_quant = 0, issued_cast = 0, issued_logits_gemm = 0;
    bool head_bufs = false;
    long long max_head_m = 0;               /* the widest M any IQ8R head op declares */
    int head_ops = 0, head_ops_over_cap = 0;   /* IQ8R head ops declared, and those declaring M past 64 */
    std::vector<HeadLaunch> trunk, drafter;   /* the head launches of the trunk step / the drafter's query pass */
};

long long pint(const RecOp& o, const char* key) {
    for (const RecParam& p : o.p)
        if (p.key == key) return p.ival;
    return -1;
}
long long pmax(const RecOp& o, const char* key) {
    for (const RecParam& p : o.p)
        if (p.key == key) return p.kind == RAD_P_RANGE ? p.ihi : p.ival;
    return -1;
}

bool is_head_op(const RecOp& o) {
    return (o.op == "gemm_nt_q" && pint(o, "group") == 256 && pint(o, "N") == 1200) ||
           (o.op == "had_quant_act_i8g" && pint(o, "group") == 256) ||
           (o.op == "cast" && pint(o, "n") == 1200);
}

/* The head launches in a step's issue list: the in/out operands are the activation in and the output
 * written, by op (quantiser: opd 0 -> opd 1; gemm: opd 0 -> opd 4; cast: opd 0 -> opd 1). */
std::vector<HeadLaunch> head_launches(const RadBuilder& b, const RadCtx& step) {
    std::vector<HeadLaunch> out;
    for (const auto& is : step.issues) {
        const RecOp* ro = b.op_of(is.op);
        if (!ro || !is_head_op(*ro)) continue;
        HeadLaunch h;
        h.op = ro->op;
        h.n = is.n;
        const size_t o = ro->op == "gemm_nt_q" ? 4 : 1;
        if (is.opd.size() <= o) continue;
        h.off_in = is.opd[0].offset;
        h.rows_in = is.opd[0].rows;
        h.off_out = is.opd[o].offset;
        h.rows_out = is.opd[o].rows;
        out.push_back(h);
    }
    return out;
}

/* A declare with the drafter on (so the trunk's and the drafter's heads both declare) and `head`
 * as output.weight's stored encoding (none: the bf16 table), then one decode step of `seqs`
 * sequences each of one row (`dq_len` 1) or a verify of block + 1. `block` is the drafter's block and
 * max_spec (published16: 5, 16 seqs, so 96 trunk and 80 drafter logit rows). `drafter_pass` also runs
 * the drafter's context and query passes (every sequence one block, all `block` rows sampled). */
std::unique_ptr<HeadDecl> declare_head(const RadEncoding* head, int seqs = 2, int block = 3,
                                       int max_tok = 64, int dq_len = 1, bool drafter_pass = false) {
    auto r = std::make_unique<HeadDecl>();
    Ds41Meta dm(2, false, true, 3, false, 1, block);
    MetaKV mk(dm.meta);
    RadBuilder& b = r->b;
    b.kv_block = 2;
    ds41_encs(b);
    if (head) b.encs.push_back({ "output.weight", *head });
    RadBuildCtx c = ds41_ctx(RAD_BF16, 0, 1);
    c.max_tok = max_tok;
    c.max_seqs = seqs;
    c.max_spec = block;
    c.draft_coupling = 1;
    const std::string err = stderr_of([&] { r->rc = deepseek41::declare(&b, mk.meta(), &c); });
    if (r->rc != RAD_OK) { std::fprintf(stderr, "%s", err.c_str()); return r; }
    r->graph = graph_hash(b);
    r->head_bufs = find_b(b, "head_q8") || find_b(b, "head_s8") || find_b(b, "head_bf16");
    for (const RecOp& o : b.ops) {
        if (o.op == "logits_gemm" || o.op == "logits_gemm_ggml") ++r->logits_gemm;
        if (o.op == "gemm_nt_q" && pint(o, "group") == 256 && pint(o, "N") == 1200) ++r->head_q;
        if (o.op == "had_quant_act_i8g" && pint(o, "group") == 256) ++r->head_quant;
        if (o.op == "cast" && pint(o, "n") == 1200) ++r->head_cast;
        if (is_head_op(o)) {
            r->max_head_m = std::max(r->max_head_m, pmax(o, "M"));
            ++r->head_ops;
            if (pmax(o, "M") > 64) ++r->head_ops_over_cap;
        }
    }
    auto dec = kit(b, std::vector<int>((size_t)seqs, dq_len), {});
    std::vector<std::unique_ptr<Kit>> extra;
    std::vector<const Kit*> passes = { dec.get() };
    if (drafter_pass) {
        extra.push_back(context_pass(b, *dec));
        extra.push_back(query_pass(b, seqs, block, block));
        for (auto& k : extra) passes.push_back(k.get());
    }
    const auto steps = run_passes(b, deepseek41::step, passes, 0, 1);
    for (const auto& is : steps[0]->issues) {
        const RecOp* ro = b.op_of(is.op);
        if (!ro) continue;
        if (ro->op == "gemm_nt_q" && pint(*ro, "group") == 256 && pint(*ro, "N") == 1200)
            ++r->issued_head_q;
        if (ro->op == "had_quant_act_i8g" && pint(*ro, "group") == 256) ++r->issued_quant;
        if (ro->op == "cast" && pint(*ro, "n") == 1200) ++r->issued_cast;
        if (ro->op == "logits_gemm" || ro->op == "logits_gemm_ggml") ++r->issued_logits_gemm;
    }
    r->trunk = head_launches(b, *steps[0]);
    if (drafter_pass) r->drafter = head_launches(b, *steps.back());
    return r;
}

}  // namespace

/* A head stored any way but IQ8R declares the ops it always did (logits_gemm in the trunk and the
 * drafter, nothing of the IQ8R head's buffers); an IQ8R head replaces both with the wide int8 pair,
 * gemm_nt_q at i8a8h and a cast to the f32 logits, as ernie55's head is read. */
TEST(ds41_iq8r_head_declares_the_i8a8h_gemm_and_other_heads_declare_as_before) {
    const auto plain = declare_head(nullptr);
    RadEncoding i8h = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    rad_enc_copy_str(i8h.transform, "fwht128");
    const auto i8 = declare_head(&i8h);
    const RadEncoding iq8r = ds41_head_iq8r();
    const auto q = declare_head(&iq8r);
    REQUIRE_EQ(plain->rc, RAD_OK);
    REQUIRE_EQ(i8->rc, RAD_OK);
    REQUIRE_EQ(q->rc, RAD_OK);

    /* bf16 and plain-int8-rotated heads: the same op names in the same order, no iq8r buffer. */
    CHECK(op_names(plain->b) == op_names(i8->b));
    CHECK_EQ(plain->logits_gemm, 2);
    CHECK_EQ(i8->logits_gemm, 2);
    for (const HeadDecl* h : { plain.get(), i8.get() }) {
        CHECK(!h->head_bufs);
        CHECK_EQ(h->head_q, 0);
        CHECK_EQ(h->head_quant, 0);
        CHECK_EQ(h->head_cast, 0);
        CHECK_EQ(h->issued_head_q, 0);
        CHECK_EQ(h->issued_quant, 0);
        CHECK_EQ(h->issued_cast, 0);
        CHECK_EQ(h->issued_logits_gemm, 1);   /* a decode step issues the trunk's head */
    }
    /* Golden hashes of the merged DeepSeek-V4.1 declaration: a bf16 or int8 head's graph is
     * byte-for-byte what it was before the IQ8R head path existed. */
    CHECK_EQ(plain->graph, (uint64_t)0x7408b017a559ef56ULL);
    CHECK_EQ(i8->graph, (uint64_t)0xfc2c2cdd9b5798aeULL);
    std::fprintf(stderr, "ds41 head graph hash: bf16 %016llx i8 %016llx iq8r %016llx\n",
                 (unsigned long long)plain->graph, (unsigned long long)i8->graph,
                 (unsigned long long)q->graph);

    /* IQ8R: the trunk's and the drafter's heads are both the quantiser, i8a8h GEMM and cast. */
    CHECK(q->head_bufs);
    CHECK_EQ(q->logits_gemm, 0);
    CHECK_EQ(q->head_q, 2);
    CHECK_EQ(q->head_quant, 2);
    CHECK_EQ(q->head_cast, 2);
    /* a decode step issues the trunk's head whole: quantiser, i8a8h gemm, cast, and no logits_gemm */
    CHECK_EQ(q->issued_head_q, 1);
    CHECK_EQ(q->issued_quant, 1);
    CHECK_EQ(q->issued_cast, 1);
    CHECK_EQ(q->issued_logits_gemm, 0);
    for (const RecOp& o : q->b.ops)
        if (o.op == "gemm_nt_q" && pint(o, "group") == 256 && pint(o, "N") == 1200) {
            CHECK_EQ(pstr(&o, "dtype"), std::string("i8a8h"));
            CHECK_EQ(pint(o, "K"), 256);
            CHECK_EQ((int)o.w.size(), 2);
        }
}

/* An IQ8R head's rows past 64 have no device kernel (libr4d serves group 256 at M <= 64, or any M at
 * N % 128 only, and the shard's N is 32,320 at TP4), so the head's quantiser, GEMM and cast are
 * declared at M <= 64 and a step of more rows issues them in slices of at most 64. published16 (16 seqs,
 * block 5) is 96 trunk logit rows and 80 drafter rows; a step of 64 or fewer issues each op once, on
 * rows [0, n), as before. What this test shows is the declared M and the operands each launch was
 * issued with; that each slice's kernel writes the rows where these operands say is a device fact no
 * host test reaches (the card plan's u1-smoke checks coherent output at published16). */
TEST(ds41_iq8r_head_declares_and_issues_at_most_64_rows_a_launch) {
    const RadEncoding iq8r = ds41_head_iq8r();
    constexpr long long D = 256, V = 1200, S = D / 256;   /* n_embd, this rank's vocab, scale groups a row */

    /* published16: 16 seqs x (5 + 1) = 96 trunk rows, 16 x 5 = 80 drafter rows. */
    const auto big = declare_head(&iq8r, 16, 5, 256, 6, true);
    REQUIRE_EQ(big->rc, RAD_OK);
    CHECK_EQ(big->head_quant, 2);
    CHECK_EQ(big->head_q, 2);
    CHECK_EQ(big->head_cast, 2);
    /* unsliced, the trunk's three ops declare M 1..96 and the drafter's three M 1..80, a band libr4d
     * has no row for; sliced, all six declare M 1..64 */
    CHECK_EQ(big->head_ops, 6);
    CHECK_EQ(big->head_ops_over_cap, 0);
    CHECK_EQ(big->max_head_m, 64LL);
    /* a trunk step of 96 rows: two launches of each op, 64 rows then 32, at the matching offsets */
    REQUIRE_EQ((int)big->trunk.size(), 6);
    for (int slice = 0; slice < 2; ++slice) {
        const long long first = slice * 64, n = slice == 0 ? 64 : 32;
        const HeadLaunch& qa = big->trunk[(size_t)slice * 3];
        const HeadLaunch& gm = big->trunk[(size_t)slice * 3 + 1];
        const HeadLaunch& ct = big->trunk[(size_t)slice * 3 + 2];
        CHECK_EQ(qa.op, std::string("had_quant_act_i8g"));
        CHECK_EQ(gm.op, std::string("gemm_nt_q"));
        CHECK_EQ(ct.op, std::string("cast"));
        CHECK_EQ(qa.n, n);
        CHECK_EQ(gm.n, n);
        CHECK_EQ(ct.n, n);
        CHECK_EQ(qa.off_in, first * D);       /* logit_input rows [first, first + n) */
        CHECK_EQ(qa.rows_in, n);
        CHECK_EQ(qa.off_out, first * D);      /* head_q8 */
        CHECK_EQ(gm.off_in, first * D);       /* head_q8 */
        CHECK_EQ(gm.off_out, first * V);      /* head_bf16 */
        CHECK_EQ(gm.rows_out, n);
        CHECK_EQ(ct.off_in, first * V);       /* head_bf16 */
        CHECK_EQ(ct.off_out, first * V);      /* logits */
        CHECK_EQ(ct.rows_out, n);
    }
    /* the drafter's query pass: 80 rows, 64 then 16 */
    REQUIRE_EQ((int)big->drafter.size(), 6);
    for (int slice = 0; slice < 2; ++slice) {
        const long long first = slice * 64, n = slice == 0 ? 64 : 16;
        for (int k = 0; k < 3; ++k) CHECK_EQ(big->drafter[(size_t)slice * 3 + (size_t)k].n, n);
        CHECK_EQ(big->drafter[(size_t)slice * 3 + 1].off_out, first * V);
        CHECK_EQ(big->drafter[(size_t)slice * 3 + 2].off_out, first * V);
    }

    /* 48 rows (8 seqs x 6; drafter 8 x 5 = 40), and exactly 64 (16 seqs x 4; drafter 48): no extra
     * launch, one of each on the whole buffers (offset 0, the rows the step has) as before. */
    for (int seqs : { 8, 16 }) {
        const int block = seqs == 8 ? 5 : 3;
        const auto h = declare_head(&iq8r, seqs, block, 256, block + 1, true);
        REQUIRE_EQ(h->rc, RAD_OK);
        const long long rows = (long long)seqs * (block + 1), drows = (long long)seqs * block;
        CHECK_EQ(h->head_ops, 6);
        CHECK_EQ(h->head_ops_over_cap, 0);
        CHECK_EQ(h->max_head_m, (long long)std::min<long long>(rows, 64));
        CHECK_EQ(h->issued_quant, 1);
        CHECK_EQ(h->issued_head_q, 1);
        CHECK_EQ(h->issued_cast, 1);
        REQUIRE_EQ((int)h->trunk.size(), 3);
        REQUIRE_EQ((int)h->drafter.size(), 3);
        for (int k = 0; k < 3; ++k) {
            CHECK_EQ(h->trunk[(size_t)k].n, rows);
            CHECK_EQ(h->trunk[(size_t)k].off_in, 0LL);
            CHECK_EQ(h->trunk[(size_t)k].off_out, 0LL);
            CHECK_EQ(h->drafter[(size_t)k].n, drows);
            CHECK_EQ(h->drafter[(size_t)k].off_in, 0LL);
            CHECK_EQ(h->drafter[(size_t)k].off_out, 0LL);
        }
        CHECK_EQ(h->trunk[0].rows_in, rows);
        CHECK_EQ(h->trunk[2].rows_out, rows);
    }
    (void)S;
}

/* ==================================================================== compact prefill */
TEST(ds41_ced_compact_range_and_margin_cover_every_need_position) {
    Ds41Meta dm(2, false, false, 4);
    RadBuilder b;
    b.kv_block = 2;
    ds41_encs(b);
    RadBuildCtx build = ds41_ctx(RAD_BF16, 0, 1);
    build.max_tok = 4096;
    REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &build), RAD_OK);
    const deepseek41::Model* m = deepseek41::models[0].get();
    REQUIRE(m != nullptr);
    CHECK_EQ(deepseek41::ced_skip_layer(m->c), 1);
    const int64_t M = deepseek41::ced_compact_margin(m->c, 1), w = m->c.window;
    CHECK_EQ(M, (int64_t)384);

    unsetenv("RADIANCE_DS41_CED_COMPACT");
    CHECK(deepseek41::ced_compact_enabled());
    RadBatch chunk = prefill_chunk(1024, 0);
    CHECK_EQ(deepseek41::ced_compact_range(m->c, &chunk).rn, M);
    setenv("RADIANCE_DS41_CED_COMPACT", "0", 1);
    CHECK(!deepseek41::ced_compact_enabled());
    CHECK_EQ(deepseek41::ced_compact_range(m->c, &chunk).rn, (int64_t)1024);
    setenv("RADIANCE_DS41_CED_COMPACT", "1", 1);
    CHECK(deepseek41::ced_compact_enabled());

    const auto win = [&](int64_t T, int64_t n_ahead, int64_t ckpt_next) {
        RadBatch x = prefill_chunk(T, n_ahead);
        x.ckpt_next = ckpt_next;
        return deepseek41::ced_compact_range(m->c, &x);
    };
    deepseek41::CedWindow v = win(1024, 0, -1);
    CHECK_EQ(v.r0, 1024 - M);
    CHECK_EQ(v.rn, M);
    CHECK_EQ(win(1024, M, -1).rn, (int64_t)0);
    v = win(1024, 1000, 0);
    CHECK_EQ(v.r0, 1024 - (M + w - 1));
    CHECK_EQ(v.rn, M + w - 1);
    unsetenv("RADIANCE_DS41_CED_COMPACT");

    deepseek41::Cfg c40{};
    c40.n_layer = 40;
    c40.window = 128;
    CHECK_EQ(deepseek41::ced_compact_margin(c40, 20), (int64_t)2560);
}

/* Regression test for the three bugs that broke partial ranges in pearce/ds41-compact-prefill:
 *   1. lower layers (<= ccut, running on all T rows) must receive batch->positions (+0), never
 *      cpositions (batch->positions + cw0, which shifted positions and read past positions[T-1]);
 *   2. L.i_cand / L.i_topk prow must likewise use batch->positions + r0 below the cut and
 *      batch->positions + cw0 + r0 above the cut;
 *   3. upper-layer index_topk reading m.keep written by a lower candidate layer must slice m.keep
 *      at row offset cw0 + r0, never 0 + r0. */
TEST(ds41_ced_compact_step_keeps_lower_positions_in_bounds_and_offsets_upper_keep) {
    Ds41Meta dm(2, false, false, 4);
    MetaKV mk(dm.meta);
    /* Layer 0 has ratio 0 (dense/window); layer 1 is the ratio-2 KV/index source (the cut) and
     * writes candidate blocks (cand=1), while layers 2..3 above the cut read layer 1's index
     * cache and slice m.keep! */
    mk.set("deepseek41.attention.indexer.source_layers", "1,2,3");
    mk.set("deepseek41.attention.indexer.candidate_source_layer", "1");
    mk.set("deepseek41.attention.indexer.candidate_block_size", "4");
    mk.set("deepseek41.attention.indexer.candidate_top_k_blocks", "8");

    RadBuilder b;
    b.kv_block = 2;
    ds41_encs(b);
    RadBuildCtx build = ds41_ctx(RAD_BF16, 0, 1);
    build.max_tok = 1024;
    REQUIRE_EQ(deepseek41::declare(&b, mk.meta(), &build), RAD_OK);
    const deepseek41::Model* m = deepseek41::models[0].get();
    REQUIRE(m != nullptr);
    CHECK_EQ(deepseek41::ced_skip_layer(m->c), 1);
    REQUIRE(m->keep != 0);

    unsetenv("RADIANCE_DS41_CED_SKIP");
    auto k = kit(b, {}, { 1024 }, 0);
    /* Surround positions[0..T) with T guard elements on each side inside the same allocation so
     * [pos_lo - T, pos_hi + T) catches shifted pointers without colliding with adjacent Kit vectors. */
    std::vector<int32_t> guarded_pos(3 * 1024, -1);
    std::copy(k->pos.begin(), k->pos.end(), guarded_pos.begin() + 1024);
    k->b.positions = guarded_pos.data() + 1024;
    k->b.ckpt_next = -1;

    setenv("RADIANCE_DS41_CED_COMPACT", "0", 1);
    const auto zero = run_passes(b, deepseek41::step, { k.get() }, 0, 1);
    REQUIRE_EQ(zero.size(), (size_t)1);
    REQUIRE(steps_ok(zero));

    setenv("RADIANCE_DS41_CED_COMPACT", "1", 1);
    const auto one = run_passes(b, deepseek41::step, { k.get() }, 0, 1);
    REQUIRE_EQ(one.size(), (size_t)1);
    REQUIRE(steps_ok(one));

    unsetenv("RADIANCE_DS41_CED_COMPACT");
    const auto w = deepseek41::ced_compact_range(m->c, &k->b);
    const int64_t T = 1024, N = w.rn, cw0 = w.r0;
    CHECK_EQ(cw0, (int64_t)640);
    CHECK_EQ(N, (int64_t)384);
    const auto on = run_passes(b, deepseek41::step, { k.get() }, 0, 1);
    REQUIRE_EQ(on.size(), (size_t)1);
    REQUIRE(steps_ok(on));
    CHECK(issue_hash(b, zero, { k.get() }) != issue_hash(b, on, { k.get() }));
    CHECK_EQ(issue_hash(b, one, { k.get() }), issue_hash(b, on, { k.get() }));

    const int32_t* pos_lo = k->b.positions;
    const int32_t* pos_hi = k->b.positions + T;
    int lower_pos = 0, upper_pos = 0, upper_keep = 0, lower_keep = 0;
    for (const auto& is : on[0]->issues) {
        const RecOp* ro = b.op_of(is.op);
        REQUIRE(ro != nullptr);
        for (const RadOperand& o : is.opd) {
            if (o.kind == RAD_OPK_RAW && o.raw != nullptr) {
                const auto* p = static_cast<const int32_t*>(o.raw);
                /* Any raw operand pointing near k->pos must stay strictly inside [pos_lo, pos_hi]. */
                if (p >= pos_lo - T && p < pos_hi + T) {
                    CHECK(p >= pos_lo);
                    CHECK(p + o.rows <= pos_hi);
                    if (is.n == T) {
                        CHECK_EQ(p, pos_lo);
                        ++lower_pos;
                    } else if (is.n == N && ro->op != "index_topk" &&
                               ro->op != "index_candidates" && ro->op != "index_score") {
                        CHECK_EQ(p, pos_lo + cw0);
                        ++upper_pos;
                    }
                }
            }
            if (ro->op == "index_topk" && o.kind == RAD_OPK_BUF && o.handle == m->keep) {
                if (o.offset >= cw0 * m->kwords) ++upper_keep;
                else ++lower_keep;
            }
        }
    }
    CHECK(lower_pos > 0);
    CHECK(upper_pos > 0);
    CHECK(upper_keep > 0);
    CHECK_EQ(lower_keep, 0);   /* only layers 2..3 (> cand=1, above cut=1) read m.keep */
}

/* Under --draft-suffix on --draft-suffix-max 16, max_spec widens to 16 while DSpark's trained
 * block stays 5: declare() accepts max_spec >= block, declares RadDrafterDecl at depth=5/block=5,
 * sizes trunk verify/context rings for 1 + 16 = 17 rows per sequence, and refuses max_spec < 5. */
TEST(ds41_dspark_declares_and_steps_inside_a_16_token_suffix_verify_window) {
    Ds41Meta dm(2, false, true, 3, false, 1, /*block=*/5);
    MetaKV mk(dm.meta);
    RadBuilder b;
    b.kv_block = 2;
    ds41_encs(b);
    b.encs.push_back({ "output.weight", ds41_head_iq8r() });
    RadBuildCtx c = ds41_ctx(RAD_BF16, 0, 1);
    c.max_tok = 256;
    c.max_seqs = 4;
    c.max_spec = 4;   /* below dspark.block_size=5: still refused */
    c.draft_coupling = 1;
    {
        RadBuilder bad;
        bad.kv_block = 2;
        ds41_encs(bad);
        int rc = RAD_OK;
        (void)stderr_of([&] { rc = deepseek41::declare(&bad, mk.meta(), &c); });
        CHECK_EQ(rc, RAD_E_UNSUPPORTED);
    }

    c.max_spec = 16;   /* --draft-suffix-max 16 verify window */
    int rc = RAD_OK;
    const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, mk.meta(), &c); });
    if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
    REQUIRE_EQ(rc, RAD_OK);
    CHECK_EQ(b.drafter.kind, RAD_DRAFT_BLOCK);
    CHECK_EQ(b.drafter.depth, 5);
    CHECK_EQ(b.drafter.block, (int64_t)5);
    const auto& m = *deepseek41::models[0];
    CHECK_EQ(m.g.max_spec, (int64_t)16);
    CHECK_EQ(m.g.max_logit_rows, (int64_t)68);   /* 4 seqs * (16 + 1) */
    CHECK_EQ(m.dsp.Q, (int64_t)20);              /* 4 seqs * 5 query block */

    /* A 17-row suffix verify step followed by its 17-row context pass and 5-row query pass. */
    auto ver = kit(b, { 17 }, {}, 17);
    auto dctx = context_pass(b, *ver);
    auto dqry = query_pass(b, 1, 5, 5);
    const auto steps = run_passes(b, deepseek41::step, { ver.get(), dctx.get(), dqry.get() }, 0, 1);
    CHECK(steps_ok(steps));
}

TEST(ds41_qkv_linear_verification_only) {
    for (int n = 1; n <= 8; ++n) {
        RadBatch b{};
        b.phase = RAD_PHASE_DECODE;
        b.n_seq = b.n_seq_decode = 1;
        b.n_tok = b.n_tok_decode = b.n_out = n;
        b.n_spec = n - 1;
        CHECK_EQ(deepseek41::qkv_verify(&b), n == 3 || n == 6);
        b.draft_pass = 1;
        CHECK(!deepseek41::qkv_verify(&b));
        b.draft_pass = 0;
        b.n_seq = 2;
        CHECK(!deepseek41::qkv_verify(&b));
        b.n_seq = 1;
        b.n_mm_rows = 1;
        CHECK(!deepseek41::qkv_verify(&b));
        b.n_mm_rows = 0;
        --b.n_out;
        CHECK(!deepseek41::qkv_verify(&b));
    }
}

/* Mark each projection column by its global ID. A stand-in GEMM tags it
 * with the row so a wrong offset or row stride fails at the gather. */
TEST(ds41_qkv_projection_spans) {
    alignas(16) static uint16_t q[1280 * 5120], kv[512 * 5120], x[6 * 5120], part[6 * 448];
    for (int i = 0; i < 1280; ++i) q[i * 5120] = i;
    for (int i = 0; i < 512; ++i) kv[i * 5120] = i + 1280;
    auto mock = [](const RadArgs* a, RadStream) -> int {
        const auto* t = a->t;
        auto* w = static_cast<uint16_t*>(t[1].data);
        auto* y = static_cast<uint16_t*>(t[2].data);
        long long m, n, sk, chain;
        if (!rad_args_geti(a, "M", &m) || !rad_args_geti(a, "N", &n) ||
            !rad_args_geti(a, "sk", &sk) || !rad_args_geti(a, "chain", &chain) ||
            m != t[0].shape[0] || n != t[1].shape[0] || n != t[2].shape[1] ||
            chain != 1 || sk != (w[0] < 1280 ? 2 : 4)) return RAD_E_INVAL;
        for (int r = 0; r < m; ++r)
            for (int j = 0; j < n; ++j) y[r * t[2].stride[0] + j] = w[j * 5120] + 1800 * r;
        return RAD_OK;
    };
    for (int world : { 4, 6 }) for (int m : { 3, 6 }) {
        const RadParam p[] = { RAD_STR("dtype", "bf16"), RAD_INT("M", 6), RAD_INT("chain", 1) };
        RadTensor t[4] = {};
        auto mat = [&](int i, uint16_t* data, int rows, int cols) {
            t[i].data = data; t[i].rank = 2; t[i].dtype = RAD_BF16;
            t[i].shape[0] = rows; t[i].shape[1] = t[i].stride[0] = cols; t[i].stride[1] = 1;
        };
        mat(0, x, m, 5120); mat(1, q, 1280, 5120); mat(2, kv, 512, 5120); mat(3, part, m, 448);
        RadArgs a{};
        a.world_size = world; a.t = t; a.n_t = 4; a.p = p; a.n_p = 3;
        std::vector<uint16_t> all(m * world * 448);
        for (int rank = 0; rank < world; ++rank) {
            a.rank = rank;
            std::fill_n(part, 6 * 448, rank < 4 ? 65535 : 0);
            if (rank < 4) {
                REQUIRE_EQ(r4d_ds41_qkv_slice(&a, {}, mock), RAD_OK);
            } else {
                CHECK_EQ(r4d_ds41_qkv_slice(&a, {}, mock), RAD_E_INVAL);
            }
            for (int r = 0; r < m; ++r)
                std::copy_n(part + 448 * r, 448, all.data() + 448 * (r * world + rank));
        }
        for (int r = 0; r < m; ++r)
            for (int j = 0; j < world * 448; ++j)
                REQUIRE_EQ(all[r * world * 448 + j], j < 1792 ? j + r * 1800 : 0);
        a.rank = 2;
        --t[3].stride[0];
        CHECK_EQ(r4d_ds41_qkv_slice(&a, {}, mock), RAD_E_SHAPE);
    }
}

TEST(ds41_qkv_declaration_keeps_all_ranks_in_the_same_gather) {
    for (int world : { 4, 6 }) for (int rank = 0; rank < world; ++rank) {
        RadBuilder b;
        deepseek41::Model m{};
        deepseek41::Layer l{};
        m.g.world = world;
        m.g.rank = rank;
        m.g.max_tok = 8192;
        m.zero = rank >= 4;
        m.xn = 1; m.qr = 2; m.kv = 3; m.qkv_slice = 4; m.qkv_all = 5;
        l.wq_a = 1; l.wkv = 2;
        l.l = 2;
        REQUIRE_EQ(deepseek41::qkv_ops(&b, m, l), RAD_OK);
        CHECK(b.ops.empty());
        l.l = 3;
        REQUIRE_EQ(deepseek41::qkv_ops(&b, m, l), RAD_OK);
        REQUIRE_EQ(b.ops.size(), m.zero ? 2u : 4u);
        CHECK(b.ops[0].op == (m.zero ? "fill" : "ds41_qkv_slice"));
        CHECK(b.ops[1].op == "all_gather");
        if (!m.zero) {
            m.wsc[l.wkv] = 3;
            CHECK_EQ(deepseek41::qkv_ops(&b, m, l), RAD_E_UNSUPPORTED);
        }
    }
}
