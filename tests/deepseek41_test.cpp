/* deepseek41_test.cpp -- DeepSeek-V4.1's declared caches under --kv-cache-dtype, asserted statically
 * against the recording builder of arch_fakes.h. */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"
#include "../libr4d/r4d_ds41_qkv.h"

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
        RadBuilder b;
        b.kv_block = 1;
        ds41_encs(b);
        setenv(env.key, "1", 1);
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
            auto k = kit(b, {}, { t });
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
    StepRun(int rank, int world, bool engram = false) {
        Ds41Meta dm(2, false, false, 4, engram);
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(RAD_BF16, rank, world);
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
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
            const int64_t want_rows = (l + 1 < 4 && m.layers[(size_t)(l + 1)].ar_pcn_a) ? 32 : 0;
            CHECK_EQ(m.layers[(size_t)l].moe.ar_out_rows, want_rows);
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
                StepRun s(rank, world);
                REQUIRE_EQ(s.rc, RAD_OK);
                stock = s.hash();
                stock_dec = issued_ops(s.b, *s.steps[0]);
                stock_ar = count_issued(stock_dec, "all_reduce");
                CHECK_EQ(count_op(s.b, fused), 0);
                auto wide = kit(s.b, {}, { 40 }, 0);
                const auto ws = run_passes(s.b, deepseek41::step, { wide.get() }, rank, world);
                CHECK(steps_ok(ws));
                stock_wide = issued_ops(s.b, *ws[0]);
            }
            StepRun s(rank, world);   /* as declared outside tests: fused at three ranks */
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
            /* 40 rows: past the cap, so the MoE block reduces and the plain op runs, as stock */
            auto wide = kit(s.b, {}, { 40 }, 0);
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
        Run(int rank, int world) : s(rank, world, true) {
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

/* The step's trims, both on: against the untrimmed program (step_trims 0), every rank of one and
 * of three declares and issues only each trim's own changes. kTrimOnes fills the shared arm's ones
 * plane once a step, so a step issues a fill a layer fewer and one more. kTrimRouteTable declares
 * the routing table, a persistent [layers, experts] i32 buffer the routers write by row, and issues
 * what the untrimmed program does. Neither adds a kind of lint finding, alone or together. */
TEST(ds41_step_trims_are_on_and_each_changes_only_its_own_ops) {
    struct Trims {
        explicit Trims(int t) { deepseek41::step_trims = t; }
        ~Trims() { deepseek41::step_trims = deepseek41::kTrimRouteTable | deepseek41::kTrimOnes; }
    };
    const auto no_fill = [](std::vector<std::string> v) {
        v.erase(std::remove(v.begin(), v.end(), std::string("fill")), v.end());
        return v;
    };
    for (int world : { 1, 3 }) {
        for (int rank = 0; rank < world; ++rank) {
            uint64_t stock = 0;
            size_t stock_routed = 0;
            std::vector<std::string> stock_dec, stock_wide;
            std::set<std::string> stock_lint;
            {
                Trims t(0);
                StepRun s(rank, world);
                REQUIRE_EQ(s.rc, RAD_OK);
                stock = s.hash();
                stock_lint = s.lint();
                stock_dec = issued_ops(s.b, *s.steps[0]);
                stock_routed = s.steps[0]->routed_layers.size();
                CHECK_EQ(stock_routed, (size_t)4);
                CHECK_EQ(s.b.route_table, (rad_buf)0);
                auto wide = kit(s.b, {}, { 40 }, 0);
                const auto ws = run_passes(s.b, deepseek41::step, { wide.get() }, rank, world);
                CHECK(steps_ok(ws));
                stock_wide = issued_ops(s.b, *ws[0]);
            }
            {
                StepRun s(rank, world);   /* as declared outside tests: both trims */
                REQUIRE_EQ(s.rc, RAD_OK);
                CHECK_EQ(deepseek41::models[rank]->trim, deepseek41::kTrimRouteTable | deepseek41::kTrimOnes);
                CHECK(s.hash() != stock);
            }
            for (int bits : { 2, 4, 6 }) {
                Trims t(bits);
                StepRun s(rank, world);
                REQUIRE_EQ(s.rc, RAD_OK);
                CHECK(steps_ok(s.steps));
                CHECK(s.hash() != stock);
                CHECK_EQ(new_lint(s.lint(), stock_lint), (size_t)0);
                const auto& m = *deepseek41::models[rank];
                REQUIRE(m.g.n_ff > 0);   /* every rank of this model holds shared width */
                const auto got = issued_ops(s.b, *s.steps[0]);
                auto wide = kit(s.b, {}, { 40 }, 0);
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

                /* the untrimmed program's other ops, in its order */
                CHECK(no_fill(got_wide) == no_fill(stock_wide));
                CHECK(no_fill(got) == no_fill(stock_dec));
            }
        }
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
    REQUIRE_EQ(patch_map->src.size(), (size_t)1);
    CHECK_EQ(patch_map->src[0], std::string("vision.patch_embed.proj.weight"));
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
