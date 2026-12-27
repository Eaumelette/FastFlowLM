// Copyright (c) 2026 dory2-flm contributors.
// Dory 2.0 4B engine — fused Q8_0 NPU prefill/decode matmul (prefill.xclbin,
// qwen3_speech_prefill_mm round-to-nearest-even) with pre-built xrt::run handles,
// fast row-0 decode packing, async VKQZ / BF16 overlap, precomputed conditioning,
// and AVX-512 glue kernels.  Pure host path remains available via FLM_DORY2_HOST=1.
#include "models/dory2/dory2_npu.hpp"
#include "dory2_model_def.hpp"
#include "dory2_npu_mm.hpp"
#include "dory2_npu_q4k.hpp"
#include "dory2_thread_pool.hpp"
#include "utils/utils.hpp"
#if !defined(FLM_USE_HRX)
#include "../qwen3_5vl_npu/qwen3_5vl_launch.hpp"
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace {
using namespace dory2;

inline float bf16f(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline float sigmoidf(float x) { return 1.f / (1.f + std::exp(-x)); }
inline float siluf(float x) { return x * sigmoidf(x); }
inline float softplusf(float x) { return x > 20.f ? x : std::log1p(std::exp(x)); }

inline bool env_flag(const char* name, bool def) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return def;
    return std::atoi(v) != 0;
}
inline int env_int(const char* name, int def) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return def;
    return std::atoi(v);
}

inline double ms_between(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

static constexpr int NPU_MM_CHUNK = 512;

inline void rms_inplace_ptr(float* x, int dim, const float* wt, float eps) {
    double s = 0.0;
#if defined(__AVX512F__)
    __m512 vs = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= dim; i += 16) {
        const __m512 xv = _mm512_loadu_ps(x + i);
        vs = _mm512_fmadd_ps(xv, xv, vs);
    }
    s = (double)_mm512_reduce_add_ps(vs);
    for (; i < dim; ++i) s += (double)x[i] * x[i];
    const float r = 1.f / std::sqrt((float)(s / (double)dim) + eps);
    const __m512 vr = _mm512_set1_ps(r);
    i = 0;
    for (; i + 16 <= dim; i += 16) {
        const __m512 xv = _mm512_loadu_ps(x + i);
        const __m512 wv = _mm512_loadu_ps(wt + i);
        _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_mul_ps(xv, vr), wv));
    }
    for (; i < dim; ++i) x[i] = x[i] * r * wt[i];
#else
    for (int i = 0; i < dim; ++i) s += (double)x[i] * x[i];
    const float r = 1.f / std::sqrt((float)(s / (double)dim) + eps);
    for (int i = 0; i < dim; ++i) x[i] = x[i] * r * wt[i];
#endif
}

inline void rms_inplace_batch_ptr(float* x, int L, int dim, const float* wt, float eps) {
dory2_pool::parallel_for(L, [&](int l) { rms_inplace_ptr(x + (size_t)l * dim, dim, wt, eps); }, L >= 8);
}

#if defined(__AVX512F__)
inline __m512 load_bf16_16(const uint16_t* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), 16));
}
#endif
}  // namespace

struct dory2_npu::Impl {
    int MAX_L = 4096;
    int ctx = 0;
    int K = 3;  // loops per request (1..4), env DORY2_LOOPS at construction
    LM_Config cfg;
    npu_xclbin_manager* npu = nullptr;

    // Runtime mode flags
    bool npu_active = false;
    bool use_npu_mm = false;
    bool use_npu_decode = false;
    bool use_npu_mvm = false;
    bool use_npu_q4k = false;
    bool use_fused_mlp = false;
    bool use_npu_mvm8 = false;
    bool use_npu_pf_q4k = false;
    int prefill_q4k_min_L = 25;
    int prefill_loops = 0;       // DORY2_PREFILL_LOOPS: 0 = exact K (default, required for exact multi-token recall/tool-calling), 1..K-1 = experimental fast prefix + K tail
    int prefill_loops_tail = 1;  // DORY2_PREFILL_TAIL: final tokens refined at full K
    int prefill_loops_min_L = 32; // DORY2_PREFILL_LOOPS_MIN_L: short prompts stay exact K
    int prefill_chunk = 512;      // DORY2_PREFILL_CHUNK: max tokens per forward_batch_ex chunk (caps scratch RAM)
    bool use_npu_gdp = false;
    bool use_npu_gdp_multi = false;
    int gdp_min_L = 32;
    bool use_npu_attn = false;
    int attn_npu_min_L = 128;
    int max_batch_slots = 8;
    bool use_npu_lmhead = false;
    bool do_probe = false;
    bool do_xref = false;
    bool spec_enabled = true;
    bool spec_k1_enabled = true;
    int profile_level = 0;
    std::string quant_mode = "q4k";
    int lmhead_fmt = dory2_mm::MIX_FMT_Q8_0;
    bool use_awq = false;
    std::string dump_awq_path;

    // NPU resources (prefill.xclbin = qwen3_speech_prefill_mm, RNE)
    npu_app_manager* mm_mgr = nullptr;
    std::unique_ptr<npu_app> io_app;
    using AppKey = std::tuple<size_t, uint32_t, uint32_t, uint32_t, uint32_t, int, int>;
    std::map<AppKey, std::unique_ptr<npu_app>> mm_apps;

    // NPU resources (dory2_mvm_mix.xclbin = 16-ch M=1 mixed Q4_1/Q8_0)
    npu_app_manager* mvm_mgr = nullptr;
    std::unique_ptr<npu_app> mvm_io_app;
    using MvmKey = std::tuple<size_t, uint32_t, uint32_t, int, uint32_t, int>;
    std::map<MvmKey, std::unique_ptr<npu_app>> mvm_apps;

    // NPU resources (dory2_mvm_q4k.xclbin = 16-ch zero-padding M=1 Q4_K, zero RTP)
    npu_app_manager* q4k_mgr = nullptr;
    std::unique_ptr<npu_app> q4k_io_app;
    using Q4kKey = std::tuple<size_t, uint32_t, uint32_t>;  // (w_off, Dout, k_chunks)
    std::map<Q4kKey, std::unique_ptr<npu_app>> q4k_apps;
    std::map<size_t, std::unique_ptr<npu_app>> q4k_mlp_up_apps;
    std::map<size_t, std::unique_ptr<npu_app>> q4k_mlp_down_apps;

    // NPU resources (dory2_mvm8_q4k.xclbin = 16-ch M=8 batched Q4_K verify/prefill, zero RTP)
    npu_app_manager* mvm8_mgr = nullptr;
    std::unique_ptr<npu_app> mvm8_io_app;
    std::map<Q4kKey, std::unique_ptr<npu_app>> mvm8_apps;

    // NPU resources (dory2_prefill_q4k.xclbin = wide Q4_K GEMM M=64..512, zero-copy)
    npu_app_manager* pf_q4k_mgr = nullptr;
    std::unique_ptr<npu_app> pf_q4k_io_app;
    using PfQ4kKey = std::tuple<size_t, uint32_t, uint32_t, uint32_t, uint32_t>;  // (w_off, m, blocks, Din, Dout)
    std::map<PfQ4kKey, std::unique_ptr<npu_app>> pf_q4k_apps;
    std::map<std::tuple<int, int, uint32_t, uint32_t>, flm_rt::run> pf_q4k_runs;  // (layer_idx or -1 for su, slot, blocks, m)

    // NPU resources (dory2_gdp.xclbin = 32-core Gated DeltaProduct recurrence)
    enum GdpCtxKind { GDP_CTX_NONE = -1, GDP_CTX_PF = 0, GDP_CTX_MVM = 1, GDP_CTX_MVM8 = 2 };
    npu_app_manager* gdp_mgr = nullptr;
    std::unique_ptr<npu_app> gdp_io_app;
    using GdpKey = std::pair<uint32_t, uint32_t>;  // (num_states, L)
    std::map<GdpKey, std::unique_ptr<npu_app>> gdp_apps;
    std::map<GdpKey, flm_rt::run> gdp_runs;
    buffer<u8> gdp_in_bo;
    buffer<u8> gdp_out_bo;

    // NPU resources (dory2_attn_pf.xclbin = DH=128 GQA 1:3 FlashAttention prefill)
    npu_app_manager* attn_mgr = nullptr;
    std::unique_ptr<npu_app> attn_io_app;
    using AttnKey = std::tuple<uint32_t, uint32_t, uint32_t>;  // (L_begin, L_end, MAX_L_KV)
    std::map<AttnKey, std::unique_ptr<npu_app>> attn_apps;
    buffer<bf16> attn_q_bo;
    buffer<bf16> attn_y_bo;
    buffer<bf16> attn_kv_bo;
    int attn_kv_cap = 0;

#if !defined(FLM_USE_HRX)
    // Control-packet warm switches (aie2p-launchlib): ~0.1 ms switch inside 1 hw_context
    qwen3_5vl_launch sw_pf{{"cold_pf", "pf_then_gdp", "gdp_then_pf"}, "DORY2_PF"};
    qwen3_5vl_launch sw_mvm{{"cold_mvm", "mvm_then_gdp", "gdp_then_mvm"}, "DORY2_MVM"};
    qwen3_5vl_launch sw_mvm8{{"cold_mvm8", "mvm8_then_gdp", "gdp_then_mvm8"}, "DORY2_MVM8"};
    bool gdp_sw_ready[3] = {false, false, false};
    buffer<u8> gdp_sw_in[3];
    buffer<u8> gdp_sw_out[3];
    using GdpSwKey = std::tuple<int, uint32_t, uint32_t>;  // (ctx_kind, num_states, L)
    std::map<GdpSwKey, std::unique_ptr<npu_app>> gdp_sw_apps;
    std::map<GdpSwKey, xrt::runlist> gdp_sw_rl_cold;
    std::map<GdpSwKey, xrt::runlist> gdp_sw_rl_warm;
    int sw_active_ctx = GDP_CTX_NONE;
#endif

    // Fixed pre-allocated BOs (never reallocated after runs are created!)
    buffer<u8> x_bo_dec;      // prefill.xclbin decode X buffer
    buffer<bf16> y_bo_dec;    // prefill.xclbin decode Y buffer
    buffer<u8> x_bo_pf;       // prefill.xclbin prefill X buffer
    buffer<bf16> y_bo_pf;     // prefill.xclbin prefill Y buffer
    buffer<bf16> x_bo_mvm;    // dory2_mvm_mix X buffer (12288 bf16)
    buffer<bf16> y_bo_mvm;    // dory2_mvm_mix Y buffer (VOCAB bf16)
    buffer<bf16> x_bo_q4k;    // dory2_mvm_q4k X buffer (4 * 3104 bf16)
    buffer<bf16> h_bo_mlp;    // fused MLP intermediate buffer (4 * 3104 bf16, static headers prefilled)
    buffer<bf16> y_bo_q4k;    // dory2_mvm_q4k Y buffer (max(VOCAB, 4*3072) bf16)
    buffer<u8>   x_bo_mvm8;   // dory2_mvm8_q4k X buffer (4 * 57216 B)
    buffer<bf16> y_bo_mvm8;   // dory2_mvm8_q4k Y buffer (8 * VOCAB bf16)
    buffer<bf16> x_bo_pf_q4k; // dory2_prefill_q4k X buffer (512 * FF bf16)
    buffer<bf16> y_bo_pf_q4k; // dory2_prefill_q4k Y buffer (max(512*(CD+VD), 4*512*H) bf16)

    struct LayerPack {
        buffer<u8> bo;
        size_t off_second = 0;  // byte offset of o_proj / out_proj / down_proj
        int din[2] = {0, 0};
        int dout[2] = {0, 0};
        std::vector<dory2_mm::mix_band> bands[2];
        uint32_t nb_dec[2] = {1, 1};
        uint32_t rp_dec[2] = {0, 0};
        flm_rt::run dec_run[2];
        flm_rt::run mvm_run[2];
        flm_rt::run q4k_run[2];
        flm_rt::run mvm8_run[2];
        flm_rt::run mlp_up_run;
        flm_rt::run mlp_down_run;
        flm_rt::runlist mlp_rl;
        bool has_mlp_rl = false;
        uint32_t q4k_kchunks[2] = {1, 1};
    };
    std::vector<LayerPack> layer_w;  // size N_LAYERS when npu_active
    buffer<u8> lm_head_bo;
    std::vector<dory2_mm::mix_band> lm_head_bands;
    uint32_t lmhead_nb_dec = 1;
    uint32_t lmhead_rp_dec = 0;
    flm_rt::run dec_run_lmhead;
    flm_rt::run mvm_run_lmhead;
    flm_rt::run q4k_run_lmhead;
    flm_rt::run mvm8_run_lmhead;
    buffer<u8> su_bo;           // state_update.proj.weight in Q4_K
    flm_rt::run q4k_run_su;
    flm_rt::run mvm8_run_su;
    std::map<std::tuple<int, int, uint32_t>, flm_rt::run> pf_runs;

    // AWQ calibration / inverse input scales
    struct AwqAccum {
        std::vector<double> sum0, sum1;
        uint64_t n0 = 0, n1 = 0;
    };
    std::vector<AwqAccum> awq_acc;
    std::vector<double> awq_lm_sum;
    uint64_t awq_lm_n = 0;
    std::vector<float> awq_inv_in[N_LAYERS];    // applied right before slot 0 (conditioned layers only)
    std::vector<float> awq_inv_slot1[N_LAYERS]; // applied right before slot 1 (down_proj / o_proj)

    // Precomputed host weights & conditioning
    struct LayerHost {
        std::vector<float> input_norm;
        bool has_cond = false;
        std::vector<float> lc_gamma1[MAX_LOOPS];
        std::vector<float> lc_beta[MAX_LOOPS];
        std::vector<float> lc_ag[MAX_LOOPS];
        std::vector<float> lc_gate1[MAX_LOOPS];
        const uint16_t* adapter_down = nullptr;
        const uint16_t* adapter_up = nullptr;
        dory2_q4k::Int8Mat adapter_down_i8;
        dory2_q4k::Int8Mat adapter_up_i8;
        std::vector<float> conv1d_w;
        std::vector<float> dt_bias;
        std::vector<float> ssm_a;
        std::vector<float> mixer_norm;
        const uint16_t* a_proj = nullptr;
        const uint16_t* b_proj = nullptr;
    };
    std::vector<LayerHost> lh;
    const uint16_t* embed_w = nullptr;
    const uint16_t* state_update_w = nullptr;
    std::vector<float> final_norm;
    std::vector<float> entry_norm;
    std::vector<float> state_update_bias;
    std::vector<float> seam_eg[MAX_LOOPS];
    std::vector<float> seam_eb[MAX_LOOPS];
    std::vector<float> seam_im[MAX_LOOPS];
    std::vector<float> seam_exit_gate[MAX_LOOPS];

    // Speculative decoding state
    std::vector<int> recent_tokens;
    std::vector<int> eos_ids;
    std::function<int(int, const float*, int)> spec_chooser;
    float k1_ema = 0.78f;
    int k1_cooldown = 0;
    uint64_t spec_cycles = 0;
    uint64_t spec_accepted_total = 0;
    uint64_t spec_drafted_total = 0;
    uint64_t spec_ngram_hits = 0;
    uint64_t spec_k1_hits = 0;

    // Lightweight GDP snapshot & exact replay buffers (max verify batch = 8)
    struct GdpTrace {
        std::vector<float> vkqz_cd;  // [L * CD]
        std::vector<float> gv;       // [L * HV]
        std::vector<float> beta;     // [L * M_HH * HV]
    };
    bool recording_trace = false;
    int trace_L = 0;
    std::map<int, std::vector<GdpTrace>> gdp_traces;  // layer_idx -> [slot]
    struct GdpSnap {
        std::vector<float> S;
        std::vector<float> hist;
    };
    std::map<int, std::vector<GdpSnap>> snap_gdp;     // all active GDP states
    std::map<int, std::vector<GdpSnap>> snap_gdp_k1;  // only K=1 states (input + loop 0 + output)

    // Reusable scratch vectors
    std::vector<float> s_x, s_hin, s_state, s_li, s_cur, s_su, s_res;
    std::vector<float> s_ad, s_adup;
    std::vector<float> s_qkv, s_att;
    std::vector<float> s_vkqz, s_conv, s_a, s_gv, s_beta, s_qn, s_kn, s_out;
    std::vector<float> s_up, s_tmp_x, s_tmp_part;
    std::vector<float> s_last, s_logits;

    // Profile accumulators
    double prof_mm_npu_ms = 0.0;
    double prof_mm_pack_ms = 0.0;
    double prof_mm_cpu_ms = 0.0;
    double prof_gdp_ms = 0.0;
    double prof_attn_ms = 0.0;
    double prof_act_ms = 0.0;
    double prof_cond_ms = 0.0;
    double prof_seam_ms = 0.0;
    double prof_lmhead_ms = 0.0;
    int prof_dec_toks = 0;
    double prof_dec_total_ms = 0.0;
    void reset_prof() {
        prof_mm_npu_ms = prof_mm_pack_ms = prof_mm_cpu_ms = 0.0;
        prof_gdp_ms = prof_attn_ms = prof_act_ms = 0.0;
        prof_cond_ms = prof_seam_ms = prof_lmhead_ms = 0.0;
    }

    // Host weights (all BF16 tensors; also Q8_0 tensors when !npu_active)
    std::unordered_map<std::string, bytes> w;
    std::unordered_map<std::string, char> q8;
    std::vector<std::vector<float>> conds;
    std::vector<float> alpha;  // softplus(base_alpha_raw) [H]

    struct KV {
        std::vector<uint16_t> k, v;
        int cap = 0;
        bool init = false;
    };
    std::vector<KV> kv;  // 15 caches (input attn 5,12; output 42; recurrent attn 19,26,33 x 4 loops)
    struct GdpState {
        std::vector<float> S;     // [HV][SV][SK]
        std::vector<float> hist;  // [3][CD]
        GdpState() : S((size_t)HV * SV * SK, 0.f), hist((size_t)(CONV_K - 1) * CD, 0.f) {}
    };
    std::map<int, std::vector<std::unique_ptr<GdpState>>> gst;

    // Multi-slot continuous batching state (O(1) pointer swap with live fields)
    static constexpr int MAX_BATCH_SLOTS = 8;
    struct SlotCtx {
        int ctx = 0;
        std::vector<KV> kv;
        std::map<int, std::vector<std::unique_ptr<GdpState>>> gst;
        std::vector<int> recent_tokens;
        float k1_ema = 0.78f;
        int k1_cooldown = 0;
        SlotCtx() : kv(15) {}
    };
    std::vector<std::unique_ptr<SlotCtx>> saved_slots;
    int active_slot = 0;
    std::string last_batch_err;
    std::vector<uint16_t> batch_logits_bf16;
    std::vector<float> s_conv_multi, s_qn_multi, s_kn_multi, s_out_multi;
    std::vector<float> s_att_multi;

    void ensure_slot_count(int n) {
        while ((int)saved_slots.size() < n) saved_slots.push_back(std::make_unique<SlotCtx>());
    }
    void save_live_to_slot(int s) {
        ensure_slot_count(s + 1);
        SlotCtx& dst = *saved_slots[s];
        dst.ctx = ctx;
        dst.kv = std::move(kv);
        dst.gst = std::move(gst);
        dst.recent_tokens = std::move(recent_tokens);
        dst.k1_ema = k1_ema;
        dst.k1_cooldown = k1_cooldown;
    }
    void load_live_from_slot(int s) {
        ensure_slot_count(s + 1);
        SlotCtx& src = *saved_slots[s];
        ctx = src.ctx;
        kv = std::move(src.kv);
        if (kv.size() != 15) kv.resize(15);
        gst = std::move(src.gst);
        recent_tokens = std::move(src.recent_tokens);
        k1_ema = src.k1_ema;
        k1_cooldown = src.k1_cooldown;
    }
    int select_slot(int s) {
        if (s < 0 || s >= MAX_BATCH_SLOTS) {
            last_batch_err = "slot out of range";
            return -1;
        }
        if (s == active_slot) return 0;
        save_live_to_slot(active_slot);
        load_live_from_slot(s);
        active_slot = s;
        return 0;
    }
    static void ensure_kv_cap(KV& c, int need, int max_l) {
        if (c.cap >= need && c.init) return;
        const int new_cap = std::min(max_l, ((need + 1023) / 1024) * 1024);
        const size_t elems = (size_t)new_cap * N_HEAD_KV * HEAD_DIM;
        c.k.resize(elems, 0);
        c.v.resize(elems, 0);
        c.cap = new_cap;
        c.init = true;
    }
    static void trim_kv_if_huge(std::vector<KV>& kvs, int keep_cap = 8192) {
        for (auto& c : kvs) {
            if (c.cap > keep_cap) {
                std::vector<uint16_t>().swap(c.k);
                std::vector<uint16_t>().swap(c.v);
                c.cap = 0;
                c.init = false;
            }
        }
    }
    static void clear_slot_ctx(SlotCtx& sc) {
        sc.ctx = 0;
        sc.recent_tokens.clear();
        sc.k1_ema = 0.78f;
        sc.k1_cooldown = 0;
        trim_kv_if_huge(sc.kv);
        for (auto& p : sc.gst) {
            for (auto& st : p.second) {
                std::fill(st->S.begin(), st->S.end(), 0.f);
                std::fill(st->hist.begin(), st->hist.end(), 0.f);
            }
        }
    }
    int slot_clear(int s) {
        if (s < 0 || s >= MAX_BATCH_SLOTS) {
            last_batch_err = "slot out of range";
            return -1;
        }
        if (s == active_slot) {
            clear_context();
            return 0;
        }
        ensure_slot_count(s + 1);
        clear_slot_ctx(*saved_slots[s]);
        return 0;
    }
    int slot_length(int s) const {
        if (s < 0 || s >= MAX_BATCH_SLOTS) return 0;
        if (s == active_slot) return ctx;
        if (s >= (int)saved_slots.size()) return 0;
        return saved_slots[s]->ctx;
    }

    struct Snap {
        int ctx = 0;
        std::vector<std::vector<uint16_t>> kvk, kvv;
        std::map<int, std::vector<std::vector<float>>> gS, gH;
    };
    std::unique_ptr<Snap> snap;

    // ---- weights -----------------------------------------------------------
    const bytes& raw(const std::string& n) const {
        auto it = w.find(n);
        if (it == w.end()) throw std::runtime_error("dory2_npu: missing weight " + n);
        return it->second;
    }
    const uint16_t* bfptr(const std::string& n) const {
        return reinterpret_cast<const uint16_t*>(raw(n).data());
    }
    bool is_q8(const std::string& n) const {
        auto it = q8.find(n);
        return it != q8.end() && it->second;
    }
    std::vector<float> bfvec(const std::string& n) const {
        const bytes& b = raw(n);
        const uint16_t* p = (const uint16_t*)b.data();
        const size_t cnt = b.size() / 2;
        std::vector<float> v(cnt);
        for (size_t i = 0; i < cnt; ++i) v[i] = bf16f(p[i]);
        return v;
    }
    void load_one(Q4NX& q4nx, const std::string& n) {
        bytes b;
        std::string dt = q4nx.load_weights(b, n);
        q8[n] = (dt == "I8") ? 1 : 0;
        static const bool verbose = std::getenv("DORY2_VERBOSE") != nullptr;
        if (verbose && w.size() < 8) {
            std::fprintf(stderr, "[dory2] %s dtype=%s bytes=%zu q8=%d\n",
                         n.c_str(), dt.c_str(), (size_t)b.size(), (int)q8[n]);
        }
        w.emplace(n, std::move(b));
    }

    void pack_tensor_into_bo(Q4NX& q4nx, const std::string& name, u8* dst, int rows, int cols, int fmt) {
        bytes tmp;
        std::string dt = q4nx.load_weights(tmp, name);
        if (dt != "I8") {
            throw std::runtime_error("dory2_npu: expected Q8_0 (I8) tensor for NPU BO: " + name + " got " + dt);
        }
        const size_t expected = (size_t)(rows / 32) * (size_t)(cols / 256) * dory2_mm::MIX_Q80_BLOCK_BYTES;
        if (tmp.size() != expected) {
            throw std::runtime_error("dory2_npu: unexpected Q8_0 size for " + name +
                                     " got " + std::to_string(tmp.size()) +
                                     " expected " + std::to_string(expected));
        }
        if (fmt == dory2_mm::MIX_FMT_Q4_1) {
            dory2_mm::requant_q80_to_q41_mse_units(dst, tmp.data(), rows, cols);
        } else {
            dory2_mm::pack_q80_units(dst, tmp.data(), rows, cols);
        }
    }

    std::string resolve_xclbin_dir() const {
        if (const char* xd = std::getenv("DORY2_XCLBIN_DIR"); xd && xd[0]) {
            return std::string(xd);
        }
        if (const char* fx = std::getenv("FLM_XCLBIN_PATH"); fx && fx[0]) {
            std::string cand = utils::path_join(std::string(fx), cfg.model_name);
            std::string pf = utils::path_join(cand, "prefill.xclbin");
            std::error_code ec;
            if (std::filesystem::is_regular_file(pf, ec)) return cand;
        }
        return utils::path_join(cfg.exec_path, "xclbins", cfg.model_name);
    }

    // ---- NPU GEMM dispatch (pre-built runs, row-0 fast path, async overlap) -
    npu_app& get_mm_app(size_t w_off, uint32_t rows_padded, uint32_t Din, uint32_t Dout,
                        const std::vector<dory2_mm::mix_band>& bands) {
        const uint32_t b0_rows = bands.empty() ? Dout : bands[0].rows;
        const int b0_fmt = bands.empty() ? dory2_mm::MIX_FMT_Q8_0 : bands[0].fmt;
        const int b1_fmt = (bands.size() >= 2) ? bands[1].fmt : -1;
        AppKey key(w_off, rows_padded, Din, Dout, b0_rows, b0_fmt, b1_fmt);
        auto it = mm_apps.find(key);
        if (it != mm_apps.end()) return *it->second;
        auto app = std::make_unique<npu_app>(mm_mgr->create_app());
        dory2_mm::gen_dequant_mm_mix(app->seq(), rows_padded, Din, bands, w_off, 0);
        return *mm_apps.emplace(key, std::move(app)).first->second;
    }

    npu_app& get_mvm_app(size_t w_off, uint32_t Din, const std::vector<dory2_mm::mix_band>& bands) {
        const uint32_t b0_rows = bands[0].rows;
        const int b0_fmt = bands[0].fmt;
        const uint32_t b1_rows = (bands.size() >= 2) ? bands[1].rows : 0;
        const int b1_fmt = (bands.size() >= 2) ? bands[1].fmt : -1;
        MvmKey key(w_off, Din, b0_rows, b0_fmt, b1_rows, b1_fmt);
        auto it = mvm_apps.find(key);
        if (it != mvm_apps.end()) return *it->second;
        auto app = std::make_unique<npu_app>(mvm_mgr->create_app());
        dory2_mm::gen_dory2_mvm_seq(app->seq(), Din, bands, w_off);
        return *mvm_apps.emplace(key, std::move(app)).first->second;
    }

    std::string resolve_awq_path() const {
        if (const char* p = std::getenv("DORY2_AWQ_PATH"); p && p[0]) return std::string(p);
        return utils::path_join(cfg.model_path, "awq_scales.bin");
    }

    void flush_awq_dump() const {
        if (dump_awq_path.empty() || awq_acc.empty()) return;
        FILE* f = std::fopen(dump_awq_path.c_str(), "wb");
        if (!f) {
            std::fprintf(stderr, "[dory2-awq] FAILED to open %s for writing\n", dump_awq_path.c_str());
            return;
        }
        const uint32_t magic = 0x41575132u;
        const uint32_t nl = (uint32_t)N_LAYERS;
        std::fwrite(&magic, 4, 1, f);
        std::fwrite(&nl, 4, 1, f);
        std::vector<float> tmp;
        for (int i = 0; i < N_LAYERS; ++i) {
            const uint32_t d0 = (uint32_t)awq_acc[i].sum0.size();
            const float inv0 = awq_acc[i].n0 > 0 ? (float)(1.0 / (double)awq_acc[i].n0) : 1.f;
            tmp.resize(d0);
            for (uint32_t c = 0; c < d0; ++c) tmp[c] = (float)(awq_acc[i].sum0[c] * inv0);
            std::fwrite(&d0, 4, 1, f);
            std::fwrite(tmp.data(), 4, d0, f);
            const uint32_t d1 = (uint32_t)awq_acc[i].sum1.size();
            const float inv1 = awq_acc[i].n1 > 0 ? (float)(1.0 / (double)awq_acc[i].n1) : 1.f;
            tmp.resize(d1);
            for (uint32_t c = 0; c < d1; ++c) tmp[c] = (float)(awq_acc[i].sum1[c] * inv1);
            std::fwrite(&d1, 4, 1, f);
            std::fwrite(tmp.data(), 4, d1, f);
        }
        const uint32_t dl = (uint32_t)awq_lm_sum.size();
        const float invl = awq_lm_n > 0 ? (float)(1.0 / (double)awq_lm_n) : 1.f;
        tmp.resize(dl);
        for (uint32_t c = 0; c < dl; ++c) tmp[c] = (float)(awq_lm_sum[c] * invl);
        std::fwrite(&dl, 4, 1, f);
        std::fwrite(tmp.data(), 4, dl, f);
        std::fclose(f);
        std::fprintf(stderr, "[dory2-awq] flushed %s (lm_n=%llu)\n",
                     dump_awq_path.c_str(), (unsigned long long)awq_lm_n);
    }

    static std::vector<float> make_awq_scales_from_mean_abs(const std::vector<float>& ma, float alpha = 0.25f) {
        if (const char* ea = std::getenv("DORY2_AWQ_ALPHA"); ea && ea[0]) {
            alpha = (float)std::atof(ea);
        }
        float max_s = 2.5f;
        if (const char* em = std::getenv("DORY2_AWQ_MAX"); em && em[0]) {
            max_s = (float)std::atof(em);
        }
        std::vector<float> s(ma.size(), 1.f);
        if (alpha <= 0.f) return s;
        double sum = 0.0;
        for (float v : ma) sum += (double)v;
        const float avg = (float)(sum / std::max<size_t>(1, ma.size()));
        if (avg <= 1e-12f) return s;
        double s_mean = 0.0;
        for (size_t i = 0; i < ma.size(); ++i) {
            const float ratio = std::max(ma[i], avg * 1e-4f) / avg;
            s[i] = std::clamp(std::pow(ratio, alpha), 0.5f, max_s);
            s_mean += s[i];
        }
        const float norm = (float)(ma.size() / std::max(s_mean, 1e-12));
        for (float& v : s) v = std::clamp(v * norm, 0.5f, max_s);
        return s;
    }

    bool load_awq_file(const std::string& path,
                       std::vector<std::vector<float>>& s0_out,
                       std::vector<std::vector<float>>& s1_out,
                       std::vector<float>& slm_out) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        uint32_t magic = 0, nl = 0;
        if (std::fread(&magic, 4, 1, f) != 1 || std::fread(&nl, 4, 1, f) != 1 ||
            magic != 0x41575132u || nl != (uint32_t)N_LAYERS) {
            std::fclose(f);
            return false;
        }
        s0_out.resize(N_LAYERS);
        s1_out.resize(N_LAYERS);
        std::vector<float> buf;
        for (int i = 0; i < N_LAYERS; ++i) {
            uint32_t d0 = 0, d1 = 0;
            if (std::fread(&d0, 4, 1, f) != 1) { std::fclose(f); return false; }
            buf.resize(d0);
            if (std::fread(buf.data(), 4, d0, f) != d0) { std::fclose(f); return false; }
            s0_out[i] = make_awq_scales_from_mean_abs(buf);
            if (std::fread(&d1, 4, 1, f) != 1) { std::fclose(f); return false; }
            buf.resize(d1);
            if (std::fread(buf.data(), 4, d1, f) != d1) { std::fclose(f); return false; }
            s1_out[i] = make_awq_scales_from_mean_abs(buf);
        }
        uint32_t dl = 0;
        if (std::fread(&dl, 4, 1, f) != 1) { std::fclose(f); return false; }
        buf.resize(dl);
        if (std::fread(buf.data(), 4, dl, f) != dl) { std::fclose(f); return false; }
        slm_out = make_awq_scales_from_mean_abs(buf);
        std::fclose(f);
        return true;
    }

    static void scale_rows_inplace(float* x, int L, int C, const float* sc) {
        dory2_pool::parallel_for(L, [&](int l) {
            float* xr = x + (size_t)l * C;
            int c = 0;
#if defined(__AVX512F__)
            for (; c + 16 <= C; c += 16) {
                _mm512_storeu_ps(xr + c, _mm512_mul_ps(_mm512_loadu_ps(xr + c), _mm512_loadu_ps(sc + c)));
            }
#endif
            for (; c < C; ++c) xr[c] *= sc[c];
        }, L >= 8);
    }

    void accum_awq(std::vector<double>& sum, uint64_t& n, const float* x, int L, int C) {
        if (sum.empty()) sum.assign((size_t)C, 0.0);
        for (int l = 0; l < L; ++l) {
            const float* xr = x + (size_t)l * C;
            for (int c = 0; c < C; ++c) sum[c] += (double)std::fabs(xr[c]);
        }
        n += (uint64_t)L;
    }

    npu_app& get_q4k_app(size_t w_off, uint32_t Dout, uint32_t k_chunks) {
        Q4kKey key(w_off, Dout, k_chunks);
        auto it = q4k_apps.find(key);
        if (it != q4k_apps.end()) return *it->second;
        auto app = std::make_unique<npu_app>(q4k_mgr->create_app());
        dory2_q4k::gen_dory2_mvm_q4k_seq(app->seq(), Dout, k_chunks, w_off);
        return *q4k_apps.emplace(key, std::move(app)).first->second;
    }

    npu_app& get_mvm8_app(size_t w_off, uint32_t Dout, uint32_t k_chunks) {
        Q4kKey key(w_off, Dout, k_chunks);
        auto it = mvm8_apps.find(key);
        if (it != mvm8_apps.end()) return *it->second;
        auto app = std::make_unique<npu_app>(mvm8_mgr->create_app());
        dory2_q4k::gen_dory2_mvm8_q4k_seq(app->seq(), Dout, k_chunks, w_off);
        return *mvm8_apps.emplace(key, std::move(app)).first->second;
    }

    npu_app& get_pf_q4k_app(size_t w_off, uint32_t m, uint32_t blocks, uint32_t Din, uint32_t Dout) {
        PfQ4kKey key(w_off, m, blocks, Din, Dout);
        auto it = pf_q4k_apps.find(key);
        if (it != pf_q4k_apps.end()) return *it->second;
        auto app = std::make_unique<npu_app>(pf_q4k_mgr->create_app());
        dory2_q4k::gen_dory2_prefill_q4k_seq(app->seq(), m, blocks, Din, Dout, w_off);
        return *pf_q4k_apps.emplace(key, std::move(app)).first->second;
    }

    flm_rt::run& get_pf_q4k_run(int layer_idx, int slot, uint32_t blocks, uint32_t m) {
        auto key = std::make_tuple(layer_idx, slot, blocks, m);
        auto it = pf_q4k_runs.find(key);
        if (it != pf_q4k_runs.end()) return it->second;
        if (layer_idx < 0) {
            npu_app& app = get_pf_q4k_app(0, m, blocks, (uint32_t)H, (uint32_t)H);
            return pf_q4k_runs.emplace(key, app.create_run(y_bo_pf_q4k, x_bo_pf_q4k, su_bo)).first->second;
        }
        LayerPack& lp = layer_w[layer_idx];
        const size_t w_off = (slot == 0) ? 0 : lp.off_second;
        npu_app& app = get_pf_q4k_app(w_off, m, blocks, (uint32_t)lp.din[slot], (uint32_t)lp.dout[slot]);
        return pf_q4k_runs.emplace(key, app.create_run(y_bo_pf_q4k, x_bo_pf_q4k, lp.bo)).first->second;
    }

    void run_pf_q4k_chunk_start(int layer_idx, int slot, const float* x, int L_valid, int Din, int Dout,
                                uint32_t& out_blocks, uint32_t& out_m, uint32_t& out_covered, flm_rt::run*& out_run) {
        const dory2_q4k::rtm_geometry g = dory2_q4k::rtm_pick_geometry((uint32_t)L_valid);
        out_blocks = g.blocks;
        out_m = g.m;
        out_covered = g.covered;
        uint16_t* xd = reinterpret_cast<uint16_t*>(x_bo_pf_q4k.data());
        const size_t valid_elems = (size_t)L_valid * (size_t)Din;
        const size_t cov_elems = (size_t)g.covered * (size_t)Din;
        dory2_mm::f32_to_bf16_fast(x, xd, (int)valid_elems);
        if (cov_elems > valid_elems) {
            std::memset(xd + valid_elems, 0, (cov_elems - valid_elems) * sizeof(uint16_t));
        }
        x_bo_pf_q4k.sync_to_device_bytes(cov_elems * sizeof(uint16_t));
        out_run = &get_pf_q4k_run(layer_idx, slot, g.blocks, g.m);
        out_run->start();
    }

    void run_pf_q4k_chunk_finish(flm_rt::run& run, float* dst, int L_valid, int Din, int Dout, uint32_t covered) {
        flm::npu::wait_for_completion(run, "dory2_pf_q4k");
        const int k_chunks = Din / 3072;
        const size_t chunk_elems = (size_t)covered * (size_t)Dout;
        y_bo_pf_q4k.sync_from_device_bytes((size_t)k_chunks * chunk_elems * sizeof(bf16));
        const uint16_t* yp = reinterpret_cast<const uint16_t*>(y_bo_pf_q4k.data());
        const int total = L_valid * Dout;
        if (k_chunks == 1) {
            dory2_mm::bf16_to_f32_fast(yp, dst, total);
        } else {
            const uint16_t* y0 = yp + 0 * chunk_elems;
            const uint16_t* y1 = yp + 1 * chunk_elems;
            const uint16_t* y2 = yp + 2 * chunk_elems;
            const uint16_t* y3 = yp + 3 * chunk_elems;
dory2_pool::parallel_for(L_valid, [&](int r) {
                const int off = r * Dout;
                float* drow = dst + off;
                int c = 0;
#if defined(__AVX512F__)
                for (; c + 16 <= Dout; c += 16) {
                    __m512 s = _mm512_add_ps(load_bf16_16(y0 + off + c), load_bf16_16(y1 + off + c));
                    s = _mm512_add_ps(s, load_bf16_16(y2 + off + c));
                    s = _mm512_add_ps(s, load_bf16_16(y3 + off + c));
                    _mm512_storeu_ps(drow + c, s);
                }
#endif
                for (; c < Dout; ++c) {
                    drow[c] = bf16f(y0[off + c]) + bf16f(y1[off + c]) + bf16f(y2[off + c]) + bf16f(y3[off + c]);
                }
            }, total >= 65536);
        }
    }

    flm_rt::run& get_gdp_run(uint32_t num_states, uint32_t L) {
        const GdpKey key{num_states, L};
        auto it = gdp_runs.find(key);
        if (it != gdp_runs.end()) return it->second;
        auto app = std::make_unique<npu_app>(gdp_mgr->create_app());
        dory2_q4k::gen_dory2_gdp_seq(app->seq(), num_states, L);
        npu_app& ref = *gdp_apps.emplace(key, std::move(app)).first->second;
        return gdp_runs.emplace(key, ref.create_run(gdp_out_bo, gdp_in_bo)).first->second;
    }

    void run_gdp_npu(float* const* state_S_ptrs, int num_states, int L,
                     const float* qn, const float* kn, const float* conv,
                     const float* gv, const float* beta, float* out,
                     int ctx_kind = GDP_CTX_NONE) {
        if (num_states == 1 && L > (int)dory2_q4k::GDP_MAX_CHUNK_L) {
            for (int t0 = 0; t0 < L; t0 += (int)dory2_q4k::GDP_MAX_CHUNK_L) {
                const int lc = std::min((int)dory2_q4k::GDP_MAX_CHUNK_L, L - t0);
                run_gdp_npu(state_S_ptrs, 1, lc,
                            qn + (size_t)t0 * KD,
                            kn + (size_t)t0 * M_HH * KD,
                            conv + (size_t)t0 * CD,
                            gv + (size_t)t0 * HV,
                            beta + (size_t)t0 * M_HH * HV,
                            out + (size_t)t0 * VD,
                            ctx_kind);
            }
            return;
        }
        const size_t in_bytes  = 16u * dory2_q4k::gdp_in_stream_bytes((uint32_t)num_states, (uint32_t)L);
        const size_t out_bytes = 16u * dory2_q4k::gdp_out_stream_bytes((uint32_t)num_states, (uint32_t)L);
        const bool do_par = (num_states >= 2 || L >= 4);

#if !defined(FLM_USE_HRX)
        if (ctx_kind >= 0 && ctx_kind < 3 && gdp_sw_ready[ctx_kind]) {
            dory2_q4k::pack_gdp_input(gdp_sw_in[ctx_kind].data(), state_S_ptrs, num_states, L, qn, kn, conv, gv, beta, do_par);
            gdp_sw_in[ctx_kind].sync_to_device_bytes(in_bytes);

            const bool need_cold = (sw_active_ctx != ctx_kind);
            const GdpSwKey key{ctx_kind, (uint32_t)num_states, (uint32_t)L};
            auto& rl_map = need_cold ? gdp_sw_rl_cold : gdp_sw_rl_warm;
            auto it = rl_map.find(key);
            if (it == rl_map.end()) {
                npu_app_manager* mgr = (ctx_kind == GDP_CTX_PF) ? pf_q4k_mgr
                                     : (ctx_kind == GDP_CTX_MVM) ? q4k_mgr : mvm8_mgr;
                qwen3_5vl_launch& sw = (ctx_kind == GDP_CTX_PF) ? sw_pf
                                     : (ctx_kind == GDP_CTX_MVM) ? sw_mvm : sw_mvm8;
                const char* to_sw   = (ctx_kind == GDP_CTX_PF) ? "pf_then_gdp"
                                    : (ctx_kind == GDP_CTX_MVM) ? "mvm_then_gdp" : "mvm8_then_gdp";
                const char* back_sw = (ctx_kind == GDP_CTX_PF) ? "gdp_then_pf"
                                    : (ctx_kind == GDP_CTX_MVM) ? "gdp_then_mvm" : "gdp_then_mvm8";
                auto ait = gdp_sw_apps.find(key);
                if (ait == gdp_sw_apps.end()) {
                    auto app = std::make_unique<npu_app>(mgr->create_app());
                    dory2_q4k::gen_dory2_gdp_seq(app->seq(), (uint32_t)num_states, (uint32_t)L);
                    ait = gdp_sw_apps.emplace(key, std::move(app)).first;
                }
                std::vector<qwen3_5vl_launch::hop> hops(1);
                hops[0].to = to_sw;
                hops[0].runs.push_back(ait->second->create_run(gdp_sw_out[ctx_kind], gdp_sw_in[ctx_kind]));
                it = rl_map.emplace(key, sw.build(mgr, hops, back_sw, need_cold)).first;
            }
            it->second.execute();
            it->second.wait();
            sw_active_ctx = ctx_kind;
            gdp_sw_out[ctx_kind].sync_from_device_bytes(out_bytes);
            dory2_q4k::unpack_gdp_output(gdp_sw_out[ctx_kind].data(), state_S_ptrs, num_states, L, out, do_par);
            return;
        }
#endif
        if (!gdp_mgr) {
            throw std::runtime_error("dory2_npu: dory2_gdp requested without loaded xclbin/switches");
        }
        dory2_q4k::pack_gdp_input(gdp_in_bo.data(), state_S_ptrs, num_states, L, qn, kn, conv, gv, beta, do_par);
        gdp_in_bo.sync_to_device_bytes(in_bytes);
        flm_rt::run& r = get_gdp_run((uint32_t)num_states, (uint32_t)L);
        r.start();
        flm::npu::wait_for_completion(r, "dory2_gdp");
        gdp_out_bo.sync_from_device_bytes(out_bytes);
        dory2_q4k::unpack_gdp_output(gdp_out_bo.data(), state_S_ptrs, num_states, L, out, do_par);
    }

    void run_pf_q4k_raw(int layer_idx, int slot, const float* x, int L, int Din, int Dout, float* dst) {
        for (int r0 = 0; r0 < L; r0 += 512) {
            const int rows = std::min(512, L - r0);
            uint32_t blocks = 0, m = 0, covered = 0;
            flm_rt::run* run = nullptr;
            auto t0 = std::chrono::steady_clock::now();
            run_pf_q4k_chunk_start(layer_idx, slot, x + (size_t)r0 * Din, rows, Din, Dout, blocks, m, covered, run);
            auto t1 = std::chrono::steady_clock::now();
            if (profile_level > 0) prof_mm_pack_ms += ms_between(t0, t1);
            run_pf_q4k_chunk_finish(*run, dst + (size_t)r0 * Dout, rows, Din, Dout, covered);
            if (profile_level > 0) prof_mm_npu_ms += ms_between(t1, std::chrono::steady_clock::now());
        }
    }

    flm_rt::run& get_pf_run(int layer_idx, int slot, uint32_t rp) {
        auto key = std::make_tuple(layer_idx, slot, rp);
        auto it = pf_runs.find(key);
        if (it != pf_runs.end()) return it->second;
        LayerPack& lp = layer_w[layer_idx];
        const size_t w_off = (slot == 0) ? 0 : lp.off_second;
        npu_app& app = get_mm_app(w_off, rp, (uint32_t)lp.din[slot], (uint32_t)lp.dout[slot], lp.bands[slot]);
        auto res = pf_runs.emplace(key, app.create_run(y_bo_pf, x_bo_pf, lp.bo));
        return res.first->second;
    }

    void pack_q4k_m1_x(const float* x, int Din, int Dout, int32_t flags = 0) {
        const int32_t rounds = Dout / 1024;
        const int k_chunks = Din / 3072;
        for (int kc = 0; kc < k_chunks; ++kc) {
            bf16* dst = x_bo_q4k.data() + (size_t)kc * dory2_q4k::Q4K_M1_X_BF16;
            std::memset(dst, 0, dory2_q4k::Q4K_HDR_BYTES);
            int32_t* hdr = reinterpret_cast<int32_t*>(dst);
            hdr[0] = rounds;
            hdr[1] = flags;
            hdr[2] = kc;
            hdr[3] = k_chunks;
            dory2_mm::f32_to_bf16_fast(x + (size_t)kc * 3072,
                                        reinterpret_cast<uint16_t*>(dst + dory2_q4k::Q4K_HDR_BF16), 3072);
        }
        x_bo_q4k.sync_to_device_bytes((size_t)k_chunks * dory2_q4k::Q4K_M1_X_BF16 * sizeof(bf16));
    }

    void unpack_q4k_m1_y(float* dst, int Dout, int k_chunks) {
        y_bo_q4k.sync_from_device_bytes((size_t)k_chunks * (size_t)Dout * sizeof(bf16));
        const uint16_t* yp = reinterpret_cast<const uint16_t*>(y_bo_q4k.data());
        if (k_chunks == 1) {
            dory2_mm::bf16_to_f32_fast(yp, dst, Dout);
        } else {
            const uint16_t* y0 = yp + (size_t)0 * Dout;
            const uint16_t* y1 = yp + (size_t)1 * Dout;
            const uint16_t* y2 = yp + (size_t)2 * Dout;
            const uint16_t* y3 = yp + (size_t)3 * Dout;
            int i = 0;
#if defined(__AVX512F__)
            for (; i + 16 <= Dout; i += 16) {
                __m512 s = _mm512_add_ps(load_bf16_16(y0 + i), load_bf16_16(y1 + i));
                s = _mm512_add_ps(s, load_bf16_16(y2 + i));
                s = _mm512_add_ps(s, load_bf16_16(y3 + i));
                _mm512_storeu_ps(dst + i, s);
            }
#endif
            for (; i < Dout; ++i) dst[i] = bf16f(y0[i]) + bf16f(y1[i]) + bf16f(y2[i]) + bf16f(y3[i]);
        }
    }

    void run_mvm8_raw(flm_rt::run& run, const float* x, int L, int Din, int Dout, int k_chunks, float* dst) {
        const int32_t rounds = Dout / 1024;
        auto t0 = std::chrono::steady_clock::now();
        for (int kc = 0; kc < k_chunks; ++kc) {
            dory2_q4k::pack_x_mvm8_chunk(x_bo_mvm8.data() + (size_t)kc * dory2_q4k::Q4K_M8_CHUNK_BYTES,
                                         x, L, Din, kc * 3072, rounds);
        }
        x_bo_mvm8.sync_to_device_bytes((size_t)k_chunks * dory2_q4k::Q4K_M8_CHUNK_BYTES);
        auto t1 = std::chrono::steady_clock::now();
        if (profile_level > 0) prof_mm_pack_ms += ms_between(t0, t1);
        run.start();
        flm::npu::wait_for_completion(run, "dory2_mvm8");
        const size_t y_chunk_elems = (size_t)rounds * 8192;
        y_bo_mvm8.sync_from_device_bytes((size_t)k_chunks * y_chunk_elems * sizeof(bf16));
        const uint16_t* yp = reinterpret_cast<const uint16_t*>(y_bo_mvm8.data());
        for (int kc = 0; kc < k_chunks; ++kc) {
            dory2_q4k::unpack_y_mvm8(yp + (size_t)kc * y_chunk_elems, dst, L, Dout, kc > 0);
        }
        if (profile_level > 0) prof_mm_npu_ms += ms_between(t1, std::chrono::steady_clock::now());
    }

    struct PendingMM {
        flm_rt::run* run = nullptr;
        buffer<bf16>* y_bo = nullptr;
        int rows = 0;
        int Dout = 0;
        int k_chunks = 1;
        bool is_q4k_m1 = false;
        bool is_pf_q4k = false;
        int Din = 0;
        uint32_t pf_covered = 0;
        float* dst = nullptr;
        std::chrono::steady_clock::time_point t_start;
        bool active = false;
    };

    PendingMM mm_q80_start_single(int layer_idx, int slot, const float* x, int L, float* dst) {
        LayerPack& lp = layer_w[layer_idx];
        const int Din = lp.din[slot];
        const int Dout = lp.dout[slot];
        auto t0 = std::chrono::steady_clock::now();
        PendingMM pm;
        pm.rows = L;
        pm.Din = Din;
        pm.Dout = Dout;
        pm.dst = dst;
        if (L == 1 && use_npu_q4k) {
            pm.is_q4k_m1 = true;
            pm.k_chunks = (int)lp.q4k_kchunks[slot];
            pack_q4k_m1_x(x, Din, Dout);
            pm.run = &lp.q4k_run[slot];
            pm.y_bo = &y_bo_q4k;
            auto t1 = std::chrono::steady_clock::now();
            if (profile_level > 0) prof_mm_pack_ms += ms_between(t0, t1);
            pm.t_start = t1;
            pm.run->start();
            pm.active = true;
            return pm;
        } else if (use_npu_pf_q4k && L >= prefill_q4k_min_L && L <= 512) {
            pm.is_pf_q4k = true;
            uint32_t blocks = 0, m = 0;
            run_pf_q4k_chunk_start(layer_idx, slot, x, L, Din, Dout, blocks, m, pm.pf_covered, pm.run);
            auto t1 = std::chrono::steady_clock::now();
            if (profile_level > 0) prof_mm_pack_ms += ms_between(t0, t1);
            pm.t_start = t1;
            pm.active = true;
            return pm;
        } else if (L == 1 && use_npu_mvm) {
            dory2_mm::f32_to_bf16_fast(x, reinterpret_cast<uint16_t*>(x_bo_mvm.data()), Din);
            x_bo_mvm.sync_to_device_bytes((size_t)Din * sizeof(bf16));
            pm.run = &lp.mvm_run[slot];
            pm.y_bo = &y_bo_mvm;
        } else if (L == 1) {
            const uint32_t nb = lp.nb_dec[slot];
            dory2_mm::pack_x_row0_rne(x_bo_dec.data(), x, (uint32_t)Din, nb);
            x_bo_dec.sync_to_device_bytes(dory2_mm::pack_x_row0_sync_bytes((uint32_t)Din, nb));
            pm.run = &lp.dec_run[slot];
            pm.y_bo = &y_bo_dec;
        } else {
            const uint32_t nb = dory2_mm::mix_nb((uint32_t)L, (uint32_t)Dout);
            const uint32_t rp = dory2_mm::mix_rows_padded((uint32_t)L, (uint32_t)Dout);
            const size_t x_bytes = (size_t)rp * (size_t)Din * 9 / 8;
            dory2_mm::pack_x_rne(x_bo_pf.data(), x, L, rp, (uint32_t)Din, nb);
            x_bo_pf.sync_to_device_bytes(x_bytes);
            pm.run = &get_pf_run(layer_idx, slot, rp);
            pm.y_bo = &y_bo_pf;
        }
        auto t1 = std::chrono::steady_clock::now();
        if (profile_level > 0) prof_mm_pack_ms += ms_between(t0, t1);
        pm.t_start = t1;
        pm.run->start();
        pm.active = true;
        return pm;
    }

    void mm_q80_finish(PendingMM& pm) {
        if (!pm.active) return;
        if (pm.is_pf_q4k) {
            run_pf_q4k_chunk_finish(*pm.run, pm.dst, pm.rows, pm.Din, pm.Dout, pm.pf_covered);
            if (profile_level > 0) prof_mm_npu_ms += ms_between(pm.t_start, std::chrono::steady_clock::now());
            pm.active = false;
            return;
        }
        flm::npu::wait_for_completion(*pm.run, "dory2_mm");
        if (pm.is_q4k_m1) {
            unpack_q4k_m1_y(pm.dst, pm.Dout, pm.k_chunks);
            if (profile_level > 0) prof_mm_npu_ms += ms_between(pm.t_start, std::chrono::steady_clock::now());
            pm.active = false;
            return;
        }
        pm.y_bo->sync_from_device_bytes((size_t)pm.rows * (size_t)pm.Dout * sizeof(bf16));
        auto t2 = std::chrono::steady_clock::now();
        const uint16_t* yp = reinterpret_cast<const uint16_t*>(pm.y_bo->data());
        dory2_mm::bf16_to_f32_fast(yp, pm.dst, pm.rows * pm.Dout);
        if (profile_level > 0) prof_mm_npu_ms += ms_between(pm.t_start, t2);
        pm.active = false;
    }

    void mm_layer(int layer_idx, int slot, const float* x, int L, std::vector<float>& y, bool allow_npu) {
        LayerPack& lp = layer_w[layer_idx];
        const int Din = lp.din[slot];
        const int Dout = lp.dout[slot];
        const size_t w_off = (slot == 0) ? 0 : lp.off_second;
        y.resize((size_t)L * (size_t)Dout);
        if (!allow_npu) {
            auto t0 = std::chrono::steady_clock::now();
            if (use_npu_q4k) {
                dory2_q4k::linear_q4k_from_blocks(lp.bo.data() + w_off, x, L, Din, y.data(), Dout);
            } else {
                dory2_mm::linear_mix_from_units(lp.bo.data() + w_off, lp.bands[slot], x, L, Din, y.data());
            }
            if (profile_level > 0) prof_mm_cpu_ms += ms_between(t0, std::chrono::steady_clock::now());
            return;
        }
        if (L > 1 && use_npu_q4k) {
            if (use_npu_pf_q4k && L >= prefill_q4k_min_L) {
                run_pf_q4k_raw(layer_idx, slot, x, L, Din, Dout, y.data());
            } else if (use_npu_mvm8) {
                for (int r0 = 0; r0 < L; r0 += 8) {
                    const int rows = std::min(8, L - r0);
                    run_mvm8_raw(lp.mvm8_run[slot], x + (size_t)r0 * Din, rows, Din, Dout,
                                 (int)lp.q4k_kchunks[slot], y.data() + (size_t)r0 * Dout);
                }
            } else {
                for (int r0 = 0; r0 < L; ++r0) {
                    PendingMM pm = mm_q80_start_single(layer_idx, slot, x + (size_t)r0 * Din, 1, y.data() + (size_t)r0 * Dout);
                    mm_q80_finish(pm);
                }
            }
            return;
        }
        if (L <= NPU_MM_CHUNK) {
            PendingMM pm = mm_q80_start_single(layer_idx, slot, x, L, y.data());
            mm_q80_finish(pm);
            return;
        }
        for (int r0 = 0; r0 < L; r0 += NPU_MM_CHUNK) {
            const int rows = std::min(NPU_MM_CHUNK, L - r0);
            PendingMM pm = mm_q80_start_single(layer_idx, slot, x + (size_t)r0 * Din, rows, y.data() + (size_t)r0 * Dout);
            mm_q80_finish(pm);
        }
    }

    void mm_lmhead_batch(const float* x, int L, std::vector<float>& y, bool allow_npu) {
        y.resize((size_t)L * VOCAB);
        if (!allow_npu) {
            auto t0 = std::chrono::steady_clock::now();
            if (use_npu_q4k) {
                dory2_q4k::linear_q4k_from_blocks(lm_head_bo.data(), x, L, H, y.data(), VOCAB);
            } else {
                dory2_mm::linear_mix_from_units(lm_head_bo.data(), lm_head_bands, x, L, H, y.data());
            }
            if (profile_level > 0) prof_mm_cpu_ms += ms_between(t0, std::chrono::steady_clock::now());
            return;
        }
        if (L > 1 && use_npu_mvm8) {
            for (int r0 = 0; r0 < L; r0 += 8) {
                const int rows = std::min(8, L - r0);
                run_mvm8_raw(mvm8_run_lmhead, x + (size_t)r0 * H, rows, H, VOCAB, 1, y.data() + (size_t)r0 * VOCAB);
            }
            return;
        }
        for (int r0 = 0; r0 < L; ++r0) {
            const float* xr = x + (size_t)r0 * H;
            float* yr = y.data() + (size_t)r0 * VOCAB;
            auto t0 = std::chrono::steady_clock::now();
            flm_rt::run* run = nullptr;
            buffer<bf16>* y_bo = nullptr;
            if (use_npu_q4k) {
                pack_q4k_m1_x(xr, H, VOCAB);
                auto t1 = std::chrono::steady_clock::now();
                q4k_run_lmhead.start();
                flm::npu::wait_for_completion(q4k_run_lmhead, "dory2_lmhead_q4k");
                unpack_q4k_m1_y(yr, VOCAB, 1);
                if (profile_level > 0) {
                    prof_mm_pack_ms += ms_between(t0, t1);
                    prof_mm_npu_ms += ms_between(t1, std::chrono::steady_clock::now());
                }
                continue;
            }
            if (use_npu_mvm) {
                dory2_mm::f32_to_bf16_fast(xr, reinterpret_cast<uint16_t*>(x_bo_mvm.data()), H);
                x_bo_mvm.sync_to_device_bytes((size_t)H * sizeof(bf16));
                run = &mvm_run_lmhead;
                y_bo = &y_bo_mvm;
            } else {
                dory2_mm::pack_x_row0_rne(x_bo_dec.data(), xr, (uint32_t)H, lmhead_nb_dec);
                x_bo_dec.sync_to_device_bytes(dory2_mm::pack_x_row0_sync_bytes((uint32_t)H, lmhead_nb_dec));
                run = &dec_run_lmhead;
                y_bo = &y_bo_dec;
            }
            auto t1 = std::chrono::steady_clock::now();
            run->start();
            flm::npu::wait_for_completion(*run, "dory2_lmhead");
            y_bo->sync_from_device_bytes((size_t)VOCAB * sizeof(bf16));
            auto t2 = std::chrono::steady_clock::now();
            dory2_mm::bf16_to_f32_fast(reinterpret_cast<const uint16_t*>(y_bo->data()), yr, VOCAB);
            if (profile_level > 0) {
                prof_mm_pack_ms += ms_between(t0, t1);
                prof_mm_npu_ms += ms_between(t1, t2);
            }
        }
    }

    void mm_lmhead(const float* x, std::vector<float>& y, bool allow_npu) {
        mm_lmhead_batch(x, 1, y, allow_npu);
    }

    void mm_state_update(const float* x, int L, std::vector<float>& y, bool allow_npu) {
        y.resize((size_t)L * H);
        if (allow_npu && use_npu_q4k) {
            if (L == 1) {
                auto t0 = std::chrono::steady_clock::now();
                pack_q4k_m1_x(x, H, H);
                auto t1 = std::chrono::steady_clock::now();
                q4k_run_su.start();
                flm::npu::wait_for_completion(q4k_run_su, "dory2_su_q4k");
                unpack_q4k_m1_y(y.data(), H, 1);
                if (profile_level > 0) {
                    prof_mm_pack_ms += ms_between(t0, t1);
                    prof_mm_npu_ms += ms_between(t1, std::chrono::steady_clock::now());
                }
            } else if (use_npu_pf_q4k && L >= prefill_q4k_min_L) {
                run_pf_q4k_raw(-1, 0, x, L, H, H, y.data());
            } else if (use_npu_mvm8) {
                for (int r0 = 0; r0 < L; r0 += 8) {
                    const int rows = std::min(8, L - r0);
                    run_mvm8_raw(mvm8_run_su, x + (size_t)r0 * H, rows, H, H, 1, y.data() + (size_t)r0 * H);
                }
            } else {
                for (int r0 = 0; r0 < L; ++r0) {
                    pack_q4k_m1_x(x + (size_t)r0 * H, H, H);
                    q4k_run_su.start();
                    flm::npu::wait_for_completion(q4k_run_su, "dory2_su_q4k");
                    unpack_q4k_m1_y(y.data() + (size_t)r0 * H, H, 1);
                }
            }
            const float* sb = state_update_bias.data();
            for (int l = 0; l < L; ++l) {
                float* yr = y.data() + (size_t)l * H;
                for (int z = 0; z < H; ++z) yr[z] += sb[z];
            }
            return;
        }
        dory2_mm::linear_bf16_avx512(state_update_w, state_update_bias.data(), x, L, H, H, y.data());
    }

    // ---- single-token host helpers (for load_weights + FLM_DORY2_HOST=1) ---
    std::vector<float> linear_q80(const std::vector<float>& x, const std::string& n, int R, int C) const {
        const bytes& b = raw(n);
        const uint8_t* base = b.data();
        const int P = R / 32, U = C / 256;
        std::vector<float> y((size_t)R);
        dory2_pool::parallel_for(P, [&](int p) {
            float acc[32] = {0};
            for (int u = 0; u < U; ++u) {
                const uint8_t* blk = base + ((size_t)p * U + u) * 8704;
                const uint16_t* s16 = (const uint16_t*)blk;
                const int8_t* q = (const int8_t*)(blk + 512);
                for (int g = 0; g < 8; ++g) {
                    const int c0 = u * 256 + g * 32;
                    for (int r = 0; r < 32; ++r) {
                        float dot = 0;
                        const int8_t* qc = q + (g * 32) * 32 + r;
                        for (int cc = 0; cc < 32; ++cc) dot += x[c0 + cc] * (float)qc[cc * 32];
                        acc[r] += dot * bf16f(s16[g * 32 + r]);
                    }
                }
            }
            for (int r = 0; r < 32; ++r) y[(size_t)p * 32 + r] = acc[r];
        });
        return y;
    }

    std::vector<float> linear_bf16(const std::vector<float>& x, const std::string& n, int R, int C) const {
        const bytes& b = raw(n);
        const uint16_t* ww = (const uint16_t*)b.data();
        std::vector<float> y((size_t)R);
        dory2_pool::parallel_for(R, [&](int r) {
            const uint16_t* row = ww + (size_t)r * C;
            double acc = 0;
            for (int c = 0; c < C; ++c) acc += (double)x[c] * bf16f(row[c]);
            y[(size_t)r] = (float)acc;
        });
        return y;
    }

    std::vector<float> lin(const std::vector<float>& x, const std::string& n, int R, int C) const {
        return is_q8(n) ? linear_q80(x, n, R, C) : linear_bf16(x, n, R, C);
    }
    std::vector<float> linb(const std::vector<float>& x, const std::string& Wn, const std::string& Bn, int R, int C) const {
        std::vector<float> y = lin(x, Wn, R, C);
        std::vector<float> b = bfvec(Bn);
        for (int i = 0; i < R; ++i) y[i] += b[i];
        return y;
    }
    void rms_inplace(std::vector<float>& x, const std::string& wn, float eps) const {
        std::vector<float> wt = bfvec(wn);
        rms_inplace_ptr(x.data(), (int)x.size(), wt.data(), eps);
    }

    std::vector<float> make_cond(float progress, float budget) const {
        const int half = N_COND / 2;
        float freq[128];
        for (int i = 0; i < half; ++i) freq[i] = std::exp(-std::log(100.f) / half * i);
        std::vector<float> in(2 * N_COND);
        for (int i = 0; i < half; ++i) {
            const float a = 100.f * progress * freq[i];
            in[i] = std::cos(a);
            in[half + i] = std::sin(a);
        }
        for (int i = 0; i < half; ++i) {
            const float a = 100.f * budget * freq[i];
            in[N_COND + i] = std::cos(a);
            in[N_COND + half + i] = std::sin(a);
        }
        std::vector<float> h = linb(in, "model.loop_conditioner.mlp.0.weight",
                                    "model.loop_conditioner.mlp.0.bias", N_COND, 2 * N_COND);
        for (auto& v : h) v = siluf(v);
        return linb(h, "model.loop_conditioner.mlp.2.weight",
                    "model.loop_conditioner.mlp.2.bias", N_COND, N_COND);
    }

    // ---- KV / GDP state helpers --------------------------------------------
    int attn_id(int i, int k) const {
        if (i == 5) return 0;
        if (i == 12) return 1;
        if (i == 42) return 2;
        int base = (i == 19) ? 0 : (i == 26) ? 1 : 2;
        return 3 + base * 4 + k;
    }
    KV& get_kv(int id) {
        if ((int)kv.size() <= id) kv.resize(15);
        KV& c = kv[id];
        if (!c.init) ensure_kv_cap(c, std::max(ctx + 1, 1024), MAX_L);
        return c;
    }
    GdpState& gdp_state(int i, int k) {
        auto& vec = gst[i];
        if (vec.empty()) {
            const int n = (i >= N_IN && i < N_IN + N_REC) ? 4 : 1;
            for (int j = 0; j < n; ++j) vec.push_back(std::make_unique<GdpState>());
        }
        return *vec[(i >= N_IN && i < N_IN + N_REC) ? k : 0];
    }

    // ---- Batched NPU path (AVX-512 glue + async overlap) -------------------
    void attn_batch(int i, int k, std::vector<float>& x, int L, int start_pos, bool allow_npu) {
        constexpr int QDIM = N_HEAD * HEAD_DIM;
        constexpr int KDIM = N_HEAD_KV * HEAD_DIM;
        constexpr int QKV_DIM = QDIM + 2 * KDIM;
        mm_layer(i, 0, x.data(), L, s_qkv, allow_npu);

        auto t0 = std::chrono::steady_clock::now();
        KV& c = get_kv(attn_id(i, k));
        ensure_kv_cap(c, start_pos + L, MAX_L);
        uint16_t* ck16 = c.k.data();
        uint16_t* cv16 = c.v.data();
        for (int t = 0; t < L; ++t) {
            const float* ksrc = s_qkv.data() + (size_t)t * QKV_DIM + QDIM;
            const float* vsrc = ksrc + KDIM;
            const size_t dst_off = (size_t)(start_pos + t) * KDIM;
            dory2_mm::f32_to_bf16_fast(ksrc, ck16 + dst_off, KDIM);
            dory2_mm::f32_to_bf16_fast(vsrc, cv16 + dst_off, KDIM);
        }
        constexpr int rep = N_HEAD / N_HEAD_KV;
        static_assert(rep == 3, "attn_batch GQA group-shared kernel expects rep == 3");
        s_att.resize((size_t)L * QDIM);

        const bool try_npu_attn = allow_npu && use_npu_attn && L >= attn_npu_min_L &&
                                  (start_pos % 128 == 0) && L <= 512;
        if (try_npu_attn) {
            const uint32_t L_pad = ((uint32_t)L + 127u) & ~127u;
            const uint32_t L_end_pad = (uint32_t)start_pos + L_pad;
            const uint32_t total_kv_rows = (uint32_t)(start_pos + L);
            if ((int)L_end_pad > attn_kv_cap) {
                const int new_cap = (int)(((L_end_pad + 1023u) / 1024u) * 1024u);
                attn_kv_bo = attn_io_app->create_bo_buffer<bf16>((size_t)new_cap * 2048u);
                attn_kv_cap = new_cap;
            }
            const size_t slab = (size_t)L_end_pad * 512u;
            uint16_t* kv_dst = reinterpret_cast<uint16_t*>(attn_kv_bo.data());
            uint16_t* k03 = kv_dst;
            uint16_t* k47 = kv_dst + slab;
            uint16_t* v03 = kv_dst + slab * 2u;
            uint16_t* v47 = kv_dst + slab * 3u;
            dory2_pool::parallel_for((int)total_kv_rows, [&](int u) {
                const size_t src = (size_t)u * KDIM;
                const size_t dst = (size_t)u * 512u;
                std::memcpy(k03 + dst, ck16 + src, 512u * sizeof(uint16_t));
                std::memcpy(k47 + dst, ck16 + src + 512u, 512u * sizeof(uint16_t));
                std::memcpy(v03 + dst, cv16 + src, 512u * sizeof(uint16_t));
                std::memcpy(v47 + dst, cv16 + src + 512u, 512u * sizeof(uint16_t));
            }, total_kv_rows >= 128u);
            if (L_end_pad > total_kv_rows) {
                const size_t pad_bytes = (size_t)(L_end_pad - total_kv_rows) * 512u * sizeof(uint16_t);
                const size_t pad_off = (size_t)total_kv_rows * 512u;
                std::memset(k03 + pad_off, 0, pad_bytes);
                std::memset(k47 + pad_off, 0, pad_bytes);
                std::memset(v03 + pad_off, 0, pad_bytes);
                std::memset(v47 + pad_off, 0, pad_bytes);
            }
            attn_kv_bo.sync_to_device_bytes((size_t)L_end_pad * 2048u * sizeof(bf16));

            uint16_t* q_dst = reinterpret_cast<uint16_t*>(attn_q_bo.data());
            dory2_pool::parallel_for(L, [&](int t) {
                dory2_mm::f32_to_bf16_fast(s_qkv.data() + (size_t)t * QKV_DIM, q_dst + (size_t)t * QDIM, QDIM);
            }, L >= 32);
            if (L_pad > (uint32_t)L) {
                std::memset(q_dst + (size_t)L * QDIM, 0, (size_t)(L_pad - (uint32_t)L) * QDIM * sizeof(uint16_t));
            }
            attn_q_bo.sync_to_device_bytes((size_t)L_pad * QDIM * sizeof(bf16));

            const AttnKey akey{(uint32_t)start_pos, L_end_pad, L_end_pad};
            auto ait = attn_apps.find(akey);
            if (ait == attn_apps.end()) {
                auto app = std::make_unique<npu_app>(attn_mgr->create_app());
                dory2_q4k::gen_dory2_attn_pf_seq(app->seq(), (uint32_t)start_pos, L_end_pad, L_end_pad);
                ait = attn_apps.emplace(akey, std::move(app)).first;
            }
            (*ait->second)(attn_y_bo, attn_q_bo, attn_kv_bo);
            attn_y_bo.sync_from_device_bytes((size_t)L * QDIM * sizeof(bf16));
            const uint16_t* y_src = reinterpret_cast<const uint16_t*>(attn_y_bo.data());
            dory2_pool::parallel_for(L, [&](int t) {
                dory2_mm::bf16_to_f32_fast(y_src + (size_t)t * QDIM, s_att.data() + (size_t)t * QDIM, QDIM);
            }, L >= 32);
            if (profile_level > 0) prof_attn_ms += ms_between(t0, std::chrono::steady_clock::now());
            if (!dump_awq_path.empty()) accum_awq(awq_acc[i].sum1, awq_acc[i].n1, s_att.data(), L, QDIM);
            if (use_awq && !awq_inv_slot1[i].empty()) scale_rows_inplace(s_att.data(), L, QDIM, awq_inv_slot1[i].data());
            mm_layer(i, 1, s_att.data(), L, x, allow_npu);
            return;
        }

        const float sc = 1.f / std::sqrt((float)HEAD_DIM);
        const size_t stride = (size_t)(start_pos + L);
        dory2_pool::parallel_for(N_HEAD_KV, [&](int hk) {
            const int h_base = hk * rep;
            std::vector<float> scores((size_t)rep * stride);
            float* s0 = scores.data();
            float* s1 = s0 + stride;
            float* s2 = s1 + stride;
            for (int t = 0; t < L; ++t) {
                const int end_u = start_pos + t;
                const float* qrow = s_qkv.data() + (size_t)t * QKV_DIM + (size_t)h_base * HEAD_DIM;
                const float* qh0 = qrow;
                const float* qh1 = qrow + HEAD_DIM;
                const float* qh2 = qrow + 2 * HEAD_DIM;
                float mx0 = -1e30f, mx1 = -1e30f, mx2 = -1e30f;
#if defined(__AVX512F__)
                const __m512 q0_0 = _mm512_loadu_ps(qh0 + 0),  q0_1 = _mm512_loadu_ps(qh0 + 16);
                const __m512 q0_2 = _mm512_loadu_ps(qh0 + 32), q0_3 = _mm512_loadu_ps(qh0 + 48);
                const __m512 q0_4 = _mm512_loadu_ps(qh0 + 64), q0_5 = _mm512_loadu_ps(qh0 + 80);
                const __m512 q0_6 = _mm512_loadu_ps(qh0 + 96), q0_7 = _mm512_loadu_ps(qh0 + 112);

                const __m512 q1_0 = _mm512_loadu_ps(qh1 + 0),  q1_1 = _mm512_loadu_ps(qh1 + 16);
                const __m512 q1_2 = _mm512_loadu_ps(qh1 + 32), q1_3 = _mm512_loadu_ps(qh1 + 48);
                const __m512 q1_4 = _mm512_loadu_ps(qh1 + 64), q1_5 = _mm512_loadu_ps(qh1 + 80);
                const __m512 q1_6 = _mm512_loadu_ps(qh1 + 96), q1_7 = _mm512_loadu_ps(qh1 + 112);

                const __m512 q2_0 = _mm512_loadu_ps(qh2 + 0),  q2_1 = _mm512_loadu_ps(qh2 + 16);
                const __m512 q2_2 = _mm512_loadu_ps(qh2 + 32), q2_3 = _mm512_loadu_ps(qh2 + 48);
                const __m512 q2_4 = _mm512_loadu_ps(qh2 + 64), q2_5 = _mm512_loadu_ps(qh2 + 80);
                const __m512 q2_6 = _mm512_loadu_ps(qh2 + 96), q2_7 = _mm512_loadu_ps(qh2 + 112);

                for (int u = 0; u <= end_u; ++u) {
                    const uint16_t* ku = ck16 + (size_t)u * KDIM + (size_t)hk * HEAD_DIM;
                    const __m512 k0 = load_bf16_16(ku + 0);
                    const __m512 k1 = load_bf16_16(ku + 16);
                    const __m512 k2 = load_bf16_16(ku + 32);
                    const __m512 k3 = load_bf16_16(ku + 48);
                    __m512 a0 = _mm512_mul_ps(q0_0, k0);
                    __m512 a1 = _mm512_mul_ps(q1_0, k0);
                    __m512 a2 = _mm512_mul_ps(q2_0, k0);
                    a0 = _mm512_fmadd_ps(q0_1, k1, a0); a1 = _mm512_fmadd_ps(q1_1, k1, a1); a2 = _mm512_fmadd_ps(q2_1, k1, a2);
                    a0 = _mm512_fmadd_ps(q0_2, k2, a0); a1 = _mm512_fmadd_ps(q1_2, k2, a1); a2 = _mm512_fmadd_ps(q2_2, k2, a2);
                    a0 = _mm512_fmadd_ps(q0_3, k3, a0); a1 = _mm512_fmadd_ps(q1_3, k3, a1); a2 = _mm512_fmadd_ps(q2_3, k3, a2);
                    const __m512 k4 = load_bf16_16(ku + 64);
                    const __m512 k5 = load_bf16_16(ku + 80);
                    const __m512 k6 = load_bf16_16(ku + 96);
                    const __m512 k7 = load_bf16_16(ku + 112);
                    a0 = _mm512_fmadd_ps(q0_4, k4, a0); a1 = _mm512_fmadd_ps(q1_4, k4, a1); a2 = _mm512_fmadd_ps(q2_4, k4, a2);
                    a0 = _mm512_fmadd_ps(q0_5, k5, a0); a1 = _mm512_fmadd_ps(q1_5, k5, a1); a2 = _mm512_fmadd_ps(q2_5, k5, a2);
                    a0 = _mm512_fmadd_ps(q0_6, k6, a0); a1 = _mm512_fmadd_ps(q1_6, k6, a1); a2 = _mm512_fmadd_ps(q2_6, k6, a2);
                    a0 = _mm512_fmadd_ps(q0_7, k7, a0); a1 = _mm512_fmadd_ps(q1_7, k7, a1); a2 = _mm512_fmadd_ps(q2_7, k7, a2);
                    const float d0 = _mm512_reduce_add_ps(a0) * sc;
                    const float d1 = _mm512_reduce_add_ps(a1) * sc;
                    const float d2 = _mm512_reduce_add_ps(a2) * sc;
                    s0[u] = d0; if (d0 > mx0) mx0 = d0;
                    s1[u] = d1; if (d1 > mx1) mx1 = d1;
                    s2[u] = d2; if (d2 > mx2) mx2 = d2;
                }
#else
                for (int u = 0; u <= end_u; ++u) {
                    const uint16_t* ku = ck16 + (size_t)u * KDIM + (size_t)hk * HEAD_DIM;
                    float d0 = 0.f, d1 = 0.f, d2 = 0.f;
                    for (int z = 0; z < HEAD_DIM; ++z) {
                        const float kz = bf16f(ku[z]);
                        d0 += qh0[z] * kz;
                        d1 += qh1[z] * kz;
                        d2 += qh2[z] * kz;
                    }
                    d0 *= sc; d1 *= sc; d2 *= sc;
                    s0[u] = d0; if (d0 > mx0) mx0 = d0;
                    s1[u] = d1; if (d1 > mx1) mx1 = d1;
                    s2[u] = d2; if (d2 > mx2) mx2 = d2;
                }
#endif
                float sum0 = 0.f, sum1 = 0.f, sum2 = 0.f;
                for (int u = 0; u <= end_u; ++u) {
                    const float e0 = std::exp(s0[u] - mx0); s0[u] = e0; sum0 += e0;
                    const float e1 = std::exp(s1[u] - mx1); s1[u] = e1; sum1 += e1;
                    const float e2 = std::exp(s2[u] - mx2); s2[u] = e2; sum2 += e2;
                }
                const float inv0 = 1.f / sum0, inv1 = 1.f / sum1, inv2 = 1.f / sum2;
                float* orow = s_att.data() + (size_t)t * QDIM + (size_t)h_base * HEAD_DIM;
                float* oh0 = orow;
                float* oh1 = orow + HEAD_DIM;
                float* oh2 = orow + 2 * HEAD_DIM;
#if defined(__AVX512F__)
                __m512 o0_0 = _mm512_setzero_ps(), o0_1 = _mm512_setzero_ps(), o0_2 = _mm512_setzero_ps(), o0_3 = _mm512_setzero_ps();
                __m512 o0_4 = _mm512_setzero_ps(), o0_5 = _mm512_setzero_ps(), o0_6 = _mm512_setzero_ps(), o0_7 = _mm512_setzero_ps();
                __m512 o1_0 = _mm512_setzero_ps(), o1_1 = _mm512_setzero_ps(), o1_2 = _mm512_setzero_ps(), o1_3 = _mm512_setzero_ps();
                __m512 o1_4 = _mm512_setzero_ps(), o1_5 = _mm512_setzero_ps(), o1_6 = _mm512_setzero_ps(), o1_7 = _mm512_setzero_ps();
                __m512 o2_0 = _mm512_setzero_ps(), o2_1 = _mm512_setzero_ps(), o2_2 = _mm512_setzero_ps(), o2_3 = _mm512_setzero_ps();
                __m512 o2_4 = _mm512_setzero_ps(), o2_5 = _mm512_setzero_ps(), o2_6 = _mm512_setzero_ps(), o2_7 = _mm512_setzero_ps();
                for (int u = 0; u <= end_u; ++u) {
                    const __m512 w0 = _mm512_set1_ps(s0[u] * inv0);
                    const __m512 w1 = _mm512_set1_ps(s1[u] * inv1);
                    const __m512 w2 = _mm512_set1_ps(s2[u] * inv2);
                    const uint16_t* vu = cv16 + (size_t)u * KDIM + (size_t)hk * HEAD_DIM;
                    __m512 v = load_bf16_16(vu + 0);
                    o0_0 = _mm512_fmadd_ps(w0, v, o0_0); o1_0 = _mm512_fmadd_ps(w1, v, o1_0); o2_0 = _mm512_fmadd_ps(w2, v, o2_0);
                    v = load_bf16_16(vu + 16);
                    o0_1 = _mm512_fmadd_ps(w0, v, o0_1); o1_1 = _mm512_fmadd_ps(w1, v, o1_1); o2_1 = _mm512_fmadd_ps(w2, v, o2_1);
                    v = load_bf16_16(vu + 32);
                    o0_2 = _mm512_fmadd_ps(w0, v, o0_2); o1_2 = _mm512_fmadd_ps(w1, v, o1_2); o2_2 = _mm512_fmadd_ps(w2, v, o2_2);
                    v = load_bf16_16(vu + 48);
                    o0_3 = _mm512_fmadd_ps(w0, v, o0_3); o1_3 = _mm512_fmadd_ps(w1, v, o1_3); o2_3 = _mm512_fmadd_ps(w2, v, o2_3);
                    v = load_bf16_16(vu + 64);
                    o0_4 = _mm512_fmadd_ps(w0, v, o0_4); o1_4 = _mm512_fmadd_ps(w1, v, o1_4); o2_4 = _mm512_fmadd_ps(w2, v, o2_4);
                    v = load_bf16_16(vu + 80);
                    o0_5 = _mm512_fmadd_ps(w0, v, o0_5); o1_5 = _mm512_fmadd_ps(w1, v, o1_5); o2_5 = _mm512_fmadd_ps(w2, v, o2_5);
                    v = load_bf16_16(vu + 96);
                    o0_6 = _mm512_fmadd_ps(w0, v, o0_6); o1_6 = _mm512_fmadd_ps(w1, v, o1_6); o2_6 = _mm512_fmadd_ps(w2, v, o2_6);
                    v = load_bf16_16(vu + 112);
                    o0_7 = _mm512_fmadd_ps(w0, v, o0_7); o1_7 = _mm512_fmadd_ps(w1, v, o1_7); o2_7 = _mm512_fmadd_ps(w2, v, o2_7);
                }
                _mm512_storeu_ps(oh0 + 0, o0_0);  _mm512_storeu_ps(oh0 + 16, o0_1);  _mm512_storeu_ps(oh0 + 32, o0_2);  _mm512_storeu_ps(oh0 + 48, o0_3);
                _mm512_storeu_ps(oh0 + 64, o0_4); _mm512_storeu_ps(oh0 + 80, o0_5);  _mm512_storeu_ps(oh0 + 96, o0_6);  _mm512_storeu_ps(oh0 + 112, o0_7);
                _mm512_storeu_ps(oh1 + 0, o1_0);  _mm512_storeu_ps(oh1 + 16, o1_1);  _mm512_storeu_ps(oh1 + 32, o1_2);  _mm512_storeu_ps(oh1 + 48, o1_3);
                _mm512_storeu_ps(oh1 + 64, o1_4); _mm512_storeu_ps(oh1 + 80, o1_5);  _mm512_storeu_ps(oh1 + 96, o1_6);  _mm512_storeu_ps(oh1 + 112, o1_7);
                _mm512_storeu_ps(oh2 + 0, o2_0);  _mm512_storeu_ps(oh2 + 16, o2_1);  _mm512_storeu_ps(oh2 + 32, o2_2);  _mm512_storeu_ps(oh2 + 48, o2_3);
                _mm512_storeu_ps(oh2 + 64, o2_4); _mm512_storeu_ps(oh2 + 80, o2_5);  _mm512_storeu_ps(oh2 + 96, o2_6);  _mm512_storeu_ps(oh2 + 112, o2_7);
#else
                std::memset(oh0, 0, sizeof(float) * HEAD_DIM);
                std::memset(oh1, 0, sizeof(float) * HEAD_DIM);
                std::memset(oh2, 0, sizeof(float) * HEAD_DIM);
                for (int u = 0; u <= end_u; ++u) {
                    const uint16_t* vu = cv16 + (size_t)u * KDIM + (size_t)hk * HEAD_DIM;
                    const float w0 = s0[u] * inv0, w1 = s1[u] * inv1, w2 = s2[u] * inv2;
                    for (int z = 0; z < HEAD_DIM; ++z) {
                        const float vz = bf16f(vu[z]);
                        oh0[z] += w0 * vz;
                        oh1[z] += w1 * vz;
                        oh2[z] += w2 * vz;
                    }
                }
#endif
            }
        }, L >= 2 || start_pos >= 64);
        if (profile_level > 0) prof_attn_ms += ms_between(t0, std::chrono::steady_clock::now());

        if (!dump_awq_path.empty()) accum_awq(awq_acc[i].sum1, awq_acc[i].n1, s_att.data(), L, QDIM);
        if (use_awq && !awq_inv_slot1[i].empty()) scale_rows_inplace(s_att.data(), L, QDIM, awq_inv_slot1[i].data());
        mm_layer(i, 1, s_att.data(), L, x, allow_npu);
    }

    void gdp_batch(int i, int k, std::vector<float>& x, int L, bool allow_npu) {
        constexpr int VKQZ_DIM = CD + VD;  // 11264 + 3072 = 14336
        const LayerHost& Hw = lh[i];
        s_vkqz.resize((size_t)L * VKQZ_DIM);

        // 1) Launch VKQZ asynchronously on NPU (overlap a_proj + b_proj on CPU for M=1 and wide prefill!)
        PendingMM pm;
        const bool async_npu = allow_npu && (use_npu_q4k ? (L == 1 || (use_npu_pf_q4k && L >= prefill_q4k_min_L && L <= 512))
                                                         : (L <= NPU_MM_CHUNK));
        if (async_npu) {
            pm = mm_q80_start_single(i, 0, x.data(), L, s_vkqz.data());
        }

        // 2) Compute a_proj -> gv and b_proj -> sigmoid(beta) on host IN PARALLEL with NPU VKQZ
        auto t0 = std::chrono::steady_clock::now();
        s_a.resize((size_t)L * HV);
        dory2_mm::linear_bf16_avx512(Hw.a_proj, Hw.dt_bias.data(), x.data(), L, HV, H, s_a.data());
        s_gv.resize((size_t)L * HV);
        for (int t = 0; t < L; ++t) {
            for (int h = 0; h < HV; ++h) {
                s_gv[(size_t)t * HV + h] = softplusf(s_a[(size_t)t * HV + h]) * Hw.ssm_a[h];
            }
        }
        s_beta.resize((size_t)L * M_HH * HV);
        dory2_mm::linear_bf16_avx512(Hw.b_proj, nullptr, x.data(), L, M_HH * HV, H, s_beta.data());
        for (size_t z = 0; z < s_beta.size(); ++z) s_beta[z] = sigmoidf(s_beta[z]);
        const double t_ab_ms = ms_between(t0, std::chrono::steady_clock::now());

        // 3) Wait / finish VKQZ
        if (async_npu) {
            mm_q80_finish(pm);
        } else {
            mm_layer(i, 0, x.data(), L, s_vkqz, allow_npu);
        }

        auto t1 = std::chrono::steady_clock::now();
        const float* cw = Hw.conv1d_w.data();
        GdpState& st = gdp_state(i, k);
        if (recording_trace) {
            auto& tv = gdp_traces[i];
            const int slot = (i >= N_IN && i < N_IN + N_REC) ? k : 0;
            if ((int)tv.size() <= slot) tv.resize(slot + 1);
            GdpTrace& tr = tv[slot];
            tr.vkqz_cd.resize((size_t)L * CD);
            for (int t = 0; t < L; ++t) {
                std::memcpy(tr.vkqz_cd.data() + (size_t)t * CD,
                            s_vkqz.data() + (size_t)t * VKQZ_DIM, sizeof(float) * CD);
            }
            tr.gv = s_gv;
            tr.beta = s_beta;
        }
        s_conv.resize((size_t)L * CD);
        if (L == 1) {
            float* h0p = st.hist.data();
            float* h1p = h0p + CD;
            float* h2p = h1p + CD;
            const float* x3p = s_vkqz.data();
            float* cp = s_conv.data();
            const int chunks = (CD + 63) / 64;
            dory2_pool::parallel_for(chunks, [&](int ch) {
                const int c0 = ch * 64;
                const int c1 = std::min(CD, c0 + 64);
                for (int c = c0; c < c1; ++c) {
                    const float x0 = h0p[c], x1 = h1p[c], x2 = h2p[c], x3 = x3p[c];
                    const float* cwc = cw + (size_t)c * 4;
                    cp[c] = siluf(x0 * cwc[0] + x1 * cwc[1] + x2 * cwc[2] + x3 * cwc[3]);
                    h0p[c] = x1;
                    h1p[c] = x2;
                    h2p[c] = x3;
                }
            }, true);
        } else {
        dory2_pool::parallel_for(CD, [&](int c) {
            const float w0 = cw[(size_t)c * 4 + 0];
            const float w1 = cw[(size_t)c * 4 + 1];
            const float w2 = cw[(size_t)c * 4 + 2];
            const float w3 = cw[(size_t)c * 4 + 3];
            const float h0 = st.hist[c];
            const float h1 = st.hist[CD + c];
            const float h2 = st.hist[2 * CD + c];
            for (int t = 0; t < L; ++t) {
                const float x0 = (t - 3 < 0) ? (t - 3 == -3 ? h0 : (t - 3 == -2 ? h1 : h2))
                                             : s_vkqz[(size_t)(t - 3) * VKQZ_DIM + c];
                const float x1 = (t - 2 < 0) ? (t - 2 == -2 ? h1 : h2)
                                             : s_vkqz[(size_t)(t - 2) * VKQZ_DIM + c];
                const float x2 = (t - 1 < 0) ? h2
                                             : s_vkqz[(size_t)(t - 1) * VKQZ_DIM + c];
                const float x3 = s_vkqz[(size_t)t * VKQZ_DIM + c];
                s_conv[(size_t)t * CD + c] = siluf(x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3);
            }
            if (L == 2) {
                st.hist[c] = h2;
                st.hist[CD + c] = s_vkqz[c];
                st.hist[2 * CD + c] = s_vkqz[(size_t)VKQZ_DIM + c];
            } else {
                st.hist[c] = s_vkqz[(size_t)(L - 3) * VKQZ_DIM + c];
                st.hist[CD + c] = s_vkqz[(size_t)(L - 2) * VKQZ_DIM + c];
                st.hist[2 * CD + c] = s_vkqz[(size_t)(L - 1) * VKQZ_DIM + c];
            }
        });
        }

        // Compact L2-normalized q [L][KD] and k [L][M_HH][KD]
        s_qn.resize((size_t)L * KD);
        s_kn.resize((size_t)L * M_HH * KD);
        dory2_pool::parallel_for(L, [&](int t) {
            const float* cq = s_conv.data() + (size_t)t * CD + M_HH * (VD + KD);
            float* qd = s_qn.data() + (size_t)t * KD;
            for (int hk0 = 0; hk0 < HK; ++hk0) {
                const float* qq = cq + hk0 * SK;
                float s = 0.f;
                for (int z2 = 0; z2 < SK; ++z2) s += qq[z2] * qq[z2];
                const float is = 1.f / std::sqrt(s + L2_EPS);
                for (int z2 = 0; z2 < SK; ++z2) qd[hk0 * SK + z2] = qq[z2] * is;
            }
            const float* ck = s_conv.data() + (size_t)t * CD + M_HH * VD;
            float* kd = s_kn.data() + (size_t)t * M_HH * KD;
            for (int s = 0; s < M_HH; ++s) {
                for (int hk0 = 0; hk0 < HK; ++hk0) {
                    const float* kb = ck + (s * HK + hk0) * SK;
                    float sum = 0.f;
                    for (int z2 = 0; z2 < SK; ++z2) sum += kb[z2] * kb[z2];
                    const float is = 1.f / std::sqrt(sum + L2_EPS);
                    for (int z2 = 0; z2 < SK; ++z2) kd[(s * HK + hk0) * SK + z2] = kb[z2] * is;
                }
            }
        }, L >= 8);

        // Recurrence: NPU dory2_gdp (warm-switched inside current hw_context) or AVX-512 CPU fallback
        constexpr int ratio = HV / HK;
        const float scale = 1.f / std::sqrt((float)SK);
        s_out.resize((size_t)L * VD);
        const int gdp_ctx = (L == 1) ? GDP_CTX_MVM
                          : (use_npu_pf_q4k && L >= prefill_q4k_min_L) ? GDP_CTX_PF
                          : (use_npu_mvm8) ? GDP_CTX_MVM8 : GDP_CTX_MVM;
        bool use_gdp_here = allow_npu && use_npu_gdp && L >= gdp_min_L;
#if !defined(FLM_USE_HRX)
        if (use_gdp_here && !gdp_sw_ready[gdp_ctx] && !gdp_mgr) use_gdp_here = false;
#endif
        auto run_gdp_cpu = [&](int t_beg, int t_len) {
            const int t_end = t_beg + t_len;
            dory2_pool::parallel_for(HV, [&](int h) {
                const int hk0 = h / ratio;
                float* Sh = &st.S[(size_t)h * SV * SK];
                for (int t = t_beg; t < t_end; ++t) {
                    const float dec = std::exp(s_gv[(size_t)t * HV + h]);
#if defined(__AVX512F__)
                    const __m512 vdec = _mm512_set1_ps(dec);
                    const float* qh = s_qn.data() + (size_t)t * KD + hk0 * SK;
                    const __m512 q0 = _mm512_loadu_ps(qh + 0);
                    const __m512 q1 = _mm512_loadu_ps(qh + 16);
                    const __m512 q2 = _mm512_loadu_ps(qh + 32);
                    const __m512 q3 = _mm512_loadu_ps(qh + 48);
                    float* oh = s_out.data() + (size_t)t * VD + h * SV;
                    const float* kh0 = s_kn.data() + ((size_t)t * M_HH + 0) * KD + hk0 * SK;
                    const float* kh1 = s_kn.data() + ((size_t)t * M_HH + 1) * KD + hk0 * SK;
                    const float* kh2 = s_kn.data() + ((size_t)t * M_HH + 2) * KD + hk0 * SK;
                    const float* vh0 = s_conv.data() + (size_t)t * CD + 0 * VD + h * SV;
                    const float* vh1 = s_conv.data() + (size_t)t * CD + 1 * VD + h * SV;
                    const float* vh2 = s_conv.data() + (size_t)t * CD + 2 * VD + h * SV;
                    const float b0 = s_beta[((size_t)t * M_HH + 0) * HV + h];
                    const float b1 = s_beta[((size_t)t * M_HH + 1) * HV + h];
                    const float b2 = s_beta[((size_t)t * M_HH + 2) * HV + h];
                    const __m512 k0_0 = _mm512_loadu_ps(kh0 + 0),  k0_1 = _mm512_loadu_ps(kh0 + 16), k0_2 = _mm512_loadu_ps(kh0 + 32), k0_3 = _mm512_loadu_ps(kh0 + 48);
                    const __m512 k1_0 = _mm512_loadu_ps(kh1 + 0),  k1_1 = _mm512_loadu_ps(kh1 + 16), k1_2 = _mm512_loadu_ps(kh1 + 32), k1_3 = _mm512_loadu_ps(kh1 + 48);
                    const __m512 k2_0 = _mm512_loadu_ps(kh2 + 0),  k2_1 = _mm512_loadu_ps(kh2 + 16), k2_2 = _mm512_loadu_ps(kh2 + 32), k2_3 = _mm512_loadu_ps(kh2 + 48);
                    for (int j = 0; j < SV; ++j) {
                        float* Sj = Sh + (size_t)j * SK;
                        __m512 s0 = _mm512_mul_ps(_mm512_loadu_ps(Sj + 0),  vdec);
                        __m512 s1 = _mm512_mul_ps(_mm512_loadu_ps(Sj + 16), vdec);
                        __m512 s2 = _mm512_mul_ps(_mm512_loadu_ps(Sj + 32), vdec);
                        __m512 s3 = _mm512_mul_ps(_mm512_loadu_ps(Sj + 48), vdec);
                        // Householder step s = 0
                        __m512 a0 = _mm512_mul_ps(s0, k0_0);
                        a0 = _mm512_fmadd_ps(s1, k0_1, a0); a0 = _mm512_fmadd_ps(s2, k0_2, a0); a0 = _mm512_fmadd_ps(s3, k0_3, a0);
                        const __m512 d0 = _mm512_set1_ps((vh0[j] - _mm512_reduce_add_ps(a0)) * b0);
                        s0 = _mm512_fmadd_ps(k0_0, d0, s0); s1 = _mm512_fmadd_ps(k0_1, d0, s1);
                        s2 = _mm512_fmadd_ps(k0_2, d0, s2); s3 = _mm512_fmadd_ps(k0_3, d0, s3);
                        // Householder step s = 1
                        __m512 a1 = _mm512_mul_ps(s0, k1_0);
                        a1 = _mm512_fmadd_ps(s1, k1_1, a1); a1 = _mm512_fmadd_ps(s2, k1_2, a1); a1 = _mm512_fmadd_ps(s3, k1_3, a1);
                        const __m512 d1 = _mm512_set1_ps((vh1[j] - _mm512_reduce_add_ps(a1)) * b1);
                        s0 = _mm512_fmadd_ps(k1_0, d1, s0); s1 = _mm512_fmadd_ps(k1_1, d1, s1);
                        s2 = _mm512_fmadd_ps(k1_2, d1, s2); s3 = _mm512_fmadd_ps(k1_3, d1, s3);
                        // Householder step s = 2
                        __m512 a2 = _mm512_mul_ps(s0, k2_0);
                        a2 = _mm512_fmadd_ps(s1, k2_1, a2); a2 = _mm512_fmadd_ps(s2, k2_2, a2); a2 = _mm512_fmadd_ps(s3, k2_3, a2);
                        const __m512 d2 = _mm512_set1_ps((vh2[j] - _mm512_reduce_add_ps(a2)) * b2);
                        s0 = _mm512_fmadd_ps(k2_0, d2, s0); s1 = _mm512_fmadd_ps(k2_1, d2, s1);
                        s2 = _mm512_fmadd_ps(k2_2, d2, s2); s3 = _mm512_fmadd_ps(k2_3, d2, s3);
                        _mm512_storeu_ps(Sj + 0,  s0);
                        _mm512_storeu_ps(Sj + 16, s1);
                        _mm512_storeu_ps(Sj + 32, s2);
                        _mm512_storeu_ps(Sj + 48, s3);
                        __m512 qa = _mm512_mul_ps(s0, q0);
                        qa = _mm512_fmadd_ps(s1, q1, qa); qa = _mm512_fmadd_ps(s2, q2, qa); qa = _mm512_fmadd_ps(s3, q3, qa);
                        oh[j] = _mm512_reduce_add_ps(qa) * scale;
                    }
#else
                    for (int z2 = 0; z2 < SV * SK; ++z2) Sh[z2] *= dec;
                    for (int s = 0; s < M_HH; ++s) {
                        const float* kh = s_kn.data() + ((size_t)t * M_HH + s) * KD + hk0 * SK;
                        const float* vh = s_conv.data() + (size_t)t * CD + s * VD + h * SV;
                        const float b = s_beta[((size_t)t * M_HH + s) * HV + h];
                        float delta[SV];
                        for (int j = 0; j < SV; ++j) {
                            const float* Sj = Sh + (size_t)j * SK;
                            float d = 0.f;
                            for (int z2 = 0; z2 < SK; ++z2) d += Sj[z2] * kh[z2];
                            delta[j] = (vh[j] - d) * b;
                        }
                        for (int j = 0; j < SV; ++j) {
                            float* Sj = Sh + (size_t)j * SK;
                            const float dj = delta[j];
                            for (int z2 = 0; z2 < SK; ++z2) Sj[z2] += kh[z2] * dj;
                        }
                    }
                    const float* qh = s_qn.data() + (size_t)t * KD + hk0 * SK;
                    float* oh = s_out.data() + (size_t)t * VD + h * SV;
                    for (int j = 0; j < SV; ++j) {
                        const float* Sj = Sh + (size_t)j * SK;
                        float d = 0.f;
                        for (int z2 = 0; z2 < SK; ++z2) d += Sj[z2] * qh[z2];
                        oh[j] = d * scale;
                    }
#endif
                }
            });
        };
        if (use_gdp_here) {
            float* s_ptr = st.S.data();
            for (int t0 = 0; t0 < L; t0 += (int)dory2_q4k::GDP_MAX_CHUNK_L) {
                const int lc = std::min((int)dory2_q4k::GDP_MAX_CHUNK_L, L - t0);
                if (lc >= gdp_min_L) {
                    run_gdp_npu(&s_ptr, 1, lc,
                                s_qn.data() + (size_t)t0 * KD,
                                s_kn.data() + (size_t)t0 * M_HH * KD,
                                s_conv.data() + (size_t)t0 * CD,
                                s_gv.data() + (size_t)t0 * HV,
                                s_beta.data() + (size_t)t0 * M_HH * HV,
                                s_out.data() + (size_t)t0 * VD,
                                gdp_ctx);
                } else {
                    run_gdp_cpu(t0, lc);
                }
            }
        } else {
            run_gdp_cpu(0, L);
        }

        // Gate by silu(z) and grouped RMS norm
        const float* nw = Hw.mixer_norm.data();
        constexpr int gsz = VD / HK;
        dory2_pool::parallel_for(L, [&](int t) {
            float* o = s_out.data() + (size_t)t * VD;
            const float* zrow = s_vkqz.data() + (size_t)t * VKQZ_DIM + CD;
            for (int zi = 0; zi < VD; ++zi) o[zi] *= siluf(zrow[zi]);
            for (int g = 0; g < HK; ++g) {
                rms_inplace_ptr(o + g * gsz, gsz, nw + (size_t)g * gsz, EPS);
            }
        }, L >= 4);
        if (profile_level > 0) prof_gdp_ms += t_ab_ms + ms_between(t1, std::chrono::steady_clock::now());

        if (!dump_awq_path.empty()) accum_awq(awq_acc[i].sum1, awq_acc[i].n1, s_out.data(), L, VD);
        mm_layer(i, 1, s_out.data(), L, x, allow_npu);
    }

    void mlp_batch(int i, std::vector<float>& x, int L, bool allow_npu) {
        if (L == 1 && allow_npu && use_npu_q4k && use_fused_mlp && dump_awq_path.empty()) {
            LayerPack& lp = layer_w[i];
            auto t0 = std::chrono::steady_clock::now();
            pack_q4k_m1_x(x.data(), H, FF, dory2_q4k::Q4K_FLAG_RELU2);
            auto t1 = std::chrono::steady_clock::now();
            if (profile_level > 0) prof_mm_pack_ms += ms_between(t0, t1);
            if (lp.has_mlp_rl) {
                lp.mlp_rl.execute();
                flm::npu::wait_for_completion(lp.mlp_rl, "dory2_fused_mlp");
            } else {
                lp.mlp_up_run.start();
                flm::npu::wait_for_completion(lp.mlp_up_run, "dory2_mlp_up");
                lp.mlp_down_run.start();
                flm::npu::wait_for_completion(lp.mlp_down_run, "dory2_mlp_down");
            }
            unpack_q4k_m1_y(x.data(), H, 1);
            if (profile_level > 0) prof_mm_npu_ms += ms_between(t1, std::chrono::steady_clock::now());
            return;
        }
        mm_layer(i, 0, x.data(), L, s_up, allow_npu);
        auto t0 = std::chrono::steady_clock::now();
        const int total = L * FF;
        float* up = s_up.data();
        if (!dump_awq_path.empty()) {
            for (int idx = 0; idx < total; ++idx) {
                const float v = up[idx];
                up[idx] = v > 0.f ? v * v : 0.f;
            }
            accum_awq(awq_acc[i].sum1, awq_acc[i].n1, up, L, FF);
        } else if (use_awq && !awq_inv_slot1[i].empty()) {
            const float* invs = awq_inv_slot1[i].data();
            dory2_pool::parallel_for(total, [&](int idx) {
                const float v = up[idx];
                up[idx] = (v > 0.f ? v * v : 0.f) * invs[idx % FF];
            }, total >= 32768);
        } else {
            dory2_pool::parallel_for(total, [&](int idx) {
                const float v = up[idx];
                up[idx] = v > 0.f ? v * v : 0.f;
            }, total >= 32768);
        }
        if (profile_level > 0) prof_act_ms += ms_between(t0, std::chrono::steady_clock::now());
        mm_layer(i, 1, s_up.data(), L, x, allow_npu);
    }

    void layer_batch(int i, int loop, bool has_cond, std::vector<float>& x, int L, int start_pos, bool allow_npu) {
        const LayerHost& Hw = lh[i];
        auto t0 = std::chrono::steady_clock::now();
        s_res.resize(x.size());
        dory2_pool::parallel_for(L, [&](int l) {
            std::memcpy(s_res.data() + (size_t)l * H, x.data() + (size_t)l * H, (size_t)H * sizeof(float));
        }, L >= 8);
        rms_inplace_batch_ptr(x.data(), L, H, Hw.input_norm.data(), EPS);
        if (has_cond) {
            const float* g1 = Hw.lc_gamma1[loop].data();
            const float* bt = Hw.lc_beta[loop].data();
            dory2_pool::parallel_for(L, [&](int l) {
                float* xr = x.data() + (size_t)l * H;
                for (int z = 0; z < H; ++z) xr[z] = xr[z] * g1[z] + bt[z];
            }, L >= 8);
            s_ad.resize((size_t)L * N_COND);
            dory2_q4k::linear_i8_avx512(Hw.adapter_down_i8, x.data(), L, s_ad.data());
            const float* ag = Hw.lc_ag[loop].data();
            dory2_pool::parallel_for(L, [&](int l) {
                float* ar = s_ad.data() + (size_t)l * N_COND;
                for (int z = 0; z < N_COND; ++z) ar[z] *= ag[z];
            }, L >= 32);
            s_adup.resize((size_t)L * H);
            dory2_q4k::linear_i8_avx512(Hw.adapter_up_i8, s_ad.data(), L, s_adup.data());
            dory2_pool::parallel_for(L, [&](int l) {
                float* xr = x.data() + (size_t)l * H;
                const float* ar = s_adup.data() + (size_t)l * H;
                for (int z = 0; z < H; ++z) xr[z] += ar[z];
            }, L >= 8);
        }
        if (!dump_awq_path.empty()) accum_awq(awq_acc[i].sum0, awq_acc[i].n0, x.data(), L, H);
        if (use_awq && !awq_inv_in[i].empty()) scale_rows_inplace(x.data(), L, H, awq_inv_in[i].data());
        if (profile_level > 0) prof_cond_ms += ms_between(t0, std::chrono::steady_clock::now());

        const char kind = LAYER_PATTERN[i];
        if (kind == '-') mlp_batch(i, x, L, allow_npu);
        else if (kind == '*') attn_batch(i, loop, x, L, start_pos, allow_npu);
        else gdp_batch(i, loop, x, L, allow_npu);

        if (has_cond) {
            const float* gt1 = Hw.lc_gate1[loop].data();
            dory2_pool::parallel_for(L, [&](int l) {
                float* rr = s_res.data() + (size_t)l * H;
                const float* xr = x.data() + (size_t)l * H;
                for (int z = 0; z < H; ++z) rr[z] += xr[z] * gt1[z];
            }, L >= 8);
        } else {
            dory2_pool::parallel_for(L, [&](int l) {
                float* rr = s_res.data() + (size_t)l * H;
                const float* xr = x.data() + (size_t)l * H;
                for (int z = 0; z < H; ++z) rr[z] += xr[z];
            }, L >= 8);
        }
        x.swap(s_res);
    }

    void forward_batch_ex(const int* ids, int L, int k_run, bool want_all_logits, bool rec_trace,
                          bool skip_lmhead = false, bool allow_fast_pf = false, bool emit_prof = true) {
        if ((uint32_t)(ctx + L) > (uint32_t)MAX_L) throw std::runtime_error("dory2_npu: context exceeds MAX_L");
        const int start_pos = ctx;
        const bool allow_npu = (L == 1) ? use_npu_decode : use_npu_mm;
#if !defined(FLM_USE_HRX)
        const bool sw_any = use_npu_gdp && (gdp_sw_ready[0] || gdp_sw_ready[1] || gdp_sw_ready[2]);
        qwen3_5vl_array_lock arr_lock(sw_any);
        sw_active_ctx = GDP_CTX_NONE;
#endif
        const auto t_start = std::chrono::steady_clock::now();
        if (emit_prof && profile_level > 0 && L > 1 && !rec_trace) reset_prof();

        recording_trace = rec_trace;
        trace_L = L;

        s_x.resize((size_t)L * H);
        dory2_pool::parallel_for(L, [&](int l) {
            dory2_mm::bf16_to_f32_fast(embed_w + (size_t)ids[l] * H, s_x.data() + (size_t)l * H, H);
        }, L >= 16);

        for (int i = 0; i < N_IN; ++i) layer_batch(i, 0, false, s_x, L, start_pos, allow_npu);

        s_hin.assign(s_x.begin(), s_x.end());
        s_state.assign(s_x.begin(), s_x.end());
        s_li.resize((size_t)L * H);
        s_su.resize((size_t)L * H);
        const int eff_k = (allow_fast_pf && L > 1 && !rec_trace && prefill_loops > 0 && prefill_loops < k_run)
                        ? prefill_loops : k_run;
        for (int k = 0; k < eff_k; ++k) {
            auto ts0 = std::chrono::steady_clock::now();
            const size_t total_lh = (size_t)L * H;
            for (size_t z = 0; z < total_lh; ++z) s_li[z] = s_state[z] + s_hin[z];
            s_cur.assign(s_li.begin(), s_li.end());
            if (k > 0) {
                const float* eg = seam_eg[k].data();
                const float* eb = seam_eb[k].data();
                const float* im = seam_im[k].data();
                rms_inplace_batch_ptr(s_cur.data(), L, H, entry_norm.data(), EPS);
                dory2_pool::parallel_for(L, [&](int l) {
                    float* cr = s_cur.data() + (size_t)l * H;
                    const float* hr = s_hin.data() + (size_t)l * H;
                    for (int z = 0; z < H; ++z) cr[z] = cr[z] * eg[z] + eb[z] + hr[z] * im[z];
                }, L >= 16);
            }
            if (profile_level > 0) prof_seam_ms += ms_between(ts0, std::chrono::steady_clock::now());

            for (int j = 0; j < N_REC; ++j) layer_batch(N_IN + j, k, true, s_cur, L, start_pos, allow_npu);

            auto ts1 = std::chrono::steady_clock::now();
            mm_state_update(s_li.data(), L, s_su, allow_npu);
            const float* egate = seam_exit_gate[k].data();
            dory2_pool::parallel_for(L, [&](int l) {
                float* st = s_state.data() + (size_t)l * H;
                const float* cr = s_cur.data() + (size_t)l * H;
                const float* sr = s_su.data() + (size_t)l * H;
                for (int z = 0; z < H; ++z) {
                    const float sb = sigmoidf(sr[z]) * alpha[z];
                    const float ns = st[z] + sb * (cr[z] - st[z]);
                    st[z] = st[z] + egate[z] * (ns - st[z]);
                }
            }, L >= 16);
            if (profile_level > 0) prof_seam_ms += ms_between(ts1, std::chrono::steady_clock::now());
        }
        if (eff_k < k_run) {
            // Experimental DORY2_PREFILL_LOOPS: clone last executed loop KV + GDP states into remaining loops.
            const int src_k = eff_k - 1;
            constexpr int KDIM = N_HEAD_KV * HEAD_DIM;
            const size_t row_bytes = (size_t)L * KDIM * sizeof(uint16_t);
            const size_t kv_off = (size_t)start_pos * KDIM;
            for (int rlayer : {19, 26, 33}) {
                KV& src_kv = get_kv(attn_id(rlayer, src_k));
                for (int dst_k = eff_k; dst_k < k_run; ++dst_k) {
                    KV& dst_kv = get_kv(attn_id(rlayer, dst_k));
                    ensure_kv_cap(dst_kv, start_pos + L, MAX_L);
                    std::memcpy(dst_kv.k.data() + kv_off, src_kv.k.data() + kv_off, row_bytes);
                    std::memcpy(dst_kv.v.data() + kv_off, src_kv.v.data() + kv_off, row_bytes);
                }
            }
            for (int j = 0; j < N_REC; ++j) {
                const int li = N_IN + j;
                if (LAYER_PATTERN[li] != 'M') continue;
                GdpState& src_g = gdp_state(li, src_k);
                for (int dst_k = eff_k; dst_k < k_run; ++dst_k) {
                    GdpState& dst_g = gdp_state(li, dst_k);
                    std::memcpy(dst_g.S.data(), src_g.S.data(), src_g.S.size() * sizeof(float));
                    std::memcpy(dst_g.hist.data(), src_g.hist.data(), src_g.hist.size() * sizeof(float));
                }
            }
        }

        s_cur.swap(s_state);
        const int out_cond_k = K - 1;
        for (int j = 0; j < N_OUT; ++j) layer_batch(N_IN + N_REC + j, out_cond_k, true, s_cur, L, start_pos, allow_npu);

        recording_trace = false;

        if (!skip_lmhead) {
            if (want_all_logits) {
                rms_inplace_batch_ptr(s_cur.data(), L, H, final_norm.data(), EPS);
                if (!dump_awq_path.empty()) accum_awq(awq_lm_sum, awq_lm_n, s_cur.data(), L, H);
                auto t_lm = std::chrono::steady_clock::now();
                mm_lmhead_batch(s_cur.data(), L, s_logits, use_npu_lmhead);
                if (profile_level > 0) prof_lmhead_ms += ms_between(t_lm, std::chrono::steady_clock::now());
            } else {
                s_last.assign(s_cur.begin() + (size_t)(L - 1) * H, s_cur.end());
                rms_inplace_ptr(s_last.data(), H, final_norm.data(), EPS);
                if (!dump_awq_path.empty()) accum_awq(awq_lm_sum, awq_lm_n, s_last.data(), 1, H);
                auto t_lm = std::chrono::steady_clock::now();
                mm_lmhead(s_last.data(), s_logits, use_npu_lmhead);
                if (profile_level > 0) prof_lmhead_ms += ms_between(t_lm, std::chrono::steady_clock::now());
            }
        }

        ctx += L;
        const double total_ms = ms_between(t_start, std::chrono::steady_clock::now());

        if (emit_prof && !skip_lmhead && profile_level > 0 && !rec_trace && k_run == K) {
            if (L > 1) {
                std::fprintf(stderr,
                    "[dory2-prof] prefill L=%d total=%.1f ms (%.2f tok/s) | npu_mm=%.1f pack=%.1f cpu_mm=%.1f gdp=%.1f attn=%.1f cond=%.1f seam=%.1f act=%.1f lmhead=%.1f\n",
                    L, total_ms, (double)L / (total_ms * 1e-3),
                    prof_mm_npu_ms, prof_mm_pack_ms, prof_mm_cpu_ms,
                    prof_gdp_ms, prof_attn_ms, prof_cond_ms, prof_seam_ms, prof_act_ms, prof_lmhead_ms);
                prof_dec_toks = 0;
                prof_dec_total_ms = 0.0;
                reset_prof();
            } else {
                prof_dec_toks++;
                prof_dec_total_ms += total_ms;
                if (profile_level >= 2 || prof_dec_toks % 8 == 0) {
                    std::fprintf(stderr,
                        "[dory2-prof] decode %d toks avg=%.1f ms/tok (%.2f tok/s) | npu_mm=%.1f pack=%.1f cpu_mm=%.1f gdp=%.1f attn=%.1f cond=%.1f seam=%.1f lmhead=%.1f\n",
                        prof_dec_toks, prof_dec_total_ms / prof_dec_toks,
                        (double)prof_dec_toks / (prof_dec_total_ms * 1e-3),
                        prof_mm_npu_ms, prof_mm_pack_ms, prof_mm_cpu_ms,
                        prof_gdp_ms, prof_attn_ms, prof_cond_ms, prof_seam_ms, prof_lmhead_ms);
                }
            }
        }
    }

    buffer<bf16> forward_batch(const int* ids, int L) {
        if (L <= 0) return buffer<bf16>();
        if (L >= prefill_loops_min_L && prefill_loops > 0 && prefill_loops < K && L > prefill_loops_tail) {
            const auto t0_pf = std::chrono::steady_clock::now();
            if (profile_level > 0) reset_prof();
            const int L_pre = L - prefill_loops_tail;
            for (int off = 0; off < L_pre; off += prefill_chunk) {
                const int cl = std::min(prefill_chunk, L_pre - off);
                forward_batch_ex(ids + off, cl, K, false, false, /*skip_lmhead=*/true, /*allow_fast_pf=*/true, /*emit_prof=*/false);
            }
            forward_batch_ex(ids + L_pre, prefill_loops_tail, K, false, false, /*skip_lmhead=*/false, /*allow_fast_pf=*/false, /*emit_prof=*/false);
            if (profile_level > 0) {
                const double total_ms = ms_between(t0_pf, std::chrono::steady_clock::now());
                std::fprintf(stderr,
                    "[dory2-prof] prefill L=%d (fast_pf k=%d pre=%d+tail=%d chunk=%d) total=%.1f ms (%.2f tok/s) | npu_mm=%.1f pack=%.1f cpu_mm=%.1f gdp=%.1f attn=%.1f cond=%.1f seam=%.1f act=%.1f lmhead=%.1f\n",
                    L, prefill_loops, L_pre, prefill_loops_tail, prefill_chunk,
                    total_ms, (double)L / (total_ms * 1e-3),
                    prof_mm_npu_ms, prof_mm_pack_ms, prof_mm_cpu_ms,
                    prof_gdp_ms, prof_attn_ms, prof_cond_ms, prof_seam_ms, prof_act_ms, prof_lmhead_ms);
                prof_dec_toks = 0;
                prof_dec_total_ms = 0.0;
                reset_prof();
            }
        } else if (L > prefill_chunk) {
            const auto t0_pf = std::chrono::steady_clock::now();
            if (profile_level > 0) reset_prof();
            int nchunks = 0;
            for (int off = 0; off < L; off += prefill_chunk) {
                const int cl = std::min(prefill_chunk, L - off);
                const bool is_last = (off + cl == L);
                forward_batch_ex(ids + off, cl, K, false, false, /*skip_lmhead=*/!is_last, /*allow_fast_pf=*/false, /*emit_prof=*/false);
                ++nchunks;
            }
            if (profile_level > 0) {
                const double total_ms = ms_between(t0_pf, std::chrono::steady_clock::now());
                std::fprintf(stderr,
                    "[dory2-prof] prefill L=%d (chunks=%d chunk=%d) total=%.1f ms (%.2f tok/s) | npu_mm=%.1f pack=%.1f cpu_mm=%.1f gdp=%.1f attn=%.1f cond=%.1f seam=%.1f act=%.1f lmhead=%.1f\n",
                    L, nchunks, prefill_chunk,
                    total_ms, (double)L / (total_ms * 1e-3),
                    prof_mm_npu_ms, prof_mm_pack_ms, prof_mm_cpu_ms,
                    prof_gdp_ms, prof_attn_ms, prof_cond_ms, prof_seam_ms, prof_act_ms, prof_lmhead_ms);
                prof_dec_toks = 0;
                prof_dec_total_ms = 0.0;
                reset_prof();
            }
        } else {
            forward_batch_ex(ids, L, K, false, false, /*skip_lmhead=*/false, /*allow_fast_pf=*/false, /*emit_prof=*/true);
        }
        if (!dump_awq_path.empty() && L > 1) flush_awq_dump();

        if (do_xref && L > 1) {
            double mx = -1e300;
            int bad = 0;
            for (int v = 0; v < VOCAB; ++v) {
                const double val = (double)s_logits[v];
                if (!(val == val)) ++bad;
                else if (val > mx) mx = val;
            }
            double sum = 0.0;
            for (int v = 0; v < VOCAB; ++v) {
                const double val = (double)s_logits[v];
                if (val == val) sum += std::exp(val - mx);
            }
            const double lse = mx + std::log(sum);
            std::vector<int> idx(VOCAB);
            for (int v = 0; v < VOCAB; ++v) idx[v] = v;
            std::partial_sort(idx.begin(), idx.begin() + 8, idx.end(),
                              [&](int a, int b) { return s_logits[a] > s_logits[b]; });
            std::fprintf(stderr, "[dory2-xref] L=%d nonfinite=%d tokens:", L, bad);
            for (int t = 0; t < std::min(L, 12); ++t) std::fprintf(stderr, " %d", ids[t]);
            std::fprintf(stderr, "\n");
            for (int r = 0; r < 8; ++r) {
                const int id = idx[r];
                std::fprintf(stderr, "[dory2-xref]   #%d  %9.5f  %6d\n", r + 1, (double)s_logits[id] - lse, id);
            }
        }

        buffer<bf16> out((size_t)VOCAB);
        bf16* dst = out.data();
        for (int v = 0; v < VOCAB; ++v) dst[v] = (bf16)s_logits[v];
        return out;
    }

    // ---- Lightweight GDP snapshot & exact replay rollback ------------------
    void save_gdp_snapshot(std::map<int, std::vector<GdpSnap>>& dst, bool only_k1) {
        for (auto& p : gst) {
            const int i = p.first;
            auto& vs = p.second;
            auto& ds = dst[i];
            const size_t n_slots = (only_k1 && i >= N_IN && i < N_IN + N_REC) ? 1 : vs.size();
            if (ds.size() < n_slots) ds.resize(n_slots);
            for (size_t s = 0; s < n_slots; ++s) {
                ds[s].S = vs[s]->S;
                ds[s].hist = vs[s]->hist;
            }
        }
    }

    void restore_gdp_snapshot(const std::map<int, std::vector<GdpSnap>>& src, bool only_k1) {
        for (const auto& p : src) {
            const int i = p.first;
            auto it = gst.find(i);
            if (it == gst.end()) continue;
            auto& vs = it->second;
            const auto& ds = p.second;
            const size_t n_slots = (only_k1 && i >= N_IN && i < N_IN + N_REC) ? 1 : ds.size();
            for (size_t s = 0; s < n_slots; ++s) {
                vs[s]->S = ds[s].S;
                vs[s]->hist = ds[s].hist;
            }
        }
    }

    void replay_gdp_from_snapshot(int m_accept) {
        restore_gdp_snapshot(snap_gdp, false);
        if (m_accept <= 0) return;
        constexpr int ratio = HV / HK;
        for (const auto& p : gdp_traces) {
            const int i = p.first;
            if (LAYER_PATTERN[i] != 'M') continue;
            const LayerHost& Hw = lh[i];
            const float* cw = Hw.conv1d_w.data();
            const auto& trs = p.second;
            auto& vs = gst[i];
            for (size_t slot = 0; slot < trs.size() && slot < vs.size(); ++slot) {
                const GdpTrace& tr = trs[slot];
                if (tr.vkqz_cd.empty()) continue;
                GdpState& st = *vs[slot];
                s_conv.resize((size_t)m_accept * CD);
                dory2_pool::parallel_for(CD, [&](int c) {
                    const float w0 = cw[(size_t)c * 4 + 0];
                    const float w1 = cw[(size_t)c * 4 + 1];
                    const float w2 = cw[(size_t)c * 4 + 2];
                    const float w3 = cw[(size_t)c * 4 + 3];
                    const float h0 = st.hist[c], h1 = st.hist[CD + c], h2 = st.hist[2 * CD + c];
                    for (int t = 0; t < m_accept; ++t) {
                        const float x0 = (t - 3 < 0) ? (t - 3 == -3 ? h0 : (t - 3 == -2 ? h1 : h2))
                                                     : tr.vkqz_cd[(size_t)(t - 3) * CD + c];
                        const float x1 = (t - 2 < 0) ? (t - 2 == -2 ? h1 : h2)
                                                     : tr.vkqz_cd[(size_t)(t - 2) * CD + c];
                        const float x2 = (t - 1 < 0) ? h2
                                                     : tr.vkqz_cd[(size_t)(t - 1) * CD + c];
                        const float x3 = tr.vkqz_cd[(size_t)t * CD + c];
                        s_conv[(size_t)t * CD + c] = siluf(x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3);
                    }
                    if (m_accept == 1) {
                        st.hist[c] = h1; st.hist[CD + c] = h2; st.hist[2 * CD + c] = tr.vkqz_cd[c];
                    } else if (m_accept == 2) {
                        st.hist[c] = h2; st.hist[CD + c] = tr.vkqz_cd[c]; st.hist[2 * CD + c] = tr.vkqz_cd[(size_t)CD + c];
                    } else {
                        st.hist[c] = tr.vkqz_cd[(size_t)(m_accept - 3) * CD + c];
                        st.hist[CD + c] = tr.vkqz_cd[(size_t)(m_accept - 2) * CD + c];
                        st.hist[2 * CD + c] = tr.vkqz_cd[(size_t)(m_accept - 1) * CD + c];
                    }
                });
                s_kn.resize((size_t)m_accept * M_HH * KD);
                for (int t = 0; t < m_accept; ++t) {
                    const float* ck = s_conv.data() + (size_t)t * CD + M_HH * VD;
                    float* kd = s_kn.data() + (size_t)t * M_HH * KD;
                    for (int s = 0; s < M_HH; ++s) {
                        for (int hk0 = 0; hk0 < HK; ++hk0) {
                            const float* kb = ck + (s * HK + hk0) * SK;
                            float sum = 0.f;
                            for (int z2 = 0; z2 < SK; ++z2) sum += kb[z2] * kb[z2];
                            const float is = 1.f / std::sqrt(sum + L2_EPS);
                            for (int z2 = 0; z2 < SK; ++z2) kd[(s * HK + hk0) * SK + z2] = kb[z2] * is;
                        }
                    }
                }
                dory2_pool::parallel_for(HV, [&](int h) {
                    const int hk0 = h / ratio;
                    float* Sh = &st.S[(size_t)h * SV * SK];
                    for (int t = 0; t < m_accept; ++t) {
                        const float dec = std::exp(tr.gv[(size_t)t * HV + h]);
#if defined(__AVX512F__)
                        const __m512 vdec = _mm512_set1_ps(dec);
                        for (int z2 = 0; z2 < SV * SK; z2 += 16) {
                            _mm512_storeu_ps(Sh + z2, _mm512_mul_ps(_mm512_loadu_ps(Sh + z2), vdec));
                        }
                        for (int s = 0; s < M_HH; ++s) {
                            const float* kh = s_kn.data() + ((size_t)t * M_HH + s) * KD + hk0 * SK;
                            const float* vh = s_conv.data() + (size_t)t * CD + s * VD + h * SV;
                            const float b = tr.beta[((size_t)t * M_HH + s) * HV + h];
                            const __m512 k0 = _mm512_loadu_ps(kh + 0);
                            const __m512 k1 = _mm512_loadu_ps(kh + 16);
                            const __m512 k2 = _mm512_loadu_ps(kh + 32);
                            const __m512 k3 = _mm512_loadu_ps(kh + 48);
                            for (int j = 0; j < SV; ++j) {
                                float* Sj = Sh + (size_t)j * SK;
                                __m512 s0 = _mm512_loadu_ps(Sj + 0), s1 = _mm512_loadu_ps(Sj + 16);
                                __m512 s2 = _mm512_loadu_ps(Sj + 32), s3 = _mm512_loadu_ps(Sj + 48);
                                __m512 acc = _mm512_fmadd_ps(s1, k1, _mm512_mul_ps(s0, k0));
                                acc = _mm512_fmadd_ps(s2, k2, acc);
                                acc = _mm512_fmadd_ps(s3, k3, acc);
                                const __m512 dj = _mm512_set1_ps((vh[j] - _mm512_reduce_add_ps(acc)) * b);
                                _mm512_storeu_ps(Sj + 0, _mm512_fmadd_ps(k0, dj, s0));
                                _mm512_storeu_ps(Sj + 16, _mm512_fmadd_ps(k1, dj, s1));
                                _mm512_storeu_ps(Sj + 32, _mm512_fmadd_ps(k2, dj, s2));
                                _mm512_storeu_ps(Sj + 48, _mm512_fmadd_ps(k3, dj, s3));
                            }
                        }
#else
                        for (int z2 = 0; z2 < SV * SK; ++z2) Sh[z2] *= dec;
                        for (int s = 0; s < M_HH; ++s) {
                            const float* kh = s_kn.data() + ((size_t)t * M_HH + s) * KD + hk0 * SK;
                            const float* vh = s_conv.data() + (size_t)t * CD + s * VD + h * SV;
                            const float b = tr.beta[((size_t)t * M_HH + s) * HV + h];
                            for (int j = 0; j < SV; ++j) {
                                float* Sj = Sh + (size_t)j * SK;
                                float d = 0.f;
                                for (int z2 = 0; z2 < SK; ++z2) d += Sj[z2] * kh[z2];
                                const float dj = (vh[j] - d) * b;
                                for (int z2 = 0; z2 < SK; ++z2) Sj[z2] += kh[z2] * dj;
                            }
                        }
#endif
                    }
                });
            }
        }
    }

    int argmax_row(const float* row) const {
        int best = 0;
        float bv = row[0];
        for (int v = 1; v < VOCAB; ++v) {
            if (row[v] > bv) { bv = row[v]; best = v; }
        }
        return best;
    }

    bool is_eos_id(int id) const {
        for (int e : eos_ids) if (e == id) return true;
        return false;
    }

    std::vector<int> draft_ngram(int last_token, int max_draft) const {
        const size_t n = recent_tokens.size();
        if (n < 3 || max_draft <= 0) return {};
        // Build tail ending with last_token
        for (int pat = 4; pat >= 2; --pat) {
            if ((int)n + 1 < pat) continue;
            // Match suffix [recent[n-(pat-1)..n-1], last_token]
            const int end_search = (int)n - pat;
            for (int pos = end_search; pos >= 0; --pos) {
                bool ok = (recent_tokens[(size_t)(pos + pat - 1)] == last_token);
                for (int j = 0; ok && j < pat - 1; ++j) {
                    if (recent_tokens[(size_t)(pos + j)] != recent_tokens[n - (size_t)(pat - 1) + (size_t)j]) ok = false;
                }
                if (ok) {
                    std::vector<int> out;
                    for (int k = 0; k < max_draft; ++k) {
                        const size_t idx = (size_t)(pos + pat + k);
                        if (idx >= n) break;
                        out.push_back(recent_tokens[idx]);
                        if (is_eos_id(recent_tokens[idx])) break;
                    }
                    if (!out.empty()) return out;
                }
            }
        }
        return {};
    }

    std::vector<int> speculate(int last_token, int max_draft) {
        if (!spec_enabled || !use_npu_mvm8 || !use_npu_q4k || max_draft <= 0) return {};
        if (ctx + max_draft + 1 >= MAX_L) return {};
        max_draft = std::min(max_draft, 7);

        // 1) Try zero-cost N-gram / prompt-lookup draft first
        bool used_k1 = false;
        std::vector<int> draft = draft_ngram(last_token, max_draft);
        if (!draft.empty()) {
            spec_ngram_hits++;
        } else if (spec_k1_enabled && K > 1 && (k1_ema > 0.62f || k1_cooldown <= 0)) {
            // 2) Adaptive early-exit K=1 self-draft
            used_k1 = true;
            spec_k1_hits++;
            const int d_len = std::min(max_draft, (k1_ema > 0.85f ? 4 : 3));
            const int saved_ctx = ctx;
            save_gdp_snapshot(snap_gdp_k1, true);
            int cur_tok = last_token;
            for (int step = 0; step < d_len; ++step) {
                forward_batch_ex(&cur_tok, 1, 1, false, false);
                const int nxt = argmax_row(s_logits.data());
                draft.push_back(nxt);
                if (is_eos_id(nxt)) break;
                cur_tok = nxt;
            }
            restore_gdp_snapshot(snap_gdp_k1, true);
            ctx = saved_ctx;
        }
        if (draft.empty()) {
            if (k1_cooldown > 0) --k1_cooldown;
            return {};
        }

        // 3) Build verify batch [last_token, draft...] and run K=3 verify on M=8 kernel
        const int L = 1 + (int)draft.size();
        int cand[8];
        cand[0] = last_token;
        for (size_t i = 0; i < draft.size(); ++i) cand[1 + i] = draft[i];

        const int ctx_before = ctx;
        save_gdp_snapshot(snap_gdp, false);
        forward_batch_ex(cand, L, K, true, true);

        // 4) Accept longest matching prefix (exact greedy or speculative chooser)
        std::vector<int> accepted;
        accepted.reserve((size_t)L);
        for (int row = 0; row < L; ++row) {
            const float* lp = s_logits.data() + (size_t)row * VOCAB;
            const int tok = spec_chooser ? spec_chooser(row, lp, VOCAB) : argmax_row(lp);
            accepted.push_back(tok);
            if (is_eos_id(tok)) break;
            if (row < (int)draft.size() && tok != draft[row]) break;
        }
        const int m = (int)accepted.size();
        if (m < L) {
            replay_gdp_from_snapshot(m);
            ctx = ctx_before + m;
        }
        // Maintain recent_tokens: commit inputs cand[0..m-1] (accepted.back() arrives next call)
        for (int i = 0; i < m; ++i) recent_tokens.push_back(cand[i]);

        spec_cycles++;
        spec_accepted_total += (uint64_t)m;
        spec_drafted_total += (uint64_t)draft.size();
        if (used_k1) {
            const float rate = (float)(m - 1) / (float)draft.size();
            k1_ema = 0.8f * k1_ema + 0.2f * rate;
            if (k1_ema <= 0.62f) k1_cooldown = 12;
        }
        return accepted;
    }

    // ---- original single-token host path (FLM_DORY2_HOST=1) ----------------
    void attn_token(int i, int k, std::vector<float>& x, int pos) {
        std::string p = dory2::L(i, "attn.");
        const int KDIM = N_HEAD_KV * HEAD_DIM;
        std::vector<float> q = lin(x, p + "q_proj.weight", N_HEAD * HEAD_DIM, H);
        std::vector<float> kk = lin(x, p + "k_proj.weight", KDIM, H);
        std::vector<float> vv = lin(x, p + "v_proj.weight", KDIM, H);
        KV& c = get_kv(attn_id(i, k));
        ensure_kv_cap(c, pos + 1, MAX_L);
        uint16_t* ck = c.k.data();
        uint16_t* cv = c.v.data();
        dory2_mm::f32_to_bf16_fast(kk.data(), ck + (size_t)pos * KDIM, KDIM);
        dory2_mm::f32_to_bf16_fast(vv.data(), cv + (size_t)pos * KDIM, KDIM);
        const int rep = N_HEAD / N_HEAD_KV;
        const float sc = 1.f / std::sqrt((float)HEAD_DIM);
        std::vector<float> att((size_t)N_HEAD * HEAD_DIM, 0.f), s((size_t)(pos + 1));
        for (int h = 0; h < N_HEAD; ++h) {
            int hk = h / rep;
            const float* qh = &q[(size_t)h * HEAD_DIM];
            float mx = -1e30f;
            for (int u = 0; u <= pos; ++u) {
                const uint16_t* ku = ck + (size_t)u * KDIM + (size_t)hk * HEAD_DIM;
                float d = 0;
                for (int z = 0; z < HEAD_DIM; ++z) d += qh[z] * bf16f(ku[z]);
                d *= sc; s[u] = d; if (d > mx) mx = d;
            }
            float sum = 0;
            for (int u = 0; u <= pos; ++u) { s[u] = std::exp(s[u] - mx); sum += s[u]; }
            for (int u = 0; u <= pos; ++u) s[u] /= sum;
            float* oh = &att[(size_t)h * HEAD_DIM];
            for (int u = 0; u <= pos; ++u) {
                const uint16_t* vu = cv + (size_t)u * KDIM + (size_t)hk * HEAD_DIM;
                float wu = s[u];
                for (int z = 0; z < HEAD_DIM; ++z) oh[z] += wu * bf16f(vu[z]);
            }
        }
        x = lin(att, p + "o_proj.weight", H, H);
    }

    void gdp_token(int i, int k, std::vector<float>& x) {
        std::string p = dory2::L(i, "");
        std::vector<float> q = lin(x, p + "attn.q_proj.weight", KD, H);
        std::vector<float> kk = lin(x, p + "attn.k_proj.weight", M_HH * KD, H);
        std::vector<float> vv = lin(x, p + "attn.v_proj.weight", M_HH * VD, H);
        std::vector<float> z = lin(x, p + "attn.z_proj.weight", VD, H);
        std::vector<float> mixed((size_t)CD);
        std::memcpy(&mixed[0], vv.data(), sizeof(float) * M_HH * VD);
        std::memcpy(&mixed[M_HH * VD], kk.data(), sizeof(float) * M_HH * KD);
        std::memcpy(&mixed[M_HH * (VD + KD)], q.data(), sizeof(float) * KD);
        std::vector<float> cw = bfvec(p + "mixer.conv1d.weight");
        GdpState& st = gdp_state(i, k);
        std::vector<float> conv((size_t)CD);
        for (int c = 0; c < CD; ++c) {
            float s = st.hist[c] * cw[(size_t)c * 4 + 0] + st.hist[CD + c] * cw[(size_t)c * 4 + 1]
                    + st.hist[2 * CD + c] * cw[(size_t)c * 4 + 2] + mixed[c] * cw[(size_t)c * 4 + 3];
            conv[c] = siluf(s);
            st.hist[c] = st.hist[CD + c];
            st.hist[CD + c] = st.hist[2 * CD + c];
            st.hist[2 * CD + c] = mixed[c];
        }
        const int ratio = HV / HK;
        const float scale = 1.f / std::sqrt((float)SK);
        std::vector<float> qn((size_t)HV * SK), kn((size_t)M_HH * HV * SK), vr((size_t)M_HH * HV * SV);
        {
            const float* cq = &conv[M_HH * (VD + KD)];
            for (int hk0 = 0; hk0 < HK; ++hk0) {
                const float* qq = cq + hk0 * SK;
                float s = 0;
                for (int z2 = 0; z2 < SK; ++z2) s += qq[z2] * qq[z2];
                float is = 1.f / std::sqrt(s + L2_EPS);
                for (int r = 0; r < ratio; ++r)
                    for (int z2 = 0; z2 < SK; ++z2) qn[(size_t)(hk0 * ratio + r) * SK + z2] = qq[z2] * is;
            }
            const float* ck = &conv[M_HH * VD];
            for (int s = 0; s < M_HH; ++s) {
                for (int hk0 = 0; hk0 < HK; ++hk0) {
                    const float* kb = ck + (s * HK + hk0) * SK;
                    float sum = 0;
                    for (int z2 = 0; z2 < SK; ++z2) sum += kb[z2] * kb[z2];
                    float is = 1.f / std::sqrt(sum + L2_EPS);
                    for (int r = 0; r < ratio; ++r)
                        for (int z2 = 0; z2 < SK; ++z2)
                            kn[(((size_t)s * HV + hk0 * ratio + r) * SK) + z2] = kb[z2] * is;
                }
            }
            vr.assign(conv.begin(), conv.begin() + (size_t)M_HH * VD);
        }
        std::vector<float> a = linb(x, p + "mixer.a_proj.weight", p + "mixer.dt_bias", HV, H);
        std::vector<float> ssm_a = bfvec(p + "mixer.ssm_a");
        std::vector<float> gv((size_t)HV);
        for (int h = 0; h < HV; ++h) gv[h] = softplusf(a[h]) * ssm_a[h];
        std::vector<float> beta = lin(x, p + "mixer.b_proj.weight", M_HH * HV, H);
        for (auto& b : beta) b = sigmoidf(b);
        std::vector<float> out((size_t)VD, 0.f);
        for (int s = 0; s < M_HH; ++s) {
            for (int h = 0; h < HV; ++h) {
                float* Sh = &st.S[(size_t)h * SV * SK];
                if (s == 0) {
                    float dec = std::exp(gv[h]);
                    for (int z2 = 0; z2 < SV * SK; ++z2) Sh[z2] *= dec;
                }
                const float* kh = &kn[((size_t)s * HV + h) * SK];
                const float* vh = &vr[((size_t)s * HV + h) * SV];
                float b = beta[s * HV + h];
                float delta[SV];
                for (int j = 0; j < SV; ++j) {
                    const float* Sj = Sh + (size_t)j * SK;
                    float d = 0;
                    for (int z2 = 0; z2 < SK; ++z2) d += Sj[z2] * kh[z2];
                    delta[j] = (vh[j] - d) * b;
                }
                for (int j = 0; j < SV; ++j) {
                    float* Sj = Sh + (size_t)j * SK;
                    for (int z2 = 0; z2 < SK; ++z2) Sj[z2] += kh[z2] * delta[j];
                }
                if (s == M_HH - 1) {
                    const float* qh = &qn[(size_t)h * SK];
                    for (int j = 0; j < SV; ++j) {
                        const float* Sj = Sh + (size_t)j * SK;
                        float d = 0;
                        for (int z2 = 0; z2 < SK; ++z2) d += Sj[z2] * qh[z2];
                        out[(size_t)h * SV + j] = d * scale;
                    }
                }
            }
        }
        for (int zi = 0; zi < VD; ++zi) out[(size_t)zi] *= siluf(z[(size_t)zi]);
        std::vector<float> nw = bfvec(p + "mixer.norm.weight");
        const int gsz = VD / HK;
        for (int g = 0; g < HK; ++g) {
            float* og = &out[(size_t)g * gsz];
            double sum = 0;
            for (int z2 = 0; z2 < gsz; ++z2) sum += (double)og[z2] * og[z2];
            float r = 1.f / std::sqrt((float)(sum / gsz) + EPS);
            for (int z2 = 0; z2 < gsz; ++z2) og[z2] *= r * nw[(size_t)g * gsz + z2];
        }
        x = lin(out, p + "mixer.out_proj.weight", H, VD);
    }

    void mlp_token(int i, std::vector<float>& x) {
        std::string p = dory2::L(i, "ffn.");
        std::vector<float> up = lin(x, p + "up_proj.weight", FF, H);
        for (auto& v : up) v = v > 0 ? v * v : 0.f;
        x = lin(up, p + "down_proj.weight", H, FF);
    }

    void layer_token(int i, int loop, const std::vector<float>* cond, std::vector<float>& x) {
        std::string p = dory2::L(i, "");
        std::vector<float> residual = x;
        rms_inplace(x, p + "input_layernorm.weight", EPS);
        std::vector<float> gate;
        bool has_gate = false;
        if (cond) {
            std::string lc = p + "loop_conditioning.";
            std::vector<float> gl = linb(*cond, lc + "gamma_head.weight", lc + "gamma_head.bias", H, N_COND);
            std::vector<float> bt = linb(*cond, lc + "beta_head.weight", lc + "beta_head.bias", H, N_COND);
            for (int z = 0; z < H; ++z) x[z] = x[z] * (1.f + gl[z]) + bt[z];
            std::vector<float> ag = linb(*cond, lc + "adapter_gate.weight", lc + "adapter_gate.bias", N_COND, N_COND);
            std::vector<float> ad = lin(x, lc + "down_proj.weight", N_COND, H);
            for (int z = 0; z < N_COND; ++z) ad[z] *= ag[z];
            std::vector<float> up = lin(ad, lc + "up_proj.weight", H, N_COND);
            for (int z = 0; z < H; ++z) x[z] += up[z];
            gate = linb(*cond, lc + "gate_head.weight", lc + "gate_head.bias", H, N_COND);
            for (int z = 0; z < H; ++z) gate[z] += 1.f;
            has_gate = true;
        }
        char kind = LAYER_PATTERN[i];
        if (kind == '-') mlp_token(i, x);
        else if (kind == '*') attn_token(i, loop, x, ctx);
        else gdp_token(i, loop, x);
        for (int z = 0; z < H; ++z) residual[z] += has_gate ? x[z] * gate[z] : x[z];
        x = std::move(residual);
    }

    buffer<bf16> forward_token(int id) {
        if ((uint32_t)(ctx + 1) > (uint32_t)MAX_L) throw std::runtime_error("dory2_npu: context exceeds MAX_L");
        std::vector<float> x((size_t)H);
        {
            const bytes& eb = raw("model.embed_tokens.weight");
            const uint16_t* row = (const uint16_t*)eb.data() + (size_t)id * H;
            for (int z = 0; z < H; ++z) x[z] = bf16f(row[z]);
        }
        for (int i = 0; i < N_IN; ++i) layer_token(i, 0, nullptr, x);
        std::vector<float> h_in = x, state = x;
        for (int k = 0; k < K; ++k) {
            std::vector<float> loop_input((size_t)H), cur;
            for (int z = 0; z < H; ++z) loop_input[z] = state[z] + h_in[z];
            cur = loop_input;
            if (k > 0) {
                const std::vector<float>& c = conds[k];
                std::vector<float> eg = linb(c, "model.loop_seam.entry_gamma.weight", "model.loop_seam.entry_gamma.bias", H, N_COND);
                std::vector<float> eb = linb(c, "model.loop_seam.entry_beta.weight", "model.loop_seam.entry_beta.bias", H, N_COND);
                std::vector<float> im = linb(c, "model.loop_seam.input_mix.weight", "model.loop_seam.input_mix.bias", H, N_COND);
                rms_inplace(cur, "model.loop_seam.entry_norm.weight", EPS);
                for (int z = 0; z < H; ++z) cur[z] = cur[z] * (1.f + eg[z]) + eb[z] + h_in[z] * im[z];
            }
            for (int j = 0; j < N_REC; ++j) layer_token(N_IN + j, k, &conds[k], cur);
            std::vector<float> su = linb(loop_input, "model.state_update.proj.weight", "model.state_update.proj.bias", H, H);
            std::vector<float> egate = linb(conds[k], "model.loop_seam.exit_gate.weight", "model.loop_seam.exit_gate.bias", H, N_COND);
            for (int z = 0; z < H; ++z) {
                float sb = sigmoidf(su[z]) * alpha[z];
                float ns = state[z] + sb * (cur[z] - state[z]);
                float g = egate[z] + (k == 0 ? 1.f : 0.f);
                state[z] = state[z] + g * (ns - state[z]);
            }
        }
        std::vector<float> cur = state;
        for (int j = 0; j < N_OUT; ++j) layer_token(N_IN + N_REC + j, K - 1, &conds[K - 1], cur);
        rms_inplace(cur, "model.norm.weight", EPS);
        std::vector<float> logits = lin(cur, "lm_head.weight", VOCAB, H);
        ++ctx;
        buffer<bf16> out((size_t)VOCAB);
        bf16* dst = out.data();
        for (int v = 0; v < VOCAB; ++v) dst[v] = (bf16)logits[v];
        return out;
    }

    // ---- Built-in NPU probe + fast row-0 packer self-test ------------------
    void run_probe_case(const char* label, int layer_idx, int slot, int L, const std::vector<float>& x) {
        LayerPack& lp = layer_w[layer_idx];
        const int Din = lp.din[slot];
        const int Dout = lp.dout[slot];
        const size_t w_off = (slot == 0) ? 0 : lp.off_second;
        std::vector<float> ref((size_t)L * Dout);
        std::vector<float> got((size_t)L * Dout);
        auto tc0 = std::chrono::steady_clock::now();
        if (use_npu_q4k) {
            dory2_q4k::linear_q4k_from_blocks(lp.bo.data() + w_off, x.data(), L, Din, ref.data(), Dout);
        } else {
            dory2_mm::linear_mix_from_units(lp.bo.data() + w_off, lp.bands[slot], x.data(), L, Din, ref.data());
        }
        const double cpu_ms = ms_between(tc0, std::chrono::steady_clock::now());

        // Warm once then measure
        mm_layer(layer_idx, slot, x.data(), L, got, true);
        auto tn0 = std::chrono::steady_clock::now();
        mm_layer(layer_idx, slot, x.data(), L, got, true);
        const double npu_ms = ms_between(tn0, std::chrono::steady_clock::now());

        double dot = 0.0, na = 0.0, nb = 0.0, mx = 0.0;
        int bad = 0;
        const size_t n = (size_t)L * Dout;
        for (size_t i = 0; i < n; ++i) {
            const float g = got[i], r = ref[i];
            if (!(g == g) || !std::isfinite(g)) { ++bad; continue; }
            dot += (double)g * r;
            na += (double)g * g;
            nb += (double)r * r;
            mx = std::max(mx, (double)std::fabs(g - r));
        }
        const double cos_sim = dot / std::sqrt(na * nb + 1e-30);
        const size_t wb = use_npu_q4k ? dory2_q4k::q4k_bytes(Dout, Din) : 0;
        const double gbps = wb ? (((double)wb / 1e9) / (npu_ms * 1e-3)) : 0.0;
        std::fprintf(stderr,
            "[dory2-npu] probe %s (L=%d Din=%d Dout=%d q4k=%d): cos=%.6f maxabs=%.5f nonfinite=%d got0=%.5f ref0=%.5f npu=%.2fms (%.1f GB/s) cpu=%.2fms\n",
            label, L, Din, Dout, (int)use_npu_q4k, cos_sim, mx, bad, got[0], ref[0], npu_ms, gbps, cpu_ms);
    }

    void npu_probe() {
        try {
            // 1) Layer 0 GDP VKQZ (Din=3072, Dout=14336), L=8 and L=1
            {
                const int Din = H;
                const int Lb = use_npu_mvm8 ? 8 : 5;
                std::vector<float> xb((size_t)Lb * Din);
                for (int t = 0; t < Lb; ++t)
                    for (int i = 0; i < Din; ++i)
                        xb[(size_t)t * Din + i] = std::sin(0.001f * (i + 1) + 0.37f * t) * 0.05f;
                run_probe_case("L0.gdp.VKQZ", 0, 0, Lb, xb);
                std::vector<float> x1(xb.begin(), xb.begin() + Din);
                run_probe_case("L0.gdp.VKQZ", 0, 0, 1, x1);
            }
            // 2) Layer 1 MLP down_proj (Din=12288, Dout=3072), L=8 and L=1, sparse relu2 inputs
            {
                const int Din = FF;
                const int Lb = use_npu_mvm8 ? 8 : 5;
                std::vector<float> xb((size_t)Lb * Din, 0.f);
                for (int t = 0; t < Lb; ++t) {
                    for (int i = 0; i < Din; ++i) {
                        if ((i + t * 3) % 5 != 0) continue;
                        const float v = std::sin(0.017f * (i + 1) + 0.73f * t);
                        if (v > 0.f) {
                            const float s = v * 22.f;
                            xb[(size_t)t * Din + i] = s * s;
                        }
                    }
                }
                run_probe_case("L1.mlp.down_relu2", 1, 1, Lb, xb);
                std::vector<float> x1(xb.begin(), xb.begin() + Din);
                run_probe_case("L1.mlp.down_relu2", 1, 1, 1, x1);
            }
            // 3) Layer 0 GDP out_proj (Din=3072, Dout=3072), L=1
            {
                std::vector<float> x1((size_t)VD);
                for (int i = 0; i < VD; ++i) x1[i] = std::sin(0.002f * (i + 1)) * 0.1f;
                run_probe_case("L0.gdp.out_proj", 0, 1, 1, x1);
            }
            // 3b) Wide Q4_K prefill GEMM probes (L=64 and L=256)
            if (use_npu_pf_q4k) {
                for (int Lpf : {64, 256}) {
                    std::vector<float> xb((size_t)Lpf * H);
                    for (int t = 0; t < Lpf; ++t)
                        for (int i = 0; i < H; ++i)
                            xb[(size_t)t * H + i] = std::sin(0.0013f * (i + 1) + 0.29f * t) * 0.05f;
                    run_probe_case("L0.gdp.VKQZ.pf", 0, 0, Lpf, xb);
                    run_probe_case("L0.gdp.out_proj.pf", 0, 1, Lpf, xb);
                }
                {
                    const int Lpf = 64;
                    std::vector<float> xb((size_t)Lpf * FF, 0.f);
                    for (int t = 0; t < Lpf; ++t) {
                        for (int i = 0; i < FF; ++i) {
                            if ((i + t * 3) % 5 != 0) continue;
                            const float v = std::sin(0.017f * (i + 1) + 0.73f * t);
                            if (v > 0.f) {
                                const float s = v * 22.f;
                                xb[(size_t)t * FF + i] = s * s;
                            }
                        }
                    }
                    run_probe_case("L1.mlp.down_relu2.pf", 1, 1, Lpf, xb);
                }
            }
            // 3c) dory2_gdp.xclbin probes (L=1, L=64, num_states=4 L=1)
            if (use_npu_gdp) {
                auto probe_gdp = [&](const char* label, int nst, int Ltest, int ctx_kind) {
                    const int rows = (nst == 1) ? Ltest : nst;
                    std::vector<float> qn((size_t)rows * KD), kn((size_t)rows * M_HH * KD);
                    std::vector<float> conv((size_t)rows * CD), gv((size_t)rows * HV), beta((size_t)rows * M_HH * HV);
                    for (int r = 0; r < rows; ++r) {
                        for (int hk0 = 0; hk0 < HK; ++hk0) {
                            float qs = 0.f;
                            for (int z = 0; z < SK; ++z) {
                                float v = std::sin(0.07f * (z + 1) + 0.31f * (hk0 + 1) + 0.19f * r);
                                qn[(size_t)r * KD + hk0 * SK + z] = v; qs += v * v;
                            }
                            float qi = 1.f / std::sqrt(qs + 1e-6f);
                            for (int z = 0; z < SK; ++z) qn[(size_t)r * KD + hk0 * SK + z] *= qi;
                            for (int s = 0; s < M_HH; ++s) {
                                float ks = 0.f;
                                for (int z = 0; z < SK; ++z) {
                                    float v = std::cos(0.05f * (z + 1) + 0.43f * (s + 1) + 0.23f * (hk0 + 1) + 0.11f * r);
                                    kn[((size_t)r * M_HH + s) * KD + hk0 * SK + z] = v; ks += v * v;
                                }
                                float ki = 1.f / std::sqrt(ks + 1e-6f);
                                for (int z = 0; z < SK; ++z) kn[((size_t)r * M_HH + s) * KD + hk0 * SK + z] *= ki;
                            }
                        }
                        for (int s = 0; s < M_HH; ++s)
                            for (int z = 0; z < VD; ++z)
                                conv[(size_t)r * CD + s * VD + z] = std::sin(0.013f * (z + 1) + 0.37f * s + 0.17f * r) * 0.5f;
                        for (int h = 0; h < HV; ++h) {
                            gv[(size_t)r * HV + h] = -0.05f - 0.1f * std::fabs(std::sin(0.11f * (h + 1) + 0.07f * r));
                            for (int s = 0; s < M_HH; ++s)
                                beta[((size_t)r * M_HH + s) * HV + h] = 0.1f + 0.3f * (0.5f + 0.5f * std::sin(0.17f * (h + 1) + 0.29f * s + r));
                        }
                    }
                    std::vector<std::vector<float>> S_ref((size_t)nst), S_got((size_t)nst);
                    std::vector<float*> ptrs_got((size_t)nst);
                    for (int st = 0; st < nst; ++st) {
                        S_ref[st].resize((size_t)HV * SV * SK);
                        for (size_t i = 0; i < S_ref[st].size(); ++i)
                            S_ref[st][i] = std::sin(0.0017f * (i + 1) + 0.51f * st) * 0.05f;
                        S_got[st] = S_ref[st];
                        ptrs_got[st] = S_got[st].data();
                    }
                    std::vector<float> o_ref((size_t)rows * VD, 0.f), o_got((size_t)rows * VD, 0.f);
                    auto tc0 = std::chrono::steady_clock::now();
                    constexpr int ratio = HV / HK;
                    const float sc = 1.f / std::sqrt((float)SK);
                    for (int st = 0; st < nst; ++st) {
                        for (int h = 0; h < HV; ++h) {
                            const int hk0 = h / ratio;
                            float* Sh = S_ref[st].data() + (size_t)h * SV * SK;
                            for (int t = 0; t < Ltest; ++t) {
                                const int r = (nst == 1) ? t : st;
                                const float dec = std::exp(gv[(size_t)r * HV + h]);
                                for (int z = 0; z < SV * SK; ++z) Sh[z] *= dec;
                                for (int s = 0; s < M_HH; ++s) {
                                    const float* kh = kn.data() + ((size_t)r * M_HH + s) * KD + hk0 * SK;
                                    const float* vh = conv.data() + (size_t)r * CD + s * VD + h * SV;
                                    const float b = beta[((size_t)r * M_HH + s) * HV + h];
                                    for (int j = 0; j < SV; ++j) {
                                        float* Sj = Sh + (size_t)j * SK;
                                        float d = 0.f;
                                        for (int z = 0; z < SK; ++z) d += Sj[z] * kh[z];
                                        float dj = (vh[j] - d) * b;
                                        for (int z = 0; z < SK; ++z) Sj[z] += kh[z] * dj;
                                    }
                                }
                                const float* qh = qn.data() + (size_t)r * KD + hk0 * SK;
                                float* oh = o_ref.data() + (size_t)r * VD + h * SV;
                                for (int j = 0; j < SV; ++j) {
                                    const float* Sj = Sh + (size_t)j * SK;
                                    float d = 0.f;
                                    for (int z = 0; z < SK; ++z) d += Sj[z] * qh[z];
                                    oh[j] = d * sc;
                                }
                            }
                        }
                    }
                    const double cpu_ms = ms_between(tc0, std::chrono::steady_clock::now());
                    // Warmup + timed NPU
                    run_gdp_npu(ptrs_got.data(), nst, Ltest, qn.data(), kn.data(), conv.data(), gv.data(), beta.data(), o_got.data(), ctx_kind);
                    for (int st = 0; st < nst; ++st) {
                        for (size_t i = 0; i < S_got[st].size(); ++i)
                            S_got[st][i] = std::sin(0.0017f * (i + 1) + 0.51f * st) * 0.05f;
                    }
                    auto tn0 = std::chrono::steady_clock::now();
                    run_gdp_npu(ptrs_got.data(), nst, Ltest, qn.data(), kn.data(), conv.data(), gv.data(), beta.data(), o_got.data(), ctx_kind);
                    const double npu_ms = ms_between(tn0, std::chrono::steady_clock::now());
                    double dot = 0.0, na = 0.0, nb = 0.0, mx = 0.0;
                    int bad = 0;
                    for (size_t i = 0; i < o_ref.size(); ++i) {
                        float g = o_got[i], rr = o_ref[i];
                        if (!(g == g) || !std::isfinite(g)) { ++bad; continue; }
                        dot += (double)g * rr; na += (double)g * g; nb += (double)rr * rr;
                        mx = std::max(mx, (double)std::fabs(g - rr));
                    }
                    double cos_o = dot / std::sqrt(na * nb + 1e-30);
                    double sdot = 0.0, sna = 0.0, snb = 0.0;
                    for (int st = 0; st < nst; ++st) {
                        for (size_t i = 0; i < S_ref[st].size(); ++i) {
                            float g = S_got[st][i], rr = S_ref[st][i];
                            if (!(g == g) || !std::isfinite(g)) { ++bad; continue; }
                            sdot += (double)g * rr; sna += (double)g * g; snb += (double)rr * rr;
                        }
                    }
                    double cos_s = sdot / std::sqrt(sna * snb + 1e-30);
                    std::fprintf(stderr, "[dory2-npu] probe %s (nst=%d L=%d): o_cos=%.6f s_cos=%.6f maxabs=%.5f nonfinite=%d npu=%.2fms cpu=%.2fms\n",
                                 label, nst, Ltest, cos_o, cos_s, mx, bad, npu_ms, cpu_ms);
                };
                probe_gdp("gdp.solo.mvm", 1, 1, GDP_CTX_MVM);
                probe_gdp("gdp.pf64.pf",  1, 64, GDP_CTX_PF);
                probe_gdp("gdp.bat4.mvm8", 4, 1, GDP_CTX_MVM8);
            }
            // 3b) Fused MLP (layer 1: up + ReLU^2 + down k4 in one runlist, L=1)
            if (use_npu_q4k && use_fused_mlp) {
                const int mi = 1;
                LayerPack& lp = layer_w[mi];
                std::vector<float> xm(H), ref_up(FF), ref_out(H), got(H);
                for (int j = 0; j < H; ++j) xm[j] = std::sin(0.002f * (j + 1)) * 0.1f;
                auto tc0 = std::chrono::steady_clock::now();
                dory2_q4k::linear_q4k_from_blocks(lp.bo.data(), xm.data(), 1, H, ref_up.data(), FF);
                for (int j = 0; j < FF; ++j) {
                    const float v = ref_up[j];
                    const float r = v > 0.f ? v * v : 0.f;
                    ref_up[j] = (!awq_inv_slot1[mi].empty()) ? r * awq_inv_slot1[mi][j] : r;
                }
                dory2_q4k::linear_q4k_from_blocks(lp.bo.data() + lp.off_second, ref_up.data(), 1, FF, ref_out.data(), H);
                const double cpu_ms = ms_between(tc0, std::chrono::steady_clock::now());
                got = xm;
                mlp_batch(mi, got, 1, true);
                got = xm;
                auto tn0 = std::chrono::steady_clock::now();
                mlp_batch(mi, got, 1, true);
                const double npu_ms = ms_between(tn0, std::chrono::steady_clock::now());
                double dot = 0.0, na = 0.0, nb = 0.0, mx = 0.0;
                int bad = 0;
                for (int j = 0; j < H; ++j) {
                    const float g = got[j], rr = ref_out[j];
                    if (!(g == g) || !std::isfinite(g)) { ++bad; continue; }
                    dot += (double)g * rr; na += (double)g * g; nb += (double)rr * rr;
                    mx = std::max(mx, (double)std::fabs(g - rr));
                }
                const double cos_sim = dot / std::sqrt(na * nb + 1e-30);
                std::fprintf(stderr, "[dory2-npu] probe fused_mlp L1 (runlist=%d): cos=%.6f maxabs=%.5f nonfinite=%d got0=%.5f ref0=%.5f npu=%.2fms cpu=%.2fms\n",
                             (int)lp.has_mlp_rl, cos_sim, mx, bad, got[0], ref_out[0], npu_ms, cpu_ms);
            }
            // 3c) NPU FlashAttention prefill (dory2_attn_pf.xclbin, L=512 vs CPU attn_batch)
            if (use_npu_attn) {
                const int Ltest = 512;
                constexpr int QDIM = N_HEAD * HEAD_DIM;
                constexpr int KDIM = N_HEAD_KV * HEAD_DIM;
                std::vector<float> qf((size_t)Ltest * QDIM);
                std::vector<uint16_t> k16((size_t)Ltest * KDIM), v16((size_t)Ltest * KDIM);
                for (int t = 0; t < Ltest; ++t) {
                    for (int j = 0; j < QDIM; ++j) qf[(size_t)t * QDIM + j] = std::sin(0.013f * (j + 1) + 0.07f * t) * 0.5f;
                    for (int j = 0; j < KDIM; ++j) {
                        k16[(size_t)t * KDIM + j] = dory2_mm::f32_to_bf16_rne(std::cos(0.011f * (j + 1) + 0.05f * t) * 0.5f);
                        v16[(size_t)t * KDIM + j] = dory2_mm::f32_to_bf16_rne(std::sin(0.017f * (j + 1) + 0.09f * t) * 0.5f);
                    }
                }
                // CPU ref
                std::vector<float> ref((size_t)Ltest * QDIM), got((size_t)Ltest * QDIM);
                const float sc = 1.f / std::sqrt((float)HEAD_DIM);
                auto tc0 = std::chrono::steady_clock::now();
                dory2_pool::parallel_for(N_HEAD, [&](int h) {
                    const int hk = h / 3;
                    std::vector<float> scores(Ltest);
                    for (int t = 0; t < Ltest; ++t) {
                        const float* qh = qf.data() + (size_t)t * QDIM + h * HEAD_DIM;
                        float mx = -1e30f;
                        for (int u = 0; u <= t; ++u) {
                            const uint16_t* ku = k16.data() + (size_t)u * KDIM + hk * HEAD_DIM;
                            float d = 0.f;
                            for (int z = 0; z < HEAD_DIM; ++z) d += qh[z] * bf16f(ku[z]);
                            d *= sc; scores[u] = d; if (d > mx) mx = d;
                        }
                        float sum = 0.f;
                        for (int u = 0; u <= t; ++u) { scores[u] = std::exp(scores[u] - mx); sum += scores[u]; }
                        float* oh = ref.data() + (size_t)t * QDIM + h * HEAD_DIM;
                        std::memset(oh, 0, HEAD_DIM * sizeof(float));
                        const float inv = 1.f / sum;
                        for (int u = 0; u <= t; ++u) {
                            const uint16_t* vu = v16.data() + (size_t)u * KDIM + hk * HEAD_DIM;
                            const float w = scores[u] * inv;
                            for (int z = 0; z < HEAD_DIM; ++z) oh[z] += w * bf16f(vu[z]);
                        }
                    }
                });
                const double cpu_ms = ms_between(tc0, std::chrono::steady_clock::now());
                // NPU
                if (Ltest > attn_kv_cap) {
                    attn_kv_bo = attn_io_app->create_bo_buffer<bf16>(1024u * 2048u);
                    attn_kv_cap = 1024;
                }
                const AttnKey akey{0u, (uint32_t)Ltest, (uint32_t)Ltest};
                auto ait = attn_apps.find(akey);
                if (ait == attn_apps.end()) {
                    auto app = std::make_unique<npu_app>(attn_mgr->create_app());
                    dory2_q4k::gen_dory2_attn_pf_seq(app->seq(), 0u, (uint32_t)Ltest, (uint32_t)Ltest);
                    ait = attn_apps.emplace(akey, std::move(app)).first;
                }
                auto run_once = [&]() {
                    const size_t slab = (size_t)Ltest * 512u;
                    uint16_t* kv_dst = reinterpret_cast<uint16_t*>(attn_kv_bo.data());
                    for (int u = 0; u < Ltest; ++u) {
                        std::memcpy(kv_dst + u * 512, k16.data() + u * KDIM, 512 * sizeof(uint16_t));
                        std::memcpy(kv_dst + slab + u * 512, k16.data() + u * KDIM + 512, 512 * sizeof(uint16_t));
                        std::memcpy(kv_dst + slab * 2 + u * 512, v16.data() + u * KDIM, 512 * sizeof(uint16_t));
                        std::memcpy(kv_dst + slab * 3 + u * 512, v16.data() + u * KDIM + 512, 512 * sizeof(uint16_t));
                    }
                    attn_kv_bo.sync_to_device_bytes((size_t)Ltest * 2048u * sizeof(bf16));
                    dory2_mm::f32_to_bf16_fast(qf.data(), reinterpret_cast<uint16_t*>(attn_q_bo.data()), Ltest * QDIM);
                    attn_q_bo.sync_to_device_bytes((size_t)Ltest * QDIM * sizeof(bf16));
                    (*ait->second)(attn_y_bo, attn_q_bo, attn_kv_bo);
                    attn_y_bo.sync_from_device_bytes((size_t)Ltest * QDIM * sizeof(bf16));
                    dory2_mm::bf16_to_f32_fast(reinterpret_cast<const uint16_t*>(attn_y_bo.data()), got.data(), Ltest * QDIM);
                };
                run_once();
                auto tn0 = std::chrono::steady_clock::now();
                run_once();
                const double npu_ms = ms_between(tn0, std::chrono::steady_clock::now());
                double dot = 0.0, na = 0.0, nb = 0.0, mx = 0.0;
                int bad = 0;
                for (size_t j = 0; j < ref.size(); ++j) {
                    const float g = got[j], rr = ref[j];
                    if (!(g == g) || !std::isfinite(g)) { ++bad; continue; }
                    dot += (double)g * rr; na += (double)g * g; nb += (double)rr * rr;
                    mx = std::max(mx, (double)std::fabs(g - rr));
                }
                std::fprintf(stderr, "[dory2-npu] probe attn_pf (L=%d): cos=%.6f maxabs=%.5f nonfinite=%d npu=%.2fms cpu=%.2fms\n",
                             Ltest, dot / std::sqrt(na * nb + 1e-30), mx, bad, npu_ms, cpu_ms);
            }
            // 4) lm_head (Din=3072, Dout=131072), L=1 (and L=8 if mvm8)
            {
                const int Lb = use_npu_mvm8 ? 8 : 1;
                std::vector<float> xb((size_t)Lb * H);
                for (int t = 0; t < Lb; ++t)
                    for (int i = 0; i < H; ++i)
                        xb[(size_t)t * H + i] = std::sin(0.003f * (i + 1) + 0.19f * t) * 0.2f;
                for (int Ltest : (use_npu_mvm8 ? std::vector<int>{1, 8} : std::vector<int>{1})) {
                    std::vector<float> ref((size_t)Ltest * VOCAB), got((size_t)Ltest * VOCAB);
                    auto tc0 = std::chrono::steady_clock::now();
                    if (use_npu_q4k) {
                        dory2_q4k::linear_q4k_from_blocks(lm_head_bo.data(), xb.data(), Ltest, H, ref.data(), VOCAB);
                    } else {
                        dory2_mm::linear_mix_from_units(lm_head_bo.data(), lm_head_bands, xb.data(), Ltest, H, ref.data());
                    }
                    const double cpu_ms = ms_between(tc0, std::chrono::steady_clock::now());
                    mm_lmhead_batch(xb.data(), Ltest, got, true);
                    auto tn0 = std::chrono::steady_clock::now();
                    mm_lmhead_batch(xb.data(), Ltest, got, true);
                    const double npu_ms = ms_between(tn0, std::chrono::steady_clock::now());
                    double dot = 0.0, na = 0.0, nb = 0.0, mx = 0.0;
                    int bad = 0;
                    for (size_t i = 0; i < (size_t)Ltest * VOCAB; ++i) {
                        const float g = got[i], r = ref[i];
                        if (!(g == g) || !std::isfinite(g)) { ++bad; continue; }
                        dot += (double)g * r; na += (double)g * g; nb += (double)r * r;
                        mx = std::max(mx, (double)std::fabs(g - r));
                    }
                    const double cos_sim = dot / std::sqrt(na * nb + 1e-30);
                    const double gbps = ((double)lm_head_bo.size() / 1e9) / (npu_ms * 1e-3);
                    std::fprintf(stderr,
                        "[dory2-npu] probe lm_head (L=%d Din=%d Dout=%d q4k=%d): cos=%.6f maxabs=%.5f nonfinite=%d got0=%.5f ref0=%.5f npu=%.2fms (%.1f GB/s) cpu=%.2fms\n",
                        Ltest, H, VOCAB, (int)use_npu_q4k, cos_sim, mx, bad, got[0], ref[0], npu_ms, gbps, cpu_ms);
                }
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[dory2-npu] probe FAILED: %s\n", e.what());
        }
    }

    // ---- context / load ----------------------------------------------------
    void clear_context() {
        ctx = 0;
        recent_tokens.clear();
        k1_ema = 0.78f;
        k1_cooldown = 0;
        spec_cycles = spec_accepted_total = spec_drafted_total = spec_ngram_hits = spec_k1_hits = 0;
        // Keep small KV buffers (<= 8192) allocated across requests; release huge slots to OS.
        trim_kv_if_huge(kv);
        if (attn_kv_cap > 8192) {
            attn_kv_bo = buffer<bf16>();
            attn_kv_cap = 0;
        }
        for (auto& p : gst) {
            for (auto& s : p.second) {
                std::fill(s->S.begin(), s->S.end(), 0.f);
                std::fill(s->hist.begin(), s->hist.end(), 0.f);
            }
        }
    }
    void alloc_kv() {
        // Dynamic on-demand KV allocation (grows in 1024-token chunks per slot).
        if (kv.size() != 15) kv.resize(15);
    }

    void init_dec_runs_for_layer(int i) {
        LayerPack& lp = layer_w[i];
        for (int s = 0; s < 2; ++s) {
            const size_t w_off = (s == 0) ? 0 : lp.off_second;
            if (use_npu_q4k) {
                lp.q4k_kchunks[s] = (uint32_t)(lp.din[s] / 3072);
                npu_app& qapp = get_q4k_app(w_off, (uint32_t)lp.dout[s], lp.q4k_kchunks[s]);
                lp.q4k_run[s] = qapp.create_run(y_bo_q4k, x_bo_q4k, lp.bo);
                if (use_npu_mvm8) {
                    npu_app& m8app = get_mvm8_app(w_off, (uint32_t)lp.dout[s], lp.q4k_kchunks[s]);
                    lp.mvm8_run[s] = m8app.create_run(y_bo_mvm8, x_bo_mvm8, lp.bo);
                }
            } else {
                lp.nb_dec[s] = dory2_mm::mix_nb(1u, (uint32_t)lp.dout[s]);
                lp.rp_dec[s] = dory2_mm::mix_rows_padded(1u, (uint32_t)lp.dout[s]);
                npu_app& app = get_mm_app(w_off, lp.rp_dec[s], (uint32_t)lp.din[s], (uint32_t)lp.dout[s], lp.bands[s]);
                lp.dec_run[s] = app.create_run(y_bo_dec, x_bo_dec, lp.bo);
                if (use_npu_mvm) {
                    npu_app& mvm_app = get_mvm_app(w_off, (uint32_t)lp.din[s], lp.bands[s]);
                    lp.mvm_run[s] = mvm_app.create_run(y_bo_mvm, x_bo_mvm, lp.bo);
                }
            }
        }
    }

    void pack_q4k_concat(Q4NX& q4nx, const std::vector<std::string>& names, const std::vector<int>& rows_list,
                         int total_rows, int cols, u8* dst, const float* col_scales, const float* row_scales = nullptr) {
        size_t total_q8 = 0;
        for (int r : rows_list) total_q8 += (size_t)(r / 32) * (size_t)(cols / 256) * dory2_mm::MIX_Q80_BLOCK_BYTES;
        std::vector<u8> combined(total_q8);
        size_t off = 0;
        for (size_t idx = 0; idx < names.size(); ++idx) {
            bytes tmp;
            std::string dt = q4nx.load_weights(tmp, names[idx]);
            if (dt != "I8") throw std::runtime_error("dory2_npu: expected I8 for Q4_K pack: " + names[idx]);
            const size_t expected = (size_t)(rows_list[idx] / 32) * (size_t)(cols / 256) * dory2_mm::MIX_Q80_BLOCK_BYTES;
            if (tmp.size() != expected) throw std::runtime_error("dory2_npu: bad Q8_0 size for " + names[idx]);
            std::memcpy(combined.data() + off, tmp.data(), expected);
            off += expected;
        }
        dory2_q4k::requant_q80_to_q4k_blocks(dst, combined.data(), total_rows, cols, col_scales, row_scales);
    }

    void load_weights(Q4NX& q4nx) {
        const auto t_load0 = std::chrono::steady_clock::now();
        const bool force_host = std::getenv("FLM_DORY2_HOST") != nullptr;
        npu_active = (npu != nullptr) && !force_host;
        use_npu_mm = npu_active && env_flag("DORY2_NPU_MM", true);
        use_npu_decode = use_npu_mm && env_flag("DORY2_NPU_DECODE", true);
        use_npu_lmhead = use_npu_mm && env_flag("DORY2_NPU_LMHEAD", true);
        do_probe = npu_active && env_flag("DORY2_NPU_PROBE", false);
        do_xref = env_flag("DORY2_XREF", false);
        spec_enabled = env_flag("DORY2_SPEC", true);
        spec_k1_enabled = env_flag("DORY2_SPEC_K1", false);
        profile_level = env_int("DORY2_PROFILE", 0);

        if (const char* da = std::getenv("DORY2_DUMP_AWQ"); da && da[0]) {
            dump_awq_path = da;
            awq_acc.resize(N_LAYERS);
        }

        if (const char* qv = std::getenv("DORY2_QUANT"); qv && qv[0]) {
            quant_mode = qv;
            if (quant_mode != "q4k" && quant_mode != "mix" && quant_mode != "q4" && quant_mode != "q8") {
                std::fprintf(stderr, "[dory2-npu] unknown DORY2_QUANT=%s, falling back to q4k\n", quant_mode.c_str());
                quant_mode = "q4k";
            }
        } else {
            quant_mode = "q4k";
        }
        const bool lmhead_q4 = env_flag("DORY2_LMHEAD_Q4", false);
        const int Q4 = dory2_mm::MIX_FMT_Q4_1;
        const int Q8 = dory2_mm::MIX_FMT_Q8_0;
        const int fmt_mlp      = (quant_mode == "q8") ? Q8 : Q4;
        const int fmt_attn_qkv = (quant_mode == "q8") ? Q8 : Q4;
        const int fmt_attn_o   = (quant_mode == "q4") ? Q4 : Q8;
        const int fmt_gdp_vkq  = (quant_mode == "q8") ? Q8 : Q4;
        const int fmt_gdp_z    = (quant_mode == "q4") ? Q4 : Q8;
        const int fmt_gdp_out  = (quant_mode == "q4") ? Q4 : Q8;
        lmhead_fmt             = lmhead_q4 ? Q4 : Q8;
        size_t total_weight_bo = 0;

        std::vector<std::vector<float>> awq_s0, awq_s1;
        std::vector<float> awq_slm;

        npu_app* bo_creator = nullptr;
        if (npu_active) {
            const std::string dir = resolve_xclbin_dir();
            const std::string q4k_path = utils::path_join(dir, "dory2_mvm_q4k.xclbin");
            const std::string mvm8_path = utils::path_join(dir, "dory2_mvm8_q4k.xclbin");
            std::error_code ec;
            if (quant_mode == "q4k" && std::filesystem::is_regular_file(q4k_path, ec)) {
                use_npu_q4k = use_npu_mm;
                use_fused_mlp = use_npu_q4k && dump_awq_path.empty() && env_flag("DORY2_FUSED_MLP", true);
                use_npu_mvm8 = use_npu_q4k && std::filesystem::is_regular_file(mvm8_path, ec) && env_flag("DORY2_NPU_MVM8", true);
                if (dump_awq_path.empty() && env_flag("DORY2_AWQ", true)) {
                    const std::string awq_path = resolve_awq_path();
                    if (load_awq_file(awq_path, awq_s0, awq_s1, awq_slm)) {
                        use_awq = true;
                        std::fprintf(stderr, "[dory2-awq] loaded AWQ scales from %s\n", awq_path.c_str());
                    }
                }
                std::fprintf(stderr, "[dory2-npu] Q4_K mode: registering %s (mvm8=%d awq=%d spec=%d spec_k1=%d K=%d)\n",
                             q4k_path.c_str(), (int)use_npu_mvm8, (int)use_awq,
                             (int)spec_enabled, (int)spec_k1_enabled, K);
                q4k_mgr = npu->register_xclbin(q4k_path);
                if (!q4k_mgr) throw std::runtime_error("dory2_npu: failed to register " + q4k_path);
                q4k_io_app = std::make_unique<npu_app>(q4k_mgr->create_app());
                x_bo_q4k = q4k_io_app->create_bo_buffer<bf16>((size_t)4 * dory2_q4k::Q4K_M1_X_BF16);
                h_bo_mlp = q4k_io_app->create_bo_buffer<bf16>((size_t)4 * dory2_q4k::Q4K_M1_X_BF16);
                std::memset(h_bo_mlp.data(), 0, h_bo_mlp.size() * sizeof(bf16));
                for (int kc = 0; kc < 4; ++kc) {
                    int32_t* hdr = reinterpret_cast<int32_t*>(h_bo_mlp.data() + (size_t)kc * dory2_q4k::Q4K_M1_X_BF16);
                    hdr[0] = H / 1024;  // 3 rounds
                    hdr[1] = dory2_q4k::Q4K_FLAG_ACCUM_K4;
                    hdr[2] = kc;
                    hdr[3] = 4;
                }
                h_bo_mlp.sync_to_device();
                y_bo_q4k = q4k_io_app->create_bo_buffer<bf16>((size_t)VOCAB);
                bo_creator = q4k_io_app.get();
                if (use_npu_mvm8) {
                    std::fprintf(stderr, "[dory2-npu] registering %s (16-ch M=8 verify/prefill)\n", mvm8_path.c_str());
                    mvm8_mgr = npu->register_xclbin(mvm8_path);
                    if (!mvm8_mgr) throw std::runtime_error("dory2_npu: failed to register " + mvm8_path);
                    mvm8_io_app = std::make_unique<npu_app>(mvm8_mgr->create_app());
                    x_bo_mvm8 = mvm8_io_app->create_bo_buffer<u8>((size_t)4 * dory2_q4k::Q4K_M8_CHUNK_BYTES);
                    y_bo_mvm8 = mvm8_io_app->create_bo_buffer<bf16>((size_t)8 * VOCAB);
                }
                const std::string pf_q4k_path = utils::path_join(dir, "dory2_prefill_q4k.xclbin");
                use_npu_pf_q4k = use_npu_q4k && std::filesystem::is_regular_file(pf_q4k_path, ec) &&
                                 env_flag("DORY2_NPU_PREFILL_Q4K", true);
                prefill_q4k_min_L = std::max(2, env_int("DORY2_PREFILL_MIN_L", 25));
                prefill_loops = env_int("DORY2_PREFILL_LOOPS", 0);
                if (prefill_loops <= 0) prefill_loops = 0;
                else prefill_loops = std::clamp(prefill_loops, 1, K);
                prefill_loops_tail = std::clamp(env_int("DORY2_PREFILL_TAIL", 1), 1, 16);
                prefill_loops_min_L = std::max(2, env_int("DORY2_PREFILL_LOOPS_MIN_L", 32));
                prefill_chunk = std::clamp(env_int("DORY2_PREFILL_CHUNK", 512), 32, 4096);
                max_batch_slots = std::clamp(env_int("DORY2_BATCH", MAX_BATCH_SLOTS), 1, MAX_BATCH_SLOTS);
                if (use_npu_pf_q4k) {
                    std::fprintf(stderr, "[dory2-npu] registering %s (wide Q4_K GEMM M=64..512, min_L=%d)\n",
                                 pf_q4k_path.c_str(), prefill_q4k_min_L);
                    pf_q4k_mgr = npu->register_xclbin(pf_q4k_path);
                    if (!pf_q4k_mgr) throw std::runtime_error("dory2_npu: failed to register " + pf_q4k_path);
                    pf_q4k_io_app = std::make_unique<npu_app>(pf_q4k_mgr->create_app());
                    x_bo_pf_q4k = pf_q4k_io_app->create_bo_buffer<bf16>((size_t)512 * FF);
                    y_bo_pf_q4k = pf_q4k_io_app->create_bo_buffer<bf16>((size_t)512 * (CD + VD));
                }
                const std::string sw_path = utils::path_join(dir, "dory2.switches");
                const bool has_sw = std::filesystem::is_regular_file(sw_path, ec);
                const char* env_gdp = std::getenv("DORY2_NPU_GDP");
                const bool gdp_explicit_on  = (env_gdp != nullptr && env_gdp[0] != '\0' && env_gdp[0] != '0');
                gdp_min_L = std::max(1, env_int("DORY2_NPU_GDP_MIN_L", 32));
                use_npu_gdp_multi = env_flag("DORY2_NPU_GDP_MULTI", false);
                int sw_count = 0;
#if !defined(FLM_USE_HRX)
                if (gdp_explicit_on && has_sw) {
                    if (pf_q4k_mgr && sw_pf.ensure(pf_q4k_mgr, sw_path)) {
                        gdp_sw_ready[GDP_CTX_PF] = true;
                        gdp_sw_in[GDP_CTX_PF]  = pf_q4k_io_app->create_bo_buffer<u8>((size_t)16 * 1024 * 1024);
                        gdp_sw_out[GDP_CTX_PF] = pf_q4k_io_app->create_bo_buffer<u8>((size_t)4 * 1024 * 1024);
                        ++sw_count;
                    }
                    if (q4k_mgr && sw_mvm.ensure(q4k_mgr, sw_path)) {
                        gdp_sw_ready[GDP_CTX_MVM] = true;
                        gdp_sw_in[GDP_CTX_MVM]  = q4k_io_app->create_bo_buffer<u8>((size_t)2 * 1024 * 1024);
                        gdp_sw_out[GDP_CTX_MVM] = q4k_io_app->create_bo_buffer<u8>((size_t)1 * 1024 * 1024);
                        ++sw_count;
                    }
                    if (mvm8_mgr && sw_mvm8.ensure(mvm8_mgr, sw_path)) {
                        gdp_sw_ready[GDP_CTX_MVM8] = true;
                        gdp_sw_in[GDP_CTX_MVM8]  = mvm8_io_app->create_bo_buffer<u8>((size_t)16 * 1024 * 1024);
                        gdp_sw_out[GDP_CTX_MVM8] = mvm8_io_app->create_bo_buffer<u8>((size_t)8 * 1024 * 1024);
                        ++sw_count;
                    }
                    if (sw_count > 0) {
                        std::fprintf(stderr, "[dory2-npu] loaded warm switches %s (pf=%d mvm=%d mvm8=%d, min_L=%d)\n",
                                     sw_path.c_str(), (int)gdp_sw_ready[0], (int)gdp_sw_ready[1], (int)gdp_sw_ready[2], gdp_min_L);
                    }
                }
#endif
                use_npu_gdp = (sw_count > 0) && gdp_explicit_on;
                const std::string gdp_path = utils::path_join(dir, "dory2_gdp.xclbin");
                if (!use_npu_gdp && gdp_explicit_on && std::filesystem::is_regular_file(gdp_path, ec)) {
                    std::fprintf(stderr, "[dory2-npu] registering standalone %s (no switches, min_L=%d)\n",
                                 gdp_path.c_str(), gdp_min_L);
                    gdp_mgr = npu->register_xclbin(gdp_path);
                    if (!gdp_mgr) throw std::runtime_error("dory2_npu: failed to register " + gdp_path);
                    gdp_io_app = std::make_unique<npu_app>(gdp_mgr->create_app());
                    gdp_in_bo = gdp_io_app->create_bo_buffer<u8>((size_t)16 * 1024 * 1024);
                    gdp_out_bo = gdp_io_app->create_bo_buffer<u8>((size_t)16 * 1024 * 1024);
                    use_npu_gdp = true;
                }
                if (prefill_loops > 0 && prefill_loops < K) {
                    std::fprintf(stderr, "[dory2-npu] fast prefill DORY2_PREFILL_LOOPS=%d (tail=%d min_L=%d -> K=%d)\n",
                                 prefill_loops, prefill_loops_tail, prefill_loops_min_L, K);
                }
                const std::string attn_path = utils::path_join(dir, "dory2_attn_pf.xclbin");
                attn_npu_min_L = std::max(128, env_int("DORY2_NPU_ATTN_MIN_L", 128));
                if (std::filesystem::is_regular_file(attn_path, ec) && env_flag("DORY2_NPU_ATTN", true)) {
                    std::fprintf(stderr, "[dory2-npu] registering %s (FlashAttention DH=128 GQA 1:3, min_L=%d)\n",
                                 attn_path.c_str(), attn_npu_min_L);
                    attn_mgr = npu->register_xclbin(attn_path);
                    if (!attn_mgr) throw std::runtime_error("dory2_npu: failed to register " + attn_path);
                    attn_io_app = std::make_unique<npu_app>(attn_mgr->create_app());
                    attn_q_bo = attn_io_app->create_bo_buffer<bf16>((size_t)512 * N_HEAD * HEAD_DIM);
                    attn_y_bo = attn_io_app->create_bo_buffer<bf16>((size_t)512 * N_HEAD * HEAD_DIM);
                    attn_kv_bo = attn_io_app->create_bo_buffer<bf16>((size_t)2048 * 2048u);
                    attn_kv_cap = 2048;
                    use_npu_attn = true;
                }
            } else {
                if (quant_mode == "q4k") {
                    std::fprintf(stderr, "[dory2-npu] dory2_mvm_q4k.xclbin not found, falling back to mix\n");
                    quant_mode = "mix";
                }
                const std::string pf = utils::path_join(dir, "prefill.xclbin");
                const std::string mvm_path = utils::path_join(dir, "dory2_mvm_mix.xclbin");
                const bool has_mvm = std::filesystem::is_regular_file(mvm_path, ec);
                use_npu_mvm = use_npu_decode && has_mvm && env_flag("DORY2_NPU_MVM", true);
                std::fprintf(stderr, "[dory2-npu] registering %s (mm=%d decode=%d mvm=%d lmhead=%d quant=%s K=%d lmhead_fmt=%s)\n",
                             pf.c_str(), (int)use_npu_mm, (int)use_npu_decode, (int)use_npu_mvm,
                             (int)use_npu_lmhead, quant_mode.c_str(), K, lmhead_fmt == Q4 ? "Q4_1" : "Q8_0");
                mm_mgr = npu->register_xclbin(pf);
                if (!mm_mgr) throw std::runtime_error("dory2_npu: failed to register " + pf);
                io_app = std::make_unique<npu_app>(mm_mgr->create_app());
                x_bo_dec = io_app->create_bo_buffer<u8>((size_t)256 * FF * 9 / 8);
                std::memset(x_bo_dec.data(), 0, x_bo_dec.size());
                x_bo_dec.sync_to_device();
                y_bo_dec = io_app->create_bo_buffer<bf16>((size_t)64 * VOCAB);
                x_bo_pf = io_app->create_bo_buffer<u8>((size_t)NPU_MM_CHUNK * FF * 9 / 8);
                y_bo_pf = io_app->create_bo_buffer<bf16>((size_t)NPU_MM_CHUNK * (CD + VD));
                bo_creator = io_app.get();
                if (use_npu_mvm) {
                    std::fprintf(stderr, "[dory2-npu] registering %s (16-ch M=1 decode)\n", mvm_path.c_str());
                    mvm_mgr = npu->register_xclbin(mvm_path);
                    if (!mvm_mgr) throw std::runtime_error("dory2_npu: failed to register " + mvm_path);
                    mvm_io_app = std::make_unique<npu_app>(mvm_mgr->create_app());
                    x_bo_mvm = mvm_io_app->create_bo_buffer<bf16>((size_t)dory2_mm::MVM_MAX_DIN);
                    std::memset(x_bo_mvm.data(), 0, x_bo_mvm.size() * sizeof(bf16));
                    x_bo_mvm.sync_to_device();
                    y_bo_mvm = mvm_io_app->create_bo_buffer<bf16>((size_t)VOCAB);
                }
            }
            layer_w.resize(N_LAYERS);
        }

        auto add = [&](const std::string& n) { load_one(q4nx, n); };
        add("model.embed_tokens.weight");
        add("model.norm.weight");
        if (npu_active) {
            if (use_npu_q4k) {
                const size_t lm_bytes = dory2_q4k::q4k_bytes(VOCAB, H);
                lm_head_bo = bo_creator->create_bo_buffer<u8>(lm_bytes);
                pack_q4k_concat(q4nx, {"lm_head.weight"}, {VOCAB}, VOCAB, H, lm_head_bo.data(),
                                use_awq ? awq_slm.data() : nullptr);
                lm_head_bo.sync_to_device();
                total_weight_bo += lm_bytes;
                npu_app& qapp = get_q4k_app(0, (uint32_t)VOCAB, 1);
                q4k_run_lmhead = qapp.create_run(y_bo_q4k, x_bo_q4k, lm_head_bo);
                if (use_npu_mvm8) {
                    npu_app& m8app = get_mvm8_app(0, (uint32_t)VOCAB, 1);
                    mvm8_run_lmhead = m8app.create_run(y_bo_mvm8, x_bo_mvm8, lm_head_bo);
                }
            } else {
                const size_t lm_bytes = dory2_mm::unit_bytes_fmt(VOCAB, H, lmhead_fmt);
                lm_head_bo = bo_creator->create_bo_buffer<u8>(lm_bytes);
                pack_tensor_into_bo(q4nx, "lm_head.weight", lm_head_bo.data(), VOCAB, H, lmhead_fmt);
                lm_head_bo.sync_to_device();
                total_weight_bo += lm_bytes;
                lm_head_bands = {{0, (uint32_t)VOCAB, lmhead_fmt}};
                lmhead_nb_dec = dory2_mm::mix_nb(1u, (uint32_t)VOCAB);
                lmhead_rp_dec = dory2_mm::mix_rows_padded(1u, (uint32_t)VOCAB);
                npu_app& lm_app = get_mm_app(0, lmhead_rp_dec, (uint32_t)H, (uint32_t)VOCAB, lm_head_bands);
                dec_run_lmhead = lm_app.create_run(y_bo_dec, x_bo_dec, lm_head_bo);
                if (use_npu_mvm) {
                    npu_app& lm_mvm_app = get_mvm_app(0, (uint32_t)H, lm_head_bands);
                    mvm_run_lmhead = lm_mvm_app.create_run(y_bo_mvm, x_bo_mvm, lm_head_bo);
                }
            }
        } else {
            add("lm_head.weight");
        }

        add("model.loop_conditioner.mlp.0.weight"); add("model.loop_conditioner.mlp.0.bias");
        add("model.loop_conditioner.mlp.2.weight"); add("model.loop_conditioner.mlp.2.bias");
        add("model.loop_seam.entry_norm.weight");
        add("model.loop_seam.entry_gamma.weight"); add("model.loop_seam.entry_gamma.bias");
        add("model.loop_seam.entry_beta.weight"); add("model.loop_seam.entry_beta.bias");
        add("model.loop_seam.exit_gate.weight"); add("model.loop_seam.exit_gate.bias");
        add("model.loop_seam.input_mix.weight"); add("model.loop_seam.input_mix.bias");
        add("model.state_update.proj.weight"); add("model.state_update.proj.bias");
        add("model.state_update.base_alpha_raw");

        if (use_npu_q4k) {
            const size_t su_bytes = dory2_q4k::q4k_bytes(H, H);
            su_bo = bo_creator->create_bo_buffer<u8>(su_bytes);
            dory2_q4k::quantize_bf16_to_q4k_blocks(su_bo.data(), bfptr("model.state_update.proj.weight"), H, H, nullptr);
            su_bo.sync_to_device();
            total_weight_bo += su_bytes;
            npu_app& su_app = get_q4k_app(0, (uint32_t)H, 1);
            q4k_run_su = su_app.create_run(y_bo_q4k, x_bo_q4k, su_bo);
            if (use_npu_mvm8) {
                npu_app& su8_app = get_mvm8_app(0, (uint32_t)H, 1);
                mvm8_run_su = su8_app.create_run(y_bo_mvm8, x_bo_mvm8, su_bo);
            }
        }

        for (int i = 0; i < N_LAYERS; ++i) {
            const std::string p = dory2::L(i, "");
            add(p + "input_layernorm.weight");
            if (i >= N_IN) {
                const std::string lc = p + "loop_conditioning.";
                add(lc + "gamma_head.weight"); add(lc + "gamma_head.bias");
                add(lc + "beta_head.weight"); add(lc + "beta_head.bias");
                add(lc + "gate_head.weight"); add(lc + "gate_head.bias");
                add(lc + "adapter_gate.weight"); add(lc + "adapter_gate.bias");
                add(lc + "up_proj.weight"); add(lc + "down_proj.weight");
            }
            const char kind = LAYER_PATTERN[i];
            if (kind == '-') {
                if (npu_active && use_npu_q4k) {
                    const size_t b_up = dory2_q4k::q4k_bytes(FF, H);
                    const size_t b_down = dory2_q4k::q4k_bytes(H, FF);
                    layer_w[i].bo = bo_creator->create_bo_buffer<u8>(b_up + b_down);
                    total_weight_bo += b_up + b_down;
                    layer_w[i].off_second = b_up;
                    layer_w[i].din[0] = H;  layer_w[i].dout[0] = FF;
                    layer_w[i].din[1] = FF; layer_w[i].dout[1] = H;
                    u8* dst = layer_w[i].bo.data();
                    std::vector<float> up_row_scales;
                    if (use_fused_mlp && use_awq && awq_s1[i].size() == (size_t)FF) {
                        up_row_scales.resize((size_t)FF);
                        for (int r = 0; r < FF; ++r) up_row_scales[r] = 1.f / std::sqrt(std::max(awq_s1[i][r], 1e-12f));
                    }
                    pack_q4k_concat(q4nx, {p + "ffn.up_proj.weight"}, {FF}, FF, H, dst,
                                    use_awq ? awq_s0[i].data() : nullptr,
                                    up_row_scales.empty() ? nullptr : up_row_scales.data());
                    pack_q4k_concat(q4nx, {p + "ffn.down_proj.weight"}, {H}, H, FF, dst + b_up,
                                    use_awq ? awq_s1[i].data() : nullptr);
                    layer_w[i].bo.sync_to_device();
                    init_dec_runs_for_layer(i);
                    if (use_fused_mlp) {
                        auto& up_app_ptr = q4k_mlp_up_apps[0];
                        if (!up_app_ptr) {
                            up_app_ptr = std::make_unique<npu_app>(q4k_mgr->create_app());
                            dory2_q4k::gen_dory2_mvm_q4k_mlp_up_seq(up_app_ptr->seq(), 0);
                        }
                        auto& dn_app_ptr = q4k_mlp_down_apps[b_up];
                        if (!dn_app_ptr) {
                            dn_app_ptr = std::make_unique<npu_app>(q4k_mgr->create_app());
                            dory2_q4k::gen_dory2_mvm_q4k_k4_seq(dn_app_ptr->seq(), (uint32_t)H, b_up);
                        }
                        layer_w[i].mlp_up_run   = up_app_ptr->create_run(h_bo_mlp, x_bo_q4k, layer_w[i].bo);
                        layer_w[i].mlp_down_run = dn_app_ptr->create_run(y_bo_q4k, h_bo_mlp, layer_w[i].bo);
                        if (!npu->is_preemption_enabled()) {
                            layer_w[i].mlp_rl = q4k_mgr->create_runlist();
                            layer_w[i].mlp_rl.add(layer_w[i].mlp_up_run);
                            layer_w[i].mlp_rl.add(layer_w[i].mlp_down_run);
                            layer_w[i].has_mlp_rl = true;
                        }
                    }
                } else if (npu_active) {
                    const size_t b_up = dory2_mm::unit_bytes_fmt(FF, H, fmt_mlp);
                    const size_t b_down = dory2_mm::unit_bytes_fmt(H, FF, fmt_mlp);
                    layer_w[i].bo = bo_creator->create_bo_buffer<u8>(b_up + b_down);
                    total_weight_bo += b_up + b_down;
                    layer_w[i].off_second = b_up;
                    layer_w[i].din[0] = H;  layer_w[i].dout[0] = FF;
                    layer_w[i].din[1] = FF; layer_w[i].dout[1] = H;
                    layer_w[i].bands[0] = {{0, (uint32_t)FF, fmt_mlp}};
                    layer_w[i].bands[1] = {{0, (uint32_t)H, fmt_mlp}};
                    u8* dst = layer_w[i].bo.data();
                    pack_tensor_into_bo(q4nx, p + "ffn.up_proj.weight", dst, FF, H, fmt_mlp);
                    pack_tensor_into_bo(q4nx, p + "ffn.down_proj.weight", dst + b_up, H, FF, fmt_mlp);
                    layer_w[i].bo.sync_to_device();
                    init_dec_runs_for_layer(i);
                } else {
                    add(p + "ffn.up_proj.weight");
                    add(p + "ffn.down_proj.weight");
                }
            } else if (kind == '*') {
                if (npu_active && use_npu_q4k) {
                    const int QDIM = N_HEAD * HEAD_DIM;
                    const int KDIM = N_HEAD_KV * HEAD_DIM;
                    const size_t b_qkv = dory2_q4k::q4k_bytes(QDIM + 2 * KDIM, H);
                    const size_t b_o = dory2_q4k::q4k_bytes(H, H);
                    layer_w[i].bo = bo_creator->create_bo_buffer<u8>(b_qkv + b_o);
                    total_weight_bo += b_qkv + b_o;
                    layer_w[i].off_second = b_qkv;
                    layer_w[i].din[0] = H; layer_w[i].dout[0] = QDIM + 2 * KDIM;
                    layer_w[i].din[1] = H; layer_w[i].dout[1] = H;
                    u8* dst = layer_w[i].bo.data();
                    pack_q4k_concat(q4nx, {p + "attn.q_proj.weight", p + "attn.k_proj.weight", p + "attn.v_proj.weight"},
                                    {QDIM, KDIM, KDIM}, QDIM + 2 * KDIM, H, dst,
                                    use_awq ? awq_s0[i].data() : nullptr);
                    pack_q4k_concat(q4nx, {p + "attn.o_proj.weight"}, {H}, H, H, dst + b_qkv,
                                    use_awq ? awq_s1[i].data() : nullptr);
                    layer_w[i].bo.sync_to_device();
                    init_dec_runs_for_layer(i);
                } else if (npu_active) {
                    const int QDIM = N_HEAD * HEAD_DIM;
                    const int KDIM = N_HEAD_KV * HEAD_DIM;
                    const size_t b_q = dory2_mm::unit_bytes_fmt(QDIM, H, fmt_attn_qkv);
                    const size_t b_k = dory2_mm::unit_bytes_fmt(KDIM, H, fmt_attn_qkv);
                    const size_t b_v = dory2_mm::unit_bytes_fmt(KDIM, H, fmt_attn_qkv);
                    const size_t b_o = dory2_mm::unit_bytes_fmt(H, H, fmt_attn_o);
                    const size_t off_o = b_q + b_k + b_v;
                    layer_w[i].bo = bo_creator->create_bo_buffer<u8>(off_o + b_o);
                    total_weight_bo += off_o + b_o;
                    layer_w[i].off_second = off_o;
                    layer_w[i].din[0] = H; layer_w[i].dout[0] = QDIM + 2 * KDIM;
                    layer_w[i].din[1] = H; layer_w[i].dout[1] = H;
                    layer_w[i].bands[0] = {{0, (uint32_t)(QDIM + 2 * KDIM), fmt_attn_qkv}};
                    layer_w[i].bands[1] = {{0, (uint32_t)H, fmt_attn_o}};
                    u8* dst = layer_w[i].bo.data();
                    pack_tensor_into_bo(q4nx, p + "attn.q_proj.weight", dst, QDIM, H, fmt_attn_qkv);
                    pack_tensor_into_bo(q4nx, p + "attn.k_proj.weight", dst + b_q, KDIM, H, fmt_attn_qkv);
                    pack_tensor_into_bo(q4nx, p + "attn.v_proj.weight", dst + b_q + b_k, KDIM, H, fmt_attn_qkv);
                    pack_tensor_into_bo(q4nx, p + "attn.o_proj.weight", dst + off_o, H, H, fmt_attn_o);
                    layer_w[i].bo.sync_to_device();
                    init_dec_runs_for_layer(i);
                } else {
                    add(p + "attn.q_proj.weight");
                    add(p + "attn.k_proj.weight");
                    add(p + "attn.v_proj.weight");
                    add(p + "attn.o_proj.weight");
                }
            } else {
                if (npu_active && use_npu_q4k) {
                    const size_t b_vkqz = dory2_q4k::q4k_bytes(CD + VD, H);
                    const size_t b_out = dory2_q4k::q4k_bytes(H, VD);
                    layer_w[i].bo = bo_creator->create_bo_buffer<u8>(b_vkqz + b_out);
                    total_weight_bo += b_vkqz + b_out;
                    layer_w[i].off_second = b_vkqz;
                    layer_w[i].din[0] = H;  layer_w[i].dout[0] = CD + VD;
                    layer_w[i].din[1] = VD; layer_w[i].dout[1] = H;
                    u8* dst = layer_w[i].bo.data();
                    pack_q4k_concat(q4nx,
                                    {p + "attn.v_proj.weight", p + "attn.k_proj.weight",
                                     p + "attn.q_proj.weight", p + "attn.z_proj.weight"},
                                    {M_HH * VD, M_HH * KD, KD, VD}, CD + VD, H, dst,
                                    use_awq ? awq_s0[i].data() : nullptr);
                    pack_q4k_concat(q4nx, {p + "mixer.out_proj.weight"}, {H}, H, VD, dst + b_vkqz,
                                    use_awq ? awq_s1[i].data() : nullptr);
                    layer_w[i].bo.sync_to_device();
                    init_dec_runs_for_layer(i);
                } else if (npu_active) {
                    const size_t b_v = dory2_mm::unit_bytes_fmt(M_HH * VD, H, fmt_gdp_vkq);
                    const size_t b_k = dory2_mm::unit_bytes_fmt(M_HH * KD, H, fmt_gdp_vkq);
                    const size_t b_q = dory2_mm::unit_bytes_fmt(KD, H, fmt_gdp_vkq);
                    const size_t b_z = dory2_mm::unit_bytes_fmt(VD, H, fmt_gdp_z);
                    const size_t b_out = dory2_mm::unit_bytes_fmt(H, VD, fmt_gdp_out);
                    const size_t off_z = b_v + b_k + b_q;
                    const size_t off_out = off_z + b_z;
                    layer_w[i].bo = bo_creator->create_bo_buffer<u8>(off_out + b_out);
                    total_weight_bo += off_out + b_out;
                    layer_w[i].off_second = off_out;
                    layer_w[i].din[0] = H;  layer_w[i].dout[0] = CD + VD;
                    layer_w[i].din[1] = VD; layer_w[i].dout[1] = H;
                    if (fmt_gdp_vkq == fmt_gdp_z) {
                        layer_w[i].bands[0] = {{0, (uint32_t)(CD + VD), fmt_gdp_vkq}};
                    } else {
                        layer_w[i].bands[0] = {{0, (uint32_t)CD, fmt_gdp_vkq}, {off_z, (uint32_t)VD, fmt_gdp_z}};
                    }
                    layer_w[i].bands[1] = {{0, (uint32_t)H, fmt_gdp_out}};
                    u8* dst = layer_w[i].bo.data();
                    pack_tensor_into_bo(q4nx, p + "attn.v_proj.weight", dst, M_HH * VD, H, fmt_gdp_vkq);
                    pack_tensor_into_bo(q4nx, p + "attn.k_proj.weight", dst + b_v, M_HH * KD, H, fmt_gdp_vkq);
                    pack_tensor_into_bo(q4nx, p + "attn.q_proj.weight", dst + b_v + b_k, KD, H, fmt_gdp_vkq);
                    pack_tensor_into_bo(q4nx, p + "attn.z_proj.weight", dst + off_z, VD, H, fmt_gdp_z);
                    pack_tensor_into_bo(q4nx, p + "mixer.out_proj.weight", dst + off_out, H, VD, fmt_gdp_out);
                    layer_w[i].bo.sync_to_device();
                    init_dec_runs_for_layer(i);
                } else {
                    add(p + "attn.q_proj.weight");
                    add(p + "attn.k_proj.weight");
                    add(p + "attn.v_proj.weight");
                    add(p + "attn.z_proj.weight");
                    add(p + "mixer.out_proj.weight");
                }
                add(p + "mixer.a_proj.weight");
                add(p + "mixer.b_proj.weight");
                add(p + "mixer.dt_bias");
                add(p + "mixer.conv1d.weight");
                add(p + "mixer.norm.weight");
                add(p + "mixer.ssm_a");
            }
        }
        if (npu_active) {
            std::fprintf(stderr, "[dory2-npu] quant=%s K=%d cpu_threads=%d total_weight_bo=%.2f GB loaded in %.2f s\n",
                         quant_mode.c_str(), K, dory2_pool::infer_threads(), (double)total_weight_bo / (1024.0 * 1024.0 * 1024.0),
                         ms_between(t_load0, std::chrono::steady_clock::now()) * 1e-3);
        }

        alpha = bfvec("model.state_update.base_alpha_raw");
        for (auto& v : alpha) v = softplusf(v);
        conds.clear();
        for (int k = 0; k < K; ++k) conds.push_back(make_cond((float)(k + 1) / K, 1.f));

        // Precompute all global and per-(layer, loop) host vectors & raw BF16 pointers
        embed_w = bfptr("model.embed_tokens.weight");
        state_update_w = bfptr("model.state_update.proj.weight");
        final_norm = bfvec("model.norm.weight");
        if (use_awq && awq_slm.size() == (size_t)H) {
            for (int c = 0; c < H; ++c) final_norm[c] /= awq_slm[c];
        }
        entry_norm = bfvec("model.loop_seam.entry_norm.weight");
        state_update_bias = bfvec("model.state_update.proj.bias");
        for (int k = 0; k < K; ++k) {
            seam_eg[k] = linb(conds[k], "model.loop_seam.entry_gamma.weight", "model.loop_seam.entry_gamma.bias", H, N_COND);
            for (float& v : seam_eg[k]) v += 1.f;
            seam_eb[k] = linb(conds[k], "model.loop_seam.entry_beta.weight", "model.loop_seam.entry_beta.bias", H, N_COND);
            seam_im[k] = linb(conds[k], "model.loop_seam.input_mix.weight", "model.loop_seam.input_mix.bias", H, N_COND);
            seam_exit_gate[k] = linb(conds[k], "model.loop_seam.exit_gate.weight", "model.loop_seam.exit_gate.bias", H, N_COND);
            if (k == 0) {
                for (float& v : seam_exit_gate[k]) v += 1.f;
            }
        }
        lh.resize(N_LAYERS);
        for (int i = 0; i < N_LAYERS; ++i) {
            const std::string p = dory2::L(i, "");
            LayerHost& Hw = lh[i];
            Hw.input_norm = bfvec(p + "input_layernorm.weight");
            if (use_awq && i < N_IN && awq_s0[i].size() == (size_t)H) {
                for (int c = 0; c < H; ++c) Hw.input_norm[c] /= awq_s0[i][c];
            } else if (use_awq && i >= N_IN && awq_s0[i].size() == (size_t)H) {
                awq_inv_in[i].resize((size_t)H);
                for (int c = 0; c < H; ++c) awq_inv_in[i][c] = 1.f / awq_s0[i][c];
            }
            if (i >= N_IN) {
                Hw.has_cond = true;
                const std::string lc = p + "loop_conditioning.";
                Hw.adapter_down = bfptr(lc + "down_proj.weight");
                Hw.adapter_up = bfptr(lc + "up_proj.weight");
                Hw.adapter_down_i8 = dory2_q4k::quantize_bf16_to_i8(Hw.adapter_down, N_COND, H);
                Hw.adapter_up_i8 = dory2_q4k::quantize_bf16_to_i8(Hw.adapter_up, H, N_COND);
                for (int k = 0; k < K; ++k) {
                    Hw.lc_gamma1[k] = linb(conds[k], lc + "gamma_head.weight", lc + "gamma_head.bias", H, N_COND);
                    for (float& v : Hw.lc_gamma1[k]) v += 1.f;
                    Hw.lc_beta[k] = linb(conds[k], lc + "beta_head.weight", lc + "beta_head.bias", H, N_COND);
                    Hw.lc_ag[k] = linb(conds[k], lc + "adapter_gate.weight", lc + "adapter_gate.bias", N_COND, N_COND);
                    Hw.lc_gate1[k] = linb(conds[k], lc + "gate_head.weight", lc + "gate_head.bias", H, N_COND);
                    for (float& v : Hw.lc_gate1[k]) v += 1.f;
                }
            }
            if (LAYER_PATTERN[i] == 'M') {
                Hw.conv1d_w = bfvec(p + "mixer.conv1d.weight");
                Hw.dt_bias = bfvec(p + "mixer.dt_bias");
                Hw.ssm_a = bfvec(p + "mixer.ssm_a");
                Hw.mixer_norm = bfvec(p + "mixer.norm.weight");
                if (use_awq && awq_s1[i].size() == (size_t)VD) {
                    for (int c = 0; c < VD; ++c) Hw.mixer_norm[c] /= awq_s1[i][c];
                }
                Hw.a_proj = bfptr(p + "mixer.a_proj.weight");
                Hw.b_proj = bfptr(p + "mixer.b_proj.weight");
            } else if (use_awq && !awq_s1[i].empty() && !(use_fused_mlp && LAYER_PATTERN[i] == '-')) {
                awq_inv_slot1[i].resize(awq_s1[i].size());
                for (size_t c = 0; c < awq_s1[i].size(); ++c) awq_inv_slot1[i][c] = 1.f / awq_s1[i][c];
            }
        }

        ctx = 0;
        kv.assign(15, KV{});
        alloc_kv();
        if (do_probe) npu_probe();
    }

    int checkpoint() {
        snap = std::make_unique<Snap>();
        snap->ctx = ctx;
        snap->kvk.resize(kv.size());
        snap->kvv.resize(kv.size());
        const size_t row_elems = (size_t)N_HEAD_KV * HEAD_DIM;
        for (size_t i = 0; i < kv.size(); ++i) {
            if (!kv[i].init || ctx <= 0) continue;
            const size_t n = (size_t)ctx * row_elems;
            snap->kvk[i].assign(kv[i].k.begin(), kv[i].k.begin() + (ptrdiff_t)n);
            snap->kvv[i].assign(kv[i].v.begin(), kv[i].v.begin() + (ptrdiff_t)n);
        }
        for (auto& p : gst) {
            auto& vs = p.second;
            for (size_t s = 0; s < vs.size(); ++s) {
                snap->gS[p.first].push_back(vs[s]->S);
                snap->gH[p.first].push_back(vs[s]->hist);
            }
        }
        return 0;
    }

    int restore() {
        if (!snap) return -1;
        ctx = snap->ctx;
        for (size_t i = 0; i < kv.size() && i < snap->kvk.size(); ++i) {
            if (snap->kvk[i].empty()) continue;
            ensure_kv_cap(kv[i], ctx, MAX_L);
            std::memcpy(kv[i].k.data(), snap->kvk[i].data(), snap->kvk[i].size() * sizeof(uint16_t));
            std::memcpy(kv[i].v.data(), snap->kvv[i].data(), snap->kvv[i].size() * sizeof(uint16_t));
        }
        for (auto& p : gst) {
            auto& vs = p.second;
            auto itS = snap->gS.find(p.first);
            auto itH = snap->gH.find(p.first);
            if (itS == snap->gS.end() || itH == snap->gH.end()) continue;
            for (size_t s = 0; s < vs.size() && s < itS->second.size(); ++s) {
                vs[s]->S = itS->second[s];
                vs[s]->hist = itH->second[s];
            }
        }
        return 0;
    }

    // ---- Multi-slot continuous batching (n <= 8 independent agents) --------
    GdpState& gdp_state_of(SlotCtx& sc, int i, int k) {
        auto& vec = sc.gst[i];
        if (vec.empty()) {
            const int n = (i >= N_IN && i < N_IN + N_REC) ? 4 : 1;
            for (int j = 0; j < n; ++j) vec.push_back(std::make_unique<GdpState>());
        }
        return *vec[(i >= N_IN && i < N_IN + N_REC) ? k : 0];
    }

    void attn_batch_multi(int i, int k, std::vector<float>& x, int n, const int* slot_ids, bool allow_npu) {
        constexpr int QDIM = N_HEAD * HEAD_DIM;
        constexpr int KDIM = N_HEAD_KV * HEAD_DIM;
        constexpr int QKV_DIM = QDIM + 2 * KDIM;
        mm_layer(i, 0, x.data(), n, s_qkv, allow_npu);

        auto t0 = std::chrono::steady_clock::now();
        const int aid = attn_id(i, k);
        for (int t = 0; t < n; ++t) {
            SlotCtx& sc = *saved_slots[slot_ids[t]];
            if ((int)sc.kv.size() <= aid) sc.kv.resize(15);
            KV& c = sc.kv[aid];
            ensure_kv_cap(c, sc.ctx + 1, MAX_L);
            const float* ksrc = s_qkv.data() + (size_t)t * QKV_DIM + QDIM;
            const float* vsrc = ksrc + KDIM;
            const size_t dst_off = (size_t)sc.ctx * KDIM;
            dory2_mm::f32_to_bf16_fast(ksrc, c.k.data() + dst_off, KDIM);
            dory2_mm::f32_to_bf16_fast(vsrc, c.v.data() + dst_off, KDIM);
        }
        constexpr int rep = N_HEAD / N_HEAD_KV;
        const float sc_scale = 1.f / std::sqrt((float)HEAD_DIM);
        s_att_multi.resize((size_t)n * QDIM);
        dory2_pool::parallel_for(n * N_HEAD, [&](int th) {
            const int t = th / N_HEAD;
            const int h = th % N_HEAD;
            const int hk = h / rep;
            const SlotCtx& sc = *saved_slots[slot_ids[t]];
            const int end_u = sc.ctx;
            const uint16_t* ck16 = sc.kv[aid].k.data();
            const uint16_t* cv16 = sc.kv[aid].v.data();
            const float* qh = s_qkv.data() + (size_t)t * QKV_DIM + (size_t)h * HEAD_DIM;
            std::vector<float> scores((size_t)(end_u + 1));
            float mx = -1e30f;
#if defined(__AVX512F__)
            const __m512 q0 = _mm512_loadu_ps(qh + 0);
            const __m512 q1 = _mm512_loadu_ps(qh + 16);
            const __m512 q2 = _mm512_loadu_ps(qh + 32);
            const __m512 q3 = _mm512_loadu_ps(qh + 48);
            const __m512 q4 = _mm512_loadu_ps(qh + 64);
            const __m512 q5 = _mm512_loadu_ps(qh + 80);
            const __m512 q6 = _mm512_loadu_ps(qh + 96);
            const __m512 q7 = _mm512_loadu_ps(qh + 112);
            for (int u = 0; u <= end_u; ++u) {
                const uint16_t* ku = ck16 + (size_t)u * KDIM + (size_t)hk * HEAD_DIM;
                __m512 acc = _mm512_mul_ps(q0, load_bf16_16(ku + 0));
                acc = _mm512_fmadd_ps(q1, load_bf16_16(ku + 16), acc);
                acc = _mm512_fmadd_ps(q2, load_bf16_16(ku + 32), acc);
                acc = _mm512_fmadd_ps(q3, load_bf16_16(ku + 48), acc);
                acc = _mm512_fmadd_ps(q4, load_bf16_16(ku + 64), acc);
                acc = _mm512_fmadd_ps(q5, load_bf16_16(ku + 80), acc);
                acc = _mm512_fmadd_ps(q6, load_bf16_16(ku + 96), acc);
                acc = _mm512_fmadd_ps(q7, load_bf16_16(ku + 112), acc);
                const float d = _mm512_reduce_add_ps(acc) * sc_scale;
                scores[u] = d;
                if (d > mx) mx = d;
            }
#else
            for (int u = 0; u <= end_u; ++u) {
                const uint16_t* ku = ck16 + (size_t)u * KDIM + (size_t)hk * HEAD_DIM;
                float d = 0.f;
                for (int z = 0; z < HEAD_DIM; ++z) d += qh[z] * bf16f(ku[z]);
                d *= sc_scale;
                scores[u] = d;
                if (d > mx) mx = d;
            }
#endif
            float sum = 0.f;
            for (int u = 0; u <= end_u; ++u) {
                scores[u] = std::exp(scores[u] - mx);
                sum += scores[u];
            }
            const float inv_sum = 1.f / sum;
            float* oh = s_att_multi.data() + (size_t)t * QDIM + (size_t)h * HEAD_DIM;
#if defined(__AVX512F__)
            __m512 o0 = _mm512_setzero_ps(), o1 = _mm512_setzero_ps();
            __m512 o2 = _mm512_setzero_ps(), o3 = _mm512_setzero_ps();
            __m512 o4 = _mm512_setzero_ps(), o5 = _mm512_setzero_ps();
            __m512 o6 = _mm512_setzero_ps(), o7 = _mm512_setzero_ps();
            for (int u = 0; u <= end_u; ++u) {
                const __m512 wu = _mm512_set1_ps(scores[u] * inv_sum);
                const uint16_t* vu = cv16 + (size_t)u * KDIM + (size_t)hk * HEAD_DIM;
                o0 = _mm512_fmadd_ps(wu, load_bf16_16(vu + 0), o0);
                o1 = _mm512_fmadd_ps(wu, load_bf16_16(vu + 16), o1);
                o2 = _mm512_fmadd_ps(wu, load_bf16_16(vu + 32), o2);
                o3 = _mm512_fmadd_ps(wu, load_bf16_16(vu + 48), o3);
                o4 = _mm512_fmadd_ps(wu, load_bf16_16(vu + 64), o4);
                o5 = _mm512_fmadd_ps(wu, load_bf16_16(vu + 80), o5);
                o6 = _mm512_fmadd_ps(wu, load_bf16_16(vu + 96), o6);
                o7 = _mm512_fmadd_ps(wu, load_bf16_16(vu + 112), o7);
            }
            _mm512_storeu_ps(oh + 0, o0); _mm512_storeu_ps(oh + 16, o1);
            _mm512_storeu_ps(oh + 32, o2); _mm512_storeu_ps(oh + 48, o3);
            _mm512_storeu_ps(oh + 64, o4); _mm512_storeu_ps(oh + 80, o5);
            _mm512_storeu_ps(oh + 96, o6); _mm512_storeu_ps(oh + 112, o7);
#else
            std::memset(oh, 0, sizeof(float) * HEAD_DIM);
            for (int u = 0; u <= end_u; ++u) {
                const uint16_t* vu = cv16 + (size_t)u * KDIM + (size_t)hk * HEAD_DIM;
                const float wu = scores[u] * inv_sum;
                for (int z = 0; z < HEAD_DIM; ++z) oh[z] += wu * bf16f(vu[z]);
            }
#endif
        });
        if (profile_level > 0) prof_attn_ms += ms_between(t0, std::chrono::steady_clock::now());
        if (use_awq && !awq_inv_slot1[i].empty()) scale_rows_inplace(s_att_multi.data(), n, QDIM, awq_inv_slot1[i].data());
        mm_layer(i, 1, s_att_multi.data(), n, x, allow_npu);
    }

    void gdp_batch_multi(int i, int k, std::vector<float>& x, int n, const int* slot_ids, bool allow_npu) {
        constexpr int VKQZ_DIM = CD + VD;
        const LayerHost& Hw = lh[i];
        s_vkqz.resize((size_t)n * VKQZ_DIM);
        mm_layer(i, 0, x.data(), n, s_vkqz, allow_npu);

        auto t0 = std::chrono::steady_clock::now();
        s_a.resize((size_t)n * HV);
        dory2_mm::linear_bf16_avx512(Hw.a_proj, Hw.dt_bias.data(), x.data(), n, HV, H, s_a.data());
        s_gv.resize((size_t)n * HV);
        for (int t = 0; t < n; ++t)
            for (int h = 0; h < HV; ++h)
                s_gv[(size_t)t * HV + h] = softplusf(s_a[(size_t)t * HV + h]) * Hw.ssm_a[h];
        s_beta.resize((size_t)n * M_HH * HV);
        dory2_mm::linear_bf16_avx512(Hw.b_proj, nullptr, x.data(), n, M_HH * HV, H, s_beta.data());
        for (size_t z = 0; z < s_beta.size(); ++z) s_beta[z] = sigmoidf(s_beta[z]);

        const float* cw = Hw.conv1d_w.data();
        s_conv_multi.resize((size_t)n * CD);
        s_qn_multi.resize((size_t)n * KD);
        s_kn_multi.resize((size_t)n * M_HH * KD);
        s_out_multi.resize((size_t)n * VD);

        GdpState* states[MAX_BATCH_SLOTS];
        for (int t = 0; t < n; ++t) states[t] = &gdp_state_of(*saved_slots[slot_ids[t]], i, k);

        dory2_pool::parallel_for(n, [&](int t) {
            GdpState& st = *states[t];
            float* h0p = st.hist.data();
            float* h1p = h0p + CD;
            float* h2p = h1p + CD;
            const float* x3p = s_vkqz.data() + (size_t)t * VKQZ_DIM;
            float* cp = s_conv_multi.data() + (size_t)t * CD;
            for (int c = 0; c < CD; ++c) {
                const float x0 = h0p[c], x1 = h1p[c], x2 = h2p[c], x3 = x3p[c];
                const float* cwc = cw + (size_t)c * 4;
                cp[c] = siluf(x0 * cwc[0] + x1 * cwc[1] + x2 * cwc[2] + x3 * cwc[3]);
                h0p[c] = x1;
                h1p[c] = x2;
                h2p[c] = x3;
            }
            const float* cq = cp + M_HH * (VD + KD);
            float* qd = s_qn_multi.data() + (size_t)t * KD;
            for (int hk0 = 0; hk0 < HK; ++hk0) {
                const float* qq = cq + hk0 * SK;
                float s = 0.f;
                for (int z2 = 0; z2 < SK; ++z2) s += qq[z2] * qq[z2];
                const float is = 1.f / std::sqrt(s + L2_EPS);
                for (int z2 = 0; z2 < SK; ++z2) qd[hk0 * SK + z2] = qq[z2] * is;
            }
            const float* ck = cp + M_HH * VD;
            float* kd = s_kn_multi.data() + (size_t)t * M_HH * KD;
            for (int s = 0; s < M_HH; ++s) {
                for (int hk0 = 0; hk0 < HK; ++hk0) {
                    const float* kb = ck + (s * HK + hk0) * SK;
                    float sum = 0.f;
                    for (int z2 = 0; z2 < SK; ++z2) sum += kb[z2] * kb[z2];
                    const float is = 1.f / std::sqrt(sum + L2_EPS);
                    for (int z2 = 0; z2 < SK; ++z2) kd[(s * HK + hk0) * SK + z2] = kb[z2] * is;
                }
            }
        });

        constexpr int ratio = HV / HK;
        const float scale = 1.f / std::sqrt((float)SK);
        if (allow_npu && use_npu_gdp && use_npu_gdp_multi && (gdp_sw_ready[GDP_CTX_MVM8] || gdp_mgr)) {
            float* s_ptrs[MAX_BATCH_SLOTS];
            for (int t = 0; t < n; ++t) s_ptrs[t] = states[t]->S.data();
            run_gdp_npu(s_ptrs, n, 1, s_qn_multi.data(), s_kn_multi.data(), s_conv_multi.data(),
                        s_gv.data(), s_beta.data(), s_out_multi.data(), GDP_CTX_MVM8);
        } else {
        dory2_pool::parallel_for(n * HV, [&](int th) {
            const int t = th / HV;
            const int h = th % HV;
            const int hk0 = h / ratio;
            float* Sh = &states[t]->S[(size_t)h * SV * SK];
            const float dec = std::exp(s_gv[(size_t)t * HV + h]);
#if defined(__AVX512F__)
            const __m512 vdec = _mm512_set1_ps(dec);
            const float* qh = s_qn_multi.data() + (size_t)t * KD + hk0 * SK;
            const __m512 q0 = _mm512_loadu_ps(qh + 0);
            const __m512 q1 = _mm512_loadu_ps(qh + 16);
            const __m512 q2 = _mm512_loadu_ps(qh + 32);
            const __m512 q3 = _mm512_loadu_ps(qh + 48);
            float* oh = s_out_multi.data() + (size_t)t * VD + h * SV;
            for (int s = 0; s < M_HH; ++s) {
                const float* kh = s_kn_multi.data() + ((size_t)t * M_HH + s) * KD + hk0 * SK;
                const float* vh = s_conv_multi.data() + (size_t)t * CD + s * VD + h * SV;
                const float b = s_beta[((size_t)t * M_HH + s) * HV + h];
                const __m512 k0 = _mm512_loadu_ps(kh + 0);
                const __m512 k1 = _mm512_loadu_ps(kh + 16);
                const __m512 k2 = _mm512_loadu_ps(kh + 32);
                const __m512 k3 = _mm512_loadu_ps(kh + 48);
                const bool first_s = (s == 0);
                const bool last_s = (s == M_HH - 1);
                for (int j = 0; j < SV; ++j) {
                    float* Sj = Sh + (size_t)j * SK;
                    __m512 s0 = _mm512_loadu_ps(Sj + 0);
                    __m512 s1 = _mm512_loadu_ps(Sj + 16);
                    __m512 s2 = _mm512_loadu_ps(Sj + 32);
                    __m512 s3 = _mm512_loadu_ps(Sj + 48);
                    if (first_s) {
                        s0 = _mm512_mul_ps(s0, vdec); s1 = _mm512_mul_ps(s1, vdec);
                        s2 = _mm512_mul_ps(s2, vdec); s3 = _mm512_mul_ps(s3, vdec);
                    }
                    __m512 acc = _mm512_mul_ps(s0, k0);
                    acc = _mm512_fmadd_ps(s1, k1, acc);
                    acc = _mm512_fmadd_ps(s2, k2, acc);
                    acc = _mm512_fmadd_ps(s3, k3, acc);
                    const __m512 dj = _mm512_set1_ps((vh[j] - _mm512_reduce_add_ps(acc)) * b);
                    s0 = _mm512_fmadd_ps(k0, dj, s0); s1 = _mm512_fmadd_ps(k1, dj, s1);
                    s2 = _mm512_fmadd_ps(k2, dj, s2); s3 = _mm512_fmadd_ps(k3, dj, s3);
                    _mm512_storeu_ps(Sj + 0, s0); _mm512_storeu_ps(Sj + 16, s1);
                    _mm512_storeu_ps(Sj + 32, s2); _mm512_storeu_ps(Sj + 48, s3);
                    if (last_s) {
                        __m512 qa = _mm512_mul_ps(s0, q0);
                        qa = _mm512_fmadd_ps(s1, q1, qa);
                        qa = _mm512_fmadd_ps(s2, q2, qa);
                        qa = _mm512_fmadd_ps(s3, q3, qa);
                        oh[j] = _mm512_reduce_add_ps(qa) * scale;
                    }
                }
            }
#else
            for (int z2 = 0; z2 < SV * SK; ++z2) Sh[z2] *= dec;
            for (int s = 0; s < M_HH; ++s) {
                const float* kh = s_kn_multi.data() + ((size_t)t * M_HH + s) * KD + hk0 * SK;
                const float* vh = s_conv_multi.data() + (size_t)t * CD + s * VD + h * SV;
                const float b = s_beta[((size_t)t * M_HH + s) * HV + h];
                for (int j = 0; j < SV; ++j) {
                    float* Sj = Sh + (size_t)j * SK;
                    float d = 0.f;
                    for (int z2 = 0; z2 < SK; ++z2) d += Sj[z2] * kh[z2];
                    const float dj = (vh[j] - d) * b;
                    for (int z2 = 0; z2 < SK; ++z2) Sj[z2] += kh[z2] * dj;
                }
            }
            const float* qh = s_qn_multi.data() + (size_t)t * KD + hk0 * SK;
            float* oh = s_out_multi.data() + (size_t)t * VD + h * SV;
            for (int j = 0; j < SV; ++j) {
                const float* Sj = Sh + (size_t)j * SK;
                float d = 0.f;
                for (int z2 = 0; z2 < SK; ++z2) d += Sj[z2] * qh[z2];
                oh[j] = d * scale;
            }
#endif
        });
        }

        const float* nw = Hw.mixer_norm.data();
        constexpr int gsz = VD / HK;
        dory2_pool::parallel_for(n, [&](int t) {
            float* o = s_out_multi.data() + (size_t)t * VD;
            const float* zrow = s_vkqz.data() + (size_t)t * VKQZ_DIM + CD;
            for (int zi = 0; zi < VD; ++zi) o[zi] *= siluf(zrow[zi]);
            for (int g = 0; g < HK; ++g) rms_inplace_ptr(o + g * gsz, gsz, nw + (size_t)g * gsz, EPS);
        }, n >= 2);
        if (profile_level > 0) prof_gdp_ms += ms_between(t0, std::chrono::steady_clock::now());
        mm_layer(i, 1, s_out_multi.data(), n, x, allow_npu);
    }

    void layer_batch_multi(int i, int loop, bool has_cond, std::vector<float>& x, int n, const int* slot_ids, bool allow_npu) {
        const LayerHost& Hw = lh[i];
        s_res.assign(x.begin(), x.end());
        rms_inplace_batch_ptr(x.data(), n, H, Hw.input_norm.data(), EPS);
        if (has_cond) {
            const float* g1 = Hw.lc_gamma1[loop].data();
            const float* bt = Hw.lc_beta[loop].data();
            for (int l = 0; l < n; ++l) {
                float* xr = x.data() + (size_t)l * H;
                for (int z = 0; z < H; ++z) xr[z] = xr[z] * g1[z] + bt[z];
            }
            s_ad.resize((size_t)n * N_COND);
            dory2_q4k::linear_i8_avx512(Hw.adapter_down_i8, x.data(), n, s_ad.data());
            const float* ag = Hw.lc_ag[loop].data();
            for (int l = 0; l < n; ++l) {
                float* ar = s_ad.data() + (size_t)l * N_COND;
                for (int z = 0; z < N_COND; ++z) ar[z] *= ag[z];
            }
            s_adup.resize((size_t)n * H);
            dory2_q4k::linear_i8_avx512(Hw.adapter_up_i8, s_ad.data(), n, s_adup.data());
            for (size_t z = 0; z < x.size(); ++z) x[z] += s_adup[z];
        }
        if (use_awq && !awq_inv_in[i].empty()) scale_rows_inplace(x.data(), n, H, awq_inv_in[i].data());

        const char kind = LAYER_PATTERN[i];
        if (kind == '-') mlp_batch(i, x, n, allow_npu);
        else if (kind == '*') attn_batch_multi(i, loop, x, n, slot_ids, allow_npu);
        else gdp_batch_multi(i, loop, x, n, slot_ids, allow_npu);

        if (has_cond) {
            const float* gt1 = Hw.lc_gate1[loop].data();
            for (int l = 0; l < n; ++l) {
                float* rr = s_res.data() + (size_t)l * H;
                const float* xr = x.data() + (size_t)l * H;
                for (int z = 0; z < H; ++z) rr[z] += xr[z] * gt1[z];
            }
        } else {
            for (size_t z = 0; z < x.size(); ++z) s_res[z] += x[z];
        }
        x.swap(s_res);
    }

    int forward_multi_slot_step(int n, const int* slot_ids, const int* tok_ids, const uint16_t** out_logits) {
        if (!out_logits || n <= 0 || n > MAX_BATCH_SLOTS) {
            last_batch_err = "invalid batch step arguments";
            return -1;
        }
        for (int t = 0; t < n; ++t) {
            if (slot_ids[t] < 0 || slot_ids[t] >= max_batch_slots) {
                last_batch_err = "slot id out of range";
                return -1;
            }
            for (int u = t + 1; u < n; ++u) {
                if (slot_ids[t] == slot_ids[u]) {
                    last_batch_err = "duplicate slot id in decode_step";
                    return -1;
                }
            }
        }
        if (n == 1) {
            if (select_slot(slot_ids[0]) != 0) return -1;
            recent_tokens.push_back(tok_ids[0]);
            if (npu_active) {
                forward_batch_ex(&tok_ids[0], 1, K, false, false);
                batch_logits_bf16.resize((size_t)VOCAB);
                dory2_mm::f32_to_bf16_fast(s_logits.data(), batch_logits_bf16.data(), VOCAB);
            } else {
                buffer<bf16> lb = forward_token(tok_ids[0]);
                batch_logits_bf16.resize((size_t)VOCAB);
                const bf16* lp = lb.data();
                for (int v = 0; v < VOCAB; ++v) batch_logits_bf16[v] = (uint16_t)lp[v];
            }
            *out_logits = batch_logits_bf16.data();
            return 0;
        }
        if (!npu_active || !use_npu_mvm8) {
            batch_logits_bf16.resize((size_t)n * VOCAB);
            for (int t = 0; t < n; ++t) {
                if (select_slot(slot_ids[t]) != 0) return -1;
                recent_tokens.push_back(tok_ids[t]);
                if (npu_active) {
                    forward_batch_ex(&tok_ids[t], 1, K, false, false);
                    dory2_mm::f32_to_bf16_fast(s_logits.data(), batch_logits_bf16.data() + (size_t)t * VOCAB, VOCAB);
                } else {
                    buffer<bf16> lb = forward_token(tok_ids[t]);
                    const bf16* lp = lb.data();
                    for (int v = 0; v < VOCAB; ++v) batch_logits_bf16[(size_t)t * VOCAB + v] = (uint16_t)lp[v];
                }
            }
            *out_logits = batch_logits_bf16.data();
            return 0;
        }

        // True M=8 batched multi-slot decode: read the 1.90 GB weights ONCE for all n sub-agents!
        save_live_to_slot(active_slot);
        ensure_slot_count(max_batch_slots);
        for (int t = 0; t < n; ++t) {
            SlotCtx& sc = *saved_slots[slot_ids[t]];
            if ((uint32_t)(sc.ctx + 1) > (uint32_t)MAX_L) {
                load_live_from_slot(active_slot);
                last_batch_err = "context exceeds MAX_L";
                return -1;
            }
            sc.recent_tokens.push_back(tok_ids[t]);
        }
        const bool allow_npu = use_npu_mm;
#if !defined(FLM_USE_HRX)
        qwen3_5vl_array_lock arr_lock(use_npu_gdp && gdp_sw_ready[GDP_CTX_MVM8]);
        sw_active_ctx = GDP_CTX_NONE;
#endif
        s_x.resize((size_t)n * H);
        for (int l = 0; l < n; ++l) {
            dory2_mm::bf16_to_f32_fast(embed_w + (size_t)tok_ids[l] * H, s_x.data() + (size_t)l * H, H);
        }
        for (int i = 0; i < N_IN; ++i) layer_batch_multi(i, 0, false, s_x, n, slot_ids, allow_npu);

        s_hin.assign(s_x.begin(), s_x.end());
        s_state.assign(s_x.begin(), s_x.end());
        s_li.resize((size_t)n * H);
        s_su.resize((size_t)n * H);
        for (int k = 0; k < K; ++k) {
            const size_t total_nh = (size_t)n * H;
            for (size_t z = 0; z < total_nh; ++z) s_li[z] = s_state[z] + s_hin[z];
            s_cur.assign(s_li.begin(), s_li.end());
            if (k > 0) {
                const float* eg = seam_eg[k].data();
                const float* eb = seam_eb[k].data();
                const float* im = seam_im[k].data();
                rms_inplace_batch_ptr(s_cur.data(), n, H, entry_norm.data(), EPS);
                for (int l = 0; l < n; ++l) {
                    float* cr = s_cur.data() + (size_t)l * H;
                    const float* hr = s_hin.data() + (size_t)l * H;
                    for (int z = 0; z < H; ++z) cr[z] = cr[z] * eg[z] + eb[z] + hr[z] * im[z];
                }
            }
            for (int j = 0; j < N_REC; ++j) layer_batch_multi(N_IN + j, k, true, s_cur, n, slot_ids, allow_npu);
            mm_state_update(s_li.data(), n, s_su, allow_npu);
            const float* egate = seam_exit_gate[k].data();
            for (int l = 0; l < n; ++l) {
                float* st = s_state.data() + (size_t)l * H;
                const float* cr = s_cur.data() + (size_t)l * H;
                const float* sr = s_su.data() + (size_t)l * H;
                for (int z = 0; z < H; ++z) {
                    const float sb = sigmoidf(sr[z]) * alpha[z];
                    const float ns = st[z] + sb * (cr[z] - st[z]);
                    st[z] = st[z] + egate[z] * (ns - st[z]);
                }
            }
        }
        s_cur.swap(s_state);
        for (int j = 0; j < N_OUT; ++j) layer_batch_multi(N_IN + N_REC + j, K - 1, true, s_cur, n, slot_ids, allow_npu);
        rms_inplace_batch_ptr(s_cur.data(), n, H, final_norm.data(), EPS);
        mm_lmhead_batch(s_cur.data(), n, s_logits, use_npu_lmhead);
        for (int t = 0; t < n; ++t) saved_slots[slot_ids[t]]->ctx += 1;
        load_live_from_slot(active_slot);

        batch_logits_bf16.resize((size_t)n * VOCAB);
        dory2_mm::f32_to_bf16_fast(s_logits.data(), batch_logits_bf16.data(), n * VOCAB);
        *out_logits = batch_logits_bf16.data();
        return 0;
    }

    // ---- Prefix Cache State Snapshot helpers (flm_state_api v2) ------------
    size_t estimate_state_bytes(int length, int from) const {
        const int rows = std::max(0, length - std::max(0, from));
        const size_t kv_bytes = (size_t)15 * 2 * (size_t)rows * (size_t)N_HEAD_KV * (size_t)HEAD_DIM * sizeof(uint16_t);
        size_t gdp_bytes = 0;
        for (int i = 0; i < N_LAYERS; ++i) {
            if (LAYER_PATTERN[i] != 'M') continue;
            const size_t n_slots = (i >= N_IN && i < N_IN + N_REC) ? (size_t)K : 1u;
            gdp_bytes += n_slots * ((size_t)HV * SV * SK + (size_t)(CONV_K - 1) * CD) * sizeof(float);
        }
        return kv_bytes + gdp_bytes + 512 * sizeof(int);
    }
};

dory2_npu::dory2_npu(LM_Config config, npu_xclbin_manager* npu_instance, int MAX_L) : _impl(new Impl()) {
    _impl->cfg = config;
    _impl->npu = npu_instance;
    _impl->MAX_L = MAX_L;
    const char* env = std::getenv("DORY2_LOOPS");
    if (env) {
        int k = std::atoi(env);
        if (k >= 1 && k <= 4) _impl->K = k;
    }
}
dory2_npu::~dory2_npu() {
    _impl->flush_awq_dump();
    delete _impl;
}
buffer<bf16> dory2_npu::forward(int ids) {
    _impl->recent_tokens.push_back(ids);
    if (_impl->npu_active) return _impl->forward_batch(&ids, 1);
    return _impl->forward_token(ids);
}
buffer<bf16> dory2_npu::prefill(std::vector<int>& ids, void* payload) {
    (void)payload;
    if (ids.empty()) return buffer<bf16>();
    _impl->recent_tokens.insert(_impl->recent_tokens.end(), ids.begin(), ids.end());
    if (_impl->npu_active) return _impl->forward_batch(ids.data(), (int)ids.size());
    buffer<bf16> last;
    for (int id : ids) last = _impl->forward_token(id);
    return last;
}
void dory2_npu::set_context_length(int L) { (void)L; }
void dory2_npu::load_weights(Q4NX& q4nx) { _impl->load_weights(q4nx); }
void dory2_npu::clear_context() { _impl->clear_context(); }
buffer<bf16> dory2_npu::get_k_cache(int layer_idx, int idx) {
    if (layer_idx < 0 || layer_idx >= (int)_impl->kv.size()) return buffer<bf16>();
    (void)idx;
    const auto& c = _impl->kv[layer_idx];
    if (!c.init || c.k.empty()) return buffer<bf16>();
    buffer<bf16> out(c.k.size());
    std::memcpy(out.data(), c.k.data(), c.k.size() * sizeof(uint16_t));
    return out;
}
buffer<bf16> dory2_npu::get_v_cache(int layer_idx, int idx) {
    if (layer_idx < 0 || layer_idx >= (int)_impl->kv.size()) return buffer<bf16>();
    (void)idx;
    const auto& c = _impl->kv[layer_idx];
    if (!c.init || c.v.empty()) return buffer<bf16>();
    buffer<bf16> out(c.v.size());
    std::memcpy(out.data(), c.v.data(), c.v.size() * sizeof(uint16_t));
    return out;
}
void dory2_npu::update_max_length(uint32_t MAX_L) {
    if ((int)MAX_L <= _impl->MAX_L) return;
    _impl->MAX_L = (int)MAX_L;
}
int dory2_npu::get_current_context_length() { return _impl->ctx; }
int dory2_npu::checkpoint() { return _impl->checkpoint(); }
int dory2_npu::restore() { return _impl->restore(); }
bool dory2_npu::supports_speculation() const {
    return _impl->spec_enabled && _impl->use_npu_q4k && _impl->use_npu_mvm8;
}
std::vector<int> dory2_npu::speculate(int last_token, int max_draft) {
    return _impl->speculate(last_token, max_draft);
}
void dory2_npu::set_speculation_chooser(std::function<int(int, const float*, int)> chooser) {
    _impl->spec_chooser = std::move(chooser);
}
void dory2_npu::set_eos_tokens(const std::vector<int>& eos_ids) {
    _impl->eos_ids = eos_ids;
}
std::string dory2_npu::speculation_stats() const {
    const double avg = _impl->spec_cycles ? ((double)_impl->spec_accepted_total / (double)_impl->spec_cycles) : 0.0;
    char buf[160];
    std::snprintf(buf, sizeof(buf),
                  "spec cycles=%llu avg_accept=%.2f ngram=%llu k1=%llu k1_ema=%.2f",
                  (unsigned long long)_impl->spec_cycles, avg,
                  (unsigned long long)_impl->spec_ngram_hits,
                  (unsigned long long)_impl->spec_k1_hits,
                  (double)_impl->k1_ema);
    return std::string(buf);
}

// ============================================================================
// C APIs: flm_state_api (v2) for PrefixSlotCache & flm_batch_api (v2) for M=8
// ============================================================================
namespace {

struct Dory2SavedState {
    static constexpr uint32_t MAGIC = 0x44325354u; // "D2ST"
    static constexpr uint32_t VERSION = 1u;
    const dory2_npu* owner = nullptr;
    bool filled = false;
    int length = 0;
    int kv_from = 0;
    int K = 0;
    std::vector<std::vector<uint16_t>> kvk;
    std::vector<std::vector<uint16_t>> kvv;
    std::map<int, std::vector<std::vector<float>>> gS;
    std::map<int, std::vector<std::vector<float>>> gH;
    std::vector<int> recent_tokens;
    size_t est_bytes = 0;
};

static inline Dory2SavedState* as_d2s(flm_state* s) { return reinterpret_cast<Dory2SavedState*>(s); }
static inline const Dory2SavedState* as_d2s(const flm_state* s) { return reinterpret_cast<const Dory2SavedState*>(s); }
static inline dory2_npu* as_d2e(void* e) { return dynamic_cast<dory2_npu*>(static_cast<causal_lm*>(e)); }

static bool write_all(flm_state_write_fn w, void* ctx, const void* data, size_t n) {
    return n == 0 || w(ctx, data, n) == 0;
}
static bool read_all(flm_state_read_fn r, void* ctx, void* data, size_t n) {
    return n == 0 || r(ctx, data, n) == 0;
}

}  // namespace

extern "C" const flm_state_api* dory2_npu_state_api(void* engine) {
    static const flm_state_api api = {
        FLM_STATE_API_VERSION, sizeof(flm_state_api),
        [](void* e) -> flm_state* {
            dory2_npu* m = as_d2e(e);
            if (!m) return nullptr;
            auto* st = new Dory2SavedState();
            st->owner = m;
            st->K = m->_impl->K;
            st->est_bytes = m->_impl->estimate_state_bytes(0, 0);
            return reinterpret_cast<flm_state*>(st);
        },
        [](flm_state* s) { delete as_d2s(s); },
        [](void* e, flm_state* s, int kv_from) -> int {
            dory2_npu* m = as_d2e(e);
            Dory2SavedState* st = as_d2s(s);
            if (!m || !st || st->owner != m) return -1;
            const auto& im = *m->_impl;
            const int len = im.ctx;
            const int from = std::clamp(kv_from, 0, len);
            const size_t row_elems = (size_t)N_HEAD_KV * HEAD_DIM;
            st->filled = true;
            st->length = len;
            st->kv_from = from;
            st->K = im.K;
            st->kvk.assign(15, {});
            st->kvv.assign(15, {});
            for (size_t i = 0; i < im.kv.size() && i < 15; ++i) {
                if (!im.kv[i].init || len <= from) continue;
                const size_t beg = (size_t)from * row_elems;
                const size_t end = (size_t)len * row_elems;
                if (end <= im.kv[i].k.size()) {
                    st->kvk[i].assign(im.kv[i].k.begin() + (ptrdiff_t)beg, im.kv[i].k.begin() + (ptrdiff_t)end);
                    st->kvv[i].assign(im.kv[i].v.begin() + (ptrdiff_t)beg, im.kv[i].v.begin() + (ptrdiff_t)end);
                }
            }
            st->gS.clear();
            st->gH.clear();
            for (const auto& p : im.gst) {
                const auto& vs = p.second;
                for (size_t sl = 0; sl < vs.size(); ++sl) {
                    st->gS[p.first].push_back(vs[sl]->S);
                    st->gH[p.first].push_back(vs[sl]->hist);
                }
            }
            const size_t keep = std::min<size_t>(im.recent_tokens.size(), 512);
            st->recent_tokens.assign(im.recent_tokens.end() - (ptrdiff_t)keep, im.recent_tokens.end());
            return len;
        },
        [](void* e, const flm_state* s) -> int {
            dory2_npu* m = as_d2e(e);
            const Dory2SavedState* st = as_d2s(s);
            if (!m || !st || !st->filled || st->owner != m || st->K != m->_impl->K) return -1;
            auto& im = *m->_impl;
            if (st->length > im.MAX_L) return -1;
            const size_t row_elems = (size_t)N_HEAD_KV * HEAD_DIM;
            im.ctx = st->length;
            if (im.kv.size() != 15) im.kv.resize(15);
            for (size_t i = 0; i < 15 && i < st->kvk.size(); ++i) {
                if (st->kvk[i].empty()) continue;
                dory2_npu::Impl::ensure_kv_cap(im.kv[i], st->length, im.MAX_L);
                const size_t off = (size_t)st->kv_from * row_elems;
                std::memcpy(im.kv[i].k.data() + off, st->kvk[i].data(), st->kvk[i].size() * sizeof(uint16_t));
                std::memcpy(im.kv[i].v.data() + off, st->kvv[i].data(), st->kvv[i].size() * sizeof(uint16_t));
            }
            im.gst.clear();
            for (const auto& p : st->gS) {
                auto itH = st->gH.find(p.first);
                if (itH == st->gH.end()) continue;
                auto& dst = im.gst[p.first];
                for (size_t sl = 0; sl < p.second.size() && sl < itH->second.size(); ++sl) {
                    auto g = std::make_unique<dory2_npu::Impl::GdpState>();
                    g->S = p.second[sl];
                    g->hist = itH->second[sl];
                    dst.push_back(std::move(g));
                }
            }
            im.recent_tokens = st->recent_tokens;
            im.k1_ema = 0.78f;
            im.k1_cooldown = 0;
            return st->length;
        },
        [](void* e, const flm_state* s) -> int {
            dory2_npu* m = as_d2e(e);
            const Dory2SavedState* st = as_d2s(s);
            if (!m || !st || !st->filled || st->owner != m) return -1;
            auto& im = *m->_impl;
            const size_t row_elems = (size_t)N_HEAD_KV * HEAD_DIM;
            if (im.kv.size() != 15) im.kv.resize(15);
            for (size_t i = 0; i < 15 && i < st->kvk.size(); ++i) {
                if (st->kvk[i].empty()) continue;
                dory2_npu::Impl::ensure_kv_cap(im.kv[i], st->length, im.MAX_L);
                const size_t off = (size_t)st->kv_from * row_elems;
                std::memcpy(im.kv[i].k.data() + off, st->kvk[i].data(), st->kvk[i].size() * sizeof(uint16_t));
                std::memcpy(im.kv[i].v.data() + off, st->kvv[i].data(), st->kvv[i].size() * sizeof(uint16_t));
            }
            return st->length;
        },
        [](const flm_state* s) -> int {
            const Dory2SavedState* st = as_d2s(s);
            return (st && st->filled) ? st->length : 0;
        },
        [](const flm_state* s) -> int {
            const Dory2SavedState* st = as_d2s(s);
            return st ? st->kv_from : 0;
        },
        [](const flm_state* s, int length, int from) -> size_t {
            const Dory2SavedState* st = as_d2s(s);
            if (!st || !st->owner) return 0;
            return st->owner->_impl->estimate_state_bytes(length, from);
        },
        [](const flm_state* s, flm_state_write_fn w, void* ctx) -> int {
            const Dory2SavedState* st = as_d2s(s);
            if (!st || !st->filled || !w) return -1;
            uint32_t hdr[5] = {Dory2SavedState::MAGIC, Dory2SavedState::VERSION,
                               (uint32_t)st->length, (uint32_t)st->kv_from, (uint32_t)st->K};
            if (!write_all(w, ctx, hdr, sizeof(hdr))) return -1;
            uint32_t nkv = (uint32_t)st->kvk.size();
            if (!write_all(w, ctx, &nkv, 4)) return -1;
            for (uint32_t i = 0; i < nkv; ++i) {
                uint32_t sz = (uint32_t)st->kvk[i].size();
                if (!write_all(w, ctx, &sz, 4)) return -1;
                if (!write_all(w, ctx, st->kvk[i].data(), sz * sizeof(uint16_t))) return -1;
                if (!write_all(w, ctx, st->kvv[i].data(), sz * sizeof(uint16_t))) return -1;
            }
            uint32_t ng = (uint32_t)st->gS.size();
            if (!write_all(w, ctx, &ng, 4)) return -1;
            for (const auto& p : st->gS) {
                auto itH = st->gH.find(p.first);
                if (itH == st->gH.end()) return -1;
                int32_t lid = p.first;
                uint32_t ns = (uint32_t)p.second.size();
                if (!write_all(w, ctx, &lid, 4) || !write_all(w, ctx, &ns, 4)) return -1;
                for (uint32_t sl = 0; sl < ns; ++sl) {
                    uint32_t ssz = (uint32_t)p.second[sl].size();
                    uint32_t hsz = (uint32_t)itH->second[sl].size();
                    if (!write_all(w, ctx, &ssz, 4) || !write_all(w, ctx, p.second[sl].data(), ssz * sizeof(float))) return -1;
                    if (!write_all(w, ctx, &hsz, 4) || !write_all(w, ctx, itH->second[sl].data(), hsz * sizeof(float))) return -1;
                }
            }
            uint32_t nr = (uint32_t)st->recent_tokens.size();
            if (!write_all(w, ctx, &nr, 4) || !write_all(w, ctx, st->recent_tokens.data(), nr * sizeof(int))) return -1;
            return 0;
        },
        [](flm_state* s, flm_state_read_fn r, void* ctx) -> int {
            Dory2SavedState* st = as_d2s(s);
            if (!st || !st->owner || !r) return -1;
            uint32_t hdr[5] = {};
            if (!read_all(r, ctx, hdr, sizeof(hdr))) return -1;
            if (hdr[0] != Dory2SavedState::MAGIC || hdr[1] != Dory2SavedState::VERSION) return -1;
            if ((int)hdr[4] != st->owner->_impl->K) return -1;
            st->length = (int)hdr[2];
            st->kv_from = (int)hdr[3];
            st->K = (int)hdr[4];
            uint32_t nkv = 0;
            if (!read_all(r, ctx, &nkv, 4) || nkv > 15) return -1;
            st->kvk.assign(nkv, {});
            st->kvv.assign(nkv, {});
            for (uint32_t i = 0; i < nkv; ++i) {
                uint32_t sz = 0;
                if (!read_all(r, ctx, &sz, 4)) return -1;
                st->kvk[i].resize(sz);
                st->kvv[i].resize(sz);
                if (!read_all(r, ctx, st->kvk[i].data(), sz * sizeof(uint16_t))) return -1;
                if (!read_all(r, ctx, st->kvv[i].data(), sz * sizeof(uint16_t))) return -1;
            }
            uint32_t ng = 0;
            if (!read_all(r, ctx, &ng, 4) || ng > (uint32_t)N_LAYERS) return -1;
            st->gS.clear();
            st->gH.clear();
            for (uint32_t k = 0; k < ng; ++k) {
                int32_t lid = 0;
                uint32_t ns = 0;
                if (!read_all(r, ctx, &lid, 4) || !read_all(r, ctx, &ns, 4) || ns > 4) return -1;
                for (uint32_t sl = 0; sl < ns; ++sl) {
                    uint32_t ssz = 0, hsz = 0;
                    if (!read_all(r, ctx, &ssz, 4)) return -1;
                    std::vector<float> sv(ssz);
                    if (!read_all(r, ctx, sv.data(), ssz * sizeof(float))) return -1;
                    if (!read_all(r, ctx, &hsz, 4)) return -1;
                    std::vector<float> hv(hsz);
                    if (!read_all(r, ctx, hv.data(), hsz * sizeof(float))) return -1;
                    st->gS[lid].push_back(std::move(sv));
                    st->gH[lid].push_back(std::move(hv));
                }
            }
            uint32_t nr = 0;
            if (!read_all(r, ctx, &nr, 4) || nr > 4096) return -1;
            st->recent_tokens.resize(nr);
            if (!read_all(r, ctx, st->recent_tokens.data(), nr * sizeof(int))) return -1;
            st->filled = true;
            return st->length;
        },
    };
    return engine && as_d2e(engine) ? &api : nullptr;
}

extern "C" const flm_batch_api* dory2_npu_batch_api(void* engine) {
    static const flm_batch_api api = {
        FLM_BATCH_API_VERSION, sizeof(flm_batch_api),
        [](void* e) -> int {
            dory2_npu* m = as_d2e(e);
            return m ? m->_impl->max_batch_slots : 0;
        },
        [](void* e) -> int {
            dory2_npu* m = as_d2e(e);
            return m ? m->_impl->MAX_L : 0;
        },
        [](void*) -> int { return VOCAB; },
        [](void* e, int slot) -> int {
            dory2_npu* m = as_d2e(e);
            return m ? m->_impl->select_slot(slot) : -1;
        },
        [](void* e, int n, const int* slots, const int* ids, const uint16_t** logits) -> int {
            dory2_npu* m = as_d2e(e);
            return m ? m->_impl->forward_multi_slot_step(n, slots, ids, logits) : -1;
        },
        [](void* e, int slot) -> int {
            dory2_npu* m = as_d2e(e);
            return m ? m->_impl->slot_length(slot) : 0;
        },
        [](void* e, int slot) -> int {
            dory2_npu* m = as_d2e(e);
            return m ? m->_impl->slot_clear(slot) : -1;
        },
        [](void* e) -> const char* {
            dory2_npu* m = as_d2e(e);
            return m ? m->_impl->last_batch_err.c_str() : "invalid engine";
        },
        nullptr,
        nullptr,
    };
    return engine && as_d2e(engine) ? &api : nullptr;
}
