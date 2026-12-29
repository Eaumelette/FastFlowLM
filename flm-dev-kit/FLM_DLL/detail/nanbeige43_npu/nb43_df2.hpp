// Copyright (c) 2026 nanbeige43-flm contributors.
// Official Nanbeige/Nanbeige4.3-3B-Dflash2 block-diffusion draft model runtime (5 layers, M=8 NPU).
#pragma once

#include "nb43_model_def.hpp"
#include "nb43_npu_q4k.hpp"
#include "nb43_thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace nb43_df2 {

static constexpr int DF2_LAYERS = 5;
static constexpr int DF2_BLOCK = 8;
static constexpr int DF2_MASK_ID = 166143;
static constexpr int DF2_CONV_K = 2;
static constexpr int DF2_CONV_G = 16;
static constexpr int DF2_CONV_GROUPS = nb43::H / DF2_CONV_G; // 192
static constexpr int DF2_KPROJ_OUT = 2 * DF2_CONV_K * DF2_CONV_GROUPS; // 768
static constexpr int DF2_KPROJ_PAD = 1024; // padded to M_PER_ROUND for nb43_mvm8_q4k.xclbin
static constexpr int DF2_RANK = 256;
static constexpr int DF2_TOPK = 16;
static constexpr int DF2_N_TGT = 5;
static constexpr int DF2_CTX_DIM = DF2_N_TGT * nb43::H; // 15360
static constexpr int DF2_TARGET_LAYERS[DF2_N_TGT] = {1, 10, 22, 32, 40}; // across 44 unrolled layers

struct TensorEntry {
    std::string dtype;
    std::vector<int> shape;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
};

struct DF2KVLayer {
    int cap = 0;
    std::vector<int8_t>   k_q8;
    std::vector<uint16_t> k_sc;
    std::vector<int8_t>   v_q8;
    std::vector<uint16_t> v_sc;
};

struct DF2Layer {
    size_t off_qkv = 0, off_o = 0, off_gu = 0, off_dn = 0;
    size_t off_aconv = 0, off_mconv = 0;
    int dn_k_blks[4] = {12, 12, 12, 6};
    flm_rt::run mvm8_qkv, mvm8_o, mvm8_gu, mvm8_dn;
    flm_rt::run mvm8_aconv, mvm8_mconv;

    std::vector<float> in_norm, post_norm, q_norm, k_norm;
    std::vector<float> aconv_base; // [2 * 2 * H]
    std::vector<float> mconv_base; // [2 * 2 * H]
};

// Lightweight JSON value lookup for our controlled DF2B header (no external JSON dependency).
inline std::map<std::string, TensorEntry> parse_df2_index(const std::string& json) {
    std::map<std::string, TensorEntry> out;
    size_t pos = json.find("\"tensors\":[");
    if (pos == std::string::npos) return out;
    pos += 11;
    while (pos < json.size()) {
        size_t obj = json.find('{', pos);
        if (obj == std::string::npos) break;
        size_t end = json.find('}', obj);
        if (end == std::string::npos) break;
        std::string item = json.substr(obj, end - obj + 1);
        auto get_str = [&](const char* key) -> std::string {
            std::string pat = std::string("\"") + key + "\":\"";
            size_t p = item.find(pat);
            if (p == std::string::npos) return "";
            p += pat.size();
            size_t q = item.find('"', p);
            return q == std::string::npos ? "" : item.substr(p, q - p);
        };
        auto get_u64 = [&](const char* key) -> uint64_t {
            std::string pat = std::string("\"") + key + "\":";
            size_t p = item.find(pat);
            if (p == std::string::npos) return 0;
            p += pat.size();
            return std::strtoull(item.c_str() + p, nullptr, 10);
        };
        std::string name = get_str("name");
        TensorEntry e;
        e.dtype = get_str("dtype");
        e.offset = get_u64("offset");
        e.nbytes = get_u64("nbytes");
        if (!name.empty()) out.emplace(std::move(name), std::move(e));
        pos = end + 1;
    }
    return out;
}

inline void df2_matvec_q80(const int8_t* wq, const uint16_t* ws, const float* x, int L, int Din, int Dout, float* y) {
    const int n_grp = Din / 32;
    nb43_pool::parallel_for(Dout, [&](int r) {
        const int8_t* wr = wq + (size_t)r * Din;
        const uint16_t* sr = ws + (size_t)r * n_grp;
        for (int t = 0; t < L; ++t) {
            const float* xt = x + (size_t)t * Din;
#if defined(__AVX512F__)
            __m512 acc = _mm512_setzero_ps();
            for (int g = 0; g < n_grp; ++g) {
                const __m512 vd = _mm512_set1_ps(nb43_q4k::bf16_to_f32_scalar(sr[g]));
                const int8_t* wp = wr + g * 32;
                const float* xp = xt + g * 32;
                const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)wp)));
                const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(wp + 16))));
                __m512 sub = _mm512_fmadd_ps(_mm512_loadu_ps(xp), w0, _mm512_mul_ps(_mm512_loadu_ps(xp + 16), w1));
                acc = _mm512_fmadd_ps(sub, vd, acc);
            }
            y[(size_t)t * Dout + r] = _mm512_reduce_add_ps(acc);
#else
            float acc = 0.f;
            for (int g = 0; g < n_grp; ++g) {
                const float d = nb43_q4k::bf16_to_f32_scalar(sr[g]);
                float s = 0.f;
                for (int i = 0; i < 32; ++i) s += xt[g * 32 + i] * (float)wr[g * 32 + i];
                acc += s * d;
            }
            y[(size_t)t * Dout + r] = acc;
#endif
        }
    }, Dout >= 64);
}

inline void df2_dequant_q80_row(const int8_t* q, const uint16_t* s, int dim, float* dst) {
    const int n_grp = dim / 32;
    for (int g = 0; g < n_grp; ++g) {
        const float d = nb43_q4k::bf16_to_f32_scalar(s[g]);
#if defined(__AVX512F__)
        const __m512 vd = _mm512_set1_ps(d);
        const int8_t* qp = q + g * 32;
        _mm512_storeu_ps(dst + g * 32,      _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)qp))), vd));
        _mm512_storeu_ps(dst + g * 32 + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(qp + 16)))), vd));
#else
        for (int i = 0; i < 32; ++i) dst[g * 32 + i] = (float)q[g * 32 + i] * d;
#endif
    }
}

// Grouped dynamic causal convolution (kernel_size=2, group_size=16, groups=192):
// dyn_part points to [L, 2 * 192] for one phase (prepare=0 or finish=1).
// base_part points to [2 * H] for that phase.
inline void df2_grouped_conv(const float* x, const float* dyn_part, const float* base_part, int L, float* out) {
    constexpr int H = nb43::H;
    constexpr int G = DF2_CONV_G;
    constexpr int NG = DF2_CONV_GROUPS;
    for (int t = 0; t < L; ++t) {
        float* op = out + (size_t)t * H;
        const float* x0 = x + (size_t)t * H;
        const float* d0 = dyn_part + (size_t)t * (DF2_CONV_K * NG);
        const float* d1 = d0 + NG;
        const float* x1 = (t > 0) ? (x + (size_t)(t - 1) * H) : nullptr;
        const float* b0 = base_part;
        const float* b1 = base_part + H;
        for (int g = 0; g < NG; ++g) {
            const float c0 = d0[g];
            const float c1 = d1[g];
            const int base = g * G;
#if defined(__AVX512F__)
            const __m512 vc0 = _mm512_set1_ps(c0);
            const __m512 vx0 = _mm512_loadu_ps(x0 + base);
            const __m512 vb0 = _mm512_loadu_ps(b0 + base);
            __m512 acc = _mm512_mul_ps(_mm512_add_ps(vb0, vc0), vx0);
            if (x1) {
                const __m512 vc1 = _mm512_set1_ps(c1);
                const __m512 vx1 = _mm512_loadu_ps(x1 + base);
                const __m512 vb1 = _mm512_loadu_ps(b1 + base);
                acc = _mm512_fmadd_ps(_mm512_add_ps(vb1, vc1), vx1, acc);
            }
            _mm512_storeu_ps(op + base, acc);
#else
            for (int d = 0; d < G; ++d) {
                float v = (b0[base + d] + c0) * x0[base + d];
                if (x1) v += (b1[base + d] + c1) * x1[base + d];
                op[base + d] = v;
            }
#endif
        }
    }
}

struct DF2Model {
    bool loaded = false;
    buffer<u8> bo; // single aligned XRT BO (~440 MB): fc (5 chunks) + sel_hp + 5 layers Q4_K (incl. aconv/mconv)
    size_t off_fc[DF2_N_TGT] = {0, 0, 0, 0, 0};
    size_t off_sel_hp = 0;
    flm_rt::run mvm8_fc[DF2_N_TGT];
    flm_rt::run mvm8_sel_hp;
    DF2Layer layers[DF2_LAYERS];

    std::vector<float> hidden_norm, norm;
    std::vector<int8_t> sel_pred_q, sel_succ_q;
    std::vector<uint16_t> sel_pred_s, sel_succ_s;

    // Scratch buffers (fixed small size for L=8)
    std::vector<float> ctx_h, x, h, h_conv, dyn, qkv, att, o, gu, mid, dn, draft_logits;
    std::vector<float> sel_hp;

    bool load(const std::string& path, npu_app* mvm8_io_app,
              buffer<bf16>& y_bo_m8, buffer<u8>& x_bo_m8,
              std::function<npu_app&(uint32_t, uint32_t, const int*, bool, size_t)> get_mvm8_app) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[4] = {};
        uint32_t hdr[3] = {};
        f.read(magic, 4);
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (!f || std::memcmp(magic, "DF2B", 4) != 0 || hdr[0] != 1u) {
            std::fprintf(stderr, "[nb43-df2] Invalid DF2B header in %s\n", path.c_str());
            return false;
        }
        std::string idx_json(hdr[2], '\0');
        f.read(idx_json.data(), hdr[2]);
        const uint64_t data_start = 16ull + hdr[2];
        auto idx = parse_df2_index(idx_json);
        auto read_raw = [&](const std::string& name, void* dst, size_t expect) {
            auto it = idx.find(name);
            if (it == idx.end() || (expect && it->second.nbytes != expect)) {
                throw std::runtime_error("df2 missing/bad tensor: " + name);
            }
            f.seekg((std::streamoff)(data_start + it->second.offset));
            f.read(reinterpret_cast<char*>(dst), (std::streamsize)it->second.nbytes);
            if (!f) throw std::runtime_error("df2 read failed: " + name);
        };
        auto read_f32 = [&](const std::string& name, std::vector<float>& v) {
            auto it = idx.find(name);
            if (it == idx.end()) throw std::runtime_error("df2 missing f32: " + name);
            v.resize(it->second.nbytes / 4);
            read_raw(name, v.data(), it->second.nbytes);
        };
        auto read_q80 = [&](const std::string& name, std::vector<int8_t>& q, std::vector<uint16_t>& s) {
            auto iq = idx.find(name + ".q");
            auto is = idx.find(name + ".s");
            if (iq == idx.end() || is == idx.end()) throw std::runtime_error("df2 missing q80: " + name);
            q.resize(iq->second.nbytes);
            s.resize(is->second.nbytes / 2);
            read_raw(name + ".q", q.data(), iq->second.nbytes);
            read_raw(name + ".s", s.data(), is->second.nbytes);
        };

        // Compute total aligned XRT BO size for fc + 5 layers
        const size_t align = 4096;
        auto up = [&](size_t v) { return (v + align - 1) & ~(align - 1); };
        const size_t sz_fc_chunk = nb43::q4k_chunk_bytes(nb43::H, 12);
        const size_t sz_kproj    = nb43::q4k_chunk_bytes(DF2_KPROJ_PAD, 12);
        const size_t sz_qkv      = nb43::q4k_chunk_bytes(nb43::QKV_DIM, 12);
        const size_t sz_o        = nb43::q4k_chunk_bytes(nb43::H, 12) * 2u;
        const size_t sz_gu       = nb43::q4k_chunk_bytes(nb43::GU_DIM, 12);
        const size_t sz_dn       = nb43::down_proj_disk_bytes();

        size_t cur = 0;
        for (int c = 0; c < DF2_N_TGT; ++c) { off_fc[c] = cur; cur = up(cur + sz_fc_chunk); }
        off_sel_hp = cur; cur = up(cur + sz_kproj);
        for (int i = 0; i < DF2_LAYERS; ++i) {
            auto& L = layers[i];
            L.off_qkv   = cur; cur = up(cur + sz_qkv);
            L.off_o     = cur; cur = up(cur + sz_o);
            L.off_gu    = cur; cur = up(cur + sz_gu);
            L.off_dn    = cur; cur = up(cur + sz_dn);
            L.off_aconv = cur; cur = up(cur + sz_kproj);
            L.off_mconv = cur; cur = up(cur + sz_kproj);
        }
        bo = mvm8_io_app->create_bo_buffer<u8>(cur);

        // Read Q4_K fc (5 contiguous chunks -> aligned offsets)
        {
            std::vector<u8> tmp_fc(sz_fc_chunk * DF2_N_TGT);
            read_raw("fc.q4k", tmp_fc.data(), tmp_fc.size());
            for (int c = 0; c < DF2_N_TGT; ++c) {
                std::memcpy(bo.data() + off_fc[c], tmp_fc.data() + (size_t)c * sz_fc_chunk, sz_fc_chunk);
            }
        }
        read_raw("sel.hidden_proj.q4k", bo.data() + off_sel_hp, sz_kproj);
        read_f32("hidden_norm", hidden_norm);
        read_f32("norm", norm);
        read_q80("sel.pred", sel_pred_q, sel_pred_s);
        read_q80("sel.succ", sel_succ_q, sel_succ_s);

        for (int i = 0; i < DF2_LAYERS; ++i) {
            auto& L = layers[i];
            std::string p = "l" + std::to_string(i);
            read_raw(p + ".qkv.q4k",         bo.data() + L.off_qkv,   sz_qkv);
            read_raw(p + ".o.q4k",           bo.data() + L.off_o,     sz_o);
            read_raw(p + ".gu.q4k",          bo.data() + L.off_gu,    sz_gu);
            read_raw(p + ".dn.q4k",          bo.data() + L.off_dn,    sz_dn);
            read_raw(p + ".aconv.kproj.q4k", bo.data() + L.off_aconv, sz_kproj);
            read_raw(p + ".mconv.kproj.q4k", bo.data() + L.off_mconv, sz_kproj);
            read_f32(p + ".in_norm",   L.in_norm);
            read_f32(p + ".post_norm", L.post_norm);
            read_f32(p + ".q_norm",    L.q_norm);
            read_f32(p + ".k_norm",    L.k_norm);
            read_f32(p + ".aconv.base", L.aconv_base);
            read_f32(p + ".mconv.base", L.mconv_base);
        }
        bo.sync_to_device();

        // Pre-create reusable M=8 runs bound to our single DFlash2 BO
        const int kb_1[1] = {12};
        const int kb_2[2] = {12, 12};
        for (int c = 0; c < DF2_N_TGT; ++c) {
            mvm8_fc[c] = get_mvm8_app(nb43::H, 1, kb_1, false, off_fc[c]).create_run(y_bo_m8, x_bo_m8, bo);
        }
        mvm8_sel_hp = get_mvm8_app(DF2_KPROJ_PAD, 1, kb_1, false, off_sel_hp).create_run(y_bo_m8, x_bo_m8, bo);
        for (int i = 0; i < DF2_LAYERS; ++i) {
            auto& L = layers[i];
            L.mvm8_qkv   = get_mvm8_app(nb43::QKV_DIM, 1, kb_1, false, L.off_qkv).create_run(y_bo_m8, x_bo_m8, bo);
            L.mvm8_o     = get_mvm8_app(nb43::H, 2, kb_2, true, L.off_o).create_run(y_bo_m8, x_bo_m8, bo);
            L.mvm8_gu    = get_mvm8_app(nb43::GU_DIM, 1, kb_1, false, L.off_gu).create_run(y_bo_m8, x_bo_m8, bo);
            L.mvm8_dn    = get_mvm8_app(nb43::H, 4, L.dn_k_blks, true, L.off_dn).create_run(y_bo_m8, x_bo_m8, bo);
            L.mvm8_aconv = get_mvm8_app(DF2_KPROJ_PAD, 1, kb_1, false, L.off_aconv).create_run(y_bo_m8, x_bo_m8, bo);
            L.mvm8_mconv = get_mvm8_app(DF2_KPROJ_PAD, 1, kb_1, false, L.off_mconv).create_run(y_bo_m8, x_bo_m8, bo);
        }

        // Pre-allocate scratch for L=8
        ctx_h.resize((size_t)DF2_BLOCK * nb43::H);
        x.resize((size_t)DF2_BLOCK * nb43::H);
        h.resize((size_t)DF2_BLOCK * nb43::H);
        h_conv.resize((size_t)DF2_BLOCK * nb43::H);
        dyn.resize((size_t)DF2_BLOCK * DF2_KPROJ_PAD);
        qkv.resize((size_t)DF2_BLOCK * nb43::QKV_DIM);
        att.resize((size_t)DF2_BLOCK * nb43::QDIM);
        o.resize((size_t)DF2_BLOCK * nb43::H);
        gu.resize((size_t)DF2_BLOCK * nb43::GU_DIM);
        mid.resize((size_t)DF2_BLOCK * nb43::FF);
        dn.resize((size_t)DF2_BLOCK * nb43::H);
        draft_logits.resize((size_t)(DF2_BLOCK - 1) * nb43::VOCAB_PAD);
        sel_hp.resize((size_t)DF2_BLOCK * DF2_KPROJ_PAD);

        loaded = true;
        std::fprintf(stderr, "[nb43-df2] Loaded DFlash2 (%d layers, NPU BO = %.1f MB)\n",
                     DF2_LAYERS, cur / (1024.0 * 1024.0));
        return true;
    }

    // Greedy CandidateSelector (top_k=16, rank=256) using NPU-computed sel_hp_buf [n_pos, 1024]
    // Single-threaded AVX-512 threshold scan skips 16 floats/cycle with ZERO thread-pool wakeups!
    std::vector<int> select_greedy(const float* sel_hp_buf, const float* logits, int n_pos, int anchor_id) {
        std::vector<int> path;
        path.reserve(n_pos);
        int pred = std::clamp(anchor_id, 0, nb43::VOCAB - 1);
        float pred_vec[DF2_RANK], succ_vec[DF2_RANK];
        struct TopItem { float v; int id; };
        TopItem top16[DF2_TOPK];
        for (int p = 0; p < n_pos; ++p) {
            const float* lg = logits + (size_t)p * nb43::VOCAB_PAD;
            for (int k = 0; k < DF2_TOPK; ++k) { top16[k].v = -1e30f; top16[k].id = 0; }
            float thresh = -1e30f;
            int v = 0;
#if defined(__AVX512F__)
            __m512 vthresh = _mm512_set1_ps(thresh);
            for (; v + 16 <= nb43::VOCAB; v += 16) {
                const __m512 lv = _mm512_loadu_ps(lg + v);
                __mmask16 mask = _mm512_cmp_ps_mask(lv, vthresh, _CMP_GT_OQ);
                while (mask) {
                    int bit = 0;
#if defined(_MSC_VER)
                    unsigned long idx = 0;
                    _BitScanForward(&idx, (unsigned long)mask);
                    bit = (int)idx;
#else
                    bit = __builtin_ctz((unsigned int)mask);
#endif
                    mask &= (mask - 1);
                    const float val = lg[v + bit];
                    if (val > thresh) {
                        int ins = DF2_TOPK - 1;
                        while (ins > 0 && val > top16[ins - 1].v) {
                            top16[ins] = top16[ins - 1];
                            --ins;
                        }
                        top16[ins] = {val, v + bit};
                        thresh = top16[DF2_TOPK - 1].v;
                        vthresh = _mm512_set1_ps(thresh);
                    }
                }
            }
#endif
            for (; v < nb43::VOCAB; ++v) {
                const float val = lg[v];
                if (val > thresh) {
                    int ins = DF2_TOPK - 1;
                    while (ins > 0 && val > top16[ins - 1].v) {
                        top16[ins] = top16[ins - 1];
                        --ins;
                    }
                    top16[ins] = {val, v};
                    thresh = top16[DF2_TOPK - 1].v;
                }
            }
            df2_dequant_q80_row(sel_pred_q.data() + (size_t)pred * DF2_RANK,
                                sel_pred_s.data() + (size_t)pred * (DF2_RANK / 32), DF2_RANK, pred_vec);
            const float* hpp = sel_hp_buf + (size_t)p * DF2_KPROJ_PAD;
            for (int r = 0; r < DF2_RANK; ++r) pred_vec[r] *= hpp[r];
            float best_sc = -1e30f;
            int best_id = top16[0].id;
            for (int k = 0; k < DF2_TOPK; ++k) {
                const int cid = top16[k].id;
                df2_dequant_q80_row(sel_succ_q.data() + (size_t)cid * DF2_RANK,
                                    sel_succ_s.data() + (size_t)cid * (DF2_RANK / 32), DF2_RANK, succ_vec);
#if defined(__AVX512F__)
                __m512 acc = _mm512_setzero_ps();
                for (int r = 0; r < DF2_RANK; r += 16) {
                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(pred_vec + r), _mm512_loadu_ps(succ_vec + r), acc);
                }
                const float dot = _mm512_reduce_add_ps(acc);
#else
                float dot = 0.f;
                for (int r = 0; r < DF2_RANK; ++r) dot += pred_vec[r] * succ_vec[r];
#endif
                const float sc = top16[k].v + dot;
                if (sc > best_sc) { best_sc = sc; best_id = cid; }
            }
            pred = best_id;
            path.push_back(pred);
        }
        return path;
    }
};

} // namespace nb43_df2
