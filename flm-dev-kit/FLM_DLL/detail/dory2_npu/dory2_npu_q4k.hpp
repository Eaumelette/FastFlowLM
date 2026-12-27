// Copyright (c) 2026 dory2-flm contributors.
// Zero-padding Q4_K 16-channel M=1 / M=8 packing, AWQ scaling, zero-RTP NPU sequences,
// CPU reference, and symmetric INT8 adapter matmul for Dory 2.0 4B.
#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#include "npu_utils/npu_utils.hpp"
#include "dory2_npu_mm.hpp"
#include "dory2_thread_pool.hpp"

namespace dory2_q4k {

static constexpr uint32_t Q4K_BLOCK_BYTES = 4736;
static constexpr uint32_t Q4K_BLOCK_BF16  = 2368;
static constexpr int      Q4K_ROWS        = 32;
static constexpr int      Q4K_COLS        = 256;
static constexpr int      Q4K_GROUP       = 32;
static constexpr int      Q4K_NG          = Q4K_COLS / Q4K_GROUP;  // 8
static constexpr uint32_t Q4K_DIN         = 3072;
static constexpr uint32_t Q4K_K_BLOCKS    = Q4K_DIN / Q4K_COLS;    // 12
static constexpr uint32_t Q4K_HDR_BYTES   = 64;
static constexpr uint32_t Q4K_HDR_BF16    = 32;
static constexpr uint32_t Q4K_M1_X_BF16   = Q4K_HDR_BF16 + Q4K_DIN;  // 3104
static constexpr int32_t  Q4K_FLAG_RELU2    = 1;
static constexpr int32_t  Q4K_FLAG_ACCUM_K4 = 2;

// M=8 batched kernel (LMH_D=3072, LMH_XSPLIT=1)
static constexpr uint32_t Q4K_M8_XT       = (Q4K_DIN / 8) * 72;      // 27648 B
static constexpr uint32_t Q4K_M8_XST      = Q4K_K_BLOCKS * 72;       // 864 B
static constexpr uint32_t Q4K_M8_XH_BYTES = ((Q4K_HDR_BYTES + Q4K_M8_XT + Q4K_M8_XST + 63) / 64) * 64; // 28608 B
static constexpr uint32_t Q4K_M8_XH_BF16  = Q4K_M8_XH_BYTES / 2;     // 14304 bf16
static constexpr uint32_t Q4K_M8_CHUNK_BYTES = 2 * Q4K_M8_XH_BYTES;  // 57216 B

inline size_t q4k_bytes(int rows, int cols) {
    assert(rows % 64 == 0 && cols % 3072 == 0);
    return (size_t)(rows / 32) * (size_t)(cols / 256) * Q4K_BLOCK_BYTES;
}

inline uint16_t f2bf_up(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint16_t h = (uint16_t)(u >> 16);
    if (dory2_mm::bf16_to_f32_scalar(h) < f) ++h;
    return h;
}

/// Weighted least-squares group fit (11-step search, fast load with Q4_K accuracy).
inline void fit_group_q4k(const float* x, float& scale, float& umin) {
    float mn = x[0], mx = x[0], sx2 = 0.f;
    for (int i = 0; i < Q4K_GROUP; ++i) {
        mn = std::min(mn, x[i]);
        mx = std::max(mx, x[i]);
        sx2 += x[i] * x[i];
    }
    if (mn > 0.f) mn = 0.f;
    if (mx == mn) { scale = 0.f; umin = -mn; return; }
    const float av = std::sqrt(sx2 / (float)Q4K_GROUP);
    float w[Q4K_GROUP];
    for (int i = 0; i < Q4K_GROUP; ++i) w[i] = av + std::fabs(x[i]);
    auto err_of = [&](float s, float m) {
        float e = 0.f;
        const float inv_s = s > 0.f ? 1.f / s : 0.f;
        for (int i = 0; i < Q4K_GROUP; ++i) {
            float q = s > 0.f ? std::clamp(std::nearbyint((x[i] - m) * inv_s), 0.f, 15.f) : 0.f;
            float d = s * q + m - x[i];
            e += w[i] * d * d;
        }
        return e;
    };
    float best_s = (mx - mn) / 15.f, best_m = mn, best_e = err_of(best_s, best_m);
    const float inv_rng = 1.f / (mx - mn);
    for (int is = 0; is <= 10; ++is) {
        const float iscale = (-1.f + 0.2f * (float)is + 15.f) * inv_rng;
        float sw = 0.f, sxv = 0.f, sl = 0.f, sl2 = 0.f, sxl = 0.f;
        for (int i = 0; i < Q4K_GROUP; ++i) {
            float l = std::clamp(std::nearbyint(iscale * (x[i] - mn)), 0.f, 15.f);
            sw += w[i]; sxv += w[i] * x[i]; sl += w[i] * l; sl2 += w[i] * l * l; sxl += w[i] * l * x[i];
        }
        const float D = sw * sl2 - sl * sl;
        if (D <= 0.f) continue;
        float s = (sw * sxl - sxv * sl) / D, m = (sl2 * sxv - sl * sxl) / D;
        if (m > 0.f) { m = 0.f; s = sl2 > 0.f ? sxl / sl2 : 0.f; }
        if (s <= 0.f) continue;
        const float e = err_of(s, m);
        if (e < best_e) { best_e = e; best_s = s; best_m = m; }
    }
    scale = best_s;
    umin = -best_m;
}

inline void refit_q4k(const float* t, uint16_t& P, uint8_t* p) {
    float tmax = 0.f;
    for (int j = 0; j < Q4K_NG; ++j) tmax = std::max(tmax, t[j]);
    if (tmax == 0.f) { P = 0; std::memset(p, 0, Q4K_NG); return; }
    const uint16_t h0 = f2bf_up(tmax / 255.f);
    float best = INFINITY;
    for (uint16_t h = h0; h < h0 + 3; ++h) {
        const float Pf = dory2_mm::bf16_to_f32_scalar(h);
        const float inv_P = Pf > 0.f ? 1.f / Pf : 0.f;
        uint8_t c[Q4K_NG];
        float e = 0.f;
        for (int j = 0; j < Q4K_NG; ++j) {
            c[j] = (uint8_t)std::min(255.f, std::nearbyint(t[j] * inv_P));
            float d = Pf * (float)c[j] - t[j];
            e += d * d;
        }
        if (e < best) { best = e; P = h; std::memcpy(p, c, Q4K_NG); }
    }
}

inline void pack_one_q4k_row(int r, const float* x, uint8_t* sc, uint8_t* mi, uint8_t* qs,
                             uint16_t* S, uint16_t* M) {
    float t[Q4K_NG], u[Q4K_NG];
    for (int g = 0; g < Q4K_NG; ++g) fit_group_q4k(x + g * Q4K_GROUP, t[g], u[g]);
    uint8_t sp[Q4K_NG], mp[Q4K_NG];
    refit_q4k(t, S[r], sp);
    refit_q4k(u, M[r], mp);
    const float Sf = dory2_mm::bf16_to_f32_scalar(S[r]);
    const float Mf = dory2_mm::bf16_to_f32_scalar(M[r]);
    M[r] = dory2_mm::f32_to_bf16_rne(-Mf);
    const int br = r >> 1;
    const int sh = (r & 1) * 4;
    for (int g = 0; g < Q4K_NG; ++g) {
        sc[g * Q4K_ROWS + r] = sp[g];
        mi[g * Q4K_ROWS + r] = mp[g];
        const float d = Sf * (float)sp[g];
        const float dm = Mf * (float)mp[g];
        const float inv_d = d > 0.f ? 1.f / d : 0.f;
        for (int i = 0; i < Q4K_GROUP; ++i) {
            const int c = g * Q4K_GROUP + i;
            const int q = d > 0.f ? (int)std::clamp(std::nearbyint((x[c] + dm) * inv_d), 0.f, 15.f) : 0;
            qs[c * (Q4K_ROWS / 2) + br] |= (uint8_t)(q << sh);
        }
    }
}

/// Re-quantize Q8_0 32x256 source blocks (row-block major) into zero-padding 4736 B Q4_K blocks
/// ordered directly for 16-channel M=1/M=8 kernels: [chunk][slab][k=0..11][i=0..1].
inline void requant_q80_to_q4k_blocks(u8* dst, const u8* q8_src, int rows, int cols,
                                      const float* col_scales = nullptr,
                                      const float* row_scales = nullptr) {
    assert(rows % 1024 == 0 && cols % 3072 == 0);
    const int q8_bpr = cols / 256;
    const int k_chunks = cols / 3072;
    const int n_slabs = rows / 64;
    const int total_slabs = k_chunks * n_slabs;
    dory2_pool::load_parallel_for(total_slabs, [&](int idx) {
        const int kc = idx / n_slabs;
        const int slab = idx % n_slabs;
        for (int k = 0; k < 12; ++k) {
            const int bc = kc * 12 + k;
            const int c_base = bc * 256;
            for (int i = 0; i < 2; ++i) {
                const int rb = slab * 2 + i;
                const u8* sblk = q8_src + ((size_t)rb * q8_bpr + (size_t)bc) * dory2_mm::MIX_Q80_BLOCK_BYTES;
                const uint16_t* s8 = reinterpret_cast<const uint16_t*>(sblk);
                const int8_t* q8 = reinterpret_cast<const int8_t*>(sblk + 512);
                const size_t d_blk = ((size_t)kc * n_slabs * 24 + (size_t)slab * 24 + (size_t)k * 2 + (size_t)i);
                u8* dblk = dst + d_blk * Q4K_BLOCK_BYTES;
                u8* sc = dblk;
                u8* mi = dblk + 256;
                u8* qs = dblk + 512;
                uint16_t* S = reinterpret_cast<uint16_t*>(dblk + 4608);
                uint16_t* M = reinterpret_cast<uint16_t*>(dblk + 4672);
                std::memset(qs, 0, 4096);
                for (int r = 0; r < 32; ++r) {
                    const float rs = row_scales ? row_scales[rb * 32 + r] : 1.f;
                    float x[256];
                    if (col_scales) {
                        for (int c = 0; c < 256; ++c) {
                            x[c] = dory2_mm::bf16_to_f32_scalar(s8[(c / 32) * 32 + r]) * (float)q8[c * 32 + r] * col_scales[c_base + c] * rs;
                        }
                    } else if (row_scales) {
                        for (int c = 0; c < 256; ++c) {
                            x[c] = dory2_mm::bf16_to_f32_scalar(s8[(c / 32) * 32 + r]) * (float)q8[c * 32 + r] * rs;
                        }
                    } else {
                        for (int c = 0; c < 256; ++c) {
                            x[c] = dory2_mm::bf16_to_f32_scalar(s8[(c / 32) * 32 + r]) * (float)q8[c * 32 + r];
                        }
                    }
                    pack_one_q4k_row(r, x, sc, mi, qs, S, M);
                }
            }
        }
    });
}

/// Quantize dense row-major BF16 weight [rows, cols] into 16-channel Q4_K blocks.
inline void quantize_bf16_to_q4k_blocks(u8* dst, const uint16_t* w_bf16, int rows, int cols,
                                        const float* col_scales = nullptr) {
    assert(rows % 1024 == 0 && cols % 3072 == 0);
    const int k_chunks = cols / 3072;
    const int n_slabs = rows / 64;
    const int total_slabs = k_chunks * n_slabs;
    dory2_pool::load_parallel_for(total_slabs, [&](int idx) {
        const int kc = idx / n_slabs;
        const int slab = idx % n_slabs;
        for (int k = 0; k < 12; ++k) {
            const int c_base = (kc * 12 + k) * 256;
            for (int i = 0; i < 2; ++i) {
                const int rb = slab * 2 + i;
                const size_t d_blk = ((size_t)kc * n_slabs * 24 + (size_t)slab * 24 + (size_t)k * 2 + (size_t)i);
                u8* dblk = dst + d_blk * Q4K_BLOCK_BYTES;
                u8* sc = dblk;
                u8* mi = dblk + 256;
                u8* qs = dblk + 512;
                uint16_t* S = reinterpret_cast<uint16_t*>(dblk + 4608);
                uint16_t* M = reinterpret_cast<uint16_t*>(dblk + 4672);
                std::memset(qs, 0, 4096);
                for (int r = 0; r < 32; ++r) {
                    const uint16_t* row_src = w_bf16 + (size_t)(rb * 32 + r) * cols + c_base;
                    float x[256];
                    if (col_scales) {
                        for (int c = 0; c < 256; ++c) {
                            x[c] = dory2_mm::bf16_to_f32_scalar(row_src[c]) * col_scales[c_base + c];
                        }
                    } else {
                        for (int c = 0; c < 256; ++c) {
                            x[c] = dory2_mm::bf16_to_f32_scalar(row_src[c]);
                        }
                    }
                    pack_one_q4k_row(r, x, sc, mi, qs, S, M);
                }
            }
        }
    });
}

/// CPU reference matching the 16-channel Q4_K block layout.
inline void linear_q4k_from_blocks(const u8* w_blocks, const float* x, int L, int cols, float* y, int rows) {
    const int k_chunks = cols / 3072;
    const int n_slabs = rows / 64;
    const int P = rows / 32;
    dory2_pool::parallel_for(P, [&](int p) {
        const int slab = p / 2;
        const int ii = p & 1;
        for (int l = 0; l < L; ++l) {
            const float* xl = x + (size_t)l * cols;
            float acc[32] = {0};
            for (int kc = 0; kc < k_chunks; ++kc) {
                for (int k = 0; k < 12; ++k) {
                    const size_t d_blk = ((size_t)kc * n_slabs * 24 + (size_t)slab * 24 + (size_t)k * 2 + (size_t)ii);
                    const u8* b = w_blocks + d_blk * Q4K_BLOCK_BYTES;
                    const u8* sc = b;
                    const u8* mi = b + 256;
                    const u8* qs = b + 512;
                    const uint16_t* S = reinterpret_cast<const uint16_t*>(b + 4608);
                    const uint16_t* M = reinterpret_cast<const uint16_t*>(b + 4672);
                    const int c_base = (kc * 12 + k) * 256;
                    for (int g = 0; g < 8; ++g) {
                        const int c0 = c_base + g * 32;
                        float xsum = 0.f;
                        for (int cc = 0; cc < 32; ++cc) xsum += xl[c0 + cc];
                        for (int r = 0; r < 32; ++r) {
                            const float Sf = dory2_mm::bf16_to_f32_scalar(S[r]);
                            const float Mf = dory2_mm::bf16_to_f32_scalar(M[r]);
                            const float d = Sf * (float)sc[g * 32 + r];
                            const float dm = Mf * (float)mi[g * 32 + r];
                            const int br = r >> 1;
                            const int sh = (r & 1) * 4;
                            float dot = 0.f;
                            for (int cc = 0; cc < 32; ++cc) {
                                const float qv = (float)((qs[(g * 32 + cc) * 16 + br] >> sh) & 0xF);
                                dot += xl[c0 + cc] * qv;
                            }
                            acc[r] += dot * d + xsum * dm;
                        }
                    }
                }
            }
            float* yl = y + (size_t)l * rows + (size_t)p * 32;
            std::memcpy(yl, acc, sizeof(float) * 32);
        }
    });
}

/// Zero-RTP NPU sequence for dory2_mvm_q4k.xclbin (16 shim MM2S channels, zero padding).
/// Argument order: y=0, x=1, w=2.
inline void gen_dory2_mvm_q4k_seq(npu_sequence* seq, uint32_t Dout, uint32_t k_chunks, size_t weight_offset) {
    static constexpr int y_arg_id = 0;
    static constexpr int x_arg_id = 1;
    static constexpr int w_arg_id = 2;
    static constexpr uint32_t M_PER_ROUND = 1024;
    static constexpr uint32_t M_PER_COL = 128;
    static constexpr int X_PKT_ID = 0;
    static constexpr int W_PKT_ID = 1;
    static constexpr int NO_PKT = -1;
    static constexpr int LOOKAHEAD = 3;
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

    assert(Dout % M_PER_ROUND == 0);
    assert(k_chunks == 1 || k_chunks == 4);
    const int rounds = (int)(Dout / M_PER_ROUND);
    const size_t W_PER_STREAM = (size_t)2 * Q4K_K_BLOCKS * Q4K_BLOCK_BF16;  // 56832 bf16
    const size_t W_PER_COL = 2 * W_PER_STREAM;
    const size_t W_PER_ROUND = 8 * W_PER_COL;
    const size_t W_CHUNK = (size_t)rounds * W_PER_ROUND;
    const size_t w_base = weight_offset / sizeof(bf16);

    seq->clear_cmds();

    for (uint32_t kc = 0; kc < k_chunks; ++kc) {
        const uint32_t x_off = kc * Q4K_M1_X_BF16;
        const uint32_t y_base = kc * Dout;
        const size_t w_kc = w_base + (size_t)kc * W_CHUNK;
        const int lookahead = std::min(LOOKAHEAD, rounds);

        seq->npu_dma_memcpy_nd(
            sizeof(bf16), x_arg_id, MM2S, IT[0], npu_bd_id(bd_0), it_channel_0,
            {0, 0, 0, x_off},
            {1, 1, 1, Q4K_M1_X_BF16},
            {0, 0, 0, 1},
            X_PKT_ID, 0, false, aggressive_cache
        );

        for (int r = 0; r < rounds; ++r) {
            const int bd_offset = (r % (LOOKAHEAD + 1)) * 3;
            const npu_bd_id bd_y  = npu_bd_id(bd_1 + bd_offset);
            const npu_bd_id bd_wa = npu_bd_id(bd_2 + bd_offset);
            const npu_bd_id bd_wb = npu_bd_id(bd_3 + bd_offset);
            for (size_t col = 0; col < 8; ++col) {
                const size_t w_col_off = w_kc + (size_t)r * W_PER_ROUND + col * W_PER_COL;
                const uint32_t y_off = y_base + (uint32_t)r * M_PER_ROUND + (uint32_t)col * M_PER_COL;
                seq->npu_dma_memcpy_nd(
                    sizeof(bf16), y_arg_id, S2MM, IT[col], bd_y, it_channel_0,
                    {0, 0, 0, y_off},
                    {1, 1, 1, M_PER_COL},
                    {0, 0, 0, 1},
                    NO_PKT, 0, true, aggressive_cache
                );
                seq->npu_dma_memcpy_nd(
                    sizeof(bf16), w_arg_id, MM2S, IT[col], bd_wa, it_channel_1,
                    {0, 0, 0, (uint32_t)w_col_off},
                    {1, 1, 1, (uint32_t)W_PER_STREAM},
                    {0, 0, 0, 1},
                    NO_PKT, 0, false, aggressive_cache
                );
                seq->npu_dma_memcpy_nd(
                    sizeof(bf16), w_arg_id, MM2S, IT[col], bd_wb, it_channel_0,
                    {0, 0, 0, (uint32_t)(w_col_off + W_PER_STREAM)},
                    {1, 1, 1, (uint32_t)W_PER_STREAM},
                    {0, 0, 0, 1},
                    col == 0 ? W_PKT_ID : NO_PKT, 0, false, aggressive_cache
                );
                if (r >= lookahead) {
                    seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
                }
            }
        }
        for (size_t col = 0; col < 8; ++col) {
            for (int i = 0; i < lookahead; ++i) {
                seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
            }
        }
    }

    seq->cmds2seq();
}

/// Fused MLP up_proj sequence (Dout=12288, k_chunks=1): writes outputs directly into the
/// 4 payload regions of h_bo_mlp, skipping the 4 static 64-byte headers (ready for down_proj k4).
inline void gen_dory2_mvm_q4k_mlp_up_seq(npu_sequence* seq, size_t weight_offset) {
    static constexpr int y_arg_id = 0;
    static constexpr int x_arg_id = 1;
    static constexpr int w_arg_id = 2;
    static constexpr uint32_t M_PER_ROUND = 1024;
    static constexpr uint32_t M_PER_COL = 128;
    static constexpr int rounds = 12;
    static constexpr int X_PKT_ID = 0;
    static constexpr int W_PKT_ID = 1;
    static constexpr int NO_PKT = -1;
    static constexpr int LOOKAHEAD = 3;
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

    const size_t W_PER_STREAM = (size_t)2 * Q4K_K_BLOCKS * Q4K_BLOCK_BF16;
    const size_t W_PER_COL = 2 * W_PER_STREAM;
    const size_t W_PER_ROUND = 8 * W_PER_COL;
    const size_t w_base = weight_offset / sizeof(bf16);

    seq->clear_cmds();
    seq->npu_dma_memcpy_nd(
        sizeof(bf16), x_arg_id, MM2S, IT[0], npu_bd_id(bd_0), it_channel_0,
        {0, 0, 0, 0},
        {1, 1, 1, Q4K_M1_X_BF16},
        {0, 0, 0, 1},
        X_PKT_ID, 0, false, aggressive_cache
    );
    for (int r = 0; r < rounds; ++r) {
        const int bd_offset = (r % (LOOKAHEAD + 1)) * 3;
        const npu_bd_id bd_y  = npu_bd_id(bd_1 + bd_offset);
        const npu_bd_id bd_wa = npu_bd_id(bd_2 + bd_offset);
        const npu_bd_id bd_wb = npu_bd_id(bd_3 + bd_offset);
        const uint32_t kc_dst = (uint32_t)(r / 3);
        const uint32_t r_dst  = (uint32_t)(r % 3);
        for (size_t col = 0; col < 8; ++col) {
            const size_t w_col_off = w_base + (size_t)r * W_PER_ROUND + col * W_PER_COL;
            const uint32_t y_off = kc_dst * Q4K_M1_X_BF16 + Q4K_HDR_BF16 + r_dst * M_PER_ROUND + (uint32_t)col * M_PER_COL;
            seq->npu_dma_memcpy_nd(
                sizeof(bf16), y_arg_id, S2MM, IT[col], bd_y, it_channel_0,
                {0, 0, 0, y_off},
                {1, 1, 1, M_PER_COL},
                {0, 0, 0, 1},
                NO_PKT, 0, true, aggressive_cache
            );
            seq->npu_dma_memcpy_nd(
                sizeof(bf16), w_arg_id, MM2S, IT[col], bd_wa, it_channel_1,
                {0, 0, 0, (uint32_t)w_col_off},
                {1, 1, 1, (uint32_t)W_PER_STREAM},
                {0, 0, 0, 1},
                NO_PKT, 0, false, aggressive_cache
            );
            seq->npu_dma_memcpy_nd(
                sizeof(bf16), w_arg_id, MM2S, IT[col], bd_wb, it_channel_0,
                {0, 0, 0, (uint32_t)(w_col_off + W_PER_STREAM)},
                {1, 1, 1, (uint32_t)W_PER_STREAM},
                {0, 0, 0, 1},
                col == 0 ? W_PKT_ID : NO_PKT, 0, false, aggressive_cache
            );
            if (r >= LOOKAHEAD) {
                seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
            }
        }
    }
    for (size_t col = 0; col < 8; ++col) {
        for (int i = 0; i < LOOKAHEAD; ++i) {
            seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
        }
    }
    seq->cmds2seq();
}

/// Fused MLP down_proj k_chunks=4 sequence (Dout=3072, rounds=3): accumulates 4 K-chunks
/// in tile DM (FLAG_ACCUM_K4) and emits S2MM outputs only on kc == 3.
inline void gen_dory2_mvm_q4k_k4_seq(npu_sequence* seq, uint32_t Dout, size_t weight_offset) {
    static constexpr int y_arg_id = 0;
    static constexpr int x_arg_id = 1;
    static constexpr int w_arg_id = 2;
    static constexpr uint32_t M_PER_ROUND = 1024;
    static constexpr uint32_t M_PER_COL = 128;
    static constexpr uint32_t k_chunks = 4;
    static constexpr int X_PKT_ID = 0;
    static constexpr int W_PKT_ID = 1;
    static constexpr int NO_PKT = -1;
    static constexpr int LOOKAHEAD = 3;
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

    assert(Dout == 3072);
    const int rounds = (int)(Dout / M_PER_ROUND);  // 3
    const size_t W_PER_STREAM = (size_t)2 * Q4K_K_BLOCKS * Q4K_BLOCK_BF16;
    const size_t W_PER_COL = 2 * W_PER_STREAM;
    const size_t W_PER_ROUND = 8 * W_PER_COL;
    const size_t W_CHUNK = (size_t)rounds * W_PER_ROUND;
    const size_t w_base = weight_offset / sizeof(bf16);

    seq->clear_cmds();
    for (uint32_t kc = 0; kc < k_chunks; ++kc) {
        const uint32_t x_off = kc * Q4K_M1_X_BF16;
        const size_t w_kc = w_base + (size_t)kc * W_CHUNK;
        const bool is_last_kc = (kc + 1 == k_chunks);

        seq->npu_dma_memcpy_nd(
            sizeof(bf16), x_arg_id, MM2S, IT[0], npu_bd_id(bd_0), it_channel_0,
            {0, 0, 0, x_off},
            {1, 1, 1, Q4K_M1_X_BF16},
            {0, 0, 0, 1},
            X_PKT_ID, 0, false, aggressive_cache
        );
        for (int r = 0; r < rounds; ++r) {
            const int bd_offset = r * 3;
            const npu_bd_id bd_y  = npu_bd_id(bd_1 + bd_offset);
            const npu_bd_id bd_wa = npu_bd_id(bd_2 + bd_offset);
            const npu_bd_id bd_wb = npu_bd_id(bd_3 + bd_offset);
            for (size_t col = 0; col < 8; ++col) {
                const size_t w_col_off = w_kc + (size_t)r * W_PER_ROUND + col * W_PER_COL;
                if (is_last_kc) {
                    const uint32_t y_off = (uint32_t)r * M_PER_ROUND + (uint32_t)col * M_PER_COL;
                    seq->npu_dma_memcpy_nd(
                        sizeof(bf16), y_arg_id, S2MM, IT[col], bd_y, it_channel_0,
                        {0, 0, 0, y_off},
                        {1, 1, 1, M_PER_COL},
                        {0, 0, 0, 1},
                        NO_PKT, 0, true, aggressive_cache
                    );
                }
                const bool tok_mm2s = (!is_last_kc && r == rounds - 1);
                seq->npu_dma_memcpy_nd(
                    sizeof(bf16), w_arg_id, MM2S, IT[col], bd_wa, it_channel_1,
                    {0, 0, 0, (uint32_t)w_col_off},
                    {1, 1, 1, (uint32_t)W_PER_STREAM},
                    {0, 0, 0, 1},
                    NO_PKT, 0, tok_mm2s, aggressive_cache
                );
                seq->npu_dma_memcpy_nd(
                    sizeof(bf16), w_arg_id, MM2S, IT[col], bd_wb, it_channel_0,
                    {0, 0, 0, (uint32_t)(w_col_off + W_PER_STREAM)},
                    {1, 1, 1, (uint32_t)W_PER_STREAM},
                    {0, 0, 0, 1},
                    col == 0 ? W_PKT_ID : NO_PKT, 0, tok_mm2s, aggressive_cache
                );
            }
        }
        if (!is_last_kc) {
            for (size_t col = 0; col < 8; ++col) {
                seq->npu_dma_wait(IT[col], MM2S, it_channel_0);
                seq->npu_dma_wait(IT[col], MM2S, it_channel_1);
            }
        } else {
            for (size_t col = 0; col < 8; ++col) {
                for (int i = 0; i < rounds; ++i) {
                    seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
                }
            }
        }
    }
    seq->cmds2seq();
}

/// Zero-RTP NPU sequence for dory2_mvm8_q4k.xclbin (8-token batch verify/prefill).
/// Argument order: y=0, x=1, w=2.
inline void gen_dory2_mvm8_q4k_seq(npu_sequence* seq, uint32_t Dout, uint32_t k_chunks, size_t weight_offset) {
    static constexpr int y_arg_id = 0;
    static constexpr int x_arg_id = 1;
    static constexpr int w_arg_id = 2;
    static constexpr uint32_t M_PER_ROUND = 1024;
    static constexpr uint32_t Y_COL = 1024;       // 4 cores * 256 bf16
    static constexpr uint32_t Y_ROUND = 8 * Y_COL; // 8192 bf16
    static constexpr int X_PKT_ID = 0;
    static constexpr int W_PKT_ID = 1;
    static constexpr int X_LO_PKT_ID = 2;
    static constexpr int NO_PKT = -1;
    static constexpr int LOOKAHEAD = 3;
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

    assert(Dout % M_PER_ROUND == 0);
    assert(k_chunks == 1 || k_chunks == 4);
    const int rounds = (int)(Dout / M_PER_ROUND);
    const size_t W_PER_STREAM = (size_t)2 * Q4K_K_BLOCKS * Q4K_BLOCK_BF16;
    const size_t W_PER_COL = 2 * W_PER_STREAM;
    const size_t W_PER_ROUND = 8 * W_PER_COL;
    const size_t W_CHUNK = (size_t)rounds * W_PER_ROUND;
    const size_t w_base = weight_offset / sizeof(bf16);

    seq->clear_cmds();

    for (uint32_t kc = 0; kc < k_chunks; ++kc) {
        const uint32_t x_hi_off = kc * 2 * Q4K_M8_XH_BF16;
        const uint32_t x_lo_off = x_hi_off + Q4K_M8_XH_BF16;
        const uint32_t y_base = kc * (uint32_t)rounds * Y_ROUND;
        const size_t w_kc = w_base + (size_t)kc * W_CHUNK;
        const int lookahead = std::min(LOOKAHEAD, rounds);

        seq->npu_dma_memcpy_nd(
            sizeof(bf16), x_arg_id, MM2S, IT[0], npu_bd_id(bd_0), it_channel_0,
            {0, 0, 0, x_hi_off},
            {1, 1, 1, Q4K_M8_XH_BF16},
            {0, 0, 0, 1},
            X_PKT_ID, 0, false, aggressive_cache
        );
        seq->npu_dma_memcpy_nd(
            sizeof(bf16), x_arg_id, MM2S, IT[0], npu_bd_id(bd_13), it_channel_0,
            {0, 0, 0, x_lo_off},
            {1, 1, 1, Q4K_M8_XH_BF16},
            {0, 0, 0, 1},
            X_LO_PKT_ID, 0, false, aggressive_cache
        );

        for (int r = 0; r < rounds; ++r) {
            const int bd_offset = (r % (LOOKAHEAD + 1)) * 3;
            const npu_bd_id bd_y  = npu_bd_id(bd_1 + bd_offset);
            const npu_bd_id bd_wa = npu_bd_id(bd_2 + bd_offset);
            const npu_bd_id bd_wb = npu_bd_id(bd_3 + bd_offset);
            for (size_t col = 0; col < 8; ++col) {
                const size_t w_col_off = w_kc + (size_t)r * W_PER_ROUND + col * W_PER_COL;
                const uint32_t y_off = y_base + (uint32_t)r * Y_ROUND + (uint32_t)col * Y_COL;
                seq->npu_dma_memcpy_nd(
                    sizeof(bf16), y_arg_id, S2MM, IT[col], bd_y, it_channel_0,
                    {0, 0, 0, y_off},
                    {1, 1, 1, Y_COL},
                    {0, 0, 0, 1},
                    NO_PKT, 0, true, aggressive_cache
                );
                seq->npu_dma_memcpy_nd(
                    sizeof(bf16), w_arg_id, MM2S, IT[col], bd_wa, it_channel_1,
                    {0, 0, 0, (uint32_t)w_col_off},
                    {1, 1, 1, (uint32_t)W_PER_STREAM},
                    {0, 0, 0, 1},
                    NO_PKT, 0, false, aggressive_cache
                );
                seq->npu_dma_memcpy_nd(
                    sizeof(bf16), w_arg_id, MM2S, IT[col], bd_wb, it_channel_0,
                    {0, 0, 0, (uint32_t)(w_col_off + W_PER_STREAM)},
                    {1, 1, 1, (uint32_t)W_PER_STREAM},
                    {0, 0, 0, 1},
                    col == 0 ? W_PKT_ID : NO_PKT, 0, false, aggressive_cache
                );
                if (r >= lookahead) {
                    seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
                }
            }
        }
        for (size_t col = 0; col < 8; ++col) {
            for (int i = 0; i < lookahead; ++i) {
                seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
            }
        }
    }

    seq->cmds2seq();
}

// ---- M=8 bfp16ebs8 hi/lo packer & unpacker (exact match to lm_head8) -------
inline void bfp_enc8_rne(uint8_t* out, const uint16_t* v) {
    int ex[8], mx = 0;
    for (int i = 0; i < 8; ++i) {
        ex[i] = (v[i] >> 7) & 0xFF;
        if (ex[i] > mx) mx = ex[i];
    }
    out[0] = (uint8_t)mx;
    for (int i = 0; i < 8; ++i) {
        int32_t mag = (int32_t)(((uint32_t)v[i] & 0x7Fu) << 16);
        if (ex[i]) mag |= 0x800000;
        const int32_t sg = (v[i] & 0x8000u) ? -mag : mag;
        int sh = 17 + mx - ex[i];
        if (sh > 31) sh = 31;
        int32_t q = sg >> sh;
        const int32_t rem = sg - (int32_t)((uint32_t)q << sh);
        const int32_t half = 1 << (sh - 1);
        if (rem > half || (rem == half && (q & 1))) ++q;
        if (q > 127) q = 127;
        out[1 + i] = (uint8_t)(int8_t)q;
    }
}

inline void bfp_dec8(float* d, const uint8_t* b) {
    const int e = (int)b[0];
    float sc;
    if (e >= 7) {
        const uint32_t u = (uint32_t)(e - 6) << 23;
        std::memcpy(&sc, &u, 4);
    } else {
        sc = std::ldexp(1.0f, e - 133);
    }
    for (int i = 0; i < 8; ++i) d[i] = (float)(int8_t)b[1 + i] * sc;
}

inline void bfp_enc8_fast(uint8_t* out, float* dec_out, const float* v) {
#if defined(__AVX512F__) || defined(__AVX2__)
    const __m256 vf = _mm256_loadu_ps(v);
    const __m256 vabs = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), vf);
    // Horizontal max of 8 floats
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vabs), _mm256_extractf128_ps(vabs, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    const float mx_val = _mm_cvtss_f32(m4);
    uint32_t mxb;
    std::memcpy(&mxb, &mx_val, 4);
    const int mx = (int)((mxb >> 23) & 0xFFu);
    if (mx == 0 || mx >= 254) {
        std::memset(out, 0, 9);
        _mm256_storeu_ps(dec_out, _mm256_setzero_ps());
        return;
    }
    // sc = 2^(mx - 133), inv_sc = 2^(133 - mx)
    // Normal IEEE fp32 exponent bias is 127, so 2^p has biased exponent 127 + p.
    const int exp_inv = 260 - mx; // 127 + (133 - mx)
    const int exp_sc  = mx - 6;   // 127 + (mx - 133)
    float inv_sc, sc;
    if (exp_inv > 0 && exp_inv < 255) {
        const uint32_t ui = (uint32_t)exp_inv << 23;
        std::memcpy(&inv_sc, &ui, 4);
    } else {
        inv_sc = std::ldexp(1.0f, 133 - mx);
    }
    if (exp_sc > 0 && exp_sc < 255) {
        const uint32_t us = (uint32_t)exp_sc << 23;
        std::memcpy(&sc, &us, 4);
    } else {
        sc = std::ldexp(1.0f, mx - 133);
    }
    __m256i qi = _mm256_cvtps_epi32(_mm256_mul_ps(vf, _mm256_set1_ps(inv_sc)));
    qi = _mm256_min_epi32(qi, _mm256_set1_epi32(127));
    qi = _mm256_max_epi32(qi, _mm256_set1_epi32(-128));
    _mm256_storeu_ps(dec_out, _mm256_mul_ps(_mm256_cvtepi32_ps(qi), _mm256_set1_ps(sc)));
    out[0] = (uint8_t)mx;
    // Pack 8 int32 lanes into 8 int8 bytes
    const __m128i lo = _mm256_castsi256_si128(qi);
    const __m128i hi = _mm256_extracti128_si256(qi, 1);
    const __m128i p16 = _mm_packs_epi32(lo, hi);
    const __m128i p8 = _mm_packs_epi16(p16, p16);
    const uint64_t packed = (uint64_t)_mm_cvtsi128_si64(p8);
    std::memcpy(out + 1, &packed, 8);
#else
    uint16_t b[8];
    for (int i = 0; i < 8; ++i) b[i] = dory2_mm::f32_to_bf16_rne(v[i]);
    bfp_enc8_rne(out, b);
    bfp_dec8(dec_out, out);
#endif
}

inline void bfp_pair8(uint8_t* hi, uint8_t* lo, const float* v, float* d) {
    float dh[8], rem[8], dl[8];
    bfp_enc8_fast(hi, dh, v);
    for (int i = 0; i < 8; ++i) rem[i] = v[i] - dh[i];
    bfp_enc8_fast(lo, dl, rem);
    for (int i = 0; i < 8; ++i) d[i] = dh[i] + dl[i];
}

/// Pack L_valid <= 8 tokens (each row stride `x_stride`, reading `3072` floats starting at `x_col_off`)
/// into one M=8 chunk buffer of Q4K_M8_CHUNK_BYTES (hi half + lo half, with 64 B hdr[0]=rounds).
inline void pack_x_mvm8_chunk(uint8_t* dst, const float* x, int L_valid, int x_stride, int x_col_off, int32_t rounds) {
    alignas(64) uint8_t local[Q4K_M8_CHUNK_BYTES];
    std::memset(local, 0, Q4K_M8_CHUNK_BYTES);
    uint8_t* xa = local;
    uint8_t* xb = local + Q4K_M8_XH_BYTES;
    std::memcpy(xa, &rounds, sizeof(int32_t));
    uint8_t* x_hi = xa + Q4K_HDR_BYTES;
    uint8_t* x_lo = xb + Q4K_HDR_BYTES;
    uint8_t* xs_hi = x_hi + Q4K_M8_XT;
    uint8_t* xs_lo = x_lo + Q4K_M8_XT;

    dory2_pool::parallel_for(L_valid, [&](int t) {
        const float* xt = x + (size_t)t * x_stride + x_col_off;
        for (int b = 0; b < (int)Q4K_K_BLOCKS; ++b) {
            float s[8], d[8];
            const int b_off = b * 256;
            for (int g = 0; g < 8; ++g) {
                float sum = 0.f;
                const int g_off = b_off + g * 32;
                for (int q = 0; q < 4; ++q) {
                    const int kt = (g_off + q * 8) >> 3;
                    const size_t off = (size_t)kt * 72 + (size_t)t * 9;
                    float xe8[8];
                    bfp_pair8(x_hi + off, x_lo + off, xt + g_off + q * 8, xe8);
                    sum += (xe8[0] + xe8[1] + xe8[2] + xe8[3]) + (xe8[4] + xe8[5] + xe8[6] + xe8[7]);
                }
                s[g] = sum;
            }
            const size_t soff = (size_t)b * 72 + (size_t)t * 9;
            bfp_pair8(xs_hi + soff, xs_lo + soff, s, d);
        }
    }, L_valid >= 3);
    std::memcpy(dst, local, Q4K_M8_CHUNK_BYTES);
}

/// Unpack M=8 output layout [r][col 8][core 4][rt 4][tok 8][ri 8] into row-major [L_valid, Dout].
inline void unpack_y_mvm8(const uint16_t* y_raw, float* y_out, int L_valid, int Dout, bool accumulate) {
    const int rounds = Dout / 1024;
    for (int r = 0; r < rounds; ++r) {
        for (int col = 0; col < 8; ++col) {
            for (int core = 0; core < 4; ++core) {
                const int row_base = r * 1024 + col * 128 + core * 32;
                const uint16_t* src_core = y_raw + (size_t)r * 8192 + col * 1024 + core * 256;
                for (int rt = 0; rt < 4; ++rt) {
                    const int row0 = row_base + rt * 8;
                    const uint16_t* src_rt = src_core + rt * 64;
                    for (int t = 0; t < L_valid; ++t) {
                        float* dst = y_out + (size_t)t * Dout + row0;
                        const uint16_t* s = src_rt + t * 8;
                        if (accumulate) {
                            for (int ri = 0; ri < 8; ++ri) dst[ri] += dory2_mm::bf16_to_f32_scalar(s[ri]);
                        } else {
                            for (int ri = 0; ri < 8; ++ri) dst[ri] = dory2_mm::bf16_to_f32_scalar(s[ri]);
                        }
                    }
                }
            }
        }
    }
}

// ---- Fast per-row symmetric INT8 linear (for conditioning adapters) --------
struct Int8Mat {
    std::vector<int8_t> q;
    std::vector<float> scale;
    int R = 0;
    int C = 0;
};

inline Int8Mat quantize_bf16_to_i8(const uint16_t* W, int R, int C) {
    Int8Mat m;
    m.R = R; m.C = C;
    m.q.resize((size_t)R * C);
    m.scale.resize((size_t)R);
    dory2_pool::load_parallel_for(R, [&](int r) {
        const uint16_t* row = W + (size_t)r * C;
        float amax = 0.f;
        for (int c = 0; c < C; ++c) {
            const float v = std::fabs(dory2_mm::bf16_to_f32_scalar(row[c]));
            if (v > amax) amax = v;
        }
        const float sc = amax > 0.f ? amax / 127.f : 0.f;
        const float inv = sc > 0.f ? 1.f / sc : 0.f;
        m.scale[r] = sc;
        int8_t* dst = m.q.data() + (size_t)r * C;
        for (int c = 0; c < C; ++c) {
            int qv = (int)std::lrintf(dory2_mm::bf16_to_f32_scalar(row[c]) * inv);
            dst[c] = (int8_t)std::clamp(qv, -127, 127);
        }
    });
    return m;
}

inline void linear_i8_avx512(const Int8Mat& m, const float* x, int L, float* y) {
    const int R = m.R, C = m.C;
    if (L == 1) {
        const int r4_end = (R / 4) * 4;
        const int n_grp = R / 4;
        dory2_pool::parallel_for(n_grp, [&](int g) {
            const int r = g * 4;
            const int8_t* w0 = m.q.data() + (size_t)(r + 0) * C;
            const int8_t* w1 = m.q.data() + (size_t)(r + 1) * C;
            const int8_t* w2 = m.q.data() + (size_t)(r + 2) * C;
            const int8_t* w3 = m.q.data() + (size_t)(r + 3) * C;
            int c = 0;
#if defined(__AVX512F__)
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            for (; c + 16 <= C; c += 16) {
                const __m512 xv = _mm512_loadu_ps(x + c);
                a0 = _mm512_fmadd_ps(xv, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w0 + c)))), a0);
                a1 = _mm512_fmadd_ps(xv, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w1 + c)))), a1);
                a2 = _mm512_fmadd_ps(xv, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w2 + c)))), a2);
                a3 = _mm512_fmadd_ps(xv, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w3 + c)))), a3);
            }
            float s0 = _mm512_reduce_add_ps(a0), s1 = _mm512_reduce_add_ps(a1);
            float s2 = _mm512_reduce_add_ps(a2), s3 = _mm512_reduce_add_ps(a3);
#else
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#endif
            for (; c < C; ++c) {
                const float xv = x[c];
                s0 += xv * w0[c]; s1 += xv * w1[c]; s2 += xv * w2[c]; s3 += xv * w3[c];
            }
            y[r + 0] = s0 * m.scale[r + 0];
            y[r + 1] = s1 * m.scale[r + 1];
            y[r + 2] = s2 * m.scale[r + 2];
            y[r + 3] = s3 * m.scale[r + 3];
        }, R * C >= 262144);
        for (int r = r4_end; r < R; ++r) {
            const int8_t* w = m.q.data() + (size_t)r * C;
            float s = 0.f;
            for (int c = 0; c < C; ++c) s += x[c] * (float)w[c];
            y[r] = s * m.scale[r];
        }
        return;
    }
    // Batched L > 1: l-outer (blocked by 4) / r-inner (blocked by 4) with 16 AVX-512 accumulators.
    // Keeps x0..x3 hot in L1 cache and writes contiguous y[(l+t)*R + r..r+3].
    const int n_l4 = L / 4;
    const int r4_end = (R / 4) * 4;
    const int l4_end = n_l4 * 4;
    const bool do_par = (int64_t)L * R * C >= 131072;
    dory2_pool::parallel_for(n_l4, [&](int lb) {
        const int l = lb * 4;
        const float* x0 = x + (size_t)(l + 0) * C;
        const float* x1 = x + (size_t)(l + 1) * C;
        const float* x2 = x + (size_t)(l + 2) * C;
        const float* x3 = x + (size_t)(l + 3) * C;
        float* y0 = y + (size_t)(l + 0) * R;
        float* y1 = y + (size_t)(l + 1) * R;
        float* y2 = y + (size_t)(l + 2) * R;
        float* y3 = y + (size_t)(l + 3) * R;
        for (int r = 0; r < r4_end; r += 4) {
            const int8_t* w0 = m.q.data() + (size_t)(r + 0) * C;
            const int8_t* w1 = m.q.data() + (size_t)(r + 1) * C;
            const int8_t* w2 = m.q.data() + (size_t)(r + 2) * C;
            const int8_t* w3 = m.q.data() + (size_t)(r + 3) * C;
            int c = 0;
#if defined(__AVX512F__)
            __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
            __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
            __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps(), a23 = _mm512_setzero_ps();
            __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps(), a33 = _mm512_setzero_ps();
            for (; c + 16 <= C; c += 16) {
                const __m512 xv0 = _mm512_loadu_ps(x0 + c);
                const __m512 xv1 = _mm512_loadu_ps(x1 + c);
                const __m512 xv2 = _mm512_loadu_ps(x2 + c);
                const __m512 xv3 = _mm512_loadu_ps(x3 + c);
                const __m512 wv0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w0 + c))));
                a00 = _mm512_fmadd_ps(xv0, wv0, a00); a10 = _mm512_fmadd_ps(xv1, wv0, a10);
                a20 = _mm512_fmadd_ps(xv2, wv0, a20); a30 = _mm512_fmadd_ps(xv3, wv0, a30);
                const __m512 wv1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w1 + c))));
                a01 = _mm512_fmadd_ps(xv0, wv1, a01); a11 = _mm512_fmadd_ps(xv1, wv1, a11);
                a21 = _mm512_fmadd_ps(xv2, wv1, a21); a31 = _mm512_fmadd_ps(xv3, wv1, a31);
                const __m512 wv2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w2 + c))));
                a02 = _mm512_fmadd_ps(xv0, wv2, a02); a12 = _mm512_fmadd_ps(xv1, wv2, a12);
                a22 = _mm512_fmadd_ps(xv2, wv2, a22); a32 = _mm512_fmadd_ps(xv3, wv2, a32);
                const __m512 wv3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w3 + c))));
                a03 = _mm512_fmadd_ps(xv0, wv3, a03); a13 = _mm512_fmadd_ps(xv1, wv3, a13);
                a23 = _mm512_fmadd_ps(xv2, wv3, a23); a33 = _mm512_fmadd_ps(xv3, wv3, a33);
            }
            float s00 = _mm512_reduce_add_ps(a00), s01 = _mm512_reduce_add_ps(a01), s02 = _mm512_reduce_add_ps(a02), s03 = _mm512_reduce_add_ps(a03);
            float s10 = _mm512_reduce_add_ps(a10), s11 = _mm512_reduce_add_ps(a11), s12 = _mm512_reduce_add_ps(a12), s13 = _mm512_reduce_add_ps(a13);
            float s20 = _mm512_reduce_add_ps(a20), s21 = _mm512_reduce_add_ps(a21), s22 = _mm512_reduce_add_ps(a22), s23 = _mm512_reduce_add_ps(a23);
            float s30 = _mm512_reduce_add_ps(a30), s31 = _mm512_reduce_add_ps(a31), s32 = _mm512_reduce_add_ps(a32), s33 = _mm512_reduce_add_ps(a33);
#else
            float s00 = 0.f, s01 = 0.f, s02 = 0.f, s03 = 0.f;
            float s10 = 0.f, s11 = 0.f, s12 = 0.f, s13 = 0.f;
            float s20 = 0.f, s21 = 0.f, s22 = 0.f, s23 = 0.f;
            float s30 = 0.f, s31 = 0.f, s32 = 0.f, s33 = 0.f;
#endif
            for (; c < C; ++c) {
                const float wv0 = (float)w0[c], wv1 = (float)w1[c], wv2 = (float)w2[c], wv3 = (float)w3[c];
                const float xv0 = x0[c], xv1 = x1[c], xv2 = x2[c], xv3 = x3[c];
                s00 += xv0 * wv0; s01 += xv0 * wv1; s02 += xv0 * wv2; s03 += xv0 * wv3;
                s10 += xv1 * wv0; s11 += xv1 * wv1; s12 += xv1 * wv2; s13 += xv1 * wv3;
                s20 += xv2 * wv0; s21 += xv2 * wv1; s22 += xv2 * wv2; s23 += xv2 * wv3;
                s30 += xv3 * wv0; s31 += xv3 * wv1; s32 += xv3 * wv2; s33 += xv3 * wv3;
            }
            const float sc0 = m.scale[r + 0], sc1 = m.scale[r + 1], sc2 = m.scale[r + 2], sc3 = m.scale[r + 3];
            y0[r + 0] = s00 * sc0; y0[r + 1] = s01 * sc1; y0[r + 2] = s02 * sc2; y0[r + 3] = s03 * sc3;
            y1[r + 0] = s10 * sc0; y1[r + 1] = s11 * sc1; y1[r + 2] = s12 * sc2; y1[r + 3] = s13 * sc3;
            y2[r + 0] = s20 * sc0; y2[r + 1] = s21 * sc1; y2[r + 2] = s22 * sc2; y2[r + 3] = s23 * sc3;
            y3[r + 0] = s30 * sc0; y3[r + 1] = s31 * sc1; y3[r + 2] = s32 * sc2; y3[r + 3] = s33 * sc3;
        }
        for (int r = r4_end; r < R; ++r) {
            const int8_t* w = m.q.data() + (size_t)r * C;
            const float sc = m.scale[r];
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
            for (int c = 0; c < C; ++c) {
                const float wv = (float)w[c];
                s0 += x0[c] * wv; s1 += x1[c] * wv; s2 += x2[c] * wv; s3 += x3[c] * wv;
            }
            y0[r] = s0 * sc; y1[r] = s1 * sc; y2[r] = s2 * sc; y3[r] = s3 * sc;
        }
    }, do_par);
    for (int l = l4_end; l < L; ++l) {
        const float* xl = x + (size_t)l * C;
        float* yl = y + (size_t)l * R;
        const int n_grp = R / 4;
        dory2_pool::parallel_for(n_grp, [&](int g) {
            const int r = g * 4;
            const int8_t* w0 = m.q.data() + (size_t)(r + 0) * C;
            const int8_t* w1 = m.q.data() + (size_t)(r + 1) * C;
            const int8_t* w2 = m.q.data() + (size_t)(r + 2) * C;
            const int8_t* w3 = m.q.data() + (size_t)(r + 3) * C;
            int c = 0;
#if defined(__AVX512F__)
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            for (; c + 16 <= C; c += 16) {
                const __m512 xv = _mm512_loadu_ps(xl + c);
                a0 = _mm512_fmadd_ps(xv, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w0 + c)))), a0);
                a1 = _mm512_fmadd_ps(xv, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w1 + c)))), a1);
                a2 = _mm512_fmadd_ps(xv, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w2 + c)))), a2);
                a3 = _mm512_fmadd_ps(xv, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w3 + c)))), a3);
            }
            float s0 = _mm512_reduce_add_ps(a0), s1 = _mm512_reduce_add_ps(a1);
            float s2 = _mm512_reduce_add_ps(a2), s3 = _mm512_reduce_add_ps(a3);
#else
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#endif
            for (; c < C; ++c) {
                const float xv = xl[c];
                s0 += xv * w0[c]; s1 += xv * w1[c]; s2 += xv * w2[c]; s3 += xv * w3[c];
            }
            yl[r + 0] = s0 * m.scale[r + 0];
            yl[r + 1] = s1 * m.scale[r + 1];
            yl[r + 2] = s2 * m.scale[r + 2];
            yl[r + 3] = s3 * m.scale[r + 3];
        }, R * C >= 262144);
        for (int r = r4_end; r < R; ++r) {
            const int8_t* w = m.q.data() + (size_t)r * C;
            float s = 0.f;
            for (int c = 0; c < C; ++c) s += xl[c] * (float)w[c];
            yl[r] = s * m.scale[r];
        }
    }
}

// ---- Wide Q4_K prefill GEMM sequence (dequant_mm_bfp16_rtm2_glu_512x512x512) ----
// Zero-copy on the exact same 4736 B Q4_K blocks in [kc][slab][k=0..11][i=0..1] order.
// Arguments: y=0, x=1, w=2.
static constexpr uint32_t PF_Q4K_CT_RTP_EVEN  = 54784;
static constexpr uint32_t PF_Q4K_ACT_RTP_EVEN = 54848;
static constexpr uint32_t PF_Q4K_CT_RTP_ODD   = 61696;
static constexpr uint32_t PF_Q4K_ACT_RTP_ODD  = 61760;

struct rtm_geometry {
    uint32_t blocks;   // 4 * m row blocks (always 1 for rows <= 512)
    uint32_t m;        // rows per core row, multiple of 16 (16..128)
    uint32_t covered;  // blocks * 4 * m
};

inline rtm_geometry rtm_pick_geometry(uint32_t rows) {
    assert(rows > 0);
    rtm_geometry g;
    g.blocks = (rows + 511u) / 512u;
    g.m = 16u * ((rows + g.blocks * 64u - 1u) / (g.blocks * 64u));
    g.covered = g.blocks * 4u * g.m;
    if (g.blocks * 512u - g.covered < 128u) {
        g.m = 128u;
        g.covered = g.blocks * 512u;
    }
    return g;
}

inline void pf_q4k_rtm_rearm(npu_sequence* seq, uint32_t m) {
    static constexpr uint32_t MT_BD_BASE = 0xA0000, MT_BD_STRIDE = 0x20, MT_LOCK_BASE = 0xC0000, MT_LOCK_STRIDE = 0x10;
    struct rtm_channel { uint32_t ctrl; uint32_t start_bd; };
    static constexpr rtm_channel MT_X_CH[] = {{0xA0600, 0}, {0xA0630, 2}};
    static constexpr rtm_channel MT_Y_CH[] = {{0xA0608, 24}, {0xA0610, 6}, {0xA0618, 26}, {0xA0620, 8}, {0xA0638, 28}};
    static constexpr uint32_t MT_X_S2MM[] = {0, 1};
    static constexpr uint32_t MT_X_MM2S[] = {2, 3, 4, 5};
    static constexpr uint32_t MT_Y_S2MM[] = {6, 7, 8, 9, 24, 25, 26, 27};
    static constexpr uint32_t MT_Y_MM2S[] = {28, 29};
    static constexpr uint32_t MT_X_LOCKS[] = {0, 1, 2, 3, 4};
    static constexpr uint32_t MT_Y_LOCKS[] = {5, 6, 7, 8};
    static constexpr uint32_t MT_LOCK_INIT[] = {2, 0, 0, 0, 0};
    static constexpr uint32_t MT_Y_LOCK_INIT[] = {4, 4, 0, 0};
    auto bd_word = [](uint32_t bd, uint32_t word) { return MT_BD_BASE + MT_BD_STRIDE * bd + 4u * word; };
    for (uint32_t col = 0; col < 8; ++col) {
        npu_tiles mt = get_tile(1, col);
        const bool has_x = (col % 2u) == 0u;
        if (has_x) for (const auto& c : MT_X_CH) seq->rtp_write(mt, c.ctrl, 2);
        for (const auto& c : MT_Y_CH) seq->rtp_write(mt, c.ctrl, 2);
        if (has_x) for (uint32_t i = 0; i < 5; ++i) {
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_X_LOCKS[i], 63);
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_X_LOCKS[i], MT_LOCK_INIT[i]);
        }
        for (uint32_t i = 0; i < 4; ++i) {
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_Y_LOCKS[i], 63);
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_Y_LOCKS[i], MT_Y_LOCK_INIT[i]);
        }
        if (has_x) {
            for (uint32_t bd : MT_X_S2MM) seq->rtp_write(mt, bd_word(bd, 0), m * 256u);
            for (uint32_t bd : MT_X_MM2S) seq->rtp_write(mt, bd_word(bd, 0), m * 128u);
        }
        for (uint32_t bd : MT_Y_S2MM) seq->rtp_write(mt, bd_word(bd, 0), m * 32u);
        for (uint32_t bd : MT_Y_MM2S) {
            seq->rtp_write(mt, bd_word(bd, 0), m * 128u);
            seq->rtp_write(mt, bd_word(bd, 4), (m << 17) | 0x1Fu);
        }
        if (has_x) for (const auto& c : MT_X_CH) {
            seq->rtp_write(mt, c.ctrl, 0);
            seq->rtp_write(mt, c.ctrl + 4u, c.start_bd);
        }
        for (const auto& c : MT_Y_CH) {
            seq->rtp_write(mt, c.ctrl, 0);
            seq->rtp_write(mt, c.ctrl + 4u, c.start_bd);
        }
    }
}

inline void pf_q4k_set_core_rows(npu_sequence* seq, uint32_t m) {
    for (int row = 2; row < 6; ++row) {
        const uint32_t ctp = (row % 2 == 0) ? PF_Q4K_CT_RTP_EVEN : PF_Q4K_CT_RTP_ODD;
        for (uint32_t col = 0; col < 8; ++col) seq->rtp_write(get_tile(row, col), ctp + 4u, m / 16u);
    }
}

/// Generate a wide Q4_K prefill GEMM sequence for `covered` rows (multiple of 64, <= 512),
/// Din = 3072 * k_chunks (k_chunks in {1, 4}), Dout multiple of 512.
/// For k_chunks > 1, outputs each chunk's [covered, Dout] slice consecutively in y_bo
/// so the host sums them in fp32 (preserving full accuracy on sparse relu^2 MLP down_proj).
inline void gen_dory2_prefill_q4k_seq(npu_sequence* seq, uint32_t m, uint32_t blocks,
                                      uint32_t Din, uint32_t Dout, size_t weight_offset) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    static constexpr uint32_t desired_k = 512;
    static constexpr uint32_t desired_n = 64;
    static constexpr uint32_t columns = 8;
    static constexpr uint32_t pass_cols = desired_n * columns;  // 512
    static constexpr uint32_t half_cols = pass_cols / 2;        // 256
    assert(Din % Q4K_DIN == 0);
    assert(Dout % pass_cols == 0);
    const uint32_t k_chunks = Din / Q4K_DIN;
    const uint32_t K_div_k = Q4K_DIN / desired_k;  // 6
    const uint32_t N_div_n = Dout / pass_cols;
    const uint32_t covered = blocks * 4u * m;
    const size_t w_per_col_pass = (size_t)(desired_n / 32u) * (size_t)(Q4K_DIN / 256u) * Q4K_BLOCK_BYTES;
    const size_t w_per_round = columns * w_per_col_pass;
    const size_t w_chunk_bytes = q4k_bytes((int)Dout, (int)Q4K_DIN);

    seq->clear_cmds();
    for (int row = 2; row < 6; ++row) {
        const bool even = (row % 2) == 0;
        const uint32_t ctp = even ? PF_Q4K_CT_RTP_EVEN : PF_Q4K_CT_RTP_ODD;
        const uint32_t atp = even ? PF_Q4K_ACT_RTP_EVEN : PF_Q4K_ACT_RTP_ODD;
        for (uint32_t col = 0; col < columns; ++col) {
            npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, ctp, K_div_k);
            seq->rtp_write(tile, atp, 0);
        }
    }
    pf_q4k_set_core_rows(seq, m);
    if (m != 128u) pf_q4k_rtm_rearm(seq, m);

    int round = 0;
    for (uint32_t kc = 0; kc < k_chunks; ++kc) {
        const size_t w_kc = weight_offset + (size_t)kc * w_chunk_bytes;
        const uint32_t y_kc_off = kc * covered * Dout;
        for (uint32_t i = 0; i < blocks; ++i) {
            for (uint32_t j = 0; j < N_div_n; ++j) {
                const int is_pong = round % 2;
                const int bd_offset = is_pong * 8;
                const uint32_t y_offset = y_kc_off + i * m * 4u * Dout + j * pass_cols;
                const uint32_t x_offset = i * m * 4u * Din + kc * Q4K_DIN;
                const size_t w_offset = w_kc + (size_t)j * w_per_round;

                const npu_bd_id y_bd_0 = npu_bd_id(0 + bd_offset);
                const npu_bd_id y_bd_1 = npu_bd_id(3 + bd_offset);
                const npu_bd_id x_bd   = npu_bd_id(1 + bd_offset);
                const npu_bd_id w_bd_0 = npu_bd_id(2 + bd_offset);
                const npu_bd_id w_bd_1 = npu_bd_id(4 + bd_offset);
                for (uint32_t col = 0; col < 4; ++col) {
                    seq->npu_dma_memcpy_nd(
                        sizeof(char), 2, MM2S, IT[col], w_bd_0, it_channel_1,
                        {0, 0, 0, (uint32_t)(w_offset + (size_t)col * w_per_col_pass)},
                        {1, 1, 1, (uint32_t)w_per_col_pass},
                        {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
                    seq->npu_dma_memcpy_nd(
                        sizeof(char), 2, MM2S, IT[col + 4], w_bd_1, it_channel_1,
                        {0, 0, 0, (uint32_t)(w_offset + (size_t)(col + 4u) * w_per_col_pass)},
                        {1, 1, 1, (uint32_t)w_per_col_pass},
                        {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
                    seq->npu_dma_memcpy_nd(
                        2, 0, S2MM, IT[col], y_bd_0, it_channel_0,
                        {0, 0, 0, y_offset + col * m * Dout},
                        {1, 1, m, half_cols}, {0, 0, Dout, 1}, -1, 0, true);
                    seq->npu_dma_memcpy_nd(
                        2, 0, S2MM, IT[col + 4], y_bd_1, it_channel_0,
                        {0, 0, 0, y_offset + col * m * Dout + half_cols},
                        {1, 1, m, half_cols}, {0, 0, Dout, 1}, -1, 0, true);
                    seq->npu_dma_memcpy_nd(
                        2, 1, MM2S, IT[2 * col], x_bd, it_channel_0,
                        {0, 0, 0, x_offset + col * m * Din},
                        {1, K_div_k, m, desired_k}, {0, desired_k, Din, 1}, -1, 0, false);
                }
                if (round > 0) {
                    for (int r = 0; r < 4; ++r) {
                        seq->npu_dma_wait(IT[r], S2MM, it_channel_0);
                        seq->npu_dma_wait(IT[r + 4], S2MM, it_channel_0);
                    }
                }
                ++round;
            }
        }
    }
    for (int r = 0; r < 4; ++r) {
        seq->npu_dma_wait(IT[r], S2MM, it_channel_0);
        seq->npu_dma_wait(IT[r + 4], S2MM, it_channel_0);
    }
    if (m != 128u) {
        pf_q4k_rtm_rearm(seq, 128u);
        pf_q4k_set_core_rows(seq, 128u);
    }
    seq->cmds2seq();
}

// ---- Dory 2.0 Gated DeltaProduct (dory2_gdp.xclbin) helpers ----
// 32 cores (8 cols = HK=8, 4 rows x 3 value heads = HV=96), SK=64, SV=32, M_HH=3.
// Argument order: out=0, in=1. Zero RTP, zero packet switching.
static constexpr uint32_t GDP_IN_BLK_BYTES   = 1536u;
static constexpr uint32_t GDP_OUT_BLK_BYTES  = 384u;
static constexpr uint32_t GDP_IN_PAIR_BF16   = GDP_IN_BLK_BYTES;    // 2 * 1536 B / 2
static constexpr uint32_t GDP_OUT_PAIR_BF16  = GDP_OUT_BLK_BYTES;   // 2 * 384 B / 2
static constexpr uint32_t GDP_STATE_IN_BLKS  = 16u;                 // 16 * 1536 = 24576 B
static constexpr uint32_t GDP_STATE_OUT_BLKS = 64u;                 // 64 * 384  = 24576 B
static constexpr uint32_t GDP_MAX_CHUNK_L    = 128u;

inline size_t gdp_in_stream_bytes(uint32_t num_states, uint32_t L) {
    return (size_t)(1u + num_states * (GDP_STATE_IN_BLKS + 2u * L)) * (2u * GDP_IN_BLK_BYTES);
}
inline size_t gdp_out_stream_bytes(uint32_t num_states, uint32_t L) {
    return (size_t)(num_states * (L + GDP_STATE_OUT_BLKS)) * (2u * GDP_OUT_BLK_BYTES);
}

inline void gen_dory2_gdp_seq(npu_sequence* seq, uint32_t num_states, uint32_t L) {
    static constexpr int out_arg_id = 0;
    static constexpr int in_arg_id  = 1;
    static constexpr int NO_PKT = -1;
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

    const uint32_t in_blks  = 1u + num_states * (GDP_STATE_IN_BLKS + 2u * L);
    const uint32_t out_blks = num_states * (L + GDP_STATE_OUT_BLKS);
    const uint32_t in_stream_bf16  = in_blks * GDP_IN_PAIR_BF16;
    const uint32_t out_stream_bf16 = out_blks * GDP_OUT_PAIR_BF16;

    seq->clear_cmds();
    for (uint32_t col = 0; col < 8u; ++col) {
        for (uint32_t ch = 0; ch < 2u; ++ch) {
            const uint32_t sid = col * 2u + ch;
            const auto chan = (ch == 0u) ? it_channel_0 : it_channel_1;
            const npu_bd_id in_bd  = (ch == 0u) ? npu_bd_id(bd_0) : npu_bd_id(bd_1);
            const npu_bd_id out_bd = (ch == 0u) ? npu_bd_id(bd_2) : npu_bd_id(bd_3);
            seq->npu_dma_memcpy_nd(
                sizeof(bf16), in_arg_id, MM2S, IT[col], in_bd, chan,
                {0, 0, 0, sid * in_stream_bf16},
                {1, 1, 1, in_stream_bf16},
                {0, 0, 0, 1},
                NO_PKT, 0, false, aggressive_cache);
            seq->npu_dma_memcpy_nd(
                sizeof(bf16), out_arg_id, S2MM, IT[col], out_bd, chan,
                {0, 0, 0, sid * out_stream_bf16},
                {1, 1, 1, out_stream_bf16},
                {0, 0, 0, 1},
                NO_PKT, 0, true, aggressive_cache);
        }
    }
    for (uint32_t col = 0; col < 8u; ++col) {
        seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
        seq->npu_dma_wait(IT[col], S2MM, it_channel_1);
    }
    seq->cmds2seq();
}

// Transpose host S_h[SV=32][SK=64] (row-major) <-> core S_u[SK=64][SV=32] (col-major).
inline void gdp_transpose_to_core(const float* src_sv_sk, float* dst_sk_sv) {
    for (int col = 0; col < 64; ++col) {
        float* d = dst_sk_sv + col * 32;
        for (int j = 0; j < 32; ++j) d[j] = src_sv_sk[j * 64 + col];
    }
}
inline void gdp_transpose_from_core(const float* src_sk_sv, float* dst_sv_sk) {
    for (int j = 0; j < 32; ++j) {
        float* d = dst_sv_sk + j * 64;
        for (int col = 0; col < 64; ++col) d[col] = src_sk_sv[col * 32 + j];
    }
}

// Pack input for dory2_gdp.xclbin:
//   states[0..num_states-1] point to host S arrays ([96*32*64] float).
//   For num_states > 1, L must be 1 and qn/kn/conv/gv/beta hold state `st` at row `st`.
//   For num_states == 1, qn/kn/conv/gv/beta hold token `t` at row `t` (0..L-1).
inline void pack_gdp_input(
    uint8_t* dst_bo,
    const float* const* state_S_ptrs,
    int num_states,
    int L,
    const float* qn,    // [rows * 512]
    const float* kn,    // [rows * 3 * 512]
    const float* conv,  // [rows * 11264]
    const float* gv,    // [rows * 96]
    const float* beta,  // [rows * 3 * 96]
    bool do_par
) {
    static constexpr int HV = 96, SV = 32, HK = 8, SK = 64, M_HH = 3;
    static constexpr int KD = HK * SK, VD = HV * SV, CD = M_HH * VD + (M_HH + 1) * KD;
    const size_t stream_bytes = gdp_in_stream_bytes((uint32_t)num_states, (uint32_t)L);

    dory2_pool::parallel_for(16, [&](int sid) {
        const int col = sid >> 1;   // key head 0..7
        const int ch  = sid & 1;
        uint8_t* st_base = dst_bo + (size_t)sid * stream_bytes;

        // Block 0: header in both even (+0) and odd (+1536) halves
        for (int half = 0; half < 2; ++half) {
            uint32_t* hdr = reinterpret_cast<uint32_t*>(st_base + (size_t)half * GDP_IN_BLK_BYTES);
            hdr[0] = (uint32_t)num_states;
            hdr[1] = (uint32_t)L;
        }
        uint8_t* cur = st_base + 2u * GDP_IN_BLK_BYTES;

        // Temp buffer for 1 core's 3-head state [3][64][32] = 24576 B (on stack: avoid heap alloc!)
        float s_core[3 * SK * SV];

        for (int sidx = 0; sidx < num_states; ++sidx) {
            const float* S_host = state_S_ptrs[sidx];
            // 16 state blocks interleaved even/odd
            for (int half = 0; half < 2; ++half) {
                const int r = ch * 2 + half;
                const int h0 = col * 12 + r * 3;
                for (int u = 0; u < 3; ++u) {
                    gdp_transpose_to_core(S_host + (size_t)(h0 + u) * SV * SK, s_core + u * SK * SV);
                }
                for (int b = 0; b < (int)GDP_STATE_IN_BLKS; ++b) {
                    std::memcpy(cur + ((size_t)b * 2u + (size_t)half) * GDP_IN_BLK_BYTES,
                                s_core + (size_t)b * (GDP_IN_BLK_BYTES / sizeof(float)),
                                GDP_IN_BLK_BYTES);
                }
            }
            cur += (size_t)GDP_STATE_IN_BLKS * 2u * GDP_IN_BLK_BYTES;

            // L tokens x 2 input blocks (pure FP32), interleaved even/odd
            for (int t = 0; t < L; ++t) {
                const int row = (num_states == 1) ? t : sidx;
                const float* qrow = qn + (size_t)row * KD + col * SK;
                const float* krow = kn + (size_t)row * M_HH * KD;
                const float* vrow = conv + (size_t)row * CD;
                const float* gvrow = gv + (size_t)row * HV;
                const float* brow = beta + (size_t)row * M_HH * HV;
                // Block A: q[64], k[3][64], dec[3], beta[3][3]
                for (int half = 0; half < 2; ++half) {
                    const int r = ch * 2 + half;
                    const int h0 = col * 12 + r * 3;
                    uint8_t* blk_a = cur + (size_t)half * GDP_IN_BLK_BYTES;
                    float* qp = reinterpret_cast<float*>(blk_a + 0);
                    float* kp = reinterpret_cast<float*>(blk_a + 256);
                    float* dp = reinterpret_cast<float*>(blk_a + 1024);
                    float* bp = reinterpret_cast<float*>(blk_a + 1036);
                    std::memcpy(qp, qrow, (size_t)SK * sizeof(float));
                    for (int s = 0; s < M_HH; ++s) {
                        std::memcpy(kp + s * SK, krow + s * KD + col * SK, (size_t)SK * sizeof(float));
                    }
                    for (int u = 0; u < 3; ++u) {
                        const int h = h0 + u;
                        dp[u] = std::exp(gvrow[h]);
                        for (int s = 0; s < M_HH; ++s) {
                            bp[u * M_HH + s] = brow[s * HV + h];
                        }
                    }
                }
                cur += 2u * GDP_IN_BLK_BYTES;
                // Block B: v[3][3][32]
                for (int half = 0; half < 2; ++half) {
                    const int r = ch * 2 + half;
                    const int h0 = col * 12 + r * 3;
                    uint8_t* blk_b = cur + (size_t)half * GDP_IN_BLK_BYTES;
                    float* vp = reinterpret_cast<float*>(blk_b + 0);
                    for (int u = 0; u < 3; ++u) {
                        const int h = h0 + u;
                        for (int s = 0; s < M_HH; ++s) {
                            std::memcpy(vp + (u * M_HH + s) * SV, vrow + s * VD + h * SV, (size_t)SV * sizeof(float));
                        }
                    }
                }
                cur += 2u * GDP_IN_BLK_BYTES;
            }
        }
    }, do_par);
}

inline void unpack_gdp_output(
    const uint8_t* src_bo,
    float* const* state_S_ptrs,
    int num_states,
    int L,
    float* out,  // [rows * 3072]
    bool do_par
) {
    static constexpr int HV = 96, SV = 32, SK = 64, VD = HV * SV;
    const size_t stream_bytes = gdp_out_stream_bytes((uint32_t)num_states, (uint32_t)L);

    dory2_pool::parallel_for(16, [&](int sid) {
        const int col = sid >> 1;
        const int ch  = sid & 1;
        const uint8_t* cur = src_bo + (size_t)sid * stream_bytes;
        float s_core[3 * SK * SV];

        for (int sidx = 0; sidx < num_states; ++sidx) {
            for (int t = 0; t < L; ++t) {
                const int row = (num_states == 1) ? t : sidx;
                for (int half = 0; half < 2; ++half) {
                    const int r = ch * 2 + half;
                    const int h0 = col * 12 + r * 3;
                    const float* op = reinterpret_cast<const float*>(cur + (size_t)half * GDP_OUT_BLK_BYTES);
                    std::memcpy(out + (size_t)row * VD + h0 * SV, op, 3 * SV * sizeof(float));
                }
                cur += 2u * GDP_OUT_BLK_BYTES;
            }
            float* S_host = state_S_ptrs[sidx];
            for (int half = 0; half < 2; ++half) {
                const int r = ch * 2 + half;
                const int h0 = col * 12 + r * 3;
                for (int b = 0; b < (int)GDP_STATE_OUT_BLKS; ++b) {
                    std::memcpy(s_core + (size_t)b * (GDP_OUT_BLK_BYTES / sizeof(float)),
                                cur + ((size_t)b * 2u + (size_t)half) * GDP_OUT_BLK_BYTES,
                                GDP_OUT_BLK_BYTES);
                }
                for (int u = 0; u < 3; ++u) {
                    gdp_transpose_from_core(s_core + u * SK * SV, S_host + (size_t)(h0 + u) * SV * SK);
                }
            }
            cur += (size_t)GDP_STATE_OUT_BLKS * 2u * GDP_OUT_BLK_BYTES;
        }
    }, do_par);
}

// ---- Dory 2.0 NPU FlashAttention Prefill (dory2_attn_pf.xclbin) ----
// Exact geometry: DH=128, GQA 1:3 (24Q / 8KV), causal NoPE, L_begin/L_end multiple of 128.
// Argument order: o=0, q=1, kv=2.  kv slabs: [k_03][k_47][v_03][v_47], each [MAX_L_KV][512] bf16.
inline void gen_dory2_attn_pf_seq(npu_sequence* seq, uint32_t L_begin, uint32_t L_end, uint32_t MAX_L_KV) {
    static constexpr uint32_t l_begin_addr = 15360u;
    static constexpr uint32_t l_end_addr   = 25088u;
    static constexpr uint32_t window_addr  = 36992u;
    static constexpr uint32_t lc = 16u;
    static constexpr uint32_t DH = 128u;
    static constexpr uint32_t HEADS = 24u;
    static constexpr uint32_t KV_HALF_HEADS = 4u;
    static constexpr uint32_t DATA_PER_ROUND = lc * 8u;  // 128
    static constexpr npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};

    assert(L_begin % DATA_PER_ROUND == 0u);
    assert(L_end % DATA_PER_ROUND == 0u);
    assert(L_end > L_begin);
    const uint32_t kv_half_size = MAX_L_KV * (2u * KV_HALF_HEADS * DH);  // MAX_L_KV * 1024 bf16
    const uint32_t slab_stride  = MAX_L_KV * (KV_HALF_HEADS * DH);       // MAX_L_KV * 512 bf16
    const uint32_t window_size  = L_end;
    const uint32_t down_rounds  = (L_end - L_begin) / DATA_PER_ROUND;

    seq->clear_cmds();
    for (int row = 2; row < 6; ++row) {
        for (int col = 0; col < 8; ++col) {
            const npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, l_begin_addr, L_begin);
            seq->rtp_write(tile, l_end_addr, L_end);
            seq->rtp_write(tile, window_addr, window_size);
        }
    }
    for (uint32_t head = 0; head < HEADS / 4u; ++head) {
        for (uint32_t round = 0; round < down_rounds; ++round) {
            const uint32_t Lq_current = L_begin + round * DATA_PER_ROUND;
            const uint32_t kv_begin   = 0u;
            const uint32_t kv_length  = Lq_current + DATA_PER_ROUND;
            const int bd_offset = (int)((round % 2u) * 8u);

            // CUs 0, 1, 2 -> Q heads head*3 + cu, shared KV head = head
            for (uint32_t cu = 0; cu < 3u; ++cu) {
                const uint32_t head_offset = head * 3u + cu;
                for (uint32_t col = 0; col < 2u; ++col) {
                    const uint32_t y_off = head_offset * DH + round * DATA_PER_ROUND * DH * HEADS + col * lc * 4u * DH * HEADS;
                    seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[cu][col], (npu_bd_id)(bd_offset + 0), it_channel_0,
                        {0, 0, 0, y_off}, {1, 1, 4u * lc, DH}, {0, 0, DH * HEADS, 1}, -1, 0, true);
                }
                const uint32_t q_off = head_offset * DH + round * DATA_PER_ROUND * DH * HEADS;
                seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[cu][0], (npu_bd_id)(bd_offset + 1), it_channel_0,
                    {0, 0, 0, q_off}, {1, 1, lc * 4u, DH}, {0, 0, DH * HEADS, 1}, -1, 0, false);
                seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[cu][0], (npu_bd_id)(bd_offset + 2), it_channel_1,
                    {0, 0, 0, q_off + lc * 4u * DH * HEADS}, {1, 1, lc * 4u, DH}, {0, 0, DH * HEADS, 1}, -1, 0, false);
            }
            const uint32_t kv_chunk_0 = head / KV_HALF_HEADS;
            const uint32_t kv_head_0  = head % KV_HALF_HEADS;
            const uint32_t k_off_0 = kv_chunk_0 * slab_stride + kv_head_0 * DH + kv_begin * DH * KV_HALF_HEADS;
            const uint32_t v_off_0 = k_off_0 + kv_half_size;
            seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[0][1], (npu_bd_id)(bd_offset + 3), it_channel_0,
                {0, 0, 0, k_off_0}, {1, kv_length / 128u, 128u, DH}, {0, 128u * DH * KV_HALF_HEADS, DH * KV_HALF_HEADS, 1}, -1, 0, false);
            seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[0][1], (npu_bd_id)(bd_offset + 4), it_channel_1,
                {0, 0, 0, v_off_0}, {1, kv_length / 128u, 128u, DH}, {0, 128u * DH * KV_HALF_HEADS, DH * KV_HALF_HEADS, 1}, -1, 0, false);

            // CU 3 -> Q head head + 18, KV head 6 (head=0..2) or 7 (head=3..5) in chunk 1
            const uint32_t head_offset_3 = head + 18u;
            for (uint32_t col = 0; col < 2u; ++col) {
                const uint32_t y_off = head_offset_3 * DH + round * DATA_PER_ROUND * DH * HEADS + col * lc * 4u * DH * HEADS;
                seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[3][col], (npu_bd_id)(bd_offset + 0), it_channel_0,
                    {0, 0, 0, y_off}, {1, 1, 4u * lc, DH}, {0, 0, DH * HEADS, 1}, -1, 0, true);
            }
            const uint32_t q_off_3 = head_offset_3 * DH + round * DATA_PER_ROUND * DH * HEADS;
            seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[3][0], (npu_bd_id)(bd_offset + 1), it_channel_0,
                {0, 0, 0, q_off_3}, {1, 1, lc * 4u, DH}, {0, 0, DH * HEADS, 1}, -1, 0, false);
            seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[3][0], (npu_bd_id)(bd_offset + 2), it_channel_1,
                {0, 0, 0, q_off_3 + lc * 4u * DH * HEADS}, {1, 1, lc * 4u, DH}, {0, 0, DH * HEADS, 1}, -1, 0, false);
            const uint32_t kv_head_3 = (head / 3u + 6u) % KV_HALF_HEADS;
            const uint32_t k_off_3 = slab_stride + kv_head_3 * DH + kv_begin * DH * KV_HALF_HEADS;
            const uint32_t v_off_3 = k_off_3 + kv_half_size;
            seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[3][1], (npu_bd_id)(bd_offset + 3), it_channel_0,
                {0, 0, 0, k_off_3}, {1, kv_length / 128u, 128u, DH}, {0, 128u * DH * KV_HALF_HEADS, DH * KV_HALF_HEADS, 1}, -1, 0, false);
            seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[3][1], (npu_bd_id)(bd_offset + 4), it_channel_1,
                {0, 0, 0, v_off_3}, {1, kv_length / 128u, 128u, DH}, {0, 128u * DH * KV_HALF_HEADS, DH * KV_HALF_HEADS, 1}, -1, 0, false);

            if (round > 0u) {
                for (int cu = 0; cu < 4; ++cu)
                    for (int col = 0; col < 2; ++col)
                        seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
            }
        }
        for (int cu = 0; cu < 4; ++cu)
            for (int col = 0; col < 2; ++col)
                seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

}  // namespace dory2_q4k
