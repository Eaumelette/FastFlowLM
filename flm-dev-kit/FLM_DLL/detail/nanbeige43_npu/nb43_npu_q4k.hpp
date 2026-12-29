// Copyright (c) 2026 nanbeige43-flm contributors.
// Zero-copy Q4_K M=1 / M=8 / Prefill / FlashAttention sequence builders + AVX-512 helpers for Nanbeige4.3-3B.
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
#include "nb43_model_def.hpp"
#include "nb43_thread_pool.hpp"

namespace nb43_q4k {

static constexpr uint32_t Q4K_BLOCK_BYTES = nb43::Q4K_BLOCK_BYTES; // 4736
static constexpr uint32_t Q4K_BLOCK_BF16  = nb43::Q4K_BLOCK_BF16;  // 2368
static constexpr uint32_t Q4K_DIN         = nb43::Q4K_DIN;         // 3072
static constexpr uint32_t Q4K_K_BLOCKS    = nb43::Q4K_K_BLOCKS;    // 12
static constexpr uint32_t Q4K_HDR_BYTES   = nb43::Q4K_HDR_BYTES;   // 64
static constexpr uint32_t Q4K_HDR_BF16    = nb43::Q4K_HDR_BF16;    // 32
static constexpr uint32_t Q4K_M1_X_BF16   = nb43::Q4K_M1_X_BF16;   // 3104

// M=8 batched kernel (LMH_D=3072, LMH_XSPLIT=1)
static constexpr uint32_t Q4K_M8_XT          = (Q4K_DIN / 8) * 72;   // 27648 B
static constexpr uint32_t Q4K_M8_XST         = Q4K_K_BLOCKS * 72;    // 864 B
static constexpr uint32_t Q4K_M8_XH_BYTES    = ((Q4K_HDR_BYTES + Q4K_M8_XT + Q4K_M8_XST + 63) / 64) * 64; // 28608 B
static constexpr uint32_t Q4K_M8_XH_BF16     = Q4K_M8_XH_BYTES / 2;  // 14304 bf16
static constexpr uint32_t Q4K_M8_CHUNK_BYTES = 2 * Q4K_M8_XH_BYTES;  // 57216 B

// Prefill wide Q4_K kernel RTP addresses (dory2_prefill_q4k.xclbin / nb43_prefill_q4k.xclbin)
static constexpr uint32_t PF_Q4K_CT_RTP_EVEN  = 54784u;
static constexpr uint32_t PF_Q4K_ACT_RTP_EVEN = 54848u;
static constexpr uint32_t PF_Q4K_CT_RTP_ODD   = 61696u;
static constexpr uint32_t PF_Q4K_ACT_RTP_ODD  = 61760u;

inline float bf16_to_f32_scalar(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    const uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + rounding) >> 16);
}

inline void f32_to_bf16_fast(const float* src, uint16_t* dst, int n) {
    int i = 0;
#if defined(__AVX512F__)
    const __m512i v_one = _mm512_set1_epi32(1);
    const __m512i v_7fff = _mm512_set1_epi32(0x7FFFu);
    for (; i + 16 <= n; i += 16) {
        __m512i u = _mm512_loadu_si512(src + i);
        __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), v_one);
        u = _mm512_add_epi32(u, _mm512_add_epi32(v_7fff, lsb));
        __m512i shifted = _mm512_srli_epi32(u, 16);
        _mm256_storeu_si256((__m256i*)(dst + i), _mm512_cvtepi32_epi16(shifted));
    }
#endif
    for (; i < n; ++i) dst[i] = f32_to_bf16_rne(src[i]);
}

inline void bf16_to_f32_fast(const uint16_t* src, float* dst, int n) {
    int i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= n; i += 16) {
        __m256i b = _mm256_loadu_si256((const __m256i*)(src + i));
        __m512i u = _mm512_slli_epi32(_mm512_cvtepu16_epi32(b), 16);
        _mm512_storeu_ps(dst + i, _mm512_castsi512_ps(u));
    }
#endif
    for (; i < n; ++i) dst[i] = bf16_to_f32_scalar(src[i]);
}

inline void bfp_enc8_fast(uint8_t* out, float* dec_out, const float* v) {
#if defined(__AVX512F__) || defined(__AVX2__)
    const __m256 vf = _mm256_loadu_ps(v);
    const __m256 vabs = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), vf);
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
    const int exp_inv = 260 - mx;
    const int exp_sc  = mx - 6;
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
    const __m128i lo = _mm256_castsi256_si128(qi);
    const __m128i hi = _mm256_extracti128_si256(qi, 1);
    const __m128i p16 = _mm_packs_epi32(lo, hi);
    const __m128i p8 = _mm_packs_epi16(p16, p16);
    const uint64_t packed = (uint64_t)_mm_cvtsi128_si64(p8);
    std::memcpy(out + 1, &packed, 8);
#else
    float amax = 0.f;
    for (int i = 0; i < 8; ++i) amax = std::max(amax, std::fabs(v[i]));
    uint32_t mxb;
    std::memcpy(&mxb, &amax, 4);
    const int mx = (int)((mxb >> 23) & 0xFFu);
    if (mx == 0 || mx >= 254) {
        std::memset(out, 0, 9);
        std::memset(dec_out, 0, 8 * sizeof(float));
        return;
    }
    const float inv_sc = std::ldexp(1.0f, 133 - mx);
    const float sc = std::ldexp(1.0f, mx - 133);
    out[0] = (uint8_t)mx;
    for (int i = 0; i < 8; ++i) {
        int q = (int)std::lrintf(v[i] * inv_sc);
        q = std::clamp(q, -128, 127);
        out[1 + i] = (uint8_t)(int8_t)q;
        dec_out[i] = (float)q * sc;
    }
#endif
}

inline void bfp_pair8(uint8_t* hi, uint8_t* lo, const float* v, float* d) {
    float dh[8], rem[8], dl[8];
    bfp_enc8_fast(hi, dh, v);
    for (int i = 0; i < 8; ++i) rem[i] = v[i] - dh[i];
    bfp_enc8_fast(lo, dl, rem);
    for (int i = 0; i < 8; ++i) d[i] = dh[i] + dl[i];
}

// Pack M=1 x buffer with 64 B header:
//   hdr[0] = rounds, hdr[1] = flags, hdr[2] = kc_idx, hdr[3] = kc_total, hdr[4] = k_blocks (0 => 12)
inline void pack_x_m1(uint16_t* dst, const float* x, int valid_cols, int32_t rounds,
                      int32_t flags = 0, int32_t kc_idx = 0, int32_t kc_total = 0, int32_t k_blocks = 0) {
    std::memset(dst, 0, Q4K_HDR_BYTES);
    int32_t* hdr = reinterpret_cast<int32_t*>(dst);
    hdr[0] = rounds;
    hdr[1] = flags;
    hdr[2] = kc_idx;
    hdr[3] = kc_total;
    hdr[4] = k_blocks;
    uint16_t* xp = dst + Q4K_HDR_BF16;
    f32_to_bf16_fast(x, xp, valid_cols);
    if (valid_cols < (int)Q4K_DIN) {
        std::memset(xp + valid_cols, 0, (size_t)((int)Q4K_DIN - valid_cols) * sizeof(uint16_t));
    }
}

// Pack L_valid <= 8 tokens into one M=8 chunk buffer (57216 B).
inline void pack_x_mvm8_chunk(uint8_t* dst, const float* x, int L_valid, int x_stride, int x_col_off,
                              int valid_cols, int32_t rounds, int32_t flags = 0,
                              int32_t kc_idx = 0, int32_t kc_total = 0, int32_t k_blocks = 0) {
    if (L_valid < 8 || valid_cols < (int)Q4K_DIN) {
        std::memset(dst, 0, Q4K_M8_CHUNK_BYTES);
    } else {
        std::memset(dst, 0, Q4K_HDR_BYTES);
        std::memset(dst + Q4K_M8_XH_BYTES, 0, Q4K_HDR_BYTES);
    }
    uint8_t* xa = dst;
    uint8_t* xb = dst + Q4K_M8_XH_BYTES;
    int32_t* hdr = reinterpret_cast<int32_t*>(xa);
    hdr[0] = rounds;
    hdr[1] = flags;
    hdr[2] = kc_idx;
    hdr[3] = kc_total;
    hdr[4] = k_blocks;
    uint8_t* x_hi = xa + Q4K_HDR_BYTES;
    uint8_t* x_lo = xb + Q4K_HDR_BYTES;
    uint8_t* xs_hi = x_hi + Q4K_M8_XT;
    uint8_t* xs_lo = x_lo + Q4K_M8_XT;
    const int n_blks = valid_cols / 256;

    nb43_pool::parallel_for(L_valid, [&](int t) {
        const float* xt = x + (size_t)t * x_stride + x_col_off;
        for (int b = 0; b < n_blks; ++b) {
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
}

// Reorder M=8 kernel tile output [r][col=0..7][core=0..3][rt=0..3][tok=0..7][ri=0..7] -> row-major [L_valid, copy_cols]
inline void unpack_y_mvm8(const uint16_t* y_raw, float* out, int L_valid, int Dout, int out_stride = 0, int copy_cols = 0) {
    if (out_stride <= 0) out_stride = Dout;
    if (copy_cols <= 0) copy_cols = Dout;
    const int rounds = Dout / 1024;
    nb43_pool::parallel_for(rounds, [&](int r) {
        if (r * 1024 >= copy_cols) return;
        for (int col = 0; col < 8; ++col) {
            for (int core = 0; core < 4; ++core) {
                const int row_base = r * 1024 + col * 128 + core * 32;
                if (row_base >= copy_cols) continue;
                const uint16_t* src = y_raw + ((size_t)r * 8192 + (size_t)col * 1024 + (size_t)core * 256);
                for (int rt = 0; rt < 4; ++rt) {
                    const int col0 = row_base + rt * 8;
                    if (col0 >= copy_cols) continue;
                    const int n_ri = std::min(8, copy_cols - col0);
                    if (n_ri == 8) {
                        for (int t = 0; t < L_valid; ++t) {
                            const uint16_t* sp = src + (size_t)rt * 64 + (size_t)t * 8;
                            float* dp = out + (size_t)t * out_stride + col0;
#if defined(__AVX2__) || defined(__AVX512F__)
                            const __m128i b = _mm_loadu_si128((const __m128i*)sp);
                            const __m256i u = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16);
                            _mm256_storeu_ps(dp, _mm256_castsi256_ps(u));
#else
                            for (int ri = 0; ri < 8; ++ri) dp[ri] = bf16_to_f32_scalar(sp[ri]);
#endif
                        }
                    } else {
                        for (int t = 0; t < L_valid; ++t) {
                            const uint16_t* sp = src + (size_t)rt * 64 + (size_t)t * 8;
                            float* dp = out + (size_t)t * out_stride + col0;
                            for (int ri = 0; ri < n_ri; ++ri) dp[ri] = bf16_to_f32_scalar(sp[ri]);
                        }
                    }
                }
            }
        }
    }, rounds >= 4);
}

// Zero-conversion BF16 unpack for M=8 lm_head -> batch_logits
inline void unpack_y_mvm8_bf16(const uint16_t* y_raw, uint16_t* out, int L_valid, int Dout, int out_stride = 0, int copy_cols = 0) {
    if (out_stride <= 0) out_stride = Dout;
    if (copy_cols <= 0) copy_cols = Dout;
    const int rounds = Dout / 1024;
    nb43_pool::parallel_for(rounds, [&](int r) {
        if (r * 1024 >= copy_cols) return;
        for (int col = 0; col < 8; ++col) {
            for (int core = 0; core < 4; ++core) {
                const int row_base = r * 1024 + col * 128 + core * 32;
                if (row_base >= copy_cols) continue;
                const uint16_t* src = y_raw + ((size_t)r * 8192 + (size_t)col * 1024 + (size_t)core * 256);
                for (int rt = 0; rt < 4; ++rt) {
                    const int col0 = row_base + rt * 8;
                    if (col0 >= copy_cols) continue;
                    const int n_ri = std::min(8, copy_cols - col0);
                    const size_t copy_bytes = (size_t)n_ri * sizeof(uint16_t);
                    for (int t = 0; t < L_valid; ++t) {
                        std::memcpy(out + (size_t)t * out_stride + col0, src + (size_t)rt * 64 + (size_t)t * 8, copy_bytes);
                    }
                }
            }
        }
    }, rounds >= 4);
}

// Zero-RTP M=1 Q4_K sequence (compatible with both dory2_mvm_q4k.xclbin and nb43_mvm_q4k.xclbin).
// Argument order: y=0, x=1, w=2.
// k_blk_counts: array of length k_chunks (12 for Stage-1 padded, or {12,12,12,6} for Stage-2 zero-padding).
// If emit_only_last_kc is true, uses FLAG_ACCUM_K4 in-DM accumulation (emits S2MM only on last kc).
inline void gen_nb43_mvm_q4k_seq(
    npu_sequence* seq,
    uint32_t Dout,
    uint32_t k_chunks,
    size_t weight_offset,
    const int* k_blk_counts = nullptr,
    bool emit_only_last_kc = false,
    bool custom_y_stride = false,
    uint32_t y_slot_stride_bf16 = 0
) {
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
    const int rounds = (int)(Dout / M_PER_ROUND);
    size_t w_kc_bf16 = weight_offset / sizeof(bf16);

    seq->clear_cmds();

    for (uint32_t kc = 0; kc < k_chunks; ++kc) {
        const uint32_t k_blks = k_blk_counts ? (uint32_t)k_blk_counts[kc] : Q4K_K_BLOCKS;
        const uint32_t x_off = kc * Q4K_M1_X_BF16;
        const bool is_last_kc = (kc + 1 == k_chunks);
        const bool do_s2mm = !emit_only_last_kc || is_last_kc;
        const uint32_t y_base = emit_only_last_kc ? 0u : (kc * Dout);
        const size_t W_PER_STREAM = (size_t)2u * k_blks * Q4K_BLOCK_BF16;
        const size_t W_PER_COL = 2u * W_PER_STREAM;
        const size_t W_PER_ROUND = 8u * W_PER_COL;
        const int lookahead = std::min(LOOKAHEAD, rounds);

        seq->npu_dma_memcpy_nd(
            sizeof(bf16), x_arg_id, MM2S, IT[0], npu_bd_id(bd_0), it_channel_0,
            {0, 0, 0, x_off}, {1, 1, 1, Q4K_M1_X_BF16}, {0, 0, 0, 1},
            X_PKT_ID, 0, false, aggressive_cache
        );

        for (int r = 0; r < rounds; ++r) {
            const int bd_offset = emit_only_last_kc ? (r * 3) : ((r % (LOOKAHEAD + 1)) * 3);
            const npu_bd_id bd_y  = npu_bd_id(bd_1 + bd_offset);
            const npu_bd_id bd_wa = npu_bd_id(bd_2 + bd_offset);
            const npu_bd_id bd_wb = npu_bd_id(bd_3 + bd_offset);
            for (size_t col = 0; col < 8; ++col) {
                const size_t w_col_off = w_kc_bf16 + (size_t)r * W_PER_ROUND + col * W_PER_COL;
                if (do_s2mm) {
                    const uint32_t y_off = custom_y_stride
                        ? ((uint32_t)r * y_slot_stride_bf16 + (uint32_t)col * M_PER_COL)
                        : (y_base + (uint32_t)r * M_PER_ROUND + (uint32_t)col * M_PER_COL);
                    seq->npu_dma_memcpy_nd(
                        sizeof(bf16), y_arg_id, S2MM, IT[col], bd_y, it_channel_0,
                        {0, 0, 0, y_off}, {1, 1, 1, M_PER_COL}, {0, 0, 0, 1},
                        NO_PKT, 0, true, aggressive_cache
                    );
                }
                const bool tok_mm2s = (!do_s2mm && r == rounds - 1);
                seq->npu_dma_memcpy_nd(
                    sizeof(bf16), w_arg_id, MM2S, IT[col], bd_wa, it_channel_1,
                    {0, 0, 0, (uint32_t)w_col_off}, {1, 1, 1, (uint32_t)W_PER_STREAM}, {0, 0, 0, 1},
                    NO_PKT, 0, tok_mm2s, aggressive_cache
                );
                seq->npu_dma_memcpy_nd(
                    sizeof(bf16), w_arg_id, MM2S, IT[col], bd_wb, it_channel_0,
                    {0, 0, 0, (uint32_t)(w_col_off + W_PER_STREAM)}, {1, 1, 1, (uint32_t)W_PER_STREAM}, {0, 0, 0, 1},
                    col == 0 ? W_PKT_ID : NO_PKT, 0, tok_mm2s, aggressive_cache
                );
                if (do_s2mm && !emit_only_last_kc && r >= lookahead) {
                    seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
                }
            }
        }
        if (!do_s2mm) {
            for (size_t col = 0; col < 8; ++col) {
                seq->npu_dma_wait(IT[col], MM2S, it_channel_0);
                seq->npu_dma_wait(IT[col], MM2S, it_channel_1);
            }
        } else if (emit_only_last_kc) {
            for (size_t col = 0; col < 8; ++col) {
                for (int i = 0; i < rounds; ++i) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
            }
        } else {
            for (size_t col = 0; col < 8; ++col) {
                for (int i = 0; i < lookahead; ++i) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
            }
        }
        w_kc_bf16 += (size_t)rounds * W_PER_ROUND;
    }
    seq->cmds2seq();
}

// Zero-RTP M=8 Q4_K sequence (compatible with dory2_mvm8_q4k.xclbin and nb43_mvm8_q4k.xclbin).
inline void gen_nb43_mvm8_q4k_seq(
    npu_sequence* seq,
    uint32_t Dout,
    uint32_t k_chunks,
    size_t weight_offset,
    const int* k_blk_counts = nullptr,
    bool emit_only_last_kc = false
) {
    static constexpr int y_arg_id = 0;
    static constexpr int x_arg_id = 1;
    static constexpr int w_arg_id = 2;
    static constexpr uint32_t M_PER_ROUND = 1024;
    static constexpr uint32_t Y_COL = 1024;
    static constexpr uint32_t Y_ROUND = 8 * Y_COL;
    static constexpr int X_PKT_ID = 0;
    static constexpr int W_PKT_ID = 1;
    static constexpr int X_LO_PKT_ID = 2;
    static constexpr int NO_PKT = -1;
    static constexpr int LOOKAHEAD = 3;
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

    assert(Dout % M_PER_ROUND == 0);
    const int rounds = (int)(Dout / M_PER_ROUND);
    size_t w_kc_bf16 = weight_offset / sizeof(bf16);

    seq->clear_cmds();

    for (uint32_t kc = 0; kc < k_chunks; ++kc) {
        const uint32_t k_blks = k_blk_counts ? (uint32_t)k_blk_counts[kc] : Q4K_K_BLOCKS;
        const uint32_t x_hi_off = kc * 2 * Q4K_M8_XH_BF16;
        const uint32_t x_lo_off = x_hi_off + Q4K_M8_XH_BF16;
        const bool is_last_kc = (kc + 1 == k_chunks);
        const bool do_s2mm = !emit_only_last_kc || is_last_kc;
        const uint32_t y_base = emit_only_last_kc ? 0u : (kc * (uint32_t)rounds * Y_ROUND);
        const size_t W_PER_STREAM = (size_t)2u * k_blks * Q4K_BLOCK_BF16;
        const size_t W_PER_COL = 2u * W_PER_STREAM;
        const size_t W_PER_ROUND = 8u * W_PER_COL;
        const int lookahead = std::min(LOOKAHEAD, rounds);

        seq->npu_dma_memcpy_nd(
            sizeof(bf16), x_arg_id, MM2S, IT[0], npu_bd_id(bd_0), it_channel_0,
            {0, 0, 0, x_hi_off}, {1, 1, 1, Q4K_M8_XH_BF16}, {0, 0, 0, 1},
            X_PKT_ID, 0, false, aggressive_cache
        );
        seq->npu_dma_memcpy_nd(
            sizeof(bf16), x_arg_id, MM2S, IT[0], npu_bd_id(bd_13), it_channel_0,
            {0, 0, 0, x_lo_off}, {1, 1, 1, Q4K_M8_XH_BF16}, {0, 0, 0, 1},
            X_LO_PKT_ID, 0, false, aggressive_cache
        );

        for (int r = 0; r < rounds; ++r) {
            const int bd_offset = emit_only_last_kc ? (r * 3) : ((r % (LOOKAHEAD + 1)) * 3);
            const npu_bd_id bd_y  = npu_bd_id(bd_1 + bd_offset);
            const npu_bd_id bd_wa = npu_bd_id(bd_2 + bd_offset);
            const npu_bd_id bd_wb = npu_bd_id(bd_3 + bd_offset);
            for (size_t col = 0; col < 8; ++col) {
                const size_t w_col_off = w_kc_bf16 + (size_t)r * W_PER_ROUND + col * W_PER_COL;
                if (do_s2mm) {
                    const uint32_t y_off = y_base + (uint32_t)r * Y_ROUND + (uint32_t)col * Y_COL;
                    seq->npu_dma_memcpy_nd(
                        sizeof(bf16), y_arg_id, S2MM, IT[col], bd_y, it_channel_0,
                        {0, 0, 0, y_off}, {1, 1, 1, Y_COL}, {0, 0, 0, 1},
                        NO_PKT, 0, true, aggressive_cache
                    );
                }
                const bool tok_mm2s = (!do_s2mm && r == rounds - 1);
                seq->npu_dma_memcpy_nd(
                    sizeof(bf16), w_arg_id, MM2S, IT[col], bd_wa, it_channel_1,
                    {0, 0, 0, (uint32_t)w_col_off}, {1, 1, 1, (uint32_t)W_PER_STREAM}, {0, 0, 0, 1},
                    NO_PKT, 0, tok_mm2s, aggressive_cache
                );
                seq->npu_dma_memcpy_nd(
                    sizeof(bf16), w_arg_id, MM2S, IT[col], bd_wb, it_channel_0,
                    {0, 0, 0, (uint32_t)(w_col_off + W_PER_STREAM)}, {1, 1, 1, (uint32_t)W_PER_STREAM}, {0, 0, 0, 1},
                    col == 0 ? W_PKT_ID : NO_PKT, 0, tok_mm2s, aggressive_cache
                );
                if (do_s2mm && !emit_only_last_kc && r >= lookahead) {
                    seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
                }
            }
        }
        if (!do_s2mm) {
            for (size_t col = 0; col < 8; ++col) {
                seq->npu_dma_wait(IT[col], MM2S, it_channel_0);
                seq->npu_dma_wait(IT[col], MM2S, it_channel_1);
            }
        } else if (emit_only_last_kc) {
            for (size_t col = 0; col < 8; ++col) {
                for (int i = 0; i < rounds; ++i) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
            }
        } else {
            for (size_t col = 0; col < 8; ++col) {
                for (int i = 0; i < lookahead; ++i) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
            }
        }
        w_kc_bf16 += (size_t)rounds * W_PER_ROUND;
    }
    seq->cmds2seq();
}

// Wide Q4_K Prefill GEMM helpers (supports arbitrary Din multiple of 512, including 1536 final chunk!)
struct rtm_geometry {
    uint32_t blocks;
    uint32_t m;
    uint32_t covered;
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

enum rtm_y_mode : uint32_t { RTM_Y_PLAIN = 0, RTM_Y_GLU = 1, RTM_Y_RESTORE = 2 };

inline void pf_q4k_rtm_rearm(npu_sequence* seq, uint32_t m, uint32_t ymode = RTM_Y_PLAIN) {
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
    static constexpr uint32_t MT_Y_S2MM_D2_PLAIN = (8u << 17) | 3u, MT_Y_S2MM_D2_GLU = (4u << 17) | 3u;
    static constexpr uint32_t MT_Y_MM2S_D0_PLAIN = 32u << 17,       MT_Y_MM2S_D0_GLU = 16u << 17;
    const bool glu = (ymode == RTM_Y_GLU);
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
        for (uint32_t bd : MT_Y_S2MM) {
            seq->rtp_write(mt, bd_word(bd, 0), glu ? (m * 16u) : (m * 32u));
            if (ymode != RTM_Y_PLAIN) seq->rtp_write(mt, bd_word(bd, 4), glu ? MT_Y_S2MM_D2_GLU : MT_Y_S2MM_D2_PLAIN);
        }
        for (uint32_t bd : MT_Y_MM2S) {
            seq->rtp_write(mt, bd_word(bd, 0), glu ? (m * 64u) : (m * 128u));
            if (ymode != RTM_Y_PLAIN) seq->rtp_write(mt, bd_word(bd, 2), glu ? MT_Y_MM2S_D0_GLU : MT_Y_MM2S_D0_PLAIN);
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

// 3D shim DMA gather for fused GLU (rtp_act=3): expects up_off < gate_off (pairs layout, piece=512).
inline void glu_gather_dma_nb43(npu_sequence* seq, npu_tiles tile, npu_bd_id bd, size_t up_off, size_t gate_off, uint32_t Din) {
    const size_t bb = Q4K_BLOCK_BYTES; // 4736
    const uint32_t bpr = Din / 256u;   // 12
    assert(bpr < 64u && (bb % 8u) == 0u && gate_off > up_off);
    seq->npu_dma_memcpy_nd(sizeof(char), 2, MM2S, tile, bd, it_channel_1,
        {0, 0, 0, (uint32_t)up_off},
        {bpr, 2, 2, (uint32_t)(bb / 2)},
        {(uint32_t)(2 * bb), (uint32_t)(gate_off - up_off), (uint32_t)(bb / 2), 1},
        -1, 0, false, aggressive_cache);
}

inline void pf_q4k_set_core_rows(npu_sequence* seq, uint32_t m) {
    for (int row = 2; row < 6; ++row) {
        const uint32_t ctp = (row % 2 == 0) ? PF_Q4K_CT_RTP_EVEN : PF_Q4K_CT_RTP_ODD;
        for (uint32_t col = 0; col < 8; ++col) seq->rtp_write(get_tile(row, col), ctp + 4u, m / 16u);
    }
}

// Hardware-fused SwiGLU wide Q4_K prefill GEMM (rtp_act=3):
// Reads interleaved [up_512 | gate_512] weights (up < gate), emits silu(gate)*up directly -> Dout_full/2 cols!
inline void gen_nb43_prefill_q4k_glu_seq(
    npu_sequence* seq, uint32_t m, uint32_t blocks,
    uint32_t chunk_k, uint32_t Dout_full, size_t weight_offset, uint32_t piece = 512u
) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    static constexpr uint32_t desired_k = 512u;
    static constexpr uint32_t desired_n = 64u;
    static constexpr uint32_t columns = 8u;
    const uint32_t Dy = Dout_full / 2u;             // 10752
    const uint32_t pass_cols = desired_n * columns / 2u; // 256
    const uint32_t half_cols = pass_cols / 2u;      // 128
    const uint32_t K_div_k = chunk_k / desired_k;   // 6
    const uint32_t bpr = chunk_k / 256u;            // 12
    const uint32_t N_div_n = Dout_full / (desired_n * columns); // 21504 / 512 = 42
    assert(Dout_full % (desired_n * columns) == 0u);
    assert(piece % 32u == 0u);

    auto block_of = [&](uint32_t row) -> size_t {
        const uint32_t rb = row / 32u;
        return weight_offset + ((size_t)(rb / 2u) * 2u * bpr + (rb % 2u)) * Q4K_BLOCK_BYTES;
    };
    auto glu_pair = [&](uint32_t u) -> std::pair<size_t, size_t> {
        const uint32_t r = 32u * u;
        const uint32_t up_row = 2u * piece * (r / piece) + (r % piece);
        return {block_of(up_row), block_of(up_row + piece)};
    };

    seq->clear_cmds();
    for (int row = 2; row < 6; ++row) {
        const bool even = (row % 2) == 0;
        const uint32_t ctp = even ? PF_Q4K_CT_RTP_EVEN : PF_Q4K_CT_RTP_ODD;
        const uint32_t atp = even ? PF_Q4K_ACT_RTP_EVEN : PF_Q4K_ACT_RTP_ODD;
        for (uint32_t col = 0; col < columns; ++col) {
            npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, ctp, K_div_k);
            seq->rtp_write(tile, atp, 3);
        }
    }
    pf_q4k_set_core_rows(seq, m);
    pf_q4k_rtm_rearm(seq, m, RTM_Y_GLU);

    int round = 0;
    for (uint32_t i = 0; i < blocks; ++i) {
        for (uint32_t j = 0; j < N_div_n; ++j) {
            const int bd_offset = (round % 2) * 8;
            const uint32_t y_offset = i * m * 4u * Dy + j * pass_cols;
            const uint32_t x_offset = i * m * 4u * chunk_k;
            const npu_bd_id y_bd_0 = npu_bd_id(0 + bd_offset);
            const npu_bd_id y_bd_1 = npu_bd_id(3 + bd_offset);
            const npu_bd_id x_bd   = npu_bd_id(1 + bd_offset);
            const npu_bd_id w_bd_0 = npu_bd_id(2 + bd_offset);
            const npu_bd_id w_bd_1 = npu_bd_id(4 + bd_offset);
            for (uint32_t col = 0; col < 4; ++col) {
                const auto [u0, g0] = glu_pair(columns * j + col);
                const auto [u1, g1] = glu_pair(columns * j + col + 4u);
                glu_gather_dma_nb43(seq, IT[col],      w_bd_0, u0, g0, chunk_k);
                glu_gather_dma_nb43(seq, IT[col + 4u], w_bd_1, u1, g1, chunk_k);
                seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[col], y_bd_0, it_channel_0,
                    {0, 0, 0, y_offset + col * m * Dy},
                    {1, 1, m, half_cols}, {0, 0, Dy, 1}, -1, 0, true);
                seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[col + 4u], y_bd_1, it_channel_0,
                    {0, 0, 0, y_offset + col * m * Dy + half_cols},
                    {1, 1, m, half_cols}, {0, 0, Dy, 1}, -1, 0, true);
                seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[2 * col], x_bd, it_channel_0,
                    {0, 0, 0, x_offset + col * m * chunk_k},
                    {1, K_div_k, m, desired_k}, {0, desired_k, chunk_k, 1}, -1, 0, false);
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
    for (int r = 0; r < 4; ++r) {
        seq->npu_dma_wait(IT[r], S2MM, it_channel_0);
        seq->npu_dma_wait(IT[r + 4], S2MM, it_channel_0);
    }
    pf_q4k_rtm_rearm(seq, 128u, RTM_Y_RESTORE);
    pf_q4k_set_core_rows(seq, 128u);
    seq->cmds2seq();
}

// Single-chunk wide Q4_K prefill GEMM: x is [covered, chunk_k], w is [Dout, chunk_k] (zero-copy Q4_K),
// y is [covered, Dout]. chunk_k must be multiple of 512 (e.g. 3072 or 1536), Dout multiple of 512.
inline void gen_nb43_prefill_q4k_single_seq(
    npu_sequence* seq, uint32_t m, uint32_t blocks,
    uint32_t chunk_k, uint32_t Dout, size_t weight_offset
) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    static constexpr uint32_t desired_k = 512;
    static constexpr uint32_t desired_n = 64;
    static constexpr uint32_t columns = 8;
    static constexpr uint32_t pass_cols = desired_n * columns; // 512
    static constexpr uint32_t half_cols = pass_cols / 2;       // 256
    assert(chunk_k % desired_k == 0);
    assert(Dout % pass_cols == 0);
    const uint32_t K_div_k = chunk_k / desired_k;
    const uint32_t k_blks = chunk_k / 256u;
    const uint32_t N_div_n = Dout / pass_cols;
    const size_t w_per_col_pass = (size_t)2u * k_blks * Q4K_BLOCK_BYTES;
    const size_t w_per_round = columns * w_per_col_pass;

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
    for (uint32_t i = 0; i < blocks; ++i) {
        for (uint32_t j = 0; j < N_div_n; ++j) {
            const int bd_offset = (round % 2) * 8;
            const uint32_t y_offset = i * m * 4u * Dout + j * pass_cols;
            const uint32_t x_offset = i * m * 4u * chunk_k;
            const size_t w_offset = weight_offset + (size_t)j * w_per_round;

            const npu_bd_id y_bd_0 = npu_bd_id(0 + bd_offset);
            const npu_bd_id y_bd_1 = npu_bd_id(3 + bd_offset);
            const npu_bd_id x_bd   = npu_bd_id(1 + bd_offset);
            const npu_bd_id w_bd_0 = npu_bd_id(2 + bd_offset);
            const npu_bd_id w_bd_1 = npu_bd_id(4 + bd_offset);
            for (uint32_t col = 0; col < 4; ++col) {
                seq->npu_dma_memcpy_nd(sizeof(char), 2, MM2S, IT[col], w_bd_0, it_channel_1,
                    {0, 0, 0, (uint32_t)(w_offset + (size_t)col * w_per_col_pass)},
                    {1, 1, 1, (uint32_t)w_per_col_pass}, {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
                seq->npu_dma_memcpy_nd(sizeof(char), 2, MM2S, IT[col + 4], w_bd_1, it_channel_1,
                    {0, 0, 0, (uint32_t)(w_offset + (size_t)(col + 4u) * w_per_col_pass)},
                    {1, 1, 1, (uint32_t)w_per_col_pass}, {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
                seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[col], y_bd_0, it_channel_0,
                    {0, 0, 0, y_offset + col * m * Dout},
                    {1, 1, m, half_cols}, {0, 0, Dout, 1}, -1, 0, true);
                seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[col + 4], y_bd_1, it_channel_0,
                    {0, 0, 0, y_offset + col * m * Dout + half_cols},
                    {1, 1, m, half_cols}, {0, 0, Dout, 1}, -1, 0, true);
                seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[2 * col], x_bd, it_channel_0,
                    {0, 0, 0, x_offset + col * m * chunk_k},
                    {1, K_div_k, m, desired_k}, {0, desired_k, chunk_k, 1}, -1, 0, false);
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

// 1-call 48-head DH=128 GQA 1:6 FlashAttention prefill sequence on dory2_attn_pf.xclbin:
// Runs all 12 passes (48 Q heads = 12 * 4 CUs, 100% CU utilization, exact 2 KV streams/pass)
// directly on contiguous [L_pad, 48*128] BF16 Q/Y buffers — ZERO CPU head transpose, 1 XRT launch!
inline void gen_nb43_attn_pf_gqa16_1call_seq(npu_sequence* seq, uint32_t L_begin, uint32_t L_end, uint32_t MAX_L_KV) {
    static constexpr uint32_t l_begin_addr = 15360u;
    static constexpr uint32_t l_end_addr   = 25088u;
    static constexpr uint32_t window_addr  = 36992u;
    static constexpr uint32_t lc = 16u;
    static constexpr uint32_t DH = 128u;
    static constexpr uint32_t HEADS = 48u;
    static constexpr uint32_t KV_HALF_HEADS = 4u;
    static constexpr uint32_t DATA_PER_ROUND = lc * 8u; // 128
    static constexpr npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};

    assert(L_begin % DATA_PER_ROUND == 0u);
    assert(L_end % DATA_PER_ROUND == 0u);
    assert(L_end > L_begin);
    const uint32_t kv_half_size = MAX_L_KV * (2u * KV_HALF_HEADS * DH);
    const uint32_t slab_stride  = MAX_L_KV * (KV_HALF_HEADS * DH);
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
    // half=0: CUs 0..2 handle Q heads {h*6+0..2} (KV h), CU 3 handles Q head 36+h (KV 6).
    // half=1: CUs 0..2 handle Q heads {h*6+3..5} (KV h), CU 3 handles Q head 42+h (KV 7).
    for (uint32_t half = 0u; half < 2u; ++half) {
        const uint32_t kv_head_3 = 6u + half; // 6 for half=0, 7 for half=1
        const uint32_t kv_in_3   = kv_head_3 % KV_HALF_HEADS; // 2 or 3 inside slab 1 (k_47/v_47)
        const uint32_t k_off_3   = slab_stride + kv_in_3 * DH;
        const uint32_t v_off_3   = k_off_3 + kv_half_size;
        for (uint32_t h = 0u; h < 6u; ++h) {
            const uint32_t kv_chunk_0 = h / KV_HALF_HEADS;
            const uint32_t kv_in_0    = h % KV_HALF_HEADS;
            const uint32_t k_off_0    = kv_chunk_0 * slab_stride + kv_in_0 * DH;
            const uint32_t v_off_0    = k_off_0 + kv_half_size;
            for (uint32_t round = 0u; round < down_rounds; ++round) {
                const uint32_t Lq_current = L_begin + round * DATA_PER_ROUND;
                const uint32_t kv_length  = Lq_current + DATA_PER_ROUND;
                const int bd_offset = (int)((round % 2u) * 8u);

                for (uint32_t cu = 0u; cu < 3u; ++cu) {
                    const uint32_t head_offset = h * 6u + half * 3u + cu;
                    for (uint32_t col = 0u; col < 2u; ++col) {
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
                seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[0][1], (npu_bd_id)(bd_offset + 3), it_channel_0,
                    {0, 0, 0, k_off_0}, {1, kv_length / 128u, 128u, DH}, {0, 128u * DH * KV_HALF_HEADS, DH * KV_HALF_HEADS, 1}, -1, 0, false);
                seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[0][1], (npu_bd_id)(bd_offset + 4), it_channel_1,
                    {0, 0, 0, v_off_0}, {1, kv_length / 128u, 128u, DH}, {0, 128u * DH * KV_HALF_HEADS, DH * KV_HALF_HEADS, 1}, -1, 0, false);

                const uint32_t head_offset_3 = 36u + half * 6u + h;
                for (uint32_t col = 0u; col < 2u; ++col) {
                    const uint32_t y_off = head_offset_3 * DH + round * DATA_PER_ROUND * DH * HEADS + col * lc * 4u * DH * HEADS;
                    seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[3][col], (npu_bd_id)(bd_offset + 0), it_channel_0,
                        {0, 0, 0, y_off}, {1, 1, 4u * lc, DH}, {0, 0, DH * HEADS, 1}, -1, 0, true);
                }
                const uint32_t q_off_3 = head_offset_3 * DH + round * DATA_PER_ROUND * DH * HEADS;
                seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[3][0], (npu_bd_id)(bd_offset + 1), it_channel_0,
                    {0, 0, 0, q_off_3}, {1, 1, lc * 4u, DH}, {0, 0, DH * HEADS, 1}, -1, 0, false);
                seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[3][0], (npu_bd_id)(bd_offset + 2), it_channel_1,
                    {0, 0, 0, q_off_3 + lc * 4u * DH * HEADS}, {1, 1, lc * 4u, DH}, {0, 0, DH * HEADS, 1}, -1, 0, false);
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
    }
    seq->cmds2seq();
}

// Re-usable DH=128 GQA 1:3 FlashAttention prefill sequence (Stage 1: called twice per 6-Q-head group)
inline void gen_nb43_attn_pf_gqa13_seq(npu_sequence* seq, uint32_t L_begin, uint32_t L_end, uint32_t MAX_L_KV) {
    static constexpr uint32_t l_begin_addr = 15360u;
    static constexpr uint32_t l_end_addr   = 25088u;
    static constexpr uint32_t window_addr  = 36992u;
    static constexpr uint32_t lc = 16u;
    static constexpr uint32_t DH = 128u;
    static constexpr uint32_t HEADS = 24u;
    static constexpr uint32_t KV_HALF_HEADS = 4u;
    static constexpr uint32_t DATA_PER_ROUND = lc * 8u; // 128
    static constexpr npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};

    assert(L_begin % DATA_PER_ROUND == 0u);
    assert(L_end % DATA_PER_ROUND == 0u);
    assert(L_end > L_begin);
    const uint32_t kv_half_size = MAX_L_KV * (2u * KV_HALF_HEADS * DH);
    const uint32_t slab_stride  = MAX_L_KV * (KV_HALF_HEADS * DH);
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
            const uint32_t kv_length  = Lq_current + DATA_PER_ROUND;
            const int bd_offset = (int)((round % 2u) * 8u);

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
            const uint32_t k_off_0 = kv_chunk_0 * slab_stride + kv_head_0 * DH;
            const uint32_t v_off_0 = k_off_0 + kv_half_size;
            seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[0][1], (npu_bd_id)(bd_offset + 3), it_channel_0,
                {0, 0, 0, k_off_0}, {1, kv_length / 128u, 128u, DH}, {0, 128u * DH * KV_HALF_HEADS, DH * KV_HALF_HEADS, 1}, -1, 0, false);
            seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[0][1], (npu_bd_id)(bd_offset + 4), it_channel_1,
                {0, 0, 0, v_off_0}, {1, kv_length / 128u, 128u, DH}, {0, 128u * DH * KV_HALF_HEADS, DH * KV_HALF_HEADS, 1}, -1, 0, false);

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
            const uint32_t k_off_3 = slab_stride + kv_head_3 * DH;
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

// Standalone FlashDecoding sequence for nb43_attn_dec.xclbin
// 4 KV-streaming cols (0, 2, 4, 6) x 2 CUs/col = 8 CUs (8 KV heads, 6 Q heads/CU padded to 8, DH=128)
// Adjacent cols (1, 3, 5, 7) carry Q (MM2S[0,1]) and O (S2MM[0,1]).
// BO args: 0=o_bo [8, 6*128] bf16, 1=q_bo [8, 8*128] bf16 (8x8 tiled), 2=kv_bo [4][2][kv_cap][2*128] bf16
inline void gen_nb43_attn_dec_seq(
    npu_sequence* seq,
    uint32_t kv_len,
    uint32_t kv_cap
) {
    static constexpr uint32_t RTP_QK_ADDR = 5120u;
    static constexpr uint32_t RTP_KV_ADDR = 34304u;
    static constexpr uint32_t Q_CU_BF16 = 8u * 128u;
    static constexpr uint32_t O_CU_BF16 = 6u * 128u;
    static constexpr uint32_t ROW_BF16  = 2u * 128u;
    static constexpr npu_tiles IT_ALL[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

    const uint32_t L_pad = ((kv_len + 15u) / 16u) * 16u;
    const uint32_t q256 = L_pad / 256u;
    const uint32_t r16  = (L_pad % 256u) / 16u;
    const uint32_t half_bf16 = kv_cap * ROW_BF16;

    seq->clear_cmds();
    for (int pair = 0; pair < 4; ++pair) {
        const int col = pair * 2;
        for (int cu = 0; cu < 2; ++cu) {
            seq->rtp_write(get_tile(2 + cu * 2, col), RTP_QK_ADDR, kv_len);
            seq->rtp_write(get_tile(3 + cu * 2, col), RTP_KV_ADDR, kv_len);
        }
    }
    for (int pair = 0; pair < 4; ++pair) {
        const int c_kv = pair * 2;
        const int c_qo = pair * 2 + 1;
        const uint32_t k_base = (uint32_t)pair * (2u * half_bf16);
        const uint32_t v_base = k_base + half_bf16;
        // Post O receives first
        for (int cu = 0; cu < 2; ++cu) {
            const uint32_t o_off = (uint32_t)(pair * 2 + cu) * O_CU_BF16;
            seq->npu_dma_memcpy_nd(2, 0, S2MM, IT_ALL[c_qo], (npu_bd_id)cu,
                cu == 0 ? it_channel_0 : it_channel_1,
                {0, 0, 0, o_off}, {1, 1, 1, O_CU_BF16}, {0, 0, 0, 1}, -1, 0, true);
        }
        // Push Q (8x8 blocked bf16)
        for (int cu = 0; cu < 2; ++cu) {
            const uint32_t q_off = (uint32_t)(pair * 2 + cu) * Q_CU_BF16;
            seq->npu_dma_memcpy_nd(2, 1, MM2S, IT_ALL[c_qo], (npu_bd_id)(2 + cu),
                cu == 0 ? it_channel_0 : it_channel_1,
                {0, 0, 0, q_off}, {1, 1, 1, Q_CU_BF16}, {0, 0, 0, 1}, -1, 0, false);
        }
        // Stream K & V (row-major [pos, h_in_pair, 128] bf16).
        // Keep size[0]=1 (iter_size is 6-bit!), size[1/2/3] <= 1024 (256 bf16 = 128 u32 words).
        if (q256 > 0u) {
            seq->npu_dma_memcpy_nd(2, 2, MM2S, IT_ALL[c_kv], (npu_bd_id)0, it_channel_0,
                {0, 0, 0, k_base}, {1u, q256, 256u, 256u}, {0u, 65536u, 256u, 1u}, -1, 0, false);
            seq->npu_dma_memcpy_nd(2, 2, MM2S, IT_ALL[c_kv], (npu_bd_id)2, it_channel_1,
                {0, 0, 0, v_base}, {1u, q256, 256u, 256u}, {0u, 65536u, 256u, 1u}, -1, 0, false);
        }
        if (r16 > 0u) {
            const uint32_t tail_off = q256 * 65536u;
            seq->npu_dma_memcpy_nd(2, 2, MM2S, IT_ALL[c_kv], (npu_bd_id)1, it_channel_0,
                {0, 0, 0, k_base + tail_off}, {1, 1, r16 * 16u, 256u}, {0, 0, 256u, 1u}, -1, 0, false);
            seq->npu_dma_memcpy_nd(2, 2, MM2S, IT_ALL[c_kv], (npu_bd_id)3, it_channel_1,
                {0, 0, 0, v_base + tail_off}, {1, 1, r16 * 16u, 256u}, {0, 0, 256u, 1u}, -1, 0, false);
        }
    }
    for (int pair = 0; pair < 4; ++pair) {
        const int c_qo = pair * 2 + 1;
        seq->npu_dma_wait(IT_ALL[c_qo], S2MM, it_channel_0);
        seq->npu_dma_wait(IT_ALL[c_qo], S2MM, it_channel_1);
    }
    seq->cmds2seq();
}

// Standalone Q8_0 FlashDecoding sequence for nb43_attn_dec_q8.xclbin (M=1..8, causal & non-causal).
// 4 KV-streaming cols (0, 2, 4, 6) x 2 CUs/col = 8 CUs (8 KV heads, 6 Q heads/CU padded to 8, DH=128).
// Adjacent cols (1, 3, 5, 7) carry Q (MM2S[0,1]) and O (S2MM[0,1]).
// BO args:
//   0 = o_bo  [8][8][6*128] bf16  (each token = 1536 B = 384 u32; CU stride = 8*384 u32)
//   1 = q_bo  [8][8][8*128] bf16  (each CU    = 16384 B = 4096 u32, always full 8-row buffer)
//   2 = kv_bo [4 pairs][2 (K/V)][cap_blk][2 heads][2176 B] (pair block = 4352 B = 1088 u32)
// All DMA transfers are 100% linear (size[1]=size[2]=1), bypassing the 10-bit wrap_bits limit!
inline void gen_nb43_attn_dec_q8_seq(
    npu_sequence* seq,
    uint32_t kv_len,
    uint32_t start_pos,
    uint32_t M,
    uint32_t kv_cap
) {
    static constexpr uint32_t RTP_QK_ADDR = 4096u;   // 0x1000 on rows 2,4 cols 0,2,4,6
    static constexpr uint32_t RTP_KV_ADDR = 26752u;  // 0x6880 on rows 3,5 cols 0,2,4,6
    static constexpr uint32_t Q_CU_U32    = 4096u;   // 8*8*128 bf16 = 16384 B
    static constexpr uint32_t O_TOK_U32   = 384u;    // 6*128 bf16   = 1536 B
    static constexpr uint32_t O_CU_U32    = 8u * O_TOK_U32;
    static constexpr uint32_t BLK_U32     = 1088u;   // 2*2176 B     = 4352 B
    static constexpr npu_tiles IT_ALL[8]  = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

    const uint32_t m_eff = (M < 1u) ? 1u : (M > 8u ? 8u : M);
    const uint32_t n_blk = (kv_len + 15u) / 16u;
    const uint32_t cap_blk = kv_cap / 16u;
    const uint32_t slice_u32 = cap_blk * BLK_U32;
    const uint32_t len_u32 = n_blk * BLK_U32;

    seq->clear_cmds();
    for (int pair = 0; pair < 4; ++pair) {
        const int col = pair * 2;
        for (int cu = 0; cu < 2; ++cu) {
            const npu_tiles qk_t = get_tile(2 + cu * 2, col);
            const npu_tiles kv_t = get_tile(3 + cu * 2, col);
            seq->rtp_write(qk_t, RTP_QK_ADDR + 0u, kv_len);
            seq->rtp_write(qk_t, RTP_QK_ADDR + 4u, start_pos);
            seq->rtp_write(qk_t, RTP_QK_ADDR + 8u, m_eff);
            seq->rtp_write(kv_t, RTP_KV_ADDR + 0u, kv_len);
            seq->rtp_write(kv_t, RTP_KV_ADDR + 8u, m_eff);
        }
    }
    for (int pair = 0; pair < 4; ++pair) {
        const int c_kv = pair * 2;
        const int c_qo = pair * 2 + 1;
        const uint32_t k_base_u32 = (uint32_t)(pair * 2) * slice_u32;
        const uint32_t v_base_u32 = k_base_u32 + slice_u32;
        // Post O receives first (M tokens per CU)
        for (int cu = 0; cu < 2; ++cu) {
            const uint32_t o_off_u32 = (uint32_t)(pair * 2 + cu) * O_CU_U32;
            seq->npu_dma_memcpy_nd(4, 0, S2MM, IT_ALL[c_qo], (npu_bd_id)cu,
                cu == 0 ? it_channel_0 : it_channel_1,
                {0u, 0u, 0u, o_off_u32}, {1u, 1u, 1u, m_eff * O_TOK_U32}, {0u, 0u, 0u, 1u}, -1, 0, true);
        }
        // Push Q (always full 8-row 16 KB buffer per CU)
        for (int cu = 0; cu < 2; ++cu) {
            const uint32_t q_off_u32 = (uint32_t)(pair * 2 + cu) * Q_CU_U32;
            seq->npu_dma_memcpy_nd(4, 1, MM2S, IT_ALL[c_qo], (npu_bd_id)(2 + cu),
                cu == 0 ? it_channel_0 : it_channel_1,
                {0u, 0u, 0u, q_off_u32}, {1u, 1u, 1u, Q_CU_U32}, {0u, 0u, 0u, 1u}, -1, 0, false);
        }
        // Stream K & V Q8_0 blocks linearly (zero transpose!)
        if (len_u32 > 0u) {
            seq->npu_dma_memcpy_nd(4, 2, MM2S, IT_ALL[c_kv], (npu_bd_id)0, it_channel_0,
                {0u, 0u, 0u, k_base_u32}, {1u, 1u, 1u, len_u32}, {0u, 0u, 0u, 1u}, -1, 0, false);
            seq->npu_dma_memcpy_nd(4, 2, MM2S, IT_ALL[c_kv], (npu_bd_id)2, it_channel_1,
                {0u, 0u, 0u, v_base_u32}, {1u, 1u, 1u, len_u32}, {0u, 0u, 0u, 1u}, -1, 0, false);
        }
    }
    for (int pair = 0; pair < 4; ++pair) {
        const int c_qo = pair * 2 + 1;
        seq->npu_dma_wait(IT_ALL[c_qo], S2MM, it_channel_0);
        seq->npu_dma_wait(IT_ALL[c_qo], S2MM, it_channel_1);
    }
    seq->cmds2seq();
}

// Standalone 32/32-tile Split-KV x2 Q8_0 FlashDecoding sequence for nb43_attn_dec_q8_s2.xclbin (M=1..8).
// All 8 cols (0..7) x 2 CUs/col = 16 CUs (32/32 compute tiles active!).
// Pair p (0..3): col 2*p runs Split 0 [0..half_blk), col 2*p+1 runs Split 1 [half_blk..n_blk).
// BO args:
//   0 = o_s2_bo   [16 CUs][8][800] bf16 (each token = 1600 B = 400 u32: 1536 B O + 64 B [m[8] bf16, pad[8] bf16, l[8] f32])
//   1 = q_pref_bo [4 pairs][8 qb][2 cu][2176 B] (34,816 B = 8,704 u32 per pair, shared by c0 & c1)
//   2 = kv_bo     [4 pairs][2 (K/V)][cap_blk][2 heads][2176 B] (pair block = 4352 B = 1088 u32)
// Caller guarantees kv_len >= 17 (n_blk >= 2) so both splits are non-empty.
inline void gen_nb43_attn_dec_q8_s2_seq(
    npu_sequence* seq,
    uint32_t kv_len,
    int32_t start_pos,
    uint32_t M,
    uint32_t kv_cap
) {
    static constexpr uint32_t RTP_QK_ADDR     = 4096u;   // 0x1000 on rows 2,4 cols 0..7
    static constexpr uint32_t RTP_KV_ADDR     = 42880u;  // 0xa780 on rows 3,5 cols 0..7 (stack=5120)
    static constexpr uint32_t BLK_U32         = 1088u;   // 2*2176 B = 4352 B
    static constexpr uint32_t Q_PREF_PAIR_U32 = 8u * BLK_U32; // 8704 u32 = 34,816 B
    static constexpr uint32_t O_TOK_U32       = 400u;    // 800 bf16 = 1600 B
    static constexpr uint32_t O_CU_U32        = 8u * O_TOK_U32;
    static constexpr npu_tiles IT_ALL[8]      = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

    const uint32_t m_eff    = (M < 1u) ? 1u : (M > 8u ? 8u : M);
    const uint32_t n_blk    = (kv_len + 15u) / 16u;
    const uint32_t half_blk = (n_blk + 1u) / 2u;
    const uint32_t kv0      = half_blk * 16u;
    const uint32_t kv1      = kv_len - kv0;
    const uint32_t cap_blk  = kv_cap / 16u;
    const uint32_t slice_u32 = cap_blk * BLK_U32;

    seq->clear_cmds();
    for (int col = 0; col < 8; ++col) {
        const int is_s1 = col & 1;
        const uint32_t kv_split = is_s1 ? kv1 : kv0;
        const int32_t sp_split = (start_pos >= (int32_t)kv_len)
            ? (int32_t)kv_split
            : (is_s1 ? (start_pos - (int32_t)kv0) : start_pos);
        for (int cu = 0; cu < 2; ++cu) {
            const npu_tiles qk_t = get_tile(2 + cu * 2, col);
            const npu_tiles kv_t = get_tile(3 + cu * 2, col);
            seq->rtp_write(qk_t, RTP_QK_ADDR + 0u, kv_split);
            seq->rtp_write(qk_t, RTP_QK_ADDR + 4u, (uint32_t)sp_split);
            seq->rtp_write(qk_t, RTP_QK_ADDR + 8u, m_eff);
            seq->rtp_write(kv_t, RTP_KV_ADDR + 0u, kv_split);
            seq->rtp_write(kv_t, RTP_KV_ADDR + 8u, m_eff);
        }
    }
    for (int col = 0; col < 8; ++col) {
        const int pair  = col >> 1;
        const int is_s1 = col & 1;
        const uint32_t blk_off = is_s1 ? half_blk : 0u;
        const uint32_t blk_cnt = is_s1 ? (n_blk - half_blk) : half_blk;
        const uint32_t k_off_u32 = (uint32_t)(pair * 2) * slice_u32 + blk_off * BLK_U32;
        const uint32_t v_off_u32 = (uint32_t)(pair * 2 + 1) * slice_u32 + blk_off * BLK_U32;
        const uint32_t len_u32   = blk_cnt * BLK_U32;
        const uint32_t q_off_u32 = (uint32_t)pair * Q_PREF_PAIR_U32;

        // Post O receives first (M tokens per CU, 1600 B/tok)
        for (int cu = 0; cu < 2; ++cu) {
            const uint32_t o_off_u32 = (uint32_t)(col * 2 + cu) * O_CU_U32;
            seq->npu_dma_memcpy_nd(4, 0, S2MM, IT_ALL[col], (npu_bd_id)(3 + cu),
                cu == 0 ? it_channel_0 : it_channel_1,
                {0u, 0u, 0u, o_off_u32}, {1u, 1u, 1u, m_eff * O_TOK_U32}, {0u, 0u, 0u, 1u}, -1, 0, true);
        }
        // Push Q prefix (8 blocks = 34,816 B) immediately followed by K split slice on MM2S[0]
        seq->npu_dma_memcpy_nd(4, 1, MM2S, IT_ALL[col], (npu_bd_id)0, it_channel_0,
            {0u, 0u, 0u, q_off_u32}, {1u, 1u, 1u, Q_PREF_PAIR_U32}, {0u, 0u, 0u, 1u}, -1, 0, false);
        seq->npu_dma_memcpy_nd(4, 2, MM2S, IT_ALL[col], (npu_bd_id)1, it_channel_0,
            {0u, 0u, 0u, k_off_u32}, {1u, 1u, 1u, len_u32}, {0u, 0u, 0u, 1u}, -1, 0, false);
        // Push V split slice on MM2S[1]
        seq->npu_dma_memcpy_nd(4, 2, MM2S, IT_ALL[col], (npu_bd_id)2, it_channel_1,
            {0u, 0u, 0u, v_off_u32}, {1u, 1u, 1u, len_u32}, {0u, 0u, 0u, 1u}, -1, 0, false);
    }
    for (int col = 0; col < 8; ++col) {
        seq->npu_dma_wait(IT_ALL[col], S2MM, it_channel_0);
        seq->npu_dma_wait(IT_ALL[col], S2MM, it_channel_1);
    }
    seq->cmds2seq();
}

// CPU reference matmul over raw Q4_K blocks [slab][k][i] (for FLM_NB43_HOST=1 and NB43_NPU_PROBE=1).
inline void linear_q4k_chunk_cpu(const u8* w_blocks, const float* x, int L, int x_stride, int x_col_off,
                                 int k_blocks, float* y, int y_stride, int rows, bool accum = false) {
    const int P = rows / 32;
    const int cols = k_blocks * 256;
    nb43_pool::parallel_for(P, [&](int p) {
        const int slab = p / 2;
        const int ii = p & 1;
        for (int l = 0; l < L; ++l) {
            const float* xl = x + (size_t)l * x_stride + x_col_off;
            float acc[32] = {0};
            for (int k = 0; k < k_blocks; ++k) {
                const size_t d_blk = (size_t)slab * (size_t)(k_blocks * 2) + (size_t)k * 2 + (size_t)ii;
                const u8* b = w_blocks + d_blk * Q4K_BLOCK_BYTES;
                const u8* sc = b;
                const u8* mi = b + 256;
                const u8* qs = b + 512;
                const uint16_t* S = reinterpret_cast<const uint16_t*>(b + 4608);
                const uint16_t* M = reinterpret_cast<const uint16_t*>(b + 4672);
                const int c_base = k * 256;
                for (int g = 0; g < 8; ++g) {
                    const int c0 = c_base + g * 32;
                    float xsum = 0.f;
                    for (int cc = 0; cc < 32; ++cc) xsum += xl[c0 + cc];
                    for (int r = 0; r < 32; ++r) {
                        const float Sf = bf16_to_f32_scalar(S[r]);
                        const float Mf = bf16_to_f32_scalar(M[r]);
                        const float d = Sf * (float)sc[g * 32 + r];
                        const float dm = Mf * (float)mi[g * 32 + r];
                        const int br = r >> 1;
                        const int sh = (r & 1) * 4;
                        float dot = 0.f;
                        for (int cc = 0; cc < 32; ++cc) {
                            dot += xl[c0 + cc] * (float)((qs[(g * 32 + cc) * 16 + br] >> sh) & 0xF);
                        }
                        acc[r] += dot * d + xsum * dm;
                    }
                }
            }
            float* yl = y + (size_t)l * y_stride + (size_t)p * 32;
            if (accum) {
                for (int r = 0; r < 32; ++r) yl[r] += acc[r];
            } else {
                std::memcpy(yl, acc, 32 * sizeof(float));
            }
        }
    }, P >= 4);
}

}  // namespace nb43_q4k
