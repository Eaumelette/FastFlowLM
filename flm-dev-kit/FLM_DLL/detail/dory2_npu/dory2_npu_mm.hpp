// Copyright (c) 2026 dory2-flm contributors.
// Fused Q8_0 NPU GEMM sequence, packing, and CPU unit fallback for Dory 2.0.
// Targets prefill.xclbin from FLM_Xclbin/qwen3_speech_prefill_mm (dequant_mm_mix_bfp16,
// KERNEL_RNE_MASK=3 round-to-nearest-even on weights and outputs).
// Constants and gen_dequant_mm_mix match FLM_DLL/detail/qwen3_asr_npu/prefill/qwen3_asr_prefill_seq.hpp.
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
#include "dory2_thread_pool.hpp"

namespace dory2_mm {

// Core-local buffer addresses assigned by aie-assign-buffer-addresses
// (K_div_k_* and rtp_act_* of qwen3_speech_prefill_mm / dequant_mm_mix_bfp16).
static constexpr uint32_t CT_rtp_address_even_row  = 53760;
static constexpr uint32_t act_rtp_address_even_row = 53824;
static constexpr uint32_t CT_rtp_address_odd_row   = 61952;
static constexpr uint32_t act_rtp_address_odd_row  = 62016;

// Weight formats the cores decode (K_div_k[1])
static constexpr int MIX_FMT_Q4_1 = 0;
static constexpr int MIX_FMT_Q8_0 = 1;
static constexpr uint32_t MIX_Q41_BLOCK_BYTES = 5120;
static constexpr uint32_t MIX_Q80_BLOCK_BYTES = 8704;
static constexpr uint32_t MIX_UNIT_BYTES = 10240;
static constexpr uint32_t MIX_SLAB_ROWS = 64;
static constexpr uint32_t MIX_COLUMNS = 8;
static constexpr uint32_t MIX_CORE_ROWS = 4;
// Bytes of one bfp16ebs8 packet of X a core multiplies: 16 rows x 128 k
static constexpr uint32_t MIX_X_PACKET_BYTES = 16 * 128 * 9 / 8;

inline float bf16_to_f32_scalar(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    // Preserve NaN as quiet NaN
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    const uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + rounding) >> 16);
}

struct mix_band {
    size_t offset;
    uint32_t rows;
    int fmt;
};

inline uint32_t mix_slab_bytes(int fmt, uint32_t Din) {
    return 2 * Din / (fmt == MIX_FMT_Q4_1 ? 512 : 256) * MIX_UNIT_BYTES;
}

inline uint32_t mix_nb(uint32_t L, uint32_t Dout) {
    uint32_t nb = 8;
    while (nb > 1 && (Dout % (MIX_COLUMNS * MIX_SLAB_ROWS * nb) != 0 || L > MIX_CORE_ROWS * 128 / nb)) nb /= 2;
    return nb;
}

inline uint32_t mix_pass_rows(uint32_t nb) { return MIX_CORE_ROWS * 128 / nb; }

inline uint32_t mix_rows_padded(uint32_t L, uint32_t Dout) {
    const uint32_t m = mix_pass_rows(mix_nb(L, Dout));
    return (L + m - 1) / m * m;
}

inline size_t unit_bytes_q80(int rows, int cols) {
    assert(rows % 64 == 0 && cols % 256 == 0);
    return (size_t)(rows / 32) * (size_t)(cols / 256) * MIX_UNIT_BYTES;
}

inline size_t unit_bytes_q41(int rows, int cols) {
    assert(rows % 64 == 0 && cols % 512 == 0);
    return (size_t)(rows / 32) * (size_t)(cols / 512) * MIX_UNIT_BYTES;
}

inline size_t unit_bytes_fmt(int rows, int cols, int fmt) {
    return (fmt == MIX_FMT_Q4_1) ? unit_bytes_q41(rows, cols) : unit_bytes_q80(rows, cols);
}

/// Reorder Q8_0 32x256 blocks (8704 B, parallel_size=32, row-block major)
/// into 10240 B NPU units ordered per pair of 32-row blocks and per column block.
inline void pack_q80_units(u8* dst, const u8* src, int rows, int cols) {
    assert(rows % 64 == 0 && cols % 256 == 0);
    const int blocks_per_row = cols / 256;
    const int row_blocks = rows / 32;
    u8* d = dst;
    for (int r = 0; r < row_blocks; r += 2) {
        for (int u = 0; u < blocks_per_row; ++u) {
            for (int i = 0; i < 2; ++i, d += MIX_UNIT_BYTES) {
                const u8* s = src + ((size_t)(r + i) * blocks_per_row + (size_t)u) * MIX_Q80_BLOCK_BYTES;
                std::memcpy(d, s, MIX_Q80_BLOCK_BYTES);
                std::memset(d + MIX_Q80_BLOCK_BYTES, 0, MIX_UNIT_BYTES - MIX_Q80_BLOCK_BYTES);
            }
        }
    }
}

/// Re-quantize Q8_0 32x256 source blocks (row-block major, 8704 B each) directly into
/// MSE-optimal clipped Q4_1 10240 B NPU units (two 5120 B Q4_1 blocks per unit, plain
/// column major, matching cpu_mix.hpp and mix_core.h::_q41_block bit-for-bit).
inline void requant_q80_to_q41_mse_units(u8* dst, const u8* q8_src, int rows, int cols) {
    assert(rows % 64 == 0 && cols % 512 == 0);
    const int q8_blocks_per_row = cols / 256;
    const int units_per_row = cols / 512;
    const int n_slabs = rows / 64;
    static constexpr float shrinks[6] = {1.00f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f};
    dory2_pool::load_parallel_for(n_slabs, [&](int slab) {
        for (int u = 0; u < units_per_row; ++u) {
            for (int i = 0; i < 2; ++i) {
                const int rb = slab * 2 + i;
                u8* unit_dst = dst + ((size_t)slab * units_per_row * 2 + (size_t)u * 2 + (size_t)i) * MIX_UNIT_BYTES;
                for (int h = 0; h < 2; ++h) {
                    const int bc = 2 * u + h;
                    const u8* sblk = q8_src + ((size_t)rb * q8_blocks_per_row + (size_t)bc) * MIX_Q80_BLOCK_BYTES;
                    u8* dblk = unit_dst + (size_t)h * MIX_Q41_BLOCK_BYTES;
                    uint16_t* d_scales = reinterpret_cast<uint16_t*>(dblk);
                    uint16_t* d_mins = reinterpret_cast<uint16_t*>(dblk + 512);
                    u8* d_qs = dblk + 1024;
                    std::memset(d_qs, 0, 4096);
                    const uint16_t* s_scales = reinterpret_cast<const uint16_t*>(sblk);
                    const int8_t* s_qs = reinterpret_cast<const int8_t*>(sblk + 512);
                    for (int g = 0; g < 8; ++g) {
                        for (int r = 0; r < 32; ++r) {
                            const float sc = bf16_to_f32_scalar(s_scales[g * 32 + r]);
                            float v[32];
                            float lo = 1e30f, hi = -1e30f;
                            for (int t = 0; t < 32; ++t) {
                                const float val = (float)s_qs[(g * 32 + t) * 32 + r] * sc;
                                v[t] = val;
                                if (val < lo) lo = val;
                                if (val > hi) hi = val;
                            }
                            const float mid = 0.5f * (lo + hi);
                            const float half = 0.5f * (hi - lo);
                            uint16_t best_d16 = 0;
                            uint16_t best_m16 = f32_to_bf16_rne(lo);
                            uint8_t best_q[32];
                            if (half == 0.f) {
                                std::memset(best_q, 0, 32);
                            } else {
                                float best_mse = 1e30f;
                                uint8_t cand_q[32];
                                for (int si = 0; si < 6; ++si) {
                                    const float sh = shrinks[si];
                                    const float lo_s = mid - sh * half;
                                    const float hi_s = mid + sh * half;
                                    const uint16_t m16 = f32_to_bf16_rne(lo_s);
                                    const float m = bf16_to_f32_scalar(m16);
                                    const uint16_t d16 = f32_to_bf16_rne((hi_s - m) / 15.0f);
                                    const float d = bf16_to_f32_scalar(d16);
                                    const float inv_d = (d > 0.f) ? (1.f / d) : 0.f;
                                    float mse = 0.f;
                                    for (int t = 0; t < 32; ++t) {
                                        int q = (int)std::lrintf((v[t] - m) * inv_d);
                                        if (q < 0) q = 0;
                                        else if (q > 15) q = 15;
                                        cand_q[t] = (uint8_t)q;
                                        const float err = (m + d * (float)q) - v[t];
                                        mse += err * err;
                                    }
                                    if (mse < best_mse) {
                                        best_mse = mse;
                                        best_d16 = d16;
                                        best_m16 = m16;
                                        std::memcpy(best_q, cand_q, 32);
                                    }
                                }
                            }
                            d_scales[g * 32 + r] = best_d16;
                            d_mins[g * 32 + r] = best_m16;
                            const int byte_row = r >> 1;
                            const int shift = (r & 1) * 4;
                            for (int t = 0; t < 32; ++t) {
                                const int c = g * 32 + t;
                                d_qs[c * 16 + byte_row] |= (uint8_t)(best_q[t] << shift);
                            }
                        }
                    }
                }
            }
        }
    });
}

/// Y = X W^T for the mixed-precision weights of the decode layer, read in place.
/// Exact port of qwen3_asr_prefill_seq::gen_dequant_mm_mix.
inline void gen_dequant_mm_mix(npu_sequence* seq, const uint32_t L, const uint32_t Din,
                               const std::vector<mix_band>& bands,
                               const size_t weight_offset, const size_t out_offset) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    uint32_t Dout = 0;
    for (const mix_band& b : bands) Dout += b.rows;
    assert(Din % 512 == 0);

    const uint32_t nb = mix_nb(L, Dout);
    const uint32_t ms = 8 / nb;
    const uint32_t m_pass = mix_pass_rows(nb);
    const uint32_t n_pass = MIX_COLUMNS * MIX_SLAB_ROWS * nb;
    assert(Dout % n_pass == 0);
    const uint32_t M_passes = mix_rows_padded(L, Dout) / m_pass;
    const uint32_t N_passes = Dout / n_pass;
    const uint32_t k_rounds = Din / 512;
    const uint32_t x_block_bytes = k_rounds * 4 * ms * MIX_X_PACKET_BYTES;

    seq->clear_cmds();

    auto column_weights = [&](uint32_t np, uint32_t c, size_t& off, int& fmt) {
        uint32_t row0 = np * n_pass + c * MIX_SLAB_ROWS * nb;
        uint32_t band_row = 0;
        for (const mix_band& b : bands) {
            if (row0 < band_row + b.rows) {
                assert(row0 + MIX_SLAB_ROWS * nb <= band_row + b.rows);
                fmt = b.fmt;
                off = weight_offset + b.offset + (size_t)(row0 - band_row) / MIX_SLAB_ROWS * mix_slab_bytes(b.fmt, Din);
                return;
            }
            band_row += b.rows;
        }
        assert(false);
    };
    auto wait_pass = [&]() {
        for (uint32_t r = 0; r < MIX_CORE_ROWS; r++) {
            seq->npu_dma_wait(IT[r], S2MM, it_channel_0);
            seq->npu_dma_wait(IT[r + 4], S2MM, it_channel_0);
        }
    };

    int fmt_set[MIX_COLUMNS];
    for (uint32_t c = 0; c < MIX_COLUMNS; c++) fmt_set[c] = -1;
    int round = 0;
    for (uint32_t np = 0; np < N_passes; np++) {
        size_t w_off[MIX_COLUMNS];
        int fmt[MIX_COLUMNS];
        bool fmt_changed = false;
        for (uint32_t c = 0; c < MIX_COLUMNS; c++) {
            column_weights(np, c, w_off[c], fmt[c]);
            fmt_changed |= fmt[c] != fmt_set[c];
        }
        for (uint32_t mp = 0; mp < M_passes; mp++, round++) {
            const bool rewrite = mp == 0 && fmt_changed;
            if (rewrite && round > 0) wait_pass();
            if (rewrite) {
                for (uint32_t c = 0; c < MIX_COLUMNS; c++) {
                    for (int row = 2; row < 6; row++) {
                        npu_tiles tile = get_tile(row, c);
                        const uint32_t base = (row % 2 == 0) ? CT_rtp_address_even_row : CT_rtp_address_odd_row;
                        const uint32_t act = (row % 2 == 0) ? act_rtp_address_even_row : act_rtp_address_odd_row;
                        seq->rtp_write(tile, base, k_rounds);
                        seq->rtp_write(tile, base + 4, fmt[c]);
                        seq->rtp_write(tile, base + 8, nb);
                        seq->rtp_write(tile, act, 0);
                    }
                    fmt_set[c] = fmt[c];
                }
            }

            const int bd_offset = (round % 2) * 8;
            const npu_bd_id y_bd = npu_bd_id(0 + bd_offset);
            const npu_bd_id x_bd = npu_bd_id(1 + bd_offset);
            const npu_bd_id w_bd = npu_bd_id(2 + bd_offset);
            for (uint32_t c = 0; c < MIX_COLUMNS; c++) {
                seq->npu_dma_memcpy_nd(
                    sizeof(char), 2, MM2S, IT[c], w_bd, it_channel_1,
                    {0, 0, 0, (uint32_t)w_off[c]},
                    {1, 1, 1, nb * mix_slab_bytes(fmt[c], Din)},
                    {0, 0, 0, 1},
                    -1, 0, false, aggressive_cache
                );
            }
            for (uint32_t r = 0; r < MIX_CORE_ROWS; r++) {
                const size_t y0 = out_offset + (size_t)(mp * m_pass + r * 16 * ms) * Dout + np * n_pass;
                for (uint32_t h = 0; h < 2; h++) {
                    seq->npu_dma_memcpy_nd(
                        2, 0, S2MM, IT[r + 4 * h], y_bd, it_channel_0,
                        {0, 0, 0, (uint32_t)(y0 + h * 4 * nb * MIX_SLAB_ROWS)},
                        {nb, 16 * ms, 4, MIX_SLAB_ROWS},
                        {MIX_SLAB_ROWS, Dout, nb * MIX_SLAB_ROWS, 1},
                        -1, 0, true
                    );
                }
                seq->npu_dma_memcpy_nd(
                    1, 1, MM2S, IT[2 * r], x_bd, it_channel_0,
                    {0, 0, 0, (uint32_t)((size_t)(mp * MIX_CORE_ROWS + r) * x_block_bytes)},
                    {nb, 1, 1, x_block_bytes},
                    {0, 0, 0, 1},
                    -1, 0, false
                );
            }
            if (round > 0 && !rewrite) wait_pass();
        }
    }
    wait_pass();
    seq->cmds2seq();
}

#if defined(__AVX512F__)
/// Two bfp16ebs8 blocks (o0: lanes 0..7, o1: lanes 8..15), rounded to nearest even.
inline void encode2_avx512(__m512 f, uint8_t* o0, uint8_t* o1) {
    const __m512i one = _mm512_set1_epi32(1);
    __m512i u = _mm512_castps_si512(f);
    u = _mm512_srli_epi32(_mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF),
                          _mm512_and_si512(_mm512_srli_epi32(u, 16), one))), 16);
    const __m512i ex = _mm512_and_si512(_mm512_srli_epi32(u, 7), _mm512_set1_epi32(0xFF));
    const __m512i x1 = _mm512_set_epi32(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
    const __m512i x2 = _mm512_set_epi32(13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2);
    const __m512i x4 = _mm512_set_epi32(11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4);
    __m512i mx = _mm512_max_epi32(ex, _mm512_permutexvar_epi32(x1, ex));
    mx = _mm512_max_epi32(mx, _mm512_permutexvar_epi32(x2, mx));
    mx = _mm512_max_epi32(mx, _mm512_permutexvar_epi32(x4, mx));
    __m512i mag = _mm512_slli_epi32(_mm512_and_si512(u, _mm512_set1_epi32(0x7F)), 16);
    mag = _mm512_mask_or_epi32(mag, _mm512_test_epi32_mask(ex, ex), mag, _mm512_set1_epi32(0x800000));
    const __m512i s = _mm512_mask_sub_epi32(mag, _mm512_test_epi32_mask(u, _mm512_set1_epi32(0x8000)),
                                            _mm512_setzero_si512(), mag);
    const __m512i sh = _mm512_min_epi32(_mm512_sub_epi32(_mm512_add_epi32(mx, _mm512_set1_epi32(17)), ex),
                                        _mm512_set1_epi32(31));
    __m512i q = _mm512_srav_epi32(s, sh);
    const __m512i rem = _mm512_sub_epi32(s, _mm512_sllv_epi32(q, sh));
    const __m512i half = _mm512_sllv_epi32(one, _mm512_sub_epi32(sh, one));
    const __mmask16 up = _mm512_cmpgt_epi32_mask(rem, half) |
                         (_mm512_cmpeq_epi32_mask(rem, half) & _mm512_test_epi32_mask(q, one));
    q = _mm512_min_epi32(_mm512_mask_add_epi32(q, up, q, one), _mm512_set1_epi32(127));
    alignas(16) uint8_t qb[16], eb[16];
    _mm_store_si128((__m128i*)qb, _mm512_cvtepi32_epi8(q));
    _mm_store_si128((__m128i*)eb, _mm512_cvtepi32_epi8(mx));
    o0[0] = eb[0];
    std::memcpy(o0 + 1, qb, 8);
    o1[0] = eb[8];
    std::memcpy(o1 + 1, qb + 8, 8);
}
#else
inline void encode8_scalar(const float* f, uint8_t* out9) {
    uint32_t u[8];
    int32_t ex[8];
    int32_t mx = 0;
    for (int e = 0; e < 8; ++e) {
        uint32_t bits;
        std::memcpy(&bits, f + e, 4);
        bits = (bits + (0x7FFFu + ((bits >> 16) & 1u))) >> 16;
        u[e] = bits;
        ex[e] = (int32_t)((bits >> 7) & 0xFFu);
        if (ex[e] > mx) mx = ex[e];
    }
    out9[0] = (uint8_t)mx;
    for (int e = 0; e < 8; ++e) {
        int32_t mag = (int32_t)((u[e] & 0x7Fu) << 16);
        if (ex[e] != 0) mag |= 0x800000;
        int32_t s = (u[e] & 0x8000u) ? -mag : mag;
        int32_t sh = mx + 17 - ex[e];
        if (sh > 31) sh = 31;
        int32_t q = s >> sh;
        int32_t rem = s - (q << sh);
        int32_t half = 1 << (sh - 1);
        if (rem > half || (rem == half && (q & 1))) ++q;
        if (q > 127) q = 127;
        out9[1 + e] = (uint8_t)(int8_t)q;
    }
}
#endif

/// Pack float32 activations [rows][Din] into bfp16ebs8 (round-to-nearest-even) in the
/// layout expected by gen_dequant_mm_mix. Rows past `rows` up to `rows_padded` are zeroed.
/// Flattened single OpenMP loop (compatible with MSVC OpenMP 2.0, no collapse()).
inline void pack_x_rne(uint8_t* out, const float* x, int rows, uint32_t rows_padded,
                       uint32_t Din, uint32_t nb) {
    const uint32_t ms = 8 / nb;
    const uint32_t m_pass = mix_pass_rows(nb);
    const int k_rounds = (int)(Din / 512);
    const size_t round_bytes = (size_t)4 * ms * MIX_X_PACKET_BYTES;
    const int blocks = (int)(rows_padded / m_pass * MIX_CORE_ROWS);
    const int total = blocks * k_rounds;
    dory2_pool::parallel_for(total, [&](int bk) {
        const int b = bk / k_rounds;
        const int kr = bk % k_rounds;
        const uint32_t mp = (uint32_t)b / MIX_CORE_ROWS;
        const uint32_t r = (uint32_t)b % MIX_CORE_ROWS;
        uint8_t* p = out + ((size_t)b * k_rounds + kr) * round_bytes;
        for (uint32_t j = 0; j < 2; ++j) {
            for (uint32_t i = 0; i < ms; ++i) {
                const int r0 = (int)(mp * m_pass + r * 16 * ms + i * 16);
                if (r0 >= rows) {
                    std::memset(p, 0, 2 * 16 * 2 * 72);
                    p += 2 * 16 * 2 * 72;
                    continue;
                }
                for (uint32_t v = 0; v < 2; ++v) {
                    for (uint32_t kt = 0; kt < 16; ++kt) {
                        for (int z = 0; z < 2; ++z) {
                            const size_t k0 = (size_t)kr * 512 + j * 256 + v * 128 + kt * 8;
                            for (int row = r0 + z * 8; row < r0 + z * 8 + 8; row += 2, p += 18) {
#if defined(__AVX512F__)
                                const __m256 a = row < rows ? _mm256_loadu_ps(x + (size_t)row * Din + k0) : _mm256_setzero_ps();
                                const __m256 c = row + 1 < rows ? _mm256_loadu_ps(x + (size_t)(row + 1) * Din + k0) : _mm256_setzero_ps();
                                encode2_avx512(_mm512_insertf32x8(_mm512_castps256_ps512(a), c, 1), p, p + 9);
#else
                                float zeros[8] = {0};
                                encode8_scalar(row < rows ? x + (size_t)row * Din + k0 : zeros, p);
                                encode8_scalar(row + 1 < rows ? x + (size_t)(row + 1) * Din + k0 : zeros, p + 9);
#endif
                            }
                        }
                    }
                }
            }
        }
    });
}

/// Byte size of block b == 0 (the only block touched by pack_x_row0_rne for L == 1).
inline size_t pack_x_row0_sync_bytes(uint32_t Din, uint32_t nb) {
    const uint32_t ms = 8 / nb;
    return (size_t)(Din / 512) * 4 * ms * MIX_X_PACKET_BYTES;
}

/// Fast single-threaded L == 1 packer for a dedicated pre-zeroed decode X buffer.
/// Writes ONLY row 0 into b == 0; rows 1..rows_padded-1 remain zero on device.
inline void pack_x_row0_rne(uint8_t* out, const float* x, uint32_t Din, uint32_t nb) {
    const uint32_t ms = 8 / nb;
    const uint32_t k_rounds = Din / 512;
    const size_t round_bytes = (size_t)4 * ms * MIX_X_PACKET_BYTES;
    const size_t slice_stride = (size_t)ms * 4608;
    for (uint32_t kr = 0; kr < k_rounds; ++kr) {
        uint8_t* p_kr = out + (size_t)kr * round_bytes;
        const float* x_kr = x + (size_t)kr * 512;
        for (uint32_t j = 0; j < 2; ++j) {
            uint8_t* p_j = p_kr + (size_t)j * slice_stride;
            const float* x_j = x_kr + (size_t)j * 256;
            for (uint32_t v = 0; v < 2; ++v) {
                uint8_t* p_v = p_j + (size_t)v * 2304;
                const float* x_v = x_j + (size_t)v * 128;
                for (uint32_t kt = 0; kt < 16; kt += 2) {
                    uint8_t* o0 = p_v + (size_t)kt * 144;
                    uint8_t* o1 = o0 + 144;
#if defined(__AVX512F__)
                    const __m256 a = _mm256_loadu_ps(x_v + (size_t)kt * 8);
                    const __m256 c = _mm256_loadu_ps(x_v + (size_t)(kt + 1) * 8);
                    encode2_avx512(_mm512_insertf32x8(_mm512_castps256_ps512(a), c, 1), o0, o1);
#else
                    encode8_scalar(x_v + (size_t)kt * 8, o0);
                    encode8_scalar(x_v + (size_t)(kt + 1) * 8, o1);
#endif
                }
            }
        }
    }
}

/// Fast FP32 -> BF16 RNE conversion (AVX-512 16-wide with OpenMP for large buffers).
inline void f32_to_bf16_fast(const float* src, uint16_t* dst, int n) {
    auto convert_chunk = [&](int begin, int end) {
        int i = begin;
#if defined(__AVX512F__)
        const __m512i one = _mm512_set1_epi32(1);
        const __m512i bias = _mm512_set1_epi32(0x7FFF);
        const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
        const __m512i man_mask = _mm512_set1_epi32(0x007FFFFF);
        const __m512i qnan_bit = _mm512_set1_epi32(0x0040);
        for (; i + 16 <= end; i += 16) {
            const __m512i u = _mm512_castps_si512(_mm512_loadu_ps(src + i));
            const __m512i r = _mm512_add_epi32(bias, _mm512_and_si512(_mm512_srli_epi32(u, 16), one));
            __m512i b = _mm512_srli_epi32(_mm512_add_epi32(u, r), 16);
            const __mmask16 is_nan = _mm512_cmpeq_epi32_mask(_mm512_and_si512(u, exp_mask), exp_mask) &
                                     _mm512_test_epi32_mask(u, man_mask);
            if (is_nan) {
                b = _mm512_mask_or_epi32(b, is_nan, _mm512_srli_epi32(u, 16), qnan_bit);
            }
            _mm256_storeu_si256((__m256i*)(dst + i), _mm512_cvtepi32_epi16(b));
        }
#endif
        for (; i < end; ++i) dst[i] = f32_to_bf16_rne(src[i]);
    };
    if (n >= 32768) {
        const int n_chunks = (n + 16383) / 16384;
        dory2_pool::parallel_for(n_chunks, [&](int ci) {
            const int c0 = ci * 16384;
            convert_chunk(c0, std::min(c0 + 16384, n));
        });
    } else {
        convert_chunk(0, n);
    }
}

/// Fast BF16 -> FP32 conversion (AVX-512 16-wide with OpenMP for large buffers).
inline void bf16_to_f32_fast(const uint16_t* src, float* dst, int n) {
    if (n >= 32768) {
        const int n_chunks = (n + 16383) / 16384;
        dory2_pool::parallel_for(n_chunks, [&](int ci) {
            const int c0 = ci * 16384;
            const int end = std::min(c0 + 16384, n);
            int i = c0;
#if defined(__AVX512F__)
            for (; i + 16 <= end; i += 16) {
                const __m256i h = _mm256_loadu_si256((const __m256i*)(src + i));
                const __m512 f = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
                _mm512_storeu_ps(dst + i, f);
            }
#endif
            for (; i < end; ++i) {
                uint32_t u = (uint32_t)src[i] << 16;
                std::memcpy(dst + i, &u, 4);
            }
        });
    } else {
        int i = 0;
#if defined(__AVX512F__)
        for (; i + 16 <= n; i += 16) {
            const __m256i h = _mm256_loadu_si256((const __m256i*)(src + i));
            const __m512 f = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
            _mm512_storeu_ps(dst + i, f);
        }
#endif
        for (; i < n; ++i) {
            uint32_t u = (uint32_t)src[i] << 16;
            std::memcpy(dst + i, &u, 4);
        }
    }
}

/// Fast BF16 matrix-multiply y[L, R] = x[L, C] @ W[R, C]^T + bias[R] (bias may be nullptr).
/// Uses AVX-512 16-wide FMA; 4-row unroll for L == 1, 4-token tiling for L > 1.
inline void linear_bf16_avx512(const uint16_t* W, const float* bias,
                               const float* x, int L, int R, int C, float* y) {
    if (L == 1) {
        const int r4_end = (R / 4) * 4;
        const int n_grp = R / 4;
        dory2_pool::parallel_for(n_grp, [&](int g) {
            const int r = g * 4;
            const uint16_t* w0 = W + (size_t)(r + 0) * C;
            const uint16_t* w1 = W + (size_t)(r + 1) * C;
            const uint16_t* w2 = W + (size_t)(r + 2) * C;
            const uint16_t* w3 = W + (size_t)(r + 3) * C;
            int c = 0;
#if defined(__AVX512F__)
            __m512 a0 = _mm512_setzero_ps();
            __m512 a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps();
            __m512 a3 = _mm512_setzero_ps();
            for (; c + 16 <= C; c += 16) {
                const __m512 xv = _mm512_loadu_ps(x + c);
                a0 = _mm512_fmadd_ps(xv, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w0 + c))), 16)), a0);
                a1 = _mm512_fmadd_ps(xv, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w1 + c))), 16)), a1);
                a2 = _mm512_fmadd_ps(xv, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w2 + c))), 16)), a2);
                a3 = _mm512_fmadd_ps(xv, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w3 + c))), 16)), a3);
            }
            float s0 = _mm512_reduce_add_ps(a0);
            float s1 = _mm512_reduce_add_ps(a1);
            float s2 = _mm512_reduce_add_ps(a2);
            float s3 = _mm512_reduce_add_ps(a3);
#else
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#endif
            for (; c < C; ++c) {
                const float xv = x[c];
                uint32_t u0 = (uint32_t)w0[c] << 16, u1 = (uint32_t)w1[c] << 16;
                uint32_t u2 = (uint32_t)w2[c] << 16, u3 = (uint32_t)w3[c] << 16;
                float f0, f1, f2, f3;
                std::memcpy(&f0, &u0, 4); std::memcpy(&f1, &u1, 4);
                std::memcpy(&f2, &u2, 4); std::memcpy(&f3, &u3, 4);
                s0 += xv * f0; s1 += xv * f1; s2 += xv * f2; s3 += xv * f3;
            }
            if (bias) {
                s0 += bias[r + 0]; s1 += bias[r + 1]; s2 += bias[r + 2]; s3 += bias[r + 3];
            }
            y[r + 0] = s0; y[r + 1] = s1; y[r + 2] = s2; y[r + 3] = s3;
        }, (int64_t)R * C >= 2097152);
        for (int r = r4_end; r < R; ++r) {
            const uint16_t* row = W + (size_t)r * C;
            int c = 0;
#if defined(__AVX512F__)
            __m512 acc = _mm512_setzero_ps();
            for (; c + 16 <= C; c += 16) {
                const __m512 xv = _mm512_loadu_ps(x + c);
                const __m512 wv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(row + c))), 16));
                acc = _mm512_fmadd_ps(xv, wv, acc);
            }
            float s = _mm512_reduce_add_ps(acc);
#else
            float s = 0.f;
#endif
            for (; c < C; ++c) {
                uint32_t u = (uint32_t)row[c] << 16;
                float fv; std::memcpy(&fv, &u, 4);
                s += x[c] * fv;
            }
            if (bias) s += bias[r];
            y[r] = s;
        }
        return;
    }

    dory2_pool::parallel_for(R, [&](int r) {
        const uint16_t* row = W + (size_t)r * C;
        const float b = bias ? bias[r] : 0.f;
        int l = 0;
        for (; l + 4 <= L; l += 4) {
            const float* x0 = x + (size_t)(l + 0) * C;
            const float* x1 = x + (size_t)(l + 1) * C;
            const float* x2 = x + (size_t)(l + 2) * C;
            const float* x3 = x + (size_t)(l + 3) * C;
            int c = 0;
#if defined(__AVX512F__)
            __m512 a0 = _mm512_setzero_ps();
            __m512 a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps();
            __m512 a3 = _mm512_setzero_ps();
            for (; c + 16 <= C; c += 16) {
                const __m512 wv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(row + c))), 16));
                a0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x0 + c), a0);
                a1 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x1 + c), a1);
                a2 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x2 + c), a2);
                a3 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x3 + c), a3);
            }
            float s0 = _mm512_reduce_add_ps(a0);
            float s1 = _mm512_reduce_add_ps(a1);
            float s2 = _mm512_reduce_add_ps(a2);
            float s3 = _mm512_reduce_add_ps(a3);
#else
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#endif
            for (; c < C; ++c) {
                uint32_t u = (uint32_t)row[c] << 16;
                float fv; std::memcpy(&fv, &u, 4);
                s0 += fv * x0[c]; s1 += fv * x1[c]; s2 += fv * x2[c]; s3 += fv * x3[c];
            }
            y[(size_t)(l + 0) * R + r] = s0 + b;
            y[(size_t)(l + 1) * R + r] = s1 + b;
            y[(size_t)(l + 2) * R + r] = s2 + b;
            y[(size_t)(l + 3) * R + r] = s3 + b;
        }
        for (; l < L; ++l) {
            const float* xl = x + (size_t)l * C;
            int c = 0;
#if defined(__AVX512F__)
            __m512 acc = _mm512_setzero_ps();
            for (; c + 16 <= C; c += 16) {
                const __m512 wv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(row + c))), 16));
                acc = _mm512_fmadd_ps(wv, _mm512_loadu_ps(xl + c), acc);
            }
            float s = _mm512_reduce_add_ps(acc);
#else
            float s = 0.f;
#endif
            for (; c < C; ++c) {
                uint32_t u = (uint32_t)row[c] << 16;
                float fv; std::memcpy(&fv, &u, 4);
                s += fv * xl[c];
            }
            y[(size_t)l * R + r] = s + b;
        }
    }, (int64_t)L * R * C >= 524288);
}

/// CPU fallback reading directly from packed 10240 B Q8_0 unit buffers.
/// y[L, R] = x[L, C] @ W[R, C]^T (writes into y with stride y_stride starting at y_col_off).
inline void linear_q80_from_units_strided(const u8* units, const float* x, int L, int C,
                                          float* y, int R, int y_stride, int y_col_off) {
    const int P = R / 32;
    const int U = C / 256;
    dory2_pool::parallel_for(P, [&](int p) {
        const size_t pair_base = (size_t)(p / 2) * (size_t)U * 2;
        const size_t pair_idx = (size_t)(p & 1);
        for (int l0 = 0; l0 < L; l0 += 16) {
            const int lcnt = std::min(16, L - l0);
            float acc[16][32];
            for (int li = 0; li < lcnt; ++li) {
                for (int r = 0; r < 32; ++r) acc[li][r] = 0.f;
            }
            for (int u = 0; u < U; ++u) {
                const uint8_t* blk = units + (pair_base + (size_t)u * 2 + pair_idx) * MIX_UNIT_BYTES;
                const uint16_t* s16 = (const uint16_t*)blk;
                const int8_t* q = (const int8_t*)(blk + 512);
                for (int g = 0; g < 8; ++g) {
                    const int c0 = u * 256 + g * 32;
                    for (int r = 0; r < 32; ++r) {
                        const float sc = bf16_to_f32_scalar(s16[g * 32 + r]);
                        float dot[16] = {0};
                        for (int cc = 0; cc < 32; ++cc) {
                            const float qv = (float)q[(g * 32 + cc) * 32 + r];
                            const int c = c0 + cc;
                            for (int li = 0; li < lcnt; ++li) {
                                dot[li] += x[(size_t)(l0 + li) * C + c] * qv;
                            }
                        }
                        for (int li = 0; li < lcnt; ++li) acc[li][r] += dot[li] * sc;
                    }
                }
            }
            for (int li = 0; li < lcnt; ++li) {
                float* yr = y + (size_t)(l0 + li) * y_stride + y_col_off + (size_t)p * 32;
                for (int r = 0; r < 32; ++r) yr[r] = acc[li][r];
            }
        }
    });
}

inline void linear_q80_from_units(const u8* units, const float* x, int L, int C, float* y, int R) {
    linear_q80_from_units_strided(units, x, L, C, y, R, R, 0);
}

/// CPU fallback reading directly from packed 10240 B Q4_1 unit buffers.
/// y[L, R] = x[L, C] @ W[R, C]^T (writes into y with stride y_stride starting at y_col_off).
inline void linear_q41_from_units_strided(const u8* units, const float* x, int L, int C,
                                          float* y, int R, int y_stride, int y_col_off) {
    const int P = R / 32;
    const int U = C / 512;
    dory2_pool::parallel_for(P, [&](int p) {
        const size_t pair_base = (size_t)(p / 2) * (size_t)U * 2;
        const size_t pair_idx = (size_t)(p & 1);
        for (int l0 = 0; l0 < L; l0 += 16) {
            const int lcnt = std::min(16, L - l0);
            float acc[16][32];
            for (int li = 0; li < lcnt; ++li) {
                for (int r = 0; r < 32; ++r) acc[li][r] = 0.f;
            }
            for (int u = 0; u < U; ++u) {
                const uint8_t* unit = units + (pair_base + (size_t)u * 2 + pair_idx) * MIX_UNIT_BYTES;
                for (int h = 0; h < 2; ++h) {
                    const uint8_t* blk = unit + (size_t)h * MIX_Q41_BLOCK_BYTES;
                    const uint16_t* s16 = (const uint16_t*)blk;
                    const uint16_t* m16 = (const uint16_t*)(blk + 512);
                    const uint8_t* qs = blk + 1024;
                    for (int g = 0; g < 8; ++g) {
                        const int c0 = u * 512 + h * 256 + g * 32;
                        float xsum[16] = {0};
                        for (int cc = 0; cc < 32; ++cc) {
                            const int c = c0 + cc;
                            for (int li = 0; li < lcnt; ++li) xsum[li] += x[(size_t)(l0 + li) * C + c];
                        }
                        for (int r = 0; r < 32; ++r) {
                            const float sc = bf16_to_f32_scalar(s16[g * 32 + r]);
                            const float mn = bf16_to_f32_scalar(m16[g * 32 + r]);
                            const int byte_row = r >> 1;
                            const int shift = (r & 1) * 4;
                            float dot[16] = {0};
                            for (int cc = 0; cc < 32; ++cc) {
                                const float qv = (float)((qs[(g * 32 + cc) * 16 + byte_row] >> shift) & 0xF);
                                const int c = c0 + cc;
                                for (int li = 0; li < lcnt; ++li) {
                                    dot[li] += x[(size_t)(l0 + li) * C + c] * qv;
                                }
                            }
                            for (int li = 0; li < lcnt; ++li) acc[li][r] += dot[li] * sc + xsum[li] * mn;
                        }
                    }
                }
            }
            for (int li = 0; li < lcnt; ++li) {
                float* yr = y + (size_t)(l0 + li) * y_stride + y_col_off + (size_t)p * 32;
                for (int r = 0; r < 32; ++r) yr[r] = acc[li][r];
            }
        }
    });
}

inline void linear_q41_from_units(const u8* units, const float* x, int L, int C, float* y, int R) {
    linear_q41_from_units_strided(units, x, L, C, y, R, R, 0);
}

/// CPU fallback / reference reading mixed Q4_1 / Q8_0 bands directly from a packed BO.
inline void linear_mix_from_units(const u8* base, const std::vector<mix_band>& bands,
                                  const float* x, int L, int C, float* y) {
    int Dout = 0;
    for (const mix_band& b : bands) Dout += (int)b.rows;
    int col_off = 0;
    for (const mix_band& b : bands) {
        if (b.fmt == MIX_FMT_Q4_1) {
            linear_q41_from_units_strided(base + b.offset, x, L, C, y, (int)b.rows, Dout, col_off);
        } else {
            linear_q80_from_units_strided(base + b.offset, x, L, C, y, (int)b.rows, Dout, col_off);
        }
        col_off += (int)b.rows;
    }
}

// Core-local buffer address for rtp_cfg_* of dory2_mvm_mix.xclbin (all 32 tiles)
static constexpr uint32_t MVM_RTP_ADDR = 49152;
static constexpr uint32_t MVM_MAX_DIN = 12288;

/// Y = X W^T for M=1 decode using dory2_mvm_mix.xclbin (16 shim MM2S weight channels).
/// Exact same 10240 B mix_unit_t layout as prefill.xclbin (zero copy!).
/// Supports 1 or 2 contiguous row bands (e.g., GDP VKQ Q4_1 + Z Q8_0).
/// Kernel BO argument order: y_arg_id=0, x_arg_id=1, w_arg_id=2.
inline void gen_dory2_mvm_seq(npu_sequence* seq, uint32_t Din,
                              const std::vector<mix_band>& bands,
                              size_t weight_offset) {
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

    assert(bands.size() == 1 || bands.size() == 2);
    assert(Din % 512 == 0 && Din <= MVM_MAX_DIN);

    int32_t r0 = 0, u0 = 0, f0 = 0;
    int32_t r1 = 0, u1 = 0, f1 = 0;
    assert(bands[0].rows % M_PER_ROUND == 0);
    r0 = (int32_t)(bands[0].rows / M_PER_ROUND);
    f0 = bands[0].fmt;
    u0 = (int32_t)(Din / (f0 == MIX_FMT_Q4_1 ? 512u : 256u));
    if (bands.size() == 2) {
        assert(bands[1].rows % M_PER_ROUND == 0);
        r1 = (int32_t)(bands[1].rows / M_PER_ROUND);
        f1 = bands[1].fmt;
        u1 = (int32_t)(Din / (f1 == MIX_FMT_Q4_1 ? 512u : 256u));
    }
    const int32_t x_groups = (int32_t)(Din / 32u);
    const int total_rounds = r0 + r1;
    const int lookahead = std::min(LOOKAHEAD, total_rounds);

    seq->clear_cmds();

    // Write RTP config to all 32 cores (rows 2..5, cols 0..7)
    for (int col = 0; col < 8; ++col) {
        for (int row = 2; row < 6; ++row) {
            const npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, MVM_RTP_ADDR + 0,  (uint32_t)r0);
            seq->rtp_write(tile, MVM_RTP_ADDR + 4,  (uint32_t)u0);
            seq->rtp_write(tile, MVM_RTP_ADDR + 8,  (uint32_t)f0);
            seq->rtp_write(tile, MVM_RTP_ADDR + 12, (uint32_t)r1);
            seq->rtp_write(tile, MVM_RTP_ADDR + 16, (uint32_t)u1);
            seq->rtp_write(tile, MVM_RTP_ADDR + 20, (uint32_t)f1);
            seq->rtp_write(tile, MVM_RTP_ADDR + 24, (uint32_t)x_groups);
        }
    }

    // Broadcast X (always MVM_MAX_DIN bf16 words to satisfy core S2MM BD length)
    seq->npu_dma_memcpy_nd(
        sizeof(bf16), x_arg_id, MM2S, IT[0], npu_bd_id(bd_0), it_channel_0,
        {0, 0, 0, 0},
        {1, 1, 1, MVM_MAX_DIN},
        {0, 0, 0, 1},
        X_PKT_ID, 0, false, aggressive_cache
    );

    int r_global = 0;
    uint32_t y_row_base = 0;
    for (size_t bi = 0; bi < bands.size(); ++bi) {
        const mix_band& b = bands[bi];
        const uint32_t nr = b.rows / M_PER_ROUND;
        const uint32_t nu = Din / (b.fmt == MIX_FMT_Q4_1 ? 512u : 256u);
        // Each slab is 2 * nu * 10240 B = 2 * nu * 5120 bf16 words
        const size_t W_PER_STREAM = (size_t)2 * nu * (MIX_UNIT_BYTES / sizeof(bf16));
        const size_t W_PER_COL = 2 * W_PER_STREAM;
        const size_t W_PER_ROUND = 8 * W_PER_COL;
        const size_t w_band_bf16 = (weight_offset + b.offset) / sizeof(bf16);

        for (uint32_t rb = 0; rb < nr; ++rb, ++r_global) {
            const int bd_offset = (r_global % (LOOKAHEAD + 1)) * 3;
            const npu_bd_id bd_y  = npu_bd_id(bd_1 + bd_offset);
            const npu_bd_id bd_wa = npu_bd_id(bd_2 + bd_offset);
            const npu_bd_id bd_wb = npu_bd_id(bd_3 + bd_offset);

            for (size_t col = 0; col < 8; ++col) {
                const size_t w_col_off = w_band_bf16 + (size_t)rb * W_PER_ROUND + col * W_PER_COL;
                const uint32_t y_off = y_row_base + rb * M_PER_ROUND + (uint32_t)col * M_PER_COL;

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
                if (r_global >= lookahead) {
                    seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
                }
            }
        }
        y_row_base += b.rows;
    }

    for (size_t col = 0; col < 8; ++col) {
        for (int i = 0; i < lookahead; ++i) {
            seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
        }
    }

    seq->cmds2seq();
}

}  // namespace dory2_mm
