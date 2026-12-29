// Copyright (c) 2026 nanbeige43-flm contributors.
// Nanbeige4.3-3B Full-NPU Engine for FastFlowLM (XDNA2 Krackan, 15.6 GB Windows NPU RAM safe).
// Supports:
//   - Native zero-copy Q4_K weights + AWQ scaling (exact separate final_norm for loop0->loop1 vs lm_head)
//   - Zero-RTP M=1 decode (dory2_mvm_q4k.xclbin / nb43_mvm_q4k.xclbin)
//   - Zero-RTP M=8 verify & batched decode (dory2_mvm8_q4k.xclbin / nb43_mvm8_q4k.xclbin)
//   - Wide Q4_K prefill GEMM (dory2_prefill_q4k.xclbin / nb43_prefill_q4k.xclbin)
//   - FlashAttention prefill (dory2_attn_pf.xclbin GQA 1:3 x2 / nb43_attn_pf.xclbin GQA 1:6)
//   - Dynamic block KV cache (44 logical layers) with Q8_0 (default) or BF16 storage + trim-on-clear
//   - Prefix Slot Cache (flm_state_api v2, NBST) & Continuous Batching (flm_batch_api v2, up to 8 slots)
//   - Passive low-CPU thread pool (zero OpenMP / VCOMP140.DLL)
//   - Pure host CPU fallback via FLM_NB43_HOST=1
#include "models/nanbeige43/nanbeige43_npu.hpp"
#include "nb43_model_def.hpp"
#include "nb43_npu_q4k.hpp"
#include "nb43_df2.hpp"
#include "nb43_thread_pool.hpp"
#include "utils/utils.hpp"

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
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace {
using namespace nb43;
using nb43_q4k::bf16_to_f32_scalar;
using nb43_q4k::f32_to_bf16_rne;
using nb43_q4k::f32_to_bf16_fast;
using nb43_q4k::bf16_to_f32_fast;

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

#if defined(__AVX512F__)
inline __m512 load_bf16_16(const uint16_t* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), 16));
}
#endif

inline void rms_norm_inplace(float* x, int dim, const float* wt, float eps) {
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
        _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), vr), _mm512_loadu_ps(wt + i)));
    }
    for (; i < dim; ++i) x[i] = x[i] * r * wt[i];
#else
    for (int i = 0; i < dim; ++i) s += (double)x[i] * x[i];
    const float r = 1.f / std::sqrt((float)(s / (double)dim) + eps);
    for (int i = 0; i < dim; ++i) x[i] = x[i] * r * wt[i];
#endif
}

inline void rms_norm_copy(const float* src, float* dst, int dim, const float* wt, float eps) {
    double s = 0.0;
#if defined(__AVX512F__)
    __m512 vs = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= dim; i += 16) {
        const __m512 xv = _mm512_loadu_ps(src + i);
        vs = _mm512_fmadd_ps(xv, xv, vs);
    }
    s = (double)_mm512_reduce_add_ps(vs);
    for (; i < dim; ++i) s += (double)src[i] * src[i];
    const float r = 1.f / std::sqrt((float)(s / (double)dim) + eps);
    const __m512 vr = _mm512_set1_ps(r);
    i = 0;
    for (; i + 16 <= dim; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(src + i), vr), _mm512_loadu_ps(wt + i)));
    }
    for (; i < dim; ++i) dst[i] = src[i] * r * wt[i];
#else
    for (int i = 0; i < dim; ++i) s += (double)src[i] * src[i];
    const float r = 1.f / std::sqrt((float)(s / (double)dim) + eps);
    for (int i = 0; i < dim; ++i) dst[i] = src[i] * r * wt[i];
#endif
}

inline void vec_mul_inplace(float* x, const float* s, int n) {
    int i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(s + i)));
    }
#endif
    for (; i < n; ++i) x[i] *= s[i];
}

inline void vec_add_inplace(float* dst, const float* src, int n) {
    int i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_add_ps(_mm512_loadu_ps(dst + i), _mm512_loadu_ps(src + i)));
    }
#endif
    for (; i < n; ++i) dst[i] += src[i];
}

inline void quant_q80_head(const float* src, int8_t* q, uint16_t* sc_bf16) {
    // One head = 128 floats = 4 groups of 32
#if defined(__AVX512F__)
    const __m512 v_lo = _mm512_set1_ps(-127.0f);
    const __m512 v_hi = _mm512_set1_ps(127.0f);
    for (int g = 0; g < HEAD_DIM / 32; ++g) {
        const float* p = src + g * 32;
        const __m512 x0 = _mm512_loadu_ps(p);
        const __m512 x1 = _mm512_loadu_ps(p + 16);
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(x0), _mm512_abs_ps(x1)));
        const uint16_t d_bf = f32_to_bf16_rne(amax * (1.f / 127.f));
        sc_bf16[g] = d_bf;
        const float df = bf16_to_f32_scalar(d_bf);
        const __m512 vinv = _mm512_set1_ps(df > 0.f ? 1.f / df : 0.f);
        const __m512i q0 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(x0, vinv), v_lo), v_hi));
        const __m512i q1 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(x1, vinv), v_lo), v_hi));
        _mm_storeu_si128((__m128i*)(q + g * 32),      _mm512_cvtepi32_epi8(q0));
        _mm_storeu_si128((__m128i*)(q + g * 32 + 16), _mm512_cvtepi32_epi8(q1));
    }
#else
    for (int g = 0; g < HEAD_DIM / 32; ++g) {
        const float* p = src + g * 32;
        float amax = 0.f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(p[i]));
        const float d = amax / 127.f;
        const uint16_t d_bf = f32_to_bf16_rne(d);
        sc_bf16[g] = d_bf;
        const float df = bf16_to_f32_scalar(d_bf);
        const float inv = df > 0.f ? 1.f / df : 0.f;
        for (int i = 0; i < 32; ++i) {
            int v = (int)std::lrintf(p[i] * inv);
            q[g * 32 + i] = (int8_t)std::clamp(v, -127, 127);
        }
    }
#endif
}

inline void dequant_q80_head(const int8_t* q, const uint16_t* sc_bf16, float* dst) {
    for (int g = 0; g < HEAD_DIM / 32; ++g) {
        const float d = bf16_to_f32_scalar(sc_bf16[g]);
        const int8_t* qp = q + g * 32;
        float* dp = dst + g * 32;
#if defined(__AVX512F__)
        const __m512 vd = _mm512_set1_ps(d);
        _mm512_storeu_ps(dp, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)qp))), vd));
        _mm512_storeu_ps(dp + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(qp + 16)))), vd));
#else
        for (int i = 0; i < 32; ++i) dp[i] = (float)qp[i] * d;
#endif
    }
}

inline void dequant_q80_head_to_bf16(const int8_t* q, const uint16_t* sc_bf16, uint16_t* dst) {
    float tmp[HEAD_DIM];
    dequant_q80_head(q, sc_bf16, tmp);
    f32_to_bf16_fast(tmp, dst, HEAD_DIM);
}

inline void dequant_q80_4heads_to_bf16(const int8_t* q, const uint16_t* sc_bf16, uint16_t* dst) {
#if defined(__AVX512F__)
    const __m512i v_one  = _mm512_set1_epi32(1);
    const __m512i v_7fff = _mm512_set1_epi32(0x7FFFu);
    for (int g = 0; g < 16; ++g) { // 4 heads * 4 groups of 32
        const __m512 vd = _mm512_set1_ps(bf16_to_f32_scalar(sc_bf16[g]));
        const int8_t* qp = q + g * 32;
        __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)qp))), vd);
        __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(qp + 16)))), vd);
        __m512i u0 = _mm512_castps_si512(f0);
        __m512i u1 = _mm512_castps_si512(f1);
        u0 = _mm512_srli_epi32(_mm512_add_epi32(u0, _mm512_add_epi32(v_7fff, _mm512_and_si512(_mm512_srli_epi32(u0, 16), v_one))), 16);
        u1 = _mm512_srli_epi32(_mm512_add_epi32(u1, _mm512_add_epi32(v_7fff, _mm512_and_si512(_mm512_srli_epi32(u1, 16), v_one))), 16);
        _mm256_storeu_si256((__m256i*)(dst + g * 32),      _mm512_cvtepi32_epi16(u0));
        _mm256_storeu_si256((__m256i*)(dst + g * 32 + 16), _mm512_cvtepi32_epi16(u1));
    }
#else
    float tmp[512];
    for (int hk = 0; hk < 4; ++hk) dequant_q80_head(q + hk * 128, sc_bf16 + hk * 4, tmp + hk * 128);
    f32_to_bf16_fast(tmp, dst, 512);
#endif
}

// Symmetric packed Q4_0 per 32-element group (16 bytes):
// low nibble = (q[0..15] + 8) & 0xF, high nibble = ((q[16..31] + 8) & 0xF) << 4, q in [-7, 7].
inline void quant_q40_head(const float* src, uint8_t* q, uint16_t* sc_bf16) {
#if defined(__AVX512F__)
    const __m512 v_lo = _mm512_set1_ps(-7.0f);
    const __m512 v_hi = _mm512_set1_ps(7.0f);
    const __m512i v_8 = _mm512_set1_epi32(8);
    for (int g = 0; g < HEAD_DIM / 32; ++g) {
        const float* p = src + g * 32;
        const __m512 x0 = _mm512_loadu_ps(p);
        const __m512 x1 = _mm512_loadu_ps(p + 16);
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(x0), _mm512_abs_ps(x1)));
        const uint16_t d_bf = f32_to_bf16_rne(amax * (1.f / 7.f));
        sc_bf16[g] = d_bf;
        const float df = bf16_to_f32_scalar(d_bf);
        const __m512 vinv = _mm512_set1_ps(df > 0.f ? 1.f / df : 0.f);
        const __m512i q0 = _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(x0, vinv), v_lo), v_hi)), v_8);
        const __m512i q1 = _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(x1, vinv), v_lo), v_hi)), v_8);
        const __m512i packed = _mm512_or_si512(q0, _mm512_slli_epi32(q1, 4));
        _mm_storeu_si128((__m128i*)(q + g * 16), _mm512_cvtepi32_epi8(packed));
    }
#else
    for (int g = 0; g < HEAD_DIM / 32; ++g) {
        const float* p = src + g * 32;
        float amax = 0.f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(p[i]));
        const uint16_t d_bf = f32_to_bf16_rne(amax * (1.f / 7.f));
        sc_bf16[g] = d_bf;
        const float df = bf16_to_f32_scalar(d_bf);
        const float inv = df > 0.f ? 1.f / df : 0.f;
        for (int i = 0; i < 16; ++i) {
            const int v0 = std::clamp((int)std::lrintf(p[i] * inv), -7, 7) + 8;
            const int v1 = std::clamp((int)std::lrintf(p[i + 16] * inv), -7, 7) + 8;
            q[g * 16 + i] = (uint8_t)((v0 & 0xF) | ((v1 & 0xF) << 4));
        }
    }
#endif
}

inline void dequant_q40_head(const uint8_t* q, const uint16_t* sc_bf16, float* dst) {
#if defined(__AVX512F__)
    const __m512i v_mask = _mm512_set1_epi32(0x0F);
    const __m512i v_off  = _mm512_set1_epi32(8);
    for (int g = 0; g < HEAD_DIM / 32; ++g) {
        const __m512 vd = _mm512_set1_ps(bf16_to_f32_scalar(sc_bf16[g]));
        const __m512i w = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(q + g * 16)));
        _mm512_storeu_ps(dst + g * 32,      _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(w, v_mask), v_off)), vd));
        _mm512_storeu_ps(dst + g * 32 + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(w, 4),    v_off)), vd));
    }
#else
    for (int g = 0; g < HEAD_DIM / 32; ++g) {
        const float d = bf16_to_f32_scalar(sc_bf16[g]);
        const uint8_t* qp = q + g * 16;
        float* dp = dst + g * 32;
        for (int i = 0; i < 16; ++i) {
            dp[i]      = (float)((int)(qp[i] & 0xF) - 8) * d;
            dp[i + 16] = (float)((int)(qp[i] >> 4) - 8) * d;
        }
    }
#endif
}

inline void dequant_q40_4heads_to_bf16(const uint8_t* q, const uint16_t* sc_bf16, uint16_t* dst) {
#if defined(__AVX512F__)
    const __m512i v_mask = _mm512_set1_epi32(0x0F);
    const __m512i v_off  = _mm512_set1_epi32(8);
    const __m512i v_one  = _mm512_set1_epi32(1);
    const __m512i v_7fff = _mm512_set1_epi32(0x7FFFu);
    for (int g = 0; g < 16; ++g) { // 4 heads * 4 groups of 32
        const __m512 vd = _mm512_set1_ps(bf16_to_f32_scalar(sc_bf16[g]));
        const __m512i w = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(q + g * 16)));
        const __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(w, v_mask), v_off)), vd);
        const __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(w, 4),    v_off)), vd);
        __m512i u0 = _mm512_castps_si512(f0);
        __m512i u1 = _mm512_castps_si512(f1);
        u0 = _mm512_srli_epi32(_mm512_add_epi32(u0, _mm512_add_epi32(v_7fff, _mm512_and_si512(_mm512_srli_epi32(u0, 16), v_one))), 16);
        u1 = _mm512_srli_epi32(_mm512_add_epi32(u1, _mm512_add_epi32(v_7fff, _mm512_and_si512(_mm512_srli_epi32(u1, 16), v_one))), 16);
        _mm256_storeu_si256((__m256i*)(dst + g * 32),      _mm512_cvtepi32_epi16(u0));
        _mm256_storeu_si256((__m256i*)(dst + g * 32 + 16), _mm512_cvtepi32_epi16(u1));
    }
#else
    float tmp[512];
    for (int hk = 0; hk < 4; ++hk) dequant_q40_head(q + hk * 64, sc_bf16 + hk * 4, tmp + hk * 128);
    f32_to_bf16_fast(tmp, dst, 512);
#endif
}

inline float dot128_f32_q80(const float* q, const int8_t* kq, const uint16_t* ks) {
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (int g = 0; g < 4; ++g) {
        const float d = bf16_to_f32_scalar(ks[g]);
        const __m512 vd = _mm512_set1_ps(d);
        const int8_t* kp = kq + g * 32;
        const float* qp = q + g * 32;
        const __m512 k0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)kp)));
        const __m512 k1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(kp + 16))));
        __m512 sub = _mm512_fmadd_ps(_mm512_loadu_ps(qp), k0, _mm512_mul_ps(_mm512_loadu_ps(qp + 16), k1));
        acc = _mm512_fmadd_ps(sub, vd, acc);
    }
    return _mm512_reduce_add_ps(acc);
#else
    float acc = 0.f;
    for (int g = 0; g < 4; ++g) {
        const float d = bf16_to_f32_scalar(ks[g]);
        float s = 0.f;
        for (int i = 0; i < 32; ++i) s += q[g * 32 + i] * (float)kq[g * 32 + i];
        acc += s * d;
    }
    return acc;
#endif
}

inline void axpy128_q80(float* out, float w, const int8_t* vq, const uint16_t* vs) {
#if defined(__AVX512F__)
    for (int g = 0; g < 4; ++g) {
        const __m512 vw = _mm512_set1_ps(w * bf16_to_f32_scalar(vs[g]));
        const int8_t* vp = vq + g * 32;
        float* op = out + g * 32;
        const __m512 v0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)vp)));
        const __m512 v1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vp + 16))));
        _mm512_storeu_ps(op, _mm512_fmadd_ps(v0, vw, _mm512_loadu_ps(op)));
        _mm512_storeu_ps(op + 16, _mm512_fmadd_ps(v1, vw, _mm512_loadu_ps(op + 16)));
    }
#else
    for (int g = 0; g < 4; ++g) {
        const float wd = w * bf16_to_f32_scalar(vs[g]);
        for (int i = 0; i < 32; ++i) out[g * 32 + i] += wd * (float)vq[g * 32 + i];
    }
#endif
}

inline float cosine_sim(const float* a, const float* b, int n, int* nonfinite = nullptr) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    int nf = 0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { ++nf; continue; }
        dot += (double)a[i] * b[i];
        na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
    }
    if (nonfinite) *nonfinite = nf;
    if (na == 0.0 || nb == 0.0) return 0.f;
    return (float)(dot / (std::sqrt(na) * std::sqrt(nb)));
}

inline float max_abs_diff(const float* a, const float* b, int n) {
    float mx = 0.f;
    for (int i = 0; i < n; ++i) {
        if (std::isfinite(a[i]) && std::isfinite(b[i])) mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

inline float siluf(float x) { return x / (1.f + std::exp(-x)); }

#if defined(__AVX512F__)
// Accurate (~1e-7 rel error) AVX-512 exp(x) using Cody-Waite range reduction + degree-5 minimax poly
inline __m512 exp_ps_avx512(__m512 x) {
    const __m512 v_min = _mm512_set1_ps(-88.0f);
    const __m512 v_max = _mm512_set1_ps(88.0f);
    x = _mm512_min_ps(_mm512_max_ps(x, v_min), v_max);
    const __m512 v_log2e  = _mm512_set1_ps(1.4426950408889634f);
    const __m512 v_ln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 v_ln2_lo = _mm512_set1_ps(1.428606765330187e-6f);
    const __m512 k = _mm512_roundscale_ps(_mm512_mul_ps(x, v_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 r = _mm512_fnmadd_ps(k, v_ln2_lo, _mm512_fnmadd_ps(k, v_ln2_hi, x));
    // Horner degree-5 polynomial for exp(r) on [-ln2/2, ln2/2]
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    const __m512i ki = _mm512_add_epi32(_mm512_cvtps_epi32(k), _mm512_set1_epi32(127));
    const __m512 pow2 = _mm512_castsi512_ps(_mm512_slli_epi32(ki, 23));
    return _mm512_mul_ps(p, pow2);
}

inline __m512 silu_ps_avx512(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 denom = _mm512_add_ps(one, exp_ps_avx512(_mm512_sub_ps(_mm512_setzero_ps(), x)));
    return _mm512_div_ps(x, denom);
}
#endif

enum KvMode : int {
    KV_BF16 = 0,
    KV_Q8   = 1,
    KV_K8V4 = 2,
    KV_Q4   = 3,
};

inline const char* kv_mode_name(KvMode m) {
    switch (m) {
        case KV_BF16: return "bf16";
        case KV_Q8:   return "q8";
        case KV_K8V4: return "k8v4";
        case KV_Q4:   return "q4";
        default:      return "unknown";
    }
}

static constexpr int Q8_BLK_TOKS = 16;
static constexpr size_t Q8_HEAD_BLK_BYTES = 2176u; // 16*128 int8 (2048 B) + 16*4 bf16 (128 B)
static constexpr size_t Q8_PAIR_BLK_BYTES = 4352u; // 2 * 2176 B
static constexpr int SPARSE_PAGE_TOKS = 64;        // 4 x 16-tok Q8_0 blocks
static constexpr size_t SPARSE_PAGE_BYTES = 4u * Q8_PAIR_BLK_BYTES; // 17,408 B per (pair, kv_i)

inline size_t q8_bo_head_blk_off(int cap_blk, bool is_v, int hk, int blk) {
    const size_t pair = (size_t)(hk >> 1);
    const size_t h_in = (size_t)(hk & 1);
    return ((pair * 2u + (is_v ? 1u : 0u)) * (size_t)cap_blk + (size_t)blk) * Q8_PAIR_BLK_BYTES + h_in * Q8_HEAD_BLK_BYTES;
}
inline int8_t* q8_bo_q_ptr(uint8_t* base, int cap_blk, bool is_v, int hk, int pos) {
    return reinterpret_cast<int8_t*>(base + q8_bo_head_blk_off(cap_blk, is_v, hk, pos >> 4)) + (size_t)(pos & 15) * HEAD_DIM;
}
inline const int8_t* q8_bo_q_cptr(const uint8_t* base, int cap_blk, bool is_v, int hk, int pos) {
    return reinterpret_cast<const int8_t*>(base + q8_bo_head_blk_off(cap_blk, is_v, hk, pos >> 4)) + (size_t)(pos & 15) * HEAD_DIM;
}
inline uint16_t* q8_bo_sc_ptr(uint8_t* base, int cap_blk, bool is_v, int hk, int pos) {
    return reinterpret_cast<uint16_t*>(base + q8_bo_head_blk_off(cap_blk, is_v, hk, pos >> 4) + 2048u) + (size_t)(pos & 15) * 4u;
}
inline const uint16_t* q8_bo_sc_cptr(const uint8_t* base, int cap_blk, bool is_v, int hk, int pos) {
    return reinterpret_cast<const uint16_t*>(base + q8_bo_head_blk_off(cap_blk, is_v, hk, pos >> 4) + 2048u) + (size_t)(pos & 15) * 4u;
}

// Single shared Q8_0 XRT BO for nb43_attn_dec_q8.xclbin (zero duplicate KV memory!):
// layout: [4 pairs][2 (K/V)][cap/16][2 heads][2176 B]
struct Q8BOState {
    mutable buffer<uint8_t> bo;
    mutable int cap = 0; // always multiple of 64 (for Quest page summaries)
    mutable int synced_len = 0;
    mutable std::vector<uint16_t> page_kmin; // BF16 [cap/64][N_HEAD_KV][HEAD_DIM]
    mutable std::vector<uint16_t> page_kmax; // BF16 [cap/64][N_HEAD_KV][HEAD_DIM]
};

struct KVLayer {
    int cap = 0;
    // BF16 storage (KV_BF16)
    std::vector<uint16_t> k_bf16;
    std::vector<uint16_t> v_bf16;
    // Q8_0 storage (K in KV_Q8/KV_K8V4, V in KV_Q8) - unused when q8.cap > 0!
    std::vector<int8_t>   k_q8;
    std::vector<int8_t>   v_q8;
    // Packed Q4_0 storage (K in KV_Q4, V in KV_K8V4/KV_Q4): 64 B/head
    std::vector<uint8_t>  k_q4;
    std::vector<uint8_t>  v_q4;
    // Shared BF16 scales (4 per head = 1 per 32 elements) for Q8_0 & Q4_0 - unused when q8.cap > 0!
    std::vector<uint16_t> k_sc;
    std::vector<uint16_t> v_sc;
    // Single shared Q8_0 NPU BO (when use_npu_attn_dec_q8 && kv_mode == KV_Q8)
    Q8BOState q8;
    // Optional standalone NPU FlashDecoding BF16 cache: [4 pairs][2 (K/V)][dec_kv_cap][2][128]
    mutable buffer<bf16> dec_kv_bo;
    mutable int dec_kv_cap = 0;
    mutable int dec_kv_synced_len = 0;
};

struct PromptLookupIdx {
    static constexpr uint32_t PL_BITS = 16u;
    static constexpr uint32_t PL_MASK = (1u << PL_BITS) - 1u;
    std::vector<int32_t> head4; // 65536 * 4 B = 256 KB
    int lookup_indexed = 0;
    int lookup_cooldown = 0;
    void reset() {
        head4.clear();
        lookup_indexed = 0;
        lookup_cooldown = 0;
    }
};

struct SlotState {
    int ctx = 0;
    std::vector<KVLayer> kv; // size N_KV_LAYERS = 44
    std::vector<int> recent_tokens;
    PromptLookupIdx pl;
    bool has_ckpt = false;
    int ckpt_ctx = 0;
    // DFlash2 draft model per-slot state
    std::vector<nb43_df2::DF2KVLayer> df_kv; // size DF2_LAYERS = 5
    std::vector<Q8BOState> df_q8;            // size DF2_LAYERS = 5 (used when use_npu_attn_dec_q8)
    int df_kv_len = 0;
    std::vector<float> df_pending; // [n_pending * DF2_CTX_DIM]
    bool df_valid = false;
};

inline int df2_target_slot(int global_layer_idx) {
    for (int s = 0; s < nb43_df2::DF2_N_TGT; ++s) {
        if (nb43_df2::DF2_TARGET_LAYERS[s] == global_layer_idx) return s;
    }
    return -1;
}

} // namespace

struct nanbeige43_npu::Impl {
    int MAX_L = 32768;
    LM_Config cfg;
    npu_xclbin_manager* npu = nullptr;

    // Env / mode flags
    bool npu_active = false;
    KvMode kv_mode = KV_Q8;
    bool kv_q8 = true; // true for any quantized KV mode (legacy helper)
    bool use_npu_mvm = false;
    bool use_npu_mvm8 = false;
    bool use_npu_pf_q4k = false;
    bool use_pf_glu = false;
    bool gu_is_up_gate = false;
    bool use_npu_attn = false;
    bool has_nb43_mvm = false;   // Stage-2 zero-padding + FLAG_SWIGLU kernel detected
    bool has_nb43_mvm8 = false;  // Stage-2 zero-padding M=8 kernel detected
    bool has_nb43_attn = false;  // Stage-2 native GQA 1:6 FlashAttention detected
    int prefill_chunk = 512;
    int prefill_min_L = 25;
    int prefill_loops = 2;
    int prefill_tail = 1;
    int prefill_loops_min_L = 64;
    int prefill_l1_start = 0;   // layers [0..start-1] cloned from loop0 during prefill body
    int prefill_l1_end = N_LAYERS; // layers [end..21] cloned from loop0 during prefill body
    bool eval_loop0_only = false;  // NB43_EVAL_LOOP0=1: pure 1-loop inference (diagnostic)
    bool do_loop_diag = false;     // NB43_LOOP_DIAG=1: print per-layer K0/K1 V0/V1 cosines & loop0 top-5
    bool loop_diag_done = false;
    int attn_min_L = 128;
    bool use_npu_attn_dec = false;
    bool use_npu_attn_dec_q8 = false;
    bool use_npu_attn_dec_q8_s2 = false;
    int attn_dec_min_L = 2048;
    bool use_sparse_kv = true;
    int sparse_min_L = 4096;
    int sparse_budget = 3072;
    mutable Q8BOState sparse_q8;
    inline bool target_uses_q8_bo() const { return (use_npu_attn_dec_q8 || use_npu_attn_dec_q8_s2) && kv_mode == KV_Q8; }
    int max_batch_slots = 8;
    bool spec_enabled = true;
    bool df2_enabled = true;
    bool df2_stats_log = false;
    int df2_max_ctx = 81920;
    std::vector<float> df_pf_ctx_h, df_pf_qkv;
    nb43_df2::DF2Model df2;
    std::vector<float> df_chunk_cap;
    std::vector<float> df_verify_cap;
    std::vector<float> df_dyn_prep, df_dyn_fin;
    uint64_t df2_rounds = 0, df2_accepted = 0, df2_drafted = 0;
    double df2_draft_ms = 0.0, df2_verify_ms = 0.0;
    bool use_hybrid_lookup = true;
    bool df2_dense_attn = false;
    uint64_t lookup_rounds = 0, lookup_accepted = 0, lookup_drafted = 0;
    double lookup_verify_ms = 0.0;
    bool do_probe = false;
    bool do_xref = false;
    int profile_level = 0;
    bool loaded = false;

    // CPU weights
    std::vector<int8_t>   emb_q;       // [VOCAB, H]
    std::vector<uint16_t> emb_s;       // [VOCAB, H/32] bf16
    std::vector<float>    final_norm;  // [H] raw (used for loop 0->1 AND loop 1->lm_head)
    std::vector<float>    inv_s_lmh;   // [H] 1/s_lmhead (applied cleanly after loop 1 final_norm!)
    std::vector<float>    in_norm[N_LAYERS];     // folded with 1/s_qkv
    std::vector<float>    post_norm[N_LAYERS];   // folded with 1/s_gu
    std::vector<float>    inv_s_o[N_LAYERS];     // [QDIM]
    std::vector<float>    inv_s_down[N_LAYERS];  // [FF]

    // Host fallback copies of Q4_K weights (only kept when !npu_active)
    struct LayerCPU {
        std::vector<u8> qkv, o, gu, dn; // dn is exact 42 K-blocks
    };
    std::vector<LayerCPU> cpu_layers;
    std::vector<u8> cpu_lmh;

    // NPU resources
    npu_app_manager* mvm_mgr = nullptr;
    std::unique_ptr<npu_app> mvm_io_app;
    std::map<std::tuple<size_t, uint32_t, uint32_t, bool>, std::unique_ptr<npu_app>> mvm_apps;

    npu_app_manager* mvm8_mgr = nullptr;
    std::unique_ptr<npu_app> mvm8_io_app;
    std::map<std::tuple<size_t, uint32_t, uint32_t, bool>, std::unique_ptr<npu_app>> mvm8_apps;

    npu_app_manager* pf_mgr = nullptr;
    std::unique_ptr<npu_app> pf_io_app;
    std::map<std::tuple<size_t, uint32_t, uint32_t, uint32_t, uint32_t>, std::unique_ptr<npu_app>> pf_apps;
    std::map<std::tuple<int, int, int, uint32_t, uint32_t>, flm_rt::run> pf_runs;

    npu_app_manager* attn_mgr = nullptr;
    std::unique_ptr<npu_app> attn_io_app;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, std::unique_ptr<npu_app>> attn_apps;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, flm_rt::run> attn_runs;

    npu_app_manager* attn_dec_mgr = nullptr;
    std::unique_ptr<npu_app> attn_dec_io_app;
    buffer<bf16> attn_dec_o_bo; // 8 * 6 * 128 bf16 = 12 KB
    buffer<bf16> attn_dec_q_bo; // 8 * 8 * 128 bf16 = 16 KB (8x8 tiled)

    npu_app_manager* attn_dec_q8_mgr = nullptr;
    std::unique_ptr<npu_app> attn_dec_q8_io_app;
    buffer<bf16> attn_dec_q8_o_bo; // 8 * 8 * 6 * 128 bf16 = 96 KB
    buffer<bf16> attn_dec_q8_q_bo; // 8 * 8 * 8 * 128 bf16 = 128 KB
    mutable uint32_t last_q8_kv_len = 0, last_q8_start_pos = 0, last_q8_M = 0, last_q8_cap = 0;

    npu_app_manager* attn_dec_q8_s2_mgr = nullptr;
    std::unique_ptr<npu_app> attn_dec_q8_s2_io_app;
    buffer<bf16> attn_dec_q8_s2_o_bo; // 16 * 8 * 800 bf16 = 204,800 B
    buffer<u8>   attn_dec_q8_s2_q_bo; // 4 * 8 * 4352 B = 139,264 B
    mutable uint32_t last_q8s2_kv_len = 0, last_q8s2_M = 0, last_q8s2_cap = 0;
    mutable int32_t  last_q8s2_start_pos = 0;

    // Fixed BOs
    buffer<bf16> x_bo_m1;    // 4 * 3104 bf16
    buffer<bf16> y_bo_m1;    // max(VOCAB_PAD, 4 * QKV_DIM) bf16
    buffer<u8>   x_bo_m8;    // 4 * 57216 B
    buffer<bf16> y_bo_m8;    // 8 * VOCAB_PAD bf16
    buffer<bf16> x_bo_pf;    // 512 * 3072 bf16
    buffer<bf16> y_bo_pf;    // 512 * GU_DIM bf16
    buffer<bf16> attn_q_bo;  // 512 * 24 * 128 (or 48*128 for Stage-2 GQA 1:6)
    buffer<bf16> attn_y_bo;
    buffer<bf16> attn_kv_bo;
    int attn_kv_cap = 0;

    // Weight BOs (one BO per layer -> ~83 MB each; lm_head -> ~287 MB)
    struct LayerBO {
        buffer<u8> bo;
        size_t off_qkv = 0;
        size_t off_o = 0;
        size_t off_gu = 0;
        size_t off_dn = 0;
        int dn_k_blks[4] = {12, 12, 12, 12}; // {12,12,12,6} when has_nb43_mvm/mvm8!
        flm_rt::run mvm_qkv, mvm_o, mvm_gu, mvm_dn;
        flm_rt::run mvm8_qkv, mvm8_o, mvm8_gu, mvm8_dn;
    };
    std::vector<LayerBO> lw;
    buffer<u8> lmh_bo;
    flm_rt::run mvm_lmh, mvm8_lmh;

    // RoPE cache [rope_cap, HEAD_DIM]
    std::vector<float> rope_cos, rope_sin;
    int rope_cap = 0;

    // Active slots (slot 0 always present; slots 1..7 lazily allocated)
    std::vector<SlotState> slots;
    int cur_slot = 0;
    std::string last_batch_err;

    // Output logits buffer & speculation state
    buffer<bf16> out_logits;     // VOCAB bf16 (single token)
    std::vector<uint16_t> batch_logits; // 8 * VOCAB bf16
    std::vector<float> verify_logits;   // 8 * VOCAB float
    std::function<int(int, const float*, int)> spec_chooser;
    std::vector<int> eos_ids = {EOS_ID, EOT_ID, 2};
    uint64_t spec_drafted = 0, spec_accepted = 0, spec_rounds = 0;

    // Scratch buffers (allocated once / resized safely)
    std::vector<float> s_x, s_h, s_qkv, s_att, s_o, s_gu, s_mid, s_dn, sc_lh;
    std::vector<float> s_pf_tmp; // for multi-chunk prefill accumulation
    mutable std::vector<float> attn_scores_buf[N_HEAD_KV]; // pre-allocated per-KV-head score buffers (zero heap alloc!)

    // Profile accumulators
    double p_emb = 0, p_rms = 0, p_qkv = 0, p_attn = 0, p_o = 0, p_gu = 0, p_swiglu = 0, p_dn = 0, p_lmh = 0;
    int p_steps = 0;

    void ensure_rope(int need_len) {
        if (need_len <= rope_cap) return;
        int new_cap = std::max(need_len, rope_cap == 0 ? 4096 : rope_cap * 2);
        const int half = HEAD_DIM / 2;
        rope_cos.resize((size_t)new_cap * HEAD_DIM);
        rope_sin.resize((size_t)new_cap * HEAD_DIM);
        for (int p = rope_cap; p < new_cap; ++p) {
            float* cp = rope_cos.data() + (size_t)p * HEAD_DIM;
            float* sp = rope_sin.data() + (size_t)p * HEAD_DIM;
            for (int d = 0; d < half; ++d) {
                const float inv_f = std::pow(ROPE_THETA, -2.0f * (float)d / (float)HEAD_DIM);
                const float ang = (float)p * inv_f;
                const float c = std::cos(ang), s = std::sin(ang);
                cp[d] = cp[d + half] = c;
                sp[d] = sp[d + half] = s;
            }
        }
        rope_cap = new_cap;
    }

    void ensure_dec_kv_bo(KVLayer& kv, int need_len) const {
        if (!use_npu_attn_dec || !attn_dec_io_app || need_len <= kv.dec_kv_cap) return;
        const int block = 4096;
        int new_cap = ((std::max(need_len, block) + block - 1) / block) * block;
        new_cap = std::min(new_cap, MAX_L);
        if (new_cap < need_len) new_cap = need_len;
        const size_t new_half = (size_t)new_cap * 256u;
        buffer<bf16> new_bo = attn_dec_io_app->create_bo_buffer<bf16>((size_t)4u * 2u * new_half);
        if (kv.dec_kv_cap > 0) {
            const size_t old_half = (size_t)kv.dec_kv_cap * 256u;
            const uint16_t* src = reinterpret_cast<const uint16_t*>(kv.dec_kv_bo.data());
            uint16_t* dst = reinterpret_cast<uint16_t*>(new_bo.data());
            for (int pair = 0; pair < 4; ++pair) {
                for (int kv_i = 0; kv_i < 2; ++kv_i) {
                    const size_t s_off = ((size_t)pair * 2u + kv_i) * old_half;
                    const size_t d_off = ((size_t)pair * 2u + kv_i) * new_half;
                    std::memcpy(dst + d_off, src + s_off, old_half * sizeof(uint16_t));
                }
            }
        }
        kv.dec_kv_bo = std::move(new_bo);
        kv.dec_kv_cap = new_cap;
        kv.dec_kv_synced_len = 0;
    }

    void ensure_q8_bo(Q8BOState& q8, int need_len, int block = 4096) const {
        npu_app* q8_app = attn_dec_q8_io_app ? attn_dec_q8_io_app.get() : attn_dec_q8_s2_io_app.get();
        if ((!use_npu_attn_dec_q8 && !use_npu_attn_dec_q8_s2) || !q8_app || need_len <= q8.cap) return;
        const int max_l_pad = (MAX_L + 63) & ~63;
        const int blk_align = std::max(64, (block + 63) & ~63);
        int new_cap = ((std::max(need_len, blk_align) + blk_align - 1) / blk_align) * blk_align;
        new_cap = std::min(new_cap, max_l_pad);
        if (new_cap < need_len) new_cap = (need_len + 63) & ~63;
        const size_t new_blk = (size_t)(new_cap / 16);
        const size_t new_slice = new_blk * Q8_PAIR_BLK_BYTES;
        buffer<uint8_t> new_bo = q8_app->create_bo_buffer<uint8_t>((size_t)4u * 2u * new_slice);
        if (q8.cap > 0) {
            const size_t old_slice = (size_t)(q8.cap / 16) * Q8_PAIR_BLK_BYTES;
            const uint8_t* src = q8.bo.data();
            uint8_t* dst = new_bo.data();
            for (int pair = 0; pair < 4; ++pair) {
                for (int kv_i = 0; kv_i < 2; ++kv_i) {
                    const size_t s_off = ((size_t)pair * 2u + kv_i) * old_slice;
                    const size_t d_off = ((size_t)pair * 2u + kv_i) * new_slice;
                    std::memcpy(dst + d_off, src + s_off, old_slice);
                }
            }
        }
        q8.bo = std::move(new_bo);
        q8.cap = new_cap;
        q8.synced_len = 0;
        const size_t mm_sz = (size_t)(new_cap / SPARSE_PAGE_TOKS) * N_HEAD_KV * HEAD_DIM;
        if (q8.page_kmin.size() < mm_sz) q8.page_kmin.resize(mm_sz);
        if (q8.page_kmax.size() < mm_sz) q8.page_kmax.resize(mm_sz);
    }

    static inline void update_page_kminmax(const Q8BOState& q8, int pos, const float* k_row) {
        if (q8.page_kmin.empty() || pos < 0 || pos >= q8.cap) return;
        const size_t p_off = (size_t)(pos / SPARSE_PAGE_TOKS) * KDIM;
        uint16_t* pmin = q8.page_kmin.data() + p_off;
        uint16_t* pmax = q8.page_kmax.data() + p_off;
        if ((pos & (SPARSE_PAGE_TOKS - 1)) == 0) {
            f32_to_bf16_fast(k_row, pmin, KDIM);
            std::memcpy(pmax, pmin, (size_t)KDIM * sizeof(uint16_t));
            return;
        }
#if defined(__AVX512F__)
        const __m512i v_one  = _mm512_set1_epi32(1);
        const __m512i v_7fff = _mm512_set1_epi32(0x7FFFu);
        for (int i = 0; i < KDIM; i += 16) {
            const __m512 v = _mm512_loadu_ps(k_row + i);
            const __m512 mn = _mm512_min_ps(load_bf16_16(pmin + i), v);
            const __m512 mx = _mm512_max_ps(load_bf16_16(pmax + i), v);
            const __m512i mnu = _mm512_castps_si512(mn);
            const __m512i mxu = _mm512_castps_si512(mx);
            const __m256i mnb = _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_add_epi32(mnu, _mm512_add_epi32(v_7fff, _mm512_and_si512(_mm512_srli_epi32(mnu, 16), v_one))), 16));
            const __m256i mxb = _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_add_epi32(mxu, _mm512_add_epi32(v_7fff, _mm512_and_si512(_mm512_srli_epi32(mxu, 16), v_one))), 16));
            _mm256_storeu_si256((__m256i*)(pmin + i), mnb);
            _mm256_storeu_si256((__m256i*)(pmax + i), mxb);
        }
#else
        for (int i = 0; i < KDIM; ++i) {
            const float v = k_row[i];
            if (v < bf16_to_f32_scalar(pmin[i])) pmin[i] = f32_to_bf16_scalar(v);
            if (v > bf16_to_f32_scalar(pmax[i])) pmax[i] = f32_to_bf16_scalar(v);
        }
#endif
    }

    static inline void rebuild_page_kminmax_range(const Q8BOState& q8, int from_pos, int to_pos) {
        if (q8.cap <= 0 || q8.page_kmin.empty() || to_pos <= from_pos) return;
        const int p0 = std::max(0, from_pos / SPARSE_PAGE_TOKS);
        const int p1 = std::min(q8.cap / SPARSE_PAGE_TOKS, (to_pos + SPARSE_PAGE_TOKS - 1) / SPARSE_PAGE_TOKS);
        const uint8_t* base = q8.bo.data();
        const int cb = q8.cap / 16;
        alignas(64) float k_tmp[KDIM];
        for (int pg = p0; pg < p1; ++pg) {
            const int r_beg = pg * SPARSE_PAGE_TOKS;
            const int r_end = std::min(to_pos, r_beg + SPARSE_PAGE_TOKS);
            for (int r = r_beg; r < r_end; ++r) {
                for (int hk = 0; hk < N_HEAD_KV; ++hk) {
                    dequant_q80_head(q8_bo_q_cptr(base, cb, false, hk, r),
                                     q8_bo_sc_cptr(base, cb, false, hk, r),
                                     k_tmp + hk * HEAD_DIM);
                }
                update_page_kminmax(q8, r, k_tmp);
            }
        }
    }

    void ensure_kv_cap(KVLayer& kv, int need_len) const {
        if (target_uses_q8_bo()) {
            if (need_len > kv.q8.cap) {
                ensure_q8_bo(kv.q8, need_len, 4096);
                kv.cap = kv.q8.cap;
            }
            if (use_npu_attn_dec && need_len > kv.dec_kv_cap) ensure_dec_kv_bo(kv, need_len);
            return;
        }
        if (need_len <= kv.cap) {
            if (use_npu_attn_dec && need_len > kv.dec_kv_cap) ensure_dec_kv_bo(kv, need_len);
            return;
        }
        const int block = 1024;
        int new_cap = ((need_len + block - 1) / block) * block;
        new_cap = std::min(new_cap, MAX_L);
        if (new_cap < need_len) new_cap = need_len;
        const size_t q8_elems = (size_t)new_cap * N_HEAD_KV * HEAD_DIM;
        const size_t q4_elems = (size_t)new_cap * N_HEAD_KV * (HEAD_DIM / 2);
        const size_t s_elems  = (size_t)new_cap * N_HEAD_KV * (HEAD_DIM / 32);
        if (kv_mode == KV_BF16) {
            kv.k_bf16.resize(q8_elems);
            kv.v_bf16.resize(q8_elems);
        } else {
            if (kv_mode == KV_Q4) kv.k_q4.resize(q4_elems);
            else                  kv.k_q8.resize(q8_elems);
            if (kv_mode == KV_Q8) kv.v_q8.resize(q8_elems);
            else                  kv.v_q4.resize(q4_elems);
            kv.k_sc.resize(s_elems);
            kv.v_sc.resize(s_elems);
        }
        kv.cap = new_cap;
        if (use_npu_attn_dec) ensure_dec_kv_bo(kv, need_len);
    }

    void clear_slot_kv(SlotState& st) {
        st.ctx = 0;
        st.recent_tokens.clear();
        st.pl.reset();
        st.has_ckpt = false;
        st.ckpt_ctx = 0;
        st.df_kv_len = 0;
        st.df_pending.clear();
        st.df_valid = true;
        for (auto& dkv : st.df_kv) {
            if (dkv.cap > 4096) {
                dkv.k_q8.clear(); dkv.k_q8.shrink_to_fit();
                dkv.v_q8.clear(); dkv.v_q8.shrink_to_fit();
                dkv.k_sc.clear(); dkv.k_sc.shrink_to_fit();
                dkv.v_sc.clear(); dkv.v_sc.shrink_to_fit();
                dkv.cap = 0;
            }
        }
        for (auto& dq : st.df_q8) {
            dq.synced_len = 0;
            if (dq.cap > 8192) {
                dq.bo = buffer<uint8_t>();
                dq.page_kmin.clear(); dq.page_kmin.shrink_to_fit();
                dq.page_kmax.clear(); dq.page_kmax.shrink_to_fit();
                dq.cap = 0;
            }
        }
        for (auto& kv : st.kv) {
            kv.q8.synced_len = 0;
            kv.dec_kv_synced_len = 0;
            if (kv.q8.cap > 8192) {
                kv.q8.bo = buffer<uint8_t>();
                kv.q8.page_kmin.clear(); kv.q8.page_kmin.shrink_to_fit();
                kv.q8.page_kmax.clear(); kv.q8.page_kmax.shrink_to_fit();
                kv.q8.cap = 0;
                kv.cap = 0;
            }
            if (kv.dec_kv_cap > 8192) {
                kv.dec_kv_bo = buffer<bf16>();
                kv.dec_kv_cap = 0;
            }
            if (kv.cap > 8192) {
                kv.k_bf16.clear(); kv.k_bf16.shrink_to_fit();
                kv.v_bf16.clear(); kv.v_bf16.shrink_to_fit();
                kv.k_q8.clear();   kv.k_q8.shrink_to_fit();
                kv.v_q8.clear();   kv.v_q8.shrink_to_fit();
                kv.k_q4.clear();   kv.k_q4.shrink_to_fit();
                kv.v_q4.clear();   kv.v_q4.shrink_to_fit();
                kv.k_sc.clear();   kv.k_sc.shrink_to_fit();
                kv.v_sc.clear();   kv.v_sc.shrink_to_fit();
                kv.cap = 0;
            }
        }
    }

    void ensure_slot(int slot) {
        if ((int)slots.size() <= slot) slots.resize((size_t)slot + 1);
        if (slots[slot].kv.size() != (size_t)N_KV_LAYERS) slots[slot].kv.resize(N_KV_LAYERS);
        if (slots[slot].df_kv.size() != (size_t)nb43_df2::DF2_LAYERS) {
            slots[slot].df_kv.resize(nb43_df2::DF2_LAYERS);
            slots[slot].df_valid = true;
        }
        if (slots[slot].df_q8.size() != (size_t)nb43_df2::DF2_LAYERS) {
            slots[slot].df_q8.resize(nb43_df2::DF2_LAYERS);
        }
    }

    void ensure_scratch(int L) {
        if (s_x.size() < (size_t)L * H)        s_x.resize((size_t)L * H);
        if (s_h.size() < (size_t)L * H)        s_h.resize((size_t)L * H);
        if (s_qkv.size() < (size_t)L * QKV_DIM) s_qkv.resize((size_t)L * QKV_DIM);
        if (s_att.size() < (size_t)L * QDIM)   s_att.resize((size_t)L * QDIM);
        if (s_o.size() < (size_t)L * H)        s_o.resize((size_t)L * H);
        if (s_gu.size() < (size_t)L * GU_DIM)  s_gu.resize((size_t)L * GU_DIM);
        if (s_mid.size() < (size_t)L * FF)     s_mid.resize((size_t)L * FF);
        if (s_dn.size() < (size_t)L * H)       s_dn.resize((size_t)L * H);
        if (sc_lh.size() < (size_t)L * VOCAB_PAD) sc_lh.resize((size_t)L * VOCAB_PAD);
        if (s_pf_tmp.size() < (size_t)L * H)   s_pf_tmp.resize((size_t)L * H);
    }

    std::string resolve_xclbin_dir() const {
        if (const char* xd = std::getenv("NB43_XCLBIN_DIR"); xd && xd[0]) return std::string(xd);
        std::error_code ec;
        if (const char* fx = std::getenv("FLM_XCLBIN_PATH"); fx && fx[0]) {
            std::string cand = utils::path_join(std::string(fx), cfg.model_name);
            if (std::filesystem::is_directory(cand, ec)) return cand;
        }
        return utils::path_join(cfg.exec_path, "xclbins", cfg.model_name);
    }

    void init_npu() {
        const bool force_host = env_flag("FLM_NB43_HOST", false);
        if (const char* km = std::getenv("NB43_KV_MODE"); km && km[0]) {
            std::string s(km);
            std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char)std::tolower(c); });
            if (s == "bf16" || s == "fp16" || s == "f16") kv_mode = KV_BF16;
            else if (s == "k8v4" || s == "q8k_q4v")       kv_mode = KV_K8V4;
            else if (s == "q4" || s == "q4_0")            kv_mode = KV_Q4;
            else                                          kv_mode = KV_Q8;
        } else if (env_flag("NB43_KV_Q4", false)) {
            kv_mode = KV_Q4;
        } else {
            kv_mode = env_flag("NB43_KV_Q8", true) ? KV_Q8 : KV_BF16;
        }
        kv_q8 = (kv_mode != KV_BF16);
        prefill_chunk = std::clamp(env_int("NB43_PREFILL_CHUNK", 512), 64, 512);
        prefill_min_L = std::max(9, env_int("NB43_PREFILL_MIN_L", 25));
        // NB43_PREFILL_FAST preset: 0=exact 44/44 (default), 1=balanced 34/44 (+33%), 2=turbo 32/44 (+38%).
        // Explicit NB43_PREFILL_LOOPS / NB43_PREFILL_L1_START / NB43_PREFILL_L1_END always override.
        const int pf_fast = env_int("NB43_PREFILL_FAST", 0);
        int def_loops = 2, def_l1_start = 0, def_l1_end = N_LAYERS;
        if (pf_fast == 1)      { def_loops = 1; def_l1_start = 0; def_l1_end = 12; }
        else if (pf_fast >= 2) { def_loops = 1; def_l1_start = 0; def_l1_end = 10; }
        prefill_loops = std::clamp(env_int("NB43_PREFILL_LOOPS", def_loops), 1, 2);
        prefill_tail = std::clamp(env_int("NB43_PREFILL_TAIL", 1), 1, 128);
        prefill_loops_min_L = std::max(4, env_int("NB43_PREFILL_LOOPS_MIN_L", 64));
        prefill_l1_start = std::clamp(env_int("NB43_PREFILL_L1_START", def_l1_start), 0, N_LAYERS);
        prefill_l1_end   = std::clamp(env_int("NB43_PREFILL_L1_END", def_l1_end), prefill_l1_start, N_LAYERS);
        eval_loop0_only  = env_flag("NB43_EVAL_LOOP0", false);
        do_loop_diag     = env_flag("NB43_LOOP_DIAG", false);
        attn_min_L = std::max(128, env_int("NB43_NPU_ATTN_MIN_L", 128));
        attn_dec_min_L = std::max(16, env_int("NB43_NPU_ATTN_DEC_MIN_L", 1024));
        use_sparse_kv  = env_flag("NB43_SPARSE_KV", true);
        sparse_min_L   = std::max(512, env_int("NB43_SPARSE_MIN_L", 4096));
        sparse_budget  = std::max(1024, (env_int("NB43_SPARSE_BUDGET", 3072) + 63) & ~63);
        max_batch_slots = std::clamp(env_int("NB43_BATCH", 8), 1, 8);
        spec_enabled = env_flag("NB43_SPEC", true) && !env_flag("FLM_DISABLE_SPECULATION", false);
        df2_enabled = env_flag("NB43_DFLASH2", true);
        df2_stats_log = env_flag("NB43_DFLASH2_STATS", false);
        df2_max_ctx = std::max(256, env_int("NB43_DFLASH2_MAX_CTX", 81920));
        use_hybrid_lookup = env_flag("NB43_HYBRID_LOOKUP", false);
        df2_dense_attn = env_flag("NB43_DF2_DENSE_ATTN", false);
        do_probe = env_flag("NB43_NPU_PROBE", false);
        do_xref = env_flag("NB43_XREF", false);
        profile_level = env_int("NB43_PROFILE", 0);

        if (force_host || !npu) {
            std::fprintf(stderr, "[nb43] Running in pure CPU host mode (kv=%s threads=%d)\n",
                         kv_mode_name(kv_mode), nb43_pool::global_pool().num_threads());
            return;
        }

        const std::string dir = resolve_xclbin_dir();
        std::error_code ec;
        auto pick = [&](const char* preferred, const char* fallback, bool& used_pref) -> std::string {
            const std::string p1 = utils::path_join(dir, preferred);
            if (std::filesystem::is_regular_file(p1, ec)) { used_pref = true; return p1; }
            used_pref = false;
            const std::string p2 = utils::path_join(dir, fallback);
            if (std::filesystem::is_regular_file(p2, ec)) return p2;
            return "";
        };

        const std::string mvm_path  = pick("nb43_mvm_q4k.xclbin",  "dory2_mvm_q4k.xclbin",  has_nb43_mvm);
        const std::string mvm8_path = pick("nb43_mvm8_q4k.xclbin", "dory2_mvm8_q4k.xclbin", has_nb43_mvm8);
        bool has_nb43_pf = false;
        const std::string pf_path   = pick("nb43_prefill_q4k.xclbin", "dory2_prefill_q4k.xclbin", has_nb43_pf);
        const std::string attn_path = pick("nb43_attn_pf.xclbin",  "dory2_attn_pf.xclbin",  has_nb43_attn);
        bool has_nb43_attn_dec = false;
        const std::string attn_dec_path = pick("nb43_attn_dec.xclbin", "nb43_attn_dec.xclbin", has_nb43_attn_dec);
        bool has_nb43_attn_dec_q8 = false;
        const std::string attn_dec_q8_path = pick("nb43_attn_dec_q8.xclbin", "nb43_attn_dec_q8.xclbin", has_nb43_attn_dec_q8);
        bool has_nb43_attn_dec_q8_s2 = false;
        const std::string attn_dec_q8_s2_path = pick("nb43_attn_dec_q8_s2.xclbin", "nb43_attn_dec_q8_s2.xclbin", has_nb43_attn_dec_q8_s2);

        if (mvm_path.empty()) {
            std::fprintf(stderr, "[nb43-npu] No M=1 Q4_K xclbin found in %s -> falling back to CPU host\n", dir.c_str());
            return;
        }

        std::fprintf(stderr, "[nb43-npu] Registering M=1: %s (custom=%d)\n", mvm_path.c_str(), (int)has_nb43_mvm);
        mvm_mgr = npu->register_xclbin(mvm_path);
        if (!mvm_mgr) throw std::runtime_error("nb43_npu: failed to register " + mvm_path);
        mvm_io_app = std::make_unique<npu_app>(mvm_mgr->create_app());
        x_bo_m1 = mvm_io_app->create_bo_buffer<bf16>((size_t)4 * nb43::Q4K_M1_X_BF16);
        y_bo_m1 = mvm_io_app->create_bo_buffer<bf16>((size_t)std::max(VOCAB_PAD, 4 * QKV_DIM));
        use_npu_mvm = true;
        npu_active = true;

        if (!mvm8_path.empty() && env_flag("NB43_NPU_MVM8", true)) {
            std::fprintf(stderr, "[nb43-npu] Registering M=8: %s (custom=%d)\n", mvm8_path.c_str(), (int)has_nb43_mvm8);
            mvm8_mgr = npu->register_xclbin(mvm8_path);
            if (mvm8_mgr) {
                mvm8_io_app = std::make_unique<npu_app>(mvm8_mgr->create_app());
                x_bo_m8 = mvm8_io_app->create_bo_buffer<u8>((size_t)4 * nb43_q4k::Q4K_M8_CHUNK_BYTES);
                y_bo_m8 = mvm8_io_app->create_bo_buffer<bf16>((size_t)8 * VOCAB_PAD);
                use_npu_mvm8 = true;
            }
        }

        if (!pf_path.empty() && env_flag("NB43_NPU_PREFILL_Q4K", true)) {
            std::fprintf(stderr, "[nb43-npu] Registering Prefill Q4_K: %s\n", pf_path.c_str());
            pf_mgr = npu->register_xclbin(pf_path);
            if (pf_mgr) {
                pf_io_app = std::make_unique<npu_app>(pf_mgr->create_app());
                x_bo_pf = pf_io_app->create_bo_buffer<bf16>((size_t)512 * H);
                y_bo_pf = pf_io_app->create_bo_buffer<bf16>((size_t)512 * GU_DIM);
                use_npu_pf_q4k = true;
                use_pf_glu = env_flag("NB43_PF_GLU", true);
            }
        }

        if (!attn_path.empty() && env_flag("NB43_NPU_ATTN", true)) {
            std::fprintf(stderr, "[nb43-npu] Registering FlashAttn: %s (gqa16=%d min_L=%d)\n",
                         attn_path.c_str(), (int)has_nb43_attn, attn_min_L);
            attn_mgr = npu->register_xclbin(attn_path);
            if (attn_mgr) {
                attn_io_app = std::make_unique<npu_app>(attn_mgr->create_app());
                attn_q_bo = attn_io_app->create_bo_buffer<bf16>((size_t)512 * N_HEAD * HEAD_DIM);
                attn_y_bo = attn_io_app->create_bo_buffer<bf16>((size_t)512 * N_HEAD * HEAD_DIM);
                attn_kv_cap = 2048;
                attn_kv_bo = attn_io_app->create_bo_buffer<bf16>((size_t)attn_kv_cap * 2048u);
                use_npu_attn = true;
            }
        }

        if (!attn_dec_path.empty() && env_flag("NB43_NPU_ATTN_DEC", false)) {
            std::fprintf(stderr, "[nb43-npu] Registering FlashDecoding: %s (min_L=%d)\n", attn_dec_path.c_str(), attn_dec_min_L);
            attn_dec_mgr = npu->register_xclbin(attn_dec_path);
            if (attn_dec_mgr) {
                attn_dec_io_app = std::make_unique<npu_app>(attn_dec_mgr->create_app());
                attn_dec_o_bo = attn_dec_io_app->create_bo_buffer<bf16>((size_t)8 * 6 * HEAD_DIM);
                attn_dec_q_bo = attn_dec_io_app->create_bo_buffer<bf16>((size_t)8 * 8 * HEAD_DIM);
                use_npu_attn_dec = true;
            }
        }

        if (!attn_dec_q8_path.empty() && env_flag("NB43_NPU_ATTN_DEC_Q8", true)) {
            std::fprintf(stderr, "[nb43-npu] Registering FlashDecoding Q8_0 (M=1..8): %s (min_L=%d)\n", attn_dec_q8_path.c_str(), attn_dec_min_L);
            attn_dec_q8_mgr = npu->register_xclbin(attn_dec_q8_path);
            if (attn_dec_q8_mgr) {
                attn_dec_q8_io_app = std::make_unique<npu_app>(attn_dec_q8_mgr->create_app());
                attn_dec_q8_o_bo = attn_dec_q8_io_app->create_bo_buffer<bf16>((size_t)8 * 8 * 6 * HEAD_DIM);
                attn_dec_q8_q_bo = attn_dec_q8_io_app->create_bo_buffer<bf16>((size_t)8 * 8 * 8 * HEAD_DIM);
                use_npu_attn_dec_q8 = true;
            }
        }

        if (!attn_dec_q8_s2_path.empty() && env_flag("NB43_NPU_ATTN_DEC_Q8_S2", true)) {
            std::fprintf(stderr, "[nb43-npu] Registering FlashDecoding Q8_0 Split-KV x2 (32/32 tiles, M=1..8): %s\n", attn_dec_q8_s2_path.c_str());
            attn_dec_q8_s2_mgr = npu->register_xclbin(attn_dec_q8_s2_path);
            if (attn_dec_q8_s2_mgr) {
                attn_dec_q8_s2_io_app = std::make_unique<npu_app>(attn_dec_q8_s2_mgr->create_app());
                attn_dec_q8_s2_o_bo = attn_dec_q8_s2_io_app->create_bo_buffer<bf16>((size_t)16 * 8 * 800);
                attn_dec_q8_s2_q_bo = attn_dec_q8_s2_io_app->create_bo_buffer<u8>((size_t)4 * 8 * Q8_PAIR_BLK_BYTES);
                use_npu_attn_dec_q8_s2 = true;
                if (!attn_dec_q8_io_app) {
                    // ensure_q8_bo allocates off attn_dec_q8_io_app if present, fallback handled in ensure_q8_bo
                }
            }
        }

        std::fprintf(stderr, "[nb43-npu] Init OK: kv=%s mvm=%d mvm8=%d pf=%d pf_glu=%d pf_loops=%d(tail=%d,minL=%d,l1=%d..%d) attn=%d (gqa16=%d) attn_dec=%d attn_dec_q8=%d attn_dec_q8_s2=%d sparse=%d(minL=%d,budget=%d) hybrid_lookup=%d df2_dense=%d threads=%d batch=%d spec=%d\n",
                     kv_mode_name(kv_mode), (int)use_npu_mvm, (int)use_npu_mvm8, (int)use_npu_pf_q4k,
                     (int)use_pf_glu, prefill_loops, prefill_tail, prefill_loops_min_L, prefill_l1_start, prefill_l1_end,
                     (int)use_npu_attn, (int)has_nb43_attn, (int)use_npu_attn_dec, (int)use_npu_attn_dec_q8, (int)use_npu_attn_dec_q8_s2,
                     (int)use_sparse_kv, sparse_min_L, sparse_budget,
                     (int)use_hybrid_lookup, (int)df2_dense_attn,
                     nb43_pool::global_pool().num_threads(), max_batch_slots, (int)spec_enabled);
    }

    void ensure_attn_kv_bo(int need_len) {
        if (need_len <= attn_kv_cap) return;
        int new_cap = ((need_len + 1023) / 1024) * 1024;
        attn_kv_bo = attn_io_app->create_bo_buffer<bf16>((size_t)new_cap * 2048u);
        attn_kv_cap = new_cap;
        attn_apps.clear();
        attn_runs.clear();
    }

    void load_f32_vec(Q4NX& q4nx, const std::string& name, std::vector<float>& dst, int n) {
        bytes raw;
        std::string dt = q4nx.load_weights(raw, name);
        dst.resize((size_t)n);
        if (dt == "F32") {
            std::memcpy(dst.data(), raw.data(), (size_t)n * 4);
        } else if (dt == "BF16") {
            bf16_to_f32_fast(reinterpret_cast<const uint16_t*>(raw.data()), dst.data(), n);
        } else {
            throw std::runtime_error("nb43: unexpected dtype " + dt + " for " + name);
        }
    }

    // Load a disk down_proj (exact 12+12+12+6 K-blocks) into either exact or padded destination.
    static void unpack_down_proj(const bytes& disk, u8* dst, bool pad_last_to_12) {
        const size_t c_full = q4k_chunk_bytes(H, 12);
        const size_t c_half = q4k_chunk_bytes(H, 6);
        // Chunks 0, 1, 2 are identical (12 K-blocks each)
        std::memcpy(dst, disk.data(), 3u * c_full);
        const u8* src3 = disk.data() + 3u * c_full;
        u8* dst3 = dst + 3u * c_full;
        if (!pad_last_to_12) {
            std::memcpy(dst3, src3, c_half);
            return;
        }
        // Pad each slab's trailing 6 K-blocks with zero blocks (d=0 -> zero contribution)
        const int n_slabs = H / 64; // 48
        const size_t src_slab = 6u * 2u * Q4K_BLOCK_BYTES;
        const size_t dst_slab = 12u * 2u * Q4K_BLOCK_BYTES;
        for (int s = 0; s < n_slabs; ++s) {
            std::memcpy(dst3 + (size_t)s * dst_slab, src3 + (size_t)s * src_slab, src_slab);
            std::memset(dst3 + (size_t)s * dst_slab + src_slab, 0, src_slab);
        }
    }

    void load_weights(Q4NX& q4nx) {
        auto t0 = std::chrono::steady_clock::now();
        // 1. Embeddings (Q8_0)
        {
            bytes rq, rs;
            q4nx.load_weights(rq, "model.embed_tokens.q");
            q4nx.load_weights(rs, "model.embed_tokens.s");
            emb_q.resize(rq.size());
            std::memcpy(emb_q.data(), rq.data(), rq.size());
            emb_s.resize(rs.size() / 2);
            std::memcpy(emb_s.data(), rs.data(), rs.size());
        }
        // 2. Final norm (raw BF16 -> FP32) + lm_head inv AWQ scale (kept separate!)
        load_f32_vec(q4nx, "model.norm.weight", final_norm, H);
        {
            std::vector<float> sc_lh_tmp;
            load_f32_vec(q4nx, "lm_head.awq_s", sc_lh_tmp, H);
            inv_s_lmh.resize(H);
            for (int i = 0; i < H; ++i) inv_s_lmh[i] = 1.f / sc_lh_tmp[i];
        }

        // 3. Per-layer weights & norms
        const bool pad_dn = npu_active && !(has_nb43_mvm && (!use_npu_mvm8 || has_nb43_mvm8));
        if (npu_active) lw.resize(N_LAYERS);
        else cpu_layers.resize(N_LAYERS);

        size_t total_bo = 0;
        const size_t sz_qkv = q4k_chunk_bytes(QKV_DIM, 12);
        const size_t sz_o   = q4k_chunk_bytes(H, 12) * 2u;
        const size_t sz_gu  = q4k_chunk_bytes(GU_DIM, 12);
        const size_t sz_dn  = pad_dn ? down_proj_padded_bytes() : down_proj_disk_bytes();

        for (int i = 0; i < N_LAYERS; ++i) {
            std::vector<float> s_qkv, s_o, s_gu, s_dn;
            load_f32_vec(q4nx, L(i, "input_layernorm.weight"), in_norm[i], H);
            load_f32_vec(q4nx, L(i, "post_attention_layernorm.weight"), post_norm[i], H);
            load_f32_vec(q4nx, L(i, "qkv_proj.awq_s"), s_qkv, H);
            load_f32_vec(q4nx, L(i, "o_proj.awq_s"), s_o, QDIM);
            load_f32_vec(q4nx, L(i, "gate_up_proj.awq_s"), s_gu, H);
            load_f32_vec(q4nx, L(i, "down_proj.awq_s"), s_dn, FF);

            // Fold 1/s_qkv into input_layernorm and 1/s_gu into post_attention_layernorm
            for (int j = 0; j < H; ++j) in_norm[i][j] /= s_qkv[j];
            for (int j = 0; j < H; ++j) post_norm[i][j] /= s_gu[j];
            inv_s_o[i].resize(QDIM);
            for (int j = 0; j < QDIM; ++j) inv_s_o[i][j] = 1.f / s_o[j];
            inv_s_down[i].resize(FF);
            for (int j = 0; j < FF; ++j) inv_s_down[i][j] = 1.f / s_dn[j];

            bytes b_qkv, b_o, b_gu, b_dn;
            q4nx.load_weights(b_qkv, L(i, "qkv_proj.q4k"));
            q4nx.load_weights(b_o,   L(i, "o_proj.q4k"));
            q4nx.load_weights(b_gu,  L(i, "gate_up_proj.q4k"));
            q4nx.load_weights(b_dn,  L(i, "down_proj.q4k"));

            if (npu_active) {
                auto& p = lw[i];
                const size_t align = 4096;
                auto up = [&](size_t v) { return (v + align - 1) & ~(align - 1); };
                p.off_qkv = 0;
                p.off_o   = up(p.off_qkv + sz_qkv);
                p.off_gu  = up(p.off_o   + sz_o);
                p.off_dn  = up(p.off_gu  + sz_gu);
                const size_t bo_sz = up(p.off_dn + sz_dn);
                p.bo = mvm_io_app->create_bo_buffer<u8>(bo_sz);
                std::memcpy(p.bo.data() + p.off_qkv, b_qkv.data(), sz_qkv);
                std::memcpy(p.bo.data() + p.off_o,   b_o.data(),   sz_o);
                if (use_pf_glu) {
                    // Swap each [gate_512 | up_512] pair -> [up_512 | gate_512] (zero extra RAM, enables rtp_act=3 hardware GLU).
                    const size_t piece_bytes = (size_t)8u * 2u * 12u * nb43::Q4K_BLOCK_BYTES; // 512 rows = 909,312 B
                    const int n_pairs = FF / 512; // 21
                    assert((size_t)n_pairs * 2u * piece_bytes == sz_gu);
                    u8* dst_gu = p.bo.data() + p.off_gu;
                    for (int g = 0; g < n_pairs; ++g) {
                        const u8* src_p = b_gu.data() + (size_t)g * 2u * piece_bytes;
                        u8* dst_p = dst_gu + (size_t)g * 2u * piece_bytes;
                        std::memcpy(dst_p,               src_p + piece_bytes, piece_bytes); // up first
                        std::memcpy(dst_p + piece_bytes, src_p,               piece_bytes); // gate second
                    }
                    gu_is_up_gate = true;
                } else {
                    std::memcpy(p.bo.data() + p.off_gu,  b_gu.data(),  sz_gu);
                }
                unpack_down_proj(b_dn, p.bo.data() + p.off_dn, pad_dn);
                p.bo.sync_to_device();
                total_bo += bo_sz;
                p.dn_k_blks[0] = p.dn_k_blks[1] = p.dn_k_blks[2] = 12;
                p.dn_k_blks[3] = pad_dn ? 12 : 6;
            } else {
                auto& c = cpu_layers[i];
                c.qkv.assign(b_qkv.begin(), b_qkv.end());
                c.o.assign(b_o.begin(), b_o.end());
                c.gu.assign(b_gu.begin(), b_gu.end());
                c.dn.assign(b_dn.begin(), b_dn.end());
            }
        }

        // 4. lm_head (pad from 166144 to 166912 rows = 163 * 1024 with zero blocks!)
        {
            bytes b_lh;
            q4nx.load_weights(b_lh, "lm_head.q4k");
            const size_t disk_lh = q4k_chunk_bytes(VOCAB, 12);
            const size_t pad_lh  = q4k_chunk_bytes(VOCAB_PAD, 12);
            if (npu_active) {
                lmh_bo = mvm_io_app->create_bo_buffer<u8>(pad_lh);
                std::memcpy(lmh_bo.data(), b_lh.data(), disk_lh);
                std::memset(lmh_bo.data() + disk_lh, 0, pad_lh - disk_lh);
                lmh_bo.sync_to_device();
                total_bo += pad_lh;
            } else {
                cpu_lmh.assign(b_lh.begin(), b_lh.end());
            }
        }

        // 5. Pre-build reusable NPU xrt::run handles
        if (npu_active) {
            auto get_mvm_app = [&](uint32_t dout, uint32_t kc, const int* kbs, bool last_only, size_t off) -> npu_app& {
                auto key = std::make_tuple(off, dout, kc, last_only);
                auto it = mvm_apps.find(key);
                if (it == mvm_apps.end()) {
                    auto app = std::make_unique<npu_app>(mvm_mgr->create_app());
                    nb43_q4k::gen_nb43_mvm_q4k_seq(app->seq(), dout, kc, off, kbs, last_only);
                    it = mvm_apps.emplace(key, std::move(app)).first;
                }
                return *it->second;
            };
            auto get_mvm8_app = [&](uint32_t dout, uint32_t kc, const int* kbs, bool last_only, size_t off) -> npu_app& {
                auto key = std::make_tuple(off, dout, kc, last_only);
                auto it = mvm8_apps.find(key);
                if (it == mvm8_apps.end()) {
                    auto app = std::make_unique<npu_app>(mvm8_mgr->create_app());
                    nb43_q4k::gen_nb43_mvm8_q4k_seq(app->seq(), dout, kc, off, kbs, last_only);
                    it = mvm8_apps.emplace(key, std::move(app)).first;
                }
                return *it->second;
            };

            const int kb_1[1] = {12};
            const int kb_2[2] = {12, 12};
            for (int i = 0; i < N_LAYERS; ++i) {
                auto& p = lw[i];
                p.mvm_qkv = get_mvm_app(QKV_DIM, 1, kb_1, false, p.off_qkv).create_run(y_bo_m1, x_bo_m1, p.bo);
                p.mvm_o   = get_mvm_app(H, 2, kb_2, true, p.off_o).create_run(y_bo_m1, x_bo_m1, p.bo);
                p.mvm_gu  = get_mvm_app(GU_DIM, 1, kb_1, false, p.off_gu).create_run(y_bo_m1, x_bo_m1, p.bo);
                p.mvm_dn  = get_mvm_app(H, 4, p.dn_k_blks, true, p.off_dn).create_run(y_bo_m1, x_bo_m1, p.bo);
                if (use_npu_mvm8) {
                    p.mvm8_qkv = get_mvm8_app(QKV_DIM, 1, kb_1, false, p.off_qkv).create_run(y_bo_m8, x_bo_m8, p.bo);
                    p.mvm8_o   = get_mvm8_app(H, 2, kb_2, true, p.off_o).create_run(y_bo_m8, x_bo_m8, p.bo);
                    p.mvm8_gu  = get_mvm8_app(GU_DIM, 1, kb_1, false, p.off_gu).create_run(y_bo_m8, x_bo_m8, p.bo);
                    p.mvm8_dn  = get_mvm8_app(H, 4, p.dn_k_blks, true, p.off_dn).create_run(y_bo_m8, x_bo_m8, p.bo);
                }
            }
            mvm_lmh = get_mvm_app(VOCAB_PAD, 1, kb_1, false, 0).create_run(y_bo_m1, x_bo_m1, lmh_bo);
            if (use_npu_mvm8) {
                mvm8_lmh = get_mvm8_app(VOCAB_PAD, 1, kb_1, false, 0).create_run(y_bo_m8, x_bo_m8, lmh_bo);
            }
            // Optional official DFlash2 block-diffusion draft model (auto-detected via dflash2.bin)
            if (spec_enabled && use_npu_mvm8 && df2_enabled) {
                std::string df2_path = utils::path_join(cfg.model_path, "dflash2.bin");
                std::error_code ec;
                if (!std::filesystem::is_regular_file(df2_path, ec)) {
                    // Fallback: check beside xclbins or FLM_MODEL_PATH/models/<name>
                    df2_path = utils::path_join(cfg.exec_path, "..", "..", "..", "out", cfg.model_name, "dflash2.bin");
                }
                if (const char* env_p = std::getenv("NB43_DFLASH2_PATH"); env_p && env_p[0]) df2_path = env_p;
                if (std::filesystem::is_regular_file(df2_path, ec)) {
                    df_dyn_prep.resize((size_t)nb43_df2::DF2_BLOCK * nb43_df2::DF2_CONV_K * nb43_df2::DF2_CONV_GROUPS);
                    df_dyn_fin.resize((size_t)nb43_df2::DF2_BLOCK * nb43_df2::DF2_CONV_K * nb43_df2::DF2_CONV_GROUPS);
                    df2.load(df2_path, mvm8_io_app.get(), y_bo_m8, x_bo_m8, get_mvm8_app);
                }
            }
        }

        ensure_slot(0);
        ensure_rope(std::min(MAX_L, 8192));
        out_logits = buffer<bf16>(VOCAB);
        loaded = true;

        std::fprintf(stderr, "[nb43] Loaded weights in %.2f s (NPU weight BOs = %.2f GB, pad_dn=%d, lmh_pad=%d)\n",
                     ms_between(t0, std::chrono::steady_clock::now()) / 1000.0,
                     total_bo / (1024.0 * 1024.0 * 1024.0), (int)pad_dn, VOCAB_PAD);

        if (do_probe && npu_active) run_probes();
    }

    // ---- Linear Dispatch Helpers ----

    void run_m1_q4k(flm_rt::run& run_h, const float* x, int valid_cols, int k_chunks,
                    const int* k_blks, int dout, bool accum_k4, float* y_out) {
        for (int kc = 0; kc < k_chunks; ++kc) {
            const int kb = k_blks ? k_blks[kc] : 12;
            const int cols = kb * 256;
            const int32_t flags = accum_k4 ? nb43::FLAG_ACCUM_K4 : 0;
            const int32_t kb_hdr = has_nb43_mvm ? kb : 0;
            nb43_q4k::pack_x_m1(reinterpret_cast<uint16_t*>(x_bo_m1.data()) + (size_t)kc * nb43::Q4K_M1_X_BF16,
                                x + (size_t)kc * 3072, std::min(cols, valid_cols - kc * 3072),
                                dout / 1024, flags, kc, k_chunks, kb_hdr);
        }
        x_bo_m1.sync_to_device_bytes((size_t)k_chunks * nb43::Q4K_M1_X_BF16 * sizeof(bf16));
        run_h.start();
        run_h.wait();
        y_bo_m1.sync_from_device_bytes((size_t)dout * sizeof(bf16));
        bf16_to_f32_fast(reinterpret_cast<const uint16_t*>(y_bo_m1.data()), y_out, dout);
    }

    void run_m8_q4k(flm_rt::run& run_h, const float* x, int L_valid, int x_stride, int k_chunks,
                    const int* k_blks, int dout, bool accum_k4, float* y_out, int y_stride) {
        for (int kc = 0; kc < k_chunks; ++kc) {
            const int kb = k_blks ? k_blks[kc] : 12;
            const int cols = kb * 256;
            const int32_t flags = accum_k4 ? nb43::FLAG_ACCUM_K4 : 0;
            const int32_t kb_hdr = has_nb43_mvm8 ? kb : 0;
            nb43_q4k::pack_x_mvm8_chunk(x_bo_m8.data() + (size_t)kc * nb43_q4k::Q4K_M8_CHUNK_BYTES,
                                        x, L_valid, x_stride, kc * 3072, cols,
                                        dout / 1024, flags, kc, k_chunks, kb_hdr);
        }
        x_bo_m8.sync_to_device_bytes((size_t)k_chunks * nb43_q4k::Q4K_M8_CHUNK_BYTES);
        run_h.start();
        run_h.wait();
        y_bo_m8.sync_from_device_bytes((size_t)8 * dout * sizeof(bf16));
        nb43_q4k::unpack_y_mvm8(reinterpret_cast<const uint16_t*>(y_bo_m8.data()), y_out, L_valid, dout, y_stride);
    }

    void run_pf_q4k_layer(int layer_idx, int slot_id, const float* x, int L, int Din, int Dout, float* y_out) {
        auto& p = lw[layer_idx];
        const size_t base_off = (slot_id == 0) ? p.off_qkv : (slot_id == 1) ? p.off_o : (slot_id == 2) ? p.off_gu : p.off_dn;
        const auto geom = nb43_q4k::rtm_pick_geometry((uint32_t)L);
        const uint32_t covered = geom.covered;
        const int n_chunks = (Din + 3071) / 3072;
        size_t w_off = base_off;
        bool first = true;
        for (int kc = 0; kc < n_chunks; ++kc) {
            const int kb = (slot_id == 3) ? p.dn_k_blks[kc] : 12;
            const uint32_t chunk_k = (uint32_t)(kb * 256);
            const int actual_k = std::min((int)chunk_k, Din - kc * 3072);
            // Pack x into x_bo_pf [covered, chunk_k] bf16
            uint16_t* xp = reinterpret_cast<uint16_t*>(x_bo_pf.data());
            nb43_pool::parallel_for(L, [&](int t) {
                f32_to_bf16_fast(x + (size_t)t * Din + kc * 3072, xp + (size_t)t * chunk_k, actual_k);
                if ((int)chunk_k > actual_k) std::memset(xp + (size_t)t * chunk_k + actual_k, 0, (size_t)(chunk_k - actual_k) * 2);
            }, L >= 16);
            if (covered > (uint32_t)L) {
                std::memset(xp + (size_t)L * chunk_k, 0, (size_t)(covered - L) * chunk_k * 2);
            }
            x_bo_pf.sync_to_device_bytes((size_t)covered * chunk_k * sizeof(bf16));

            // Use bound_arg sub-buffer so w_offset=0 in the instruction stream and only 1 npu_app per shape exists.
            // Cache flm_rt::run per (layer_idx, slot_id, kc, m, blocks) to eliminate per-call xrt::run creation overhead.
            auto rkey = std::make_tuple(layer_idx, slot_id, kc, geom.m, geom.blocks);
            auto rit = pf_runs.find(rkey);
            if (rit == pf_runs.end()) {
                auto akey = std::make_tuple((size_t)0, geom.m, geom.blocks, chunk_k, (uint32_t)Dout);
                auto ait = pf_apps.find(akey);
                if (ait == pf_apps.end()) {
                    auto app = std::make_unique<npu_app>(pf_mgr->create_app());
                    nb43_q4k::gen_nb43_prefill_q4k_single_seq(app->seq(), geom.m, geom.blocks, chunk_k, (uint32_t)Dout, 0);
                    ait = pf_apps.emplace(akey, std::move(app)).first;
                }
                rit = pf_runs.emplace(rkey, ait->second->create_run(y_bo_pf, x_bo_pf, bound_arg{&p.bo, w_off})).first;
            }
            rit->second.start();
            rit->second.wait();
            y_bo_pf.sync_from_device_bytes((size_t)L * Dout * sizeof(bf16));
            const uint16_t* yp = reinterpret_cast<const uint16_t*>(y_bo_pf.data());
            if (first) {
                nb43_pool::parallel_for(L, [&](int t) {
                    bf16_to_f32_fast(yp + (size_t)t * Dout, y_out + (size_t)t * Dout, Dout);
                }, L >= 16);
                first = false;
            } else {
                nb43_pool::parallel_for(L, [&](int t) {
                    float* dst = y_out + (size_t)t * Dout;
                    const uint16_t* src = yp + (size_t)t * Dout;
                    int j = 0;
#if defined(__AVX512F__)
                    for (; j + 16 <= Dout; j += 16) {
                        _mm512_storeu_ps(dst + j, _mm512_add_ps(_mm512_loadu_ps(dst + j), load_bf16_16(src + j)));
                    }
#endif
                    for (; j < Dout; ++j) dst[j] += bf16_to_f32_scalar(src[j]);
                }, L >= 16);
            }
            w_off += q4k_chunk_bytes(Dout, kb);
        }
    }

    // Hardware-fused SwiGLU wide Q4_K prefill (rtp_act=3): emits silu(gate)*up directly in [L, Dout_half].
    void run_pf_q4k_glu(int layer_idx, const float* x, int L, int Din, int Dout_half, const float* inv_s_dn, float* y_out) {
        auto& p = lw[layer_idx];
        const auto geom = nb43_q4k::rtm_pick_geometry((uint32_t)L);
        const uint32_t covered = geom.covered;
        const uint32_t chunk_k = (uint32_t)Din; // 3072
        const uint32_t Dout_full = (uint32_t)(Dout_half * 2); // 21504
        uint16_t* xp = reinterpret_cast<uint16_t*>(x_bo_pf.data());
        nb43_pool::parallel_for(L, [&](int t) {
            f32_to_bf16_fast(x + (size_t)t * Din, xp + (size_t)t * chunk_k, Din);
        }, L >= 16);
        if (covered > (uint32_t)L) {
            std::memset(xp + (size_t)L * chunk_k, 0, (size_t)(covered - L) * chunk_k * 2);
        }
        x_bo_pf.sync_to_device_bytes((size_t)covered * chunk_k * sizeof(bf16));

        auto rkey = std::make_tuple(layer_idx, 20, 0, geom.m, geom.blocks);
        auto rit = pf_runs.find(rkey);
        if (rit == pf_runs.end()) {
            auto akey = std::make_tuple((size_t)1, geom.m, geom.blocks, chunk_k, Dout_full);
            auto ait = pf_apps.find(akey);
            if (ait == pf_apps.end()) {
                auto app = std::make_unique<npu_app>(pf_mgr->create_app());
                nb43_q4k::gen_nb43_prefill_q4k_glu_seq(app->seq(), geom.m, geom.blocks, chunk_k, Dout_full, 0, 512u);
                ait = pf_apps.emplace(akey, std::move(app)).first;
            }
            rit = pf_runs.emplace(rkey, ait->second->create_run(y_bo_pf, x_bo_pf, bound_arg{&p.bo, p.off_gu})).first;
        }
        rit->second.start();
        rit->second.wait();
        y_bo_pf.sync_from_device_bytes((size_t)L * Dout_half * sizeof(bf16));
        const uint16_t* yp = reinterpret_cast<const uint16_t*>(y_bo_pf.data());
        nb43_pool::parallel_for(L, [&](int t) {
            const uint16_t* src = yp + (size_t)t * Dout_half;
            float* dst = y_out + (size_t)t * Dout_half;
            int j = 0;
#if defined(__AVX512F__)
            for (; j + 16 <= Dout_half; j += 16) {
                _mm512_storeu_ps(dst + j, _mm512_mul_ps(load_bf16_16(src + j), _mm512_loadu_ps(inv_s_dn + j)));
            }
#endif
            for (; j < Dout_half; ++j) dst[j] = bf16_to_f32_scalar(src[j]) * inv_s_dn[j];
        }, L >= 8);
    }

    void mm_layer(int i, int slot_id, const float* x, int L, int Din, int Dout, float* y_out, bool allow_npu = true) {
        if (!npu_active || !allow_npu) {
            const u8* wp = nullptr;
            bool pad_dn_src = false;
            if (npu_active) {
                const auto& p = lw[i];
                wp = (slot_id == 0) ? (p.bo.data() + p.off_qkv) : (slot_id == 1) ? (p.bo.data() + p.off_o) : (slot_id == 2) ? (p.bo.data() + p.off_gu) : (p.bo.data() + p.off_dn);
                pad_dn_src = (p.dn_k_blks[3] == 12);
            } else {
                const auto& c = cpu_layers[i];
                wp = (slot_id == 0) ? c.qkv.data() : (slot_id == 1) ? c.o.data() : (slot_id == 2) ? c.gu.data() : c.dn.data();
            }
            if (slot_id == 3) {
                size_t off = 0;
                for (int kc = 0; kc < 4; ++kc) {
                    const int kb = pad_dn_src ? 12 : DOWN_K_BLKS[kc];
                    nb43_q4k::linear_q4k_chunk_cpu(wp + off, x, L, Din, kc * 3072, kb, y_out, Dout, Dout, kc > 0);
                    off += q4k_chunk_bytes(Dout, kb);
                }
            } else if (slot_id == 1) {
                const size_t csz = q4k_chunk_bytes(Dout, 12);
                nb43_q4k::linear_q4k_chunk_cpu(wp, x, L, Din, 0, 12, y_out, Dout, Dout, false);
                nb43_q4k::linear_q4k_chunk_cpu(wp + csz, x, L, Din, 3072, 12, y_out, Dout, Dout, true);
            } else {
                nb43_q4k::linear_q4k_chunk_cpu(wp, x, L, Din, 0, 12, y_out, Dout, Dout, false);
            }
            return;
        }
        auto& p = lw[i];
        const int kb_1[1] = {12};
        const int kb_2[2] = {12, 12};
        if (L == 1) {
            if (slot_id == 0) run_m1_q4k(p.mvm_qkv, x, Din, 1, kb_1, Dout, false, y_out);
            else if (slot_id == 1) run_m1_q4k(p.mvm_o, x, Din, 2, kb_2, Dout, true, y_out);
            else if (slot_id == 2) run_m1_q4k(p.mvm_gu, x, Din, 1, kb_1, Dout, false, y_out);
            else run_m1_q4k(p.mvm_dn, x, Din, 4, p.dn_k_blks, Dout, true, y_out);
            return;
        }
        if (use_npu_mvm8 && L <= 8) {
            if (slot_id == 0) run_m8_q4k(p.mvm8_qkv, x, L, Din, 1, kb_1, Dout, false, y_out, Dout);
            else if (slot_id == 1) run_m8_q4k(p.mvm8_o, x, L, Din, 2, kb_2, Dout, true, y_out, Dout);
            else if (slot_id == 2) run_m8_q4k(p.mvm8_gu, x, L, Din, 1, kb_1, Dout, false, y_out, Dout);
            else run_m8_q4k(p.mvm8_dn, x, L, Din, 4, p.dn_k_blks, Dout, true, y_out, Dout);
            return;
        }
        if (use_npu_pf_q4k && L >= prefill_min_L) {
            run_pf_q4k_layer(i, slot_id, x, L, Din, Dout, y_out);
            return;
        }
        // Small batch (9..prefill_min_L-1): loop M=8 slices
        for (int off = 0; off < L; off += 8) {
            const int n = std::min(8, L - off);
            if (use_npu_mvm8) {
                if (slot_id == 0) run_m8_q4k(p.mvm8_qkv, x + (size_t)off * Din, n, Din, 1, kb_1, Dout, false, y_out + (size_t)off * Dout, Dout);
                else if (slot_id == 1) run_m8_q4k(p.mvm8_o, x + (size_t)off * Din, n, Din, 2, kb_2, Dout, true, y_out + (size_t)off * Dout, Dout);
                else if (slot_id == 2) run_m8_q4k(p.mvm8_gu, x + (size_t)off * Din, n, Din, 1, kb_1, Dout, false, y_out + (size_t)off * Dout, Dout);
                else run_m8_q4k(p.mvm8_dn, x + (size_t)off * Din, n, Din, 4, p.dn_k_blks, Dout, true, y_out + (size_t)off * Dout, Dout);
            } else {
                for (int t = 0; t < n; ++t) {
                    mm_layer(i, slot_id, x + (size_t)(off + t) * Din, 1, Din, Dout, y_out + (size_t)(off + t) * Dout, true);
                }
            }
        }
    }

    void run_lm_head(const float* x_norm, int L, float* logits_out) {
        if (!npu_active) {
            nb43_q4k::linear_q4k_chunk_cpu(cpu_lmh.data(), x_norm, L, H, 0, 12, logits_out, VOCAB, VOCAB, false);
            return;
        }
        const int kb_1[1] = {12};
        if (L == 1) {
            nb43_q4k::pack_x_m1(reinterpret_cast<uint16_t*>(x_bo_m1.data()), x_norm, H, VOCAB_PAD / 1024, 0, 0, 1, has_nb43_mvm ? 12 : 0);
            x_bo_m1.sync_to_device_bytes((size_t)nb43::Q4K_M1_X_BF16 * sizeof(bf16));
            mvm_lmh.start();
            mvm_lmh.wait();
            y_bo_m1.sync_from_device_bytes((size_t)VOCAB * sizeof(bf16));
            bf16_to_f32_fast(reinterpret_cast<const uint16_t*>(y_bo_m1.data()), logits_out, VOCAB);
            return;
        }
        for (int off = 0; off < L; off += 8) {
            const int n = std::min(8, L - off);
            if (use_npu_mvm8) {
                nb43_q4k::pack_x_mvm8_chunk(x_bo_m8.data(), x_norm + (size_t)off * H, n, H, 0, H, VOCAB_PAD / 1024, 0, 0, 1, has_nb43_mvm8 ? 12 : 0);
                x_bo_m8.sync_to_device_bytes(nb43_q4k::Q4K_M8_CHUNK_BYTES);
                mvm8_lmh.start();
                mvm8_lmh.wait();
                y_bo_m8.sync_from_device_bytes((size_t)8 * VOCAB_PAD * sizeof(bf16));
                nb43_q4k::unpack_y_mvm8(reinterpret_cast<const uint16_t*>(y_bo_m8.data()), logits_out + (size_t)off * VOCAB, n, VOCAB_PAD, VOCAB, VOCAB);
            } else {
                for (int t = 0; t < n; ++t) run_lm_head(x_norm + (size_t)(off + t) * H, 1, logits_out + (size_t)(off + t) * VOCAB);
            }
        }
    }

    // ---- RoPE & KV helpers ----

    void apply_rope_inplace(float* vec, int pos) const {
        const float* cp = rope_cos.data() + (size_t)pos * HEAD_DIM;
        const float* sp = rope_sin.data() + (size_t)pos * HEAD_DIM;
        const int half = HEAD_DIM / 2;
#if defined(__AVX512F__)
        for (int d = 0; d < half; d += 16) {
            const __m512 x1 = _mm512_loadu_ps(vec + d);
            const __m512 x2 = _mm512_loadu_ps(vec + d + half);
            const __m512 c  = _mm512_loadu_ps(cp + d);
            const __m512 s  = _mm512_loadu_ps(sp + d);
            _mm512_storeu_ps(vec + d,        _mm512_fnmadd_ps(x2, s, _mm512_mul_ps(x1, c)));
            _mm512_storeu_ps(vec + d + half, _mm512_fmadd_ps(x1, s, _mm512_mul_ps(x2, c)));
        }
#else
        for (int d = 0; d < half; ++d) {
            const float x1 = vec[d], x2 = vec[d + half];
            const float c = cp[d], s = sp[d];
            vec[d]        = x1 * c - x2 * s;
            vec[d + half] = x2 * c + x1 * s;
        }
#endif
    }

    void store_kv_row(KVLayer& kv, int pos, const float* k_row, const float* v_row) const {
        if (use_npu_attn_dec && pos < kv.dec_kv_cap) {
            const size_t half = (size_t)kv.dec_kv_cap * 256u;
            uint16_t* dst = reinterpret_cast<uint16_t*>(kv.dec_kv_bo.data());
            for (int pair = 0; pair < 4; ++pair) {
                const size_t k_off = ((size_t)pair * 2u + 0u) * half + (size_t)pos * 256u;
                const size_t v_off = ((size_t)pair * 2u + 1u) * half + (size_t)pos * 256u;
                f32_to_bf16_fast(k_row + (size_t)pair * 256u, dst + k_off, 256);
                f32_to_bf16_fast(v_row + (size_t)pair * 256u, dst + v_off, 256);
            }
            if (pos < kv.dec_kv_synced_len) kv.dec_kv_synced_len = pos;
        }
        if (kv.q8.cap > 0) {
            uint8_t* base = kv.q8.bo.data();
            const int cap_blk = kv.q8.cap / 16;
            for (int hk = 0; hk < N_HEAD_KV; ++hk) {
                quant_q80_head(k_row + hk * HEAD_DIM, q8_bo_q_ptr(base, cap_blk, false, hk, pos), q8_bo_sc_ptr(base, cap_blk, false, hk, pos));
                quant_q80_head(v_row + hk * HEAD_DIM, q8_bo_q_ptr(base, cap_blk, true,  hk, pos), q8_bo_sc_ptr(base, cap_blk, true,  hk, pos));
            }
            update_page_kminmax(kv.q8, pos, k_row);
            if (pos < kv.q8.synced_len) kv.q8.synced_len = pos;
            return;
        }
        if (kv_mode == KV_BF16) {
            const size_t off = (size_t)pos * N_HEAD_KV * HEAD_DIM;
            f32_to_bf16_fast(k_row, kv.k_bf16.data() + off, KDIM);
            f32_to_bf16_fast(v_row, kv.v_bf16.data() + off, VDIM);
            return;
        }
        const size_t q8_off = (size_t)pos * N_HEAD_KV * HEAD_DIM;
        const size_t q4_off = (size_t)pos * N_HEAD_KV * (HEAD_DIM / 2);
        const size_t s_off  = (size_t)pos * N_HEAD_KV * (HEAD_DIM / 32);
        const bool k_q4 = (kv_mode == KV_Q4);
        const bool v_q4 = (kv_mode == KV_K8V4 || kv_mode == KV_Q4);
        for (int hk = 0; hk < N_HEAD_KV; ++hk) {
            if (k_q4) quant_q40_head(k_row + hk * HEAD_DIM, kv.k_q4.data() + q4_off + hk * 64,  kv.k_sc.data() + s_off + hk * 4);
            else      quant_q80_head(k_row + hk * HEAD_DIM, kv.k_q8.data() + q8_off + hk * 128, kv.k_sc.data() + s_off + hk * 4);
            if (v_q4) quant_q40_head(v_row + hk * HEAD_DIM, kv.v_q4.data() + q4_off + hk * 64,  kv.v_sc.data() + s_off + hk * 4);
            else      quant_q80_head(v_row + hk * HEAD_DIM, kv.v_q8.data() + q8_off + hk * 128, kv.v_sc.data() + s_off + hk * 4);
        }
    }

    void dequant_kv_head_f32(const KVLayer& kv, bool is_v, int pos, int hk, float* dst) const {
        if (kv.q8.cap > 0) {
            const uint8_t* base = kv.q8.bo.data();
            const int cap_blk = kv.q8.cap / 16;
            dequant_q80_head(q8_bo_q_cptr(base, cap_blk, is_v, hk, pos), q8_bo_sc_cptr(base, cap_blk, is_v, hk, pos), dst);
            return;
        }
        if (kv_mode == KV_BF16) {
            const uint16_t* src = (is_v ? kv.v_bf16.data() : kv.k_bf16.data()) + ((size_t)pos * N_HEAD_KV + hk) * HEAD_DIM;
            bf16_to_f32_fast(src, dst, HEAD_DIM);
            return;
        }
        const bool use_q4 = is_v ? (kv_mode == KV_K8V4 || kv_mode == KV_Q4) : (kv_mode == KV_Q4);
        const uint16_t* sc = (is_v ? kv.v_sc.data() : kv.k_sc.data()) + ((size_t)pos * N_HEAD_KV + hk) * 4u;
        if (use_q4) {
            const uint8_t* qp = (is_v ? kv.v_q4.data() : kv.k_q4.data()) + ((size_t)pos * N_HEAD_KV + hk) * 64u;
            dequant_q40_head(qp, sc, dst);
        } else {
            const int8_t* qp = (is_v ? kv.v_q8.data() : kv.k_q8.data()) + ((size_t)pos * N_HEAD_KV + hk) * 128u;
            dequant_q80_head(qp, sc, dst);
        }
    }

    // Standalone AIE2P Q8_0 FlashDecoding (nb43_attn_dec_q8.xclbin): M=1..8, causal & non-causal.
    // Reads Q8_0 directly from single shared BO (zero duplicate BF16 BO, zero MemTile transpose!).
    void attn_npu_dec_q8(const Q8BOState& q8, const float* q_buf, int L, int q_stride,
                         int start_pos, int kv_len, float* out_buf, int o_stride) {
        // 1) Incremental block-aligned sync of newly written KV blocks [synced_len>>4 .. (kv_len+15)>>4)
        if (q8.synced_len < kv_len) {
            const int blk_start = q8.synced_len >> 4;
            const int blk_end   = (kv_len + 15) >> 4;
            const size_t slice_bytes = (size_t)(q8.cap / 16) * Q8_PAIR_BLK_BYTES;
            const size_t s_start = (size_t)blk_start * Q8_PAIR_BLK_BYTES;
            const size_t s_len   = (size_t)(blk_end - blk_start) * Q8_PAIR_BLK_BYTES;
            auto& bo = q8.bo.bo();
            for (int pair = 0; pair < 4; ++pair) {
                for (int kv_i = 0; kv_i < 2; ++kv_i) {
                    const size_t base_off = ((size_t)pair * 2u + kv_i) * slice_bytes;
                    bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, s_len, base_off + s_start);
                }
            }
            q8.synced_len = kv_len;
        }
        // 2) Pack Q [L, 48, 128] f32 -> [hk=0..7][t=0..7][d_blk=0..15][h=0..7][d_in=0..7] bf16 (heads 6,7 zeroed)
        uint16_t* qp = reinterpret_cast<uint16_t*>(attn_dec_q8_q_bo.data());
        for (int hk = 0; hk < N_HEAD_KV; ++hk) {
            uint16_t* dst_cu = qp + (size_t)hk * 8192u;
            for (int t = 0; t < L; ++t) {
                uint16_t* dst_t = dst_cu + (size_t)t * 1024u;
                const float* src_t = q_buf + (size_t)t * q_stride + (size_t)(hk * GQA_REP) * HEAD_DIM;
                for (int db = 0; db < 16; ++db) {
                    uint16_t* tile = dst_t + db * 64;
                    for (int h = 0; h < 6; ++h) {
                        f32_to_bf16_fast(src_t + h * HEAD_DIM + db * 8, tile + h * 8, 8);
                    }
                    std::memset(tile + 6 * 8, 0, 16 * sizeof(uint16_t));
                }
            }
        }
        attn_dec_q8_q_bo.sync_to_device();
        // 3) Generate sequence only when (kv_len, start_pos, M, cap) changes (reused across all 44 layers!)
        if (last_q8_kv_len != (uint32_t)kv_len || last_q8_start_pos != (uint32_t)start_pos ||
            last_q8_M != (uint32_t)L || last_q8_cap != (uint32_t)q8.cap) {
            nb43_q4k::gen_nb43_attn_dec_q8_seq(attn_dec_q8_io_app->seq(),
                (uint32_t)kv_len, (uint32_t)start_pos, (uint32_t)L, (uint32_t)q8.cap);
            last_q8_kv_len = (uint32_t)kv_len;
            last_q8_start_pos = (uint32_t)start_pos;
            last_q8_M = (uint32_t)L;
            last_q8_cap = (uint32_t)q8.cap;
        }
        auto run = attn_dec_q8_io_app->create_run(attn_dec_q8_o_bo, attn_dec_q8_q_bo, q8.bo);
        run.start();
        run.wait();
        attn_dec_q8_o_bo.sync_from_device();
        // 4) Unpack O [hk=0..7][t=0..7][6*128] bf16 -> [t=0..L-1, 48*128] f32
        const uint16_t* op = reinterpret_cast<const uint16_t*>(attn_dec_q8_o_bo.data());
        for (int t = 0; t < L; ++t) {
            float* dst_t = out_buf + (size_t)t * o_stride;
            for (int hk = 0; hk < N_HEAD_KV; ++hk) {
                bf16_to_f32_fast(op + ((size_t)hk * 8u + t) * 768u, dst_t + (size_t)(hk * GQA_REP) * HEAD_DIM, 768);
            }
        }
    }

    // Standalone AIE2P 32/32-tile Split-KV x2 Q8_0 FlashDecoding (nb43_attn_dec_q8_s2.xclbin).
    // Uses all 8 columns (16 CUs, 32 compute tiles) + corr==1.0f fast path + exact FP32 online-softmax merge.
    void attn_npu_dec_q8_s2(const Q8BOState& q8, const float* q_buf, int L, int q_stride,
                            int start_pos, int kv_len, float* out_buf, int o_stride) {
        if (kv_len < 17) {
            attn_npu_dec_q8(q8, q_buf, L, q_stride, start_pos, kv_len, out_buf, o_stride);
            return;
        }
        // 1) Incremental block-aligned sync of newly written KV blocks
        if (q8.synced_len < kv_len) {
            const int blk_start = q8.synced_len >> 4;
            const int blk_end   = (kv_len + 15) >> 4;
            const size_t slice_bytes = (size_t)(q8.cap / 16) * Q8_PAIR_BLK_BYTES;
            const size_t s_start = (size_t)blk_start * Q8_PAIR_BLK_BYTES;
            const size_t s_len   = (size_t)(blk_end - blk_start) * Q8_PAIR_BLK_BYTES;
            auto& bo = q8.bo.bo();
            for (int pair = 0; pair < 4; ++pair) {
                for (int kv_i = 0; kv_i < 2; ++kv_i) {
                    const size_t base_off = ((size_t)pair * 2u + kv_i) * slice_bytes;
                    bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, s_len, base_off + s_start);
                }
            }
            q8.synced_len = kv_len;
        }
        // 2) Pack Q into [pair=0..3][qb=0..7][cu=0..1][2176 B] (8 prefix blocks = 34,816 B/pair, shared by c0 & c1)
        uint8_t* qp_base = attn_dec_q8_s2_q_bo.data();
        alignas(64) uint16_t q_cu[8192];
        for (int pair = 0; pair < 4; ++pair) {
            uint8_t* qp_pair = qp_base + (size_t)pair * 8u * Q8_PAIR_BLK_BYTES;
            for (int cu = 0; cu < 2; ++cu) {
                const int hk = pair * 2 + cu;
                for (int t = 0; t < L; ++t) {
                    uint16_t* dst_t = q_cu + (size_t)t * 1024u;
                    const float* src_t = q_buf + (size_t)t * q_stride + (size_t)(hk * GQA_REP) * HEAD_DIM;
                    for (int db = 0; db < 16; ++db) {
                        uint16_t* tile = dst_t + db * 64;
                        for (int h = 0; h < 6; ++h) {
                            f32_to_bf16_fast(src_t + h * HEAD_DIM + db * 8, tile + h * 8, 8);
                        }
                        std::memset(tile + 6 * 8, 0, 16 * sizeof(uint16_t));
                    }
                }
                const uint8_t* src_b = reinterpret_cast<const uint8_t*>(q_cu);
                for (int qb = 0; qb < 7; ++qb) {
                    std::memcpy(qp_pair + (size_t)qb * Q8_PAIR_BLK_BYTES + (size_t)cu * 2176u,
                                src_b + (size_t)qb * 2176u, 2176u);
                }
                uint8_t* tail_dst = qp_pair + 7u * Q8_PAIR_BLK_BYTES + (size_t)cu * 2176u;
                std::memcpy(tail_dst, src_b + 7u * 2176u, 1152u);
                std::memset(tail_dst + 1152u, 0, 2176u - 1152u);
            }
        }
        attn_dec_q8_s2_q_bo.sync_to_device();
        // 3) Cache & generate sequence
        if (last_q8s2_kv_len != (uint32_t)kv_len || last_q8s2_start_pos != (int32_t)start_pos ||
            last_q8s2_M != (uint32_t)L || last_q8s2_cap != (uint32_t)q8.cap) {
            nb43_q4k::gen_nb43_attn_dec_q8_s2_seq(attn_dec_q8_s2_io_app->seq(),
                (uint32_t)kv_len, (int32_t)start_pos, (uint32_t)L, (uint32_t)q8.cap);
            last_q8s2_kv_len    = (uint32_t)kv_len;
            last_q8s2_start_pos = (int32_t)start_pos;
            last_q8s2_M         = (uint32_t)L;
            last_q8s2_cap       = (uint32_t)q8.cap;
        }
        auto run = attn_dec_q8_s2_io_app->create_run(attn_dec_q8_s2_o_bo, attn_dec_q8_s2_q_bo, q8.bo);
        run.start();
        run.wait();
        attn_dec_q8_s2_o_bo.sync_from_device();
        // 4) Exact FP32 online-softmax merge of Split 0 (col=2*pair) & Split 1 (col=2*pair+1)
        const uint16_t* op = reinterpret_cast<const uint16_t*>(attn_dec_q8_s2_o_bo.data());
        for (int t = 0; t < L; ++t) {
            float* dst_t = out_buf + (size_t)t * o_stride;
            for (int hk = 0; hk < N_HEAD_KV; ++hk) {
                const int pair = hk >> 1;
                const int cu   = hk & 1;
                const int col0 = pair * 2;
                const int col1 = col0 + 1;
                const uint16_t* p0 = op + ((size_t)(col0 * 2 + cu) * 8u + (size_t)t) * 800u;
                const uint16_t* p1 = op + ((size_t)(col1 * 2 + cu) * 8u + (size_t)t) * 800u;
                const float* l0 = reinterpret_cast<const float*>(p0 + 784);
                const float* l1 = reinterpret_cast<const float*>(p1 + 784);
                for (int h = 0; h < GQA_REP; ++h) {
                    float* dst_h = dst_t + (size_t)(hk * GQA_REP + h) * HEAD_DIM;
                    const float ls0 = l0[h];
                    const float ls1 = l1[h];
                    if (ls0 <= 0.0f && ls1 <= 0.0f) {
                        std::memset(dst_h, 0, HEAD_DIM * sizeof(float));
                    } else if (ls0 <= 0.0f) {
                        bf16_to_f32_fast(p1 + h * HEAD_DIM, dst_h, HEAD_DIM);
                    } else if (ls1 <= 0.0f) {
                        bf16_to_f32_fast(p0 + h * HEAD_DIM, dst_h, HEAD_DIM);
                    } else {
                        const float m0 = bf16_to_f32_scalar(p0[768 + h]);
                        const float m1 = bf16_to_f32_scalar(p1[768 + h]);
                        const float mm = (m0 > m1) ? m0 : m1;
                        const float w0 = ls0 * std::exp(m0 - mm);
                        const float w1 = ls1 * std::exp(m1 - mm);
                        const float inv = 1.0f / (w0 + w1);
                        const float a0 = w0 * inv;
                        const float a1 = w1 * inv;
                        const uint16_t* o0 = p0 + h * HEAD_DIM;
                        const uint16_t* o1 = p1 + h * HEAD_DIM;
                        for (int d = 0; d < HEAD_DIM; ++d) {
                            dst_h[d] = a0 * bf16_to_f32_scalar(o0[d]) + a1 * bf16_to_f32_scalar(o1[d]);
                        }
                    }
                }
            }
        }
    }

    inline void attn_npu_dec_q8_dispatch(const Q8BOState& q8, const float* q_buf, int L, int q_stride,
                                         int start_pos, int kv_len, float* out_buf, int o_stride) {
        if (use_npu_attn_dec_q8_s2 && kv_len >= 17) {
            attn_npu_dec_q8_s2(q8, q_buf, L, q_stride, start_pos, kv_len, out_buf, o_stride);
        } else {
            attn_npu_dec_q8(q8, q_buf, L, q_stride, start_pos, kv_len, out_buf, o_stride);
        }
    }

    // Piste B — Quest Page-Level Top-K Sparse Attention over 64-token Q8_0 pages.
    // Gathers selected pages [sink(1), top-K_mid, local(8)] into a single shared scratch BO
    // (17,408 B coalesced memcpy per page/pair/slice) and runs nb43_attn_dec_q8.xclbin with exact mask!
    void attn_npu_dec_q8_sparse(const Q8BOState& q8, const float* q_buf, int L, int q_stride,
                                int start_pos, int kv_len, float* out_buf, int o_stride) {
        const int n_pages = (kv_len + SPARSE_PAGE_TOKS - 1) / SPARSE_PAGE_TOKS;
        const int budget_pages = std::max(16, sparse_budget / SPARSE_PAGE_TOKS);
        constexpr int local_pages = 8; // always keeps last 448..512 tokens (incl. verify L=8)
        if (n_pages <= budget_pages || q8.page_kmin.empty()) {
            attn_npu_dec_q8(q8, q_buf, L, q_stride, start_pos, kv_len, out_buf, o_stride);
            return;
        }
        const int cap_tok = budget_pages * SPARSE_PAGE_TOKS;
        ensure_q8_bo(sparse_q8, cap_tok, cap_tok);
        const int src_cap_blk = q8.cap / 16;
        const int dst_cap_blk = sparse_q8.cap / 16;
        const size_t src_slice_bytes = (size_t)src_cap_blk * Q8_PAIR_BLK_BYTES;
        const size_t dst_slice_bytes = (size_t)dst_cap_blk * Q8_PAIR_BLK_BYTES;
        const uint8_t* src_base = q8.bo.data();
        uint8_t* dst_base = sparse_q8.bo.data();
        const int mid_beg = 1;
        const int mid_end = n_pages - local_pages;
        const int k_mid = budget_pages - 1 - local_pages;

        nb43_pool::parallel_for(4, [&](int pair) {
            thread_local std::vector<std::pair<float, int>> scores;
            thread_local std::vector<int> sel;
            const int n_mid = mid_end - mid_beg;
            scores.resize((size_t)n_mid);
            const int hk0 = pair * 2;
            const int hk1 = hk0 + 1;
            const int t_cnt = (L > 1) ? 2 : 1;
            const int t_idx[2] = {0, L - 1};
            for (int mi = 0; mi < n_mid; ++mi) {
                const int pg = mid_beg + mi;
                const size_t p_off = (size_t)pg * KDIM;
                float best = -1e30f;
                for (int h_i = 0; h_i < 2; ++h_i) {
                    const int hk = hk0 + h_i;
                    const uint16_t* mn_p = q8.page_kmin.data() + p_off + (size_t)hk * HEAD_DIM;
                    const uint16_t* mx_p = q8.page_kmax.data() + p_off + (size_t)hk * HEAD_DIM;
#if defined(__AVX512F__)
                    __m512 kmn[8], kmx[8];
                    for (int g = 0; g < 8; ++g) {
                        kmn[g] = load_bf16_16(mn_p + g * 16);
                        kmx[g] = load_bf16_16(mx_p + g * 16);
                    }
#endif
                    for (int ti = 0; ti < t_cnt; ++ti) {
                        const float* qg = q_buf + (size_t)t_idx[ti] * q_stride + (size_t)(hk * GQA_REP) * HEAD_DIM;
                        for (int r = 0; r < GQA_REP; ++r) {
                            const float* qr = qg + (size_t)r * HEAD_DIM;
#if defined(__AVX512F__)
                            __m512 acc = _mm512_setzero_ps();
                            for (int g = 0; g < 8; ++g) {
                                const __m512 vq = _mm512_loadu_ps(qr + g * 16);
                                acc = _mm512_add_ps(acc, _mm512_max_ps(_mm512_mul_ps(vq, kmn[g]), _mm512_mul_ps(vq, kmx[g])));
                            }
                            const float sc = _mm512_reduce_add_ps(acc);
#else
                            float sc = 0.0f;
                            for (int d = 0; d < HEAD_DIM; ++d) {
                                const float vq = qr[d];
                                sc += std::max(vq * bf16_to_f32_scalar(mn_p[d]), vq * bf16_to_f32_scalar(mx_p[d]));
                            }
#endif
                            if (sc > best) best = sc;
                        }
                    }
                }
                scores[mi] = {best, pg};
            }
            if (k_mid < n_mid) {
                std::nth_element(scores.begin(), scores.begin() + k_mid, scores.end(),
                                 [](const auto& a, const auto& b) { return a.first > b.first; });
            }
            sel.clear();
            sel.reserve((size_t)budget_pages);
            sel.push_back(0); // sink page
            const int take = std::min(k_mid, n_mid);
            const size_t mid_start = sel.size();
            for (int i = 0; i < take; ++i) sel.push_back(scores[i].second);
            std::sort(sel.begin() + mid_start, sel.end());
            for (int pg = mid_end; pg < n_pages; ++pg) sel.push_back(pg);

            for (int kv_i = 0; kv_i < 2; ++kv_i) {
                const uint8_t* sp = src_base + ((size_t)pair * 2u + kv_i) * src_slice_bytes;
                uint8_t* dp = dst_base + ((size_t)pair * 2u + kv_i) * dst_slice_bytes;
                for (int op = 0; op < (int)sel.size(); ++op) {
                    std::memcpy(dp + (size_t)op * SPARSE_PAGE_BYTES,
                                sp + (size_t)sel[op] * SPARSE_PAGE_BYTES,
                                SPARSE_PAGE_BYTES);
                }
            }
        }, true);

        const int last_page_toks = kv_len - (n_pages - 1) * SPARSE_PAGE_TOKS;
        const int eff_kv_len = (budget_pages - 1) * SPARSE_PAGE_TOKS + last_page_toks;
        const int eff_start_pos = (start_pos >= kv_len) ? eff_kv_len : (eff_kv_len - (kv_len - start_pos));
        sparse_q8.synced_len = 0;
        attn_npu_dec_q8_dispatch(sparse_q8, q_buf, L, q_stride, eff_start_pos, eff_kv_len, out_buf, o_stride);
    }

    inline void attn_npu_dec_q8_auto(const Q8BOState& q8, const float* q_buf, int L, int q_stride,
                                     int start_pos, int kv_len, float* out_buf, int o_stride) {
        if (use_sparse_kv && kv_len > sparse_min_L && kv_len > sparse_budget + 128 && L >= 1 && L <= 8) {
            attn_npu_dec_q8_sparse(q8, q_buf, L, q_stride, start_pos, kv_len, out_buf, o_stride);
        } else {
            attn_npu_dec_q8_dispatch(q8, q_buf, L, q_stride, start_pos, kv_len, out_buf, o_stride);
        }
    }

    // Standalone AIE2P FlashDecoding (nb43_attn_dec.xclbin): 8 KV heads in parallel across 4 cols x 2 CUs.
    void attn_npu_dec(KVLayer& kv, const float* q_row, int kv_len, float* o_row) {
        // 1) Incremental sync of newly written KV rows [dec_kv_synced_len .. kv_len)
        if (kv.dec_kv_synced_len < kv_len) {
            const size_t half_bytes = (size_t)kv.dec_kv_cap * 256u * sizeof(bf16);
            const size_t row_bytes = 256u * sizeof(bf16);
            const size_t s_start = (size_t)kv.dec_kv_synced_len * row_bytes;
            const size_t s_len   = (size_t)(kv_len - kv.dec_kv_synced_len) * row_bytes;
            auto& bo = kv.dec_kv_bo.bo();
            for (int pair = 0; pair < 4; ++pair) {
                for (int kv_i = 0; kv_i < 2; ++kv_i) {
                    const size_t base_off = ((size_t)pair * 2u + kv_i) * half_bytes;
                    bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, s_len, base_off + s_start);
                }
            }
            kv.dec_kv_synced_len = kv_len;
        }
        // 2) Pack Q [48, 128] f32 -> [8, 16(d_blk), 8(h), 8(d_in)] bf16 (heads 6,7 zero-padded)
        uint16_t* qp = reinterpret_cast<uint16_t*>(attn_dec_q_bo.data());
        for (int hk = 0; hk < N_HEAD_KV; ++hk) {
            uint16_t* dst_cu = qp + (size_t)hk * 1024u;
            const float* src_cu = q_row + (size_t)(hk * GQA_REP) * HEAD_DIM;
            for (int db = 0; db < 16; ++db) {
                uint16_t* tile = dst_cu + db * 64;
                for (int h = 0; h < 6; ++h) {
                    f32_to_bf16_fast(src_cu + h * HEAD_DIM + db * 8, tile + h * 8, 8);
                }
                std::memset(tile + 6 * 8, 0, 16 * sizeof(uint16_t));
            }
        }
        attn_dec_q_bo.sync_to_device();
        // 3) Generate sequence for exact kv_len & run on NPU
        nb43_q4k::gen_nb43_attn_dec_seq(attn_dec_io_app->seq(), (uint32_t)kv_len, (uint32_t)kv.dec_kv_cap);
        auto run = attn_dec_io_app->create_run(attn_dec_o_bo, attn_dec_q_bo, kv.dec_kv_bo);
        run.start();
        run.wait();
        attn_dec_o_bo.sync_from_device();
        // 4) Unpack O [8, 6, 128] bf16 -> [48, 128] f32
        bf16_to_f32_fast(reinterpret_cast<const uint16_t*>(attn_dec_o_bo.data()), o_row, QDIM);
    }

    // Fused 6:1 GQA AVX-512 attention: dequantizes each K[u] and V[u] ONCE for all 6 Q heads!
    // Uses pre-allocated attn_scores_buf[hk] (zero heap allocation) + AVX-512 exp_ps_avx512 + sparse V skip.
    void attn_cpu_gqa(const KVLayer& kv, const float* q_buf, int L, int q_stride, int start_pos, float* out_buf, int o_stride, bool do_par = true) const {
        const float sc = 1.f / std::sqrt((float)HEAD_DIM);
        const int max_kv = start_pos + L;
        // Odd-multiple-of-16 stride breaks 64 KB power-of-2 cache-set aliasing across the 6 Q heads at 8K/16K/32K.
        const size_t s_stride = ((size_t)(max_kv + 15) & ~(size_t)15u) + 17u;
        const size_t need_scores = (size_t)GQA_REP * s_stride;
        const bool use_batched_q = (L > 1 && L <= 16 && kv_mode != KV_BF16);
        const size_t need_scores_eff = use_batched_q ? ((size_t)L * need_scores) : need_scores;
        if (do_par) {
            for (int hk = 0; hk < N_HEAD_KV; ++hk) {
                if (attn_scores_buf[hk].size() < need_scores_eff) attn_scores_buf[hk].resize(need_scores_eff);
            }
        }
        // Skip Windows condvar wakeup overhead (~40 us/layer x 44 = ~1.8 ms/tok) at short context.
        const bool par_attn = do_par && (max_kv >= 256);
        nb43_pool::parallel_for(N_HEAD_KV, [&](int hk) {
            // When do_par == false (multi-slot batch path), multiple slots run attn_cpu_gqa concurrently:
            // each worker thread MUST use its own thread_local buffer instead of shared attn_scores_buf[hk].
            thread_local std::vector<float> tls_scores;
            float* scores = nullptr;
            if (do_par) {
                scores = attn_scores_buf[hk].data();
            } else {
                if (tls_scores.size() < need_scores_eff) tls_scores.resize(need_scores_eff);
                scores = tls_scores.data();
            }
            const size_t q_row_stride = (size_t)N_HEAD_KV * HEAD_DIM;
            const size_t s_row_stride = (size_t)N_HEAD_KV * 4;
            alignas(64) float acc[GQA_REP][HEAD_DIM];

#if defined(__AVX512F__)
            // Fast batched path for verify L=2..16: load & dequantize each K[u] / V[u] ONCE for ALL L*6 Q heads!
            if (use_batched_q) {
                const bool k_q4 = (kv_mode == KV_Q4);
                const bool v_q4 = (kv_mode == KV_K8V4 || kv_mode == KV_Q4);
                const bool use_q8_bo = (kv.q8.cap > 0);
                const uint8_t* q8_base = use_q8_bo ? kv.q8.bo.data() : nullptr;
                const int q8_cap_blk = use_q8_bo ? (kv.q8.cap / 16) : 0;
                const size_t q8_row_stride = (size_t)N_HEAD_KV * HEAD_DIM;
                const size_t q4_row_stride = (size_t)N_HEAD_KV * (HEAD_DIM / 2);
                const __m512i v_q4_mask = _mm512_set1_epi32(0x0F);
                const __m512i v_q4_off  = _mm512_set1_epi32(8);
                const int8_t*   k8_base = (k_q4 || use_q8_bo) ? nullptr : (kv.k_q8.data() + hk * HEAD_DIM);
                const uint8_t*  k4_base = k_q4 ? (kv.k_q4.data() + hk * 64) : nullptr;
                const uint16_t* ks_base = use_q8_bo ? nullptr : (kv.k_sc.data() + hk * 4);
                float mx[16][GQA_REP];
                for (int t = 0; t < L; ++t)
                    for (int r = 0; r < GQA_REP; ++r) mx[t][r] = -1e30f;

                for (int u = 0; u < max_kv; ++u) {
                    if (!use_q8_bo && u + 4 < max_kv) {
                        if (k_q4) _mm_prefetch((const char*)(k4_base + (size_t)(u + 4) * q4_row_stride), _MM_HINT_T0);
                        else {
                            const int8_t* kp0 = k8_base + (size_t)(u + 4) * q8_row_stride;
                            _mm_prefetch((const char*)kp0,        _MM_HINT_T0);
                            _mm_prefetch((const char*)(kp0 + 64), _MM_HINT_T0);
                        }
                        _mm_prefetch((const char*)(ks_base + (size_t)(u + 4) * s_row_stride), _MM_HINT_T0);
                    }
                    const uint16_t* ksu = use_q8_bo ? q8_bo_sc_cptr(q8_base, q8_cap_blk, false, hk, u) : (ks_base + (size_t)u * s_row_stride);
                    const __m512 d0 = _mm512_set1_ps(bf16_to_f32_scalar(ksu[0]));
                    const __m512 d1 = _mm512_set1_ps(bf16_to_f32_scalar(ksu[1]));
                    const __m512 d2 = _mm512_set1_ps(bf16_to_f32_scalar(ksu[2]));
                    const __m512 d3 = _mm512_set1_ps(bf16_to_f32_scalar(ksu[3]));
                    __m512 k0, k1, k2, k3, k4, k5, k6, k7;
                    if (k_q4) {
                        const uint8_t* ku = k4_base + (size_t)u * q4_row_stride;
                        const __m512i w0 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(ku +  0)));
                        const __m512i w1 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(ku + 16)));
                        const __m512i w2 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(ku + 32)));
                        const __m512i w3 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(ku + 48)));
                        k0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(w0, v_q4_mask), v_q4_off)), d0);
                        k1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(w0, 4),         v_q4_off)), d0);
                        k2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(w1, v_q4_mask), v_q4_off)), d1);
                        k3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(w1, 4),         v_q4_off)), d1);
                        k4 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(w2, v_q4_mask), v_q4_off)), d2);
                        k5 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(w2, 4),         v_q4_off)), d2);
                        k6 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(w3, v_q4_mask), v_q4_off)), d3);
                        k7 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(w3, 4),         v_q4_off)), d3);
                    } else {
                        const int8_t* ku = use_q8_bo ? q8_bo_q_cptr(q8_base, q8_cap_blk, false, hk, u) : (k8_base + (size_t)u * q8_row_stride);
                        k0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +   0)))), d0);
                        k1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +  16)))), d0);
                        k2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +  32)))), d1);
                        k3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +  48)))), d1);
                        k4 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +  64)))), d2);
                        k5 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +  80)))), d2);
                        k6 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +  96)))), d3);
                        k7 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku + 112)))), d3);
                    }
                    const int t_beg = (u <= start_pos) ? 0 : (u - start_pos);
                    for (int t = t_beg; t < L; ++t) {
                        const float* qg = q_buf + (size_t)t * q_stride + (size_t)(hk * GQA_REP) * HEAD_DIM;
                        float* st_ptr = scores + (size_t)t * need_scores;
                        for (int r = 0; r < GQA_REP; ++r) {
                            const float* qr = qg + r * HEAD_DIM;
                            __m512 a0 = _mm512_mul_ps(_mm512_loadu_ps(qr +   0), k0);
                            __m512 a1 = _mm512_mul_ps(_mm512_loadu_ps(qr +  16), k1);
                            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qr +  32), k2, a0);
                            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(qr +  48), k3, a1);
                            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qr +  64), k4, a0);
                            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(qr +  80), k5, a1);
                            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qr +  96), k6, a0);
                            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(qr + 112), k7, a1);
                            const float dot = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1)) * sc;
                            st_ptr[(size_t)r * s_stride + u] = dot;
                            if (dot > mx[t][r]) mx[t][r] = dot;
                        }
                    }
                }
                for (int t = 0; t < L; ++t) {
                    const int kv_len = start_pos + t + 1;
                    float* st_ptr = scores + (size_t)t * need_scores;
                    for (int r = 0; r < GQA_REP; ++r) {
                        float* sr = st_ptr + (size_t)r * s_stride;
                        const __m512 vmx = _mm512_set1_ps(mx[t][r]);
                        __m512 vsum = _mm512_setzero_ps();
                        int u = 0;
                        for (; u + 16 <= kv_len; u += 16) {
                            const __m512 e = exp_ps_avx512(_mm512_sub_ps(_mm512_loadu_ps(sr + u), vmx));
                            _mm512_storeu_ps(sr + u, e);
                            vsum = _mm512_add_ps(vsum, e);
                        }
                        float denom = _mm512_reduce_add_ps(vsum);
                        for (; u < kv_len; ++u) {
                            const float e = std::exp(sr[u] - mx[t][r]);
                            sr[u] = e;
                            denom += e;
                        }
                        const float inv_d = 1.f / denom;
                        const __m512 vinv = _mm512_set1_ps(inv_d);
                        for (u = 0; u + 16 <= kv_len; u += 16) _mm512_storeu_ps(sr + u, _mm512_mul_ps(_mm512_loadu_ps(sr + u), vinv));
                        for (; u < kv_len; ++u) sr[u] *= inv_d;
                    }
                }
                alignas(64) float bacc[16][GQA_REP][HEAD_DIM];
                std::memset(bacc, 0, (size_t)L * sizeof(bacc[0]));
                const int8_t*   v8_base = (v_q4 || use_q8_bo) ? nullptr : (kv.v_q8.data() + hk * HEAD_DIM);
                const uint8_t*  v4_base = v_q4 ? (kv.v_q4.data() + hk * 64) : nullptr;
                const uint16_t* vs_base = use_q8_bo ? nullptr : (kv.v_sc.data() + hk * 4);
                for (int u = 0; u < max_kv; ++u) {
                    const int t_beg = (u <= start_pos) ? 0 : (u - start_pos);
                    float wmax = 0.f;
                    for (int t = t_beg; t < L; ++t) {
                        const float* st_ptr = scores + (size_t)t * need_scores;
                        for (int r = 0; r < GQA_REP; ++r) {
                            const float wv = st_ptr[(size_t)r * s_stride + u];
                            if (wv > wmax) wmax = wv;
                        }
                    }
                    if (wmax < 1e-7f) continue;
                    if (!use_q8_bo && u + 4 < max_kv) {
                        if (v_q4) _mm_prefetch((const char*)(v4_base + (size_t)(u + 4) * q4_row_stride), _MM_HINT_T0);
                        else {
                            const int8_t* vp0 = v8_base + (size_t)(u + 4) * q8_row_stride;
                            _mm_prefetch((const char*)vp0,        _MM_HINT_T0);
                            _mm_prefetch((const char*)(vp0 + 64), _MM_HINT_T0);
                        }
                        _mm_prefetch((const char*)(vs_base + (size_t)(u + 4) * s_row_stride), _MM_HINT_T0);
                    }
                    const uint16_t* vsu = use_q8_bo ? q8_bo_sc_cptr(q8_base, q8_cap_blk, true, hk, u) : (vs_base + (size_t)u * s_row_stride);
                    const __m512 d0 = _mm512_set1_ps(bf16_to_f32_scalar(vsu[0]));
                    const __m512 d1 = _mm512_set1_ps(bf16_to_f32_scalar(vsu[1]));
                    const __m512 d2 = _mm512_set1_ps(bf16_to_f32_scalar(vsu[2]));
                    const __m512 d3 = _mm512_set1_ps(bf16_to_f32_scalar(vsu[3]));
                    __m512 v0, v1, v2, v3, v4, v5, v6, v7;
                    if (v_q4) {
                        const uint8_t* vu = v4_base + (size_t)u * q4_row_stride;
                        const __m512i w0 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(vu +  0)));
                        const __m512i w1 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(vu + 16)));
                        const __m512i w2 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(vu + 32)));
                        const __m512i w3 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(vu + 48)));
                        v0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(w0, v_q4_mask), v_q4_off)), d0);
                        v1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(w0, 4),         v_q4_off)), d0);
                        v2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(w1, v_q4_mask), v_q4_off)), d1);
                        v3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(w1, 4),         v_q4_off)), d1);
                        v4 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(w2, v_q4_mask), v_q4_off)), d2);
                        v5 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(w2, 4),         v_q4_off)), d2);
                        v6 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(w3, v_q4_mask), v_q4_off)), d3);
                        v7 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(w3, 4),         v_q4_off)), d3);
                    } else {
                        const int8_t* vu = use_q8_bo ? q8_bo_q_cptr(q8_base, q8_cap_blk, true, hk, u) : (v8_base + (size_t)u * q8_row_stride);
                        v0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +   0)))), d0);
                        v1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +  16)))), d0);
                        v2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +  32)))), d1);
                        v3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +  48)))), d1);
                        v4 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +  64)))), d2);
                        v5 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +  80)))), d2);
                        v6 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +  96)))), d3);
                        v7 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu + 112)))), d3);
                    }
                    for (int t = t_beg; t < L; ++t) {
                        const float* st_ptr = scores + (size_t)t * need_scores;
                        for (int r = 0; r < GQA_REP; ++r) {
                            const float wv = st_ptr[(size_t)r * s_stride + u];
                            if (wv < 1e-8f) continue;
                            const __m512 vw = _mm512_set1_ps(wv);
                            float* ar = bacc[t][r];
                            _mm512_store_ps(ar +   0, _mm512_fmadd_ps(vw, v0, _mm512_load_ps(ar +   0)));
                            _mm512_store_ps(ar +  16, _mm512_fmadd_ps(vw, v1, _mm512_load_ps(ar +  16)));
                            _mm512_store_ps(ar +  32, _mm512_fmadd_ps(vw, v2, _mm512_load_ps(ar +  32)));
                            _mm512_store_ps(ar +  48, _mm512_fmadd_ps(vw, v3, _mm512_load_ps(ar +  48)));
                            _mm512_store_ps(ar +  64, _mm512_fmadd_ps(vw, v4, _mm512_load_ps(ar +  64)));
                            _mm512_store_ps(ar +  80, _mm512_fmadd_ps(vw, v5, _mm512_load_ps(ar +  80)));
                            _mm512_store_ps(ar +  96, _mm512_fmadd_ps(vw, v6, _mm512_load_ps(ar +  96)));
                            _mm512_store_ps(ar + 112, _mm512_fmadd_ps(vw, v7, _mm512_load_ps(ar + 112)));
                        }
                    }
                }
                for (int t = 0; t < L; ++t) {
                    for (int r = 0; r < GQA_REP; ++r) {
                        std::memcpy(out_buf + (size_t)t * o_stride + (size_t)(hk * GQA_REP + r) * HEAD_DIM, bacc[t][r], HEAD_DIM * sizeof(float));
                    }
                }
                return;
            }
#endif

            for (int t = 0; t < L; ++t) {
                const int kv_len = start_pos + t + 1;
                const float* qg = q_buf + (size_t)t * q_stride + (size_t)(hk * GQA_REP) * HEAD_DIM;
                float mx[GQA_REP];
                for (int r = 0; r < GQA_REP; ++r) mx[r] = -1e30f;

#if defined(__AVX512F__)
                if (kv_mode != KV_BF16) {
                    const bool k_q4 = (kv_mode == KV_Q4);
                    const bool v_q4 = (kv_mode == KV_K8V4 || kv_mode == KV_Q4);
                    const bool use_q8_bo = (kv.q8.cap > 0);
                    const uint8_t* q8_base = use_q8_bo ? kv.q8.bo.data() : nullptr;
                    const int q8_cap_blk = use_q8_bo ? (kv.q8.cap / 16) : 0;
                    const size_t q8_row_stride = (size_t)N_HEAD_KV * HEAD_DIM;
                    const size_t q4_row_stride = (size_t)N_HEAD_KV * (HEAD_DIM / 2);
                    const __m512i v_q4_mask = _mm512_set1_epi32(0x0F);
                    const __m512i v_q4_off  = _mm512_set1_epi32(8);

                    const int8_t*   k8_base = (k_q4 || use_q8_bo) ? nullptr : (kv.k_q8.data() + hk * HEAD_DIM);
                    const uint8_t*  k4_base = k_q4 ? (kv.k_q4.data() + hk * 64) : nullptr;
                    const uint16_t* ks_base = use_q8_bo ? nullptr : (kv.k_sc.data() + hk * 4);
                    // Pass 1: load & dequantize K[u] ONCE into 8 ZMMs, dot against all 6 Q heads + prefetch ahead
                    for (int u = 0; u < kv_len; ++u) {
                        if (!use_q8_bo && u + 4 < kv_len) {
                            if (k_q4) {
                                _mm_prefetch((const char*)(k4_base + (size_t)(u + 4) * q4_row_stride), _MM_HINT_T0);
                            } else {
                                const int8_t* kp0 = k8_base + (size_t)(u + 4) * q8_row_stride;
                                _mm_prefetch((const char*)kp0,        _MM_HINT_T0);
                                _mm_prefetch((const char*)(kp0 + 64), _MM_HINT_T0);
                            }
                            _mm_prefetch((const char*)(ks_base + (size_t)(u + 4) * s_row_stride), _MM_HINT_T0);
                        }
                        if (!use_q8_bo && u + 16 < kv_len) {
                            const char* p16 = k_q4 ? (const char*)(k4_base + (size_t)(u + 16) * q4_row_stride)
                                                   : (const char*)(k8_base + (size_t)(u + 16) * q8_row_stride);
                            _mm_prefetch(p16, _MM_HINT_T1);
                        }
                        const uint16_t* ksu = use_q8_bo ? q8_bo_sc_cptr(q8_base, q8_cap_blk, false, hk, u) : (ks_base + (size_t)u * s_row_stride);
                        const __m512 d0 = _mm512_set1_ps(bf16_to_f32_scalar(ksu[0]));
                        const __m512 d1 = _mm512_set1_ps(bf16_to_f32_scalar(ksu[1]));
                        const __m512 d2 = _mm512_set1_ps(bf16_to_f32_scalar(ksu[2]));
                        const __m512 d3 = _mm512_set1_ps(bf16_to_f32_scalar(ksu[3]));
                        __m512 k0, k1, k2, k3, k4, k5, k6, k7;
                        if (k_q4) {
                            const uint8_t* ku = k4_base + (size_t)u * q4_row_stride;
                            const __m512i w0 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(ku +  0)));
                            const __m512i w1 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(ku + 16)));
                            const __m512i w2 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(ku + 32)));
                            const __m512i w3 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(ku + 48)));
                            k0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(w0, v_q4_mask), v_q4_off)), d0);
                            k1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(w0, 4),         v_q4_off)), d0);
                            k2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(w1, v_q4_mask), v_q4_off)), d1);
                            k3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(w1, 4),         v_q4_off)), d1);
                            k4 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(w2, v_q4_mask), v_q4_off)), d2);
                            k5 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(w2, 4),         v_q4_off)), d2);
                            k6 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(w3, v_q4_mask), v_q4_off)), d3);
                            k7 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(w3, 4),         v_q4_off)), d3);
                        } else {
                            const int8_t* ku = use_q8_bo ? q8_bo_q_cptr(q8_base, q8_cap_blk, false, hk, u) : (k8_base + (size_t)u * q8_row_stride);
                            k0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +   0)))), d0);
                            k1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +  16)))), d0);
                            k2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +  32)))), d1);
                            k3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +  48)))), d1);
                            k4 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +  64)))), d2);
                            k5 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +  80)))), d2);
                            k6 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +  96)))), d3);
                            k7 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku + 112)))), d3);
                        }
                        for (int r = 0; r < GQA_REP; ++r) {
                            const float* qr = qg + r * HEAD_DIM;
                            __m512 a0 = _mm512_mul_ps(_mm512_loadu_ps(qr +   0), k0);
                            __m512 a1 = _mm512_mul_ps(_mm512_loadu_ps(qr +  16), k1);
                            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qr +  32), k2, a0);
                            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(qr +  48), k3, a1);
                            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qr +  64), k4, a0);
                            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(qr +  80), k5, a1);
                            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qr +  96), k6, a0);
                            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(qr + 112), k7, a1);
                            const float dot = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1)) * sc;
                            scores[(size_t)r * s_stride + u] = dot;
                            if (dot > mx[r]) mx[r] = dot;
                        }
                    }
                    // Vectorized softmax per Q head
                    for (int r = 0; r < GQA_REP; ++r) {
                        float* sr = scores + (size_t)r * s_stride;
                        const __m512 vmx = _mm512_set1_ps(mx[r]);
                        __m512 vsum = _mm512_setzero_ps();
                        int u = 0;
                        for (; u + 16 <= kv_len; u += 16) {
                            const __m512 e = exp_ps_avx512(_mm512_sub_ps(_mm512_loadu_ps(sr + u), vmx));
                            _mm512_storeu_ps(sr + u, e);
                            vsum = _mm512_add_ps(vsum, e);
                        }
                        float denom = _mm512_reduce_add_ps(vsum);
                        for (; u < kv_len; ++u) {
                            const float e = std::exp(sr[u] - mx[r]);
                            sr[u] = e;
                            denom += e;
                        }
                        const float inv_d = 1.f / denom;
                        const __m512 vinv = _mm512_set1_ps(inv_d);
                        u = 0;
                        for (; u + 16 <= kv_len; u += 16) {
                            _mm512_storeu_ps(sr + u, _mm512_mul_ps(_mm512_loadu_ps(sr + u), vinv));
                        }
                        for (; u < kv_len; ++u) sr[u] *= inv_d;
                    }
                    // Pass 2: fused V load/dequant (ONCE for all 6 Q heads, skipping zero-weight rows)
                    std::memset(acc, 0, sizeof(acc));
                    const int8_t*   v8_base = (v_q4 || use_q8_bo) ? nullptr : (kv.v_q8.data() + hk * HEAD_DIM);
                    const uint8_t*  v4_base = v_q4 ? (kv.v_q4.data() + hk * 64) : nullptr;
                    const uint16_t* vs_base = use_q8_bo ? nullptr : (kv.v_sc.data() + hk * 4);
                    for (int u = 0; u < kv_len; ++u) {
                        float wmax = 0.f;
                        float w[GQA_REP];
                        for (int r = 0; r < GQA_REP; ++r) {
                            w[r] = scores[(size_t)r * s_stride + u];
                            if (w[r] > wmax) wmax = w[r];
                        }
                        if (wmax < 1e-7f) continue;
                        if (!use_q8_bo && u + 4 < kv_len) {
                            if (v_q4) {
                                _mm_prefetch((const char*)(v4_base + (size_t)(u + 4) * q4_row_stride), _MM_HINT_T0);
                            } else {
                                const int8_t* vp0 = v8_base + (size_t)(u + 4) * q8_row_stride;
                                _mm_prefetch((const char*)vp0,        _MM_HINT_T0);
                                _mm_prefetch((const char*)(vp0 + 64), _MM_HINT_T0);
                            }
                            _mm_prefetch((const char*)(vs_base + (size_t)(u + 4) * s_row_stride), _MM_HINT_T0);
                        }
                        const uint16_t* vsu = use_q8_bo ? q8_bo_sc_cptr(q8_base, q8_cap_blk, true, hk, u) : (vs_base + (size_t)u * s_row_stride);
                        const __m512 d0 = _mm512_set1_ps(bf16_to_f32_scalar(vsu[0]));
                        const __m512 d1 = _mm512_set1_ps(bf16_to_f32_scalar(vsu[1]));
                        const __m512 d2 = _mm512_set1_ps(bf16_to_f32_scalar(vsu[2]));
                        const __m512 d3 = _mm512_set1_ps(bf16_to_f32_scalar(vsu[3]));
                        __m512 v0, v1, v2, v3, v4, v5, v6, v7;
                        if (v_q4) {
                            const uint8_t* vu = v4_base + (size_t)u * q4_row_stride;
                            const __m512i w0 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(vu +  0)));
                            const __m512i w1 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(vu + 16)));
                            const __m512i w2 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(vu + 32)));
                            const __m512i w3 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(vu + 48)));
                            v0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(w0, v_q4_mask), v_q4_off)), d0);
                            v1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(w0, 4),         v_q4_off)), d0);
                            v2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(w1, v_q4_mask), v_q4_off)), d1);
                            v3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(w1, 4),         v_q4_off)), d1);
                            v4 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(w2, v_q4_mask), v_q4_off)), d2);
                            v5 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(w2, 4),         v_q4_off)), d2);
                            v6 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(w3, v_q4_mask), v_q4_off)), d3);
                            v7 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(w3, 4),         v_q4_off)), d3);
                        } else {
                            const int8_t* vu = use_q8_bo ? q8_bo_q_cptr(q8_base, q8_cap_blk, true, hk, u) : (v8_base + (size_t)u * q8_row_stride);
                            v0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +   0)))), d0);
                            v1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +  16)))), d0);
                            v2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +  32)))), d1);
                            v3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +  48)))), d1);
                            v4 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +  64)))), d2);
                            v5 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +  80)))), d2);
                            v6 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +  96)))), d3);
                            v7 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu + 112)))), d3);
                        }
                        for (int r = 0; r < GQA_REP; ++r) {
                            if (w[r] < 1e-8f) continue;
                            const __m512 vw = _mm512_set1_ps(w[r]);
                            float* ar = acc[r];
                            _mm512_store_ps(ar +   0, _mm512_fmadd_ps(vw, v0, _mm512_load_ps(ar +   0)));
                            _mm512_store_ps(ar +  16, _mm512_fmadd_ps(vw, v1, _mm512_load_ps(ar +  16)));
                            _mm512_store_ps(ar +  32, _mm512_fmadd_ps(vw, v2, _mm512_load_ps(ar +  32)));
                            _mm512_store_ps(ar +  48, _mm512_fmadd_ps(vw, v3, _mm512_load_ps(ar +  48)));
                            _mm512_store_ps(ar +  64, _mm512_fmadd_ps(vw, v4, _mm512_load_ps(ar +  64)));
                            _mm512_store_ps(ar +  80, _mm512_fmadd_ps(vw, v5, _mm512_load_ps(ar +  80)));
                            _mm512_store_ps(ar +  96, _mm512_fmadd_ps(vw, v6, _mm512_load_ps(ar +  96)));
                            _mm512_store_ps(ar + 112, _mm512_fmadd_ps(vw, v7, _mm512_load_ps(ar + 112)));
                        }
                    }
                    for (int r = 0; r < GQA_REP; ++r) {
                        std::memcpy(out_buf + (size_t)t * o_stride + (size_t)(hk * GQA_REP + r) * HEAD_DIM, acc[r], HEAD_DIM * sizeof(float));
                    }
                } else {
                    // BF16 KV: fused 6-head K/V load + vectorized softmax + sparse V skip + anti-alias + prefetch
                    for (int u = 0; u < kv_len; ++u) {
                        if (u + 4 < kv_len) {
                            _mm_prefetch((const char*)(kv.k_bf16.data() + (size_t)(u + 4) * KDIM + hk * HEAD_DIM), _MM_HINT_T0);
                        }
                        const uint16_t* ku = kv.k_bf16.data() + (size_t)u * KDIM + hk * HEAD_DIM;
                        const __m512 k0 = load_bf16_16(ku +   0);
                        const __m512 k1 = load_bf16_16(ku +  16);
                        const __m512 k2 = load_bf16_16(ku +  32);
                        const __m512 k3 = load_bf16_16(ku +  48);
                        const __m512 k4 = load_bf16_16(ku +  64);
                        const __m512 k5 = load_bf16_16(ku +  80);
                        const __m512 k6 = load_bf16_16(ku +  96);
                        const __m512 k7 = load_bf16_16(ku + 112);
                        for (int r = 0; r < GQA_REP; ++r) {
                            const float* qr = qg + r * HEAD_DIM;
                            __m512 a0 = _mm512_mul_ps(_mm512_loadu_ps(qr +   0), k0);
                            __m512 a1 = _mm512_mul_ps(_mm512_loadu_ps(qr +  16), k1);
                            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qr +  32), k2, a0);
                            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(qr +  48), k3, a1);
                            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qr +  64), k4, a0);
                            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(qr +  80), k5, a1);
                            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qr +  96), k6, a0);
                            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(qr + 112), k7, a1);
                            const float dot = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1)) * sc;
                            scores[(size_t)r * s_stride + u] = dot;
                            if (dot > mx[r]) mx[r] = dot;
                        }
                    }
                    for (int r = 0; r < GQA_REP; ++r) {
                        float* sr = scores + (size_t)r * s_stride;
                        const __m512 vmx = _mm512_set1_ps(mx[r]);
                        __m512 vsum = _mm512_setzero_ps();
                        int u = 0;
                        for (; u + 16 <= kv_len; u += 16) {
                            const __m512 e = exp_ps_avx512(_mm512_sub_ps(_mm512_loadu_ps(sr + u), vmx));
                            _mm512_storeu_ps(sr + u, e);
                            vsum = _mm512_add_ps(vsum, e);
                        }
                        float denom = _mm512_reduce_add_ps(vsum);
                        for (; u < kv_len; ++u) {
                            const float e = std::exp(sr[u] - mx[r]);
                            sr[u] = e;
                            denom += e;
                        }
                        const float inv_d = 1.f / denom;
                        const __m512 vinv = _mm512_set1_ps(inv_d);
                        u = 0;
                        for (; u + 16 <= kv_len; u += 16) {
                            _mm512_storeu_ps(sr + u, _mm512_mul_ps(_mm512_loadu_ps(sr + u), vinv));
                        }
                        for (; u < kv_len; ++u) sr[u] *= inv_d;
                    }
                    std::memset(acc, 0, sizeof(acc));
                    for (int u = 0; u < kv_len; ++u) {
                        float wmax = 0.f;
                        float w[GQA_REP];
                        for (int r = 0; r < GQA_REP; ++r) {
                            w[r] = scores[(size_t)r * s_stride + u];
                            if (w[r] > wmax) wmax = w[r];
                        }
                        if (wmax < 1e-7f) continue;
                        const uint16_t* vu = kv.v_bf16.data() + (size_t)u * VDIM + hk * HEAD_DIM;
                        const __m512 v0 = load_bf16_16(vu +   0);
                        const __m512 v1 = load_bf16_16(vu +  16);
                        const __m512 v2 = load_bf16_16(vu +  32);
                        const __m512 v3 = load_bf16_16(vu +  48);
                        const __m512 v4 = load_bf16_16(vu +  64);
                        const __m512 v5 = load_bf16_16(vu +  80);
                        const __m512 v6 = load_bf16_16(vu +  96);
                        const __m512 v7 = load_bf16_16(vu + 112);
                        for (int r = 0; r < GQA_REP; ++r) {
                            if (w[r] < 1e-8f) continue;
                            const __m512 vw = _mm512_set1_ps(w[r]);
                            float* ar = acc[r];
                            _mm512_store_ps(ar +   0, _mm512_fmadd_ps(vw, v0, _mm512_load_ps(ar +   0)));
                            _mm512_store_ps(ar +  16, _mm512_fmadd_ps(vw, v1, _mm512_load_ps(ar +  16)));
                            _mm512_store_ps(ar +  32, _mm512_fmadd_ps(vw, v2, _mm512_load_ps(ar +  32)));
                            _mm512_store_ps(ar +  48, _mm512_fmadd_ps(vw, v3, _mm512_load_ps(ar +  48)));
                            _mm512_store_ps(ar +  64, _mm512_fmadd_ps(vw, v4, _mm512_load_ps(ar +  64)));
                            _mm512_store_ps(ar +  80, _mm512_fmadd_ps(vw, v5, _mm512_load_ps(ar +  80)));
                            _mm512_store_ps(ar +  96, _mm512_fmadd_ps(vw, v6, _mm512_load_ps(ar +  96)));
                            _mm512_store_ps(ar + 112, _mm512_fmadd_ps(vw, v7, _mm512_load_ps(ar + 112)));
                        }
                    }
                    for (int r = 0; r < GQA_REP; ++r) {
                        std::memcpy(out_buf + (size_t)t * o_stride + (size_t)(hk * GQA_REP + r) * HEAD_DIM, acc[r], HEAD_DIM * sizeof(float));
                    }
                }
#else
                if (kv_mode != KV_BF16) {
                    float tmp[HEAD_DIM];
                    for (int u = 0; u < kv_len; ++u) {
                        dequant_kv_head_f32(kv, false, u, hk, tmp);
                        for (int r = 0; r < GQA_REP; ++r) {
                            const float* qr = qg + r * HEAD_DIM;
                            float dot = 0.f;
                            for (int d = 0; d < HEAD_DIM; ++d) dot += qr[d] * tmp[d];
                            dot *= sc;
                            scores[(size_t)r * s_stride + u] = dot;
                            if (dot > mx[r]) mx[r] = dot;
                        }
                    }
                    for (int r = 0; r < GQA_REP; ++r) {
                        float* sr = scores + (size_t)r * s_stride;
                        float denom = 0.f;
                        for (int u = 0; u < kv_len; ++u) {
                            const float e = std::exp(sr[u] - mx[r]);
                            sr[u] = e;
                            denom += e;
                        }
                        const float inv_d = 1.f / denom;
                        float* dst = out_buf + (size_t)t * o_stride + (size_t)(hk * GQA_REP + r) * HEAD_DIM;
                        std::memset(dst, 0, HEAD_DIM * sizeof(float));
                        for (int u = 0; u < kv_len; ++u) {
                            const float w = sr[u] * inv_d;
                            if (w < 1e-8f) continue;
                            dequant_kv_head_f32(kv, true, u, hk, tmp);
                            for (int d = 0; d < HEAD_DIM; ++d) dst[d] += w * tmp[d];
                        }
                    }
                } else {
                    for (int u = 0; u < kv_len; ++u) {
                        const uint16_t* ku = kv.k_bf16.data() + (size_t)u * KDIM + hk * HEAD_DIM;
                        for (int r = 0; r < GQA_REP; ++r) {
                            const float* qr = qg + r * HEAD_DIM;
                            float s = 0.f;
                            for (int d = 0; d < HEAD_DIM; ++d) s += qr[d] * bf16_to_f32_scalar(ku[d]);
                            s *= sc;
                            scores[(size_t)r * s_stride + u] = s;
                            if (s > mx[r]) mx[r] = s;
                        }
                    }
                    for (int r = 0; r < GQA_REP; ++r) {
                        float* sr = scores + (size_t)r * s_stride;
                        float denom = 0.f;
                        for (int u = 0; u < kv_len; ++u) {
                            const float e = std::exp(sr[u] - mx[r]);
                            sr[u] = e;
                            denom += e;
                        }
                        const float inv_d = 1.f / denom;
                        float* dst = out_buf + (size_t)t * o_stride + (size_t)(hk * GQA_REP + r) * HEAD_DIM;
                        std::memset(dst, 0, HEAD_DIM * sizeof(float));
                        for (int u = 0; u < kv_len; ++u) {
                            const uint16_t* vu = kv.v_bf16.data() + (size_t)u * VDIM + hk * HEAD_DIM;
                            const float w = sr[u] * inv_d;
                            for (int d = 0; d < HEAD_DIM; ++d) dst[d] += w * bf16_to_f32_scalar(vu[d]);
                        }
                    }
                }
#endif
            }
        }, par_attn);
    }

    // Stage-1 NPU FlashAttention prefill (uses dory2_attn_pf.xclbin GQA 1:3 twice per 6-Q-head group)
    void attn_npu_prefill(const KVLayer& kv, const float* q_buf, int L, int q_stride, int start_pos, float* out_buf, int o_stride) {
        const uint32_t L_pad = ((uint32_t)L + 127u) & ~127u;
        const uint32_t L_end_pad = (uint32_t)start_pos + L_pad;
        ensure_attn_kv_bo((int)L_end_pad);

        // Pack KV slabs once: [k_03][k_47][v_03][v_47], each [L_end_pad, 512] bf16
        uint16_t* k03 = reinterpret_cast<uint16_t*>(attn_kv_bo.data());
        uint16_t* k47 = k03 + (size_t)L_end_pad * 512u;
        uint16_t* v03 = k47 + (size_t)L_end_pad * 512u;
        uint16_t* v47 = v03 + (size_t)L_end_pad * 512u;
        const int total_kv = start_pos + L;
        nb43_pool::parallel_for(total_kv, [&](int u) {
            if (kv.q8.cap > 0) {
                const uint8_t* base = kv.q8.bo.data();
                const int cap_blk = kv.q8.cap / 16;
                for (int hk = 0; hk < 4; ++hk) {
                    dequant_q80_head_to_bf16(q8_bo_q_cptr(base, cap_blk, false, hk,     u), q8_bo_sc_cptr(base, cap_blk, false, hk,     u), k03 + (size_t)u * 512u + hk * 128u);
                    dequant_q80_head_to_bf16(q8_bo_q_cptr(base, cap_blk, false, hk + 4, u), q8_bo_sc_cptr(base, cap_blk, false, hk + 4, u), k47 + (size_t)u * 512u + hk * 128u);
                    dequant_q80_head_to_bf16(q8_bo_q_cptr(base, cap_blk, true,  hk,     u), q8_bo_sc_cptr(base, cap_blk, true,  hk,     u), v03 + (size_t)u * 512u + hk * 128u);
                    dequant_q80_head_to_bf16(q8_bo_q_cptr(base, cap_blk, true,  hk + 4, u), q8_bo_sc_cptr(base, cap_blk, true,  hk + 4, u), v47 + (size_t)u * 512u + hk * 128u);
                }
                return;
            }
            if (kv_mode == KV_BF16) {
                std::memcpy(k03 + (size_t)u * 512, kv.k_bf16.data() + (size_t)u * 1024, 512 * 2);
                std::memcpy(k47 + (size_t)u * 512, kv.k_bf16.data() + (size_t)u * 1024 + 512, 512 * 2);
                std::memcpy(v03 + (size_t)u * 512, kv.v_bf16.data() + (size_t)u * 1024, 512 * 2);
                std::memcpy(v47 + (size_t)u * 512, kv.v_bf16.data() + (size_t)u * 1024 + 512, 512 * 2);
                return;
            }
            const bool k_q4 = (kv_mode == KV_Q4);
            const bool v_q4 = (kv_mode == KV_K8V4 || kv_mode == KV_Q4);
            const size_t q8_base = (size_t)u * 8u * 128u;
            const size_t q4_base = (size_t)u * 8u * 64u;
            const size_t s_base  = (size_t)u * 8u * 4u;
            if (k_q4) {
                dequant_q40_4heads_to_bf16(kv.k_q4.data() + q4_base,       kv.k_sc.data() + s_base,      k03 + (size_t)u * 512u);
                dequant_q40_4heads_to_bf16(kv.k_q4.data() + q4_base + 256, kv.k_sc.data() + s_base + 16, k47 + (size_t)u * 512u);
            } else {
                dequant_q80_4heads_to_bf16(kv.k_q8.data() + q8_base,       kv.k_sc.data() + s_base,      k03 + (size_t)u * 512u);
                dequant_q80_4heads_to_bf16(kv.k_q8.data() + q8_base + 512, kv.k_sc.data() + s_base + 16, k47 + (size_t)u * 512u);
            }
            if (v_q4) {
                dequant_q40_4heads_to_bf16(kv.v_q4.data() + q4_base,       kv.v_sc.data() + s_base,      v03 + (size_t)u * 512u);
                dequant_q40_4heads_to_bf16(kv.v_q4.data() + q4_base + 256, kv.v_sc.data() + s_base + 16, v47 + (size_t)u * 512u);
            } else {
                dequant_q80_4heads_to_bf16(kv.v_q8.data() + q8_base,       kv.v_sc.data() + s_base,      v03 + (size_t)u * 512u);
                dequant_q80_4heads_to_bf16(kv.v_q8.data() + q8_base + 512, kv.v_sc.data() + s_base + 16, v47 + (size_t)u * 512u);
            }
        }, total_kv >= 32);
        if (L_end_pad > (uint32_t)total_kv) {
            const size_t pb = (size_t)(L_end_pad - total_kv) * 512u * 2;
            const size_t po = (size_t)total_kv * 512u;
            std::memset(k03 + po, 0, pb);
            std::memset(k47 + po, 0, pb);
            std::memset(v03 + po, 0, pb);
            std::memset(v47 + po, 0, pb);
        }
        attn_kv_bo.sync_to_device_bytes((size_t)L_end_pad * 2048u * sizeof(bf16));

        const AttnKey akey{(uint32_t)start_pos, L_end_pad, L_end_pad};
        auto rit = attn_runs.find(akey);
        if (rit == attn_runs.end()) {
            auto ait = attn_apps.find(akey);
            if (ait == attn_apps.end()) {
                auto app = std::make_unique<npu_app>(attn_mgr->create_app());
                nb43_q4k::gen_nb43_attn_pf_gqa16_1call_seq(app->seq(), (uint32_t)start_pos, L_end_pad, L_end_pad);
                ait = attn_apps.emplace(akey, std::move(app)).first;
            }
            rit = attn_runs.emplace(akey, ait->second->create_run(attn_y_bo, attn_q_bo, attn_kv_bo)).first;
        }

        // Contiguous 48-head 1-call path: zero CPU head-group transpose, single XRT launch!
        uint16_t* q_dst = reinterpret_cast<uint16_t*>(attn_q_bo.data());
        const uint16_t* y_src = reinterpret_cast<const uint16_t*>(attn_y_bo.data());
        nb43_pool::parallel_for(L, [&](int t) {
            f32_to_bf16_fast(q_buf + (size_t)t * q_stride, q_dst + (size_t)t * QDIM, QDIM);
        }, L >= 32);
        if (L_pad > (uint32_t)L) {
            std::memset(q_dst + (size_t)L * QDIM, 0, (size_t)(L_pad - L) * QDIM * 2u);
        }
        attn_q_bo.sync_to_device_bytes((size_t)L_pad * QDIM * sizeof(bf16));
        rit->second.start();
        rit->second.wait();
        attn_y_bo.sync_from_device_bytes((size_t)L * QDIM * sizeof(bf16));
        nb43_pool::parallel_for(L, [&](int t) {
            bf16_to_f32_fast(y_src + (size_t)t * QDIM, out_buf + (size_t)t * o_stride, QDIM);
        }, L >= 32);
    }
    using AttnKey = std::tuple<uint32_t, uint32_t, uint32_t>;

    // ---- Core Forward (single slot, arbitrary L) ----

    void embed_tokens(const int* ids, int L, float* dst) const {
        nb43_pool::parallel_for(L, [&](int t) {
            const int tid = std::clamp(ids[t], 0, VOCAB - 1);
            const int8_t* qp = emb_q.data() + (size_t)tid * H;
            const uint16_t* sp = emb_s.data() + (size_t)tid * (H / 32);
            float* out = dst + (size_t)t * H;
            for (int g = 0; g < H / 32; ++g) {
                const float d = bf16_to_f32_scalar(sp[g]);
                for (int i = 0; i < 32; ++i) out[g * 32 + i] = (float)qp[g * 32 + i] * d;
            }
        }, L >= 8);
    }

    void swiglu_and_scale(const float* gu, float* mid, int L, const float* inv_s_dn) const {
        nb43_pool::parallel_for(L, [&](int t) {
            const float* row = gu + (size_t)t * GU_DIM;
            float* out = mid + (size_t)t * FF;
            for (int g = 0; g < FF / 512; ++g) {
                const float* gp = gu_is_up_gate ? (row + g * 1024 + 512) : (row + g * 1024);
                const float* up = gu_is_up_gate ? (row + g * 1024)       : (row + g * 1024 + 512);
                float* op = out + g * 512;
                const float* sp = inv_s_dn + g * 512;
#if defined(__AVX512F__)
                for (int j = 0; j < 512; j += 16) {
                    const __m512 gv = _mm512_loadu_ps(gp + j);
                    const __m512 uv = _mm512_loadu_ps(up + j);
                    const __m512 sv = _mm512_loadu_ps(sp + j);
                    _mm512_storeu_ps(op + j, _mm512_mul_ps(_mm512_mul_ps(silu_ps_avx512(gv), uv), sv));
                }
#else
                for (int j = 0; j < 512; ++j) {
                    op[j] = siluf(gp[j]) * up[j] * sp[j];
                }
#endif
            }
        }, L >= 16);
    }

    void clone_kv_layer_loop0_to_loop1(SlotState& st, int i, int from_pos, int to_pos) {
        if (to_pos <= from_pos) return;
        const size_t nrows = (size_t)(to_pos - from_pos);
        const auto& src = st.kv[i];
        auto& dst = st.kv[N_LAYERS + i];
        ensure_kv_cap(dst, to_pos);
        if (src.q8.cap > 0 && dst.q8.cap > 0) {
            const uint8_t* sb = src.q8.bo.data();
            uint8_t* db = dst.q8.bo.data();
            const int scb = src.q8.cap / 16;
            const int dcb = dst.q8.cap / 16;
            for (int p = from_pos; p < to_pos; ++p) {
                for (int hk = 0; hk < N_HEAD_KV; ++hk) {
                    std::memcpy(q8_bo_q_ptr(db, dcb, false, hk, p), q8_bo_q_cptr(sb, scb, false, hk, p), HEAD_DIM);
                    std::memcpy(q8_bo_q_ptr(db, dcb, true,  hk, p), q8_bo_q_cptr(sb, scb, true,  hk, p), HEAD_DIM);
                    std::memcpy(q8_bo_sc_ptr(db, dcb, false, hk, p), q8_bo_sc_cptr(sb, scb, false, hk, p), 8u);
                    std::memcpy(q8_bo_sc_ptr(db, dcb, true,  hk, p), q8_bo_sc_cptr(sb, scb, true,  hk, p), 8u);
                }
            }
            if (from_pos < dst.q8.synced_len) dst.q8.synced_len = from_pos;
            rebuild_page_kminmax_range(dst.q8, from_pos, to_pos);
            return;
        }
        if (kv_mode == KV_BF16) {
            const size_t row = (size_t)N_HEAD_KV * HEAD_DIM;
            std::memcpy(dst.k_bf16.data() + (size_t)from_pos * row, src.k_bf16.data() + (size_t)from_pos * row, nrows * row * 2u);
            std::memcpy(dst.v_bf16.data() + (size_t)from_pos * row, src.v_bf16.data() + (size_t)from_pos * row, nrows * row * 2u);
            return;
        }
        const size_t q8_row = (size_t)N_HEAD_KV * HEAD_DIM;
        const size_t q4_row = (size_t)N_HEAD_KV * (HEAD_DIM / 2);
        const size_t s_row  = (size_t)N_HEAD_KV * 4u;
        if (kv_mode == KV_Q4) std::memcpy(dst.k_q4.data() + (size_t)from_pos * q4_row, src.k_q4.data() + (size_t)from_pos * q4_row, nrows * q4_row);
        else                  std::memcpy(dst.k_q8.data() + (size_t)from_pos * q8_row, src.k_q8.data() + (size_t)from_pos * q8_row, nrows * q8_row);
        if (kv_mode == KV_Q8) std::memcpy(dst.v_q8.data() + (size_t)from_pos * q8_row, src.v_q8.data() + (size_t)from_pos * q8_row, nrows * q8_row);
        else                  std::memcpy(dst.v_q4.data() + (size_t)from_pos * q4_row, src.v_q4.data() + (size_t)from_pos * q4_row, nrows * q4_row);
        std::memcpy(dst.k_sc.data() + (size_t)from_pos * s_row, src.k_sc.data() + (size_t)from_pos * s_row, nrows * s_row * 2u);
        std::memcpy(dst.v_sc.data() + (size_t)from_pos * s_row, src.v_sc.data() + (size_t)from_pos * s_row, nrows * s_row * 2u);
    }

    void clone_kv_loop0_to_loop1(SlotState& st, int from_pos, int to_pos) {
        if (to_pos <= from_pos) return;
        nb43_pool::parallel_for(N_LAYERS, [&](int i) {
            clone_kv_layer_loop0_to_loop1(st, i, from_pos, to_pos);
        }, true);
    }

    void run_loop_diag(const SlotState& st, int from_pos, int to_pos, const float* loop0_logits, const float* full_logits) {
        const int n_tok = std::min(to_pos - from_pos, 64);
        if (n_tok <= 0) return;
        std::fprintf(stderr, "[nb43-loopdiag] Comparing loop0 vs loop1 KV over %d tok [%d..%d) (kv=%s):\n",
                     n_tok, from_pos, from_pos + n_tok, kv_mode_name(kv_mode));
        float k0[HEAD_DIM], k1[HEAD_DIM], v0[HEAD_DIM], v1[HEAD_DIM];
        for (int i = 0; i < N_LAYERS; ++i) {
            double kdot = 0, kn0 = 0, kn1 = 0;
            double vdot = 0, vn0 = 0, vn1 = 0;
            for (int t = 0; t < n_tok; ++t) {
                const int pos = from_pos + t;
                for (int hk = 0; hk < N_HEAD_KV; ++hk) {
                    dequant_kv_head_f32(st.kv[i],            false, pos, hk, k0);
                    dequant_kv_head_f32(st.kv[N_LAYERS + i], false, pos, hk, k1);
                    dequant_kv_head_f32(st.kv[i],            true,  pos, hk, v0);
                    dequant_kv_head_f32(st.kv[N_LAYERS + i], true,  pos, hk, v1);
                    for (int d = 0; d < HEAD_DIM; ++d) {
                        kdot += (double)k0[d] * k1[d]; kn0 += (double)k0[d] * k0[d]; kn1 += (double)k1[d] * k1[d];
                        vdot += (double)v0[d] * v1[d]; vn0 += (double)v0[d] * v0[d]; vn1 += (double)v1[d] * v1[d];
                    }
                }
            }
            const double kcos = (kn0 > 0 && kn1 > 0) ? kdot / (std::sqrt(kn0) * std::sqrt(kn1)) : 0.0;
            const double vcos = (vn0 > 0 && vn1 > 0) ? vdot / (std::sqrt(vn0) * std::sqrt(vn1)) : 0.0;
            const double krat = (kn0 > 0) ? std::sqrt(kn1 / kn0) : 0.0;
            const double vrat = (vn0 > 0) ? std::sqrt(vn1 / vn0) : 0.0;
            std::fprintf(stderr, "[nb43-loopdiag]   L%02d: K_cos=%.4f (||K1||/||K0||=%.3f)  V_cos=%.4f (||V1||/||V0||=%.3f)\n",
                         i, kcos, krat, vcos, vrat);
        }
        if (loop0_logits) dump_xref("loop0_only", loop0_logits);
        if (full_logits)  dump_xref("full_2loop", full_logits);
        std::fflush(stderr);
    }

    void forward_chunk(SlotState& st, const int* ids, int L, bool compute_last_logits, float* last_logits_out, bool loop0_only = false, bool selective_l1 = false) {
        const int start_pos = st.ctx;
        ensure_rope(start_pos + L);
        ensure_scratch(L);

        auto now = [] { return std::chrono::steady_clock::now(); };
        auto t0 = now();
        embed_tokens(ids, L, s_x.data());
        if (profile_level > 0) p_emb += ms_between(t0, now());

        std::vector<float> diag_l0_logits;
        const bool run_l0_only = loop0_only || eval_loop0_only;
        const int run_loops = run_l0_only ? 1 : N_LOOPS;
        for (int loop = 0; loop < run_loops; ++loop) {
            for (int i = 0; i < N_LAYERS; ++i) {
                if (loop == 1 && selective_l1 && (i < prefill_l1_start || i >= prefill_l1_end)) {
                    clone_kv_layer_loop0_to_loop1(st, i, start_pos, start_pos + L);
                    continue;
                }
                const int kv_idx = loop * N_LAYERS + i;
                auto& kv = st.kv[kv_idx];
                ensure_kv_cap(kv, start_pos + L);

                t0 = now();
                nb43_pool::parallel_for(L, [&](int t) {
                    rms_norm_copy(s_x.data() + (size_t)t * H, s_h.data() + (size_t)t * H, H, in_norm[i].data(), RMS_EPS);
                }, L >= 4);
                if (profile_level > 0) p_rms += ms_between(t0, now());

                t0 = now();
                mm_layer(i, 0, s_h.data(), L, H, QKV_DIM, s_qkv.data());
                if (profile_level > 0) p_qkv += ms_between(t0, now());

                // Apply RoPE & store K/V
                t0 = now();
                nb43_pool::parallel_for(L, [&](int t) {
                    float* qkv = s_qkv.data() + (size_t)t * QKV_DIM;
                    float* qp = qkv;
                    float* kp = qkv + QDIM;
                    float* vp = kp + KDIM;
                    const int pos = start_pos + t;
                    for (int h = 0; h < N_HEAD; ++h) apply_rope_inplace(qp + h * HEAD_DIM, pos);
                    for (int hk = 0; hk < N_HEAD_KV; ++hk) apply_rope_inplace(kp + hk * HEAD_DIM, pos);
                    store_kv_row(kv, pos, kp, vp);
                }, L >= 4);

                const bool do_npu_attn = use_npu_attn && L >= attn_min_L && (start_pos % 128 == 0);
                if (do_npu_attn) {
                    attn_npu_prefill(kv, s_qkv.data(), L, QKV_DIM, start_pos, s_att.data(), QDIM);
                } else {
                    attn_cpu_gqa(kv, s_qkv.data(), L, QKV_DIM, start_pos, s_att.data(), QDIM);
                }
                if (profile_level > 0) p_attn += ms_between(t0, now());

                nb43_pool::parallel_for(L, [&](int t) {
                    vec_mul_inplace(s_att.data() + (size_t)t * QDIM, inv_s_o[i].data(), QDIM);
                }, L >= 4);

                t0 = now();
                mm_layer(i, 1, s_att.data(), L, QDIM, H, s_o.data());
                if (profile_level > 0) p_o += ms_between(t0, now());

                nb43_pool::parallel_for(L, [&](int t) {
                    vec_add_inplace(s_x.data() + (size_t)t * H, s_o.data() + (size_t)t * H, H);
                }, L >= 4);

                t0 = now();
                nb43_pool::parallel_for(L, [&](int t) {
                    rms_norm_copy(s_x.data() + (size_t)t * H, s_h.data() + (size_t)t * H, H, post_norm[i].data(), RMS_EPS);
                }, L >= 4);
                if (profile_level > 0) p_rms += ms_between(t0, now());

                t0 = now();
                if (use_pf_glu && use_npu_pf_q4k && npu_active && L >= prefill_min_L) {
                    run_pf_q4k_glu(i, s_h.data(), L, H, FF, inv_s_down[i].data(), s_mid.data());
                    if (profile_level > 0) p_gu += ms_between(t0, now());
                } else {
                    mm_layer(i, 2, s_h.data(), L, H, GU_DIM, s_gu.data());
                    if (profile_level > 0) p_gu += ms_between(t0, now());

                    t0 = now();
                    swiglu_and_scale(s_gu.data(), s_mid.data(), L, inv_s_down[i].data());
                    if (profile_level > 0) p_swiglu += ms_between(t0, now());
                }

                t0 = now();
                mm_layer(i, 3, s_mid.data(), L, FF, H, s_dn.data());
                if (profile_level > 0) p_dn += ms_between(t0, now());

                nb43_pool::parallel_for(L, [&](int t) {
                    vec_add_inplace(s_x.data() + (size_t)t * H, s_dn.data() + (size_t)t * H, H);
                }, L >= 4);
                if (df2.loaded && st.df_valid && !loop0_only && !(selective_l1 && prefill_l1_end <= 18) && (start_pos + L <= df2_max_ctx)) {
                    const int ds = df2_target_slot(loop * N_LAYERS + i);
                    if (ds >= 0) {
                        const size_t need = (size_t)L * nb43_df2::DF2_CTX_DIM;
                        if (df_chunk_cap.size() < need) df_chunk_cap.resize(need);
                        for (int t = 0; t < L; ++t) {
                            std::memcpy(df_chunk_cap.data() + (size_t)t * nb43_df2::DF2_CTX_DIM + (size_t)ds * H,
                                        s_x.data() + (size_t)t * H, H * sizeof(float));
                        }
                    }
                }
            }
            // CRITICAL: skip_loop_final_norm = false -> raw model.norm runs after BOTH loop 0 AND loop 1!
            if (!loop0_only) {
                t0 = now();
                nb43_pool::parallel_for(L, [&](int t) {
                    rms_norm_inplace(s_x.data() + (size_t)t * H, H, final_norm.data(), RMS_EPS);
                }, L >= 4);
                if (profile_level > 0) p_rms += ms_between(t0, now());
                if (do_loop_diag && !loop_diag_done && loop == 0 && L >= 4) {
                    float x_lh0[H];
                    std::memcpy(x_lh0, s_x.data() + (size_t)(L - 1) * H, H * sizeof(float));
                    vec_mul_inplace(x_lh0, inv_s_lmh.data(), H);
                    diag_l0_logits.resize(VOCAB);
                    run_lm_head(x_lh0, 1, diag_l0_logits.data());
                }
            }
        }

        st.ctx = start_pos + L;
        if (df2.loaded && !loop0_only && !(selective_l1 && prefill_l1_end <= 18)) {
            if (start_pos + L > df2_max_ctx) {
                st.df_valid = false;
                st.df_pending.clear();
            } else if (st.df_valid && st.df_kv_len + (int)(st.df_pending.size() / nb43_df2::DF2_CTX_DIM) == start_pos) {
                if (L >= 16) {
                    // Flush any pending rows first, then ingest this chunk directly into df_kv (keeps RAM tiny!)
                    if (!st.df_pending.empty()) {
                        const int np = (int)(st.df_pending.size() / nb43_df2::DF2_CTX_DIM);
                        df2_ingest_ctx(st, st.df_kv_len, st.df_pending.data(), np);
                        st.df_kv_len += np;
                        st.df_pending.clear();
                    }
                    df2_ingest_ctx(st, start_pos, df_chunk_cap.data(), L);
                    st.df_kv_len = start_pos + L;
                } else {
                    const size_t old_sz = st.df_pending.size();
                    st.df_pending.resize(old_sz + (size_t)L * nb43_df2::DF2_CTX_DIM);
                    std::memcpy(st.df_pending.data() + old_sz, df_chunk_cap.data(), (size_t)L * nb43_df2::DF2_CTX_DIM * sizeof(float));
                }
            } else if (start_pos == 0) {
                st.df_valid = true;
                st.df_kv_len = 0;
                st.df_pending.clear();
                df2_ingest_ctx(st, 0, df_chunk_cap.data(), L);
                st.df_kv_len = L;
            }
        } else if (df2.loaded && (loop0_only || (selective_l1 && prefill_l1_end <= 18))) {
            st.df_valid = false;
            st.df_pending.clear();
        }
        for (int t = 0; t < L; ++t) {
            st.recent_tokens.push_back(ids[t]);
        }
        if ((int)st.recent_tokens.size() > MAX_L) {
            const size_t drop = st.recent_tokens.size() - (size_t)MAX_L;
            st.recent_tokens.erase(st.recent_tokens.begin(), st.recent_tokens.begin() + drop);
            st.pl.reset();
        }

        if (compute_last_logits && last_logits_out) {
            t0 = now();
            float x_lh[H];
            std::memcpy(x_lh, s_x.data() + (size_t)(L - 1) * H, H * sizeof(float));
            vec_mul_inplace(x_lh, inv_s_lmh.data(), H);
            run_lm_head(x_lh, 1, last_logits_out);
            if (profile_level > 0) p_lmh += ms_between(t0, now());
        }
        if (do_loop_diag && !loop_diag_done && !run_l0_only && L >= 4) {
            run_loop_diag(st, start_pos, start_pos + L, diag_l0_logits.empty() ? nullptr : diag_l0_logits.data(),
                          compute_last_logits ? last_logits_out : nullptr);
            loop_diag_done = true;
        }

        if (profile_level > 0 && L == 1) {
            ++p_steps;
            if (p_steps % 20 == 0) {
                const double inv = 1.0 / p_steps;
                std::fprintf(stderr, "[nb43-prof] %d tok: emb=%.2f rms=%.2f qkv=%.2f attn=%.2f o=%.2f gu=%.2f swiglu=%.2f dn=%.2f lmh=%.2f ms/tok\n",
                             p_steps, p_emb*inv, p_rms*inv, p_qkv*inv, p_attn*inv, p_o*inv, p_gu*inv, p_swiglu*inv, p_dn*inv, p_lmh*inv);
            }
        }
    }

    // ---- Multi-slot M=8 batched decode (continuous batching!) ----

    int forward_multi_slot_step(int n, const int* slot_ids, const int* ids, const uint16_t** logits_ptr) {
        if (n <= 0 || n > max_batch_slots) { last_batch_err = "invalid batch size"; return -1; }
        for (int b = 0; b < n; ++b) {
            if (slot_ids[b] < 0 || slot_ids[b] >= max_batch_slots) { last_batch_err = "slot out of range"; return -1; }
            ensure_slot(slot_ids[b]);
        }
        batch_logits.resize((size_t)n * VOCAB);
        if (n == 1) {
            ensure_scratch(1);
            if (npu_active && !do_xref) {
                forward_chunk(slots[slot_ids[0]], ids, 1, true, nullptr);
                float x_lh[H];
                std::memcpy(x_lh, s_x.data(), H * sizeof(float));
                vec_mul_inplace(x_lh, inv_s_lmh.data(), H);
                nb43_q4k::pack_x_m1(reinterpret_cast<uint16_t*>(x_bo_m1.data()), x_lh, H, VOCAB_PAD / 1024, 0, 0, 1, has_nb43_mvm ? 12 : 0);
                x_bo_m1.sync_to_device_bytes((size_t)nb43::Q4K_M1_X_BF16 * sizeof(bf16));
                mvm_lmh.start();
                mvm_lmh.wait();
                y_bo_m1.sync_from_device_bytes((size_t)VOCAB * sizeof(bf16));
                std::memcpy(batch_logits.data(), y_bo_m1.data(), (size_t)VOCAB * sizeof(uint16_t));
            } else {
                forward_chunk(slots[slot_ids[0]], ids, 1, true, sc_lh.data());
                f32_to_bf16_fast(sc_lh.data(), batch_logits.data(), VOCAB);
            }
            *logits_ptr = batch_logits.data();
            return 0;
        }

        int max_pos = 0;
        for (int b = 0; b < n; ++b) max_pos = std::max(max_pos, slots[slot_ids[b]].ctx);
        ensure_rope(max_pos + 1);
        ensure_scratch(n);

        embed_tokens(ids, n, s_x.data());

        for (int loop = 0; loop < N_LOOPS; ++loop) {
            for (int i = 0; i < N_LAYERS; ++i) {
                const int kv_idx = loop * N_LAYERS + i;
                for (int b = 0; b < n; ++b) ensure_kv_cap(slots[slot_ids[b]].kv[kv_idx], slots[slot_ids[b]].ctx + 1);

                nb43_pool::parallel_for(n, [&](int b) {
                    rms_norm_copy(s_x.data() + (size_t)b * H, s_h.data() + (size_t)b * H, H, in_norm[i].data(), RMS_EPS);
                }, n >= 2);
                mm_layer(i, 0, s_h.data(), n, H, QKV_DIM, s_qkv.data());

                if (n == 1) {
                    SlotState& st = slots[slot_ids[0]];
                    const int pos = st.ctx;
                    float* qkv = s_qkv.data();
                    for (int h = 0; h < N_HEAD; ++h) apply_rope_inplace(qkv + h * HEAD_DIM, pos);
                    for (int hk = 0; hk < N_HEAD_KV; ++hk) apply_rope_inplace(qkv + QDIM + hk * HEAD_DIM, pos);
                    store_kv_row(st.kv[kv_idx], pos, qkv + QDIM, qkv + QDIM + KDIM);
                    if (target_uses_q8_bo() && (pos + 1) >= attn_dec_min_L && (pos + 1) <= st.kv[kv_idx].q8.cap) {
                        attn_npu_dec_q8_auto(st.kv[kv_idx].q8, qkv, 1, QKV_DIM, pos, pos + 1, s_att.data(), QDIM);
                    } else if (use_npu_attn_dec && (pos + 1) >= attn_dec_min_L && (pos + 1) <= st.kv[kv_idx].dec_kv_cap) {
                        attn_npu_dec(st.kv[kv_idx], qkv, pos + 1, s_att.data());
                    } else {
                        attn_cpu_gqa(st.kv[kv_idx], qkv, 1, QKV_DIM, pos, s_att.data(), QDIM, true);
                    }
                    vec_mul_inplace(s_att.data(), inv_s_o[i].data(), QDIM);
                } else {
                    nb43_pool::parallel_for(n, [&](int b) {
                        SlotState& st = slots[slot_ids[b]];
                        const int pos = st.ctx;
                        float* qkv = s_qkv.data() + (size_t)b * QKV_DIM;
                        for (int h = 0; h < N_HEAD; ++h) apply_rope_inplace(qkv + h * HEAD_DIM, pos);
                        for (int hk = 0; hk < N_HEAD_KV; ++hk) apply_rope_inplace(qkv + QDIM + hk * HEAD_DIM, pos);
                        store_kv_row(st.kv[kv_idx], pos, qkv + QDIM, qkv + QDIM + KDIM);
                        attn_cpu_gqa(st.kv[kv_idx], qkv, 1, QKV_DIM, pos, s_att.data() + (size_t)b * QDIM, QDIM, false);
                        vec_mul_inplace(s_att.data() + (size_t)b * QDIM, inv_s_o[i].data(), QDIM);
                    }, true);
                }

                mm_layer(i, 1, s_att.data(), n, QDIM, H, s_o.data());
                nb43_pool::parallel_for(n, [&](int b) {
                    vec_add_inplace(s_x.data() + (size_t)b * H, s_o.data() + (size_t)b * H, H);
                    rms_norm_copy(s_x.data() + (size_t)b * H, s_h.data() + (size_t)b * H, H, post_norm[i].data(), RMS_EPS);
                }, n >= 2);
                mm_layer(i, 2, s_h.data(), n, H, GU_DIM, s_gu.data());
                swiglu_and_scale(s_gu.data(), s_mid.data(), n, inv_s_down[i].data());
                mm_layer(i, 3, s_mid.data(), n, FF, H, s_dn.data());
                nb43_pool::parallel_for(n, [&](int b) {
                    vec_add_inplace(s_x.data() + (size_t)b * H, s_dn.data() + (size_t)b * H, H);
                }, n >= 2);
            }
            nb43_pool::parallel_for(n, [&](int b) {
                rms_norm_inplace(s_x.data() + (size_t)b * H, H, final_norm.data(), RMS_EPS);
            }, n >= 2);
        }

        nb43_pool::parallel_for(n, [&](int b) {
            SlotState& st = slots[slot_ids[b]];
            st.ctx += 1;
            st.recent_tokens.push_back(ids[b]);
            if ((int)st.recent_tokens.size() > MAX_L) {
                const size_t drop = st.recent_tokens.size() - (size_t)MAX_L;
                st.recent_tokens.erase(st.recent_tokens.begin(), st.recent_tokens.begin() + drop);
                st.pl.reset();
            }
            vec_mul_inplace(s_x.data() + (size_t)b * H, inv_s_lmh.data(), H);
        }, n >= 2);
        // lm_head M=8 zero-copy BF16 unpack directly into batch_logits!
        if (npu_active && use_npu_mvm8) {
            nb43_q4k::pack_x_mvm8_chunk(x_bo_m8.data(), s_x.data(), n, H, 0, H, VOCAB_PAD / 1024, 0, 0, 1, has_nb43_mvm8 ? 12 : 0);
            x_bo_m8.sync_to_device_bytes(nb43_q4k::Q4K_M8_CHUNK_BYTES);
            mvm8_lmh.start();
            mvm8_lmh.wait();
            y_bo_m8.sync_from_device_bytes((size_t)8 * VOCAB_PAD * sizeof(bf16));
            nb43_q4k::unpack_y_mvm8_bf16(reinterpret_cast<const uint16_t*>(y_bo_m8.data()), batch_logits.data(), n, VOCAB_PAD, VOCAB, VOCAB);
        } else {
            for (int b = 0; b < n; ++b) {
                run_lm_head(s_x.data() + (size_t)b * H, 1, sc_lh.data());
                f32_to_bf16_fast(sc_lh.data(), batch_logits.data() + (size_t)b * VOCAB, VOCAB);
            }
        }
        *logits_ptr = batch_logits.data();
        return 0;
    }

    // ---- O(1) Hybrid Prompt-Lookup (exact 6-gram hash over full recent_tokens up to MAX_L) ----

    static inline uint32_t pl_hash6(int a, int b, int c, int d, int e, int f) {
        uint64_t h = (uint64_t)(uint32_t)a * 0x9E3779B97F4A7C15ULL;
        h ^= (uint64_t)(uint32_t)b * 0xBF58476D1CE4E5B9ULL;
        h ^= (uint64_t)(uint32_t)c * 0x94D049BB133111EBULL;
        h ^= (uint64_t)(uint32_t)d * 0xD6E8FEB86659FD93ULL;
        h ^= (uint64_t)(uint32_t)e * 0xA0761D6478BD642FULL;
        h ^= (uint64_t)(uint32_t)f * 0xE7037ED1A0B428DBULL;
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 27;
        return (uint32_t)h & PromptLookupIdx::PL_MASK;
    }

    static void update_prompt_lookup(SlotState& st) {
        const auto& rt = st.recent_tokens;
        const int n = (int)rt.size();
        if (st.pl.lookup_indexed > n) {
            st.pl.reset();
        }
        if (st.pl.head4.empty()) {
            st.pl.head4.assign(1u << PromptLookupIdx::PL_BITS, -1);
            st.pl.lookup_indexed = 0;
        }
        const int start = std::max(5, st.pl.lookup_indexed);
        for (int i = start; i < n; ++i) {
            st.pl.head4[pl_hash6(rt[i - 5], rt[i - 4], rt[i - 3], rt[i - 2], rt[i - 1], rt[i])] = i;
        }
        st.pl.lookup_indexed = n;
    }

    static std::vector<int> draft_prompt_lookup(SlotState& st, int last_tok, int max_draft) {
        std::vector<int> out;
        if (max_draft <= 0 || st.recent_tokens.size() < 6) return out;
        update_prompt_lookup(st);
        const auto& rt = st.recent_tokens;
        const int n = (int)rt.size();
        const int a = rt[n - 5], b = rt[n - 4], c = rt[n - 3], d = rt[n - 2], e = rt[n - 1], f = last_tok;
        const int pos = st.pl.head4[pl_hash6(a, b, c, d, e, f)];
        if (pos >= 5 && pos + 1 < n &&
            rt[pos - 5] == a && rt[pos - 4] == b && rt[pos - 3] == c &&
            rt[pos - 2] == d && rt[pos - 1] == e && rt[pos] == f) {
            const int avail = std::min(max_draft, n - 1 - pos);
            if (avail >= 5) {
                out.reserve((size_t)avail);
                for (int k = 1; k <= avail; ++k) out.push_back(rt[pos + k]);
            }
        }
        return out;
    }

    // ---- N-gram Speculative Decoding (verify via M=8!) ----

    std::vector<int> draft_ngram(const std::vector<int>& history, int last_tok, int max_draft) const {
        std::vector<int> out;
        if (max_draft <= 0 || history.size() < 4) return out;
        const int n_hist = (int)history.size();
        // Match suffix [history[n_hist - gram + 1 .. n_hist - 1], last_tok] against earlier history
        for (int gram = std::min(6, n_hist); gram >= 2; --gram) {
            for (int pos = n_hist - gram - 1; pos >= 0; --pos) {
                bool match = true;
                for (int g = 0; g < gram; ++g) {
                    if (g == gram - 1) {
                        if (history[pos + g] != last_tok) { match = false; break; }
                    } else if (history[pos + g] != history[n_hist - gram + 1 + g]) { match = false; break; }
                }
                if (match) {
                    const int copy_start = pos + gram;
                    const int avail = std::min(max_draft, n_hist - copy_start);
                    if (avail > 0) {
                        for (int k = 0; k < avail; ++k) out.push_back(history[copy_start + k]);
                        return out;
                    }
                }
            }
        }
        return out;
    }

    // ---- DFlash2 Draft Model Helpers ----

    void df2_ensure_kv(nb43_df2::DF2KVLayer& kv, Q8BOState& q8, int need_len) const {
        if (use_npu_attn_dec_q8) {
            if (need_len > q8.cap) {
                ensure_q8_bo(q8, need_len, 2048);
                kv.cap = q8.cap;
            }
            return;
        }
        if (need_len <= kv.cap) return;
        const int new_cap = std::min(MAX_L, ((need_len + 511) / 512) * 512);
        const int cap_eff = std::max(new_cap, need_len);
        kv.k_q8.resize((size_t)cap_eff * N_HEAD_KV * HEAD_DIM);
        kv.v_q8.resize((size_t)cap_eff * N_HEAD_KV * HEAD_DIM);
        kv.k_sc.resize((size_t)cap_eff * N_HEAD_KV * 4u);
        kv.v_sc.resize((size_t)cap_eff * N_HEAD_KV * 4u);
        kv.cap = cap_eff;
    }

    void df2_store_kv_row(nb43_df2::DF2KVLayer& kv, Q8BOState& q8, int pos, const float* k_row, const float* v_row) const {
        if (q8.cap > 0) {
            uint8_t* base = q8.bo.data();
            const int cap_blk = q8.cap / 16;
            for (int hk = 0; hk < N_HEAD_KV; ++hk) {
                quant_q80_head(k_row + hk * HEAD_DIM, q8_bo_q_ptr(base, cap_blk, false, hk, pos), q8_bo_sc_ptr(base, cap_blk, false, hk, pos));
                quant_q80_head(v_row + hk * HEAD_DIM, q8_bo_q_ptr(base, cap_blk, true,  hk, pos), q8_bo_sc_ptr(base, cap_blk, true,  hk, pos));
            }
            if (pos < q8.synced_len) q8.synced_len = pos;
            update_page_kminmax(q8, pos, k_row);
            return;
        }
        const size_t q_off = (size_t)pos * N_HEAD_KV * HEAD_DIM;
        const size_t s_off = (size_t)pos * N_HEAD_KV * 4u;
        for (int hk = 0; hk < N_HEAD_KV; ++hk) {
            quant_q80_head(k_row + hk * HEAD_DIM, kv.k_q8.data() + q_off + hk * HEAD_DIM, kv.k_sc.data() + s_off + hk * 4u);
            quant_q80_head(v_row + hk * HEAD_DIM, kv.v_q8.data() + q_off + hk * HEAD_DIM, kv.v_sc.data() + s_off + hk * 4u);
        }
    }

    void df2_attn_noncausal(const nb43_df2::DF2KVLayer& kv, const Q8BOState& q8, const float* q_buf, int L, int q_stride, int kv_len, float* out_buf, int o_stride) {
        if (use_npu_attn_dec_q8 && q8.cap > 0 && kv_len >= attn_dec_min_L && kv_len <= q8.cap && L >= 1 && L <= 8) {
            // start_pos = kv_len => non-causal (every query row attends to all [0..kv_len) tokens!)
            if (df2_dense_attn) {
                attn_npu_dec_q8_dispatch(q8, q_buf, L, q_stride, kv_len, kv_len, out_buf, o_stride);
            } else {
                attn_npu_dec_q8_auto(q8, q_buf, L, q_stride, kv_len, kv_len, out_buf, o_stride);
            }
            return;
        }
        const bool use_q8_bo = (q8.cap > 0);
        const uint8_t* q8_base = use_q8_bo ? q8.bo.data() : nullptr;
        const int q8_cap_blk = use_q8_bo ? (q8.cap / 16) : 0;
        const float sc = 1.f / std::sqrt((float)HEAD_DIM);
        const size_t s_stride = ((size_t)(kv_len + 15) & ~(size_t)15u) + 17u;
        const size_t need_scores = (size_t)GQA_REP * s_stride;
        const size_t total_scores = (size_t)L * need_scores;
        for (int hk = 0; hk < N_HEAD_KV; ++hk) {
            if (attn_scores_buf[hk].size() < total_scores) attn_scores_buf[hk].resize(total_scores);
        }
        const bool par_attn = (kv_len >= 256);
        nb43_pool::parallel_for(N_HEAD_KV, [&](int hk) {
            float* scores = attn_scores_buf[hk].data();
            const size_t q_row_stride = (size_t)N_HEAD_KV * HEAD_DIM;
            const size_t s_row_stride = (size_t)N_HEAD_KV * 4u;
#if defined(__AVX512F__)
            // Batched non-causal attention: load & dequantize K[u] / V[u] ONCE for all L*6 Q heads!
            if (L <= 16) {
                float mx[16][GQA_REP];
                for (int t = 0; t < L; ++t)
                    for (int r = 0; r < GQA_REP; ++r) mx[t][r] = -1e30f;
                const int8_t* k_base = use_q8_bo ? nullptr : (kv.k_q8.data() + hk * HEAD_DIM);
                const uint16_t* ks_base = use_q8_bo ? nullptr : (kv.k_sc.data() + hk * 4u);
                for (int u = 0; u < kv_len; ++u) {
                    if (!use_q8_bo && u + 4 < kv_len) {
                        _mm_prefetch((const char*)(k_base + (size_t)(u + 4) * q_row_stride), _MM_HINT_T0);
                        _mm_prefetch((const char*)(k_base + (size_t)(u + 4) * q_row_stride + 64), _MM_HINT_T0);
                    }
                    const int8_t* ku = use_q8_bo ? q8_bo_q_cptr(q8_base, q8_cap_blk, false, hk, u) : (k_base + (size_t)u * q_row_stride);
                    const uint16_t* ksu = use_q8_bo ? q8_bo_sc_cptr(q8_base, q8_cap_blk, false, hk, u) : (ks_base + (size_t)u * s_row_stride);
                    const __m512 d0 = _mm512_set1_ps(bf16_to_f32_scalar(ksu[0]));
                    const __m512 d1 = _mm512_set1_ps(bf16_to_f32_scalar(ksu[1]));
                    const __m512 d2 = _mm512_set1_ps(bf16_to_f32_scalar(ksu[2]));
                    const __m512 d3 = _mm512_set1_ps(bf16_to_f32_scalar(ksu[3]));
                    const __m512 k0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +   0)))), d0);
                    const __m512 k1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +  16)))), d0);
                    const __m512 k2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +  32)))), d1);
                    const __m512 k3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +  48)))), d1);
                    const __m512 k4 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +  64)))), d2);
                    const __m512 k5 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +  80)))), d2);
                    const __m512 k6 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +  96)))), d3);
                    const __m512 k7 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku + 112)))), d3);
                    for (int t = 0; t < L; ++t) {
                        const float* qg = q_buf + (size_t)t * q_stride + (size_t)(hk * GQA_REP) * HEAD_DIM;
                        float* st_ptr = scores + (size_t)t * need_scores;
                        for (int r = 0; r < GQA_REP; ++r) {
                            const float* qr = qg + r * HEAD_DIM;
                            __m512 a0 = _mm512_mul_ps(_mm512_loadu_ps(qr +   0), k0);
                            __m512 a1 = _mm512_mul_ps(_mm512_loadu_ps(qr +  16), k1);
                            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qr +  32), k2, a0);
                            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(qr +  48), k3, a1);
                            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qr +  64), k4, a0);
                            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(qr +  80), k5, a1);
                            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qr +  96), k6, a0);
                            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(qr + 112), k7, a1);
                            const float dot = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1)) * sc;
                            st_ptr[(size_t)r * s_stride + u] = dot;
                            if (dot > mx[t][r]) mx[t][r] = dot;
                        }
                    }
                }
                for (int t = 0; t < L; ++t) {
                    float* st_ptr = scores + (size_t)t * need_scores;
                    for (int r = 0; r < GQA_REP; ++r) {
                        float* sr = st_ptr + (size_t)r * s_stride;
                        const __m512 vmx = _mm512_set1_ps(mx[t][r]);
                        __m512 vsum = _mm512_setzero_ps();
                        int u = 0;
                        for (; u + 16 <= kv_len; u += 16) {
                            const __m512 e = exp_ps_avx512(_mm512_sub_ps(_mm512_loadu_ps(sr + u), vmx));
                            _mm512_storeu_ps(sr + u, e);
                            vsum = _mm512_add_ps(vsum, e);
                        }
                        float denom = _mm512_reduce_add_ps(vsum);
                        for (; u < kv_len; ++u) { const float e = std::exp(sr[u] - mx[t][r]); sr[u] = e; denom += e; }
                        const float inv_d = 1.f / denom;
                        const __m512 vinv = _mm512_set1_ps(inv_d);
                        for (u = 0; u + 16 <= kv_len; u += 16) _mm512_storeu_ps(sr + u, _mm512_mul_ps(_mm512_loadu_ps(sr + u), vinv));
                        for (; u < kv_len; ++u) sr[u] *= inv_d;
                    }
                }
                alignas(64) float bacc[16][GQA_REP][HEAD_DIM];
                std::memset(bacc, 0, (size_t)L * sizeof(bacc[0]));
                const int8_t* v_base = use_q8_bo ? nullptr : (kv.v_q8.data() + hk * HEAD_DIM);
                const uint16_t* vs_base = use_q8_bo ? nullptr : (kv.v_sc.data() + hk * 4u);
                for (int u = 0; u < kv_len; ++u) {
                    float wmax = 0.f;
                    for (int t = 0; t < L; ++t) {
                        const float* st_ptr = scores + (size_t)t * need_scores;
                        for (int r = 0; r < GQA_REP; ++r) {
                            const float wv = st_ptr[(size_t)r * s_stride + u];
                            if (wv > wmax) wmax = wv;
                        }
                    }
                    if (wmax < 1e-7f) continue;
                    const int8_t* vu = use_q8_bo ? q8_bo_q_cptr(q8_base, q8_cap_blk, true, hk, u) : (v_base + (size_t)u * q_row_stride);
                    const uint16_t* vsu = use_q8_bo ? q8_bo_sc_cptr(q8_base, q8_cap_blk, true, hk, u) : (vs_base + (size_t)u * s_row_stride);
                    const __m512 d0 = _mm512_set1_ps(bf16_to_f32_scalar(vsu[0]));
                    const __m512 d1 = _mm512_set1_ps(bf16_to_f32_scalar(vsu[1]));
                    const __m512 d2 = _mm512_set1_ps(bf16_to_f32_scalar(vsu[2]));
                    const __m512 d3 = _mm512_set1_ps(bf16_to_f32_scalar(vsu[3]));
                    const __m512 v0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +   0)))), d0);
                    const __m512 v1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +  16)))), d0);
                    const __m512 v2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +  32)))), d1);
                    const __m512 v3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +  48)))), d1);
                    const __m512 v4 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +  64)))), d2);
                    const __m512 v5 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +  80)))), d2);
                    const __m512 v6 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +  96)))), d3);
                    const __m512 v7 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu + 112)))), d3);
                    for (int t = 0; t < L; ++t) {
                        const float* st_ptr = scores + (size_t)t * need_scores;
                        for (int r = 0; r < GQA_REP; ++r) {
                            const float wv = st_ptr[(size_t)r * s_stride + u];
                            if (wv < 1e-8f) continue;
                            const __m512 vw = _mm512_set1_ps(wv);
                            float* ar = bacc[t][r];
                            _mm512_store_ps(ar +   0, _mm512_fmadd_ps(vw, v0, _mm512_load_ps(ar +   0)));
                            _mm512_store_ps(ar +  16, _mm512_fmadd_ps(vw, v1, _mm512_load_ps(ar +  16)));
                            _mm512_store_ps(ar +  32, _mm512_fmadd_ps(vw, v2, _mm512_load_ps(ar +  32)));
                            _mm512_store_ps(ar +  48, _mm512_fmadd_ps(vw, v3, _mm512_load_ps(ar +  48)));
                            _mm512_store_ps(ar +  64, _mm512_fmadd_ps(vw, v4, _mm512_load_ps(ar +  64)));
                            _mm512_store_ps(ar +  80, _mm512_fmadd_ps(vw, v5, _mm512_load_ps(ar +  80)));
                            _mm512_store_ps(ar +  96, _mm512_fmadd_ps(vw, v6, _mm512_load_ps(ar +  96)));
                            _mm512_store_ps(ar + 112, _mm512_fmadd_ps(vw, v7, _mm512_load_ps(ar + 112)));
                        }
                    }
                }
                for (int t = 0; t < L; ++t) {
                    for (int r = 0; r < GQA_REP; ++r) {
                        std::memcpy(out_buf + (size_t)t * o_stride + (size_t)(hk * GQA_REP + r) * HEAD_DIM, bacc[t][r], HEAD_DIM * sizeof(float));
                    }
                }
                return;
            }
#endif
            alignas(64) float acc[GQA_REP][HEAD_DIM];
            for (int t = 0; t < L; ++t) {
                const float* qg = q_buf + (size_t)t * q_stride + (size_t)(hk * GQA_REP) * HEAD_DIM;
                float mx[GQA_REP];
                for (int r = 0; r < GQA_REP; ++r) mx[r] = -1e30f;
#if defined(__AVX512F__)
                const int8_t* k_base = use_q8_bo ? nullptr : (kv.k_q8.data() + hk * HEAD_DIM);
                const uint16_t* ks_base = use_q8_bo ? nullptr : (kv.k_sc.data() + hk * 4u);
                for (int u = 0; u < kv_len; ++u) {
                    if (!use_q8_bo && u + 4 < kv_len) {
                        _mm_prefetch((const char*)(k_base + (size_t)(u + 4) * q_row_stride), _MM_HINT_T0);
                        _mm_prefetch((const char*)(k_base + (size_t)(u + 4) * q_row_stride + 64), _MM_HINT_T0);
                    }
                    const int8_t* ku = use_q8_bo ? q8_bo_q_cptr(q8_base, q8_cap_blk, false, hk, u) : (k_base + (size_t)u * q_row_stride);
                    const uint16_t* ksu = use_q8_bo ? q8_bo_sc_cptr(q8_base, q8_cap_blk, false, hk, u) : (ks_base + (size_t)u * s_row_stride);
                    const __m512 d0 = _mm512_set1_ps(bf16_to_f32_scalar(ksu[0]));
                    const __m512 d1 = _mm512_set1_ps(bf16_to_f32_scalar(ksu[1]));
                    const __m512 d2 = _mm512_set1_ps(bf16_to_f32_scalar(ksu[2]));
                    const __m512 d3 = _mm512_set1_ps(bf16_to_f32_scalar(ksu[3]));
                    const __m512 k0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +   0)))), d0);
                    const __m512 k1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +  16)))), d0);
                    const __m512 k2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +  32)))), d1);
                    const __m512 k3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +  48)))), d1);
                    const __m512 k4 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +  64)))), d2);
                    const __m512 k5 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +  80)))), d2);
                    const __m512 k6 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku +  96)))), d3);
                    const __m512 k7 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(ku + 112)))), d3);
                    for (int r = 0; r < GQA_REP; ++r) {
                        const float* qr = qg + r * HEAD_DIM;
                        __m512 a0 = _mm512_mul_ps(_mm512_loadu_ps(qr +   0), k0);
                        __m512 a1 = _mm512_mul_ps(_mm512_loadu_ps(qr +  16), k1);
                        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qr +  32), k2, a0);
                        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(qr +  48), k3, a1);
                        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qr +  64), k4, a0);
                        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(qr +  80), k5, a1);
                        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qr +  96), k6, a0);
                        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(qr + 112), k7, a1);
                        const float dot = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1)) * sc;
                        scores[(size_t)r * s_stride + u] = dot;
                        if (dot > mx[r]) mx[r] = dot;
                    }
                }
                for (int r = 0; r < GQA_REP; ++r) {
                    float* sr = scores + (size_t)r * s_stride;
                    const __m512 vmx = _mm512_set1_ps(mx[r]);
                    __m512 vsum = _mm512_setzero_ps();
                    int u = 0;
                    for (; u + 16 <= kv_len; u += 16) {
                        const __m512 e = exp_ps_avx512(_mm512_sub_ps(_mm512_loadu_ps(sr + u), vmx));
                        _mm512_storeu_ps(sr + u, e);
                        vsum = _mm512_add_ps(vsum, e);
                    }
                    float denom = _mm512_reduce_add_ps(vsum);
                    for (; u < kv_len; ++u) { const float e = std::exp(sr[u] - mx[r]); sr[u] = e; denom += e; }
                    const float inv_d = 1.f / denom;
                    const __m512 vinv = _mm512_set1_ps(inv_d);
                    for (u = 0; u + 16 <= kv_len; u += 16) _mm512_storeu_ps(sr + u, _mm512_mul_ps(_mm512_loadu_ps(sr + u), vinv));
                    for (; u < kv_len; ++u) sr[u] *= inv_d;
                }
                std::memset(acc, 0, sizeof(acc));
                const int8_t* v_base = use_q8_bo ? nullptr : (kv.v_q8.data() + hk * HEAD_DIM);
                const uint16_t* vs_base = use_q8_bo ? nullptr : (kv.v_sc.data() + hk * 4u);
                for (int u = 0; u < kv_len; ++u) {
                    float wmax = 0.f, w[GQA_REP];
                    for (int r = 0; r < GQA_REP; ++r) { w[r] = scores[(size_t)r * s_stride + u]; if (w[r] > wmax) wmax = w[r]; }
                    if (wmax < 1e-7f) continue;
                    const int8_t* vu = use_q8_bo ? q8_bo_q_cptr(q8_base, q8_cap_blk, true, hk, u) : (v_base + (size_t)u * q_row_stride);
                    const uint16_t* vsu = use_q8_bo ? q8_bo_sc_cptr(q8_base, q8_cap_blk, true, hk, u) : (vs_base + (size_t)u * s_row_stride);
                    const __m512 d0 = _mm512_set1_ps(bf16_to_f32_scalar(vsu[0]));
                    const __m512 d1 = _mm512_set1_ps(bf16_to_f32_scalar(vsu[1]));
                    const __m512 d2 = _mm512_set1_ps(bf16_to_f32_scalar(vsu[2]));
                    const __m512 d3 = _mm512_set1_ps(bf16_to_f32_scalar(vsu[3]));
                    const __m512 v0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +   0)))), d0);
                    const __m512 v1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +  16)))), d0);
                    const __m512 v2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +  32)))), d1);
                    const __m512 v3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +  48)))), d1);
                    const __m512 v4 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +  64)))), d2);
                    const __m512 v5 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +  80)))), d2);
                    const __m512 v6 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu +  96)))), d3);
                    const __m512 v7 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vu + 112)))), d3);
                    for (int r = 0; r < GQA_REP; ++r) {
                        if (w[r] < 1e-8f) continue;
                        const __m512 vw = _mm512_set1_ps(w[r]);
                        float* ar = acc[r];
                        _mm512_store_ps(ar +   0, _mm512_fmadd_ps(vw, v0, _mm512_load_ps(ar +   0)));
                        _mm512_store_ps(ar +  16, _mm512_fmadd_ps(vw, v1, _mm512_load_ps(ar +  16)));
                        _mm512_store_ps(ar +  32, _mm512_fmadd_ps(vw, v2, _mm512_load_ps(ar +  32)));
                        _mm512_store_ps(ar +  48, _mm512_fmadd_ps(vw, v3, _mm512_load_ps(ar +  48)));
                        _mm512_store_ps(ar +  64, _mm512_fmadd_ps(vw, v4, _mm512_load_ps(ar +  64)));
                        _mm512_store_ps(ar +  80, _mm512_fmadd_ps(vw, v5, _mm512_load_ps(ar +  80)));
                        _mm512_store_ps(ar +  96, _mm512_fmadd_ps(vw, v6, _mm512_load_ps(ar +  96)));
                        _mm512_store_ps(ar + 112, _mm512_fmadd_ps(vw, v7, _mm512_load_ps(ar + 112)));
                    }
                }
                for (int r = 0; r < GQA_REP; ++r) {
                    std::memcpy(out_buf + (size_t)t * o_stride + (size_t)(hk * GQA_REP + r) * HEAD_DIM, acc[r], HEAD_DIM * sizeof(float));
                }
#else
                for (int u = 0; u < kv_len; ++u) {
                    const int8_t* ku = kv.k_q8.data() + (size_t)u * q_row_stride + hk * HEAD_DIM;
                    const uint16_t* ksu = kv.k_sc.data() + (size_t)u * s_row_stride + hk * 4u;
                    for (int r = 0; r < GQA_REP; ++r) {
                        const float dot = dot128_f32_q80(qg + r * HEAD_DIM, ku, ksu) * sc;
                        scores[(size_t)r * s_stride + u] = dot;
                        if (dot > mx[r]) mx[r] = dot;
                    }
                }
                for (int r = 0; r < GQA_REP; ++r) {
                    float* sr = scores + (size_t)r * s_stride;
                    float denom = 0.f;
                    for (int u = 0; u < kv_len; ++u) { const float e = std::exp(sr[u] - mx[r]); sr[u] = e; denom += e; }
                    const float inv_d = 1.f / denom;
                    float* dst = out_buf + (size_t)t * o_stride + (size_t)(hk * GQA_REP + r) * HEAD_DIM;
                    std::memset(dst, 0, HEAD_DIM * sizeof(float));
                    for (int u = 0; u < kv_len; ++u) {
                        const int8_t* vu = kv.v_q8.data() + (size_t)u * q_row_stride + hk * HEAD_DIM;
                        const uint16_t* vsu = kv.v_sc.data() + (size_t)u * s_row_stride + hk * 4u;
                        axpy128_q80(dst, sr[u] * inv_d, vu, vsu);
                    }
                }
#endif
            }
        }, par_attn);
    }

    // Ingest context target hidden states [n_tok, DF2_CTX_DIM] into st.df_kv[0..4] starting at pos_base.
    void df2_ingest_ctx(SlotState& st, int pos_base, const float* ctx_raw, int n_tok) {
        if (!df2.loaded || n_tok <= 0) return;
        ensure_rope(pos_base + n_tok);
        int off = 0;
        // Fast batched prefill path (M=64..512 via pf_apps) avoids thousands of tiny M=8 XRT launches.
        if (pf_mgr && (n_tok - off) >= 64) {
            constexpr int MAX_PF = 512;
            if (df_pf_ctx_h.size() < (size_t)MAX_PF * H) df_pf_ctx_h.resize((size_t)MAX_PF * H);
            if (df_pf_qkv.size() < (size_t)MAX_PF * QKV_DIM) df_pf_qkv.resize((size_t)MAX_PF * QKV_DIM);
            auto run_df2_pf = [&](size_t w_off, const float* x_in, int x_stride, int x_col_off,
                                  int L, int Dout, float* y_out, bool accum) {
                const auto geom = nb43_q4k::rtm_pick_geometry((uint32_t)L);
                const uint32_t covered = geom.covered;
                uint16_t* xp = reinterpret_cast<uint16_t*>(x_bo_pf.data());
                nb43_pool::parallel_for(L, [&](int t) {
                    f32_to_bf16_fast(x_in + (size_t)t * x_stride + x_col_off, xp + (size_t)t * H, H);
                }, L >= 16);
                if (covered > (uint32_t)L) {
                    std::memset(xp + (size_t)L * H, 0, (size_t)(covered - L) * H * 2);
                }
                x_bo_pf.sync_to_device_bytes((size_t)covered * H * sizeof(bf16));
                auto akey = std::make_tuple((size_t)0, geom.m, geom.blocks, (uint32_t)H, (uint32_t)Dout);
                auto ait = pf_apps.find(akey);
                if (ait == pf_apps.end()) {
                    auto app = std::make_unique<npu_app>(pf_mgr->create_app());
                    nb43_q4k::gen_nb43_prefill_q4k_single_seq(app->seq(), geom.m, geom.blocks, (uint32_t)H, (uint32_t)Dout, 0);
                    ait = pf_apps.emplace(akey, std::move(app)).first;
                }
                auto rkey = std::make_tuple(10000 + (int)(w_off & 0xFFFFF), (int)(w_off >> 20), 0, geom.m, geom.blocks);
                auto rit = pf_runs.find(rkey);
                if (rit == pf_runs.end()) {
                    rit = pf_runs.emplace(rkey, ait->second->create_run(y_bo_pf, x_bo_pf, bound_arg{&df2.bo, w_off})).first;
                }
                rit->second.start();
                rit->second.wait();
                y_bo_pf.sync_from_device_bytes((size_t)L * Dout * sizeof(bf16));
                const uint16_t* yp = reinterpret_cast<const uint16_t*>(y_bo_pf.data());
                if (!accum) {
                    nb43_pool::parallel_for(L, [&](int t) {
                        bf16_to_f32_fast(yp + (size_t)t * Dout, y_out + (size_t)t * Dout, Dout);
                    }, L >= 16);
                } else {
                    nb43_pool::parallel_for(L, [&](int t) {
                        float* dst = y_out + (size_t)t * Dout;
                        const uint16_t* src = yp + (size_t)t * Dout;
                        int j = 0;
#if defined(__AVX512F__)
                        for (; j + 16 <= Dout; j += 16) {
                            _mm512_storeu_ps(dst + j, _mm512_add_ps(_mm512_loadu_ps(dst + j), load_bf16_16(src + j)));
                        }
#endif
                        for (; j < Dout; ++j) dst[j] += bf16_to_f32_scalar(src[j]);
                    }, L >= 16);
                }
            };
            while ((n_tok - off) >= 64) {
                const int n = std::min(MAX_PF, n_tok - off);
                for (int c = 0; c < nb43_df2::DF2_N_TGT; ++c) {
                    run_df2_pf(df2.off_fc[c], ctx_raw + (size_t)off * nb43_df2::DF2_CTX_DIM,
                               nb43_df2::DF2_CTX_DIM, c * H, n, H, df_pf_ctx_h.data(), c > 0);
                }
                nb43_pool::parallel_for(n, [&](int t) {
                    rms_norm_inplace(df_pf_ctx_h.data() + (size_t)t * H, H, df2.hidden_norm.data(), RMS_EPS);
                }, n >= 8);
                for (int l = 0; l < nb43_df2::DF2_LAYERS; ++l) {
                    auto& L = df2.layers[l];
                    df2_ensure_kv(st.df_kv[l], st.df_q8[l], pos_base + off + n);
                    run_df2_pf(L.off_qkv, df_pf_ctx_h.data(), H, 0, n, QKV_DIM, df_pf_qkv.data(), false);
                    nb43_pool::parallel_for(n, [&](int t) {
                        float* kp = df_pf_qkv.data() + (size_t)t * QKV_DIM + QDIM;
                        float* vp = kp + KDIM;
                        for (int hk = 0; hk < N_HEAD_KV; ++hk) {
                            rms_norm_inplace(kp + hk * HEAD_DIM, HEAD_DIM, L.k_norm.data(), RMS_EPS);
                            apply_rope_inplace(kp + hk * HEAD_DIM, pos_base + off + t);
                        }
                        df2_store_kv_row(st.df_kv[l], st.df_q8[l], pos_base + off + t, kp, vp);
                    }, n >= 8);
                }
                off += n;
            }
        }
        const int kb_1[1] = {12};
        float tmp_y[nb43_df2::DF2_BLOCK * H];
        for (; off < n_tok; off += 8) {
            const int n = std::min(8, n_tok - off);
            std::memset(df2.ctx_h.data(), 0, (size_t)n * H * sizeof(float));
            // fc: 5 chunks of 3072 -> accumulate into df2.ctx_h
            for (int c = 0; c < nb43_df2::DF2_N_TGT; ++c) {
                nb43_q4k::pack_x_mvm8_chunk(x_bo_m8.data(), ctx_raw + (size_t)off * nb43_df2::DF2_CTX_DIM,
                                            n, nb43_df2::DF2_CTX_DIM, c * H, H, H / 1024, 0, 0, 1, has_nb43_mvm8 ? 12 : 0);
                x_bo_m8.sync_to_device_bytes(nb43_q4k::Q4K_M8_CHUNK_BYTES);
                df2.mvm8_fc[c].start();
                df2.mvm8_fc[c].wait();
                y_bo_m8.sync_from_device_bytes((size_t)8 * H * sizeof(bf16));
                nb43_q4k::unpack_y_mvm8(reinterpret_cast<const uint16_t*>(y_bo_m8.data()), tmp_y, n, H, H);
                for (int j = 0; j < n * H; ++j) df2.ctx_h[j] += tmp_y[j];
            }
            for (int t = 0; t < n; ++t) rms_norm_inplace(df2.ctx_h.data() + (size_t)t * H, H, df2.hidden_norm.data(), RMS_EPS);
            // Project K_ctx, V_ctx for each of the 5 draft layers
            for (int l = 0; l < nb43_df2::DF2_LAYERS; ++l) {
                auto& L = df2.layers[l];
                df2_ensure_kv(st.df_kv[l], st.df_q8[l], pos_base + off + n);
                run_m8_q4k(L.mvm8_qkv, df2.ctx_h.data(), n, H, 1, kb_1, QKV_DIM, false, df2.qkv.data(), QKV_DIM);
                for (int t = 0; t < n; ++t) {
                    float* kp = df2.qkv.data() + (size_t)t * QKV_DIM + QDIM;
                    float* vp = kp + KDIM;
                    for (int hk = 0; hk < N_HEAD_KV; ++hk) {
                        rms_norm_inplace(kp + hk * HEAD_DIM, HEAD_DIM, L.k_norm.data(), RMS_EPS);
                        apply_rope_inplace(kp + hk * HEAD_DIM, pos_base + off + t);
                    }
                    df2_store_kv_row(st.df_kv[l], st.df_q8[l], pos_base + off + t, kp, vp);
                }
            }
        }
    }

    std::vector<int> df2_propose(SlotState& st, int anchor_id, int cap_d) {
        if (!df2.loaded || !st.df_valid || st.ctx <= 0 || st.ctx > df2_max_ctx) return {};
        const int n_pending = (int)(st.df_pending.size() / nb43_df2::DF2_CTX_DIM);
        if (st.df_kv_len + n_pending != st.ctx) return {};
        auto t0 = std::chrono::steady_clock::now();
        if (n_pending > 0) {
            df2_ingest_ctx(st, st.df_kv_len, st.df_pending.data(), n_pending);
            st.df_kv_len += n_pending;
            st.df_pending.clear();
        }
        const int base_ctx = st.ctx;
        const int B = nb43_df2::DF2_BLOCK; // 8
        ensure_rope(base_ctx + B);
        int noise_ids[nb43_df2::DF2_BLOCK];
        noise_ids[0] = anchor_id;
        for (int t = 1; t < B; ++t) noise_ids[t] = nb43_df2::DF2_MASK_ID;
        embed_tokens(noise_ids, B, df2.x.data());

        const int kb_1[1] = {12};
        const int kb_2[2] = {12, 12};
        auto split_dyn = [&](const float* dyn_full) {
            constexpr int half = nb43_df2::DF2_CONV_K * nb43_df2::DF2_CONV_GROUPS; // 384
            for (int t = 0; t < B; ++t) {
                std::memcpy(df_dyn_prep.data() + (size_t)t * half, dyn_full + (size_t)t * nb43_df2::DF2_KPROJ_PAD,        half * sizeof(float));
                std::memcpy(df_dyn_fin.data()  + (size_t)t * half, dyn_full + (size_t)t * nb43_df2::DF2_KPROJ_PAD + half, half * sizeof(float));
            }
        };

        for (int l = 0; l < nb43_df2::DF2_LAYERS; ++l) {
            auto& L = df2.layers[l];
            df2_ensure_kv(st.df_kv[l], st.df_q8[l], base_ctx + B);
            for (int t = 0; t < B; ++t) rms_norm_copy(df2.x.data() + (size_t)t * H, df2.h.data() + (size_t)t * H, H, L.in_norm.data(), RMS_EPS);
            run_m8_q4k(L.mvm8_aconv, df2.h.data(), B, H, 1, kb_1, nb43_df2::DF2_KPROJ_PAD, false, df2.dyn.data(), nb43_df2::DF2_KPROJ_PAD);
            split_dyn(df2.dyn.data());
            nb43_df2::df2_grouped_conv(df2.h.data(), df_dyn_prep.data(), L.aconv_base.data(), B, df2.h_conv.data());

            run_m8_q4k(L.mvm8_qkv, df2.h_conv.data(), B, H, 1, kb_1, QKV_DIM, false, df2.qkv.data(), QKV_DIM);
            for (int t = 0; t < B; ++t) {
                float* qp = df2.qkv.data() + (size_t)t * QKV_DIM;
                float* kp = qp + QDIM;
                float* vp = kp + KDIM;
                for (int h = 0; h < N_HEAD; ++h) {
                    rms_norm_inplace(qp + h * HEAD_DIM, HEAD_DIM, L.q_norm.data(), RMS_EPS);
                    apply_rope_inplace(qp + h * HEAD_DIM, base_ctx + t);
                }
                for (int hk = 0; hk < N_HEAD_KV; ++hk) {
                    rms_norm_inplace(kp + hk * HEAD_DIM, HEAD_DIM, L.k_norm.data(), RMS_EPS);
                    apply_rope_inplace(kp + hk * HEAD_DIM, base_ctx + t);
                }
                df2_store_kv_row(st.df_kv[l], st.df_q8[l], base_ctx + t, kp, vp);
            }
            // Non-causal attention over [cached ctx, 8 noise] (noise KV overwritten next step)
            df2_attn_noncausal(st.df_kv[l], st.df_q8[l], df2.qkv.data(), B, QKV_DIM, base_ctx + B, df2.att.data(), QDIM);
            run_m8_q4k(L.mvm8_o, df2.att.data(), B, QDIM, 2, kb_2, H, true, df2.o.data(), H);
            nb43_df2::df2_grouped_conv(df2.o.data(), df_dyn_fin.data(), L.aconv_base.data() + 2 * H, B, df2.h_conv.data());
            vec_add_inplace(df2.x.data(), df2.h_conv.data(), B * H);

            for (int t = 0; t < B; ++t) rms_norm_copy(df2.x.data() + (size_t)t * H, df2.h.data() + (size_t)t * H, H, L.post_norm.data(), RMS_EPS);
            run_m8_q4k(L.mvm8_mconv, df2.h.data(), B, H, 1, kb_1, nb43_df2::DF2_KPROJ_PAD, false, df2.dyn.data(), nb43_df2::DF2_KPROJ_PAD);
            split_dyn(df2.dyn.data());
            nb43_df2::df2_grouped_conv(df2.h.data(), df_dyn_prep.data(), L.mconv_base.data(), B, df2.h_conv.data());

            run_m8_q4k(L.mvm8_gu, df2.h_conv.data(), B, H, 1, kb_1, GU_DIM, false, df2.gu.data(), GU_DIM);
            // DFlash2 gate_up is ALWAYS [gate_512 | up_512] unscaled! Single-threaded to avoid thread-pool wakeup thrashing.
            for (int t = 0; t < B; ++t) {
                const float* row = df2.gu.data() + (size_t)t * GU_DIM;
                float* out = df2.mid.data() + (size_t)t * FF;
                for (int g = 0; g < FF / 512; ++g) {
                    const float* gp = row + g * 1024;
                    const float* up = gp + 512;
                    float* op = out + g * 512;
#if defined(__AVX512F__)
                    for (int j = 0; j < 512; j += 16) {
                        _mm512_storeu_ps(op + j, _mm512_mul_ps(silu_ps_avx512(_mm512_loadu_ps(gp + j)), _mm512_loadu_ps(up + j)));
                    }
#else
                    for (int j = 0; j < 512; ++j) op[j] = siluf(gp[j]) * up[j];
#endif
                }
            }
            run_m8_q4k(L.mvm8_dn, df2.mid.data(), B, FF, 4, L.dn_k_blks, H, true, df2.dn.data(), H);
            nb43_df2::df2_grouped_conv(df2.dn.data(), df_dyn_fin.data(), L.mconv_base.data() + 2 * H, B, df2.h_conv.data());
            vec_add_inplace(df2.x.data(), df2.h_conv.data(), B * H);
        }

        // Final norm on positions 1..7 (7 draft tokens) -> shared target lm_head (apply inv_s_lmh!)
        const int n_d = std::min(cap_d, B - 1);
        for (int t = 0; t < n_d; ++t) {
            rms_norm_copy(df2.x.data() + (size_t)(t + 1) * H, df2.h_conv.data() + (size_t)t * H, H, df2.norm.data(), RMS_EPS);
            std::memcpy(df2.h.data() + (size_t)t * H, df2.h_conv.data() + (size_t)t * H, H * sizeof(float));
            vec_mul_inplace(df2.h.data() + (size_t)t * H, inv_s_lmh.data(), H);
        }
        nb43_q4k::pack_x_mvm8_chunk(x_bo_m8.data(), df2.h.data(), n_d, H, 0, H, VOCAB_PAD / 1024, 0, 0, 1, has_nb43_mvm8 ? 12 : 0);
        x_bo_m8.sync_to_device_bytes(nb43_q4k::Q4K_M8_CHUNK_BYTES);
        mvm8_lmh.start();
        mvm8_lmh.wait();
        y_bo_m8.sync_from_device_bytes((size_t)8 * VOCAB_PAD * sizeof(bf16));
        nb43_q4k::unpack_y_mvm8(reinterpret_cast<const uint16_t*>(y_bo_m8.data()), df2.draft_logits.data(), n_d, VOCAB_PAD, VOCAB_PAD, VOCAB);

        // Candidate selector hidden_proj runs on NPU (M=8 Q4_K padded to 1024 rows)
        run_m8_q4k(df2.mvm8_sel_hp, df2.h_conv.data(), n_d, H, 1, kb_1, nb43_df2::DF2_KPROJ_PAD, false, df2.sel_hp.data(), nb43_df2::DF2_KPROJ_PAD);
        auto draft = df2.select_greedy(df2.sel_hp.data(), df2.draft_logits.data(), n_d, anchor_id);
        df2_draft_ms += ms_between(t0, std::chrono::steady_clock::now());
        return draft;
    }

    std::vector<int> speculate(int last_token, int max_draft) {
        if (!spec_enabled || !use_npu_mvm8 || !spec_chooser || max_draft <= 0) return {};
        SlotState& st = slots[cur_slot];
        const int cap_d = std::min(max_draft, 7);
        bool used_df2 = false;
        bool used_lookup = false;
        std::vector<int> draft;
        if (use_hybrid_lookup && st.pl.lookup_cooldown == 0) {
            draft = draft_prompt_lookup(st, last_token, cap_d);
            if (!draft.empty()) used_lookup = true;
        } else if (st.pl.lookup_cooldown > 0) {
            --st.pl.lookup_cooldown;
        }
        if (draft.empty() && df2.loaded && st.df_valid && st.ctx > 0 && st.ctx <= df2_max_ctx) {
            draft = df2_propose(st, last_token, cap_d);
            if (!draft.empty()) used_df2 = true;
        }
        if (draft.empty()) {
            draft = draft_ngram(st.recent_tokens, last_token, cap_d);
        }
        if (draft.empty()) return {};

        auto tv0 = std::chrono::steady_clock::now();
        std::vector<int> batch;
        batch.reserve(1 + draft.size());
        batch.push_back(last_token);
        for (int t : draft) batch.push_back(t);
        const int L = (int)batch.size();
        const int base_ctx = st.ctx;
        const size_t base_hist = st.recent_tokens.size();

        const bool cap_df = df2.loaded && st.df_valid && (base_ctx + L <= df2_max_ctx);
        if (cap_df) {
            const size_t need = (size_t)L * nb43_df2::DF2_CTX_DIM;
            if (df_verify_cap.size() < need) df_verify_cap.resize(need);
        }

        ensure_rope(base_ctx + L);
        ensure_scratch(L);
        embed_tokens(batch.data(), L, s_x.data());
        for (int loop = 0; loop < N_LOOPS; ++loop) {
            for (int i = 0; i < N_LAYERS; ++i) {
                const int kv_idx = loop * N_LAYERS + i;
                auto& kv = st.kv[kv_idx];
                ensure_kv_cap(kv, base_ctx + L);
                for (int t = 0; t < L; ++t) {
                    rms_norm_copy(s_x.data() + (size_t)t * H, s_h.data() + (size_t)t * H, H, in_norm[i].data(), RMS_EPS);
                }
                mm_layer(i, 0, s_h.data(), L, H, QKV_DIM, s_qkv.data());
                for (int t = 0; t < L; ++t) {
                    float* qkv = s_qkv.data() + (size_t)t * QKV_DIM;
                    for (int h = 0; h < N_HEAD; ++h) apply_rope_inplace(qkv + h * HEAD_DIM, base_ctx + t);
                    for (int hk = 0; hk < N_HEAD_KV; ++hk) apply_rope_inplace(qkv + QDIM + hk * HEAD_DIM, base_ctx + t);
                    store_kv_row(kv, base_ctx + t, qkv + QDIM, qkv + QDIM + KDIM);
                }
                if (target_uses_q8_bo() && L <= 8 && (base_ctx + L) >= attn_dec_min_L && (base_ctx + L) <= kv.q8.cap) {
                    attn_npu_dec_q8_auto(kv.q8, s_qkv.data(), L, QKV_DIM, base_ctx, base_ctx + L, s_att.data(), QDIM);
                } else {
                    attn_cpu_gqa(kv, s_qkv.data(), L, QKV_DIM, base_ctx, s_att.data(), QDIM);
                }
                for (int t = 0; t < L; ++t) {
                    vec_mul_inplace(s_att.data() + (size_t)t * QDIM, inv_s_o[i].data(), QDIM);
                }
                mm_layer(i, 1, s_att.data(), L, QDIM, H, s_o.data());
                for (int t = 0; t < L; ++t) {
                    vec_add_inplace(s_x.data() + (size_t)t * H, s_o.data() + (size_t)t * H, H);
                    rms_norm_copy(s_x.data() + (size_t)t * H, s_h.data() + (size_t)t * H, H, post_norm[i].data(), RMS_EPS);
                }
                mm_layer(i, 2, s_h.data(), L, H, GU_DIM, s_gu.data());
                swiglu_and_scale(s_gu.data(), s_mid.data(), L, inv_s_down[i].data());
                mm_layer(i, 3, s_mid.data(), L, FF, H, s_dn.data());
                for (int t = 0; t < L; ++t) {
                    vec_add_inplace(s_x.data() + (size_t)t * H, s_dn.data() + (size_t)t * H, H);
                }
                if (cap_df) {
                    const int ds = df2_target_slot(loop * N_LAYERS + i);
                    if (ds >= 0) {
                        for (int t = 0; t < L; ++t) {
                            std::memcpy(df_verify_cap.data() + (size_t)t * nb43_df2::DF2_CTX_DIM + (size_t)ds * H,
                                        s_x.data() + (size_t)t * H, H * sizeof(float));
                        }
                    }
                }
            }
            for (int t = 0; t < L; ++t) {
                rms_norm_inplace(s_x.data() + (size_t)t * H, H, final_norm.data(), RMS_EPS);
            }
        }
        for (int t = 0; t < L; ++t) {
            vec_mul_inplace(s_x.data() + (size_t)t * H, inv_s_lmh.data(), H);
        }
        verify_logits.resize((size_t)L * VOCAB_PAD);
        nb43_q4k::pack_x_mvm8_chunk(x_bo_m8.data(), s_x.data(), L, H, 0, H, VOCAB_PAD / 1024, 0, 0, 1, has_nb43_mvm8 ? 12 : 0);
        x_bo_m8.sync_to_device_bytes(nb43_q4k::Q4K_M8_CHUNK_BYTES);
        mvm8_lmh.start();
        mvm8_lmh.wait();
        y_bo_m8.sync_from_device_bytes((size_t)8 * VOCAB_PAD * sizeof(bf16));
        nb43_q4k::unpack_y_mvm8(reinterpret_cast<const uint16_t*>(y_bo_m8.data()), verify_logits.data(), L, VOCAB_PAD, VOCAB_PAD, VOCAB);

        std::vector<int> accepted;
        for (int r = 0; r < L; ++r) {
            const float* row = verify_logits.data() + (size_t)r * VOCAB_PAD;
            const int chosen = spec_chooser(r, row, VOCAB);
            accepted.push_back(chosen);
            const bool is_eos = std::find(eos_ids.begin(), eos_ids.end(), chosen) != eos_ids.end();
            if (is_eos || r == (int)draft.size() || chosen != draft[r]) break;
        }
        const int keep_len = (int)accepted.size();
        st.ctx = base_ctx + keep_len;
        st.recent_tokens.resize(base_hist);
        for (int t = 0; t < keep_len; ++t) st.recent_tokens.push_back(batch[t]);
        if (cap_df) {
            const size_t old_sz = st.df_pending.size();
            st.df_pending.resize(old_sz + (size_t)keep_len * nb43_df2::DF2_CTX_DIM);
            std::memcpy(st.df_pending.data() + old_sz, df_verify_cap.data(), (size_t)keep_len * nb43_df2::DF2_CTX_DIM * sizeof(float));
        }
        spec_drafted += (uint64_t)draft.size();
        spec_accepted += (uint64_t)(keep_len - 1);
        ++spec_rounds;
        if (used_lookup) {
            lookup_drafted += (uint64_t)draft.size();
            lookup_accepted += (uint64_t)(keep_len - 1);
            ++lookup_rounds;
            lookup_verify_ms += ms_between(tv0, std::chrono::steady_clock::now());
            if (keep_len - 1 < 2) st.pl.lookup_cooldown = 2;
            if ((df2_stats_log || profile_level > 0) && (lookup_rounds % 5 == 0 || lookup_rounds == 1)) {
                std::fprintf(stderr, "[nb43-spec] lookup: rounds=%llu mean_tok=%.2f verify=%.2fms/r\n",
                             (unsigned long long)lookup_rounds,
                             (double)(lookup_accepted + lookup_rounds) / (double)lookup_rounds,
                             lookup_verify_ms / (double)lookup_rounds);
                std::fflush(stderr);
            }
        }
        if (used_df2) {
            df2_drafted += (uint64_t)draft.size();
            df2_accepted += (uint64_t)(keep_len - 1);
            ++df2_rounds;
            df2_verify_ms += ms_between(tv0, std::chrono::steady_clock::now());
            if ((df2_stats_log || profile_level > 0) && (df2_rounds % 20 == 0 || df2_rounds == 1)) {
                std::fprintf(stderr, "[nb43-spec] df2: rounds=%llu mean_tok=%.2f draft=%.2fms/r verify=%.2fms/r\n",
                             (unsigned long long)df2_rounds,
                             (double)(df2_accepted + df2_rounds) / (double)df2_rounds,
                             df2_draft_ms / (double)df2_rounds,
                             df2_verify_ms / (double)df2_rounds);
                std::fflush(stderr);
            }
        }
        return accepted;
    }

    // ---- Probes & XREF ----

    void dump_xref(const char* tag, const float* logits) const {
        float mx = -1e30f;
        for (int i = 0; i < VOCAB; ++i) mx = std::max(mx, logits[i]);
        double sum = 0.0;
        for (int i = 0; i < VOCAB; ++i) sum += std::exp((double)(logits[i] - mx));
        const float lse = mx + (float)std::log(sum);
        std::vector<std::pair<float, int>> top;
        top.reserve(VOCAB);
        for (int i = 0; i < VOCAB; ++i) top.emplace_back(logits[i] - lse, i);
        std::partial_sort(top.begin(), top.begin() + 8, top.end(), [](auto& a, auto& b) { return a.first > b.first; });
        std::fprintf(stderr, "[nb43-xref] %s top8:", tag);
        for (int k = 0; k < 8; ++k) std::fprintf(stderr, " %d:%.5f", top[k].second, top[k].first);
        std::fprintf(stderr, "\n");
    }

    void run_probes() {
        std::vector<float> x(H), y_npu(QKV_DIM), y_cpu(QKV_DIM);
        for (int i = 0; i < H; ++i) x[i] = std::sin(i * 0.013f) * 0.25f;

        // 1) M=1 QKV
        auto t0 = std::chrono::steady_clock::now();
        mm_layer(0, 0, x.data(), 1, H, QKV_DIM, y_npu.data(), true);
        double ms = ms_between(t0, std::chrono::steady_clock::now());
        mm_layer(0, 0, x.data(), 1, H, QKV_DIM, y_cpu.data(), false);
        int nf = 0;
        std::fprintf(stderr, "[nb43-probe] L0.qkv M=1: cos=%.6f maxabs=%.5f nonfinite=%d (%.2f ms)\n",
                     cosine_sim(y_npu.data(), y_cpu.data(), QKV_DIM, &nf), max_abs_diff(y_npu.data(), y_cpu.data(), QKV_DIM), nf, ms);

        // 2) M=1 lm_head
        std::vector<float> lh_n(VOCAB);
        t0 = std::chrono::steady_clock::now();
        run_lm_head(x.data(), 1, lh_n.data());
        ms = ms_between(t0, std::chrono::steady_clock::now());
        int nf_lh = 0;
        for (int i = 0; i < VOCAB; ++i) if (!std::isfinite(lh_n[i])) ++nf_lh;
        std::fprintf(stderr, "[nb43-probe] lm_head M=1: %.2f ms (%.1f GB/s) nonfinite=%d\n",
                     ms, (287.0 / (ms / 1000.0)) / 1024.0, nf_lh);

        // 3) M=8 QKV, o_proj (k_chunks=2), down_proj (k_chunks=4)
        if (use_npu_mvm8) {
            std::vector<float> x8(8 * FF), y8n(8 * QKV_DIM), y8c(8 * QKV_DIM);
            for (int i = 0; i < 8 * FF; ++i) x8[i] = std::sin(i * 0.017f) * 0.2f;
            t0 = std::chrono::steady_clock::now();
            mm_layer(0, 0, x8.data(), 8, H, QKV_DIM, y8n.data(), true);
            ms = ms_between(t0, std::chrono::steady_clock::now());
            mm_layer(0, 0, x8.data(), 8, H, QKV_DIM, y8c.data(), false);
            std::fprintf(stderr, "[nb43-probe] L0.qkv M=8: cos=%.6f maxabs=%.5f nonfinite=%d (%.2f ms)\n",
                         cosine_sim(y8n.data(), y8c.data(), 8 * QKV_DIM, &nf), max_abs_diff(y8n.data(), y8c.data(), 8 * QKV_DIM), nf, ms);
            std::fflush(stderr);
            t0 = std::chrono::steady_clock::now();
            mm_layer(0, 1, x8.data(), 8, QDIM, H, y8n.data(), true);
            ms = ms_between(t0, std::chrono::steady_clock::now());
            mm_layer(0, 1, x8.data(), 8, QDIM, H, y8c.data(), false);
            std::fprintf(stderr, "[nb43-probe] L0.o M=8 (k2): cos=%.6f maxabs=%.5f nonfinite=%d (%.2f ms)\n",
                         cosine_sim(y8n.data(), y8c.data(), 8 * H, &nf), max_abs_diff(y8n.data(), y8c.data(), 8 * H), nf, ms);
            std::fflush(stderr);
            t0 = std::chrono::steady_clock::now();
            mm_layer(0, 3, x8.data(), 8, FF, H, y8n.data(), true);
            ms = ms_between(t0, std::chrono::steady_clock::now());
            mm_layer(0, 3, x8.data(), 8, FF, H, y8c.data(), false);
            std::fprintf(stderr, "[nb43-probe] L0.down M=8 (k4): cos=%.6f maxabs=%.5f nonfinite=%d (%.2f ms)\n",
                         cosine_sim(y8n.data(), y8c.data(), 8 * H, &nf), max_abs_diff(y8n.data(), y8c.data(), 8 * H), nf, ms);
            std::fflush(stderr);
        }

        // 4) Prefill Q4_K L=256 (QKV + down_proj 4-chunk, cosine checked on first 4 rows vs CPU)
        if (use_npu_pf_q4k) {
            const int L = 256;
            const int chk_rows = 4;
            std::vector<float> xp(L * FF), ypn(L * QKV_DIM), ypc(chk_rows * QKV_DIM), ydn(L * H), ydc(chk_rows * H);
            for (int i = 0; i < L * FF; ++i) xp[i] = std::sin(i * 0.003f) * 0.15f;
            t0 = std::chrono::steady_clock::now();
            mm_layer(0, 0, xp.data(), L, H, QKV_DIM, ypn.data(), true);
            ms = ms_between(t0, std::chrono::steady_clock::now());
            mm_layer(0, 0, xp.data(), chk_rows, H, QKV_DIM, ypc.data(), false);
            std::fprintf(stderr, "[nb43-probe] L0.qkv PF L=256: cos=%.6f maxabs=%.5f nonfinite=%d (%.2f ms)\n",
                         cosine_sim(ypn.data(), ypc.data(), chk_rows * QKV_DIM, &nf), max_abs_diff(ypn.data(), ypc.data(), chk_rows * QKV_DIM), nf, ms);
            std::fflush(stderr);
            t0 = std::chrono::steady_clock::now();
            mm_layer(0, 3, xp.data(), L, FF, H, ydn.data(), true);
            ms = ms_between(t0, std::chrono::steady_clock::now());
            mm_layer(0, 3, xp.data(), chk_rows, FF, H, ydc.data(), false);
            std::fprintf(stderr, "[nb43-probe] L0.down PF L=256 (4 chunks): cos=%.6f maxabs=%.5f nonfinite=%d (%.2f ms)\n",
                         cosine_sim(ydn.data(), ydc.data(), chk_rows * H, &nf), max_abs_diff(ydn.data(), ydc.data(), chk_rows * H), nf, ms);
            std::fflush(stderr);
            if (use_pf_glu) {
                std::vector<float> yglun(L * FF), ygluc_gu(chk_rows * GU_DIM), ygluc(chk_rows * FF);
                t0 = std::chrono::steady_clock::now();
                run_pf_q4k_glu(0, xp.data(), L, H, FF, inv_s_down[0].data(), yglun.data());
                ms = ms_between(t0, std::chrono::steady_clock::now());
                mm_layer(0, 2, xp.data(), chk_rows, H, GU_DIM, ygluc_gu.data(), false);
                swiglu_and_scale(ygluc_gu.data(), ygluc.data(), chk_rows, inv_s_down[0].data());
                std::fprintf(stderr, "[nb43-probe] L0.gu_glu PF L=256 (rtp_act=3): cos=%.6f maxabs=%.5f nonfinite=%d (%.2f ms)\n",
                             cosine_sim(yglun.data(), ygluc.data(), chk_rows * FF, &nf), max_abs_diff(yglun.data(), ygluc.data(), chk_rows * FF), nf, ms);
                std::fflush(stderr);
            }
        }

        // 5) FlashAttention NPU vs CPU (L=256)
        if (use_npu_attn) {
            const int L = 256;
            KVLayer kv;
            ensure_kv_cap(kv, L);
            std::vector<float> q(L * QDIM), k(L * KDIM), v(L * VDIM), on(L * QDIM), oc(L * QDIM);
            for (int i = 0; i < L * QDIM; ++i) q[i] = std::sin(i * 0.011f) * 0.3f;
            for (int i = 0; i < L * KDIM; ++i) k[i] = std::cos(i * 0.013f) * 0.3f;
            for (int i = 0; i < L * VDIM; ++i) v[i] = std::sin(i * 0.019f) * 0.3f;
            for (int t = 0; t < L; ++t) store_kv_row(kv, t, k.data() + t * KDIM, v.data() + t * VDIM);
            t0 = std::chrono::steady_clock::now();
            attn_npu_prefill(kv, q.data(), L, QDIM, 0, on.data(), QDIM);
            double ms_n = ms_between(t0, std::chrono::steady_clock::now());
            t0 = std::chrono::steady_clock::now();
            attn_cpu_gqa(kv, q.data(), L, QDIM, 0, oc.data(), QDIM);
            double ms_c = ms_between(t0, std::chrono::steady_clock::now());
            std::fprintf(stderr, "[nb43-probe] attn_pf L=256: cos=%.6f maxabs=%.5f nonfinite=%d (NPU %.2f ms vs CPU %.2f ms, %.1fx)\n",
                         cosine_sim(on.data(), oc.data(), L * QDIM, &nf), max_abs_diff(on.data(), oc.data(), L * QDIM), nf, ms_n, ms_c, ms_c / std::max(ms_n, 0.01));
        }

        // 6) FlashDecoding NPU vs CPU (L=256, 2048, 8192, 16384, 32768, M=1)
        if (use_npu_attn_dec) {
            auto lcg = [](uint32_t& s) -> float {
                s = s * 1664525u + 1013904223u;
                return ((int32_t)(s >> 8) / (float)(1 << 23)) - 1.0f;
            };
            for (int L : {256, 2048, 8192, 16384, 32768}) {
                if (L > MAX_L) continue;
                KVLayer kv;
                ensure_kv_cap(kv, L);
                std::vector<float> q(QDIM), k(KDIM), v(VDIM), on(QDIM), oc(QDIM);
                uint32_t seed = 0x12345678u ^ (uint32_t)L;
                for (int i = 0; i < QDIM; ++i) q[i] = lcg(seed) * 1.2f;
                for (int t = 0; t < L; ++t) {
                    for (int i = 0; i < KDIM; ++i) {
                        k[i] = lcg(seed) * 1.2f;
                        v[i] = lcg(seed) * 1.0f;
                    }
                    // Add a peaked attention key so output RMS matches real transformer heads!
                    if (t == L / 3) {
                        for (int h = 0; h < N_HEAD_KV; ++h)
                            for (int d = 0; d < HEAD_DIM; ++d)
                                k[h * HEAD_DIM + d] = q[h * GQA_REP * HEAD_DIM + d] * 2.0f;
                    }
                    store_kv_row(kv, t, k.data(), v.data());
                }
                attn_npu_dec(kv, q.data(), L, on.data());
                t0 = std::chrono::steady_clock::now();
                for (int rep = 0; rep < 4; ++rep) attn_npu_dec(kv, q.data(), L, on.data());
                double ms_n = ms_between(t0, std::chrono::steady_clock::now()) / 4.0;
                t0 = std::chrono::steady_clock::now();
                for (int rep = 0; rep < 4; ++rep) attn_cpu_gqa(kv, q.data(), 1, QDIM, L - 1, oc.data(), QDIM, true);
                double ms_c = ms_between(t0, std::chrono::steady_clock::now()) / 4.0;
                double rms_c = 0.0;
                for (int i = 0; i < QDIM; ++i) rms_c += (double)oc[i] * oc[i];
                rms_c = std::sqrt(rms_c / QDIM);
                std::fprintf(stderr, "[nb43-probe] attn_dec L=%d: cos=%.6f maxabs=%.5f rms=%.4f nf=%d (NPU %.2f ms vs CPU %.2f ms, %.2fx)\n",
                             L, cosine_sim(on.data(), oc.data(), QDIM, &nf), max_abs_diff(on.data(), oc.data(), QDIM), rms_c, nf,
                             ms_n, ms_c, ms_c / std::max(ms_n, 0.01));
                if (L == 256) {
                    std::fprintf(stderr, "[nb43-probe]   cu_cos:");
                    for (int cu = 0; cu < 8; ++cu) {
                        int nfc = 0;
                        std::fprintf(stderr, " %d:%.4f", cu, cosine_sim(on.data() + cu * 6 * HEAD_DIM, oc.data() + cu * 6 * HEAD_DIM, 6 * HEAD_DIM, &nfc));
                    }
                    std::fprintf(stderr, "\n[nb43-probe]   ref[0..3]=%.4f,%.4f,%.4f,%.4f npu=%.4f,%.4f,%.4f,%.4f\n",
                                 oc[0], oc[1], oc[2], oc[3], on[0], on[1], on[2], on[3]);
                }
                std::fflush(stderr);
            }
        }

        // 6b) FlashDecoding Q8_0 (nb43_attn_dec_q8.xclbin): M=1 causal, M=8 causal, M=8 non-causal
        if (use_npu_attn_dec_q8) {
            auto lcg = [](uint32_t& s) -> float {
                s = s * 1664525u + 1013904223u;
                return ((int32_t)(s >> 8) / (float)(1 << 23)) - 1.0f;
            };
            auto run_case = [&](const char* tag, int L, int M, bool noncausal) {
                if (L > MAX_L) return;
                KVLayer kv;
                ensure_q8_bo(kv.q8, L, 4096);
                kv.cap = kv.q8.cap;
                std::vector<float> q((size_t)M * QDIM), k(KDIM), v(VDIM), on((size_t)M * QDIM), oc((size_t)M * QDIM);
                uint32_t seed = 0x9E3779B9u ^ (uint32_t)(L * 31 + M * 7 + (noncausal ? 1 : 0));
                for (size_t i = 0; i < (size_t)M * QDIM; ++i) q[i] = lcg(seed) * 1.2f;
                for (int t = 0; t < L; ++t) {
                    for (int i = 0; i < KDIM; ++i) {
                        k[i] = lcg(seed) * 1.2f;
                        v[i] = lcg(seed) * 1.0f;
                    }
                    if (t == L / 3) {
                        for (int h = 0; h < N_HEAD_KV; ++h)
                            for (int d = 0; d < HEAD_DIM; ++d)
                                k[h * HEAD_DIM + d] = q[h * GQA_REP * HEAD_DIM + d] * 2.0f;
                    }
                    store_kv_row(kv, t, k.data(), v.data());
                }
                const int start_pos = noncausal ? L : (L - M);
                attn_npu_dec_q8(kv.q8, q.data(), M, QDIM, start_pos, L, on.data(), QDIM);
                const int reps = (L >= 16384) ? 4 : 8;
                auto ts = std::chrono::steady_clock::now();
                for (int rep = 0; rep < reps; ++rep) attn_npu_dec_q8(kv.q8, q.data(), M, QDIM, start_pos, L, on.data(), QDIM);
                double ms_n = ms_between(ts, std::chrono::steady_clock::now()) / reps;
                nb43_df2::DF2KVLayer dummy_df;
                ts = std::chrono::steady_clock::now();
                if (noncausal) df2_attn_noncausal(dummy_df, kv.q8, q.data(), M, QDIM, L, oc.data(), QDIM);
                else attn_cpu_gqa(kv, q.data(), M, QDIM, start_pos, oc.data(), QDIM, true);
                // Force CPU ref even when L >= attn_dec_min_L!
                double ms_c = ms_between(ts, std::chrono::steady_clock::now());
                if (noncausal && L >= attn_dec_min_L) {
                    const int saved_min = attn_dec_min_L;
                    attn_dec_min_L = MAX_L + 1024;
                    ts = std::chrono::steady_clock::now();
                    df2_attn_noncausal(dummy_df, kv.q8, q.data(), M, QDIM, L, oc.data(), QDIM);
                    ms_c = ms_between(ts, std::chrono::steady_clock::now());
                    attn_dec_min_L = saved_min;
                }
                int nf2 = 0;
                const float cs = cosine_sim(on.data(), oc.data(), M * QDIM, &nf2);
                const float ma = max_abs_diff(on.data(), oc.data(), M * QDIM);
                if (use_npu_attn_dec_q8_s2 && L >= 17) {
                    std::vector<float> os2((size_t)M * QDIM);
                    attn_npu_dec_q8_s2(kv.q8, q.data(), M, QDIM, start_pos, L, os2.data(), QDIM);
                    ts = std::chrono::steady_clock::now();
                    for (int rep = 0; rep < reps; ++rep) attn_npu_dec_q8_s2(kv.q8, q.data(), M, QDIM, start_pos, L, os2.data(), QDIM);
                    double ms_s2 = ms_between(ts, std::chrono::steady_clock::now()) / reps;
                    int nf_s2 = 0;
                    const float cs_s2 = cosine_sim(os2.data(), oc.data(), M * QDIM, &nf_s2);
                    const float ma_s2 = max_abs_diff(os2.data(), oc.data(), M * QDIM);
                    std::fprintf(stderr, "[nb43-probe] attn_dec_q8_s2 %s L=%d M=%d: cos=%.6f maxabs=%.5f nf=%d (S2 %.2f ms vs v5 %.2f ms [%.2fx], vs CPU %.2f ms [%.1fx])\n",
                                 tag, L, M, cs_s2, ma_s2, nf_s2, ms_s2, ms_n, ms_n / std::max(ms_s2, 0.01), ms_c, ms_c / std::max(ms_s2, 0.01));
                    std::fflush(stderr);
                }
                std::fprintf(stderr, "[nb43-probe] attn_dec_q8 %s L=%d M=%d: cos=%.6f maxabs=%.5f nf=%d (NPU %.2f ms vs CPU %.2f ms, %.1fx)\n",
                             tag, L, M, cs, ma, nf2, ms_n, ms_c, ms_c / std::max(ms_n, 0.01));
                std::fflush(stderr);
            };
            for (int L : {256, 2048, 8192, 16384}) run_case("causal", L, 1, false);
            for (int L : {256, 2048, 8192, 16384}) run_case("causal", L, 8, false);
            for (int L : {256, 2048, 8192})        run_case("noncausal", L, 8, true);

            // Quest sparse attention probe (L=16384, M=8, budget=sparse_budget)
            if (use_sparse_kv && 16384 <= MAX_L) {
                const int L = 16384, M = 8;
                KVLayer kv;
                ensure_q8_bo(kv.q8, L, 4096);
                kv.cap = kv.q8.cap;
                std::vector<float> q((size_t)M * QDIM), k(KDIM), v(VDIM), od((size_t)M * QDIM), os((size_t)M * QDIM);
                uint32_t seed = 0x51A5E123u;
                for (size_t i = 0; i < (size_t)M * QDIM; ++i) q[i] = lcg(seed) * 1.2f;
                for (int t = 0; t < L; ++t) {
                    for (int i = 0; i < KDIM; ++i) { k[i] = lcg(seed) * 1.2f; v[i] = lcg(seed) * 1.0f; }
                    if (t == L / 3) {
                        for (int h = 0; h < N_HEAD_KV; ++h)
                            for (int d = 0; d < HEAD_DIM; ++d)
                                k[h * HEAD_DIM + d] = q[h * GQA_REP * HEAD_DIM + d] * 2.5f;
                    }
                    store_kv_row(kv, t, k.data(), v.data());
                }
                attn_npu_dec_q8(kv.q8, q.data(), M, QDIM, L - M, L, od.data(), QDIM);
                auto ts = std::chrono::steady_clock::now();
                for (int rep = 0; rep < 4; ++rep) attn_npu_dec_q8(kv.q8, q.data(), M, QDIM, L - M, L, od.data(), QDIM);
                double ms_d = ms_between(ts, std::chrono::steady_clock::now()) / 4.0;
                attn_npu_dec_q8_sparse(kv.q8, q.data(), M, QDIM, L - M, L, os.data(), QDIM);
                ts = std::chrono::steady_clock::now();
                for (int rep = 0; rep < 4; ++rep) attn_npu_dec_q8_sparse(kv.q8, q.data(), M, QDIM, L - M, L, os.data(), QDIM);
                double ms_s = ms_between(ts, std::chrono::steady_clock::now()) / 4.0;
                int nf2 = 0;
                const float cs = cosine_sim(os.data(), od.data(), M * QDIM, &nf2);
                std::fprintf(stderr, "[nb43-probe] attn_dec_q8_sparse L=%d M=%d budget=%d: cos=%.6f nf=%d (sparse %.2f ms vs dense %.2f ms, %.1fx)\n",
                             L, M, sparse_budget, cs, nf2, ms_s, ms_d, ms_d / std::max(ms_s, 0.01));
                std::fflush(stderr);
            }
        }
    }

    int select_slot(int slot) {
        if (slot < 0 || slot >= max_batch_slots) return -1;
        ensure_slot(slot);
        cur_slot = slot;
        return 0;
    }
    int slot_length(int slot) const {
        if (slot < 0 || slot >= (int)slots.size()) return 0;
        return slots[slot].ctx;
    }
    int slot_clear(int slot) {
        if (slot < 0 || slot >= (int)slots.size()) return -1;
        clear_slot_kv(slots[slot]);
        return 0;
    }
    size_t estimate_state_bytes(int length, int from) const {
        if (length <= from) return 0;
        const size_t rows = (size_t)(length - from);
        size_t per_tok = 0;
        if (kv_mode == KV_BF16) {
            per_tok = (size_t)N_KV_LAYERS * 2u * N_HEAD_KV * HEAD_DIM * 2u;
        } else {
            const size_t kb = (kv_mode == KV_Q4) ? (HEAD_DIM / 2) : HEAD_DIM;
            const size_t vb = (kv_mode == KV_K8V4 || kv_mode == KV_Q4) ? (HEAD_DIM / 2) : HEAD_DIM;
            const size_t sb = (HEAD_DIM / 32) * 2u;
            per_tok = (size_t)N_KV_LAYERS * N_HEAD_KV * (kb + vb + 2u * sb);
        }
        if (df2.loaded) {
            per_tok += (size_t)nb43_df2::DF2_LAYERS * N_HEAD_KV * (2u * HEAD_DIM + 2u * (HEAD_DIM / 32) * 2u);
        }
        return rows * per_tok + 4096;
    }
};

// ---- Saved State (flm_state_api v2, magic NBST) ----
struct NB43SavedState {
    static constexpr uint32_t MAGIC = 0x5453424Eu; // "NBST"
    static constexpr uint32_t VERSION = 2u; // v2 persists 5-layer DFlash2 df_kv (reads v1 too)
    nanbeige43_npu* owner = nullptr;
    bool filled = false;
    uint32_t kv_mode = (uint32_t)KV_Q8;
    int length = 0;
    int kv_from = 0;
    std::vector<std::vector<uint16_t>> k_bf16, v_bf16;
    std::vector<std::vector<int8_t>>   k_q8, v_q8;
    std::vector<std::vector<uint8_t>>  k_q4, v_q4;
    std::vector<std::vector<uint16_t>> k_sc, v_sc;
    // DFlash2 draft KV snapshot (5 layers Q8_0) so prefix_hit keeps DFlash2 active!
    bool df_valid = false;
    int df_kv_len = 0;
    std::vector<std::vector<int8_t>>   df_k_q8, df_v_q8;
    std::vector<std::vector<uint16_t>> df_k_sc, df_v_sc;
    std::vector<int> recent_tokens;
};

static inline NB43SavedState* as_nbs(flm_state* s) { return reinterpret_cast<NB43SavedState*>(s); }
static inline const NB43SavedState* as_nbs(const flm_state* s) { return reinterpret_cast<const NB43SavedState*>(s); }
static inline nanbeige43_npu* as_nbe(void* e) { return reinterpret_cast<nanbeige43_npu*>(e); }

static bool write_all(flm_state_write_fn w, void* ctx, const void* data, size_t n) {
    return n == 0 || w(ctx, data, n) == 0;
}
static bool read_all(flm_state_read_fn r, void* ctx, void* data, size_t n) {
    return n == 0 || r(ctx, data, n) == 0;
}

// ---- Public nanbeige43_npu methods ----

nanbeige43_npu::nanbeige43_npu(LM_Config config, npu_xclbin_manager* npu_instance, int MAX_L) {
    _impl = new Impl();
    _impl->cfg = config;
    _impl->npu = npu_instance;
    _impl->MAX_L = std::max(4096, MAX_L);
    _impl->ensure_slot(0);
    _impl->init_npu();
}

nanbeige43_npu::~nanbeige43_npu() {
    delete _impl;
}

void nanbeige43_npu::load_weights(Q4NX& q4nx) {
    _impl->load_weights(q4nx);
}

buffer<bf16> nanbeige43_npu::forward(int ids) {
    auto& st = _impl->slots[_impl->cur_slot];
    _impl->ensure_scratch(1);
    if (_impl->npu_active && !_impl->do_xref) {
        _impl->forward_chunk(st, &ids, 1, true, nullptr);
        auto t0 = std::chrono::steady_clock::now();
        float x_lh[H];
        std::memcpy(x_lh, _impl->s_x.data(), H * sizeof(float));
        vec_mul_inplace(x_lh, _impl->inv_s_lmh.data(), H);
        nb43_q4k::pack_x_m1(reinterpret_cast<uint16_t*>(_impl->x_bo_m1.data()), x_lh, H, VOCAB_PAD / 1024, 0, 0, 1, _impl->has_nb43_mvm ? 12 : 0);
        _impl->x_bo_m1.sync_to_device_bytes((size_t)nb43::Q4K_M1_X_BF16 * sizeof(bf16));
        _impl->mvm_lmh.start();
        _impl->mvm_lmh.wait();
        _impl->y_bo_m1.sync_from_device_bytes((size_t)VOCAB * sizeof(bf16));
        std::memcpy(_impl->out_logits.data(), _impl->y_bo_m1.data(), (size_t)VOCAB * sizeof(uint16_t));
        if (_impl->profile_level > 0) _impl->p_lmh += ms_between(t0, std::chrono::steady_clock::now());
        return _impl->out_logits;
    }
    _impl->forward_chunk(st, &ids, 1, true, _impl->sc_lh.data());
    f32_to_bf16_fast(_impl->sc_lh.data(), reinterpret_cast<uint16_t*>(_impl->out_logits.data()), VOCAB);
    return _impl->out_logits;
}

buffer<bf16> nanbeige43_npu::prefill(std::vector<int>& ids, void*) {
    if (ids.empty()) return _impl->out_logits;
    auto& st = _impl->slots[_impl->cur_slot];
    const int total = (int)ids.size();
    const int chunk = _impl->prefill_chunk;
    _impl->ensure_scratch(std::min(total, chunk));
    if (_impl->prefill_loops == 1 && total >= _impl->prefill_loops_min_L && !_impl->eval_loop0_only) {
        const int tail = std::min(_impl->prefill_tail, total - 1);
        const int body = total - tail;
        const int body_start = st.ctx;
        const bool use_sel = (_impl->prefill_l1_start > 0 || _impl->prefill_l1_end < N_LAYERS);
        for (int off = 0; off < body; off += chunk) {
            const int n = std::min(chunk, body - off);
            if (use_sel) {
                _impl->forward_chunk(st, ids.data() + off, n, false, nullptr, false, true);
            } else {
                _impl->forward_chunk(st, ids.data() + off, n, false, nullptr, true, false);
            }
        }
        if (!use_sel) _impl->clone_kv_loop0_to_loop1(st, body_start, st.ctx);
        for (int off = body; off < total; off += chunk) {
            const int n = std::min(chunk, total - off);
            const bool is_last = (off + n == total);
            _impl->forward_chunk(st, ids.data() + off, n, is_last, _impl->sc_lh.data(), false, false);
        }
    } else {
        for (int off = 0; off < total; off += chunk) {
            const int n = std::min(chunk, total - off);
            const bool is_last = (off + n == total);
            _impl->forward_chunk(st, ids.data() + off, n, is_last, _impl->sc_lh.data());
        }
    }
    if (_impl->do_xref) _impl->dump_xref("prefill", _impl->sc_lh.data());
    std::fflush(stderr);
    f32_to_bf16_fast(_impl->sc_lh.data(), reinterpret_cast<uint16_t*>(_impl->out_logits.data()), VOCAB);
    return _impl->out_logits;
}

void nanbeige43_npu::set_context_length(int L) {
    auto& st = _impl->slots[_impl->cur_slot];
    st.ctx = std::clamp(L, 0, _impl->MAX_L);
    if ((int)st.recent_tokens.size() > st.ctx) {
        st.recent_tokens.resize((size_t)st.ctx);
        st.pl.reset();
    }
    if (st.ctx < st.df_kv_len) { st.df_kv_len = 0; st.df_pending.clear(); st.df_valid = false; }
    else if (st.ctx == 0) { st.df_kv_len = 0; st.df_pending.clear(); st.df_valid = true; }
    else {
        const int want_pend = st.ctx - st.df_kv_len;
        if (want_pend < (int)(st.df_pending.size() / nb43_df2::DF2_CTX_DIM)) {
            st.df_pending.resize((size_t)want_pend * nb43_df2::DF2_CTX_DIM);
        }
    }
}

void nanbeige43_npu::clear_context() {
    _impl->clear_slot_kv(_impl->slots[_impl->cur_slot]);
}

buffer<bf16> nanbeige43_npu::get_k_cache(int, int) { return buffer<bf16>(); }
buffer<bf16> nanbeige43_npu::get_v_cache(int, int) { return buffer<bf16>(); }

void nanbeige43_npu::update_max_length(uint32_t MAX_L) {
    _impl->MAX_L = std::max(4096, (int)MAX_L);
}

int nanbeige43_npu::get_current_context_length() {
    return _impl->slots[_impl->cur_slot].ctx;
}

int nanbeige43_npu::checkpoint() {
    auto& st = _impl->slots[_impl->cur_slot];
    st.has_ckpt = true;
    st.ckpt_ctx = st.ctx;
    return st.ctx;
}

int nanbeige43_npu::restore() {
    auto& st = _impl->slots[_impl->cur_slot];
    if (!st.has_ckpt) return -1;
    st.ctx = st.ckpt_ctx;
    if ((int)st.recent_tokens.size() > st.ctx) {
        st.recent_tokens.resize((size_t)st.ctx);
        st.pl.reset();
    }
    return st.ctx;
}

bool nanbeige43_npu::supports_speculation() const {
    return _impl->spec_enabled && _impl->use_npu_mvm8;
}

std::vector<int> nanbeige43_npu::speculate(int last_token, int max_draft) {
    return _impl->speculate(last_token, max_draft);
}

void nanbeige43_npu::set_speculation_chooser(std::function<int(int, const float*, int)> chooser) {
    _impl->spec_chooser = std::move(chooser);
}

void nanbeige43_npu::set_eos_tokens(const std::vector<int>& eos_ids) {
    _impl->eos_ids = eos_ids;
}

std::string nanbeige43_npu::speculation_stats() const {
    char buf[256];
    const double rate = _impl->spec_drafted ? (100.0 * _impl->spec_accepted / _impl->spec_drafted) : 0.0;
    if (_impl->df2_rounds > 0) {
        const double mean_acc = (double)(_impl->df2_accepted + _impl->df2_rounds) / _impl->df2_rounds;
        std::snprintf(buf, sizeof(buf),
                      "rounds=%llu drafted=%llu accepted=%llu (%.1f%%) | df2: rounds=%llu mean_tok=%.2f draft=%.1fms/r verify=%.1fms/r",
                      (unsigned long long)_impl->spec_rounds, (unsigned long long)_impl->spec_drafted,
                      (unsigned long long)_impl->spec_accepted, rate,
                      (unsigned long long)_impl->df2_rounds, mean_acc,
                      _impl->df2_draft_ms / _impl->df2_rounds, _impl->df2_verify_ms / _impl->df2_rounds);
    } else {
        std::snprintf(buf, sizeof(buf), "rounds=%llu drafted=%llu accepted=%llu (%.1f%%)",
                      (unsigned long long)_impl->spec_rounds, (unsigned long long)_impl->spec_drafted,
                      (unsigned long long)_impl->spec_accepted, rate);
    }
    return buf;
}

extern "C" const flm_state_api* nanbeige43_npu_state_api(void* engine) {
    static const flm_state_api api = {
        FLM_STATE_API_VERSION, sizeof(flm_state_api),
        [](void* e) -> flm_state* {
            nanbeige43_npu* m = as_nbe(e);
            if (!m) return nullptr;
            auto* st = new NB43SavedState();
            st->owner = m;
            st->kv_mode = (uint32_t)m->_impl->kv_mode;
            return reinterpret_cast<flm_state*>(st);
        },
        [](flm_state* s) { delete as_nbs(s); },
        [](void* e, flm_state* s, int kv_from) -> int {
            nanbeige43_npu* m = as_nbe(e);
            NB43SavedState* st = as_nbs(s);
            if (!m || !st || st->owner != m) return -1;
            auto& slot = m->_impl->slots[m->_impl->cur_slot];
            const int len = slot.ctx;
            kv_from = std::clamp(kv_from, 0, len);
            st->kv_mode = (uint32_t)m->_impl->kv_mode;
            st->length = len;
            st->kv_from = kv_from;
            if (st->kv_mode == (uint32_t)KV_BF16) {
                st->k_bf16.assign(N_KV_LAYERS, {}); st->v_bf16.assign(N_KV_LAYERS, {});
                const size_t row = (size_t)N_HEAD_KV * HEAD_DIM;
                for (int i = 0; i < N_KV_LAYERS; ++i) {
                    const auto& kv = slot.kv[i];
                    st->k_bf16[i].assign(kv.k_bf16.data() + kv_from * row, kv.k_bf16.data() + len * row);
                    st->v_bf16[i].assign(kv.v_bf16.data() + kv_from * row, kv.v_bf16.data() + len * row);
                }
            } else {
                const bool k_q4 = (st->kv_mode == (uint32_t)KV_Q4);
                const bool v_q4 = (st->kv_mode == (uint32_t)KV_K8V4 || st->kv_mode == (uint32_t)KV_Q4);
                const size_t q8_row = (size_t)N_HEAD_KV * HEAD_DIM;
                const size_t q4_row = (size_t)N_HEAD_KV * (HEAD_DIM / 2);
                const size_t s_row  = (size_t)N_HEAD_KV * 4;
                if (k_q4) st->k_q4.assign(N_KV_LAYERS, {}); else st->k_q8.assign(N_KV_LAYERS, {});
                if (v_q4) st->v_q4.assign(N_KV_LAYERS, {}); else st->v_q8.assign(N_KV_LAYERS, {});
                st->k_sc.assign(N_KV_LAYERS, {}); st->v_sc.assign(N_KV_LAYERS, {});
                for (int i = 0; i < N_KV_LAYERS; ++i) {
                    const auto& kv = slot.kv[i];
                    if (kv.q8.cap > 0) {
                        const uint8_t* base = kv.q8.bo.data();
                        const int cb = kv.q8.cap / 16;
                        const size_t nrows = (size_t)(len - kv_from);
                        st->k_q8[i].resize(nrows * q8_row);
                        st->v_q8[i].resize(nrows * q8_row);
                        st->k_sc[i].resize(nrows * s_row);
                        st->v_sc[i].resize(nrows * s_row);
                        for (int p = kv_from; p < len; ++p) {
                            const size_t r = (size_t)(p - kv_from);
                            for (int hk = 0; hk < N_HEAD_KV; ++hk) {
                                std::memcpy(st->k_q8[i].data() + r * q8_row + hk * HEAD_DIM, q8_bo_q_cptr(base, cb, false, hk, p), HEAD_DIM);
                                std::memcpy(st->v_q8[i].data() + r * q8_row + hk * HEAD_DIM, q8_bo_q_cptr(base, cb, true,  hk, p), HEAD_DIM);
                                std::memcpy(st->k_sc[i].data() + r * s_row  + hk * 4,        q8_bo_sc_cptr(base, cb, false, hk, p), 8u);
                                std::memcpy(st->v_sc[i].data() + r * s_row  + hk * 4,        q8_bo_sc_cptr(base, cb, true,  hk, p), 8u);
                            }
                        }
                        continue;
                    }
                    if (k_q4) st->k_q4[i].assign(kv.k_q4.data() + kv_from * q4_row, kv.k_q4.data() + len * q4_row);
                    else      st->k_q8[i].assign(kv.k_q8.data() + kv_from * q8_row, kv.k_q8.data() + len * q8_row);
                    if (v_q4) st->v_q4[i].assign(kv.v_q4.data() + kv_from * q4_row, kv.v_q4.data() + len * q4_row);
                    else      st->v_q8[i].assign(kv.v_q8.data() + kv_from * q8_row, kv.v_q8.data() + len * q8_row);
                    st->k_sc[i].assign(kv.k_sc.data() + kv_from * s_row, kv.k_sc.data() + len * s_row);
                    st->v_sc[i].assign(kv.v_sc.data() + kv_from * s_row, kv.v_sc.data() + len * s_row);
                }
            }
            st->recent_tokens = slot.recent_tokens;
            // Flush & snapshot 5-layer DFlash2 KV so prefix_hit keeps DFlash2 active on all agent turns!
            st->df_valid = false;
            st->df_kv_len = 0;
            st->df_k_q8.clear(); st->df_v_q8.clear(); st->df_k_sc.clear(); st->df_v_sc.clear();
            if (m->_impl->df2.loaded && slot.df_valid && len <= m->_impl->df2_max_ctx && slot.df_kv.size() == (size_t)nb43_df2::DF2_LAYERS) {
                const int n_pend = (int)(slot.df_pending.size() / nb43_df2::DF2_CTX_DIM);
                if (slot.df_kv_len + n_pend == len) {
                    if (n_pend > 0) {
                        m->_impl->df2_ingest_ctx(slot, slot.df_kv_len, slot.df_pending.data(), n_pend);
                        slot.df_kv_len += n_pend;
                        slot.df_pending.clear();
                    }
                    const size_t q8_row = (size_t)N_HEAD_KV * HEAD_DIM;
                    const size_t s_row  = (size_t)N_HEAD_KV * 4u;
                    st->df_k_q8.assign(nb43_df2::DF2_LAYERS, {});
                    st->df_v_q8.assign(nb43_df2::DF2_LAYERS, {});
                    st->df_k_sc.assign(nb43_df2::DF2_LAYERS, {});
                    st->df_v_sc.assign(nb43_df2::DF2_LAYERS, {});
                    for (int l = 0; l < nb43_df2::DF2_LAYERS; ++l) {
                        const auto& dkv = slot.df_kv[l];
                        if (slot.df_q8.size() == (size_t)nb43_df2::DF2_LAYERS && slot.df_q8[l].cap > 0) {
                            const uint8_t* base = slot.df_q8[l].bo.data();
                            const int cb = slot.df_q8[l].cap / 16;
                            const size_t nrows = (size_t)(len - kv_from);
                            st->df_k_q8[l].resize(nrows * q8_row);
                            st->df_v_q8[l].resize(nrows * q8_row);
                            st->df_k_sc[l].resize(nrows * s_row);
                            st->df_v_sc[l].resize(nrows * s_row);
                            for (int p = kv_from; p < len; ++p) {
                                const size_t r = (size_t)(p - kv_from);
                                for (int hk = 0; hk < N_HEAD_KV; ++hk) {
                                    std::memcpy(st->df_k_q8[l].data() + r * q8_row + hk * HEAD_DIM, q8_bo_q_cptr(base, cb, false, hk, p), HEAD_DIM);
                                    std::memcpy(st->df_v_q8[l].data() + r * q8_row + hk * HEAD_DIM, q8_bo_q_cptr(base, cb, true,  hk, p), HEAD_DIM);
                                    std::memcpy(st->df_k_sc[l].data() + r * s_row  + hk * 4,        q8_bo_sc_cptr(base, cb, false, hk, p), 8u);
                                    std::memcpy(st->df_v_sc[l].data() + r * s_row  + hk * 4,        q8_bo_sc_cptr(base, cb, true,  hk, p), 8u);
                                }
                            }
                            continue;
                        }
                        st->df_k_q8[l].assign(dkv.k_q8.data() + kv_from * q8_row, dkv.k_q8.data() + len * q8_row);
                        st->df_v_q8[l].assign(dkv.v_q8.data() + kv_from * q8_row, dkv.v_q8.data() + len * q8_row);
                        st->df_k_sc[l].assign(dkv.k_sc.data() + kv_from * s_row,  dkv.k_sc.data() + len * s_row);
                        st->df_v_sc[l].assign(dkv.v_sc.data() + kv_from * s_row,  dkv.v_sc.data() + len * s_row);
                    }
                    st->df_kv_len = len;
                    st->df_valid = true;
                }
            }
            st->filled = true;
            return len;
        },
        [](void* e, const flm_state* s) -> int {
            nanbeige43_npu* m = as_nbe(e);
            const NB43SavedState* st = as_nbs(s);
            if (!m || !st || !st->filled || st->owner != m || st->kv_mode != (uint32_t)m->_impl->kv_mode) return -1;
            auto& slot = m->_impl->slots[m->_impl->cur_slot];
            for (int i = 0; i < N_KV_LAYERS; ++i) {
                auto& kv = slot.kv[i];
                m->_impl->ensure_kv_cap(kv, st->length);
                if (st->kv_mode == (uint32_t)KV_BF16) {
                    const size_t row = (size_t)N_HEAD_KV * HEAD_DIM;
                    std::memcpy(kv.k_bf16.data() + st->kv_from * row, st->k_bf16[i].data(), st->k_bf16[i].size() * 2);
                    std::memcpy(kv.v_bf16.data() + st->kv_from * row, st->v_bf16[i].data(), st->v_bf16[i].size() * 2);
                } else {
                    const bool k_q4 = (st->kv_mode == (uint32_t)KV_Q4);
                    const bool v_q4 = (st->kv_mode == (uint32_t)KV_K8V4 || st->kv_mode == (uint32_t)KV_Q4);
                    const size_t q8_row = (size_t)N_HEAD_KV * HEAD_DIM;
                    const size_t q4_row = (size_t)N_HEAD_KV * (HEAD_DIM / 2);
                    const size_t s_row  = (size_t)N_HEAD_KV * 4;
                    if (kv.q8.cap > 0) {
                        uint8_t* base = kv.q8.bo.data();
                        const int cb = kv.q8.cap / 16;
                        for (int p = st->kv_from; p < st->length; ++p) {
                            const size_t r = (size_t)(p - st->kv_from);
                            for (int hk = 0; hk < N_HEAD_KV; ++hk) {
                                std::memcpy(q8_bo_q_ptr(base, cb, false, hk, p), st->k_q8[i].data() + r * q8_row + hk * HEAD_DIM, HEAD_DIM);
                                std::memcpy(q8_bo_q_ptr(base, cb, true,  hk, p), st->v_q8[i].data() + r * q8_row + hk * HEAD_DIM, HEAD_DIM);
                                std::memcpy(q8_bo_sc_ptr(base, cb, false, hk, p), st->k_sc[i].data() + r * s_row + hk * 4, 8u);
                                std::memcpy(q8_bo_sc_ptr(base, cb, true,  hk, p), st->v_sc[i].data() + r * s_row + hk * 4, 8u);
                            }
                        }
                        if (st->kv_from < kv.q8.synced_len) kv.q8.synced_len = st->kv_from;
                        m->_impl->rebuild_page_kminmax_range(kv.q8, st->kv_from, st->length);
                    } else {
                        if (k_q4) std::memcpy(kv.k_q4.data() + st->kv_from * q4_row, st->k_q4[i].data(), st->k_q4[i].size());
                        else      std::memcpy(kv.k_q8.data() + st->kv_from * q8_row, st->k_q8[i].data(), st->k_q8[i].size());
                        if (v_q4) std::memcpy(kv.v_q4.data() + st->kv_from * q4_row, st->v_q4[i].data(), st->v_q4[i].size());
                        else      std::memcpy(kv.v_q8.data() + st->kv_from * q8_row, st->v_q8[i].data(), st->v_q8[i].size());
                        std::memcpy(kv.k_sc.data() + st->kv_from * s_row, st->k_sc[i].data(), st->k_sc[i].size() * 2);
                        std::memcpy(kv.v_sc.data() + st->kv_from * s_row, st->v_sc[i].data(), st->v_sc[i].size() * 2);
                    }
                }
            }
            slot.ctx = st->length;
            slot.recent_tokens = st->recent_tokens;
            slot.pl.reset();
            if (st->df_valid && m->_impl->df2.loaded && st->df_k_q8.size() == (size_t)nb43_df2::DF2_LAYERS && st->length <= m->_impl->df2_max_ctx) {
                if (slot.df_kv.size() != (size_t)nb43_df2::DF2_LAYERS) slot.df_kv.resize(nb43_df2::DF2_LAYERS);
                if (slot.df_q8.size() != (size_t)nb43_df2::DF2_LAYERS) slot.df_q8.resize(nb43_df2::DF2_LAYERS);
                const size_t q8_row = (size_t)N_HEAD_KV * HEAD_DIM;
                const size_t s_row  = (size_t)N_HEAD_KV * 4u;
                for (int l = 0; l < nb43_df2::DF2_LAYERS; ++l) {
                    auto& dkv = slot.df_kv[l];
                    auto& dq  = slot.df_q8[l];
                    m->_impl->df2_ensure_kv(dkv, dq, st->length);
                    if (dq.cap > 0) {
                        uint8_t* base = dq.bo.data();
                        const int cb = dq.cap / 16;
                        for (int p = st->kv_from; p < st->length; ++p) {
                            const size_t r = (size_t)(p - st->kv_from);
                            for (int hk = 0; hk < N_HEAD_KV; ++hk) {
                                std::memcpy(q8_bo_q_ptr(base, cb, false, hk, p), st->df_k_q8[l].data() + r * q8_row + hk * HEAD_DIM, HEAD_DIM);
                                std::memcpy(q8_bo_q_ptr(base, cb, true,  hk, p), st->df_v_q8[l].data() + r * q8_row + hk * HEAD_DIM, HEAD_DIM);
                                std::memcpy(q8_bo_sc_ptr(base, cb, false, hk, p), st->df_k_sc[l].data() + r * s_row + hk * 4, 8u);
                                std::memcpy(q8_bo_sc_ptr(base, cb, true,  hk, p), st->df_v_sc[l].data() + r * s_row + hk * 4, 8u);
                            }
                        }
                        if (st->kv_from < dq.synced_len) dq.synced_len = st->kv_from;
                        m->_impl->rebuild_page_kminmax_range(dq, st->kv_from, st->length);
                    } else {
                        std::memcpy(dkv.k_q8.data() + st->kv_from * q8_row, st->df_k_q8[l].data(), st->df_k_q8[l].size());
                        std::memcpy(dkv.v_q8.data() + st->kv_from * q8_row, st->df_v_q8[l].data(), st->df_v_q8[l].size());
                        std::memcpy(dkv.k_sc.data() + st->kv_from * s_row,  st->df_k_sc[l].data(), st->df_k_sc[l].size() * 2);
                        std::memcpy(dkv.v_sc.data() + st->kv_from * s_row,  st->df_v_sc[l].data(), st->df_v_sc[l].size() * 2);
                    }
                }
                slot.df_kv_len = st->length;
                slot.df_pending.clear();
                slot.df_valid = true;
            } else {
                slot.df_kv_len = 0;
                slot.df_pending.clear();
                slot.df_valid = false; // prefix restored without draft KV -> cleanly fall back to n-gram spec
            }
            return st->length;
        },
        [](void* e, const flm_state* s) -> int {
            nanbeige43_npu* m = as_nbe(e);
            const NB43SavedState* st = as_nbs(s);
            if (!m || !st || !st->filled || st->owner != m || st->kv_mode != (uint32_t)m->_impl->kv_mode) return -1;
            auto& slot = m->_impl->slots[m->_impl->cur_slot];
            for (int i = 0; i < N_KV_LAYERS; ++i) {
                auto& kv = slot.kv[i];
                m->_impl->ensure_kv_cap(kv, st->length);
                if (st->kv_mode == (uint32_t)KV_BF16) {
                    const size_t row = (size_t)N_HEAD_KV * HEAD_DIM;
                    std::memcpy(kv.k_bf16.data() + st->kv_from * row, st->k_bf16[i].data(), st->k_bf16[i].size() * 2);
                    std::memcpy(kv.v_bf16.data() + st->kv_from * row, st->v_bf16[i].data(), st->v_bf16[i].size() * 2);
                } else {
                    const bool k_q4 = (st->kv_mode == (uint32_t)KV_Q4);
                    const bool v_q4 = (st->kv_mode == (uint32_t)KV_K8V4 || st->kv_mode == (uint32_t)KV_Q4);
                    const size_t q8_row = (size_t)N_HEAD_KV * HEAD_DIM;
                    const size_t q4_row = (size_t)N_HEAD_KV * (HEAD_DIM / 2);
                    const size_t s_row  = (size_t)N_HEAD_KV * 4;
                    if (kv.q8.cap > 0) {
                        uint8_t* base = kv.q8.bo.data();
                        const int cb = kv.q8.cap / 16;
                        for (int p = st->kv_from; p < st->length; ++p) {
                            const size_t r = (size_t)(p - st->kv_from);
                            for (int hk = 0; hk < N_HEAD_KV; ++hk) {
                                std::memcpy(q8_bo_q_ptr(base, cb, false, hk, p), st->k_q8[i].data() + r * q8_row + hk * HEAD_DIM, HEAD_DIM);
                                std::memcpy(q8_bo_q_ptr(base, cb, true,  hk, p), st->v_q8[i].data() + r * q8_row + hk * HEAD_DIM, HEAD_DIM);
                                std::memcpy(q8_bo_sc_ptr(base, cb, false, hk, p), st->k_sc[i].data() + r * s_row + hk * 4, 8u);
                                std::memcpy(q8_bo_sc_ptr(base, cb, true,  hk, p), st->v_sc[i].data() + r * s_row + hk * 4, 8u);
                            }
                        }
                        if (st->kv_from < kv.q8.synced_len) kv.q8.synced_len = st->kv_from;
                        m->_impl->rebuild_page_kminmax_range(kv.q8, st->kv_from, st->length);
                    } else {
                        if (k_q4) std::memcpy(kv.k_q4.data() + st->kv_from * q4_row, st->k_q4[i].data(), st->k_q4[i].size());
                        else      std::memcpy(kv.k_q8.data() + st->kv_from * q8_row, st->k_q8[i].data(), st->k_q8[i].size());
                        if (v_q4) std::memcpy(kv.v_q4.data() + st->kv_from * q4_row, st->v_q4[i].data(), st->v_q4[i].size());
                        else      std::memcpy(kv.v_q8.data() + st->kv_from * q8_row, st->v_q8[i].data(), st->v_q8[i].size());
                        std::memcpy(kv.k_sc.data() + st->kv_from * s_row, st->k_sc[i].data(), st->k_sc[i].size() * 2);
                        std::memcpy(kv.v_sc.data() + st->kv_from * s_row, st->v_sc[i].data(), st->v_sc[i].size() * 2);
                    }
                }
            }
            if (st->df_valid && m->_impl->df2.loaded && st->df_k_q8.size() == (size_t)nb43_df2::DF2_LAYERS && st->length <= m->_impl->df2_max_ctx) {
                if (slot.df_kv.size() != (size_t)nb43_df2::DF2_LAYERS) slot.df_kv.resize(nb43_df2::DF2_LAYERS);
                if (slot.df_q8.size() != (size_t)nb43_df2::DF2_LAYERS) slot.df_q8.resize(nb43_df2::DF2_LAYERS);
                const size_t q8_row = (size_t)N_HEAD_KV * HEAD_DIM;
                const size_t s_row  = (size_t)N_HEAD_KV * 4u;
                for (int l = 0; l < nb43_df2::DF2_LAYERS; ++l) {
                    auto& dkv = slot.df_kv[l];
                    auto& dq  = slot.df_q8[l];
                    m->_impl->df2_ensure_kv(dkv, dq, st->length);
                    if (dq.cap > 0) {
                        uint8_t* base = dq.bo.data();
                        const int cb = dq.cap / 16;
                        for (int p = st->kv_from; p < st->length; ++p) {
                            const size_t r = (size_t)(p - st->kv_from);
                            for (int hk = 0; hk < N_HEAD_KV; ++hk) {
                                std::memcpy(q8_bo_q_ptr(base, cb, false, hk, p), st->df_k_q8[l].data() + r * q8_row + hk * HEAD_DIM, HEAD_DIM);
                                std::memcpy(q8_bo_q_ptr(base, cb, true,  hk, p), st->df_v_q8[l].data() + r * q8_row + hk * HEAD_DIM, HEAD_DIM);
                                std::memcpy(q8_bo_sc_ptr(base, cb, false, hk, p), st->df_k_sc[l].data() + r * s_row + hk * 4, 8u);
                                std::memcpy(q8_bo_sc_ptr(base, cb, true,  hk, p), st->df_v_sc[l].data() + r * s_row + hk * 4, 8u);
                            }
                        }
                        if (st->kv_from < dq.synced_len) dq.synced_len = st->kv_from;
                        m->_impl->rebuild_page_kminmax_range(dq, st->kv_from, st->length);
                    } else {
                        std::memcpy(dkv.k_q8.data() + st->kv_from * q8_row, st->df_k_q8[l].data(), st->df_k_q8[l].size());
                        std::memcpy(dkv.v_q8.data() + st->kv_from * q8_row, st->df_v_q8[l].data(), st->df_v_q8[l].size());
                        std::memcpy(dkv.k_sc.data() + st->kv_from * s_row,  st->df_k_sc[l].data(), st->df_k_sc[l].size() * 2);
                        std::memcpy(dkv.v_sc.data() + st->kv_from * s_row,  st->df_v_sc[l].data(), st->df_v_sc[l].size() * 2);
                    }
                }
            }
            return st->length;
        },
        [](const flm_state* s) -> int { const auto* st = as_nbs(s); return (st && st->filled) ? st->length : 0; },
        [](const flm_state* s) -> int { const auto* st = as_nbs(s); return st ? st->kv_from : 0; },
        [](const flm_state* s, int len, int from) -> size_t {
            const auto* st = as_nbs(s);
            return (st && st->owner) ? st->owner->_impl->estimate_state_bytes(len, from) : 0;
        },
        [](const flm_state* s, flm_state_write_fn w, void* ctx) -> int {
            const auto* st = as_nbs(s);
            if (!st || !st->filled || !w) return -1;
            uint32_t hdr[5] = {NB43SavedState::MAGIC, NB43SavedState::VERSION,
                               (uint32_t)st->length, (uint32_t)st->kv_from, st->kv_mode};
            if (!write_all(w, ctx, hdr, sizeof(hdr))) return -1;
            for (int i = 0; i < N_KV_LAYERS; ++i) {
                if (st->kv_mode == (uint32_t)KV_BF16) {
                    uint32_t sz = (uint32_t)st->k_bf16[i].size();
                    if (!write_all(w, ctx, &sz, 4)) return -1;
                    if (!write_all(w, ctx, st->k_bf16[i].data(), sz * 2) || !write_all(w, ctx, st->v_bf16[i].data(), sz * 2)) return -1;
                } else {
                    const bool k_q4 = (st->kv_mode == (uint32_t)KV_Q4);
                    const bool v_q4 = (st->kv_mode == (uint32_t)KV_K8V4 || st->kv_mode == (uint32_t)KV_Q4);
                    uint32_t ks = (uint32_t)(k_q4 ? st->k_q4[i].size() : st->k_q8[i].size());
                    uint32_t vs = (uint32_t)(v_q4 ? st->v_q4[i].size() : st->v_q8[i].size());
                    uint32_t ss = (uint32_t)st->k_sc[i].size();
                    if (!write_all(w, ctx, &ks, 4) || !write_all(w, ctx, &vs, 4) || !write_all(w, ctx, &ss, 4)) return -1;
                    if (k_q4) { if (!write_all(w, ctx, st->k_q4[i].data(), ks)) return -1; }
                    else      { if (!write_all(w, ctx, st->k_q8[i].data(), ks)) return -1; }
                    if (v_q4) { if (!write_all(w, ctx, st->v_q4[i].data(), vs)) return -1; }
                    else      { if (!write_all(w, ctx, st->v_q8[i].data(), vs)) return -1; }
                    if (!write_all(w, ctx, st->k_sc[i].data(), ss * 2) || !write_all(w, ctx, st->v_sc[i].data(), ss * 2)) return -1;
                }
            }
            uint32_t nr = (uint32_t)st->recent_tokens.size();
            if (!write_all(w, ctx, &nr, 4) || !write_all(w, ctx, st->recent_tokens.data(), nr * sizeof(int))) return -1;
            uint32_t df_hdr[2] = { st->df_valid ? 1u : 0u, (uint32_t)st->df_kv_len };
            if (!write_all(w, ctx, df_hdr, sizeof(df_hdr))) return -1;
            if (df_hdr[0] == 1u) {
                for (int l = 0; l < nb43_df2::DF2_LAYERS; ++l) {
                    uint32_t qs = (uint32_t)st->df_k_q8[l].size();
                    uint32_t ss = (uint32_t)st->df_k_sc[l].size();
                    if (!write_all(w, ctx, &qs, 4) || !write_all(w, ctx, &ss, 4)) return -1;
                    if (!write_all(w, ctx, st->df_k_q8[l].data(), qs) || !write_all(w, ctx, st->df_v_q8[l].data(), qs)) return -1;
                    if (!write_all(w, ctx, st->df_k_sc[l].data(), ss * 2) || !write_all(w, ctx, st->df_v_sc[l].data(), ss * 2)) return -1;
                }
            }
            return 0;
        },
        [](flm_state* s, flm_state_read_fn r, void* ctx) -> int {
            auto* st = as_nbs(s);
            if (!st || !st->owner || !r) return -1;
            uint32_t hdr[5] = {};
            if (!read_all(r, ctx, hdr, sizeof(hdr))) return -1;
            if (hdr[0] != NB43SavedState::MAGIC || (hdr[1] != 1u && hdr[1] != NB43SavedState::VERSION)) return -1;
            const uint32_t file_ver = hdr[1];
            st->length = (int)hdr[2];
            st->kv_from = (int)hdr[3];
            st->kv_mode = hdr[4];
            if (st->kv_mode != (uint32_t)st->owner->_impl->kv_mode) return -1;
            if (st->kv_mode == (uint32_t)KV_BF16) {
                st->k_bf16.assign(N_KV_LAYERS, {}); st->v_bf16.assign(N_KV_LAYERS, {});
                for (int i = 0; i < N_KV_LAYERS; ++i) {
                    uint32_t sz = 0;
                    if (!read_all(r, ctx, &sz, 4)) return -1;
                    st->k_bf16[i].resize(sz); st->v_bf16[i].resize(sz);
                    if (!read_all(r, ctx, st->k_bf16[i].data(), sz * 2) || !read_all(r, ctx, st->v_bf16[i].data(), sz * 2)) return -1;
                }
            } else {
                const bool k_q4 = (st->kv_mode == (uint32_t)KV_Q4);
                const bool v_q4 = (st->kv_mode == (uint32_t)KV_K8V4 || st->kv_mode == (uint32_t)KV_Q4);
                if (k_q4) st->k_q4.assign(N_KV_LAYERS, {}); else st->k_q8.assign(N_KV_LAYERS, {});
                if (v_q4) st->v_q4.assign(N_KV_LAYERS, {}); else st->v_q8.assign(N_KV_LAYERS, {});
                st->k_sc.assign(N_KV_LAYERS, {}); st->v_sc.assign(N_KV_LAYERS, {});
                for (int i = 0; i < N_KV_LAYERS; ++i) {
                    uint32_t ks = 0, vs = 0, ss = 0;
                    if (!read_all(r, ctx, &ks, 4) || !read_all(r, ctx, &vs, 4) || !read_all(r, ctx, &ss, 4)) return -1;
                    if (k_q4) { st->k_q4[i].resize(ks); if (!read_all(r, ctx, st->k_q4[i].data(), ks)) return -1; }
                    else      { st->k_q8[i].resize(ks); if (!read_all(r, ctx, st->k_q8[i].data(), ks)) return -1; }
                    if (v_q4) { st->v_q4[i].resize(vs); if (!read_all(r, ctx, st->v_q4[i].data(), vs)) return -1; }
                    else      { st->v_q8[i].resize(vs); if (!read_all(r, ctx, st->v_q8[i].data(), vs)) return -1; }
                    st->k_sc[i].resize(ss); st->v_sc[i].resize(ss);
                    if (!read_all(r, ctx, st->k_sc[i].data(), ss * 2) || !read_all(r, ctx, st->v_sc[i].data(), ss * 2)) return -1;
                }
            }
            uint32_t nr = 0;
            if (!read_all(r, ctx, &nr, 4) || nr > 4096) return -1;
            st->recent_tokens.resize(nr);
            if (!read_all(r, ctx, st->recent_tokens.data(), nr * sizeof(int))) return -1;
            st->df_valid = false;
            st->df_kv_len = 0;
            if (file_ver >= 2u) {
                uint32_t df_hdr[2] = {};
                if (!read_all(r, ctx, df_hdr, sizeof(df_hdr))) return -1;
                if (df_hdr[0] == 1u) {
                    st->df_k_q8.assign(nb43_df2::DF2_LAYERS, {});
                    st->df_v_q8.assign(nb43_df2::DF2_LAYERS, {});
                    st->df_k_sc.assign(nb43_df2::DF2_LAYERS, {});
                    st->df_v_sc.assign(nb43_df2::DF2_LAYERS, {});
                    for (int l = 0; l < nb43_df2::DF2_LAYERS; ++l) {
                        uint32_t qs = 0, ss = 0;
                        if (!read_all(r, ctx, &qs, 4) || !read_all(r, ctx, &ss, 4)) return -1;
                        st->df_k_q8[l].resize(qs); st->df_v_q8[l].resize(qs);
                        st->df_k_sc[l].resize(ss); st->df_v_sc[l].resize(ss);
                        if (!read_all(r, ctx, st->df_k_q8[l].data(), qs) || !read_all(r, ctx, st->df_v_q8[l].data(), qs)) return -1;
                        if (!read_all(r, ctx, st->df_k_sc[l].data(), ss * 2) || !read_all(r, ctx, st->df_v_sc[l].data(), ss * 2)) return -1;
                    }
                    st->df_kv_len = (int)df_hdr[1];
                    st->df_valid = true;
                }
            }
            st->filled = true;
            return st->length;
        },
    };
    return engine && as_nbe(engine) ? &api : nullptr;
}

extern "C" const flm_batch_api* nanbeige43_npu_batch_api(void* engine) {
    static const flm_batch_api api = {
        FLM_BATCH_API_VERSION, sizeof(flm_batch_api),
        [](void* e) -> int { auto* m = as_nbe(e); return m ? m->_impl->max_batch_slots : 0; },
        [](void* e) -> int { auto* m = as_nbe(e); return m ? m->_impl->MAX_L : 0; },
        [](void*) -> int { return VOCAB; },
        [](void* e, int slot) -> int { auto* m = as_nbe(e); return m ? m->_impl->select_slot(slot) : -1; },
        [](void* e, int n, const int* slots, const int* ids, const uint16_t** logits) -> int {
            auto* m = as_nbe(e);
            return m ? m->_impl->forward_multi_slot_step(n, slots, ids, logits) : -1;
        },
        [](void* e, int slot) -> int { auto* m = as_nbe(e); return m ? m->_impl->slot_length(slot) : 0; },
        [](void* e, int slot) -> int { auto* m = as_nbe(e); return m ? m->_impl->slot_clear(slot) : -1; },
        [](void* e) -> const char* { auto* m = as_nbe(e); return m ? m->_impl->last_batch_err.c_str() : "invalid engine"; },
        nullptr,
        nullptr,
    };
    return engine && as_nbe(engine) ? &api : nullptr;
}
