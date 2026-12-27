// Copyright (c) 2026 dory2-flm contributors.
// Dory 2.0 4B Gated DeltaProduct (GDP) AIE2P kernel (full FP32):
//   - 32 cores (8 cols = HK=8, 4 rows x 3 value heads = HV=96)
//   - SK=64, SV=32, M_HH=3 Householder steps per token
//   - Zero RTP: header block carries (num_states, L)
//   - Local FP32 state S[3][64][32] = 24 KB, col-major [SK][SV]
//   - Two 1536 B input blocks per token (full FP32 q, k, v, dec, beta)
//   - Exact 3-limb triangular FP32-exact MACs (~6e-8) throughout

#include <aie_api/aie.hpp>
#include <cstdint>
#include <cstring>
#include "common.h"
#include "aie_kernel_utils.h"
#include "bf16_limb_math.hpp"

constexpr int HEADS_PER_CORE = 3;
constexpr int SK = 64;
constexpr int SV = 32;
constexpr int M_HH = 3;
constexpr int VEC = 32;

constexpr int IN_BLK_BYTES = 1536;
constexpr int OUT_BLK_BYTES = 384;
constexpr int STATE_IN_BLKS = 16;                        // 16 * 1536 = 24576 B
constexpr int STATE_OUT_BLKS = 64;                       // 64 * 384  = 24576 B
constexpr float INV_SQRT_SK = 0.125f;                    // 1 / sqrt(64)

constexpr int in_prod_lock  = 0;
constexpr int in_cons_lock  = 1;
constexpr int out_prod_lock = 2;
constexpr int out_cons_lock = 3;

#if !defined(__chess__)
__attribute__((section(".data")))
#endif
static bool is_in_ping = false;
#if !defined(__chess__)
__attribute__((section(".data")))
#endif
static bool is_out_ping = false;

// Token input layout (two 1536 B blocks per token, pure FP32):
//   Block A:
//     [0..255]     float q[64]         (256 B)
//     [256..1023]  float k[3][64]      (768 B)
//     [1024..1035] float dec[3]        (12 B)
//     [1036..1071] float beta[3][3]    (36 B)
//     [1072..1535] pad                 (464 B)
//   Block B:
//     [0..1151]    float v[3][3][32]   (1152 B)
//     [1152..1535] pad                 (384 B)
static inline bf16* acquire_in(bf16* in_ping, bf16* in_pong) {
    _lock_acquire(in_cons_lock);
    is_in_ping = !is_in_ping;
    return is_in_ping ? in_ping : in_pong;
}

static inline void release_in() {
    _lock_release(in_prod_lock);
}

static inline bf16* acquire_out(bf16* out_ping, bf16* out_pong) {
    _lock_acquire(out_prod_lock);
    is_out_ping = !is_out_ping;
    return is_out_ping ? out_ping : out_pong;
}

static inline void release_out() {
    _lock_release(out_cons_lock);
}

// One Householder step on one head S_u[SK=64][SV=32] (col-major).
// Full FP32 inputs + 3-limb triangular FP32-exact MACs (~6e-8 max rel err).
template <bool FIRST_S, bool LAST_S>
__attribute__((noinline))
static void gdp_head_step(
    float* __restrict__ S_u,
    const float* __restrict__ k_ptr,
    const float* __restrict__ v_ptr,
    const float* __restrict__ q_ptr,
    float dec_val,
    float beta_val,
    float* __restrict__ o_ptr
) {
    // 1) d = S_u @ k  (SK=64 columns x SV=32 lanes, FP32-exact 3-limb)
    aie::accum<accfloat, VEC> d_acc = aie::zeros<accfloat, VEC>();
    {
        const float* s_it = S_u;
        const float* k_it = k_ptr;
        AIE_LOOP_RANGE(SK, SK)
        for (int col = 0; col < SK; ++col) {
            auto k_l = bf16_limb::split_f32_3(aie::broadcast<float, VEC>(*k_it++));
            aie::vector<float, VEC> sv = aie::load_v<VEC>(s_it);
            d_acc = bf16_limb::mac_limbs3_f32_tri(d_acc, k_l, sv);
            s_it += VEC;
        }
    }

    // 2) delta = beta * v - (FIRST_S ? beta * dec : beta) * d
    const bf16_limb::limbs3<VEC> beta_l = bf16_limb::split_f32_3(aie::broadcast<float, VEC>(beta_val));
    const float bd_scalar = FIRST_S ? (beta_val * dec_val) : beta_val;
    const bf16_limb::limbs3<VEC> bd_l = bf16_limb::split_f32_3(aie::broadcast<float, VEC>(bd_scalar));
    aie::vector<float, VEC> v_vec = aie::load_v<VEC>(v_ptr);
    aie::accum<accfloat, VEC> u_acc = aie::zeros<accfloat, VEC>();
    u_acc = bf16_limb::mac_limbs3_f32_tri(u_acc, beta_l, v_vec);
    u_acc = bf16_limb::msc_limbs3_f32_tri(u_acc, bd_l, d_acc.template to_vector<float>());
    const bf16_limb::limbs3<VEC> dl = bf16_limb::split_f32_3(u_acc.template to_vector<float>());

    // 3) S_u = (FIRST_S ? dec * S_u : S_u) + delta @ k^T  (+ optional o = S_u @ (q * 0.125))
    bf16_limb::limbs3<VEC> dec_l;
    if constexpr (FIRST_S) {
        dec_l = bf16_limb::split_f32_3(aie::broadcast<float, VEC>(dec_val));
    }
    aie::accum<accfloat, VEC> o_acc;
    if constexpr (LAST_S) {
        o_acc = aie::zeros<accfloat, VEC>();
    }
    {
        float* s_it = S_u;
        const float* k_it = k_ptr;
        const float* q_it = q_ptr;
        AIE_LOOP_RANGE(SK, SK)
        for (int col = 0; col < SK; ++col) {
            auto k_l = bf16_limb::split_f32_3(aie::broadcast<float, VEC>(*k_it++));
            aie::vector<float, VEC> sv = aie::load_v<VEC>(s_it);
            aie::accum<accfloat, VEC> ns;
            if constexpr (FIRST_S) {
                ns = aie::zeros<accfloat, VEC>();
                ns = bf16_limb::mac_limbs3_tri(ns, dl, k_l);
                ns = bf16_limb::mac_limbs3_f32_tri(ns, dec_l, sv);
            } else {
                ns.from_vector(sv);
                ns = bf16_limb::mac_limbs3_tri(ns, dl, k_l);
            }
            aie::vector<float, VEC> ns_f = ns.template to_vector<float>();
            aie::store_v(s_it, ns_f);
            if constexpr (LAST_S) {
                auto q_l = bf16_limb::split_f32_3(aie::broadcast<float, VEC>((*q_it++) * INV_SQRT_SK));
                o_acc = bf16_limb::mac_limbs3_f32_tri(o_acc, q_l, ns_f);
            }
            s_it += VEC;
        }
    }
    if constexpr (LAST_S) {
        aie::store_v(o_ptr, o_acc.template to_vector<float>());
    }
}

extern "C" {
void dory2_gdp(
    bf16* out_ping,
    bf16* out_pong,
    bf16* in_ping,
    bf16* in_pong,
    float* S_local
) {
    aie::set_rounding(aie::rounding_mode::conv_even);

    // Block 0: header (num_states, L)
    bf16* hdr_p = acquire_in(in_ping, in_pong);
    const volatile uint32_t* hdr = reinterpret_cast<const volatile uint32_t*>(hdr_p);
    const uint32_t num_states = hdr[0];
    const uint32_t L = hdr[1];
    release_in();

    for (uint32_t st = 0; st < num_states; ++st) {
        // Load S_local[3][64][32] = 24576 B (16 x 1536 B blocks)
        float* s_dst = S_local;
        for (int b = 0; b < STATE_IN_BLKS; ++b) {
            bf16* blk = acquire_in(in_ping, in_pong);
            const float* src = reinterpret_cast<const float*>(blk);
            for (int i = 0; i < (IN_BLK_BYTES / 4); i += VEC) {
                aie::store_v(s_dst + i, aie::load_v<VEC>(src + i));
            }
            s_dst += (IN_BLK_BYTES / 4);
            release_in();
        }

        // Process L tokens (2 input blocks per token; hold only 1 input buffer at a time)
        for (uint32_t t = 0; t < L; ++t) {
            float q_loc[SK];
            float k_loc[M_HH * SK];
            float dec_loc[HEADS_PER_CORE];
            float beta_loc[HEADS_PER_CORE * M_HH];
            {
                bf16* blk_a = acquire_in(in_ping, in_pong);
                const uint8_t* base_a = reinterpret_cast<const uint8_t*>(blk_a);
                memcpy(q_loc, base_a + 0, sizeof(q_loc));
                memcpy(k_loc, base_a + 256, sizeof(k_loc));
                memcpy(dec_loc, base_a + 1024, sizeof(dec_loc));
                memcpy(beta_loc, base_a + 1036, sizeof(beta_loc));
                release_in();
            }

            bf16* blk_b = acquire_in(in_ping, in_pong);
            const float* v_base = reinterpret_cast<const float*>(blk_b);

            bf16* o_blk = acquire_out(out_ping, out_pong);
            float* o_base = reinterpret_cast<float*>(o_blk);

            for (int u = 0; u < HEADS_PER_CORE; ++u) {
                float* S_u = S_local + u * (SK * SV);
                const float dec_u = dec_loc[u];
                const float* b_u = beta_loc + u * M_HH;
                const float* v_u = v_base + u * (M_HH * SV);
                float* o_u = o_base + u * SV;

                gdp_head_step<true, false>(S_u, k_loc + 0 * SK, v_u + 0 * SV, q_loc, dec_u, b_u[0], o_u);
                gdp_head_step<false, false>(S_u, k_loc + 1 * SK, v_u + 1 * SV, q_loc, 1.0f, b_u[1], o_u);
                gdp_head_step<false, true>(S_u, k_loc + 2 * SK, v_u + 2 * SV, q_loc, 1.0f, b_u[2], o_u);
            }
            release_out();
            release_in();
        }

        // Store updated S_local[3][64][32] = 24576 B (64 x 384 B blocks)
        const float* s_src = S_local;
        for (int b = 0; b < STATE_OUT_BLKS; ++b) {
            bf16* o_blk = acquire_out(out_ping, out_pong);
            float* dst = reinterpret_cast<float*>(o_blk);
            for (int i = 0; i < (OUT_BLK_BYTES / 4); i += VEC) {
                aie::store_v(dst + i, aie::load_v<VEC>(s_src + i));
            }
            s_src += (OUT_BLK_BYTES / 4);
            release_out();
        }
    }
}
}
