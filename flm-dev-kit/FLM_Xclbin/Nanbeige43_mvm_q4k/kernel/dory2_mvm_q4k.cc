// Copyright (c) 2026 dory2-flm contributors.
// Zero-padding 16-channel M=1 Q4_K MVM kernel (v2) for Dory 2.0 4B.
// Zero RTP overhead: header in first 64 B of x_pkt:
//   hdr[0] = rounds   (output 1024-row rounds)
//   hdr[1] = flags    (bit 0: FLAG_RELU2, bit 1: FLAG_ACCUM_K4)
//   hdr[2] = kc_idx   (0..kc_total-1 when FLAG_ACCUM_K4 is set)
//   hdr[3] = kc_total (default 4 when FLAG_ACCUM_K4 is set)
// Legacy v1 callers leave hdr[1..3] == 0 and get exact v1 behavior.

#include <aie_api/aie.hpp>
#include <cstdint>
#include "common.h"
#include "aie_kernel_utils.h"
#include "q8_core.h"
#include "q4k_core.h"

constexpr int DIN        = 3072;
constexpr int K_BLOCKS   = DIN / QXNX_COL_BLOCK_SIZE;  // 12
constexpr int NUM_GROUPS = DIN / GGML_GROUP_SIZE;      // 96
constexpr int HDR_BF16   = 32;                         // 64 B header (int32_t hdr[16])

constexpr int32_t FLAG_RELU2    = 1;
constexpr int32_t FLAG_ACCUM_K4 = 2;

constexpr int x_prod_lock = 0;
constexpr int x_cons_lock = 1;
constexpr int w_prod_lock = 2;
constexpr int w_cons_lock = 3;
constexpr int y_prod_lock = 4;
constexpr int y_cons_lock = 5;

static_assert(sizeof(q4k_block_t) == 4736, "q4k_block_t must be 4736 B");

template <int m>
static inline void copy_y(bf16* y, const float* y_acc) {
    for (int i = 0; i < m / 16; i++) {
        aie::vector<float, 16> y_vec = aie::load_v<16>(y_acc + i * 16);
        aie::accum<accfloat, 16> acc;
        acc.from_vector(y_vec);
        aie::store_v(y + i * 16, acc.template to_vector<bf16>());
    }
}

static inline void apply_relu2(float* y_acc) {
    const aie::vector<float, 16> zeros = aie::zeros<float, 16>();
    for (int i = 0; i < QXNX_ROW_BLOCK_SIZE / 16; i++) {
        aie::vector<float, 16> v = aie::load_v<16>(y_acc + i * 16);
        v = aie::max(v, zeros);
        aie::accum<accfloat, 16> sq = aie::mul(v, v);
        aie::store_v(y_acc + i * 16, sq.template to_vector<float>());
    }
}

#if !defined(__chess__)
__attribute__((section(".data")))
#endif
static bool is_y_ping = false;
#if !defined(__chess__)
__attribute__((section(".data")))
#endif
static bool is_w_ping = false;

alignas(aie::vector_decl_align) static float y_acc[QXNX_ROW_BLOCK_SIZE];
alignas(aie::vector_decl_align) static float y_acc_k4[3][QXNX_ROW_BLOCK_SIZE];
alignas(aie::vector_decl_align) static bf16 b_col_reduce_add[REDUCE_LIMBS * NUM_GROUPS];

extern "C" {
void dory2_mvm_q4k(
    bf16* y_ping,
    bf16* y_pong,
    q4k_block_t* w_ping,
    q4k_block_t* w_pong,
    bf16* x_pkt
) {
    aie::set_rounding(aie::rounding_mode::conv_even);

    _lock_acquire(x_cons_lock);

    volatile const int32_t* hdr = reinterpret_cast<volatile const int32_t*>(x_pkt);
    const int32_t rounds   = hdr[0];
    const int32_t flags    = hdr[1];
    const int32_t kc_idx   = hdr[2];
    const int32_t kc_total = hdr[3];
    const int32_t k_blks   = (hdr[4] > 0 && hdr[4] <= K_BLOCKS) ? hdr[4] : K_BLOCKS;
    const int32_t n_groups = k_blks * 8;
    const bool do_relu2    = (flags & FLAG_RELU2) != 0;
    const bool do_accum_k4 = (flags & FLAG_ACCUM_K4) != 0;
    bf16* x = x_pkt + HDR_BF16;

    for (int l = 0; l < n_groups; l++) {
        aie::accum<accfloat, GGML_GROUP_SIZE> x_acc;
        x_acc.from_vector(aie::load_v<GGML_GROUP_SIZE>(x + GGML_GROUP_SIZE * l));
        float sum = aie::reduce_add(x_acc.template to_vector<float>());
        bf16 l0 = bf16(sum);
        b_col_reduce_add[REDUCE_LIMBS * l]     = l0;
        b_col_reduce_add[REDUCE_LIMBS * l + 1] = bf16(AIE_FSUB(sum, float(l0)));
    }

    for (int r = 0; r < rounds; r++) {
        q4k_accum_t c_accum_s, c_accum_m, c_accum_b;
        _Q4K_zero(c_accum_s, c_accum_m, c_accum_b);

        for (int k = 0; k < k_blks; k++) {
            bf16* x_using = x + k * QXNX_COL_BLOCK_SIZE;

            _lock_acquire(w_cons_lock);
            is_w_ping = !is_w_ping;
            q4k_block_t* w_using = is_w_ping ? w_ping : w_pong;

            _Q4K_x_bf16(c_accum_s, c_accum_m, c_accum_b, x_using, w_using,
                        b_col_reduce_add + REDUCE_LIMBS * k * (QXNX_COL_BLOCK_SIZE / GGML_GROUP_SIZE));

            _lock_release(w_prod_lock);
        }
        _Q4K_finalize(y_acc, c_accum_s, c_accum_m, c_accum_b);

        if (do_relu2) {
            apply_relu2(y_acc);
        }

        if (do_accum_k4) {
            float* acc_slot = y_acc_k4[r];
            if (kc_idx == 0) {
                for (int i = 0; i < QXNX_ROW_BLOCK_SIZE / 16; i++) {
                    aie::store_v(acc_slot + i * 16, aie::load_v<16>(y_acc + i * 16));
                }
            } else {
                for (int i = 0; i < QXNX_ROW_BLOCK_SIZE / 16; i++) {
                    aie::vector<float, 16> prev = aie::load_v<16>(acc_slot + i * 16);
                    aie::vector<float, 16> cur  = aie::load_v<16>(y_acc + i * 16);
                    aie::store_v(acc_slot + i * 16, aie::add(prev, cur));
                }
            }
            if (kc_idx + 1 == kc_total) {
                _lock_acquire(y_prod_lock);
                is_y_ping = !is_y_ping;
                bf16* y_using = is_y_ping ? y_ping : y_pong;
                copy_y<QXNX_ROW_BLOCK_SIZE>(y_using, acc_slot);
                _lock_release(y_cons_lock);
            }
        } else {
            _lock_acquire(y_prod_lock);
            is_y_ping = !is_y_ping;
            bf16* y_using = is_y_ping ? y_ping : y_pong;
            copy_y<QXNX_ROW_BLOCK_SIZE>(y_using, y_acc);
            _lock_release(y_cons_lock);
        }
    }

    _lock_release(x_prod_lock);
}
}
