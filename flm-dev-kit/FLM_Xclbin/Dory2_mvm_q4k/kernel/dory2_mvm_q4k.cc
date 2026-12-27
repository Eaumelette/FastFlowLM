// Copyright (c) 2026 dory2-flm contributors.
// Zero-padding 16-channel M=1 Q4_K MVM kernel for Dory 2.0 4B.
// Zero RTP overhead: rounds is passed in the 64-byte header at the front of x.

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

#if !defined(__chess__)
__attribute__((section(".data")))
#endif
static bool is_y_ping = false;
#if !defined(__chess__)
__attribute__((section(".data")))
#endif
static bool is_w_ping = false;

alignas(aie::vector_decl_align) static float y_acc[QXNX_ROW_BLOCK_SIZE];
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

    const int32_t rounds = reinterpret_cast<volatile const int32_t*>(x_pkt)[0];
    bf16* x = x_pkt + HDR_BF16;

    for (int l = 0; l < NUM_GROUPS; l++) {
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

        for (int k = 0; k < K_BLOCKS; k++) {
            bf16* x_using = x + k * QXNX_COL_BLOCK_SIZE;

            _lock_acquire(w_cons_lock);
            is_w_ping = !is_w_ping;
            q4k_block_t* w_using = is_w_ping ? w_ping : w_pong;

            _Q4K_x_bf16(c_accum_s, c_accum_m, c_accum_b, x_using, w_using,
                        b_col_reduce_add + REDUCE_LIMBS * k * (QXNX_COL_BLOCK_SIZE / GGML_GROUP_SIZE));

            _lock_release(w_prod_lock);
        }
        _Q4K_finalize(y_acc, c_accum_s, c_accum_m, c_accum_b);

        _lock_acquire(y_prod_lock);
        is_y_ping = !is_y_ping;
        bf16* y_using = is_y_ping ? y_ping : y_pong;
        copy_y<QXNX_ROW_BLOCK_SIZE>(y_using, y_acc);
        _lock_release(y_cons_lock);
    }

    _lock_release(x_prod_lock);
}
}
