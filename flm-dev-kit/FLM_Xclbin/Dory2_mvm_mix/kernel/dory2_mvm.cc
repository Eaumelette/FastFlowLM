// Copyright (c) 2026 dory2-flm contributors.
// Standalone runtime-configurable mixed Q4_1 / Q8_0 M=1 MVM kernel for Dory 2.0 4B.
// Exact same 10240 B mix_unit_t layout as prefill.xclbin (qwen3_speech_prefill_mm).
// Supports up to 2 contiguous row bands per dispatch (e.g., GDP VKQ in Q4_1 + Z in Q8_0).

#include <aie_api/aie.hpp>
#include <cstdint>
#include "common.h"
#include "aie_kernel_utils.h"
#include "bf16_limb_math.hpp"

#ifndef QMM_LIMB_PRECISION
#define QMM_LIMB_PRECISION 1
#endif

constexpr int Q4NX_ROW_BLOCK_SIZE = 32;
constexpr int Q4NX_COL_BLOCK_SIZE = 256;
constexpr int Q4NX_GROUP_SIZE     = 32;
constexpr int PARALLEL_ROWS       = 32;
constexpr int MAX_DIN             = 12288;
constexpr int MAX_X_GROUPS        = MAX_DIN / Q4NX_GROUP_SIZE;  // 384

constexpr int NIBBLES_PER_LOAD    = 128;
constexpr int Q4_COLS_PER_LOAD    = NIBBLES_PER_LOAD / PARALLEL_ROWS;  // 4
constexpr int Q4_LOADS_PER_GROUP  = Q4NX_GROUP_SIZE / Q4_COLS_PER_LOAD;  // 8

constexpr int INT8_PER_LOAD       = 64;
constexpr int Q8_COLS_PER_LOAD    = INT8_PER_LOAD / PARALLEL_ROWS;     // 2
constexpr int Q8_LOADS_PER_GROUP  = Q4NX_GROUP_SIZE / Q8_COLS_PER_LOAD; // 16

constexpr int x_prod_lock = 0;
constexpr int x_cons_lock = 1;
constexpr int w_prod_lock = 2;
constexpr int w_cons_lock = 3;
constexpr int y_prod_lock = 4;
constexpr int y_cons_lock = 5;

constexpr int FMT_Q4_1 = 0;
constexpr int FMT_Q8_0 = 1;

typedef struct {
    bf16 scales[Q4NX_ROW_BLOCK_SIZE * Q4NX_COL_BLOCK_SIZE / Q4NX_GROUP_SIZE];  // 512 B
    bf16 mins[Q4NX_ROW_BLOCK_SIZE * Q4NX_COL_BLOCK_SIZE / Q4NX_GROUP_SIZE];    // 512 B
    uint4 qs[Q4NX_ROW_BLOCK_SIZE * Q4NX_COL_BLOCK_SIZE / 2];                   // 4096 B
} q41_block_t;

typedef struct {
    bf16 scales[Q4NX_ROW_BLOCK_SIZE * Q4NX_COL_BLOCK_SIZE / Q4NX_GROUP_SIZE];  // 512 B
    int8 qs[Q4NX_ROW_BLOCK_SIZE * Q4NX_COL_BLOCK_SIZE];                        // 8192 B
} q80_block_t;

typedef struct {
    q41_block_t q41[2];
} mix_unit_t;

static_assert(sizeof(q41_block_t) == 5120, "q41_block_t must be 5120 B");
static_assert(sizeof(q80_block_t) == 8704, "q80_block_t must be 8704 B");
static_assert(sizeof(mix_unit_t) == 10240, "mix_unit_t must be 10240 B");

__attribute__((always_inline))
static inline void _q4_group_mac(
    aie::accum<accfloat, PARALLEL_ROWS>& acc,
    const uint4*& it_quant,
    const aie::vector<bf16, Q4NX_GROUP_SIZE>& b_col,
    const aie::vector<bf16, PARALLEL_ROWS>& scale
) {
    aie::accum<accfloat, PARALLEL_ROWS> t0;

    AIE_LOOP_UNROLL(2)
    for (int l = 0; l < Q4_LOADS_PER_GROUP; l++) {
        aie::vector<uint4, NIBBLES_PER_LOAD> q_raw = aie::load_v<NIBBLES_PER_LOAD>(it_quant);
        it_quant += NIBBLES_PER_LOAD / 2;

        aie::accum<accfloat, NIBBLES_PER_LOAD> q_acc;
        q_acc.from_vector(aie::to_float(q_raw, 0));
        aie::vector<bf16, NIBBLES_PER_LOAD> q_bf16 = q_acc.template to_vector<bf16>();

        AIE_LOOP_UNROLL_FULL
        for (int k = 0; k < Q4_COLS_PER_LOAD; k++) {
            const int col = l * Q4_COLS_PER_LOAD + k;
            auto q0 = q_bf16.template extract<PARALLEL_ROWS>(k);
            if (col == 0) t0 = aie::mul(q0, b_col.get(col));
            else          t0 = aie::mac(t0, q0, b_col.get(col));
        }
    }

#if QMM_LIMB_PRECISION
    acc = bf16_limb::mac_f32_bf16_low(acc, t0.template to_vector<float>(), scale);
#else
    acc = aie::mac(acc, t0.template to_vector<bf16>(), scale);
#endif
}

static void _q41_block(
    aie::accum<accfloat, PARALLEL_ROWS>& acc_c,
    const bf16* x,
    const q41_block_t* w,
    const bf16* b_col_reduce
) {
    constexpr int NUM_GROUPS = Q4NX_COL_BLOCK_SIZE / Q4NX_GROUP_SIZE;
    const uint4* it_quant = w->qs;
    const bf16* it_x = x;
    const bf16* it_scale = w->scales;
    const bf16* it_min = w->mins;
    const bf16* it_reduce = b_col_reduce;
    aie::accum<accfloat, PARALLEL_ROWS> c_accum = acc_c;

    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(NUM_GROUPS, NUM_GROUPS)
    for (int g = 0; g < NUM_GROUPS; g++) AIE_LOOP_FLATTEN {
        aie::vector<bf16, Q4NX_GROUP_SIZE> b_col = aie::load_v<Q4NX_GROUP_SIZE>(it_x);
        it_x += Q4NX_GROUP_SIZE;
        aie::vector<bf16, PARALLEL_ROWS> a_scales = aie::load_v<PARALLEL_ROWS>(it_scale);
        it_scale += Q4NX_ROW_BLOCK_SIZE;
        _q4_group_mac(c_accum, it_quant, b_col, a_scales);

        aie::vector<bf16, PARALLEL_ROWS> a_mins = aie::load_v<PARALLEL_ROWS>(it_min);
        it_min += Q4NX_ROW_BLOCK_SIZE;
#if QMM_LIMB_PRECISION
        c_accum = aie::mac(c_accum, a_mins, *(it_reduce + 1));
#endif
        c_accum = aie::mac(c_accum, a_mins, *it_reduce);
        it_reduce += 2;
    }
    acc_c = c_accum;
}

static void _q80_block(
    aie::accum<accfloat, PARALLEL_ROWS>& acc_c,
    const bf16* x,
    const q80_block_t* w
) {
    constexpr int NUM_GROUPS = Q4NX_COL_BLOCK_SIZE / Q4NX_GROUP_SIZE;
    const int8* it_quant = w->qs;
    const bf16* it_scale = w->scales;
    const bf16* it_x = x;
    aie::accum<accfloat, PARALLEL_ROWS> c_accum = acc_c;

    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(NUM_GROUPS, NUM_GROUPS)
    for (int g = 0; g < NUM_GROUPS; g++) AIE_LOOP_FLATTEN {
        aie::vector<bf16, Q4NX_GROUP_SIZE> b_col = aie::load_v<Q4NX_GROUP_SIZE>(it_x);
        it_x += Q4NX_GROUP_SIZE;

        aie::accum<accfloat, PARALLEL_ROWS> t;
        t.from_vector(aie::zeros<bf16, PARALLEL_ROWS>());

        AIE_LOOP_RANGE(Q8_LOADS_PER_GROUP, Q8_LOADS_PER_GROUP)
        AIE_LOOP_UNROLL(4)
        for (int l = 0; l < Q8_LOADS_PER_GROUP; l++) {
            aie::vector<int8, INT8_PER_LOAD> q_raw = aie::load_v<INT8_PER_LOAD>(it_quant);
            it_quant += INT8_PER_LOAD;

            aie::accum<accfloat, INT8_PER_LOAD> q_acc;
            q_acc.from_vector(aie::to_float(q_raw, 0));
            aie::vector<bf16, INT8_PER_LOAD> q_bf16 = q_acc.template to_vector<bf16>();

            AIE_LOOP_UNROLL_FULL
            for (int k = 0; k < Q8_COLS_PER_LOAD; k++) {
                t = aie::mac(t, q_bf16.template extract<PARALLEL_ROWS>(k),
                             b_col.get(l * Q8_COLS_PER_LOAD + k));
            }
        }

        aie::vector<bf16, PARALLEL_ROWS> a_scales = aie::load_v<PARALLEL_ROWS>(it_scale);
        it_scale += PARALLEL_ROWS;
#if QMM_LIMB_PRECISION
        c_accum = bf16_limb::mac_f32_bf16_low(c_accum, t.template to_vector<float>(), a_scales);
#else
        c_accum = aie::mac(c_accum, t.template to_vector<bf16>(), a_scales);
#endif
    }
    acc_c = c_accum;
}

template <int m>
static inline void copy_y(bf16* y, const float* y_acc) {
    for (int i = 0; i < m / 16; i++) {
        aie::vector<float, 16> y_vec = aie::load_v<16>(y_acc + i * 16);
        aie::accum<accfloat, 16> acc;
        acc.from_vector(y_vec);
        aie::store_v(y + i * 16, acc.template to_vector<bf16>());
    }
}

// Peano's CDO loader does not zero .bss: keep ping/pong selectors in .data.
#if !defined(__chess__)
__attribute__((section(".data")))
#endif
static bool is_y_ping = false;
#if !defined(__chess__)
__attribute__((section(".data")))
#endif
static bool is_w_ping = false;

// Static scratch kept off the stack to avoid SP-immediate spill issues.
alignas(aie::vector_decl_align) static float y_acc[Q4NX_ROW_BLOCK_SIZE];
alignas(aie::vector_decl_align) static bf16 b_col_reduce[2 * MAX_X_GROUPS];

extern "C" {
void dory2_mvm(
    bf16* y_ping,
    bf16* y_pong,
    mix_unit_t* w_ping,
    mix_unit_t* w_pong,
    bf16* x,
    int32_t* rtp_cfg_raw
) {
    aie::set_rounding(aie::rounding_mode::conv_even);

    _lock_acquire(x_cons_lock);

    volatile const int32_t* rtp_cfg = rtp_cfg_raw;
    const int32_t rounds[2] = { rtp_cfg[0], rtp_cfg[3] };
    const int32_t units[2]  = { rtp_cfg[1], rtp_cfg[4] };
    const int32_t fmt[2]    = { rtp_cfg[2], rtp_cfg[5] };
    const int32_t x_groups  = rtp_cfg[6];

    const bool need_q4_reduce =
        (rounds[0] > 0 && fmt[0] == FMT_Q4_1) ||
        (rounds[1] > 0 && fmt[1] == FMT_Q4_1);

    if (need_q4_reduce) {
        for (int g = 0; g < x_groups; g++) {
            aie::accum<accfloat, Q4NX_GROUP_SIZE> x_acc;
            x_acc.from_vector(aie::load_v<Q4NX_GROUP_SIZE>(x + g * Q4NX_GROUP_SIZE));
            float sum = aie::reduce_add(x_acc.template to_vector<float>());
            bf16 hi = bf16(sum);
            b_col_reduce[2 * g]     = hi;
            b_col_reduce[2 * g + 1] = bf16(AIE_FSUB(sum, float(hi)));
        }
    }

    for (int b = 0; b < 2; b++) {
        const int32_t nr = rounds[b];
        if (nr <= 0) continue;
        const int32_t nu = units[b];
        const int32_t bf = fmt[b];

        for (int r = 0; r < nr; r++) {
            aie::accum<accfloat, PARALLEL_ROWS> c_accum;
            c_accum.from_vector(aie::zeros<bf16, PARALLEL_ROWS>());

            if (bf == FMT_Q4_1) {
                for (int u = 0; u < nu; u++) {
                    _lock_acquire(w_cons_lock);
                    is_w_ping = !is_w_ping;
                    mix_unit_t* wu = is_w_ping ? w_ping : w_pong;
                    const int s0 = 2 * u;
                    const int s1 = 2 * u + 1;
                    _q41_block(c_accum, x + s0 * Q4NX_COL_BLOCK_SIZE, &wu->q41[0],
                               b_col_reduce + 2 * s0 * (Q4NX_COL_BLOCK_SIZE / Q4NX_GROUP_SIZE));
                    _q41_block(c_accum, x + s1 * Q4NX_COL_BLOCK_SIZE, &wu->q41[1],
                               b_col_reduce + 2 * s1 * (Q4NX_COL_BLOCK_SIZE / Q4NX_GROUP_SIZE));
                    _lock_release(w_prod_lock);
                }
            } else {
                for (int u = 0; u < nu; u++) {
                    _lock_acquire(w_cons_lock);
                    is_w_ping = !is_w_ping;
                    mix_unit_t* wu = is_w_ping ? w_ping : w_pong;
                    _q80_block(c_accum, x + u * Q4NX_COL_BLOCK_SIZE,
                               reinterpret_cast<const q80_block_t*>(wu));
                    _lock_release(w_prod_lock);
                }
            }

            aie::store_v(y_acc, c_accum.template to_vector<float>());

            _lock_acquire(y_prod_lock);
            is_y_ping = !is_y_ping;
            bf16* y_using = is_y_ping ? y_ping : y_pong;
            copy_y<Q4NX_ROW_BLOCK_SIZE>(y_using, y_acc);
            _lock_release(y_cons_lock);
        }
    }

    _lock_release(x_prod_lock);
}
}
