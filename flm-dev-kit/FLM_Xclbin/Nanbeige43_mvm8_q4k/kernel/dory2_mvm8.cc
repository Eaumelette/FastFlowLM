// Copyright (c) 2026 dory2-flm contributors.
// 8-token batched Q4_K MVM verify/prefill kernel for Dory 2.0 4B (Din=3072, LMH_XSPLIT=1).
// Adapted from FLM_Xclbin/Qwen3_5/lm_head8/kernel/qmm8.cc.
// Reads exact same 4736 B Q4_K blocks as dory2_mvm_q4k.xclbin (zero-copy!).
// Zero RTP overhead: 64-byte header at front of xa (hdr[1..3]==0 keeps exact v1 behavior):
//   hdr[0] = rounds   (output 1024-row rounds)
//   hdr[1] = flags    (bit 0: FLAG_RELU2, bit 1: FLAG_ACCUM_K4)
//   hdr[2] = kc_idx   (0..kc_total-1 when FLAG_ACCUM_K4 is set)
//   hdr[3] = kc_total (default 4 when FLAG_ACCUM_K4 is set)

#include <aie_api/aie.hpp>
#include <cstdint>
#include "common.h"
#include "aie_kernel_utils.h"
#include "bf16_limb_math.hpp"

constexpr int LMH_D          = 3072;
constexpr int K_BLOCKS       = LMH_D / 256;          // 12
constexpr int HDR_BYTES      = 64;
constexpr int X_TILES_BYTES  = LMH_D / 8 * 72;       // 27648
constexpr int XS_TILES_BYTES = K_BLOCKS * 72;        // 864
static_assert(LMH_D % 256 == 0);

constexpr int32_t FLAG_RELU2    = 1;
constexpr int32_t FLAG_ACCUM_K4 = 2;

constexpr int W_SCALES = 0, W_MINS = 256, W_QS = 512, W_S = 4608, W_M = 4672;

using bfp_vec = aie::block_vector<bfp16ebs8, 64>;

static inline __attribute__((always_inline)) v64bfp16ebs8 int_bfp(aie::vector<uint8, 64> m, int e) {
    const int e4 = e * 0x01010101;
    v64bfp16ebs8 b = insert(insert(v64bfp16ebs8{}, 0, e4), 1, e4);
    return insert(b, (v64int8)aie::vector_cast<int8>(m));
}

static inline __attribute__((always_inline)) aie::vector<bf16, 64> rep8(aie::vector<bf16, 8> v) {
    aie::vector<bf16, 16> v16 = aie::concat(v, v);
    aie::vector<bf16, 32> v32 = aie::concat(v16, v16);
    return aie::concat(v32, v32);
}

static inline __attribute__((always_inline)) void regroup_qs(uint8_t* qs) {
    for (int kt = 0; kt < 32; kt++) {
        uint8_t* p = qs + 128 * kt;
        const aie::vector<uint32, 16> a = aie::load_v<16>((const uint32*)p);
        const aie::vector<uint32, 16> b = aie::load_v<16>((const uint32*)(p + 64));
        const auto [e, o] = aie::interleave_unzip(a, b, 1);
        const auto [r0, r2] = aie::interleave_unzip(e.extract<8>(0), e.extract<8>(1), 1);
        const auto [r1, r3] = aie::interleave_unzip(o.extract<8>(0), o.extract<8>(1), 1);
        aie::store_v((uint32*)p, aie::concat(r0, r1));
        aie::store_v((uint32*)(p + 64), aie::concat(r2, r3));
    }
}

constexpr int w_prod_lock = 2;
constexpr int w_cons_lock = 3;
constexpr int y_prod_lock = 4;
constexpr int y_cons_lock = 5;

static inline void apply_relu2(float* y_acc) {
    const aie::vector<float, 16> zeros = aie::zeros<float, 16>();
    for (int i = 0; i < 256; i += 16) {
        aie::vector<float, 16> v = aie::load_v<16>(y_acc + i);
        v = aie::max(v, zeros);
        aie::accum<accfloat, 16> sq = aie::mul(v, v);
        aie::store_v(y_acc + i, sq.template to_vector<float>());
    }
}

extern "C" {
void dory2_mvm8_q4k(
    bf16* y_ping,
    bf16* y_pong,
    uint8_t* w_ping,
    uint8_t* w_pong,
    uint8_t* xa,
    uint8_t* xb
) {
    aie::set_rounding(aie::rounding_mode::conv_even);

    volatile const int32_t* hdr = reinterpret_cast<volatile const int32_t*>(xa);
    const int32_t rounds   = hdr[0];
    const int32_t flags    = hdr[1];
    const int32_t kc_idx   = hdr[2];
    const int32_t kc_total = hdr[3];
    const int32_t k_blks   = (hdr[4] > 0 && hdr[4] <= K_BLOCKS) ? hdr[4] : K_BLOCKS;
    const bool do_relu2    = (flags & FLAG_RELU2) != 0;
    const bool do_accum_k4 = (flags & FLAG_ACCUM_K4) != 0;
    uint8_t* const x_hi  = xa + HDR_BYTES;
    uint8_t* const x_lo  = xb + HDR_BYTES;
    uint8_t* const xs_hi = xa + HDR_BYTES + X_TILES_BYTES;
    uint8_t* const xs_lo = xb + HDR_BYTES + X_TILES_BYTES;

#if !defined(__chess__)
    __attribute__((section(".data")))
#endif
    static bool is_y_ping = false;
#if !defined(__chess__)
    __attribute__((section(".data")))
#endif
    static bool is_w_ping = false;

    alignas(aie::vector_decl_align) static float y_acc[256];
    alignas(aie::vector_decl_align) static float y_acc_k4[3][256];
    alignas(aie::vector_decl_align) static bf16 scb[256];

    for (int r = 0; r < rounds; r++) {
        for (int i = 0; i < 256; i += 64) aie::store_v(y_acc + i, aie::zeros<float, 64>());
        for (int k = 0; k < k_blks; k++) {
            _lock_acquire(w_cons_lock);
            is_w_ping = !is_w_ping;
            uint8_t* w = is_w_ping ? w_ping : w_pong;
            uint8_t* qs = w + W_QS;
            const bf16* S = (const bf16*)(w + W_S);
            const bf16* M = (const bf16*)(w + W_M);
            const uint8_t* xh = x_hi + 32 * 72 * k;
            const uint8_t* xl = x_lo + 32 * 72 * k;

            regroup_qs(qs);
            for (int i = 0; i < 256; i += 64) {
                aie::accum<accfloat, 64> a;
                a.from_vector(aie::to_float(aie::load_v<64>(w + W_SCALES + i), 0));
                aie::store_v(scb + i, a.template to_vector<bf16>());
            }
            const aie::vector<uint32, 32> m0 = aie::load_v<32>((const uint32*)(w + W_MINS));
            const aie::vector<uint32, 32> m1 = aie::load_v<32>((const uint32*)(w + W_MINS + 128));
            const auto [me, mo] = aie::interleave_unzip(m0, m1, 2);
            const auto [mt0, mt2] = aie::interleave_unzip(me.extract<16>(0), me.extract<16>(1), 2);
            const auto [mt1, mt3] = aie::interleave_unzip(mo.extract<16>(0), mo.extract<16>(1), 2);
            const aie::vector<uint32, 16> mrt[4] = {mt0, mt1, mt2, mt3};

            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ssh((const bfp16ebs8*)(xs_hi + 72 * k));
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ssl((const bfp16ebs8*)(xs_lo + 72 * k));
            const bfp_vec xsh = ssh.pop();
            const bfp_vec xsl = ssl.pop();

            for (int rt = 0; rt < 4; rt++) {
                aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sh((const bfp16ebs8*)xh), sl((const bfp16ebs8*)xl);
                aie::accum<accfloat, 64> acc_s = aie::zeros<accfloat, 64>();
                for (int g = 0; g < 8; g++) {
                    aie::accum<accfloat, 64> p = aie::zeros<accfloat, 64>();
#pragma clang loop unroll(full)
                    for (int kk = 0; kk < 4; kk++) {
                        const aie::vector<uint4, 64> nib = aie::load_v<64>((const uint4*)(qs + 128 * (4 * g + kk) + 32 * rt));
                        const v64bfp16ebs8 wt = int_bfp(aie::transpose(aie::unpack(nib), 8, 8), 133);
                        p = mac_8x8_8x8T(sh.pop(), wt, p);
                        p = mac_8x8_8x8T(sl.pop(), wt, p);
                    }
                    acc_s = bf16_limb::mac_f32_bf16_low<64>(acc_s, p.template to_vector<float>(), rep8(aie::load_v<8>(scb + 32 * g + 8 * rt)));
                }
                const aie::vector<uint8, 64> mg = aie::transpose(aie::vector_cast<uint8>(mrt[rt]), 8, 8);
                const aie::vector<uint8, 64> mg_hi = aie::downshift(aie::bit_and(mg, aie::broadcast<uint8, 64>((uint8)0xF0)), 4);
                const aie::vector<uint8, 64> mg_lo = aie::bit_and(mg, aie::broadcast<uint8, 64>((uint8)0x0F));
                const v64bfp16ebs8 mh = int_bfp(mg_hi, 137);
                const v64bfp16ebs8 ml = int_bfp(mg_lo, 133);
                aie::accum<accfloat, 64> acc_m = aie::zeros<accfloat, 64>();
                acc_m = mac_8x8_8x8T(xsl, ml, acc_m);
                acc_m = mac_8x8_8x8T(xsh, ml, acc_m);
                acc_m = mac_8x8_8x8T(xsl, mh, acc_m);
                acc_m = mac_8x8_8x8T(xsh, mh, acc_m);

                aie::accum<accfloat, 64> c;
                c.from_vector(aie::load_v<64>(y_acc + 64 * rt));
                c = bf16_limb::mac_f32_bf16_low<64>(c, acc_m.template to_vector<float>(), rep8(aie::load_v<8>(M + 8 * rt)));
                c = bf16_limb::mac_f32_bf16_low<64>(c, acc_s.template to_vector<float>(), rep8(aie::load_v<8>(S + 8 * rt)));
                aie::store_v(y_acc + 64 * rt, c.template to_vector<float>());
            }
            _lock_release(w_prod_lock);
        }
        if (do_relu2) {
            apply_relu2(y_acc);
        }

        if (do_accum_k4) {
            float* acc_slot = y_acc_k4[r];
            if (kc_idx == 0) {
                for (int i = 0; i < 256; i += 16) {
                    aie::store_v(acc_slot + i, aie::load_v<16>(y_acc + i));
                }
            } else {
                for (int i = 0; i < 256; i += 16) {
                    aie::vector<float, 16> prev = aie::load_v<16>(acc_slot + i);
                    aie::vector<float, 16> cur  = aie::load_v<16>(y_acc + i);
                    aie::store_v(acc_slot + i, aie::add(prev, cur));
                }
            }
            if (kc_idx + 1 == kc_total) {
                _lock_acquire(y_prod_lock);
                is_y_ping = !is_y_ping;
                bf16* y = is_y_ping ? y_ping : y_pong;
                for (int rt = 0; rt < 4; rt++) {
                    aie::accum<accfloat, 64> a;
                    a.from_vector(aie::load_v<64>(acc_slot + 64 * rt));
                    aie::store_v(y + 64 * rt, a.template to_vector<bf16>());
                }
                _lock_release(y_cons_lock);
            }
        } else {
            _lock_acquire(y_prod_lock);
            is_y_ping = !is_y_ping;
            bf16* y = is_y_ping ? y_ping : y_pong;
            for (int rt = 0; rt < 4; rt++) {
                aie::accum<accfloat, 64> a;
                a.from_vector(aie::load_v<64>(y_acc + 64 * rt));
                aie::store_v(y + 64 * rt, a.template to_vector<bf16>());
            }
            _lock_release(y_cons_lock);
        }
    }
}
}
