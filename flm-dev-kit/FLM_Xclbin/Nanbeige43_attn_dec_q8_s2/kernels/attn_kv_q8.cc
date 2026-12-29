// Standalone AIE2P FlashDecoding Q8_0 KV kernel (M=1..8, GQA 6:1, DH=128)
// Input V block (2176 B): [q8: 16*128 int8 (2048 B)][sc: 16*4 bf16 (128 B)]
// Input S shared (1920 B): [scores: 8*6*16 bf16 (1536 B)][corr: 8*8 f32 (256 B)][pad (128 B)]
// Output O streamed per token t=0..M-1: [h=0..5][d=0..127] bf16 (1536 B per token)

#include <aie_api/aie.hpp>
#include "aie_kernel_utils.h"
#include "aie_array_layout.h"

constexpr int M_MAX = 8;
constexpr int LC_Q8 = 16;

constexpr int o_prod_lock = 0;
constexpr int o_cons_lock = 1;
constexpr int v_prod_lock = 2;
constexpr int v_cons_lock = 3;
constexpr int s_prod_lock = 4;
constexpr int s_cons_lock = 5;
constexpr int l_cons_lock = 7;

static inline void dequant_v_half_to_bf16(const uint8_t* __restrict vb, int u_half, bf16* __restrict out) {
    const int8_t* __restrict q8 = reinterpret_cast<const int8_t*>(vb);
    const bf16* __restrict sc = reinterpret_cast<const bf16*>(vb + 2048);
    // Output packed for one 8-token half: [d_blk=0..15][u_in=0..7][d_in=0..7] (2048 B!)
    for (int u_in = 0; u_in < 8; ++u_in) {
        const int u = u_half * 8 + u_in;
        const int8_t* qu = q8 + u * DH;
        const bf16* su = sc + u * 4;
        const int off_u = u_in * 8;
        AIE_LOOP_UNROLL_FULL
        for (int g = 0; g < 4; ++g) {
            aie::vector<int8, 32> q_raw = aie::load_v<32>(qu + g * 32);
            aie::accum<accfloat, 32> q_acc;
            q_acc.from_vector(aie::to_float(q_raw, 0));
            aie::vector<bf16, 32> q_bf16 = q_acc.template to_vector<bf16>();
            aie::vector<bf16, 32> d_bf16 = aie::mul(q_bf16, su[g]).template to_vector<bf16>();
            // Explicitly unroll 4x8-bf16 stores (avoids Peano 22 -O1 runtime extract jump-table miscompile!)
            aie::vector<bf16, 16> lo = d_bf16.template extract<16>(0);
            aie::vector<bf16, 16> hi = d_bf16.template extract<16>(1);
            const int base = (g * 4) * 64 + off_u;
            aie::store_v(out + base +   0, lo.template extract<8>(0));
            aie::store_v(out + base +  64, lo.template extract<8>(1));
            aie::store_v(out + base + 128, hi.template extract<8>(0));
            aie::store_v(out + base + 192, hi.template extract<8>(1));
        }
    }
}

using MMUL_KV = aie::mmul<8, 8, 8, bf16, bf16, accfloat>;

__attribute__((noinline))
static void kv_accum_no_rescale(float* __restrict pY, const bf16* __restrict pV0, const bf16* __restrict pV1,
                                aie::vector<bf16, 64> S0, aie::vector<bf16, 64> S1) {
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(8, 8)
    for (unsigned db = 0; db < 16; db += 2) {
        aie::accum<accfloat, 64> a0, a1;
        a0.from_vector(aie::load_v<64>(pY + 0));
        a1.from_vector(aie::load_v<64>(pY + 64));
        MMUL_KV Y0(a0);
        MMUL_KV Y1(a1);
        Y0.mac(S0, aie::load_v<64>(pV0 +  0));
        Y1.mac(S0, aie::load_v<64>(pV0 + 64));
        Y0.mac(S1, aie::load_v<64>(pV1 +  0));
        Y1.mac(S1, aie::load_v<64>(pV1 + 64));
        aie::store_v(pY +  0, Y0.template to_vector<float>());
        aie::store_v(pY + 64, Y1.template to_vector<float>());
        pY  += 128;
        pV0 += 128;
        pV1 += 128;
    }
}

__attribute__((noinline))
static void kv_accum_rescale(float* __restrict pY, const bf16* __restrict pV0, const bf16* __restrict pV1,
                             aie::vector<bf16, 64> S0, aie::vector<bf16, 64> S1,
                             aie::vector<float, 64> CORRECT) {
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(8, 8)
    for (unsigned db = 0; db < 16; db += 2) {
        aie::vector<float, 64> y0 = aie::load_v<64>(pY + 0);
        aie::vector<float, 64> y1 = aie::load_v<64>(pY + 64);

        MMUL_KV Y0(aie::mul(CORRECT, y0));
        MMUL_KV Y1(aie::mul(CORRECT, y1));

        Y0.mac(S0, aie::load_v<64>(pV0 +  0));
        Y1.mac(S0, aie::load_v<64>(pV0 + 64));

        Y0.mac(S1, aie::load_v<64>(pV1 +  0));
        Y1.mac(S1, aie::load_v<64>(pV1 + 64));

        aie::store_v(pY +  0, Y0.template to_vector<float>());
        aie::store_v(pY + 64, Y1.template to_vector<float>());

        pY  += 128;
        pV0 += 128;
        pV1 += 128;
    }
}

extern "C" {

void attn_kv_q8(
    bf16* __restrict s_ping,
    bf16* __restrict s_pong,
    uint8_t* __restrict v_ping,
    uint8_t* __restrict v_pong,
    bf16* __restrict o_buf,
    float* __restrict y0_buf,
    float* __restrict y1_buf,
    float* __restrict y2_buf,
    float* __restrict y3_buf,
    int* rtp
) {
    // 4 x 8 KB FP32 buffers, layout [t_in=0..1][db=0..15][h=0..7][d_in=0..7] ->
    // 1 single load_v<64> + optional rescale + 2 mmul MACs + 1 store_v<64> per db! Zero stack spill!
    alignas(aie::vector_decl_align) static float l_state[M_MAX][8];
    alignas(aie::vector_decl_align) static bf16  m_last[M_MAX][8];
    alignas(aie::vector_decl_align) static bf16 v0_tiles[16 * 64]; // 2048 B
    alignas(aie::vector_decl_align) static bf16 v1_tiles[16 * 64]; // 2048 B

    AIE_PERSIST_ZERO static bool is_svc_ping = false;

    float* y_ptrs[M_MAX] = {
        y0_buf,        y0_buf + 1024,
        y1_buf,        y1_buf + 1024,
        y2_buf,        y2_buf + 1024,
        y3_buf,        y3_buf + 1024
    };

    _down_lock_acquire(l_cons_lock);
    const int kv_len = rtp[0];
    int M = rtp[2];
    if (M < 1) M = 1;
    if (M > M_MAX) M = M_MAX;

    for (int t = 0; t < M; ++t) {
        zero_vectorized<float, 1024>(y_ptrs[t]);
        for (int h = 0; h < 8; ++h) l_state[t][h] = 0.0f;
    }

    using MMUL = aie::mmul<8, 8, 8, bf16, bf16, accfloat>;
    AIE_LOCK_LOOP_CTR rem = kv_len;
    do {
        _down_lock_acquire(s_cons_lock);
        _lock_acquire(v_cons_lock);
        is_svc_ping = !is_svc_ping;
        bf16* s_in = is_svc_ping ? s_ping : s_pong;
        uint8_t* v_raw = is_svc_ping ? v_ping : v_pong;
        const float* c_in = reinterpret_cast<const float*>(s_in + M_MAX * 6 * 16);
        const bf16* m_in = s_in + M_MAX * 6 * 16 + M_MAX * 16;

        // Dequantize both 8-token V halves ONCE across all M tokens!
        dequant_v_half_to_bf16(v_raw, 0, v0_tiles);
        dequant_v_half_to_bf16(v_raw, 1, v1_tiles);

        for (int t = 0; t < M; ++t) {
            const bf16* st_ptr = s_in + t * 6 * 16;
            const float* ct = c_in + t * 8;
            float* __restrict pY = y_ptrs[t];
            if (rem <= 16) aie::store_v(m_last[t], aie::load_v<8>(m_in + t * 8));

            aie::vector<bf16, 16> sv0 = aie::load_v<16>(st_ptr +  0);
            aie::vector<bf16, 16> sv1 = aie::load_v<16>(st_ptr + 16);
            aie::vector<bf16, 16> sv2 = aie::load_v<16>(st_ptr + 32);
            aie::vector<bf16, 16> sv3 = aie::load_v<16>(st_ptr + 48);
            aie::vector<bf16, 16> sv4 = aie::load_v<16>(st_ptr + 64);
            aie::vector<bf16, 16> sv5 = aie::load_v<16>(st_ptr + 80);
            aie::vector<bf16, 8> z8 = aie::zeros<bf16, 8>();

            aie::vector<bf16, 64> S0 = aie::concat(
                sv0.extract<8>(0), sv1.extract<8>(0), sv2.extract<8>(0), sv3.extract<8>(0),
                sv4.extract<8>(0), sv5.extract<8>(0), z8, z8);
            aie::vector<bf16, 64> S1 = aie::concat(
                sv0.extract<8>(1), sv1.extract<8>(1), sv2.extract<8>(1), sv3.extract<8>(1),
                sv4.extract<8>(1), sv5.extract<8>(1), z8, z8);

            const bool all_one = (ct[0] == 1.0f && ct[1] == 1.0f && ct[2] == 1.0f &&
                                  ct[3] == 1.0f && ct[4] == 1.0f && ct[5] == 1.0f);
            if (all_one) {
                l_state[t][0] += (float)aie::reduce_add(sv0);
                l_state[t][1] += (float)aie::reduce_add(sv1);
                l_state[t][2] += (float)aie::reduce_add(sv2);
                l_state[t][3] += (float)aie::reduce_add(sv3);
                l_state[t][4] += (float)aie::reduce_add(sv4);
                l_state[t][5] += (float)aie::reduce_add(sv5);
                kv_accum_no_rescale(pY, v0_tiles, v1_tiles, S0, S1);
            } else {
                l_state[t][0] = l_state[t][0] * ct[0] + (float)aie::reduce_add(sv0);
                l_state[t][1] = l_state[t][1] * ct[1] + (float)aie::reduce_add(sv1);
                l_state[t][2] = l_state[t][2] * ct[2] + (float)aie::reduce_add(sv2);
                l_state[t][3] = l_state[t][3] * ct[3] + (float)aie::reduce_add(sv3);
                l_state[t][4] = l_state[t][4] * ct[4] + (float)aie::reduce_add(sv4);
                l_state[t][5] = l_state[t][5] * ct[5] + (float)aie::reduce_add(sv5);

                aie::vector<float, 64> CORRECT = aie::concat(
                    aie::broadcast<float, 8>(ct[0]), aie::broadcast<float, 8>(ct[1]),
                    aie::broadcast<float, 8>(ct[2]), aie::broadcast<float, 8>(ct[3]),
                    aie::broadcast<float, 8>(ct[4]), aie::broadcast<float, 8>(ct[5]),
                    aie::zeros<float, 8>(), aie::zeros<float, 8>());
                kv_accum_rescale(pY, v0_tiles, v1_tiles, S0, S1, CORRECT);
            }
        }

        _down_lock_release(s_prod_lock);
        _lock_release(v_prod_lock);
        rem -= 16;
    } while (rem > 0);

    // Stream normalized outputs one token at a time [h=0..5][d=0..127] bf16
    for (int t = 0; t < M; ++t) {
        _lock_acquire(o_prod_lock);
        const float* yt = y_ptrs[t];
        float inv_l[6];
        for (int h = 0; h < 6; ++h) inv_l[h] = (l_state[t][h] > 0.0f) ? (1.0f / l_state[t][h]) : 0.0f;
        for (int db = 0; db < 16; ++db) {
            const float* yb = yt + db * 64;
            aie::store_v(o_buf + 0 * DH + db * 8, aie::mul(aie::load_v<8>(yb +  0), inv_l[0]).template to_vector<bf16>());
            aie::store_v(o_buf + 1 * DH + db * 8, aie::mul(aie::load_v<8>(yb +  8), inv_l[1]).template to_vector<bf16>());
            aie::store_v(o_buf + 2 * DH + db * 8, aie::mul(aie::load_v<8>(yb + 16), inv_l[2]).template to_vector<bf16>());
            aie::store_v(o_buf + 3 * DH + db * 8, aie::mul(aie::load_v<8>(yb + 24), inv_l[3]).template to_vector<bf16>());
            aie::store_v(o_buf + 4 * DH + db * 8, aie::mul(aie::load_v<8>(yb + 32), inv_l[4]).template to_vector<bf16>());
            aie::store_v(o_buf + 5 * DH + db * 8, aie::mul(aie::load_v<8>(yb + 40), inv_l[5]).template to_vector<bf16>());
        }
        // Append (m[8] bf16, pad[8] bf16, l[8] f32) = 64 B tail for exact Split-KV online-softmax merge!
        aie::store_v(o_buf + 6 * DH, aie::load_v<8>(m_last[t]));
        aie::store_v(o_buf + 6 * DH + 8, aie::zeros<bf16, 8>());
        aie::store_v(reinterpret_cast<float*>(o_buf + 6 * DH + 16), aie::load_v<8>(l_state[t]));
        _lock_release(o_cons_lock);
    }
}

} // extern "C"
