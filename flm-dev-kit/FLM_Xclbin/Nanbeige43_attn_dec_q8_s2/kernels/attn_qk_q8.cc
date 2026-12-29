// Standalone AIE2P FlashDecoding Q8_0 QK kernel (M=1..8, GQA 6:1 padded to 8, DH=128)
// Input K block (2176 B): [q8: 16*128 int8 (2048 B)][sc: 16*4 bf16 (128 B)]
// Input Q (16384 B): [m=0..7][d_blk=0..15][h=0..7][d_in=0..7] bf16
// Output S shared (1920 B): [scores: 8*6*16 bf16 (1536 B)][corr: 8*8 f32 (256 B)][pad (128 B)]
// RTP[0] = kv_len, RTP[1] = start_pos (pass kv_len for non-causal), RTP[2] = M (1..8)

#include "lut_based_ops.h"
#include "aie_kernel_utils.h"
#include "aie_array_layout.h"

constexpr int M_MAX = 8;
constexpr int LC_Q8 = 16;
constexpr int K_BLK_BYTES = 2176; // 16*128 int8 + 16*4 bf16

constexpr int q_prod_lock = 0;
constexpr int q_cons_lock = 1;
constexpr int k_prod_lock = 2;
constexpr int k_cons_lock = 3;
constexpr int s_prod_lock = 4;
constexpr int s_cons_lock = 5;
constexpr int l_cons_lock = 7;

static inline void dequant_k_blk_to_bf16(const uint8_t* __restrict kb, bf16* __restrict out) {
    const int8_t* __restrict q8 = reinterpret_cast<const int8_t*>(kb);
    const bf16* __restrict sc = reinterpret_cast<const bf16*>(kb + 2048);
    // Output packed as [d_blk=0..15][u_half=0..1][u_in=0..7][d_in=0..7] -> then pre-transposed once for direct aie::mmul<8,8,8> B!
    for (int u = 0; u < LC_Q8; ++u) {
        const int u_half = u >> 3;
        const int u_in = u & 7;
        const int8_t* qu = q8 + u * DH;
        const bf16* su = sc + u * 4;
        const int off_u = u_half * 64 + u_in * 8;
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
            const int base = (g * 4) * 128 + off_u;
            aie::store_v(out + base +   0, lo.template extract<8>(0));
            aie::store_v(out + base + 128, lo.template extract<8>(1));
            aie::store_v(out + base + 256, hi.template extract<8>(0));
            aie::store_v(out + base + 384, hi.template extract<8>(1));
        }
    }
    for (int k = 0; k < 32; ++k) {
        aie::store_v(out + k * 64, aie::transpose(aie::load_v<64>(out + k * 64), 8, 8));
    }
}

static inline aie::vector<bf16, 16> update_row_p(bf16* m, bf16* corr_out, aie::vector<bf16, 16>& out, aie::mask<16>& mask) {
    aie::vector<bf16, 16> masked_vm = aie::select((bf16)(-0x1.FEp127f), out, mask);
    bf16 vm = aie::reduce_max(masked_vm);
    bf16 vmax = aie::max(vm, (bf16)*m);
    aie::vector<bf16, 16> Vecsub = aie::sub(out, vmax);

    aie::vector<bf16, 16> min_value = aie::broadcast<bf16, 16>(-87.0f);
    aie::vector<bf16, 16> max_value = aie::broadcast<bf16, 16>(88.0f);

    aie::vector<bf16, 16> Vec = aie::clamp(Vecsub, min_value, max_value);
    aie::accum<accfloat, 16> Outvec = getExpBf16(Vec);
    Vec = Outvec.template to_vector<bf16>(0);
    Vec = aie::select((bf16)0, Vec, mask);

    *corr_out = aie::sub((bf16)*m, vmax);
    *m = vmax;
    return Vec;
}

extern "C" {

void attn_qk_q8(
    bf16* __restrict q_buf,
    uint8_t* __restrict k_ping,
    uint8_t* __restrict k_pong,
    bf16* __restrict s_ping,
    bf16* __restrict s_pong,
    int* rtp
) {
    AIE_PERSIST_ZERO static bool is_k_ping = false;
    AIE_PERSIST_ZERO static bool is_s_ping = false;
    alignas(aie::vector_decl_align) static bf16 m_state[M_MAX][8];
    alignas(aie::vector_decl_align) static float c_state[M_MAX][8];
    alignas(aie::vector_decl_align) static bf16 k_tiles[16 * 2 * 64]; // 4096 B

    aie::vector<bf16, 16> neg_inf = aie::broadcast<bf16, 16>(-0x1.FEp127f);
    aie::vector<bf16, 8> neg_inf8 = aie::broadcast<bf16, 8>(-0x1.FEp127f);
    aie::vector<int, 16> idx;
    for (int i = 0; i < 16; ++i) idx[i] = i + 1;

    // Receive 8 Q-prefix blocks FIRST (8 * 2176 B = 17,408 B; first 16,384 B = Q!) on k_buf0/1.
    // This naturally synchronizes with host DMA after RTP writes (no acquire on l_cons_lock!).
    bf16* q_dst = q_buf;
    for (int qb = 0; qb < 8; ++qb) {
        _lock_acquire(k_cons_lock);
        is_k_ping = !is_k_ping;
        uint8_t* k_raw = is_k_ping ? k_ping : k_pong;
        if (qb < 7) {
            const bf16* src = reinterpret_cast<const bf16*>(k_raw);
            for (int w = 0; w < 1088; w += 32) {
                aie::store_v(q_dst + w, aie::load_v<32>(src + w));
            }
            q_dst += 1088;
        } else {
            // Last block only needs remaining 8192 - 7*1088 = 576 bf16 (1152 B)!
            const bf16* src = reinterpret_cast<const bf16*>(k_raw);
            for (int w = 0; w < 576; w += 32) {
                aie::store_v(q_dst + w, aie::load_v<32>(src + w));
            }
        }
        _lock_release(k_prod_lock);
    }

    const int kv_len = rtp[0];
    const int start_pos = rtp[1];
    int M = rtp[2];
    if (M < 1) M = 1;
    if (M > M_MAX) M = M_MAX;
    for (int t = 0; t < M; ++t) {
        aie::store_v(m_state[t], neg_inf8);
        for (int h = 0; h < 8; ++h) c_state[t][h] = 0.0f;
    }
    _lock_release(l_cons_lock);

    using MMUL = aie::mmul<8, 8, 8, bf16, bf16, accfloat>;
    int blk_pos = 0;
    AIE_LOCK_LOOP_CTR rem = kv_len;
    do {
        _lock_acquire(k_cons_lock);
        _lock_acquire(s_prod_lock);
        is_k_ping = !is_k_ping;
        is_s_ping = !is_s_ping;
        uint8_t* k_raw = is_k_ping ? k_ping : k_pong;
        bf16* s_out = is_s_ping ? s_ping : s_pong;
        float* c_out = reinterpret_cast<float*>(s_out + M_MAX * 6 * 16);

        dequant_k_blk_to_bf16(k_raw, k_tiles);

        for (int t = 0; t < M; ++t) {
            const int max_in_blk = start_pos + t + 1 - blk_pos;
            int valid_k = max_in_blk;
            if (valid_k > rem) valid_k = rem;
            if (valid_k > 16) valid_k = 16;
            if (valid_k < 0) valid_k = 0;
            aie::mask<16> mask = aie::le(idx, valid_k);

            const bf16* __restrict pQ = q_buf + t * 1024;
            const bf16* __restrict pK0 = k_tiles;
            const bf16* __restrict pK1 = k_tiles + 64;

            MMUL C00(aie::zeros<bf16, 64>());
            MMUL C01(aie::zeros<bf16, 64>());
            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_RANGE(16, 16)
            for (unsigned db = 0; db < 16; ++db) {
                aie::vector<bf16, 64> A0 = aie::load_v<64>(pQ);
                pQ += 64;
                aie::vector<bf16, 64> B0 = aie::load_v<64>(pK0);
                aie::vector<bf16, 64> B1 = aie::load_v<64>(pK1);
                pK0 += 128;
                pK1 += 128;
                C00.mac(A0, B0);
                C01.mac(A0, B1);
            }
            auto mout0 = aie::interleave_zip(C00.template to_vector<bf16>(), C01.template to_vector<bf16>(), 8);
            aie::vector<bf16, 64> mout2 = aie::mul(mout0.first, (bf16)ATTN_SCALE).template to_vector<bf16>(0);
            aie::vector<bf16, 64> mout3 = aie::mul(mout0.second, (bf16)ATTN_SCALE).template to_vector<bf16>(0);

            aie::vector<bf16, 16> r0 = mout2.extract<16>(0);
            aie::vector<bf16, 16> r1 = mout2.extract<16>(1);
            aie::vector<bf16, 16> r2 = mout2.extract<16>(2);
            aie::vector<bf16, 16> r3 = mout2.extract<16>(3);
            aie::vector<bf16, 16> r4 = mout3.extract<16>(0);
            aie::vector<bf16, 16> r5 = mout3.extract<16>(1);

            bf16* st_ptr = s_out + t * 6 * 16;
            if (valid_k == 0) {
                aie::vector<bf16, 16> z16 = aie::zeros<bf16, 16>();
                aie::store_v(st_ptr +  0, z16);
                aie::store_v(st_ptr + 16, z16);
                aie::store_v(st_ptr + 32, z16);
                aie::store_v(st_ptr + 48, z16);
                aie::store_v(st_ptr + 64, z16);
                aie::store_v(st_ptr + 80, z16);
                aie::store_v(c_out + t * 8, aie::broadcast<float, 8>(1.0f));
            } else {
                alignas(aie::vector_decl_align) bf16 cd_buf[16];
                bf16 m_old0 = m_state[t][0], m_old1 = m_state[t][1], m_old2 = m_state[t][2];
                bf16 m_old3 = m_state[t][3], m_old4 = m_state[t][4], m_old5 = m_state[t][5];
                aie::store_v(st_ptr +  0, update_row_p(m_state[t] + 0, cd_buf + 0, r0, mask));
                aie::store_v(st_ptr + 16, update_row_p(m_state[t] + 1, cd_buf + 1, r1, mask));
                aie::store_v(st_ptr + 32, update_row_p(m_state[t] + 2, cd_buf + 2, r2, mask));
                aie::store_v(st_ptr + 48, update_row_p(m_state[t] + 3, cd_buf + 3, r3, mask));
                aie::store_v(st_ptr + 64, update_row_p(m_state[t] + 4, cd_buf + 4, r4, mask));
                aie::store_v(st_ptr + 80, update_row_p(m_state[t] + 5, cd_buf + 5, r5, mask));
                // Fast-path corr == 1.0: skips getExpBf16(cvec) on >99% of blocks at long context!
                bool any_chg = (m_state[t][0] != m_old0) || (m_state[t][1] != m_old1) || (m_state[t][2] != m_old2) ||
                               (m_state[t][3] != m_old3) || (m_state[t][4] != m_old4) || (m_state[t][5] != m_old5);
                if (!any_chg) {
                    aie::store_v(c_out + t * 8, aie::broadcast<float, 8>(1.0f));
                } else {
                    aie::vector<bf16, 16> cvec = aie::clamp(aie::load_v<16>(cd_buf),
                        aie::broadcast<bf16, 16>(-87.0f), aie::broadcast<bf16, 16>(88.0f));
                    aie::accum<accfloat, 16> cacc = getExpBf16(cvec);
                    aie::vector<float, 16> cflt = cacc.template to_vector<float>();
                    aie::store_v(c_out + t * 8, cflt.template extract<8>(0));
                }
            }
            // Publish running m_state[t][0..7] into the existing 128B tail of s_shared (for Split-KV merge!)
            bf16* m_out = s_out + M_MAX * 6 * 16 + M_MAX * 16;
            aie::store_v(m_out + t * 8, aie::load_v<8>(m_state[t]));
        }

        _lock_release(k_prod_lock);
        _lock_release(s_cons_lock);
        blk_pos += 16;
        rem -= 16;
    } while (rem > 0);
}

} // extern "C"
