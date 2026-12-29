// Copyright (c) 2026 nanbeige43-flm contributors.
// Nanbeige4.3-3B geometry + tensor names (native Q4_K model.q4nx from src/converter/stream_convert_nb43.py).
#pragma once
#include <cstdint>
#include <string>

namespace nb43 {

constexpr int H          = 3072;        // hidden_size (6 * 512)
constexpr int FF         = 10752;       // intermediate_size (21 * 512)
constexpr int GU_DIM     = 2 * FF;      // 21504 (21 * 1024, interleaved [gate_512, up_512])
constexpr int VOCAB      = 166144;      // 1298 * 128
constexpr int VOCAB_PAD  = 166912;      // 163 * 1024 (rounded up to 1024 for M=1/M=8 rounds)
constexpr int N_LAYERS   = 22;          // physical layers
constexpr int N_LOOPS    = 2;           // looped transformer passes
constexpr int N_KV_LAYERS = N_LAYERS * N_LOOPS;  // 44 distinct KV caches
constexpr int N_HEAD     = 48;          // attention Q heads
constexpr int N_HEAD_KV  = 8;           // attention KV heads (GQA 6:1)
constexpr int GQA_REP    = N_HEAD / N_HEAD_KV;   // 6
constexpr int HEAD_DIM   = 128;
constexpr int QDIM       = N_HEAD * HEAD_DIM;     // 6144
constexpr int KDIM       = N_HEAD_KV * HEAD_DIM;  // 1024
constexpr int VDIM       = N_HEAD_KV * HEAD_DIM;  // 1024
constexpr int QKV_DIM    = QDIM + KDIM + VDIM;    // 8192 (8 * 1024)
constexpr int DOWN_CHUNKS = 4;          // 3072 + 3072 + 3072 + 1536 = 10752
constexpr int DOWN_K_BLKS[DOWN_CHUNKS] = {12, 12, 12, 6}; // exact K-blocks of 256
constexpr int DOWN_K_BLKS_PAD = 12;     // Stage-1 padded K-blocks for dory2_mvm_q4k
constexpr float RMS_EPS  = 1e-5f;
constexpr float ROPE_THETA = 120000000.0f;
constexpr int BOS_ID     = 166100;
constexpr int EOS_ID     = 166101;
constexpr int EOT_ID     = 166102;
constexpr int PAD_ID     = 0;

constexpr uint32_t Q4K_BLOCK_BYTES = 4736u;
constexpr uint32_t Q4K_BLOCK_BF16  = 2368u;
constexpr uint32_t Q4K_HDR_BYTES   = 64u;
constexpr uint32_t Q4K_HDR_BF16    = 32u;
constexpr uint32_t Q4K_DIN         = 3072u;
constexpr uint32_t Q4K_K_BLOCKS    = 12u;
constexpr uint32_t Q4K_M1_X_BF16   = Q4K_HDR_BF16 + Q4K_DIN;  // 3104

constexpr int32_t FLAG_RELU2    = 1;
constexpr int32_t FLAG_ACCUM_K4 = 2;
constexpr int32_t FLAG_SWIGLU   = 4;

// Exact byte size of one chunk [rows, k_blocks*256]
inline size_t q4k_chunk_bytes(int rows, int k_blocks) {
    return (size_t)(rows / 64) * (size_t)k_blocks * 2u * Q4K_BLOCK_BYTES;
}

// Byte size of disk down_proj (exact 42 K-blocks = 12+12+12+6)
inline size_t down_proj_disk_bytes() {
    return q4k_chunk_bytes(H, 12) * 3u + q4k_chunk_bytes(H, 6);
}

// Byte size of Stage-1 padded down_proj (48 K-blocks = 4 * 12)
inline size_t down_proj_padded_bytes() {
    return q4k_chunk_bytes(H, 12) * 4u;
}

inline std::string L(int i, const char* suffix) {
    return "model.layers." + std::to_string(i) + "." + suffix;
}

}  // namespace nb43
