// Standalone FlashDecoding model spec for Nanbeige4.3-3B (8 KV heads, 48 Q heads, DH=128)
#ifndef __MODEL_SPEC__
#define __MODEL_SPEC__

#include "typedef.hpp"

#define ATTN_IMPL_2x4x1 0
#define ATTN_IMPL_1x4x1 1
#define ATTN_IMPL_1x8x1 2

constexpr int MODEL_DIM         = 3072;
constexpr int NUM_ATTN_HEADS    = 48;
constexpr int NUM_KV_HEADS      = 8;
constexpr int DH                = 128;
constexpr float ATTN_SCALE      = 0.08838834764831843f; // 1 / sqrt(128)

#define ATTN_IMPL ATTN_IMPL_1x8x1

constexpr int Q_HEADS_PER_GROUP = NUM_ATTN_HEADS / NUM_KV_HEADS; // 6
constexpr int DQ = NUM_ATTN_HEADS * DH;
constexpr int DK = NUM_KV_HEADS * DH;
constexpr int DV = DK;

constexpr int NUM_MHA_CU      = 8;
constexpr int KV_HEADS_PER_CU = NUM_KV_HEADS / NUM_MHA_CU;   // 1
constexpr int Q_HEADS_PER_CU  = NUM_ATTN_HEADS / NUM_MHA_CU; // 6

constexpr int GQA_R = 8;
constexpr int GQA_S = 8;
constexpr int GQA_T = 8;
constexpr int GQA_SEGMENT_SIZE = 8;
constexpr int ATTN_GROUPS_PADDING = ((Q_HEADS_PER_GROUP + GQA_SEGMENT_SIZE - 1) / GQA_SEGMENT_SIZE) * GQA_SEGMENT_SIZE - Q_HEADS_PER_GROUP; // 2
constexpr int Q_HEADS_PER_GROUP_PADDED = Q_HEADS_PER_GROUP + ATTN_GROUPS_PADDING; // 8
constexpr int Q_HEADS_PADDED_PER_CU = KV_HEADS_PER_CU * Q_HEADS_PER_GROUP_PADDED; // 8

// Minimal stub so aie_array_layout.h compiles cleanly
constexpr int Q4NX_ROW_BLOCK_SIZE = 32;
constexpr int Q4NX_COL_BLOCK_SIZE = 256;
constexpr int Q4NX_GROUP_SIZE     = 32;
constexpr int PARALLEL_ROWS       = 32;
constexpr int INTERMEDIATE_SIZE   = 10752;
#define QUANT_TYPE __Q4_K__
#define __Q4_K__ 2

#endif // __MODEL_SPEC__
