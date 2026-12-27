// Copyright (c) 2026 dory2-flm contributors.
// Dory 2.0 4B geometry + tensor names (Q4NX package from flm-dev-kit/FLM_Q4NX_Converter/configs/dory2.json).
#pragma once
#include <cstdint>
#include <string>

namespace dory2 {

// ---- geometry (config.json / GGUF dory2.*) ----
constexpr int H = 3072;          // hidden
constexpr int VOCAB = 131072;
constexpr int N_IN = 14;         // input layers 0..13
constexpr int N_REC = 24;        // shared recurrent layers 14..37
constexpr int N_OUT = 14;        // output layers 38..51
constexpr int N_LAYERS = 52;
constexpr int MAX_LOOPS = 4;     // per-request K in 1..4
constexpr int N_COND = 256;      // loop conditioning width
constexpr int ADAPTER_RANK = 256;
constexpr int N_HEAD = 24;       // full attention (NoPE, GQA 24/8)
constexpr int N_HEAD_KV = 8;
constexpr int HEAD_DIM = 128;
constexpr int FF = 12288;        // relu2 MLP
constexpr int HV = 96;           // GDP value heads
constexpr int SV = 32;           // GDP value head dim
constexpr int HK = 8;            // GDP key heads
constexpr int SK = 64;           // GDP state (key) dim
constexpr int M_HH = 3;          // Householder steps per token
constexpr int KD = HK * SK;      // 512
constexpr int VD = HV * SV;      // 3072
constexpr int CONV_K = 4;
constexpr int CD = M_HH * VD + (M_HH + 1) * KD;  // 11264
constexpr float EPS = 1e-5f;
constexpr float L2_EPS = 1e-6f;

// layer LAYER_PATTERN 0..51: M=GDP linear_attention, -=MLP relu2, *=full attention
// "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-"
inline constexpr char LAYER_PATTERN[N_LAYERS + 1] =
    "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-";

// Q4NX tensor-name helpers (see docs/SPEC_Q4NX_DORY2.md)
inline std::string L(int i, const char* suffix) {
    return "model.layers." + std::to_string(i) + "." + suffix;
}

}  // namespace dory2

