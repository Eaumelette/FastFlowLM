// Copyright (c) 2026 dory2-flm contributors.
// Dory 2.0 4B (NVIDIA-Nemotron-Labs): looped hybrid GDP + NoPE attention engine.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>
#include "lm_config.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "causal_lm.hpp"
#include "flm_state_api.h"
#include "flm_batch_api.h"

extern "C" {
const flm_state_api* dory2_npu_state_api(void* engine);
const flm_batch_api* dory2_npu_batch_api(void* engine);
}

/// \brief Dory 2.0 engine (host reference first; NPU stages added incrementally).
/// Layout and math: docs/SPEC_Q4NX_DORY2.md and docs/ENGINE_PLAN.md in dory2-flm.
class dory2_npu : public causal_lm {
public:
    dory2_npu(LM_Config config, npu_xclbin_manager* npu_instance, int MAX_L = 4096);
    ~dory2_npu();

    buffer<bf16> forward(int ids) override;
    buffer<bf16> prefill(std::vector<int>& ids, void* payload = nullptr) override;
    void set_context_length(int L) override;
    void load_weights(Q4NX& q4nx) override;
    void clear_context() override;
    buffer<bf16> get_k_cache(int layer_idx, int idx) override;
    buffer<bf16> get_v_cache(int layer_idx, int idx) override;
    void update_max_length(uint32_t MAX_L) override;
    int get_current_context_length() override;
    int checkpoint() override;
    int restore() override;

    bool supports_speculation() const override;
    std::vector<int> speculate(int last_token, int max_draft) override;

    // Non-virtual helpers (do not alter causal_lm vtable ABI)
    void set_speculation_chooser(std::function<int(int row_idx, const float* row, int vocab)> chooser);
    void set_eos_tokens(const std::vector<int>& eos_ids);
    std::string speculation_stats() const;

private:
    friend const flm_state_api* ::dory2_npu_state_api(void* engine);
    friend const flm_batch_api* ::dory2_npu_batch_api(void* engine);
    struct Impl;
    Impl* _impl;
};
