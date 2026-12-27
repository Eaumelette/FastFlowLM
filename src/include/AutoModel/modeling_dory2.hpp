// Copyright (c) 2026 dory2-flm contributors.
// AutoModel frontend for Dory 2.0 4B (NVIDIA-Nemotron-Labs, looped hybrid GDP + NoPE attention).
#pragma once
#include "AutoModel/automodel.hpp"

namespace dory2_batch {
struct job;
class batcher;
}

class Dory2 : public AutoModel {
public:
    Dory2(flm_rt::device* npu_device_inst);

    void load_model(std::string model_path, json model_inf, int default_context_length = -1, bool enable_preemption = false, const std::string& backend = "") override;
    bool insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os = std::cout) override;
    std::string apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools = nlohmann::ordered_json::object(), bool continue_final_message = false) override;

    bool thinking_enabled() const override { return true; }
    bool supports_continue_final_message() const override { return true; }

    /// \brief Prepare a chat prompt for dory2_batch::batcher (called under batcher::lock_host()).
    bool batch_prepare(chat_meta_info_t& meta_info, lm_uniform_input_t& input, dory2_batch::job& out);

private:
    friend class dory2_batch::batcher;
};
