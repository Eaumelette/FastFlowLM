// Copyright (c) 2026 nanbeige43-flm contributors.
// AutoModel frontend for Nanbeige4.3-3B (Looped Transformer 22x2, GQA 48/8 DH=128, SwiGLU).
#pragma once
#include "AutoModel/automodel.hpp"

namespace nb43_batch {
struct job;
class batcher;
}

class Nanbeige43 : public AutoModel {
public:
    Nanbeige43(flm_rt::device* npu_device_inst);

    void load_model(std::string model_path, json model_inf, int default_context_length = -1, bool enable_preemption = false, const std::string& backend = "") override;
    bool insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os = std::cout) override;
    std::string apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools = nlohmann::ordered_json::object(), bool continue_final_message = false) override;

    bool thinking_enabled() const override { return enable_think; }
    bool tools_enabled() const override { return enable_tool; }
    bool supports_continue_final_message() const override { return true; }
    bool configure_parameter(std::string parameter_name, const std::any& value) override;

    bool batch_prepare(chat_meta_info_t& meta_info, lm_uniform_input_t& input, nb43_batch::job& out);

private:
    friend class nb43_batch::batcher;
    bool enable_think = true;
    bool enable_tool = true;
    bool think_nl_held = false;
};
