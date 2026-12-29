// Copyright (c) 2026 nanbeige43-flm contributors.
// AutoModel wrapper + smart continuous batcher for Nanbeige4.3-3B (nanbeige43_npu).
#include "AutoModel/modeling_nanbeige43.hpp"
#include "AutoModel/nb43_batch.hpp"
#include "models/nanbeige43/flm/aie2p/nanbeige43_npu.hpp"
#include "utils/utils.hpp"
#include "metrices.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

/************           Nanbeige4.3-3B family          **************/
Nanbeige43::Nanbeige43(flm_rt::device* npu_device_inst) : AutoModel(npu_device_inst, "Nanbeige4.3-3B") {}

void Nanbeige43::load_model(std::string model_path, json model_info, int default_context_length, bool enable_preemption, const std::string& backend) {
    this->_shared_load_backend(model_path, model_info, default_context_length, enable_preemption, backend);
    this->_shared_setup_tokenizer(model_path);
    this->sampler.reset();

    // Default greedy (temperature 0.0) for max DFlash2 acceptance & zero CPU sort overhead
    // when clients (e.g. OpenCode) omit "temperature"; explicit temperature is still honored.
    sampler_config config;
    config.top_k = 20;
    config.top_p = 0.95f;
    config.min_p = 0.0f;
    config.temperature = 0.0f;
    config.rep_penalty = 1.0f;
    this->set_sampler(config);
    for (size_t i = 0; i < PROFILER_TYPE_NUM; i++) {
        this->profiler_list[i].reset();
    }
    this->_prefix_attach(this->lm_engine, nanbeige43_npu_state_api(this->lm_engine));
    if (this->prefix_min_boundary_arg_ < 0) this->prefix_cache_.min_boundary = 64;
    if (this->prefix_min_gain_arg_ < 0) this->prefix_cache_.min_end_gain = 32;
}

bool Nanbeige43::configure_parameter(std::string parameter_name, const std::any& value) {
    if (parameter_name == "enable_think") {
        try {
            this->enable_think = std::any_cast<bool>(value);
            return true;
        } catch (const std::bad_any_cast&) {
            return false;
        }
    }
    if (parameter_name == "enable_tool") {
        try {
            this->enable_tool = std::any_cast<bool>(value);
            return true;
        } catch (const std::bad_any_cast&) {
            return false;
        }
    }
    return AutoModel::configure_parameter(parameter_name, value);
}

std::string Nanbeige43::apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools, bool continue_final_message) {
    minja::chat_template_inputs inputs;
    minja::chat_template_options opt;
    opt.polyfill_tool_responses = false;
    inputs.messages = messages;
    inputs.extra_context = this->extra_context;
    inputs.extra_context["enable_thinking"] = this->enable_think;
    if (!tools.empty() && this->tools_enabled())
        inputs.tools = tools;
    return this->_render_chat_template(inputs, continue_final_message, opt);
}

bool Nanbeige43::insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled) {
    this->profiler_list[TKOEN_ENCODE_TIME].start();
    std::string templated_text;
    if (input.messages.empty() && input.prompt.empty()) {
        header_print("WARNING", "No messages or prompt provided");
        return false;
    }
    if (!input.messages.empty()) {
        templated_text = this->apply_chat_template(input.messages, input.tools, meta_info.continue_final_message);
    } else if (!meta_info.text_completion) {
        nlohmann::ordered_json messages;
        messages.push_back({ {"role", "user"}, {"content", input.prompt} });
        templated_text = this->apply_chat_template(messages);
    } else {
        templated_text = input.prompt;
    }

    std::vector<int> tokens = this->tokenizer->encode(templated_text);
    this->profiler_list[TKOEN_ENCODE_TIME].stop(tokens.size());

    this->think_nl_held = false;
    if (this->_prefix_slot_mode(meta_info, tokens.size(), 0)) {
        return this->_prefix_text_insert(meta_info, tokens, 0, "<|im_start|>user", is_cancelled);
    }
    this->_prefix_legacy_path();
    return this->_shared_insert(meta_info, tokens, is_cancelled);
}

std::string Nanbeige43::generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    auto* engine = dynamic_cast<nanbeige43_npu*>(this->lm_engine);
    const char* no_spec = std::getenv("FLM_DISABLE_SPECULATION");
    const bool disabled = (no_spec != nullptr && no_spec[0] != '\0' && std::strcmp(no_spec, "0") != 0);
    if (engine == nullptr || disabled || !engine->supports_speculation()) {
        return this->_shared_generate(meta_info, length_limit, os, is_cancelled);
    }

    const bool greedy = !this->sampler || this->sampler->top_k == 1 || this->sampler->temperature < 1e-6f;
    const bool penalties = this->sampler && (this->sampler->rep_penalty != 1.0f || this->sampler->freq_penalty != 0.0f ||
                                             this->sampler->pre_penalty != 0.0f);
    engine->set_eos_tokens(this->eos_token_ids);
    struct chooser_guard {
        nanbeige43_npu* eng = nullptr;
        ~chooser_guard() {
            if (eng) {
                if (const char* p = std::getenv("NB43_PROFILE"); p && p[0] && p[0] != '0') {
                    std::fprintf(stderr, "[nb43-spec] %s\n", eng->speculation_stats().c_str());
                }
                eng->set_speculation_chooser({});
            }
        }
    } guard{engine};

    engine->set_speculation_chooser([this, &meta_info, greedy, penalties](int row_idx, const float* row, int vocab) {
        if (greedy && !penalties && !meta_info.constraint && !meta_info.ignore_eos && meta_info.generated_tokens + row_idx >= meta_info.min_tokens) {
            int best = 0;
            for (int i = 1; i < vocab; ++i) if (row[i] > row[best]) best = i;
            return best;
        }
        return this->_sample_row(row, vocab, meta_info, row_idx, greedy && !penalties);
    });

    auto decode_batch = [engine](int last_tok, int budget) -> std::vector<int> {
        if (budget <= 1) return {};
        return engine->speculate(last_tok, std::min(7, budget - 1));
    };
    return this->_shared_generate(meta_info, length_limit, os, is_cancelled, decode_batch);
}

std::string Nanbeige43::generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os) {
    if (!this->insert(meta_info, input)) return "";
    return this->generate(meta_info, length_limit, os);
}

bool Nanbeige43::batch_prepare(chat_meta_info_t& meta_info, lm_uniform_input_t& input, nb43_batch::job& out) {
    this->_shared_guard_poisoned();
    std::string templated_text;
    if (input.messages.empty() && input.prompt.empty()) {
        meta_info.error_message = "No messages or prompt provided";
        meta_info.error_code = 400;
        return false;
    }
    if (!input.messages.empty()) {
        templated_text = this->apply_chat_template(input.messages, input.tools, meta_info.continue_final_message);
    } else if (!meta_info.text_completion) {
        nlohmann::ordered_json messages;
        messages.push_back({ {"role", "user"}, {"content", input.prompt} });
        templated_text = this->apply_chat_template(messages);
    } else {
        templated_text = input.prompt;
    }

    std::vector<int> tokens = this->tokenizer->encode(templated_text);
    if (tokens.empty()) {
        meta_info.error_message = "The prompt is empty";
        meta_info.error_code = 400;
        return false;
    }
    this->_validate_prompt_capacity(meta_info, tokens.size(), 0, input.requested_max_new_tokens);
    this->_begin_turn(meta_info, tokens);
    if (tokens.size() >= this->MAX_L) {
        meta_info.error_message = "Prompt does not fit in the context window: " + std::to_string(tokens.size()) +
                                  " prompt tokens exceed context length " + std::to_string(this->MAX_L);
        meta_info.error_code = 400;
        return false;
    }
    meta_info.prompt_tokens = (int)tokens.size();
    meta_info.cached_prompt_tokens = 0;

    out.hold_think_nl = false;
    out.tokens = std::move(tokens);
    out.max_prefill_len = meta_info.max_prefill_len;
    out.sampler = *this->sampler;
    out.sampler.reset_penalties();
    return true;
}

/************      Nanbeige4.3-3B continuous batcher     **************/
namespace nb43_batch {

namespace {
using clock_type = std::chrono::steady_clock;

uint64_t ns_between(clock_type::time_point a, clock_type::time_point b) {
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
}
unsigned read_csr() {
#if defined(__x86_64__) || defined(_M_X64)
    return _mm_getcsr();
#else
    return 0;
#endif
}
void write_csr(unsigned v) {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_setcsr(v);
#else
    (void)v;
#endif
}
int sample_threads(int slots) {
    static const int cpu_cap = [] {
        const char* e = std::getenv("NB43_CPU_THREADS");
        const int v = (e != nullptr && e[0] != '\0') ? std::atoi(e) : 2;
        return std::max(1, std::min(v, 8));
    }();
    return std::max(1, std::min({slots, cpu_cap, 8}));
}
bool spec_disabled_env() {
    const char* no_spec = std::getenv("FLM_DISABLE_SPECULATION");
    return (no_spec != nullptr && no_spec[0] != '\0' && std::strcmp(no_spec, "0") != 0);
}
} // namespace

int requested_slots() {
    static const int slots = [] {
        const char* e = std::getenv("NB43_BATCH");
        const int v = (e != nullptr && *e) ? std::atoi(e) : 1;
        return std::max(1, std::min(v, 8));
    }();
    return slots;
}

bool job::wait_admitted() {
    std::unique_lock<std::mutex> lock(this->mutex);
    this->cv.wait(lock, [this] { return this->admitted || this->done || this->prefill_failed; });
    return this->admitted && !this->prefill_failed;
}

bool job::take(std::vector<int>& into) {
    into.clear();
    std::unique_lock<std::mutex> lock(this->mutex);
    this->cv.wait(lock, [this] { return !this->out.empty() || this->done; });
    while (!this->out.empty()) {
        into.push_back(this->out.front());
        this->out.pop_front();
    }
    return !into.empty() || !this->done;
}

row_pool::row_pool(int helpers) {
    csr_ = read_csr();
    for (int i = 0; i < helpers; i++) this->threads_.emplace_back([this] { this->work(); });
}
row_pool::~row_pool() {
    { std::lock_guard<std::mutex> lock(this->mutex_); this->stop_ = true; }
    this->start_cv_.notify_all();
    for (auto& t : this->threads_) t.join();
}
void row_pool::take_rows() {
    for (int i = this->next_.fetch_add(1); i < this->n_; i = this->next_.fetch_add(1)) (*this->fn_)(i);
}
void row_pool::work() {
    write_csr(this->csr_);
#ifdef _WIN32
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
    unsigned seen = 0;
    while (true) {
        {
            std::unique_lock<std::mutex> lock(this->mutex_);
            this->start_cv_.wait(lock, [&] { return this->stop_ || this->generation_ != seen; });
            if (this->stop_) return;
            seen = this->generation_;
        }
        this->take_rows();
        { std::lock_guard<std::mutex> lock(this->mutex_); this->busy_--; }
        this->done_cv_.notify_one();
    }
}
void row_pool::run(int n, const std::function<void(int)>& fn) {
    if (n <= 1 || this->threads_.empty()) {
        for (int i = 0; i < n; i++) fn(i);
        return;
    }
    {
        std::lock_guard<std::mutex> lock(this->mutex_);
        this->fn_ = &fn;
        this->n_ = n;
        this->next_.store(0);
        this->busy_ = (int)this->threads_.size();
        this->generation_++;
    }
    this->start_cv_.notify_all();
    this->take_rows();
    std::unique_lock<std::mutex> lock(this->mutex_);
    this->done_cv_.wait(lock, [&] { return this->busy_ == 0; });
    this->fn_ = nullptr;
}

engine_view::engine_view(causal_lm* engine, int serial_vocab) : engine_(engine), vocab_(serial_vocab) {
    const auto* api = nanbeige43_npu_batch_api(engine);
    if (api != nullptr && api->max_slots(engine) >= 2) {
        this->api_ = api;
        this->handle_ = engine;
        this->vocab_ = api->vocab_size(engine);
    }
}
int engine_view::max_slots() const { return api_ ? api_->max_slots(handle_) : 1; }
void engine_view::select(int slot) { if (api_) api_->select_slot(handle_, slot); }
int engine_view::length(int slot) { return api_ ? api_->slot_length(handle_, slot) : engine_->get_current_context_length(); }
void engine_view::clear(int slot) {
    if (api_) { api_->slot_clear(handle_, slot); }
    else { engine_->clear_context(); }
}
const bf16* engine_view::step(const std::vector<int>& slots, const std::vector<int>& ids) {
    if (!api_) {
        serial_logits_ = engine_->forward(ids[0]);
        return serial_logits_.data();
    }
    const uint16_t* ptr = nullptr;
    if (api_->decode_step(handle_, (int)slots.size(), slots.data(), ids.data(), &ptr) != 0) {
        throw std::runtime_error(api_->last_error(handle_));
    }
    return reinterpret_cast<const bf16*>(ptr);
}

batcher::batcher(Nanbeige43& model, int slots, std::function<void()> on_open, std::function<void(bool)> on_close)
    : model_(model),
      engine_(model.lm_engine, (int)model.tokenizer->vocab_size()),
      slots_(std::min(std::max(1, slots), engine_.max_slots())),
      decode_cap_(model.decode_cap()),
      on_open_(std::move(on_open)),
      on_close_(std::move(on_close)),
      slot_((size_t)slots_) {
    const size_t V = (size_t)engine_.vocab();
    this->text_.resize(V);
    this->has_text_.assign(V, 0);
    for (size_t id = 0; id < V; ++id) {
        try {
            this->text_[id] = model.tokenizer->run_time_decoder((int)id);
            this->has_text_[id] = 1;
        } catch (...) {}
    }
    if (model.tokenizer) {
        try { this->user_marker_ = model.tokenizer->encode("<|im_start|>user"); }
        catch (...) { this->user_marker_.clear(); }
    }
    const int samplers = sample_threads(this->slots_);
    header_print("FLM", "NB43_BATCH: " << this->slots_ << " slot(s)"
                        << (this->engine_.serial() ? " (serial fallback)" : " (M=8 continuous batching + 1-req spec)")
                        << ", " << samplers << " sampling thread(s)");
    this->thread_ = std::thread([this, samplers] {
        if (samplers > 1) this->sample_pool_ = std::make_unique<row_pool>(samplers - 1);
        this->loop();
        this->sample_pool_.reset();
    });
}

batcher::~batcher() {
    { std::lock_guard<std::mutex> lock(this->queue_mutex_); this->stop_ = true; }
    this->queue_cv_.notify_all();
    if (this->thread_.joinable()) this->thread_.join();
}
bool batcher::text(int id, std::string& out) const {
    if (id < 0 || (size_t)id >= this->text_.size() || !this->has_text_[(size_t)id]) return false;
    out = this->text_[(size_t)id];
    return true;
}
void batcher::submit(std::shared_ptr<job> j) {
    j->t_submit = clock_type::now();
    { std::lock_guard<std::mutex> lock(this->queue_mutex_); this->queue_.push_back(std::move(j)); }
    this->queue_cv_.notify_all();
}
batcher::stats_t batcher::stats() const {
    std::lock_guard<std::mutex> lock(this->queue_mutex_);
    return this->stats_;
}
bool batcher::poisoned() const { return this->model_.backend_ && this->model_.backend_->poisoned(); }

void batcher::loop() {
    std::vector<std::shared_ptr<job>> finished;
    while (true) {
        std::shared_ptr<job> next;
        {
            std::unique_lock<std::mutex> lock(this->queue_mutex_);
            this->queue_cv_.wait(lock, [this] { return this->stop_ || !this->queue_.empty() || this->active_ > 0; });
            if (this->stop_) break;
            if (this->active_ < this->slots_ && !this->queue_.empty()) {
                next = std::move(this->queue_.front());
                this->queue_.pop_front();
            }
        }
        if (next) {
            if (!this->open_) this->open();
            this->admit(std::move(next), finished);
        } else {
            this->step(finished);
        }
        bool idle = false;
        { std::lock_guard<std::mutex> lock(this->queue_mutex_); idle = this->active_ == 0 && this->queue_.empty(); }
        if (idle && this->open_) this->close();
        for (auto& j : finished) {
            { std::lock_guard<std::mutex> lock(j->mutex); j->done = true; }
            j->cv.notify_all();
        }
        finished.clear();
    }
    std::deque<std::shared_ptr<job>> left;
    { std::lock_guard<std::mutex> lock(this->queue_mutex_); left.swap(this->queue_); }
    for (auto& s : this->slot_) { if (s.j) left.push_back(s.j); s = slot_t{}; }
    for (auto& j : left) {
        this->fail_job(*j, 503, false, "The model was unloaded");
        { std::lock_guard<std::mutex> lock(j->mutex); j->done = true; }
        j->cv.notify_all();
    }
}

void batcher::open() {
    auto host = this->lock_host();
    if (this->on_open_) this->on_open_();
    if (!this->poisoned()) {
        for (int s = 0; s < this->slots_; s++) this->engine_.clear(s);
        this->engine_.select(0);
    }
    this->session_stats_ = stats_t{};
    this->session_stats_.sessions = 1;
    this->open_ = true;
}

void batcher::close() {
    bool cleared = false;
    if (!this->poisoned()) {
        try {
            for (int s = 0; s < this->slots_; s++) this->engine_.clear(s);
            this->engine_.select(0);
            cleared = true;
        } catch (const std::exception& e) {
            header_print("ERROR", "nb43 batch session close: " << e.what());
        }
    }
    const stats_t& s = this->session_stats_;
    header_print("FLM", "nb43 batch session: " << s.shots << " shot(s), " << s.steps << " decode step(s), mean active slots "
                        << s.mean_active() << ", spec steps " << s.spec_steps << " (" << s.spec_tokens << " tok)");
    {
        std::lock_guard<std::mutex> lock(this->queue_mutex_);
        this->stats_.shots += s.shots;
        this->stats_.steps += s.steps;
        this->stats_.slot_steps += s.slot_steps;
        this->stats_.sessions += s.sessions;
        this->stats_.spec_steps += s.spec_steps;
        this->stats_.spec_tokens += s.spec_tokens;
    }
    this->open_ = false;
    if (this->on_close_) { auto host = this->lock_host(); this->on_close_(cleared); }
}

void batcher::fail_job(job& j, int code, bool session_cleared, const std::string& message) {
    std::lock_guard<std::mutex> lock(j.mutex);
    j.error_code = code;
    j.error_session_cleared = session_cleared;
    j.error_message = message;
    j.reason = ERROR_DETECTED;
    if (!j.admitted) j.prefill_failed = true;
    j.t_done = clock_type::now();
}

buffer<bf16> batcher::prefill_range(job& j, const std::vector<int>& tokens) {
    if (tokens.empty() || j.is_cancelled()) return buffer<bf16>();
    std::vector<int> tmp = tokens;
    return this->model_.lm_engine->prefill(tmp, nullptr);
}

int batcher::sample(job& j, const bf16* row) {
    buffer<bf16> logits(const_cast<bf16*>(row), (size_t)this->engine_.vocab());
    if (logits.size() < (size_t)j.sampler.in_features) {
        throw std::runtime_error("Backend returned fewer logits than the frontend vocabulary");
    }
    return j.sampler.sample(logits, nullptr, nullptr);
}

void batcher::admit(std::shared_ptr<job> j, std::vector<std::shared_ptr<job>>& finished) {
    if (this->poisoned()) {
        this->fail_job(*j, 500, true, "Inference failed; unload/reload is required because the model is poisoned");
        finished.push_back(j);
        return;
    }
    if (j->is_cancelled()) {
        { std::lock_guard<std::mutex> lock(j->mutex); j->reason = CANCEL_DETECTED; j->prefill_failed = true; }
        finished.push_back(j);
        return;
    }
    int index = 0;
    while (this->slot_[(size_t)index].j) index++;
    slot_t& s = this->slot_[(size_t)index];
    s = slot_t{};
    s.j = j;
    { std::lock_guard<std::mutex> lock(this->queue_mutex_); this->active_++; }
    this->session_stats_.shots++;
    const auto t0 = clock_type::now();
    j->t_admit = t0;
    j->slot = index;

    int first = -1;
    size_t match_len = 0;
    prefix_cache_report_t pcreport;
    try {
        this->engine_.select(index);
        this->engine_.clear(index);

        PrefixSlotCache& pcache = this->model_.prefix_cache_;
        if (pcache.enabled()) pcache.clear_live();

        const size_t save_len = j->tokens.size();
        std::vector<int> save_tokens = j->tokens;
        PrefixSlotCache::heads_t heads;
        size_t pos = 0;
        if (pcache.enabled()) {
            pcache.begin_report();
            std::vector<int> matched;
            const auto res = pcache.resume(save_tokens, {}, matched);
            if (res.resumed && res.match_len < save_len) {
                match_len = res.match_len;
                pos = match_len;
            }
            const auto turns = PrefixSlotCache::find_user_turns(save_tokens, this->user_marker_);
            heads = pcache.plan_heads(save_tokens, turns, match_len, true);
            auto save_head = [&](size_t len) -> bool {
                if (len <= pos || len >= save_len) return true;
                std::vector<int> seg(j->tokens.begin() + (ptrdiff_t)pos, j->tokens.begin() + (ptrdiff_t)len);
                buffer<bf16> hy = this->prefill_range(*j, seg);
                if (hy.size() == 0 || j->is_cancelled()) return false;
                std::vector<int> head_tokens(save_tokens.begin(), save_tokens.begin() + (ptrdiff_t)len);
                pcache.set_live(head_tokens);
                pcache.save(head_tokens, {}, true, 0);
                pos = len;
                return true;
            };
            if (heads.save_boundary && !save_head(heads.boundary)) {
                { std::lock_guard<std::mutex> lock(j->mutex); j->reason = CANCEL_DETECTED; j->prefill_failed = true; }
                this->engine_.clear(index);
                if (pcache.enabled()) pcache.clear_live();
                this->release(s, finished);
                return;
            }
            if (heads.save_history && heads.history > pos && !save_head(heads.history)) {
                { std::lock_guard<std::mutex> lock(j->mutex); j->reason = CANCEL_DETECTED; j->prefill_failed = true; }
                this->engine_.clear(index);
                if (pcache.enabled()) pcache.clear_live();
                this->release(s, finished);
                return;
            }
        }

        std::vector<int> suffix(j->tokens.begin() + (ptrdiff_t)pos, j->tokens.end());
        buffer<bf16> y = this->prefill_range(*j, suffix);
        if (y.size() == 0 || j->is_cancelled()) {
            { std::lock_guard<std::mutex> lock(j->mutex); j->reason = CANCEL_DETECTED; j->prefill_failed = true; }
            this->engine_.clear(index);
            if (pcache.enabled()) pcache.clear_live();
            this->release(s, finished);
            return;
        }
        if (pcache.enabled()) {
            pcache.set_live(save_tokens);
            pcache.set_last_prompt(save_tokens);
            if (!pcache.boundary_only) pcache.save(save_tokens, {}, false, pcache.end_kv_from(save_tokens, heads));
            pcreport = pcache.report();
        }
        first = this->sample(*j, y.data());
    } catch (const std::exception& e) {
        header_print("ERROR", "nb43 batch prefill failed: " << e.what());
        const bool poisoned = this->poisoned();
        this->fail_job(*j, 500, true, poisoned ? "Inference failed; unload/reload is required because the model is poisoned"
                                               : "Inference failed; the current conversation was cleared");
        if (!poisoned) { try { this->engine_.clear(index); } catch (...) {} }
        this->release(s, finished);
        return;
    }

    const auto t1 = clock_type::now();
    s.total = (uint32_t)j->tokens.size();
    s.t_decode = t1;
    {
        std::lock_guard<std::mutex> lock(j->mutex);
        j->admitted = true;
        j->prefill_ns = ns_between(t0, t1);
        j->cached_prompt_tokens = (int)match_len;
        j->context_tokens = (int)s.total;
        j->prefix_cache = std::move(pcreport);
    }
    j->cv.notify_all();
    if (s.total >= this->decode_cap_) { this->finish(s, MAX_LENGTH_REACHED, finished); return; }
    this->take_token(s, first, finished);
}

void batcher::step(std::vector<std::shared_ptr<job>>& finished) {
    std::vector<int> slots, ids;
    for (int i = 0; i < this->slots_; i++) {
        if (this->slot_[(size_t)i].j) {
            slots.push_back(i);
            ids.push_back(this->slot_[(size_t)i].next);
        }
    }
    if (slots.empty()) return;

    bool queue_empty = false;
    { std::lock_guard<std::mutex> lock(this->queue_mutex_); queue_empty = this->queue_.empty(); }
    if (slots.size() == 1 && queue_empty && !spec_disabled_env()) {
        auto* eng = dynamic_cast<nanbeige43_npu*>(this->model_.lm_engine);
        if (eng != nullptr && eng->supports_speculation()) {
            slot_t& s = this->slot_[(size_t)slots[0]];
            job& j = *s.j;
            const int cap_left = (int)this->decode_cap_ - (int)s.total;
            const int lim_left = (j.length_limit > 0) ? (j.length_limit - j.generated_tokens) : cap_left;
            const int budget = std::min(cap_left, lim_left);
            if (budget > 1) {
                try {
                    this->engine_.select(slots[0]);
                    eng->set_eos_tokens(this->model_.eos_token_ids);
                    const bool greedy = (j.sampler.top_k == 1 || j.sampler.temperature < 1e-6f);
                    const bool penalties = (j.sampler.rep_penalty != 1.0f || j.sampler.freq_penalty != 0.0f ||
                                            j.sampler.pre_penalty != 0.0f);
                    struct guard_t { nanbeige43_npu* e; ~guard_t() { e->set_speculation_chooser({}); } } guard{eng};
                    eng->set_speculation_chooser([&j, greedy, penalties](int /*row_idx*/, const float* row, int vocab) {
                        if (greedy && !penalties) {
                            int best = 0;
                            for (int i = 1; i < vocab; ++i) if (row[i] > row[best]) best = i;
                            return best;
                        }
                        if (!penalties && j.sampler.top_k > 1 && j.sampler.top_k <= 64) {
                            const int K = std::min(j.sampler.top_k, vocab);
                            std::array<float, 64> vals;
                            std::array<int, 64> idxs;
                            int filled = 0;
                            int min_pos = 0;
                            for (int i = 0; i < vocab; ++i) {
                                const float v = row[i];
                                if (filled < K) {
                                    vals[filled] = v;
                                    idxs[filled] = i;
                                    if (v < vals[min_pos]) min_pos = filled;
                                    ++filled;
                                } else if (v > vals[min_pos]) {
                                    vals[min_pos] = v;
                                    idxs[min_pos] = i;
                                    min_pos = 0;
                                    for (int m = 1; m < K; ++m) if (vals[m] < vals[min_pos]) min_pos = m;
                                }
                            }
                            std::array<int, 64> order;
                            for (int m = 0; m < K; ++m) order[m] = m;
                            std::sort(order.begin(), order.begin() + K, [&](int a, int b) { return vals[a] > vals[b]; });
                            const float inv_t = 1.0f / std::max(j.sampler.temperature, 1e-6f);
                            const float max_v = vals[order[0]];
                            std::array<float, 64> probs;
                            float sum = 0.0f;
                            for (int m = 0; m < K; ++m) {
                                const float p = std::exp((vals[order[m]] - max_v) * inv_t);
                                probs[m] = p;
                                sum += p;
                            }
                            const float top_p = j.sampler.top_p;
                            int keep = K;
                            if (top_p > 0.0f && top_p < 1.0f && sum > 0.0f) {
                                float cum = 0.0f;
                                for (int m = 0; m < K; ++m) {
                                    cum += probs[m] / sum;
                                    if (cum >= top_p) { keep = m + 1; break; }
                                }
                            }
                            float keep_sum = 0.0f;
                            for (int m = 0; m < keep; ++m) keep_sum += probs[m];
                            thread_local std::mt19937 rng{std::random_device{}()};
                            std::uniform_real_distribution<float> dist(0.0f, keep_sum);
                            float r = dist(rng);
                            for (int m = 0; m < keep; ++m) {
                                r -= probs[m];
                                if (r <= 0.0f) return idxs[order[m]];
                            }
                            return idxs[order[0]];
                        }
                        return j.sampler.sample(row, nullptr, nullptr);
                    });
                    std::vector<int> spec_toks = eng->speculate(s.next, std::min(7, budget - 1));
                    if (!spec_toks.empty()) {
                        this->session_stats_.steps++;
                        this->session_stats_.slot_steps += 1;
                        this->session_stats_.spec_steps++;
                        this->session_stats_.spec_tokens += (long long)spec_toks.size();
                        s.total = (uint32_t)this->engine_.length(slots[0]);
                        for (int tok : spec_toks) if (!this->take_token(s, tok, finished)) break;
                        return;
                    }
                } catch (const std::exception& e) {
                    header_print("ERROR", "nb43 batch spec step failed: " << e.what());
                    this->fail(s, finished);
                    return;
                }
            }
        }
    }

    const bf16* rows = nullptr;
    try { rows = this->engine_.step(slots, ids); }
    catch (const std::exception& e) {
        header_print("ERROR", "nb43 batch decode step failed: " << e.what());
        for (int i : slots) this->fail(this->slot_[(size_t)i], finished);
        return;
    }
    this->session_stats_.steps++;
    this->session_stats_.slot_steps += (long long)slots.size();
    const size_t vocab = (size_t)this->engine_.vocab();
    std::vector<int> token(slots.size(), -1);
    std::vector<std::string> error(slots.size());
    const std::function<void(int)> sample_row = [&](int r) {
        try { token[(size_t)r] = this->sample(*this->slot_[(size_t)slots[(size_t)r]].j, rows + (size_t)r * vocab); }
        catch (const std::exception& e) { error[(size_t)r] = e.what(); if (error[(size_t)r].empty()) error[(size_t)r] = "unknown error"; }
        catch (...) { error[(size_t)r] = "unknown error"; }
    };
    if (this->sample_pool_ && slots.size() > 1) this->sample_pool_->run((int)slots.size(), sample_row);
    else for (int r = 0; r < (int)slots.size(); r++) sample_row(r);
    for (size_t r = 0; r < slots.size(); r++) {
        slot_t& s = this->slot_[(size_t)slots[r]];
        s.total++;
        if (!error[r].empty()) {
            header_print("ERROR", "nb43 batch sample failed: " << error[r]);
            this->fail(s, finished);
            continue;
        }
        this->take_token(s, token[r], finished);
    }
}

bool batcher::take_token(slot_t& s, int token, std::vector<std::shared_ptr<job>>& finished) {
    job& j = *s.j;
    int generated = 0;
    {
        std::lock_guard<std::mutex> lock(j.mutex);
        if (this->model_.is_normal_token(token)) j.out.push_back(token);
        j.generated_tokens++;
        generated = j.generated_tokens;
        if (j.t_first == clock_type::time_point{}) j.t_first = clock_type::now();
    }
    j.cv.notify_all();
    if (this->model_.is_eos(token)) { this->finish(s, EOT_DETECTED, finished); return false; }
    if (j.length_limit > 0 && generated >= j.length_limit) { this->finish(s, MAX_LENGTH_REACHED, finished); return false; }
    if (s.total >= this->decode_cap_) { this->finish(s, MAX_LENGTH_REACHED, finished); return false; }
    if (j.is_cancelled()) { this->finish(s, CANCEL_DETECTED, finished); return false; }
    s.next = token;
    return true;
}

void batcher::release(slot_t& s, std::vector<std::shared_ptr<job>>& finished) {
    finished.push_back(s.j);
    s = slot_t{};
    std::lock_guard<std::mutex> lock(this->queue_mutex_);
    this->active_--;
}

void batcher::finish(slot_t& s, stop_reason_t reason, std::vector<std::shared_ptr<job>>& finished) {
    job& j = *s.j;
    const int index = j.slot;
    try { this->engine_.clear(index); } catch (...) {}
    {
        std::lock_guard<std::mutex> lock(j.mutex);
        j.reason = reason;
        j.context_tokens = (int)s.total;
        j.t_done = clock_type::now();
        j.decode_ns = ns_between(s.t_decode, j.t_done);
    }
    this->release(s, finished);
}

void batcher::fail(slot_t& s, std::vector<std::shared_ptr<job>>& finished) {
    const bool poisoned = this->poisoned();
    if (!poisoned) { try { this->engine_.clear(s.j->slot); } catch (...) {} }
    this->fail_job(*s.j, 500, true, poisoned ? "Inference failed; unload/reload is required because the model is poisoned"
                                             : "Inference failed; the current conversation was cleared");
    this->release(s, finished);
}

} // namespace nb43_batch
