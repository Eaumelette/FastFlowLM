// Copyright (c) 2026 dory2-flm contributors.
// AutoModel wrapper + smart continuous batcher for Dory 2.0 4B (dory2_npu).
#include "AutoModel/modeling_dory2.hpp"
#include "AutoModel/dory2_batch.hpp"
#include "models/dory2/flm/aie2p/dory2_npu.hpp"
#include "utils/utils.hpp"
#include "metrices.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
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

/************              Dory 2.0 family            **************/
Dory2::Dory2(flm_rt::device* npu_device_inst) : AutoModel(npu_device_inst, "Dory2.0") {}

void Dory2::load_model(std::string model_path, json model_info, int default_context_length, bool enable_preemption, const std::string& backend) {
    this->_shared_load_backend(model_path, model_info, default_context_length, enable_preemption, backend);
    this->_shared_setup_tokenizer(model_path);
    this->sampler.reset();

    // generation_config.json: temperature 1.0, top_p 0.95
    sampler_config config;
    config.top_k = 20;
    config.top_p = 0.95f;
    config.min_p = 0.0f;
    config.temperature = 1.0f;
    config.rep_penalty = 1.0f;
    this->set_sampler(config);
    for (size_t i = 0; i < PROFILER_TYPE_NUM; i++) {
        this->profiler_list[i].reset();
    }
    this->_prefix_attach(this->lm_engine, dory2_npu_state_api(this->lm_engine));
    if (this->prefix_min_boundary_arg_ < 0) this->prefix_cache_.min_boundary = 64;
    if (this->prefix_min_gain_arg_ < 0) this->prefix_cache_.min_end_gain = 32;
}

std::string Dory2::apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools, bool continue_final_message) {
    minja::chat_template_inputs inputs;
    minja::chat_template_options opt;
    opt.polyfill_tool_responses = false;
    inputs.messages = messages;
    inputs.extra_context = this->extra_context;
    if (!tools.empty() && this->tools_enabled())
        inputs.tools = tools;
    return this->_render_chat_template(inputs, continue_final_message, opt);
}

bool Dory2::insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled) {
    this->profiler_list[TKOEN_ENCODE_TIME].start();
    std::string templated_text;
    if (input.messages.empty() && input.prompt.empty()) {
        header_print("WARNING", "No messages or prompt provided");
        return false;
    }
    if (!input.messages.empty()) {
        templated_text = this->apply_chat_template(input.messages, input.tools, meta_info.continue_final_message);
    }
    else if (!meta_info.text_completion) {
        nlohmann::ordered_json messages;
        messages.push_back({ {"role", "user"}, {"content", input.prompt} });
        templated_text = this->apply_chat_template(messages);
    }
    else {
        templated_text = input.prompt;
    }

    std::vector<int> tokens = this->tokenizer->encode(templated_text);
    this->profiler_list[TKOEN_ENCODE_TIME].stop(tokens.size());

    if (this->_prefix_slot_mode(meta_info, tokens.size(), 0)) {
        return this->_prefix_text_insert(meta_info, tokens, 0, "<|im_start|>user", is_cancelled);
    }
    this->_prefix_legacy_path();
    return this->_shared_insert(meta_info, tokens, is_cancelled);
}

std::string Dory2::generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    auto* engine = dynamic_cast<dory2_npu*>(this->lm_engine);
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
        dory2_npu* eng = nullptr;
        ~chooser_guard() {
            if (eng) {
                if (const char* p = std::getenv("DORY2_PROFILE"); p && p[0] && p[0] != '0') {
                    std::fprintf(stderr, "[dory2-spec] %s\n", eng->speculation_stats().c_str());
                }
                eng->set_speculation_chooser({});
            }
        }
    } guard{engine};

    if (!greedy || penalties || meta_info.constraint || meta_info.ignore_eos || meta_info.min_tokens > 0) {
        engine->set_speculation_chooser([this, &meta_info, greedy, penalties](int row_idx, const float* row, int vocab) {
            if (greedy && !penalties && !meta_info.constraint && !meta_info.ignore_eos && meta_info.generated_tokens + row_idx >= meta_info.min_tokens) {
                int best = 0;
                for (int i = 1; i < vocab; ++i) if (row[i] > row[best]) best = i;
                return best;
            }
            return this->_sample_row(row, vocab, meta_info, row_idx, greedy && !penalties);
        });
    } else {
        engine->set_speculation_chooser({});
    }

    auto decode_batch = [engine](int last_tok, int budget) -> std::vector<int> {
        if (budget <= 1) return {};
        return engine->speculate(last_tok, std::min(7, budget - 1));
    };
    return this->_shared_generate(meta_info, length_limit, os, is_cancelled, decode_batch);
}

std::string Dory2::generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os) {
    if (!this->insert(meta_info, input)) {
        return "";
    }
    return this->generate(meta_info, length_limit, os);
}

bool Dory2::batch_prepare(chat_meta_info_t& meta_info, lm_uniform_input_t& input, dory2_batch::job& out) {
    this->_shared_guard_poisoned();
    std::string templated_text;
    if (input.messages.empty() && input.prompt.empty()) {
        meta_info.error_message = "No messages or prompt provided";
        meta_info.error_code = 400;
        return false;
    }
    if (!input.messages.empty()) {
        templated_text = this->apply_chat_template(input.messages, input.tools, meta_info.continue_final_message);
    }
    else if (!meta_info.text_completion) {
        nlohmann::ordered_json messages;
        messages.push_back({ {"role", "user"}, {"content", input.prompt} });
        templated_text = this->apply_chat_template(messages);
    }
    else {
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

    out.tokens = std::move(tokens);
    out.max_prefill_len = meta_info.max_prefill_len;
    out.sampler = *this->sampler;
    out.sampler.reset_penalties();
    return true;
}

/************        Dory 2.0 continuous batcher      **************/
namespace dory2_batch {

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
        const char* e = std::getenv("DORY2_CPU_THREADS");
        const int v = (e != nullptr && e[0] != '\0') ? std::atoi(e) : 2;
        return std::max(1, std::min(v, 8));
    }();
    return std::max(1, std::min({slots, cpu_cap, 8}));
}

bool spec_disabled_env() {
    const char* no_spec = std::getenv("FLM_DISABLE_SPECULATION");
    return (no_spec != nullptr && no_spec[0] != '\0' && std::strcmp(no_spec, "0") != 0);
}

}  // namespace

int requested_slots() {
    static const int slots = [] {
        const char* e = std::getenv("DORY2_BATCH");
        const int v = (e != nullptr && *e) ? std::atoi(e) : 1;
        return std::max(1, std::min(v, 8));
    }();
    return slots;
}

// ---------------------------------------------------------------- row_pool

row_pool::row_pool(int helpers) {
    csr_ = read_csr();
    for (int i = 0; i < helpers; i++) this->threads_.emplace_back([this] { this->work(); });
}

row_pool::~row_pool() {
    {
        std::lock_guard<std::mutex> lock(this->mutex_);
        this->stop_ = true;
    }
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
        {
            std::lock_guard<std::mutex> lock(this->mutex_);
            this->busy_--;
        }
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
    this->done_cv_.wait(lock, [this] { return this->busy_ == 0; });
    this->fn_ = nullptr;
}

// ---------------------------------------------------------------- job

bool job::wait_admitted() {
    std::unique_lock<std::mutex> lock(this->mutex);
    this->cv.wait(lock, [this] { return this->admitted || this->done; });
    return this->admitted;
}

bool job::take(std::vector<int>& into) {
    std::unique_lock<std::mutex> lock(this->mutex);
    this->cv.wait(lock, [this] { return !this->out.empty() || this->done; });
    into.insert(into.end(), this->out.begin(), this->out.end());
    this->out.clear();
    return !(this->done && into.empty());
}

// ---------------------------------------------------------------- engine_view

engine_view::engine_view(causal_lm* engine, int serial_vocab) : engine_(engine), vocab_(serial_vocab) {
    void* handle = static_cast<void*>(engine);
    api_ = dory2_npu_batch_api(handle);
    handle_ = handle;
    if (api_ != nullptr) {
        if (api_->version < 1) {
            header_print("WARNING", "dory2_npu_batch_api too old; driving as one slot");
            api_ = nullptr;
        } else {
            vocab_ = api_->vocab_size(handle_);
        }
    }
}

int engine_view::max_slots() const {
    return api_ != nullptr ? api_->max_slots(handle_) : 1;
}

void engine_view::select(int slot) {
    if (api_ == nullptr) return;
    if (api_->select_slot(handle_, slot) != 0) {
        throw std::runtime_error(std::string("dory2 select_slot failed: ") + api_->last_error(handle_));
    }
}

const bf16* engine_view::step(const std::vector<int>& slots, const std::vector<int>& ids) {
    if (api_ == nullptr) {
        if (slots.size() != 1) throw std::logic_error("one slot only without dory2_npu_batch_api");
        this->serial_logits_ = this->engine_->forward(ids[0]);
        return this->serial_logits_.data();
    }
    const uint16_t* rows = nullptr;
    if (api_->decode_step(handle_, (int)slots.size(), slots.data(), ids.data(), &rows) != 0 || rows == nullptr) {
        throw std::runtime_error(std::string("dory2 decode_step failed: ") + api_->last_error(handle_));
    }
    return reinterpret_cast<const bf16*>(rows);
}

int engine_view::length(int slot) {
    if (api_ == nullptr) return this->engine_->get_current_context_length();
    return api_->slot_length(handle_, slot);
}

void engine_view::clear(int slot) {
    if (api_ == nullptr) {
        this->engine_->clear_context();
        return;
    }
    if (api_->slot_clear(handle_, slot) != 0) {
        throw std::runtime_error(std::string("dory2 slot_clear failed: ") + api_->last_error(handle_));
    }
}

// ---------------------------------------------------------------- batcher

batcher::batcher(Dory2& model, int slots, std::function<void()> on_open, std::function<void(bool)> on_close)
    : model_(model), engine_(model.lm_engine, model.sampler->in_features), on_open_(std::move(on_open)), on_close_(std::move(on_close)) {
    this->slots_ = std::max(1, std::min(slots, this->engine_.max_slots()));
    this->decode_cap_ = model.decode_cap();
    this->slot_.resize((size_t)this->slots_);
    {
        auto host = this->lock_host();
        const int vocab = model.sampler->in_features;
        this->text_.resize((size_t)vocab);
        this->has_text_.assign((size_t)vocab, false);
        for (int id = 0; id < vocab; id++) {
            try {
                this->text_[(size_t)id] = model.tokenizer->run_time_decoder(id);
                this->has_text_[(size_t)id] = true;
            } catch (const std::exception&) {
            }
        }
        try {
            this->user_marker_ = model.tokenizer->encode("<|im_start|>user");
        } catch (const std::exception&) {
            this->user_marker_.clear();
        }
    }
    const int samplers = sample_threads(this->slots_);
    header_print("FLM", "DORY2_BATCH: " << this->slots_ << " slot(s)"
                        << (this->engine_.serial() ? " (serial fallback)" : " (M=8 continuous batching + 1-req spec)")
                        << ", " << samplers << " sampling thread(s)");
    this->thread_ = std::thread([this, samplers] {
        if (samplers > 1) this->sample_pool_ = std::make_unique<row_pool>(samplers - 1);
        this->loop();
        this->sample_pool_.reset();
    });
}

batcher::~batcher() {
    {
        std::lock_guard<std::mutex> lock(this->queue_mutex_);
        this->stop_ = true;
    }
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
    {
        std::lock_guard<std::mutex> lock(this->queue_mutex_);
        this->queue_.push_back(std::move(j));
    }
    this->queue_cv_.notify_all();
}

batcher::stats_t batcher::stats() const {
    std::lock_guard<std::mutex> lock(this->queue_mutex_);
    return this->stats_;
}

bool batcher::poisoned() const {
    return this->model_.backend_ && this->model_.backend_->poisoned();
}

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
        {
            std::lock_guard<std::mutex> lock(this->queue_mutex_);
            idle = this->active_ == 0 && this->queue_.empty();
        }
        if (idle && this->open_) this->close();
        for (auto& j : finished) {
            {
                std::lock_guard<std::mutex> lock(j->mutex);
                j->done = true;
            }
            j->cv.notify_all();
        }
        finished.clear();
    }
    std::deque<std::shared_ptr<job>> left;
    {
        std::lock_guard<std::mutex> lock(this->queue_mutex_);
        left.swap(this->queue_);
    }
    for (auto& s : this->slot_) {
        if (s.j) left.push_back(s.j);
        s = slot_t{};
    }
    for (auto& j : left) {
        this->fail_job(*j, 503, false, "The model was unloaded");
        {
            std::lock_guard<std::mutex> lock(j->mutex);
            j->done = true;
        }
        j->cv.notify_all();
    }
}

void batcher::open() {
    auto host = this->lock_host();
    if (this->on_open_) this->on_open_();
    // Clear live slot contexts while keeping PrefixSlotCache snapshots intact across sessions!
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
            header_print("ERROR", "dory2 batch session close: " << e.what());
        }
    }
    const stats_t& s = this->session_stats_;
    header_print("FLM", "dory2 batch session: " << s.shots << " shot(s), " << s.steps << " decode step(s), mean active slots "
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
    if (this->on_close_) {
        auto host = this->lock_host();
        this->on_close_(cleared);
    }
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
        {
            std::lock_guard<std::mutex> lock(j->mutex);
            j->reason = CANCEL_DETECTED;
            j->prefill_failed = true;
        }
        finished.push_back(j);
        return;
    }
    int index = 0;
    while (this->slot_[(size_t)index].j) index++;
    slot_t& s = this->slot_[(size_t)index];
    s = slot_t{};
    s.j = j;
    {
        std::lock_guard<std::mutex> lock(this->queue_mutex_);
        this->active_++;
    }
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
        size_t pos = 0;
        if (pcache.enabled()) {
            pcache.begin_report();
            std::vector<int> matched;
            const auto res = pcache.resume(j->tokens, {}, matched);
            if (res.resumed && res.match_len < j->tokens.size()) {
                match_len = res.match_len;
                pos = match_len;
            }
            const auto turns = PrefixSlotCache::find_user_turns(j->tokens, this->user_marker_);
            const auto heads = pcache.plan_heads(j->tokens, turns, match_len, true);
            auto save_head = [&](size_t len) -> bool {
                if (len <= pos || len >= j->tokens.size()) return true;
                std::vector<int> seg(j->tokens.begin() + (ptrdiff_t)pos, j->tokens.begin() + (ptrdiff_t)len);
                buffer<bf16> hy = this->prefill_range(*j, seg);
                if (hy.size() == 0 || j->is_cancelled()) return false;
                std::vector<int> head_tokens(j->tokens.begin(), j->tokens.begin() + (ptrdiff_t)len);
                pcache.set_live(head_tokens);
                pcache.save(head_tokens, {}, true, 0);
                pos = len;
                return true;
            };
            if (heads.save_boundary && !save_head(heads.boundary)) {
                {
                    std::lock_guard<std::mutex> lock(j->mutex);
                    j->reason = CANCEL_DETECTED;
                    j->prefill_failed = true;
                }
                this->engine_.clear(index);
                this->release(s, finished);
                return;
            }
            if (heads.save_history && heads.history > pos && !save_head(heads.history)) {
                {
                    std::lock_guard<std::mutex> lock(j->mutex);
                    j->reason = CANCEL_DETECTED;
                    j->prefill_failed = true;
                }
                this->engine_.clear(index);
                this->release(s, finished);
                return;
            }
        }

        std::vector<int> suffix(j->tokens.begin() + (ptrdiff_t)pos, j->tokens.end());
        buffer<bf16> y = this->prefill_range(*j, suffix);
        if (y.size() == 0 || j->is_cancelled()) {
            {
                std::lock_guard<std::mutex> lock(j->mutex);
                j->reason = CANCEL_DETECTED;
                j->prefill_failed = true;
            }
            this->engine_.clear(index);
            this->release(s, finished);
            return;
        }
        if (pcache.enabled()) {
            pcache.set_live(j->tokens);
            pcache.set_last_prompt(j->tokens);
            pcreport = pcache.report();
        }
        first = this->sample(*j, y.data());
    } catch (const std::exception& e) {
        header_print("ERROR", "dory2 batch prefill failed: " << e.what());
        const bool poisoned = this->poisoned();
        this->fail_job(*j, 500, true, poisoned
            ? "Inference failed; unload/reload is required because the model is poisoned"
            : "Inference failed; the current conversation was cleared");
        if (!poisoned) {
            try { this->engine_.clear(index); } catch (...) {}
        }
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

    if (s.total >= this->decode_cap_) {
        header_print("WARNING", "Max length reached, stopping generation...");
        this->finish(s, MAX_LENGTH_REACHED, finished);
        return;
    }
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

    // Smart scheduling: 1 active request and no queued jobs -> keep zero-cost n-gram speculation!
    bool queue_empty = false;
    {
        std::lock_guard<std::mutex> lock(this->queue_mutex_);
        queue_empty = this->queue_.empty();
    }
    if (slots.size() == 1 && queue_empty && !spec_disabled_env()) {
        auto* eng = dynamic_cast<dory2_npu*>(this->model_.lm_engine);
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
                    struct guard_t {
                        dory2_npu* e;
                        ~guard_t() { e->set_speculation_chooser({}); }
                    } guard{eng};
                    if (!greedy || penalties) {
                        eng->set_speculation_chooser([&j](int /*row_idx*/, const float* row, int /*vocab*/) {
                            return j.sampler.sample(row, nullptr, nullptr);
                        });
                    } else {
                        eng->set_speculation_chooser({});
                    }
                    std::vector<int> spec_toks = eng->speculate(s.next, std::min(7, budget - 1));
                    if (!spec_toks.empty()) {
                        this->session_stats_.steps++;
                        this->session_stats_.slot_steps += 1;
                        this->session_stats_.spec_steps++;
                        this->session_stats_.spec_tokens += (long long)spec_toks.size();
                        s.total = (uint32_t)this->engine_.length(slots[0]);
                        for (int tok : spec_toks) {
                            if (!this->take_token(s, tok, finished)) break;
                        }
                        return;
                    }
                } catch (const std::exception& e) {
                    header_print("ERROR", "dory2 batch spec step failed: " << e.what());
                    this->fail(s, finished);
                    return;
                }
            }
        }
    }

    // Multi-slot batched decode (or 1-slot fallback when no n-gram draft matched)
    const bf16* rows = nullptr;
    try {
        rows = this->engine_.step(slots, ids);
    } catch (const std::exception& e) {
        header_print("ERROR", "dory2 batch decode step failed: " << e.what());
        for (int i : slots) this->fail(this->slot_[(size_t)i], finished);
        return;
    }
    this->session_stats_.steps++;
    this->session_stats_.slot_steps += (long long)slots.size();
    const size_t vocab = (size_t)this->engine_.vocab();
    std::vector<int> token(slots.size(), -1);
    std::vector<std::string> error(slots.size());
    const std::function<void(int)> sample_row = [&](int r) {
        try {
            token[(size_t)r] = this->sample(*this->slot_[(size_t)slots[(size_t)r]].j, rows + (size_t)r * vocab);
        } catch (const std::exception& e) {
            error[(size_t)r] = e.what();
            if (error[(size_t)r].empty()) error[(size_t)r] = "unknown error";
        } catch (...) {
            error[(size_t)r] = "unknown error";
        }
    };
    if (this->sample_pool_ && slots.size() > 1) {
        this->sample_pool_->run((int)slots.size(), sample_row);
    } else {
        for (int r = 0; r < (int)slots.size(); r++) sample_row(r);
    }
    for (size_t r = 0; r < slots.size(); r++) {
        slot_t& s = this->slot_[(size_t)slots[r]];
        s.total++;
        if (!error[r].empty()) {
            header_print("ERROR", "dory2 batch sample failed: " << error[r]);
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
    if (this->model_.is_eos(token)) {
        this->finish(s, EOT_DETECTED, finished);
        return false;
    }
    if (j.length_limit > 0 && generated >= j.length_limit) {
        this->finish(s, MAX_LENGTH_REACHED, finished);
        return false;
    }
    if (s.total >= this->decode_cap_) {
        header_print("WARNING", "Max length reached, stopping generation...");
        this->finish(s, MAX_LENGTH_REACHED, finished);
        return false;
    }
    if (j.is_cancelled()) {
        this->finish(s, CANCEL_DETECTED, finished);
        return false;
    }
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
    try {
        this->engine_.clear(index);
    } catch (const std::exception& e) {
        header_print("ERROR", "dory2 batch slot clear failed: " << e.what());
    }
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
    if (!poisoned) {
        try { this->engine_.clear(s.j->slot); } catch (...) {}
    }
    this->fail_job(*s.j, 500, true, poisoned
        ? "Inference failed; unload/reload is required because the model is poisoned"
        : "Inference failed; the current conversation was cleared");
    this->release(s, finished);
}

}  // namespace dory2_batch
