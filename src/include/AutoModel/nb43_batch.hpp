// Copyright (c) 2026 nanbeige43-flm contributors.
/// \file nb43_batch.hpp
/// \brief Smart continuous batching for Nanbeige4.3-3B (NB43_BATCH=B, default 1 = off; `flm serve nanbeige4.3:3b` sets 8).
#pragma once
#include "AutoModel/automodel.hpp"
#include "flm_batch_api.h"
#include "models/nanbeige43/flm/aie2p/nanbeige43_npu.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

class Nanbeige43;

namespace nb43_batch {

int requested_slots();

struct job {
    std::vector<int> tokens;
    int max_prefill_len = 0;
    int length_limit = 0;
    Sampler sampler;
    bool hold_think_nl = false;
    std::function<bool()> is_cancelled = [] { return false; };
    std::atomic<bool> abandoned{false};

    std::mutex mutex;
    std::condition_variable cv;
    std::deque<int> out;
    bool admitted = false;
    bool done = false;
    bool prefill_failed = false;
    stop_reason_t reason = EOT_DETECTED;
    int error_code = 0;
    bool error_session_cleared = false;
    std::string error_message;
    int generated_tokens = 0;
    int cached_prompt_tokens = 0;
    int context_tokens = 0;
    uint64_t prefill_ns = 0;
    uint64_t decode_ns = 0;
    int slot = -1;
    prefix_cache_report_t prefix_cache;
    std::chrono::steady_clock::time_point t_submit, t_admit, t_first, t_done;

    bool wait_admitted();
    bool take(std::vector<int>& into);
};

class engine_view {
public:
    engine_view(causal_lm* engine, int serial_vocab);
    int max_slots() const;
    int vocab() const { return vocab_; }
    void select(int slot);
    const bf16* step(const std::vector<int>& slots, const std::vector<int>& ids);
    int length(int slot);
    void clear(int slot);
    bool serial() const { return api_ == nullptr; }

private:
    causal_lm* engine_;
    const flm_batch_api* api_ = nullptr;
    void* handle_ = nullptr;
    int vocab_ = 0;
    buffer<bf16> serial_logits_;
};

class row_pool {
public:
    explicit row_pool(int helpers);
    ~row_pool();
    row_pool(const row_pool&) = delete;
    row_pool& operator=(const row_pool&) = delete;
    void run(int n, const std::function<void(int)>& fn);

private:
    void work();
    void take_rows();
    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable start_cv_, done_cv_;
    const std::function<void(int)>* fn_ = nullptr;
    int n_ = 0;
    std::atomic<int> next_{0};
    int busy_ = 0;
    unsigned generation_ = 0;
    bool stop_ = false;
    unsigned csr_ = 0;
};

class batcher {
public:
    struct stats_t {
        long long shots = 0;
        long long steps = 0;
        long long slot_steps = 0;
        long long sessions = 0;
        long long spec_steps = 0;
        long long spec_tokens = 0;
        double mean_active() const { return steps ? (double)slot_steps / (double)steps : 0.0; }
    };

    batcher(Nanbeige43& model, int slots, std::function<void()> on_open = {}, std::function<void(bool)> on_close = {});
    ~batcher();
    batcher(const batcher&) = delete;
    batcher& operator=(const batcher&) = delete;

    void submit(std::shared_ptr<job> j);
    bool text(int id, std::string& out) const;
    int slots() const { return slots_; }
    stats_t stats() const;
    std::unique_lock<std::mutex> lock_host() { return std::unique_lock<std::mutex>(host_mutex_); }

private:
    struct slot_t {
        std::shared_ptr<job> j;
        int next = -1;
        uint32_t total = 0;
        std::chrono::steady_clock::time_point t_decode;
    };

    bool poisoned() const;
    void loop();
    void open();
    void close();
    void admit(std::shared_ptr<job> j, std::vector<std::shared_ptr<job>>& finished);
    void step(std::vector<std::shared_ptr<job>>& finished);
    bool take_token(slot_t& s, int token, std::vector<std::shared_ptr<job>>& finished);
    void release(slot_t& s, std::vector<std::shared_ptr<job>>& finished);
    void finish(slot_t& s, stop_reason_t reason, std::vector<std::shared_ptr<job>>& finished);
    void fail(slot_t& s, std::vector<std::shared_ptr<job>>& finished);
    void fail_job(job& j, int code, bool session_cleared, const std::string& message);
    buffer<bf16> prefill_range(job& j, const std::vector<int>& tokens);
    int sample(job& j, const bf16* row);

    Nanbeige43& model_;
    engine_view engine_;
    int slots_;
    uint32_t decode_cap_;
    std::function<void()> on_open_;
    std::function<void(bool)> on_close_;
    std::vector<std::string> text_;
    std::vector<uint8_t> has_text_;
    std::vector<int> user_marker_;
    std::vector<slot_t> slot_;
    std::mutex host_mutex_;
    mutable std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::deque<std::shared_ptr<job>> queue_;
    int active_ = 0;
    bool open_ = false;
    bool stop_ = false;
    stats_t session_stats_;
    stats_t stats_;
    std::unique_ptr<row_pool> sample_pool_;
    std::thread thread_;
};

}  // namespace nb43_batch
