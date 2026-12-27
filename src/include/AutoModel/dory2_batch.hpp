// Copyright (c) 2026 dory2-flm contributors.
/// \file dory2_batch.hpp
/// \brief Smart continuous batching for Dory2.0-4B (DORY2_BATCH=B, default 1 = off; `flm serve dory2:4b` sets 8).
///        - 1 active request (queue empty): keeps zero-cost n-gram speculative decoding (dory2_npu::speculate).
///        - 2..8 active requests: decodes all active slots together on dory2_mvm8_q4k.xclbin (1 weight read).
///        - Admits waiting jobs using PrefixSlotCache + wide dory2_prefill_q4k.xclbin prefill.
#pragma once
#include "AutoModel/automodel.hpp"
#include "flm_batch_api.h"
#include "models/dory2/flm/aie2p/dory2_npu.hpp"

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

class Dory2;

namespace dory2_batch {

/// \brief DORY2_BATCH: requested slots (1 = off, clamped to 1..8)
int requested_slots();

/// \brief One chat request in the Dory2 continuous batcher.
struct job {
    // ---- written by request thread before submit(), read-only afterwards ----
    std::vector<int> tokens;
    int max_prefill_len = 0;
    int length_limit = 0;
    Sampler sampler;
    std::function<bool()> is_cancelled = [] { return false; };
    std::atomic<bool> abandoned{false};

    // ---- written by NPU thread under `mutex` ----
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

/// \brief Engine adapter wrapping dory2_npu_batch_api (or serial 1-slot fallback).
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

/// \brief Thread pool running fn(0..n-1) across calling thread + helper threads.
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
    unsigned csr_ = 0;
    bool stop_ = false;
};

/// \brief One batcher per loaded Dory2 model with DORY2_BATCH >= 2; owns the NPU worker thread.
class batcher {
public:
    batcher(Dory2& model, int slots, std::function<void()> on_open, std::function<void(bool cleared)> on_close = nullptr);
    ~batcher();
    batcher(const batcher&) = delete;
    batcher& operator=(const batcher&) = delete;

    int slots() const { return slots_; }
    std::unique_lock<std::mutex> lock_host() { return std::unique_lock<std::mutex>(host_mutex_); }
    bool text(int id, std::string& out) const;
    void submit(std::shared_ptr<job> j);

    struct stats_t {
        long long shots = 0, steps = 0, slot_steps = 0, sessions = 0, spec_steps = 0, spec_tokens = 0;
        double mean_active() const { return steps ? (double)slot_steps / (double)steps : 0.0; }
    };
    stats_t stats() const;

private:
    struct slot_t {
        std::shared_ptr<job> j;
        int next = -1;
        uint32_t total = 0;
        std::chrono::steady_clock::time_point t_decode;
    };
    void loop();
    void open();
    void close();
    void admit(std::shared_ptr<job> j, std::vector<std::shared_ptr<job>>& finished);
    void step(std::vector<std::shared_ptr<job>>& finished);
    buffer<bf16> prefill_range(job& j, const std::vector<int>& tokens);
    int sample(job& j, const bf16* row);
    bool take_token(slot_t& s, int token, std::vector<std::shared_ptr<job>>& finished);
    void finish(slot_t& s, stop_reason_t reason, std::vector<std::shared_ptr<job>>& finished);
    void release(slot_t& s, std::vector<std::shared_ptr<job>>& finished);
    void fail(slot_t& s, std::vector<std::shared_ptr<job>>& finished);
    void fail_job(job& j, int code, bool session_cleared, const std::string& message);
    bool poisoned() const;

    Dory2& model_;
    engine_view engine_;
    int slots_ = 1;
    uint32_t decode_cap_ = 0;
    std::function<void()> on_open_;
    std::function<void(bool)> on_close_;
    std::vector<std::string> text_;
    std::vector<bool> has_text_;
    std::vector<int> user_marker_;
    std::vector<slot_t> slot_;
    int active_ = 0;
    bool open_ = false;

    std::mutex host_mutex_;
    mutable std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::deque<std::shared_ptr<job>> queue_;
    bool stop_ = false;
    stats_t stats_, session_stats_;
    std::unique_ptr<row_pool> sample_pool_;
    std::thread thread_;
};

}  // namespace dory2_batch
