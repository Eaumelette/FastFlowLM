// Copyright (c) 2026 dory2-flm contributors.
// Passive low-CPU worker pool (zero busy-wait spinning) replacing MSVC OpenMP (vcomp140.dll).
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace dory2_pool {

inline bool use_low_priority() {
    static const bool v = [] {
        const char* e = std::getenv("DORY2_CPU_LOW_PRIO");
        return (e != nullptr && e[0] != '\0' && std::atoi(e) != 0);
    }();
    return v;
}

inline void set_worker_low_priority() {
#ifdef _WIN32
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
}

inline int hw_threads() {
    unsigned n = std::thread::hardware_concurrency();
    return n > 0 ? (int)n : 4;
}

inline int infer_threads() {
    static const int n = [] {
        const char* e = std::getenv("DORY2_CPU_THREADS");
        const int hw = hw_threads();
        if (e != nullptr && e[0] != '\0') {
            const int v = std::atoi(e);
            return std::max(1, std::min(v, hw));
        }
        return std::max(1, std::min(4, hw));
    }();
    return n;
}

class PassivePool {
public:
    explicit PassivePool(int total_threads, bool low_priority = false)
        : total_(std::max(1, total_threads)), low_priority_(low_priority) {
        const int helpers = total_ - 1;
        workers_.reserve((size_t)helpers);
        for (int i = 0; i < helpers; ++i) {
            workers_.emplace_back([this, wid = i + 1] { worker_loop(wid); });
        }
    }

    ~PassivePool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_start_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    PassivePool(const PassivePool&) = delete;
    PassivePool& operator=(const PassivePool&) = delete;

    int num_threads() const { return total_; }

    template <typename Fn>
    void parallel_for(int n, const Fn& fn) {
        if (n <= 0) return;
        const int t = std::min(n, total_);
        if (t <= 1) {
            for (int i = 0; i < n; ++i) fn(i);
            return;
        }
        auto thunk = [](const void* ctx, int beg, int end) {
            const Fn& f = *static_cast<const Fn*>(ctx);
            for (int i = beg; i < end; ++i) f(i);
        };
        const int active_helpers = t - 1;
        const int chunk = (n + t - 1) / t;
        {
            std::lock_guard<std::mutex> lk(mu_);
            thunk_ = thunk;
            ctx_ = &fn;
            n_ = n;
            chunk_ = chunk;
            active_helpers_ = active_helpers;
            remaining_.store(active_helpers, std::memory_order_relaxed);
            ++gen_;
        }
        cv_start_.notify_all();
        // Calling thread executes chunk 0
        const int end0 = std::min(n, chunk);
        for (int i = 0; i < end0; ++i) fn(i);
        // Fast-path if helpers already finished; otherwise sleep passively (ZERO spin-waiting!)
        if (remaining_.load(std::memory_order_acquire) != 0) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [this] { return remaining_.load(std::memory_order_acquire) == 0; });
        }
        ctx_ = nullptr;
        thunk_ = nullptr;
    }

private:
    using ThunkFn = void (*)(const void*, int, int);

    void worker_loop(int wid) {
        if (low_priority_) set_worker_low_priority();
        unsigned seen = 0;
        while (true) {
            ThunkFn thunk = nullptr;
            const void* ctx = nullptr;
            int n = 0, chunk = 0, active_helpers = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [this, seen] { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
                active_helpers = active_helpers_;
                if (wid > active_helpers || thunk_ == nullptr) continue;
                thunk = thunk_;
                ctx = ctx_;
                n = n_;
                chunk = chunk_;
            }
            const int beg = wid * chunk;
            const int end = std::min(n, beg + chunk);
            if (beg < end) thunk(ctx, beg, end);
            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(mu_);
                cv_done_.notify_one();
            }
        }
    }

    int total_ = 1;
    bool low_priority_ = false;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    ThunkFn thunk_ = nullptr;
    const void* ctx_ = nullptr;
    int n_ = 0;
    int chunk_ = 0;
    int active_helpers_ = 0;
    std::atomic<int> remaining_{0};
    unsigned gen_ = 0;
    bool stop_ = false;
};

inline PassivePool& global_infer_pool() {
    static PassivePool pool(infer_threads(), use_low_priority());
    return pool;
}

template <typename Fn>
inline void parallel_for(int n, const Fn& fn, bool do_par = true) {
    if (n <= 0) return;
    if (!do_par || n <= 1 || infer_threads() <= 1) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    global_infer_pool().parallel_for(n, fn);
}

// Transient pool used only during load_weights() so Q4_K packing stays fast, then joins cleanly.
template <typename Fn>
inline void load_parallel_for(int n, const Fn& fn) {
    if (n <= 0) return;
    const int threads = std::max(1, std::min(8, hw_threads()));
    if (threads <= 1 || n <= 1) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    PassivePool pool(threads, /*low_priority=*/false);
    pool.parallel_for(n, fn);
}

}  // namespace dory2_pool
