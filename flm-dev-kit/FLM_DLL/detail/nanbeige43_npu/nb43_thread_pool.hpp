// Copyright (c) 2026 nanbeige43-flm contributors.
// Passive low-CPU worker pool (zero spin-wait, zero OpenMP / VCOMP140.DLL).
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

namespace nb43_pool {

inline bool use_low_priority() {
    static const bool v = [] {
        const char* e = std::getenv("NB43_CPU_LOW_PRIO");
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
        const char* e = std::getenv("NB43_CPU_THREADS");
        const int hw = hw_threads();
        if (e != nullptr && e[0] != '\0') {
            return std::max(1, std::min(std::atoi(e), hw));
        }
        return std::max(1, std::min(8, hw));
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
        const int end0 = std::min(n, chunk);
        for (int i = 0; i < end0; ++i) fn(i);
        if (remaining_.load(std::memory_order_acquire) != 0) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [this] { return remaining_.load(std::memory_order_acquire) == 0; });
        }
        ctx_ = nullptr;
        thunk_ = nullptr;
    }

private:
    void worker_loop(int wid) {
        if (low_priority_) set_worker_low_priority();
        uint64_t seen_gen = 0;
        for (;;) {
            void (*fn)(const void*, int, int) = nullptr;
            const void* ctx = nullptr;
            int n = 0, chunk = 0, active = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&] { return stop_ || gen_ != seen_gen; });
                if (stop_) return;
                seen_gen = gen_;
                fn = thunk_;
                ctx = ctx_;
                n = n_;
                chunk = chunk_;
                active = active_helpers_;
            }
            if (wid <= active) {
                const int beg = wid * chunk;
                const int end = std::min(n, beg + chunk);
                if (beg < end) fn(ctx, beg, end);
                if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> lk(mu_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    int total_ = 1;
    bool low_priority_ = false;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::atomic<int> remaining_{0};
    void (*thunk_)(const void*, int, int) = nullptr;
    const void* ctx_ = nullptr;
    int n_ = 0;
    int chunk_ = 0;
    int active_helpers_ = 0;
    uint64_t gen_ = 0;
    bool stop_ = false;
};

inline PassivePool& global_pool() {
    static PassivePool pool(infer_threads(), use_low_priority());
    return pool;
}

template <typename Fn>
inline void parallel_for(int n, const Fn& fn, bool do_par = true) {
    if (!do_par || n <= 1 || global_pool().num_threads() <= 1) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    global_pool().parallel_for(n, fn);
}

}  // namespace nb43_pool
