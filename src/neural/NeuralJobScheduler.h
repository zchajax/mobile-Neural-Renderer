#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <unordered_set>

namespace mnr {

enum class NeuralJobPriority : uint8_t {
    High = 0, // Real-time per-frame workloads (e.g., Neural GI) — always preempts background queue
    Low = 1   // Background streaming workloads (e.g., NTC tile decode) — never starves per-frame GI
};

// Lightweight dedicated background worker thread for Async Pipelined NPU inference.
// Completely decoupled from Vulkan command buffers so GPU & NPU execute in parallel.
class NeuralJobScheduler {
public:
    NeuralJobScheduler() = default;
    ~NeuralJobScheduler();

    NeuralJobScheduler(const NeuralJobScheduler&) = delete;
    NeuralJobScheduler& operator=(const NeuralJobScheduler&) = delete;

    void Initialize();
    void Shutdown();

    // Queue an asynchronous NPU inference job with optional priority.
    // Returns a monotonic job token that can be awaited with WaitJob().
    uint64_t Submit(std::function<void()> fn, NeuralJobPriority priority = NeuralJobPriority::High);

    // Block until a previously submitted job token completes (returns immediately if already finished).
    void WaitJob(uint64_t token);

    // Drain all queued/running NPU jobs (called on resize, scene switch, or shutdown).
    void FlushAll();

    bool IsRunning() const { return mRunning.load(); }

private:
    struct Job {
        uint64_t token = 0;
        std::function<void()> fn;
    };

    void WorkerLoop();

    std::thread mWorker;
    std::mutex mMutex;
    std::condition_variable mCvWake;
    std::condition_variable mCvDone;
    std::deque<Job> mHighQueue;
    std::deque<Job> mLowQueue;
    std::unordered_set<uint64_t> mPendingTokens;
    uint64_t mNextToken = 1;
    std::atomic<bool> mRunning{false};
};

} // namespace mnr
