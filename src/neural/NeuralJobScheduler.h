#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>

namespace mnr {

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

    // Queue an asynchronous NPU inference job associated with ping-pong slotIndex.
    // Returns a monotonic job token that can be awaited with WaitJob().
    uint64_t Submit(std::function<void()> fn);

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
    std::deque<Job> mQueue;
    uint64_t mNextToken = 1;
    uint64_t mCompletedToken = 0;
    std::atomic<bool> mRunning{false};
};

} // namespace mnr
