#include "neural/NeuralJobScheduler.h"
#include "core/Log.h"

namespace mnr {

NeuralJobScheduler::~NeuralJobScheduler() {
    Shutdown();
}

void NeuralJobScheduler::Initialize() {
    if (mRunning.load()) return;
    mRunning.store(true);
    mWorker = std::thread(&NeuralJobScheduler::WorkerLoop, this);
    MNR_LOG_INFO("NeuralJobScheduler initialized (async NPU worker thread ready)");
}

void NeuralJobScheduler::Shutdown() {
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if (!mRunning.load()) return;
        mRunning.store(false);
    }
    mCvWake.notify_all();
    if (mWorker.joinable()) {
        mWorker.join();
    }
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mHighQueue.clear();
        mLowQueue.clear();
        mPendingTokens.clear();
    }
    mCvDone.notify_all();
}

uint64_t NeuralJobScheduler::Submit(std::function<void()> fn, NeuralJobPriority priority) {
    uint64_t tok = 0;
    bool runSync = false;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if (!mRunning.load()) {
            runSync = true;
        } else {
            tok = mNextToken++;
            mPendingTokens.insert(tok);
            if (priority == NeuralJobPriority::High) {
                mHighQueue.push_back({tok, std::move(fn)});
            } else {
                mLowQueue.push_back({tok, std::move(fn)});
            }
        }
    }
    if (runSync) {
        if (fn) fn();
        return 0;
    }
    mCvWake.notify_one();
    return tok;
}

void NeuralJobScheduler::WaitJob(uint64_t token) {
    if (token == 0) return;
    std::unique_lock<std::mutex> lock(mMutex);
    // Strictly wait until token is erased by WorkerLoop (or Shutdown cleared it after joining worker)
    // so callers capturing stack locals by reference can NEVER experience early-wakeup UAF!
    mCvDone.wait(lock, [&]() {
        return mPendingTokens.find(token) == mPendingTokens.end();
    });
}

void NeuralJobScheduler::FlushAll() {
    std::unique_lock<std::mutex> lock(mMutex);
    mCvDone.wait(lock, [&]() { return mPendingTokens.empty(); });
}

void NeuralJobScheduler::WorkerLoop() {
    while (true) {
        Job job{};
        {
            std::unique_lock<std::mutex> lock(mMutex);
            mCvWake.wait(lock, [&]() {
                return !mHighQueue.empty() || !mLowQueue.empty() || !mRunning.load();
            });
            if (!mRunning.load() && mHighQueue.empty() && mLowQueue.empty()) break;
            if (!mHighQueue.empty()) {
                job = std::move(mHighQueue.front());
                mHighQueue.pop_front();
            } else {
                job = std::move(mLowQueue.front());
                mLowQueue.pop_front();
            }
        }
        if (job.fn) {
            job.fn();
        }
        {
            std::lock_guard<std::mutex> lock(mMutex);
            mPendingTokens.erase(job.token);
        }
        mCvDone.notify_all();
    }
}

} // namespace mnr
