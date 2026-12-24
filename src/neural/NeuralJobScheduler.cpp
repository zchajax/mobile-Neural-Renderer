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
    if (!mRunning.load()) return;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mRunning.store(false);
    }
    mCvWake.notify_all();
    if (mWorker.joinable()) {
        mWorker.join();
    }
    std::lock_guard<std::mutex> lock(mMutex);
    mQueue.clear();
}

uint64_t NeuralJobScheduler::Submit(std::function<void()> fn) {
    if (!mRunning.load()) {
        if (fn) fn();
        return 0;
    }
    uint64_t tok = 0;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        tok = mNextToken++;
        mQueue.push_back({tok, std::move(fn)});
    }
    mCvWake.notify_one();
    return tok;
}

void NeuralJobScheduler::WaitJob(uint64_t token) {
    if (token == 0 || !mRunning.load()) return;
    std::unique_lock<std::mutex> lock(mMutex);
    mCvDone.wait(lock, [&]() { return mCompletedToken >= token || !mRunning.load(); });
}

void NeuralJobScheduler::FlushAll() {
    if (!mRunning.load()) return;
    uint64_t lastTok = 0;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        lastTok = (mNextToken > 1) ? (mNextToken - 1) : 0;
    }
    if (lastTok > 0) {
        WaitJob(lastTok);
    }
}

void NeuralJobScheduler::WorkerLoop() {
    while (true) {
        Job job{};
        {
            std::unique_lock<std::mutex> lock(mMutex);
            mCvWake.wait(lock, [&]() { return !mQueue.empty() || !mRunning.load(); });
            if (!mRunning.load() && mQueue.empty()) break;
            job = std::move(mQueue.front());
            mQueue.pop_front();
        }
        if (job.fn) {
            job.fn();
        }
        {
            std::lock_guard<std::mutex> lock(mMutex);
            if (job.token > mCompletedToken) {
                mCompletedToken = job.token;
            }
        }
        mCvDone.notify_all();
    }
}

} // namespace mnr
