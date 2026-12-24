#pragma once

#include <array>
#include <chrono>

namespace mnr {

class FrameTimer {
public:
    FrameTimer() {
        mLast = Clock::now();
    }

    float Tick() {
        auto now = Clock::now();
        std::chrono::duration<float> dt = now - mLast;
        mLast = now;
        mLastDeltaSec = dt.count();
        if (mLastDeltaSec > 0.25f) mLastDeltaSec = 0.25f;

        mHistory[mCursor] = mLastDeltaSec * 1000.0f;
        mCursor = (mCursor + 1) % kWindow;
        if (mCount < kWindow) ++mCount;
        return mLastDeltaSec;
    }

    float GetDeltaSeconds() const { return mLastDeltaSec; }

    float GetAvgFrameMs() const {
        if (mCount == 0) return 0.0f;
        float sum = 0.0f;
        for (size_t i = 0; i < mCount; ++i) sum += mHistory[i];
        return sum / static_cast<float>(mCount);
    }

    float GetFps() const {
        float avg = GetAvgFrameMs();
        return avg > 0.001f ? (1000.0f / avg) : 0.0f;
    }

private:
    using Clock = std::chrono::steady_clock;
    static constexpr size_t kWindow = 60;
    Clock::time_point mLast;
    float mLastDeltaSec = 1.0f / 60.0f;
    std::array<float, kWindow> mHistory{};
    size_t mCursor = 0;
    size_t mCount = 0;
};

} // namespace mnr
