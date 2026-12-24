#include "core/Log.h"

#include <cstdio>
#include <vector>

#if defined(MNR_PLATFORM_ANDROID)
#include <android/log.h>
#endif

namespace mnr {

void LogMessageV(LogLevel level, const char* fmt, va_list args) {
    va_list argsCopy;
    va_copy(argsCopy, args);
    int len = std::vsnprintf(nullptr, 0, fmt, argsCopy);
    va_end(argsCopy);
    if (len < 0) return;

    std::vector<char> buf(static_cast<size_t>(len) + 1);
    std::vsnprintf(buf.data(), buf.size(), fmt, args);

#if defined(MNR_PLATFORM_ANDROID)
    int prio = ANDROID_LOG_INFO;
    if (level == LogLevel::Warn) prio = ANDROID_LOG_WARN;
    else if (level == LogLevel::Error) prio = ANDROID_LOG_ERROR;
    __android_log_print(prio, "MNR", "%s", buf.data());
#else
    const char* tag = "[MNR][INFO] ";
    FILE* stream = stdout;
    if (level == LogLevel::Warn) {
        tag = "[MNR][WARN] ";
    } else if (level == LogLevel::Error) {
        tag = "[MNR][ERROR] ";
        stream = stderr;
    }
    std::fprintf(stream, "%s%s\n", tag, buf.data());
    std::fflush(stream);
#endif
}

void LogMessage(LogLevel level, const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    LogMessageV(level, fmt, args);
    va_end(args);
}

} // namespace mnr
