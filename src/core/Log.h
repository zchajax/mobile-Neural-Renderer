#pragma once

#include <cstdarg>

namespace mnr {

enum class LogLevel {
    Info,
    Warn,
    Error
};

void LogMessage(LogLevel level, const char* fmt, ...);

inline void LogInfo(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    // Forward via helper
    extern void LogMessageV(LogLevel level, const char* fmt, va_list args);
    LogMessageV(LogLevel::Info, fmt, args);
    va_end(args);
}

inline void LogWarn(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    extern void LogMessageV(LogLevel level, const char* fmt, va_list args);
    LogMessageV(LogLevel::Warn, fmt, args);
    va_end(args);
}

inline void LogError(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    extern void LogMessageV(LogLevel level, const char* fmt, va_list args);
    LogMessageV(LogLevel::Error, fmt, args);
    va_end(args);
}

} // namespace mnr

#define MNR_LOG_INFO(...)  mnr::LogInfo(__VA_ARGS__)
#define MNR_LOG_WARN(...)  mnr::LogWarn(__VA_ARGS__)
#define MNR_LOG_ERROR(...) mnr::LogError(__VA_ARGS__)
