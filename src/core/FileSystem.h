#pragma once

#include <cstdint>
#include <string>
#include <vector>

#if defined(MNR_PLATFORM_ANDROID)
struct AAssetManager;
#endif

namespace mnr {

class FileSystem {
public:
    static void SetBaseDir(const std::string& dir);
    static const std::string& GetBaseDir();
    static void SetWritableDir(const std::string& dir);
    static const std::string& GetWritableDir();

#if defined(MNR_PLATFORM_ANDROID)
    static void SetAndroidAssetManager(AAssetManager* mgr);
#endif

    // Reads asset or filesystem path; searches absolute path, baseDir/rel, cwd/rel, and Android assets
    static bool ReadBinary(const std::string& path, std::vector<uint8_t>& outData);
    static bool WriteBinary(const std::string& path, const void* data, size_t sizeBytes);
    static bool WriteText(const std::string& path, const std::string& text);
    static bool WriteBinaryAtomic(const std::string& path, const void* data, size_t sizeBytes);
    static bool WriteTextAtomic(const std::string& path, const std::string& text);
    static bool EnsureDirectory(const std::string& dirPath);
    static std::string JoinPath(const std::string& a, const std::string& b);
};

} // namespace mnr
