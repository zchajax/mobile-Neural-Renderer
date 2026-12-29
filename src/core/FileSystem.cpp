#include "core/FileSystem.h"
#include "core/Log.h"

#include <cstdio>
#include <cstring>
#include <fstream>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <direct.h>
#include <sys/stat.h>
#else
#include <sys/stat.h>
#include <sys/types.h>
#endif

#if defined(MNR_PLATFORM_ANDROID)
#include <android/asset_manager.h>
#endif

namespace mnr {

namespace {
std::string gBaseDir = ".";
std::string gWritableDir = ".";
#if defined(MNR_PLATFORM_ANDROID)
AAssetManager* gAssetManager = nullptr;
#endif

bool TryReadHostFile(const std::string& fullPath, std::vector<uint8_t>& outData) {
    std::ifstream file(fullPath, std::ios::binary | std::ios::ate);
    if (!file.is_open()) return false;
    std::streamsize sz = file.tellg();
    if (sz < 0) return false;
    outData.resize(static_cast<size_t>(sz));
    file.seekg(0, std::ios::beg);
    if (sz > 0 && !file.read(reinterpret_cast<char*>(outData.data()), sz)) {
        return false;
    }
    return true;
}
} // namespace

void FileSystem::SetBaseDir(const std::string& dir) { gBaseDir = dir; }
const std::string& FileSystem::GetBaseDir() { return gBaseDir; }
void FileSystem::SetWritableDir(const std::string& dir) { gWritableDir = dir; }
const std::string& FileSystem::GetWritableDir() { return gWritableDir; }

#if defined(MNR_PLATFORM_ANDROID)
void FileSystem::SetAndroidAssetManager(AAssetManager* mgr) { gAssetManager = mgr; }
#endif

std::string FileSystem::JoinPath(const std::string& a, const std::string& b) {
    if (a.empty()) return b;
    if (b.empty()) return a;
    char last = a.back();
    if (last == '/' || last == '\\') return a + b;
    return a + "/" + b;
}

bool FileSystem::ReadBinary(const std::string& path, std::vector<uint8_t>& outData) {
    // 1. Direct path (absolute or relative to CWD)
    if (TryReadHostFile(path, outData)) return true;

    // 2. Relative to baseDir (executable dir / iOS bundle dir)
    if (!gBaseDir.empty()) {
        if (TryReadHostFile(JoinPath(gBaseDir, path), outData)) return true;
    }

    // 3. Relative to writableDir (pushed weights/assets on mobile)
    if (!gWritableDir.empty() && gWritableDir != gBaseDir) {
        if (TryReadHostFile(JoinPath(gWritableDir, path), outData)) return true;
    }

#if defined(MNR_PLATFORM_ANDROID)
    if (gAssetManager) {
        AAsset* asset = AAssetManager_open(gAssetManager, path.c_str(), AASSET_MODE_BUFFER);
        if (asset) {
            const off_t len = AAsset_getLength(asset);
            if (len < 0) {
                AAsset_close(asset);
                outData.clear();
                return false;
            }
            const size_t totalBytes = static_cast<size_t>(len);
            outData.resize(totalBytes);
            bool ok = true;
            if (totalBytes > 0) {
                if (const void* mapped = AAsset_getBuffer(asset)) {
                    std::memcpy(outData.data(), mapped, totalBytes);
                } else {
                    size_t readTotal = 0;
                    while (readTotal < totalBytes) {
                        const int n = AAsset_read(asset, outData.data() + readTotal, totalBytes - readTotal);
                        if (n <= 0) {
                            ok = false;
                            break;
                        }
                        readTotal += static_cast<size_t>(n);
                    }
                }
            }
            AAsset_close(asset);
            if (!ok) {
                outData.clear();
                return false;
            }
            return true;
        }
    }
#endif

    return false;
}

bool FileSystem::WriteBinary(const std::string& path, const void* data, size_t sizeBytes) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file.is_open()) {
        MNR_LOG_ERROR("Failed to open file for writing: %s", path.c_str());
        return false;
    }
    if (sizeBytes > 0) {
        file.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(sizeBytes));
    }
    return file.good();
}

bool FileSystem::WriteText(const std::string& path, const std::string& text) {
    return WriteBinary(path, text.data(), text.size());
}

bool FileSystem::WriteBinaryAtomic(const std::string& path, const void* data, size_t sizeBytes) {
    const std::string tmpPath = path + ".tmp";
    if (!WriteBinary(tmpPath, data, sizeBytes)) {
        std::remove(tmpPath.c_str());
        return false;
    }
#if defined(_WIN32)
    if (!MoveFileExA(tmpPath.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        MNR_LOG_ERROR("Atomic MoveFileExA failed (err=%lu): %s -> %s",
                      static_cast<unsigned long>(GetLastError()), tmpPath.c_str(), path.c_str());
        std::remove(tmpPath.c_str());
        return false;
    }
#else
    if (std::rename(tmpPath.c_str(), path.c_str()) != 0) {
        MNR_LOG_ERROR("Atomic rename failed: %s -> %s", tmpPath.c_str(), path.c_str());
        std::remove(tmpPath.c_str());
        return false;
    }
#endif
    return true;
}

bool FileSystem::WriteTextAtomic(const std::string& path, const std::string& text) {
    return WriteBinaryAtomic(path, text.data(), text.size());
}

bool FileSystem::EnsureDirectory(const std::string& dirPath) {
    if (dirPath.empty()) return false;
    std::string current;
    current.reserve(dirPath.size());
    for (size_t i = 0; i < dirPath.size(); ++i) {
        char c = dirPath[i];
        current.push_back(c);
        bool isSep = (c == '/' || c == '\\');
        bool isLast = (i + 1 == dirPath.size());
        if ((isSep || isLast) && !current.empty()) {
            // Skip Windows drive letter like "E:" or "E:/"
            if (current.size() <= 3 && current.size() >= 2 && current[1] == ':') {
                continue;
            }
#if defined(_WIN32)
            _mkdir(current.c_str());
#else
            mkdir(current.c_str(), 0755);
#endif
        }
    }
    return true;
}

} // namespace mnr
