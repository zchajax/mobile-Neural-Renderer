#pragma once

#include "neural/NeuralBackend.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mnr {

struct ModelBundleGoldenSpec {
    bool present = false;
    std::vector<std::string> inputPaths;   // Resolved paths to FP64 (.bin) golden input tensors
    std::vector<std::string> outputPaths;  // Resolved paths to FP64 (.bin) golden reference output tensors
    double maxAbsErr = 1e-3;
    double minPsnrDb = 50.0;
};

// Self-describing multi-backend neural model bundle (manifest.json + artifacts + SHA-256 + optional FP64 golden vectors)
struct ModelBundle {
    uint32_t schemaVersion = 1;
    std::string id;
    std::string bundleDir;

    std::string onnxPath;
    std::string onnxSha256;
    std::string mnrwPath;
    std::string mnrwSha256;
    std::string qnnBinPath;
    std::string qnnSha256;
    std::string mtkPath;
    std::string mtkSha256;
    std::string coreMlPath;
    std::string coreMlSha256;

    std::vector<NeuralTensorDesc> inputs;
    std::vector<NeuralTensorDesc> outputs;
    ModelBundleGoldenSpec golden;

    NeuralModelPackage ToModelPackage() const;
};

// FIPS 180-4 SHA-256 helpers (zero external crypto dependencies)
std::string ComputeSha256Hex(const uint8_t* data, size_t byteLen);
bool VerifyFileSha256(const std::string& filePath,
                      const std::string& expectedHex,
                      std::string& outActualHex,
                      std::string& outError);

// Safe relative path check (rejects '..', absolute paths, drive letters, and control characters)
bool IsSafeBundleRelativePath(const std::string& relPath);

// Parse manifest.json text into ModelBundle (pure CPU, unit-testable without disk I/O)
bool ParseModelBundleManifestJson(const std::string& jsonText,
                                  const std::string& bundleDir,
                                  ModelBundle& outBundle,
                                  std::string& outError);

// Load a ModelBundle from a directory containing manifest.json or a direct manifest.json path.
// When verifyHashes == true, verifies SHA-256 of every declared artifact that carries a *_sha256 field.
bool LoadModelBundle(const std::string& bundlePath,
                     ModelBundle& outBundle,
                     std::string& outError,
                     bool verifyHashes = true);

// End-to-end verification of a ModelBundle: SHA-256 integrity + multi-tensor INeuralRuntime::InferNamedSync
// checked against FP64 golden vectors (--model-self-test <bundle_path>).
bool RunModelBundleSelfTest(const std::string& bundlePath,
                            NeuralBackendKind preference = NeuralBackendKind::Auto,
                            std::string* outReport = nullptr);

} // namespace mnr
