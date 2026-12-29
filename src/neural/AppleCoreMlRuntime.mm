#include "neural/AppleCoreMlRuntime.h"
#include "core/FileSystem.h"
#include "core/Log.h"

#if defined(MNR_PLATFORM_IOS) && defined(MNR_ENABLE_COREML) && MNR_ENABLE_COREML

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace mnr {

namespace {

NSString* ToNSString(const std::string& s) {
    return [NSString stringWithUTF8String:s.c_str()];
}

std::string FromNSError(NSError* err) {
    if (!err) return "Unknown CoreML error";
    NSString* desc = [err localizedDescription];
    return desc ? std::string([desc UTF8String]) : "Unknown CoreML error";
}

bool IsFp16MultiArrayType(MLMultiArrayDataType t) {
    if (@available(iOS 16.0, *)) {
        return t == MLMultiArrayDataTypeFloat16;
    }
    return false;
}

MLMultiArray* WrapZeroCopyArray(void* dataPtr,
                                const std::array<int64_t, 4>& shape,
                                bool useFp16,
                                NSError** outErr) {
    if (!dataPtr) return nil;
    NSArray<NSNumber*>* nsShape = @[
        @(shape[0]), @(shape[1]), @(shape[2]), @(shape[3])
    ];
    const int64_t s3 = 1;
    const int64_t s2 = shape[3];
    const int64_t s1 = shape[2] * shape[3];
    const int64_t s0 = shape[1] * s1;
    NSArray<NSNumber*>* nsStrides = @[@(s0), @(s1), @(s2), @(s3)];

    MLMultiArrayDataType dtype = MLMultiArrayDataTypeFloat32;
    if (useFp16) {
        if (@available(iOS 16.0, *)) {
            dtype = MLMultiArrayDataTypeFloat16;
        } else {
            return nil;
        }
    }

    return [[MLMultiArray alloc] initWithDataPointer:dataPtr
                                               shape:nsShape
                                            dataType:dtype
                                             strides:nsStrides
                                         deallocator:^(void* /*bytes*/) {}
                                               error:outErr];
}

// Allocate & convert an input MLMultiArray when caller dtype differs from the CoreML model's native input dtype
MLMultiArray* BuildConvertedInputArray(const void* srcPtr,
                                       const NeuralTensorDesc& srcDesc,
                                       bool dstFp16,
                                       NSError** outErr) {
    const auto& sh = srcDesc.shape;
    NSArray<NSNumber*>* nsShape = @[@(sh[0]), @(sh[1]), @(sh[2]), @(sh[3])];
    MLMultiArrayDataType dtype = MLMultiArrayDataTypeFloat32;
    if (dstFp16) {
        if (@available(iOS 16.0, *)) {
            dtype = MLMultiArrayDataTypeFloat16;
        } else {
            return nil;
        }
    }
    MLMultiArray* arr = [[MLMultiArray alloc] initWithShape:nsShape dataType:dtype error:outErr];
    if (!arr || !arr.dataPointer) return nil;

    const int64_t C = sh[1], H = sh[2], W = sh[3];
    const int64_t s1 = (arr.strides.count >= 4) ? arr.strides[1].longLongValue : (H * W);
    const int64_t s2 = (arr.strides.count >= 4) ? arr.strides[2].longLongValue : W;
    const int64_t s3 = (arr.strides.count >= 4) ? arr.strides[3].longLongValue : 1;
    const bool srcFp16 = (srcDesc.dtype == NeuralDType::Float16);

    for (int64_t c = 0; c < C; ++c) {
        for (int64_t y = 0; y < H; ++y) {
            for (int64_t x = 0; x < W; ++x) {
                const size_t srcIdx = static_cast<size_t>((c * H + y) * W + x);
                const size_t dstIdx = static_cast<size_t>(c * s1 + y * s2 + x * s3);
                float v = srcFp16 ? static_cast<float>(static_cast<const __fp16*>(srcPtr)[srcIdx])
                                  : static_cast<const float*>(srcPtr)[srcIdx];
                if (!std::isfinite(v)) v = 0.0f;
                if (dstFp16) {
                    static_cast<__fp16*>(arr.dataPointer)[dstIdx] = static_cast<__fp16>(std::clamp(v, -65000.0f, 65000.0f));
                } else {
                    static_cast<float*>(arr.dataPointer)[dstIdx] = v;
                }
            }
        }
    }
    return arr;
}

// Stride-aware & dtype-safe copy from CoreML output MLMultiArray -> caller buffer (handles ANE row padding &
// silent outputBackings fallback on iOS 16+ without ever over-reading or misinterpreting FP16 vs FP32!)
bool CopyMultiArrayToBuffer(MLMultiArray* srcArr,
                            void* dstPtr,
                            size_t dstByteSize,
                            const NeuralTensorDesc& dstDesc,
                            std::string& outError) {
    if (!srcArr || !srcArr.dataPointer || !dstPtr) {
        outError = "Null CoreML output MLMultiArray or destination buffer";
        return false;
    }
    if (dstDesc.layout != NeuralTensorLayout::NCHW) {
        outError = "CoreML output copy requires NCHW destination layout";
        return false;
    }
    const auto& sh = dstDesc.shape;
    const int64_t C = sh[1], H = sh[2], W = sh[3];
    if (C <= 0 || H <= 0 || W <= 0) {
        outError = "Invalid CoreML output shape";
        return false;
    }
    const bool srcFp16 = IsFp16MultiArrayType(srcArr.dataType);
    const bool srcFp32 = (srcArr.dataType == MLMultiArrayDataTypeFloat32);
    if (!srcFp16 && !srcFp32) {
        outError = "Unsupported CoreML output MLMultiArrayDataType";
        return false;
    }
    const bool dstFp16 = (dstDesc.dtype == NeuralDType::Float16);
    const size_t elemCount = static_cast<size_t>(C * H * W);
    if (static_cast<size_t>(srcArr.count) < elemCount) {
        outError = "CoreML output MLMultiArray has fewer elements than expected tensor shape";
        return false;
    }
    const size_t neededBytes = elemCount * (dstFp16 ? sizeof(__fp16) : sizeof(float));
    if (dstByteSize < neededBytes) {
        outError = "Destination buffer too small for CoreML output";
        return false;
    }

    const int64_t s1 = (srcArr.strides.count >= 4) ? srcArr.strides[1].longLongValue : (H * W);
    const int64_t s2 = (srcArr.strides.count >= 4) ? srcArr.strides[2].longLongValue : W;
    const int64_t s3 = (srcArr.strides.count >= 4) ? srcArr.strides[3].longLongValue : 1;

    // Fast path: compact contiguous NCHW and matching dtype
    if (srcFp16 == dstFp16 && s3 == 1 && s2 == W && s1 == H * W) {
        std::memcpy(dstPtr, srcArr.dataPointer, neededBytes);
        return true;
    }

    const bool clampNonNeg = (C == 3); // Neural GI irradiance is non-negative; Mobile NTC (C=8) is signed!
    for (int64_t c = 0; c < C; ++c) {
        for (int64_t y = 0; y < H; ++y) {
            for (int64_t x = 0; x < W; ++x) {
                const size_t srcIdx = static_cast<size_t>(c * s1 + y * s2 + x * s3);
                const size_t dstIdx = static_cast<size_t>((c * H + y) * W + x);
                float v = srcFp16 ? static_cast<float>(static_cast<const __fp16*>(srcArr.dataPointer)[srcIdx])
                                  : static_cast<const float*>(srcArr.dataPointer)[srcIdx];
                if (!std::isfinite(v) || (clampNonNeg && v < 0.0f)) v = 0.0f;
                if (dstFp16) {
                    static_cast<__fp16*>(dstPtr)[dstIdx] = static_cast<__fp16>(std::clamp(v, -65000.0f, 65000.0f));
                } else {
                    static_cast<float*>(dstPtr)[dstIdx] = v;
                }
            }
        }
    }
    return true;
}

} // namespace

struct AppleCoreMlAneRuntime::Impl {
    struct ZeroCopySlot {
        void* inPtr = nullptr;
        void* outPtr = nullptr;
        MLMultiArray* inArray = nil;
        MLMultiArray* outArray = nil;
        MLDictionaryFeatureProvider* inProvider = nil;
        MLPredictionOptions* predOptions = nil;
    };

    std::mutex mutex;
    mutable std::mutex detailMutex;
    bool loaded = false;
    bool inUseFp16 = false;
    bool outUseFp16 = false;
    bool supportsOutputBackings = false;
    bool outputBackingHonored = false;
    bool zeroCopyBound = false;
    bool loggedFirstInfer = false;
    MLModel* model = nil;
    NSString* inputName = nil;
    NSString* outputName = nil;
    std::array<int64_t, 4> expectedInShape{0, 0, 0, 0};
    std::array<int64_t, 4> expectedOutShape{0, 0, 0, 0};
    std::vector<ZeroCopySlot> slots;
    std::string activeDeviceDetail;

    void RefreshDetailLocked() {
        std::string d = std::string("Apple CoreML [MLComputeUnitsAll: ANE/GPU/CPU] (") +
                        (inUseFp16 ? "FP16" : "FP32") + "->" + (outUseFp16 ? "FP16" : "FP32") + " NCHW" +
                        (zeroCopyBound
                             ? (outputBackingHonored ? ", Zero-Copy OutputBacking" : ", Zero-Copy Input")
                             : ", Host Copy") +
                        ")";
        std::lock_guard<std::mutex> dLock(detailMutex);
        activeDeviceDetail = std::move(d);
    }

    void ReleaseSlotsLocked() {
        slots.clear();
        zeroCopyBound = false;
        outputBackingHonored = false;
    }

    void ReleaseLocked() {
        ReleaseSlotsLocked();
        model = nil;
        inputName = nil;
        outputName = nil;
        loaded = false;
        inUseFp16 = false;
        outUseFp16 = false;
        loggedFirstInfer = false;
        expectedInShape = {0, 0, 0, 0};
        expectedOutShape = {0, 0, 0, 0};
        std::lock_guard<std::mutex> dLock(detailMutex);
        activeDeviceDetail.clear();
    }
};

AppleCoreMlAneRuntime::AppleCoreMlAneRuntime() : mImpl(std::make_unique<Impl>()) {
    if (@available(iOS 16.0, *)) {
        mImpl->supportsOutputBackings = true;
    }
}

AppleCoreMlAneRuntime::~AppleCoreMlAneRuntime() {
    Unload();
}

bool AppleCoreMlAneRuntime::IsAvailable() const {
    return true;
}

std::string AppleCoreMlAneRuntime::GetUnavailableReason() const {
    return {};
}

std::string AppleCoreMlAneRuntime::GetAvailableDetail() const {
    if (@available(iOS 16.0, *)) {
        return "CoreML (MLComputeUnitsAll, iOS 16+ FP16 Zero-Copy OutputBackings ready)";
    }
    return "CoreML (MLComputeUnitsAll, iOS 15 FP32 Unified Memory ready)";
}

std::string AppleCoreMlAneRuntime::GetActiveDeviceDetail() const {
    if (!mImpl) return {};
    std::lock_guard<std::mutex> dLock(mImpl->detailMutex);
    return mImpl->activeDeviceDetail;
}

bool AppleCoreMlAneRuntime::IsModelLoaded() const {
    if (!mImpl) return false;
    std::lock_guard<std::mutex> lock(mImpl->mutex);
    return mImpl->loaded;
}

bool AppleCoreMlAneRuntime::SupportsDynamicShapes() const {
    // Re-bind zero-copy slot shapes cleanly whenever grid resolution changes
    return false;
}

NeuralTensorSpec AppleCoreMlAneRuntime::GetPreferredInputSpec() const {
    if (!mImpl) return {};
    std::lock_guard<std::mutex> lock(mImpl->mutex);
    if (!mImpl->loaded) return {};
    return {
        mImpl->inUseFp16 ? NeuralDType::Float16 : NeuralDType::Float32,
        NeuralTensorLayout::NCHW,
        true
    };
}

NeuralTensorSpec AppleCoreMlAneRuntime::GetPreferredOutputSpec() const {
    if (!mImpl) return {};
    std::lock_guard<std::mutex> lock(mImpl->mutex);
    if (!mImpl->loaded) return {};
    return {
        mImpl->outUseFp16 ? NeuralDType::Float16 : NeuralDType::Float32,
        NeuralTensorLayout::NCHW,
        true
    };
}

bool AppleCoreMlAneRuntime::SupportsZeroCopyHandles() const {
    if (!mImpl) return false;
    std::lock_guard<std::mutex> lock(mImpl->mutex);
    return mImpl->loaded;
}

bool AppleCoreMlAneRuntime::LoadModel(const NeuralModelPackage& pkg, std::string& outError) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(mImpl->mutex);
        mImpl->ReleaseLocked();

        if (pkg.coreMlPath.empty()) {
            outError = "Model package has empty coreMlPath";
            return false;
        }

        NSFileManager* fm = [NSFileManager defaultManager];
        auto resolveRead = [&](const std::string& rel) -> std::string {
            if (!rel.empty() && rel[0] == '/') return rel;
            const std::string& base = FileSystem::GetBaseDir();
            if (!base.empty()) {
                std::string cand = FileSystem::JoinPath(base, rel);
                if ([fm fileExistsAtPath:ToNSString(cand)]) return cand;
            }
            const std::string& writable = FileSystem::GetWritableDir();
            if (!writable.empty()) {
                std::string cand = FileSystem::JoinPath(writable, rel);
                if ([fm fileExistsAtPath:ToNSString(cand)]) return cand;
            }
            return rel;
        };

        std::string resolvedCompiled = resolveRead(pkg.coreMlPath);
        NSURL* compiledUrl = nil;
        BOOL isDir = NO;

        if ([fm fileExistsAtPath:ToNSString(resolvedCompiled) isDirectory:&isDir] && isDir) {
            compiledUrl = [NSURL fileURLWithPath:ToNSString(resolvedCompiled) isDirectory:YES];
        } else {
            // Check .mlpackage source + timestamp-validated Documents/coreml_cache/
            std::string pkgRel = pkg.coreMlPath;
            const std::string ext = ".mlmodelc";
            if (pkgRel.size() > ext.size() &&
                pkgRel.compare(pkgRel.size() - ext.size(), ext.size(), ext) == 0) {
                pkgRel.replace(pkgRel.size() - ext.size(), ext.size(), ".mlpackage");
            }
            std::string resolvedPkg = resolveRead(pkgRel);
            const bool hasPkg = [fm fileExistsAtPath:ToNSString(resolvedPkg)];

            const std::string& wDir = FileSystem::GetWritableDir();
            std::string cacheDir = wDir.empty() ? "coreml_cache" : FileSystem::JoinPath(wDir, "coreml_cache");
            std::string cachePath = FileSystem::JoinPath(cacheDir, pkg.featureId + ".mlmodelc");

            bool cacheFresh = false;
            if ([fm fileExistsAtPath:ToNSString(cachePath) isDirectory:&isDir] && isDir) {
                cacheFresh = true;
                if (hasPkg) {
                    NSDictionary* srcAttr = [fm attributesOfItemAtPath:ToNSString(resolvedPkg) error:nil];
                    NSDictionary* dstAttr = [fm attributesOfItemAtPath:ToNSString(cachePath) error:nil];
                    NSDate* srcMtime = srcAttr[NSFileModificationDate];
                    NSDate* dstMtime = dstAttr[NSFileModificationDate];
                    if (srcMtime && dstMtime && [srcMtime compare:dstMtime] == NSOrderedDescending) {
                        cacheFresh = false; // Bundled .mlpackage updated -> recompile cache
                    }
                }
            }

            if (cacheFresh) {
                compiledUrl = [NSURL fileURLWithPath:ToNSString(cachePath) isDirectory:YES];
            } else {
                if (!hasPkg) {
                    outError = "CoreML model not found: " + pkg.coreMlPath +
                               " (export .mlpackage with python/export_mobile_npu.py)";
                    return false;
                }
                NSError* compErr = nil;
                NSURL* srcUrl = [NSURL fileURLWithPath:ToNSString(resolvedPkg)];
                NSURL* tmpCompiled = [MLModel compileModelAtURL:srcUrl error:&compErr];
                if (!tmpCompiled) {
                    outError = "CoreML compileModelAtURL failed: " + FromNSError(compErr);
                    return false;
                }
                [fm createDirectoryAtPath:ToNSString(cacheDir)
              withIntermediateDirectories:YES
                               attributes:nil
                                    error:nil];
                NSURL* dstUrl = [NSURL fileURLWithPath:ToNSString(cachePath) isDirectory:YES];
                [fm removeItemAtURL:dstUrl error:nil];
                if ([fm copyItemAtURL:tmpCompiled toURL:dstUrl error:nil]) {
                    compiledUrl = dstUrl;
                    [fm removeItemAtURL:tmpCompiled error:nil]; // Clean up temporary compiler output
                } else {
                    compiledUrl = tmpCompiled;
                }
            }
        }

        MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
        cfg.computeUnits = MLComputeUnitsAll;
        cfg.allowLowPrecisionAccumulationOnGPU = YES;

        NSError* loadErr = nil;
        const auto t0 = std::chrono::steady_clock::now();
        MLModel* model = [MLModel modelWithContentsOfURL:compiledUrl configuration:cfg error:&loadErr];
        if (!model) {
            outError = "MLModel load failed: " + FromNSError(loadErr);
            return false;
        }

        MLModelDescription* desc = model.modelDescription;
        NSString* inKey = ToNSString(pkg.inputDesc.name.empty() ? "input" : pkg.inputDesc.name);
        NSString* outKey = ToNSString(pkg.outputDesc.name.empty() ? "output" : pkg.outputDesc.name);
        if (!desc.inputDescriptionsByName[inKey] && desc.inputDescriptionsByName.count > 0) {
            inKey = desc.inputDescriptionsByName.allKeys.firstObject;
        }
        if (!desc.outputDescriptionsByName[outKey] && desc.outputDescriptionsByName.count > 0) {
            outKey = desc.outputDescriptionsByName.allKeys.firstObject;
        }
        if (!inKey || !outKey) {
            outError = "CoreML model missing input/output feature descriptions";
            return false;
        }

        bool modelInFp16 = false;
        bool modelOutFp16 = false;
        if (@available(iOS 16.0, *)) {
            MLFeatureDescription* inDesc = desc.inputDescriptionsByName[inKey];
            if (inDesc.multiArrayConstraint &&
                inDesc.multiArrayConstraint.dataType == MLMultiArrayDataTypeFloat16) {
                modelInFp16 = true;
            }
            MLFeatureDescription* outDesc = desc.outputDescriptionsByName[outKey];
            if (outDesc.multiArrayConstraint &&
                outDesc.multiArrayConstraint.dataType == MLMultiArrayDataTypeFloat16) {
                modelOutFp16 = true;
            }
        }

        mImpl->model = model;
        mImpl->inputName = inKey;
        mImpl->outputName = outKey;
        mImpl->inUseFp16 = modelInFp16;
        mImpl->outUseFp16 = modelOutFp16;
        mImpl->expectedInShape = pkg.inputDesc.shape;
        mImpl->expectedOutShape = pkg.outputDesc.shape;
        mImpl->loaded = true;
        mImpl->RefreshDetailLocked();

        const float loadMs = std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        MNR_LOG_INFO("Loaded CoreML ANE model '%s' in %.1f ms (%s)",
                     pkg.featureId.c_str(), loadMs, mImpl->activeDeviceDetail.c_str());
        return true;
    }
}

bool AppleCoreMlAneRuntime::BindZeroCopySlots(const std::vector<NeuralBufferView>& inSlots,
                                              const std::vector<NeuralBufferView>& outSlots,
                                              std::string& outError) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(mImpl->mutex);
        mImpl->ReleaseSlotsLocked();
        if (!mImpl->loaded || !mImpl->model) {
            outError = "CoreML model not loaded";
            return false;
        }
        if (inSlots.empty() || inSlots.size() != outSlots.size()) {
            outError = "Invalid zero-copy slot count";
            return false;
        }

        const NeuralDType expectInDtype = mImpl->inUseFp16 ? NeuralDType::Float16 : NeuralDType::Float32;
        const NeuralDType expectOutDtype = mImpl->outUseFp16 ? NeuralDType::Float16 : NeuralDType::Float32;
        std::vector<Impl::ZeroCopySlot> nextSlots;
        nextSlots.reserve(inSlots.size());

        for (size_t i = 0; i < inSlots.size(); ++i) {
            const auto& inV = inSlots[i];
            const auto& outV = outSlots[i];
            if (!inV.hostPtr || !outV.hostPtr) {
                outError = "CoreML zero-copy requires mapped unified/IOSurface hostPtr";
                return false;
            }
            if (inV.desc.dtype != expectInDtype || outV.desc.dtype != expectOutDtype ||
                inV.desc.layout != NeuralTensorLayout::NCHW || outV.desc.layout != NeuralTensorLayout::NCHW ||
                inV.desc.shape != mImpl->expectedInShape || outV.desc.shape != mImpl->expectedOutShape) {
                outError = "CoreML slot format/shape mismatch";
                return false;
            }

            NSError* err = nil;
            MLMultiArray* inArr = WrapZeroCopyArray(inV.hostPtr, inV.desc.shape, mImpl->inUseFp16, &err);
            if (!inArr) {
                outError = "CoreML input MLMultiArray zero-copy wrap failed: " + FromNSError(err);
                return false;
            }
            MLMultiArray* outArr = WrapZeroCopyArray(outV.hostPtr, outV.desc.shape, mImpl->outUseFp16, &err);
            if (!outArr) {
                outError = "CoreML output MLMultiArray zero-copy wrap failed: " + FromNSError(err);
                return false;
            }

            MLDictionaryFeatureProvider* provider = [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:@{ mImpl->inputName : [MLFeatureValue featureValueWithMultiArray:inArr] }
                             error:&err];
            if (!provider) {
                outError = "CoreML MLDictionaryFeatureProvider init failed: " + FromNSError(err);
                return false;
            }

            MLPredictionOptions* opts = [[MLPredictionOptions alloc] init];
            if (@available(iOS 16.0, *)) {
                opts.outputBackings = @{ mImpl->outputName : outArr };
            }

            Impl::ZeroCopySlot s{};
            s.inPtr = inV.hostPtr;
            s.outPtr = outV.hostPtr;
            s.inArray = inArr;
            s.outArray = outArr;
            s.inProvider = provider;
            s.predOptions = opts;
            nextSlots.push_back(std::move(s));
        }

        mImpl->slots = std::move(nextSlots);
        mImpl->zeroCopyBound = true;
        mImpl->outputBackingHonored = mImpl->supportsOutputBackings;
        mImpl->loggedFirstInfer = false;
        mImpl->RefreshDetailLocked();
        MNR_LOG_INFO("Bound %zu CoreML ANE zero-copy tensor slots (%s)",
                     mImpl->slots.size(), mImpl->activeDeviceDetail.c_str());
        return true;
    }
}

void AppleCoreMlAneRuntime::UnbindZeroCopySlots() {
    @autoreleasepool {
        if (!mImpl) return;
        std::lock_guard<std::mutex> lock(mImpl->mutex);
        mImpl->ReleaseSlotsLocked();
        if (mImpl->loaded) mImpl->RefreshDetailLocked();
    }
}

float AppleCoreMlAneRuntime::InferBuffersSync(const NeuralBufferView& input,
                                              NeuralBufferView& output,
                                              std::string& outError) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(mImpl->mutex);
        if (!mImpl->loaded || !mImpl->model) {
            outError = "CoreML ANE model not loaded";
            return -1.0f;
        }
        if (mImpl->zeroCopyBound && input.slotIndex < mImpl->slots.size()) {
            const auto& slot = mImpl->slots[input.slotIndex];
            if (input.hostPtr == slot.inPtr && output.hostPtr == slot.outPtr) {
                const auto t0 = std::chrono::steady_clock::now();
                NSError* err = nil;
                id<MLFeatureProvider> outFeat = [mImpl->model predictionFromFeatures:slot.inProvider
                                                                             options:slot.predOptions
                                                                               error:&err];
                if (!outFeat) {
                    outError = "CoreML ANE prediction failed: " + FromNSError(err);
                    return -1.0f;
                }
                MLMultiArray* outArr = [[outFeat featureValueForName:mImpl->outputName] multiArrayValue];
                if (!outArr || !outArr.dataPointer) {
                    outError = "CoreML missing output multiArray";
                    return -1.0f;
                }
                // Always verify CoreML actually wrote into our backing buffer (iOS 16+ ANE may silently
                // ignore outputBackings for non-64B-padded or RangeDim outputs and allocate its own buffer!)
                const bool wroteDirectly = (outArr == slot.outArray || outArr.dataPointer == output.hostPtr);
                if (!wroteDirectly) {
                    if (mImpl->outputBackingHonored) {
                        mImpl->outputBackingHonored = false;
                        mImpl->RefreshDetailLocked();
                    }
                    if (!CopyMultiArrayToBuffer(outArr, output.hostPtr, output.byteSize, output.desc, outError)) {
                        return -1.0f;
                    }
                }
                const float ms = std::chrono::duration<float, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                if (!mImpl->loggedFirstInfer) {
                    mImpl->loggedFirstInfer = true;
                    MNR_LOG_INFO("CoreML ANE first inference on %s: %.2f ms (directOutputBacking=%d)",
                                 mImpl->activeDeviceDetail.c_str(), ms, wroteDirectly ? 1 : 0);
                }
                return ms;
            }
        }

        // Ad-hoc unified memory fallback (handles FP32<->FP16 conversion & padded ANE strides safely!)
        if (!input.hostPtr || !output.hostPtr) {
            outError = "Null host pointer passed to AppleCoreMlAneRuntime";
            return -1.0f;
        }
        if (input.desc.layout != NeuralTensorLayout::NCHW || output.desc.layout != NeuralTensorLayout::NCHW) {
            outError = "AppleCoreMlAneRuntime requires NCHW tensor layout";
            return -1.0f;
        }
        const auto t0 = std::chrono::steady_clock::now();
        NSError* err = nil;
        const bool inputMatchesModel = ((input.desc.dtype == NeuralDType::Float16) == mImpl->inUseFp16);
        MLMultiArray* inArr = inputMatchesModel
                                  ? WrapZeroCopyArray(input.hostPtr, input.desc.shape, mImpl->inUseFp16, &err)
                                  : BuildConvertedInputArray(input.hostPtr, input.desc, mImpl->inUseFp16, &err);
        if (!inArr) {
            outError = "CoreML input MLMultiArray prep failed: " + FromNSError(err);
            return -1.0f;
        }
        MLDictionaryFeatureProvider* provider = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{ mImpl->inputName : [MLFeatureValue featureValueWithMultiArray:inArr] }
                         error:&err];
        if (!provider) {
            outError = "CoreML feature provider failed: " + FromNSError(err);
            return -1.0f;
        }
        MLPredictionOptions* opts = [[MLPredictionOptions alloc] init];
        id<MLFeatureProvider> outFeat = [mImpl->model predictionFromFeatures:provider options:opts error:&err];
        if (!outFeat) {
            outError = "CoreML prediction failed: " + FromNSError(err);
            return -1.0f;
        }
        MLMultiArray* outArr = [[outFeat featureValueForName:mImpl->outputName] multiArrayValue];
        if (!CopyMultiArrayToBuffer(outArr, output.hostPtr, output.byteSize, output.desc, outError)) {
            return -1.0f;
        }
        return std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
}

float AppleCoreMlAneRuntime::InferSync(const float* inputData, const NeuralTensorDesc& inputDesc,
                                       float* outputData, const NeuralTensorDesc& outputDesc,
                                       std::string& outError) {
    NeuralBufferView inV{const_cast<float*>(inputData), nullptr, inputDesc.ByteSize(), 0, inputDesc};
    NeuralBufferView outV{outputData, nullptr, outputDesc.ByteSize(), 0, outputDesc};
    return InferBuffersSync(inV, outV, outError);
}

void AppleCoreMlAneRuntime::Unload() {
    @autoreleasepool {
        if (!mImpl) return;
        std::lock_guard<std::mutex> lock(mImpl->mutex);
        mImpl->ReleaseLocked();
    }
}

} // namespace mnr

#endif // MNR_PLATFORM_IOS && MNR_ENABLE_COREML
