#pragma once

#include "render_graph/RenderPass.h"
#include "research/LabSnapshot.h"

#include <array>
#include <vector>

namespace mnr {

enum class LabTransportMode : uint32_t { Off, Inputs, B3 };

// Lab-only world-space experiment, not a screen-space GI solver. The immutable input
// contains no visibility labels, PT answers, RSM hits, graph edges or learned weights.
class LabTransportPass final : public IRenderPass {
public:
    LabTransportPass(const LabSnapshot& snapshot, LabTransportMode mode, bool readback, bool detail)
        : mSnapshot(snapshot), mMode(mode), mReadback(readback), mDetail(detail) {}

    const char* GetName() const override { return "LabTransport"; }
    bool IsEnabled(const FrameContext& fc) const override;
    bool Initialize(rhi::IRhiDevice& device, const RenderTargets&, rhi::Format) override;
    void OnResize(rhi::IRhiDevice&, const RenderTargets&, rhi::Format) override {}
    void Execute(FrameContext& fc) override;
    void Destroy(rhi::IRhiDevice& device) override;

    // Only after successful submission. Not used during profiling.
    bool Dump(rhi::IRhiDevice& device, uint32_t frameIndex, const std::string& path);
    uint64_t BufferBytes() const;
    LabTransportMode GetMode() const { return mMode; }
    uint32_t GetLastWrittenSlot() const { return mWrittenSlot; }

private:
    enum Stage { Grid, Rsm, Flux, Vpl, Cluster, Features, Edges, P1, P2, Resolve, Count };
    struct Slot {
        rhi::BufferHandle work;
        rhi::BindGroupHandle group;
    };

    const LabSnapshot& mSnapshot;
    LabTransportMode mMode;
    bool mReadback;
    bool mDetail;
    uint32_t mInputWords = 0;
    uint32_t mWorkWords = 0;
    uint32_t mRsmGroups = 0;
    uint32_t mWrittenSlot = UINT32_MAX;
    rhi::BufferHandle mInput;
    std::vector<std::array<uint32_t, 4>> mInputHost;
    rhi::BindGroupLayoutHandle mLayout;
    std::array<Slot, kMaxFramesInFlight> mSlots{};
    std::array<rhi::PipelineHandle, Count> mPipes{};
};

} // namespace mnr
