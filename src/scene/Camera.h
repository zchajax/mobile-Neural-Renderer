#pragma once

#include "core/Types.h"
#include "rhi/RhiTypes.h"

namespace mnr {

// Unreal Engine Viewport-compatible camera:
// - Right-handed world (+Y up, -Z forward at yaw=0, pitch=0, +X right)
// - Consistent look convention: +deltaYaw turns RIGHT, +deltaPitch looks UP
// - Supports seamless switching between UE FreeFly (RMB/LMB look + WASD/QE 3D fly)
//   and UE Orbit (Alt+LMB orbit around focus pivot) without camera jumps
class Camera {
public:
    Camera();

    void SetAspect(float aspect);
    // Positions camera orbiting 'target' at 'distance' with initial spherical angles, then derives clean UE look angles
    void SetTarget(const glm::vec3& target, float distance, float orbitYawDeg, float orbitPitchDeg);
    // Exact lookAt pose setter for calibrated DynamicGI_Lab cameras (preserves prevVP when resetHistory == false)
    void SetLookAtPose(const glm::vec3& eye, const glm::vec3& target, bool resetHistory,
                       const glm::vec3& up = {0.0f, 1.0f, 0.0f},
                       float fovYDeg = 50.0f, float nearPlane = 0.1f, float farPlane = 200.0f);

    // UE Viewport controls (+deltaYaw = look/turn RIGHT, +deltaPitch = look UP)
    void RotateLook(float deltaYawDeg, float deltaPitchDeg);
    void Orbit(float deltaYawDeg, float deltaPitchDeg);
    void Pan(float deltaX, float deltaY);
    void Dolly(float scrollDelta, bool orbitMode);
    void FlyMove(float forwardAmt, float rightAmt, float worldUpAmt, float dt, bool boost = false);
    void MoveWalk(float forwardAmt, float rightAmt, float worldUpAmt, float dt);

    void AdjustFlySpeed(float scrollDelta);
    float GetFlySpeed() const { return mFlySpeed; }
    void SetFlySpeed(float speed);

    // Deterministic trajectory for reproducible cross-device benchmarks & dataset capture
    void UpdateAutoOrbit(float dt, float speedDegPerSec = 18.0f);
    void SetDeterministicFrame(uint32_t frameIdx, uint32_t totalFrames);

    void ResetHistory() { mFirstFrame = true; }
    // Must be called once per rendered frame before building UBO
    void PrepareFrame(uint64_t frameNumber, rhi::Extent2D renderExtent, bool enableJitter);

    glm::vec3 GetForward() const;
    glm::vec3 GetRight() const;
    glm::vec3 GetUp() const;

    const glm::vec3& GetPosition() const { return mPosition; }
    const glm::vec3& GetTarget() const { return mPivot; }
    const glm::mat4& GetView() const { return mView; }
    const glm::mat4& GetProjUnjittered() const { return mProjUnjittered; }
    const glm::mat4& GetProjJittered() const { return mProjJittered; }
    const glm::mat4& GetViewProjUnjittered() const { return mViewProjUnjittered; }
    const glm::mat4& GetViewProjJittered() const { return mViewProjJittered; }
    const glm::mat4& GetPrevViewProjUnjittered() const { return mPrevViewProjUnjittered; }
    const glm::vec2& GetJitterUv() const { return mJitterUv; }
    const glm::vec2& GetJitterPixels() const { return mJitterPixels; }
    float GetNearPlane() const { return mNearPlane; }
    float GetFarPlane() const { return mFarPlane; }
    float GetFovYDeg() const { return mFovYDeg; }

    static float Halton(uint32_t index, uint32_t base);

private:
    glm::mat4 BuildReversedZProj() const;

    glm::vec3 mPosition{0.0f, 2.5f, 6.5f};
    glm::vec3 mPivot{0.0f, 1.4f, 0.0f};
    float mDistance = 6.8f;

    // UE look angles: yaw=0 looks along -Z, +yaw turns RIGHT; +pitch looks UP
    float mYawDeg = 0.0f;
    float mPitchDeg = -12.0f;
    float mBaseYawDeg = 0.0f;
    float mBasePitchDeg = -12.0f;
    glm::vec3 mBasePivot{0.0f, 1.4f, 0.0f};
    float mBaseDistance = 6.8f;

    float mFlySpeed = 4.5f;
    float mFovYDeg = 50.0f;
    float mAspect = 16.0f / 9.0f;
    float mNearPlane = 0.1f;
    float mFarPlane = 200.0f;

    glm::mat4 mView{1.0f};
    glm::mat4 mProjUnjittered{1.0f};
    glm::mat4 mProjJittered{1.0f};
    glm::mat4 mViewProjUnjittered{1.0f};
    glm::mat4 mViewProjJittered{1.0f};
    glm::mat4 mPrevViewProjUnjittered{1.0f};
    glm::vec2 mJitterUv{0.0f};
    glm::vec2 mJitterPixels{0.0f};
    bool mUseExactLookAt = false;
    glm::vec3 mExactTarget{0.0f, 1.4f, 0.0f};
    glm::vec3 mExactUp{0.0f, 1.0f, 0.0f};
    bool mFirstFrame = true;
};

} // namespace mnr
