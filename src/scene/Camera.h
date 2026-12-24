#pragma once

#include "core/Types.h"

namespace mnr {

class Camera {
public:
    Camera();

    void SetAspect(float aspect);
    void SetTarget(const glm::vec3& target, float distance, float yawDeg, float pitchDeg);

    // Interactive controls (Desktop mouse/keys & Mobile virtual joystick/swipe)
    void Orbit(float deltaYawDeg, float deltaPitchDeg);
    void RotateLook(float deltaYawDeg, float deltaPitchDeg);
    void Zoom(float deltaDist);
    void Pan(float deltaX, float deltaY);
    void MoveLocal(float forward, float right, float up, float dt);
    void MoveWalk(float forward, float right, float up, float dt);

    // Deterministic trajectory for reproducible cross-device benchmarks & dataset capture
    void UpdateAutoOrbit(float dt, float speedDegPerSec = 18.0f);
    void SetDeterministicFrame(uint32_t frameIdx, uint32_t totalFrames);

    // Must be called once per rendered frame before building UBO
    void PrepareFrame(uint64_t frameNumber, VkExtent2D renderExtent, bool enableJitter);

    const glm::vec3& GetPosition() const { return mPosition; }
    const glm::vec3& GetTarget() const { return mTarget; }
    const glm::mat4& GetView() const { return mView; }
    const glm::mat4& GetProjUnjittered() const { return mProjUnjittered; }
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
    void RecomputePosition();
    glm::mat4 BuildReversedZProj() const;

    glm::vec3 mTarget{0.0f, 1.0f, 0.0f};
    glm::vec3 mPosition{0.0f, 2.5f, 6.5f};
    float mDistance = 6.8f;
    float mYawDeg = 22.0f;
    float mPitchDeg = 18.0f;
    float mBaseYawDeg = 22.0f;
    float mBasePitchDeg = 18.0f;

    float mFovYDeg = 50.0f;
    float mAspect = 16.0f / 9.0f;
    float mNearPlane = 0.1f;
    float mFarPlane = 200.0f;

    glm::mat4 mView{1.0f};
    glm::mat4 mProjUnjittered{1.0f};
    glm::mat4 mViewProjUnjittered{1.0f};
    glm::mat4 mViewProjJittered{1.0f};
    glm::mat4 mPrevViewProjUnjittered{1.0f};
    glm::vec2 mJitterUv{0.0f};
    glm::vec2 mJitterPixels{0.0f};
    bool mFirstFrame = true;
};

} // namespace mnr
