#include "scene/Camera.h"

#include <algorithm>
#include <cmath>

namespace mnr {

Camera::Camera() {
    RecomputePosition();
}

void Camera::SetAspect(float aspect) {
    if (aspect > 0.01f) mAspect = aspect;
}

void Camera::SetTarget(const glm::vec3& target, float distance, float yawDeg, float pitchDeg) {
    mTarget = target;
    mDistance = std::clamp(distance, 0.5f, 100.0f);
    mYawDeg = yawDeg;
    mPitchDeg = std::clamp(pitchDeg, -80.0f, 80.0f);
    mBaseYawDeg = mYawDeg;
    mBasePitchDeg = mPitchDeg;
    mFirstFrame = true;
    RecomputePosition();
}

void Camera::Orbit(float deltaYawDeg, float deltaPitchDeg) {
    mYawDeg += deltaYawDeg;
    mPitchDeg = std::clamp(mPitchDeg + deltaPitchDeg, -80.0f, 80.0f);
    RecomputePosition();
}

void Camera::RotateLook(float deltaYawDeg, float deltaPitchDeg) {
    // Rotate view direction in-place (FPS / mobile swipe-to-look): keep camera eye fixed and swing target
    mYawDeg += deltaYawDeg;
    mPitchDeg = std::clamp(mPitchDeg + deltaPitchDeg, -80.0f, 80.0f);
    float yaw = glm::radians(mYawDeg);
    float pitch = glm::radians(mPitchDeg);
    glm::vec3 backOffset(
        mDistance * std::cos(pitch) * std::sin(yaw),
        mDistance * std::sin(pitch),
        mDistance * std::cos(pitch) * std::cos(yaw));
    mTarget = mPosition - backOffset;
}

void Camera::Zoom(float deltaDist) {
    mDistance = std::clamp(mDistance * std::exp(-deltaDist * 0.12f), 0.8f, 80.0f);
    RecomputePosition();
}

void Camera::Pan(float deltaX, float deltaY) {
    glm::vec3 forward = glm::normalize(mTarget - mPosition);
    glm::vec3 right = glm::normalize(glm::cross(forward, glm::vec3(0.0f, 1.0f, 0.0f)));
    glm::vec3 up = glm::normalize(glm::cross(right, forward));
    float scale = mDistance * 0.002f;
    mTarget += (-right * deltaX + up * deltaY) * scale;
    RecomputePosition();
}

void Camera::MoveLocal(float forwardAmt, float rightAmt, float upAmt, float dt) {
    glm::vec3 forward = glm::normalize(mTarget - mPosition);
    glm::vec3 right = glm::normalize(glm::cross(forward, glm::vec3(0.0f, 1.0f, 0.0f)));
    glm::vec3 up(0.0f, 1.0f, 0.0f);
    float speed = std::max(1.5f, mDistance * 0.6f) * dt;
    mTarget += (forward * forwardAmt + right * rightAmt + up * upAmt) * speed;
    RecomputePosition();
}

void Camera::MoveWalk(float forwardAmt, float rightAmt, float upAmt, float dt) {
    glm::vec3 forward = mTarget - mPosition;
    forward.y = 0.0f;
    if (glm::length(forward) < 1e-4f) forward = glm::vec3(0.0f, 0.0f, -1.0f);
    else forward = glm::normalize(forward);
    glm::vec3 right = glm::normalize(glm::cross(forward, glm::vec3(0.0f, 1.0f, 0.0f)));
    glm::vec3 up(0.0f, 1.0f, 0.0f);
    float speed = 4.2f * dt;
    glm::vec3 delta = (forward * forwardAmt + right * rightAmt + up * upAmt) * speed;
    mPosition += delta;
    mTarget += delta;
}

void Camera::UpdateAutoOrbit(float dt, float speedDegPerSec) {
    mYawDeg += speedDegPerSec * dt;
    RecomputePosition();
}

void Camera::SetDeterministicFrame(uint32_t frameIdx, uint32_t totalFrames) {
    float t = totalFrames > 0 ? static_cast<float>(frameIdx) / static_cast<float>(totalFrames) : 0.0f;
    // Sweep cleanly around each scene's curated viewpoint (+/-18 deg yaw, +/-3 deg pitch)
    mYawDeg = mBaseYawDeg - 18.0f + 36.0f * t;
    mPitchDeg = std::clamp(mBasePitchDeg + 3.0f * std::sin(t * 6.2831853f), -75.0f, 75.0f);
    RecomputePosition();
}

float Camera::Halton(uint32_t index, uint32_t base) {
    float f = 1.0f;
    float r = 0.0f;
    while (index > 0) {
        f /= static_cast<float>(base);
        r += f * static_cast<float>(index % base);
        index /= base;
    }
    return r;
}

void Camera::RecomputePosition() {
    float yaw = glm::radians(mYawDeg);
    float pitch = glm::radians(mPitchDeg);
    glm::vec3 offset;
    offset.x = mDistance * std::cos(pitch) * std::sin(yaw);
    offset.y = mDistance * std::sin(pitch);
    offset.z = mDistance * std::cos(pitch) * std::cos(yaw);
    mPosition = mTarget + offset;
}

glm::mat4 Camera::BuildReversedZProj() const {
    // Reversed-Z Vulkan clip space: Near -> 1.0, Far -> 0.0, Y flipped for Vulkan NDC
    float f = 1.0f / std::tan(glm::radians(mFovYDeg) * 0.5f);
    glm::mat4 p(0.0f);
    p[0][0] = f / mAspect;
    p[1][1] = -f; // Vulkan Y-down
    p[2][2] = mNearPlane / (mFarPlane - mNearPlane);
    p[2][3] = -1.0f;
    p[3][2] = (mFarPlane * mNearPlane) / (mFarPlane - mNearPlane);
    return p;
}

void Camera::PrepareFrame(uint64_t frameNumber, VkExtent2D renderExtent, bool enableJitter) {
    mPrevViewProjUnjittered = mFirstFrame ? glm::mat4(1.0f) : mViewProjUnjittered;

    mView = glm::lookAt(mPosition, mTarget, glm::vec3(0.0f, 1.0f, 0.0f));
    mProjUnjittered = BuildReversedZProj();
    mViewProjUnjittered = mProjUnjittered * mView;

    if (mFirstFrame) {
        mPrevViewProjUnjittered = mViewProjUnjittered;
        mFirstFrame = false;
    }

    glm::mat4 projJittered = mProjUnjittered;
    if (enableJitter && renderExtent.width > 0 && renderExtent.height > 0) {
        uint32_t idx = static_cast<uint32_t>(frameNumber % 16) + 1;
        float jx = Halton(idx, 2) - 0.5f; // [-0.5, 0.5] pixels
        float jy = Halton(idx, 3) - 0.5f;
        mJitterPixels = {jx, jy};
        mJitterUv = {jx / static_cast<float>(renderExtent.width),
                     jy / static_cast<float>(renderExtent.height)};
        // Apply pixel jitter in NDC ([-1, 1] => 2 * pixel / dim)
        projJittered[2][0] += 2.0f * jx / static_cast<float>(renderExtent.width);
        projJittered[2][1] += 2.0f * jy / static_cast<float>(renderExtent.height);
    } else {
        mJitterPixels = {0.0f, 0.0f};
        mJitterUv = {0.0f, 0.0f};
    }

    mViewProjJittered = projJittered * mView;
}

} // namespace mnr
