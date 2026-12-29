#include "scene/Camera.h"

#include <algorithm>
#include <cmath>

namespace mnr {

Camera::Camera() {
    SetTarget({0.0f, 1.5f, 0.0f}, 7.0f, 14.0f, 12.0f);
}

void Camera::SetAspect(float aspect) {
    if (aspect > 0.0f && std::isfinite(aspect)) mAspect = aspect;
}

glm::vec3 Camera::GetForward() const {
    float yaw = glm::radians(mYawDeg);
    float pitch = glm::radians(mPitchDeg);
    float cp = std::cos(pitch);
    return glm::normalize(glm::vec3(
        std::sin(yaw) * cp,
        std::sin(pitch),
        -std::cos(yaw) * cp));
}

glm::vec3 Camera::GetRight() const {
    glm::vec3 f = GetForward();
    return glm::normalize(glm::cross(f, glm::vec3(0.0f, 1.0f, 0.0f)));
}

glm::vec3 Camera::GetUp() const {
    return glm::normalize(glm::cross(GetRight(), GetForward()));
}

void Camera::SetTarget(const glm::vec3& target, float distance, float orbitYawDeg, float orbitPitchDeg) {
    mUseExactLookAt = false;
    mFovYDeg = 50.0f;
    mNearPlane = 0.1f;
    mFarPlane = 200.0f;
    mPivot = target;
    mDistance = std::clamp(distance, 0.5f, 100.0f);

    // Place camera at the exact spherical viewpoint requested by scene preset
    float oy = glm::radians(orbitYawDeg);
    float op = glm::radians(std::clamp(orbitPitchDeg, -80.0f, 80.0f));
    glm::vec3 offset(
        mDistance * std::cos(op) * std::sin(oy),
        mDistance * std::sin(op),
        mDistance * std::cos(op) * std::cos(oy));
    mPosition = mPivot + offset;

    // Derive clean UE look angles from forward = normalize(target - position)
    glm::vec3 dir = glm::normalize(mPivot - mPosition);
    mPitchDeg = glm::degrees(std::asin(std::clamp(dir.y, -0.999f, 0.999f)));
    mYawDeg = glm::degrees(std::atan2(dir.x, -dir.z));

    mBaseYawDeg = mYawDeg;
    mBasePitchDeg = mPitchDeg;
    mBasePivot = mPivot;
    mBaseDistance = mDistance;
    mFirstFrame = true;
}

void Camera::SetLookAtPose(const glm::vec3& eye, const glm::vec3& target, bool resetHistory,
                           const glm::vec3& up, float fovYDeg, float nearPlane, float farPlane) {
    mPosition = eye;
    mPivot = target;
    mExactTarget = target;
    mExactUp = (glm::length(up) > 1e-5f) ? glm::normalize(up) : glm::vec3(0.0f, 1.0f, 0.0f);
    mUseExactLookAt = true;
    mFovYDeg = fovYDeg;
    mNearPlane = nearPlane;
    mFarPlane = farPlane;

    glm::vec3 delta = target - eye;
    float dist = glm::length(delta);
    mDistance = std::max(dist, 0.1f);
    glm::vec3 dir = (dist > 1e-6f) ? (delta / dist) : glm::vec3(0.0f, 0.0f, -1.0f);
    mPitchDeg = glm::degrees(std::asin(std::clamp(dir.y, -0.9999f, 0.9999f)));
    mYawDeg = glm::degrees(std::atan2(dir.x, -dir.z));
    mBaseYawDeg = mYawDeg;
    mBasePitchDeg = mPitchDeg;
    mBasePivot = mPivot;
    mBaseDistance = mDistance;
    if (resetHistory) {
        mFirstFrame = true;
    }
}

void Camera::RotateLook(float deltaYawDeg, float deltaPitchDeg) {
    mUseExactLookAt = false;
    // UE5 RMB Free-Look: eye stays fixed, +deltaYaw looks RIGHT, +deltaPitch looks UP
    mYawDeg += deltaYawDeg;
    mPitchDeg = std::clamp(mPitchDeg + deltaPitchDeg, -89.0f, 89.0f);
    mPivot = mPosition + GetForward() * mDistance;
}

void Camera::Orbit(float deltaYawDeg, float deltaPitchDeg) {
    mUseExactLookAt = false;
    // UE5 Alt+LMB Orbit: same intuitive yaw/pitch sign as RotateLook, pivoting smoothly around mPivot
    mYawDeg += deltaYawDeg;
    mPitchDeg = std::clamp(mPitchDeg + deltaPitchDeg, -85.0f, 85.0f);
    mPosition = mPivot - GetForward() * mDistance;
}

void Camera::Pan(float deltaX, float deltaY) {
    mUseExactLookAt = false;
    // UE5 MMB Pan: moves camera & focus pivot smoothly in the screen plane
    float scale = std::max(mDistance, 2.0f) * 0.0018f;
    glm::vec3 delta = (-GetRight() * deltaX + GetUp() * deltaY) * scale;
    mPosition += delta;
    mPivot += delta;
}

void Camera::Dolly(float scrollDelta, bool orbitMode) {
    mUseExactLookAt = false;
    if (orbitMode) {
        mDistance = std::clamp(mDistance * std::exp(-scrollDelta * 0.12f), 0.5f, 80.0f);
        mPosition = mPivot - GetForward() * mDistance;
    } else {
        glm::vec3 step = GetForward() * (scrollDelta * mFlySpeed * 0.22f);
        mPosition += step;
        mPivot += step;
    }
}

void Camera::FlyMove(float forwardAmt, float rightAmt, float worldUpAmt, float dt, bool boost) {
    mUseExactLookAt = false;
    // UE5 Viewport 3D Fly: W/S moves along exact 3D view ray, A/D strafes right, E/Q moves world up/down
    float speed = mFlySpeed * (boost ? 2.5f : 1.0f) * dt;
    glm::vec3 delta = (GetForward() * forwardAmt + GetRight() * rightAmt +
                       glm::vec3(0.0f, 1.0f, 0.0f) * worldUpAmt) * speed;
    mPosition += delta;
    mPivot += delta;
}

void Camera::MoveWalk(float forwardAmt, float rightAmt, float worldUpAmt, float dt) {
    mUseExactLookAt = false;
    // Mobile virtual joystick walk: stays level horizontally while walking forward/strafe
    glm::vec3 fwd = GetForward();
    fwd.y = 0.0f;
    if (glm::length(fwd) < 1e-4f) fwd = glm::vec3(0.0f, 0.0f, -1.0f);
    else fwd = glm::normalize(fwd);

    float speed = mFlySpeed * dt;
    glm::vec3 delta = (fwd * forwardAmt + GetRight() * rightAmt +
                       glm::vec3(0.0f, 1.0f, 0.0f) * worldUpAmt) * speed;
    mPosition += delta;
    mPivot += delta;
}

void Camera::AdjustFlySpeed(float scrollDelta) {
    mFlySpeed = std::clamp(mFlySpeed * std::exp(scrollDelta * 0.18f), 0.5f, 30.0f);
}

void Camera::SetFlySpeed(float speed) {
    mFlySpeed = std::clamp(speed, 0.5f, 30.0f);
}

void Camera::UpdateAutoOrbit(float dt, float speedDegPerSec) {
    Orbit(speedDegPerSec * dt, 0.0f);
}

void Camera::SetDeterministicFrame(uint32_t frameIdx, uint32_t totalFrames) {
    mUseExactLookAt = false;
    float t = totalFrames > 0 ? static_cast<float>(frameIdx) / static_cast<float>(totalFrames) : 0.0f;
    // Gentle deterministic sweep around each scene's curated viewpoint (stays inside Sponza nave too!)
    mPivot = mBasePivot;
    mDistance = mBaseDistance;
    mYawDeg = mBaseYawDeg - 10.0f + 20.0f * t;
    mPitchDeg = std::clamp(mBasePitchDeg + 2.5f * std::sin(t * 6.2831853f), -75.0f, 75.0f);
    mPosition = mPivot - GetForward() * mDistance;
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

glm::mat4 Camera::BuildReversedZProj() const {
    float f = 1.0f / std::tan(glm::radians(mFovYDeg) * 0.5f);
    glm::mat4 p(0.0f);
    p[0][0] = f / mAspect;
    p[1][1] = -f; // Vulkan Y-down
    p[2][2] = mNearPlane / (mFarPlane - mNearPlane);
    p[2][3] = -1.0f;
    p[3][2] = (mFarPlane * mNearPlane) / (mFarPlane - mNearPlane);
    return p;
}

void Camera::PrepareFrame(uint64_t frameNumber, rhi::Extent2D renderExtent, bool enableJitter) {
    mPrevViewProjUnjittered = mFirstFrame ? glm::mat4(1.0f) : mViewProjUnjittered;

    mView = mUseExactLookAt
                ? glm::lookAt(mPosition, mExactTarget, mExactUp)
                : glm::lookAt(mPosition, mPosition + GetForward(), glm::vec3(0.0f, 1.0f, 0.0f));
    mProjUnjittered = BuildReversedZProj();
    mViewProjUnjittered = mProjUnjittered * mView;

    if (mFirstFrame) {
        mPrevViewProjUnjittered = mViewProjUnjittered;
        mFirstFrame = false;
    }

    glm::mat4 projJittered = mProjUnjittered;
    if (enableJitter && renderExtent.width > 0 && renderExtent.height > 0) {
        uint32_t idx = static_cast<uint32_t>(frameNumber % 16) + 1;
        float jx = Halton(idx, 2) - 0.5f;
        float jy = Halton(idx, 3) - 0.5f;
        mJitterPixels = {jx, jy};
        mJitterUv = {jx / static_cast<float>(renderExtent.width),
                     jy / static_cast<float>(renderExtent.height)};
        projJittered[2][0] += 2.0f * jx / static_cast<float>(renderExtent.width);
        projJittered[2][1] += 2.0f * jy / static_cast<float>(renderExtent.height);
    } else {
        mJitterPixels = {0.0f, 0.0f};
        mJitterUv = {0.0f, 0.0f};
    }

    mProjJittered = projJittered;
    mViewProjJittered = projJittered * mView;
}

} // namespace mnr
