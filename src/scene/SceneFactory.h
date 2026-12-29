#pragma once

#include "rhi/Rhi.h"

#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace mnr {

class Scene;

// Lightweight named scene builder registry so research modules can add custom procedural
// test scenes without editing ScenePreset enum or Scene::LoadPreset().
class SceneFactoryRegistry {
public:
    using BuilderFn = std::function<bool(Scene& scene, rhi::IRhiDevice& device)>;

    static SceneFactoryRegistry& Instance() {
        static SceneFactoryRegistry inst;
        return inst;
    }

    bool Register(const std::string& name, BuilderFn fn) {
        if (name.empty() || !fn) return false;
        if (mBuilders.count(name) != 0) return false;
        mBuilders.emplace(name, std::move(fn));
        mOrder.push_back(name);
        return true;
    }

    bool Has(const std::string& name) const {
        return mBuilders.find(name) != mBuilders.end();
    }

    bool Build(const std::string& name, Scene& scene, rhi::IRhiDevice& device) const {
        auto it = mBuilders.find(name);
        if (it == mBuilders.end()) return false;
        return it->second(scene, device);
    }

    const std::vector<std::string>& GetNames() const { return mOrder; }

private:
    std::unordered_map<std::string, BuilderFn> mBuilders;
    std::vector<std::string> mOrder;
};

} // namespace mnr
