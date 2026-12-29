#pragma once

#include "app/ModuleRegistry.h"

namespace mnr {

// Single registration point for pluggable research modules.
// Adding a new traditional or neural rendering direction only requires 1 line here + CMakeLists.txt.
void RegisterBuiltinResearchModules(ModuleRegistry& registry);

} // namespace mnr
