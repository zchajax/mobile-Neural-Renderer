#include "app/BuiltinModules.h"
#include "features/TemplateExperimentModule.h"

namespace mnr {

void RegisterBuiltinResearchModules(ModuleRegistry& registry) {
    registry.Add<TemplateExperimentModule>();
}

} // namespace mnr
