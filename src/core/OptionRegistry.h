#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mnr {

enum class OptionValueKind : uint8_t {
    Bool = 0,
    Int,
    UInt32,
    Float,
    String,
    Enum,
    Action,
};

struct OptionChoice {
    std::string name;
    int value = 0;
};

struct OptionEntry {
    std::string group;
    std::string key;          // Canonical dotted key, e.g. "gtao.half_res"
    std::string description;
    std::string cliFlag;      // Optional legacy CLI flag, e.g. "--gtao-half-res"
    std::string intentKey;    // Optional Android Intent extra key, e.g. "gtao_half_res"
    OptionValueKind kind = OptionValueKind::String;
    bool cliIsSwitch = false; // Zero-argument CLI flag (sets switchValue)
    std::string switchValue;
    bool rejectDuplicate = false;
    bool wasSet = false;

    std::function<bool(const std::string& rawValue, std::string& outError)> setter;
    std::function<std::string()> getter;
};

// Lightweight decentralized option registry inspired by UE IConsoleVariable & Falcor Properties.
// Eliminates duplicating option parsing across desktop_main.cpp, android_main.cpp, and AppConfig.
class OptionRegistry {
public:
    using SetterFn = std::function<bool(const std::string& value, std::string& outError)>;
    using GetterFn = std::function<std::string()>;
    using StringValidatorFn = std::function<bool(const std::string& value, std::string& outError)>;

    // Strict scalar parsers (reject empty strings, NaN/Inf, hex floats, trailing garbage, overflow)
    static bool ParseBool(const std::string& raw, bool& out);
    static bool ParseInt(const std::string& raw, int& out);
    static bool ParseUInt32(const std::string& raw, uint32_t& out);
    static bool ParseFloat(const std::string& raw, float& out);

    bool AddBool(const std::string& group,
                 const std::string& key,
                 bool* target,
                 const std::string& desc,
                 const std::string& cliFlag = {},
                 const std::string& intentKey = {},
                 bool cliIsSwitch = false,
                 bool switchValue = true);

    bool AddInt(const std::string& group,
                const std::string& key,
                int* target,
                int minVal,
                int maxVal,
                bool clampRange,
                const std::string& desc,
                const std::string& cliFlag = {},
                const std::string& intentKey = {},
                bool rejectDuplicate = false);

    bool AddUInt32(const std::string& group,
                   const std::string& key,
                   uint32_t* target,
                   uint32_t minVal,
                   uint32_t maxVal,
                   const std::string& desc,
                   const std::string& cliFlag = {},
                   const std::string& intentKey = {},
                   bool rejectDuplicate = false);

    bool AddFloat(const std::string& group,
                  const std::string& key,
                  float* target,
                  float minVal,
                  float maxVal,
                  bool clampRange,
                  const std::string& desc,
                  const std::string& cliFlag = {},
                  const std::string& intentKey = {},
                  bool rejectDuplicate = false);

    bool AddString(const std::string& group,
                   const std::string& key,
                   std::string* target,
                   const std::string& desc,
                   const std::string& cliFlag = {},
                   const std::string& intentKey = {},
                   bool rejectDuplicate = false,
                   StringValidatorFn validator = {});

    bool AddEnumInt(const std::string& group,
                    const std::string& key,
                    int* target,
                    std::vector<OptionChoice> choices,
                    const std::string& desc,
                    const std::string& cliFlag = {},
                    const std::string& intentKey = {},
                    bool rejectDuplicate = false);

    template <typename EnumT>
    bool AddEnum(const std::string& group,
                 const std::string& key,
                 EnumT* target,
                 std::vector<std::pair<std::string, EnumT>> choices,
                 const std::string& desc,
                 const std::string& cliFlag = {},
                 const std::string& intentKey = {},
                 bool rejectDuplicate = false) {
        if (!target || choices.empty()) return false;
        std::vector<std::pair<std::string, int>> mapped;
        mapped.reserve(choices.size());
        for (const auto& kv : choices) {
            mapped.emplace_back(kv.first, static_cast<int>(kv.second));
        }
        auto setter = [target, mapped](const std::string& raw, std::string& err) -> bool {
            for (const auto& kv : mapped) {
                if (raw == kv.first) {
                    *target = static_cast<EnumT>(kv.second);
                    return true;
                }
            }
            err = "unknown enum value '" + raw + "'";
            return false;
        };
        auto getter = [target, mapped]() -> std::string {
            const int cur = static_cast<int>(*target);
            for (const auto& kv : mapped) {
                if (kv.second == cur) return kv.first;
            }
            return std::to_string(cur);
        };
        OptionEntry e{};
        e.group = group;
        e.key = key;
        e.description = desc;
        e.cliFlag = cliFlag;
        e.intentKey = intentKey;
        e.kind = OptionValueKind::Enum;
        e.rejectDuplicate = rejectDuplicate;
        e.setter = std::move(setter);
        e.getter = std::move(getter);
        return RegisterEntry(std::move(e));
    }

    bool AddAction(const std::string& group,
                   const std::string& key,
                   SetterFn setter,
                   const std::string& desc,
                   const std::string& cliFlag = {},
                   const std::string& intentKey = {},
                   bool cliIsSwitch = false,
                   const std::string& switchValue = {},
                   bool rejectDuplicate = false,
                   GetterFn getter = {});

    // Attach an additional CLI switch/flag alias to an already-registered canonical key
    // (e.g., canonical "render.shadows" + CLI alias "--no-shadows" switching to "false").
    bool AddCliAlias(const std::string& canonicalKey,
                     const std::string& cliFlag,
                     bool cliIsSwitch,
                     const std::string& switchValue = {});

    // Apply a canonical key=value assignment (bumps global and per-group change generation)
    bool Set(const std::string& key, const std::string& value, std::string& outError);

    // Apply multiple deferred overrides fail-closed (returns false on first unknown or invalid entry)
    bool ApplyOverrides(const std::vector<std::pair<std::string, std::string>>& overrides,
                        std::string& outError);

    // Parse Desktop argc/argv.
    // Supports all registered legacy --flags plus generic "--set key=value" and "--help" / "--list-options".
    // When allowDeferredSet==true, unknown "--set key=value" keys are stored in outDeferredOverrides
    // for module-stage validation in RendererApp::Initialize().
    bool ParseCliArgv(int argc,
                      const char* const* argv,
                      std::vector<std::pair<std::string, std::string>>& outDeferredOverrides,
                      bool& outHelpRequested,
                      std::string& outError,
                      bool allowDeferredSet = true);

    // Apply Android Intent string extras deterministically:
    // 1) Registered intentKey entries in registration order (fail-closed on invalid values).
    // 2) "set.<canonicalKey>" entries sorted lexicographically (deferred if not yet registered and allowDeferredSet==true).
    // Unrelated Android OS/launcher extras are ignored safely.
    bool ApplyIntentExtras(const std::vector<std::pair<std::string, std::string>>& extras,
                           std::vector<std::pair<std::string, std::string>>& outDeferredOverrides,
                           std::string& outError,
                           bool allowDeferredSet = true);

    bool HasKey(const std::string& key) const;
    bool WasSet(const std::string& key) const;
    std::string GetValueString(const std::string& key) const;

    uint64_t GetGeneration() const { return mGeneration; }
    uint64_t GetGroupGeneration(const std::string& group) const;

    const std::vector<OptionEntry>& GetEntries() const { return mEntries; }
    std::string FormatHelp(const std::string& header = {}) const;

private:
    struct CliBinding {
        size_t entryIndex = 0;
        bool isSwitch = false;
        std::string switchValue;
    };

    bool RegisterEntry(OptionEntry entry);
    bool ApplyEntry(size_t idx, const std::string& value, std::string& outError);

    std::vector<OptionEntry> mEntries;
    std::unordered_map<std::string, size_t> mKeyToIndex;
    std::unordered_map<std::string, CliBinding> mCliToBinding;
    std::unordered_map<std::string, size_t> mIntentToIndex;
    std::unordered_map<std::string, uint64_t> mGroupGenerations;
    uint64_t mGeneration = 0;
};

} // namespace mnr
