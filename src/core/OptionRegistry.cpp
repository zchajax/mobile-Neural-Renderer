#include "core/OptionRegistry.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <sstream>

namespace mnr {

namespace {

bool IsAsciiSpace(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

bool HasStrictDecimalChars(const std::string& s, bool allowSign) {
    if (s.empty()) return false;
    size_t i = 0;
    if (allowSign && s[0] == '-') {
        if (s.size() == 1) return false;
        i = 1;
    }
    bool hasDigit = false;
    for (; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c >= '0' && c <= '9') {
            hasDigit = true;
        } else if (c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') {
            // Allowed only for float; caller checks exact parse with strtod
            continue;
        } else {
            return false;
        }
    }
    return hasDigit;
}

} // namespace

bool OptionRegistry::ParseBool(const std::string& raw, bool& out) {
    if (raw == "1" || raw == "true" || raw == "TRUE" || raw == "on" || raw == "yes") {
        out = true;
        return true;
    }
    if (raw == "0" || raw == "false" || raw == "FALSE" || raw == "off" || raw == "no") {
        out = false;
        return true;
    }
    return false;
}

bool OptionRegistry::ParseInt(const std::string& raw, int& out) {
    if (raw.empty()) return false;
    size_t i = (raw[0] == '-') ? 1u : 0u;
    if (i == raw.size()) return false;
    for (; i < raw.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(raw[i]);
        if (c < '0' || c > '9') return false;
    }
    errno = 0;
    char* endp = nullptr;
    long long v = std::strtoll(raw.c_str(), &endp, 10);
    if (errno == ERANGE || !endp || *endp != '\0' ||
        v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
        return false;
    }
    out = static_cast<int>(v);
    return true;
}

bool OptionRegistry::ParseUInt32(const std::string& raw, uint32_t& out) {
    if (raw.empty()) return false;
    for (unsigned char c : raw) {
        if (c < '0' || c > '9') return false;
    }
    errno = 0;
    char* endp = nullptr;
    unsigned long long v = std::strtoull(raw.c_str(), &endp, 10);
    if (errno == ERANGE || !endp || *endp != '\0' || v > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

bool OptionRegistry::ParseFloat(const std::string& raw, float& out) {
    if (raw.empty() || raw[0] == '+' || IsAsciiSpace(static_cast<unsigned char>(raw[0]))) return false;
    if (!HasStrictDecimalChars(raw, true)) return false;
    errno = 0;
    char* endp = nullptr;
    double v = std::strtod(raw.c_str(), &endp);
    if (errno == ERANGE || !endp || *endp != '\0' || !std::isfinite(v)) {
        return false;
    }
    const float f = static_cast<float>(v);
    if (!std::isfinite(f)) return false;
    out = f;
    return true;
}

bool OptionRegistry::RegisterEntry(OptionEntry entry) {
    if (entry.key.empty() || !entry.setter) return false;
    if (mKeyToIndex.count(entry.key) != 0) return false;
    if (!entry.cliFlag.empty() && mCliToBinding.count(entry.cliFlag) != 0) return false;
    if (!entry.intentKey.empty() && mIntentToIndex.count(entry.intentKey) != 0) return false;

    const size_t idx = mEntries.size();
    mKeyToIndex.emplace(entry.key, idx);
    if (!entry.cliFlag.empty()) {
        mCliToBinding.emplace(entry.cliFlag, CliBinding{idx, entry.cliIsSwitch, entry.switchValue});
    }
    if (!entry.intentKey.empty()) {
        mIntentToIndex.emplace(entry.intentKey, idx);
    }
    if (mGroupGenerations.count(entry.group) == 0) {
        mGroupGenerations.emplace(entry.group, 0ull);
    }
    mEntries.push_back(std::move(entry));
    return true;
}

bool OptionRegistry::AddBool(const std::string& group,
                             const std::string& key,
                             bool* target,
                             const std::string& desc,
                             const std::string& cliFlag,
                             const std::string& intentKey,
                             bool cliIsSwitch,
                             bool switchValue) {
    if (!target) return false;
    OptionEntry e{};
    e.group = group;
    e.key = key;
    e.description = desc;
    e.cliFlag = cliFlag;
    e.intentKey = intentKey;
    e.kind = OptionValueKind::Bool;
    e.cliIsSwitch = cliIsSwitch;
    e.switchValue = switchValue ? "true" : "false";
    e.setter = [target](const std::string& raw, std::string& err) -> bool {
        bool v = false;
        if (!ParseBool(raw, v)) {
            err = "expected boolean (0|1|true|false), got '" + raw + "'";
            return false;
        }
        *target = v;
        return true;
    };
    e.getter = [target]() -> std::string { return *target ? "true" : "false"; };
    return RegisterEntry(std::move(e));
}

bool OptionRegistry::AddInt(const std::string& group,
                            const std::string& key,
                            int* target,
                            int minVal,
                            int maxVal,
                            bool clampRange,
                            const std::string& desc,
                            const std::string& cliFlag,
                            const std::string& intentKey,
                            bool rejectDuplicate) {
    if (!target || minVal > maxVal) return false;
    OptionEntry e{};
    e.group = group;
    e.key = key;
    e.description = desc;
    e.cliFlag = cliFlag;
    e.intentKey = intentKey;
    e.kind = OptionValueKind::Int;
    e.rejectDuplicate = rejectDuplicate;
    e.setter = [target, minVal, maxVal, clampRange](const std::string& raw, std::string& err) -> bool {
        int v = 0;
        if (!ParseInt(raw, v)) {
            err = "expected integer, got '" + raw + "'";
            return false;
        }
        if (v < minVal || v > maxVal) {
            if (clampRange) {
                v = std::clamp(v, minVal, maxVal);
            } else {
                err = "integer " + std::to_string(v) + " out of range [" +
                      std::to_string(minVal) + ", " + std::to_string(maxVal) + "]";
                return false;
            }
        }
        *target = v;
        return true;
    };
    e.getter = [target]() -> std::string { return std::to_string(*target); };
    return RegisterEntry(std::move(e));
}

bool OptionRegistry::AddUInt32(const std::string& group,
                               const std::string& key,
                               uint32_t* target,
                               uint32_t minVal,
                               uint32_t maxVal,
                               const std::string& desc,
                               const std::string& cliFlag,
                               const std::string& intentKey,
                               bool rejectDuplicate) {
    if (!target || minVal > maxVal) return false;
    OptionEntry e{};
    e.group = group;
    e.key = key;
    e.description = desc;
    e.cliFlag = cliFlag;
    e.intentKey = intentKey;
    e.kind = OptionValueKind::UInt32;
    e.rejectDuplicate = rejectDuplicate;
    e.setter = [target, minVal, maxVal](const std::string& raw, std::string& err) -> bool {
        uint32_t v = 0;
        if (!ParseUInt32(raw, v)) {
            err = "expected non-negative integer, got '" + raw + "'";
            return false;
        }
        if (v < minVal || v > maxVal) {
            err = "value " + std::to_string(v) + " out of range [" +
                  std::to_string(minVal) + ", " + std::to_string(maxVal) + "]";
            return false;
        }
        *target = v;
        return true;
    };
    e.getter = [target]() -> std::string { return std::to_string(*target); };
    return RegisterEntry(std::move(e));
}

bool OptionRegistry::AddFloat(const std::string& group,
                              const std::string& key,
                              float* target,
                              float minVal,
                              float maxVal,
                              bool clampRange,
                              const std::string& desc,
                              const std::string& cliFlag,
                              const std::string& intentKey,
                              bool rejectDuplicate) {
    if (!target || minVal > maxVal) return false;
    OptionEntry e{};
    e.group = group;
    e.key = key;
    e.description = desc;
    e.cliFlag = cliFlag;
    e.intentKey = intentKey;
    e.kind = OptionValueKind::Float;
    e.rejectDuplicate = rejectDuplicate;
    e.setter = [target, minVal, maxVal, clampRange](const std::string& raw, std::string& err) -> bool {
        float v = 0.0f;
        if (!ParseFloat(raw, v)) {
            err = "expected finite float, got '" + raw + "'";
            return false;
        }
        if (v < minVal || v > maxVal) {
            if (clampRange) {
                v = std::clamp(v, minVal, maxVal);
            } else {
                err = "float " + raw + " out of range";
                return false;
            }
        }
        *target = v;
        return true;
    };
    e.getter = [target]() -> std::string {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.4g", *target);
        return buf;
    };
    return RegisterEntry(std::move(e));
}

bool OptionRegistry::AddString(const std::string& group,
                               const std::string& key,
                               std::string* target,
                               const std::string& desc,
                               const std::string& cliFlag,
                               const std::string& intentKey,
                               bool rejectDuplicate,
                               StringValidatorFn validator) {
    if (!target) return false;
    OptionEntry e{};
    e.group = group;
    e.key = key;
    e.description = desc;
    e.cliFlag = cliFlag;
    e.intentKey = intentKey;
    e.kind = OptionValueKind::String;
    e.rejectDuplicate = rejectDuplicate;
    e.setter = [target, validator = std::move(validator)](const std::string& raw, std::string& err) -> bool {
        if (validator && !validator(raw, err)) {
            if (err.empty()) err = "invalid string value '" + raw + "'";
            return false;
        }
        *target = raw;
        return true;
    };
    e.getter = [target]() -> std::string { return *target; };
    return RegisterEntry(std::move(e));
}

bool OptionRegistry::AddEnumInt(const std::string& group,
                                const std::string& key,
                                int* target,
                                std::vector<OptionChoice> choices,
                                const std::string& desc,
                                const std::string& cliFlag,
                                const std::string& intentKey,
                                bool rejectDuplicate) {
    if (!target || choices.empty()) return false;
    OptionEntry e{};
    e.group = group;
    e.key = key;
    e.description = desc;
    e.cliFlag = cliFlag;
    e.intentKey = intentKey;
    e.kind = OptionValueKind::Enum;
    e.rejectDuplicate = rejectDuplicate;
    e.setter = [target, choices](const std::string& raw, std::string& err) -> bool {
        for (const auto& c : choices) {
            if (raw == c.name) {
                *target = c.value;
                return true;
            }
        }
        err = "unknown enum value '" + raw + "'";
        return false;
    };
    e.getter = [target, choices]() -> std::string {
        for (const auto& c : choices) {
            if (c.value == *target) return c.name;
        }
        return std::to_string(*target);
    };
    return RegisterEntry(std::move(e));
}

bool OptionRegistry::AddAction(const std::string& group,
                               const std::string& key,
                               SetterFn setter,
                               const std::string& desc,
                               const std::string& cliFlag,
                               const std::string& intentKey,
                               bool cliIsSwitch,
                               const std::string& switchValue,
                               bool rejectDuplicate,
                               GetterFn getter) {
    if (!setter) return false;
    OptionEntry e{};
    e.group = group;
    e.key = key;
    e.description = desc;
    e.cliFlag = cliFlag;
    e.intentKey = intentKey;
    e.kind = OptionValueKind::Action;
    e.cliIsSwitch = cliIsSwitch;
    e.switchValue = switchValue;
    e.rejectDuplicate = rejectDuplicate;
    e.setter = std::move(setter);
    e.getter = std::move(getter);
    return RegisterEntry(std::move(e));
}

bool OptionRegistry::AddCliAlias(const std::string& canonicalKey,
                                 const std::string& cliFlag,
                                 bool cliIsSwitch,
                                 const std::string& switchValue) {
    auto it = mKeyToIndex.find(canonicalKey);
    if (it == mKeyToIndex.end() || cliFlag.empty() || mCliToBinding.count(cliFlag) != 0) {
        return false;
    }
    mCliToBinding.emplace(cliFlag, CliBinding{it->second, cliIsSwitch, switchValue});
    return true;
}

bool OptionRegistry::ApplyEntry(size_t idx, const std::string& value, std::string& outError) {
    OptionEntry& e = mEntries[idx];
    if (e.rejectDuplicate && e.wasSet) {
        outError = "duplicate option '" + e.key + "'";
        return false;
    }
    std::string detail;
    if (!e.setter(value, detail)) {
        outError = "option '" + e.key + "': " + (detail.empty() ? "invalid value" : detail);
        return false;
    }
    e.wasSet = true;
    ++mGeneration;
    ++mGroupGenerations[e.group];
    return true;
}

bool OptionRegistry::Set(const std::string& key, const std::string& value, std::string& outError) {
    auto it = mKeyToIndex.find(key);
    if (it == mKeyToIndex.end()) {
        outError = "unknown option '" + key + "'";
        return false;
    }
    return ApplyEntry(it->second, value, outError);
}

bool OptionRegistry::ApplyOverrides(const std::vector<std::pair<std::string, std::string>>& overrides,
                                    std::string& outError) {
    for (const auto& kv : overrides) {
        if (!Set(kv.first, kv.second, outError)) {
            return false;
        }
    }
    return true;
}

bool OptionRegistry::ParseCliArgv(int argc,
                                  const char* const* argv,
                                  std::vector<std::pair<std::string, std::string>>& outDeferredOverrides,
                                  bool& outHelpRequested,
                                  std::string& outError,
                                  bool allowDeferredSet) {
    outHelpRequested = false;
    outError.clear();
    if (argc <= 1 || !argv) return true;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i] ? argv[i] : "";
        if (arg == "--help" || arg == "-h" || arg == "--list-options") {
            outHelpRequested = true;
            return true;
        }
        if (arg == "--set") {
            if (i + 1 >= argc || !argv[i + 1]) {
                outError = "--set requires <key>=<value>";
                return false;
            }
            const std::string spec = argv[++i];
            const size_t eq = spec.find('=');
            if (eq == std::string::npos || eq == 0) {
                outError = "invalid --set '" + spec + "' (expected <key>=<value>)";
                return false;
            }
            const std::string key = spec.substr(0, eq);
            const std::string val = spec.substr(eq + 1);
            if (HasKey(key)) {
                if (!Set(key, val, outError)) return false;
            } else if (allowDeferredSet) {
                outDeferredOverrides.emplace_back(key, val);
            } else {
                outError = "unknown option '" + key + "'";
                return false;
            }
            continue;
        }

        auto it = mCliToBinding.find(arg);
        if (it == mCliToBinding.end()) {
            outError = "unknown CLI option '" + arg + "'";
            return false;
        }
        const CliBinding& b = it->second;
        std::string val;
        if (b.isSwitch) {
            val = b.switchValue;
        } else {
            if (i + 1 >= argc || !argv[i + 1]) {
                outError = "option '" + arg + "' requires a value";
                return false;
            }
            val = argv[++i];
        }
        if (!ApplyEntry(b.entryIndex, val, outError)) {
            return false;
        }
    }
    return true;
}

bool OptionRegistry::ApplyIntentExtras(const std::vector<std::pair<std::string, std::string>>& extras,
                                       std::vector<std::pair<std::string, std::string>>& outDeferredOverrides,
                                       std::string& outError,
                                       bool allowDeferredSet) {
    outError.clear();
    std::unordered_map<std::string, std::string> byKey;
    byKey.reserve(extras.size());
    std::unordered_map<size_t, std::vector<std::string>> registeredSetValues;
    std::vector<std::pair<std::string, std::string>> deferredSets;

    for (const auto& kv : extras) {
        if (kv.first.rfind("set.", 0) == 0) {
            if (kv.first.size() <= 4) {
                outError = "malformed Android set.* extra (empty key after 'set.')";
                return false;
            }
            const std::string key = kv.first.substr(4);
            auto it = mKeyToIndex.find(key);
            if (it != mKeyToIndex.end()) {
                registeredSetValues[it->second].push_back(kv.second);
            } else if (allowDeferredSet) {
                deferredSets.emplace_back(key, kv.second);
            } else {
                outError = "unknown Android set.* option '" + key + "'";
                return false;
            }
        } else {
            byKey[kv.first] = kv.second;
        }
    }

    // 1. Apply legacy registered intentKey entries in deterministic registration order
    for (size_t idx = 0; idx < mEntries.size(); ++idx) {
        const OptionEntry& e = mEntries[idx];
        if (e.intentKey.empty()) continue;
        auto it = byKey.find(e.intentKey);
        if (it == byKey.end() || it->second.empty()) continue;
        if (!ApplyEntry(idx, it->second, outError)) {
            return false;
        }
    }

    // 2. Apply registered "set.<canonicalKey>" overrides in deterministic registration order
    //    (preserves preset/split -> individual override precedence such as render.quality -> gtao.half_res).
    for (size_t idx = 0; idx < mEntries.size(); ++idx) {
        auto it = registeredSetValues.find(idx);
        if (it == registeredSetValues.end()) continue;
        for (const std::string& val : it->second) {
            if (!ApplyEntry(idx, val, outError)) {
                return false;
            }
        }
    }

    // 3. Forward unknown/deferred "set.*" entries sorted lexicographically for downstream module validation
    std::sort(deferredSets.begin(), deferredSets.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    for (auto& kv : deferredSets) {
        outDeferredOverrides.push_back(std::move(kv));
    }
    return true;
}

bool OptionRegistry::HasKey(const std::string& key) const {
    return mKeyToIndex.find(key) != mKeyToIndex.end();
}

bool OptionRegistry::WasSet(const std::string& key) const {
    auto it = mKeyToIndex.find(key);
    return (it != mKeyToIndex.end()) && mEntries[it->second].wasSet;
}

std::string OptionRegistry::GetValueString(const std::string& key) const {
    auto it = mKeyToIndex.find(key);
    if (it == mKeyToIndex.end()) return {};
    const auto& getter = mEntries[it->second].getter;
    return getter ? getter() : std::string();
}

uint64_t OptionRegistry::GetGroupGeneration(const std::string& group) const {
    auto it = mGroupGenerations.find(group);
    return (it != mGroupGenerations.end()) ? it->second : 0ull;
}

std::string OptionRegistry::FormatHelp(const std::string& header) const {
    std::ostringstream oss;
    if (!header.empty()) {
        oss << header << "\n";
    }
    oss << "  --set <key>=<val>       Set any registered option by canonical key\n"
        << "  --help / --list-options Print all CLI flags and registered option keys\n";

    std::vector<std::string> groupOrder;
    for (const auto& e : mEntries) {
        if (std::find(groupOrder.begin(), groupOrder.end(), e.group) == groupOrder.end()) {
            groupOrder.push_back(e.group);
        }
    }
    for (const std::string& grp : groupOrder) {
        oss << "\n[" << grp << "]\n";
        for (const auto& e : mEntries) {
            if (e.group != grp) continue;
            std::string left;
            if (!e.cliFlag.empty()) {
                left = "  " + e.cliFlag;
                if (!e.cliIsSwitch) left += " <v>";
                left += "  (" + e.key + ")";
            } else {
                left = "  --set " + e.key + "=<v>";
            }
            if (left.size() < 42) left.append(42 - left.size(), ' ');
            else left += " ";
            oss << left << e.description << "\n";
        }
    }
    return oss.str();
}

} // namespace mnr
