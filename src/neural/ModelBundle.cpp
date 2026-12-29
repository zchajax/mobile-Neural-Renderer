#include "neural/ModelBundle.h"
#include "core/FileSystem.h"
#include "core/Log.h"
#include "neural/INeuralRuntime.h"

#include <glm/gtc/packing.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <sstream>

namespace mnr {

namespace {

// ============================================================================
// Pure FIPS 180-4 SHA-256 Implementation (zero third-party dependencies)
// ============================================================================

inline uint32_t RotR32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

void Sha256Transform(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24u) |
               (static_cast<uint32_t>(block[i * 4 + 1]) << 16u) |
               (static_cast<uint32_t>(block[i * 4 + 2]) << 8u) |
               static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = RotR32(w[i - 15], 7u) ^ RotR32(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
        const uint32_t s1 = RotR32(w[i - 2], 17u) ^ RotR32(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = RotR32(e, 6u) ^ RotR32(e, 11u) ^ RotR32(e, 25u);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + S1 + ch + kSha256K[i] + w[i];
        const uint32_t S0 = RotR32(a, 2u) ^ RotR32(a, 13u) ^ RotR32(a, 22u);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

bool IsValidSha256Hex(const std::string& hex) {
    if (hex.size() != 64u) return false;
    for (unsigned char c : hex) {
        if (!std::isxdigit(c)) return false;
    }
    return true;
}

std::string ToLowerAscii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// ============================================================================
// Minimal Strict Recursive-Descent JSON Parser (depth-limited, fail-closed)
// ============================================================================

struct JsonVal {
    enum class Kind : uint8_t { Null, Bool, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool bVal = false;
    double nVal = 0.0;
    std::string sVal;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal* Find(const std::string& k) const {
        if (kind != Kind::Object) return nullptr;
        auto it = obj.find(k);
        return (it != obj.end()) ? &it->second : nullptr;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& text) : mText(text) {}

    bool Parse(JsonVal& out, std::string& err) {
        SkipWs();
        if (!ParseValue(out, 0, err)) return false;
        SkipWs();
        if (mPos != mText.size()) {
            err = "Unexpected trailing characters in manifest JSON";
            return false;
        }
        return true;
    }

private:
    static constexpr int kMaxDepth = 32;

    void SkipWs() {
        while (mPos < mText.size() &&
               (mText[mPos] == ' ' || mText[mPos] == '\t' || mText[mPos] == '\r' || mText[mPos] == '\n')) {
            ++mPos;
        }
    }

    bool ParseValue(JsonVal& out, int depth, std::string& err) {
        if (depth > kMaxDepth) {
            err = "Manifest JSON exceeds maximum nesting depth";
            return false;
        }
        SkipWs();
        if (mPos >= mText.size()) {
            err = "Unexpected end of manifest JSON";
            return false;
        }
        const char c = mText[mPos];
        if (c == '{') return ParseObject(out, depth + 1, err);
        if (c == '[') return ParseArray(out, depth + 1, err);
        if (c == '"') {
            out = {};
            out.kind = JsonVal::Kind::String;
            return ParseString(out.sVal, err);
        }
        if (c == 't' && mText.compare(mPos, 4, "true") == 0) {
            mPos += 4;
            out = {};
            out.kind = JsonVal::Kind::Bool;
            out.bVal = true;
            return true;
        }
        if (c == 'f' && mText.compare(mPos, 5, "false") == 0) {
            mPos += 5;
            out = {};
            out.kind = JsonVal::Kind::Bool;
            out.bVal = false;
            return true;
        }
        if (c == 'n' && mText.compare(mPos, 4, "null") == 0) {
            mPos += 4;
            out = {};
            out.kind = JsonVal::Kind::Null;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return ParseNumber(out, err);
        }
        err = std::string("Unexpected token '") + c + "' in manifest JSON";
        return false;
    }

    bool ParseString(std::string& out, std::string& err) {
        if (mPos >= mText.size() || mText[mPos] != '"') {
            err = "Expected string quote";
            return false;
        }
        ++mPos;
        out.clear();
        while (mPos < mText.size()) {
            const unsigned char c = static_cast<unsigned char>(mText[mPos++]);
            if (c == '"') return true;
            if (c < 0x20u) {
                err = "Unescaped control character in JSON string";
                return false;
            }
            if (c == '\\') {
                if (mPos >= mText.size()) {
                    err = "Unterminated escape in JSON string";
                    return false;
                }
                const char esc = mText[mPos++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default:
                        err = std::string("Unsupported escape '\\") + esc + "' in JSON string";
                        return false;
                }
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
        err = "Unterminated string in manifest JSON";
        return false;
    }

    bool ParseNumber(JsonVal& out, std::string& err) {
        const size_t start = mPos;
        if (mPos < mText.size() && mText[mPos] == '-') ++mPos;
        if (mPos >= mText.size() || !std::isdigit(static_cast<unsigned char>(mText[mPos]))) {
            err = "Invalid number in manifest JSON";
            return false;
        }
        while (mPos < mText.size() && std::isdigit(static_cast<unsigned char>(mText[mPos]))) ++mPos;
        if (mPos < mText.size() && mText[mPos] == '.') {
            ++mPos;
            if (mPos >= mText.size() || !std::isdigit(static_cast<unsigned char>(mText[mPos]))) {
                err = "Invalid fractional number in manifest JSON";
                return false;
            }
            while (mPos < mText.size() && std::isdigit(static_cast<unsigned char>(mText[mPos]))) ++mPos;
        }
        if (mPos < mText.size() && (mText[mPos] == 'e' || mText[mPos] == 'E')) {
            ++mPos;
            if (mPos < mText.size() && (mText[mPos] == '+' || mText[mPos] == '-')) ++mPos;
            if (mPos >= mText.size() || !std::isdigit(static_cast<unsigned char>(mText[mPos]))) {
                err = "Invalid exponent in manifest JSON";
                return false;
            }
            while (mPos < mText.size() && std::isdigit(static_cast<unsigned char>(mText[mPos]))) ++mPos;
        }
        const std::string tok = mText.substr(start, mPos - start);
        char* endPtr = nullptr;
        const double val = std::strtod(tok.c_str(), &endPtr);
        if (!endPtr || endPtr != tok.c_str() + tok.size() || !std::isfinite(val)) {
            err = "Non-finite or malformed number in manifest JSON: " + tok;
            return false;
        }
        out = {};
        out.kind = JsonVal::Kind::Number;
        out.nVal = val;
        return true;
    }

    bool ParseArray(JsonVal& out, int depth, std::string& err) {
        ++mPos; // '['
        out = {};
        out.kind = JsonVal::Kind::Array;
        SkipWs();
        if (mPos < mText.size() && mText[mPos] == ']') {
            ++mPos;
            return true;
        }
        while (true) {
            JsonVal elem{};
            if (!ParseValue(elem, depth, err)) return false;
            out.arr.push_back(std::move(elem));
            SkipWs();
            if (mPos >= mText.size()) {
                err = "Unterminated array in manifest JSON";
                return false;
            }
            if (mText[mPos] == ']') {
                ++mPos;
                return true;
            }
            if (mText[mPos] != ',') {
                err = "Expected ',' or ']' in manifest JSON array";
                return false;
            }
            ++mPos;
        }
    }

    bool ParseObject(JsonVal& out, int depth, std::string& err) {
        ++mPos; // '{'
        out = {};
        out.kind = JsonVal::Kind::Object;
        SkipWs();
        if (mPos < mText.size() && mText[mPos] == '}') {
            ++mPos;
            return true;
        }
        while (true) {
            SkipWs();
            std::string key;
            if (!ParseString(key, err)) return false;
            SkipWs();
            if (mPos >= mText.size() || mText[mPos] != ':') {
                err = "Expected ':' after object key in manifest JSON";
                return false;
            }
            ++mPos;
            JsonVal val{};
            if (!ParseValue(val, depth, err)) return false;
            if (out.obj.find(key) != out.obj.end()) {
                err = "Duplicate key '" + key + "' in manifest JSON";
                return false;
            }
            out.obj.emplace(std::move(key), std::move(val));
            SkipWs();
            if (mPos >= mText.size()) {
                err = "Unterminated object in manifest JSON";
                return false;
            }
            if (mText[mPos] == '}') {
                ++mPos;
                return true;
            }
            if (mText[mPos] != ',') {
                err = "Expected ',' or '}' in manifest JSON object";
                return false;
            }
            ++mPos;
        }
    }

    const std::string& mText;
    size_t mPos = 0;
};

bool ParseTensorDescJson(const JsonVal& v, NeuralTensorDesc& out, std::string& err) {
    if (v.kind != JsonVal::Kind::Object) {
        err = "Tensor entry must be a JSON object";
        return false;
    }
    const JsonVal* nameV = v.Find("name");
    if (!nameV || nameV->kind != JsonVal::Kind::String || nameV->sVal.empty()) {
        err = "Tensor entry missing non-empty string 'name'";
        return false;
    }
    const JsonVal* shapeV = v.Find("shape");
    if (!shapeV || shapeV->kind != JsonVal::Kind::Array || shapeV->arr.empty() || shapeV->arr.size() > 4u) {
        err = "Tensor '" + nameV->sVal + "' requires 'shape' array of rank 1..4";
        return false;
    }
    out = {};
    out.name = nameV->sVal;
    out.rank = static_cast<uint32_t>(shapeV->arr.size());
    out.shape = {1, 1, 1, 1};
    for (size_t i = 0; i < shapeV->arr.size(); ++i) {
        const auto& dv = shapeV->arr[i];
        if (dv.kind != JsonVal::Kind::Number || dv.nVal < 1.0 ||
            std::floor(dv.nVal) != dv.nVal || dv.nVal > 1e12) {
            err = "Tensor '" + out.name + "' has invalid dimension at axis " + std::to_string(i);
            return false;
        }
        out.shape[i] = static_cast<int64_t>(dv.nVal);
    }
    if (!out.HasValidShape()) {
        err = "Tensor '" + out.name + "' shape overflows size_t";
        return false;
    }

    if (const JsonVal* dtV = v.Find("dtype")) {
        if (dtV->kind != JsonVal::Kind::String) {
            err = "Tensor '" + out.name + "' dtype must be string";
            return false;
        }
        const std::string low = ToLowerAscii(dtV->sVal);
        if (low == "fp32" || low == "float32") out.dtype = NeuralDType::Float32;
        else if (low == "fp16" || low == "float16") out.dtype = NeuralDType::Float16;
        else if (low == "int8") out.dtype = NeuralDType::Int8;
        else if (low == "int4") out.dtype = NeuralDType::Int4;
        else {
            err = "Tensor '" + out.name + "' unsupported dtype '" + dtV->sVal + "'";
            return false;
        }
    }
    if (const JsonVal* layV = v.Find("layout")) {
        if (layV->kind != JsonVal::Kind::String) {
            err = "Tensor '" + out.name + "' layout must be string";
            return false;
        }
        const std::string low = ToLowerAscii(layV->sVal);
        if (low == "nchw") out.layout = NeuralTensorLayout::NCHW;
        else if (low == "nhwc") out.layout = NeuralTensorLayout::NHWC;
        else {
            err = "Tensor '" + out.name + "' unsupported layout '" + layV->sVal + "'";
            return false;
        }
    }
    if (!out.HasValidShape() || out.ByteSize() == 0u) {
        err = "Tensor '" + out.name + "' byte size overflows size_t";
        return false;
    }
    return true;
}

bool ReadDoubleVector(const std::string& path, size_t expectedCount, std::vector<double>& out, std::string& err) {
    if (expectedCount > SIZE_MAX / sizeof(double)) {
        err = "Golden file '" + path + "' expected element count overflows byte size";
        return false;
    }
    std::vector<uint8_t> raw;
    if (!FileSystem::ReadBinary(path, raw)) {
        err = "Failed to read golden vector file: " + path;
        return false;
    }
    if ((raw.size() % sizeof(double)) != 0u || (raw.size() / sizeof(double)) != expectedCount) {
        err = "Golden file '" + path + "' size mismatch (got " + std::to_string(raw.size()) +
              " B, expected " + std::to_string(expectedCount * sizeof(double)) + " B)";
        return false;
    }
    out.resize(expectedCount);
    if (!raw.empty()) {
        std::memcpy(out.data(), raw.data(), raw.size());
    }
    for (size_t i = 0; i < out.size(); ++i) {
        if (!std::isfinite(out[i])) {
            err = "Golden file '" + path + "' contains non-finite value at index " + std::to_string(i);
            return false;
        }
    }
    return true;
}

bool PackDoublesToDtype(const std::vector<double>& src, NeuralDType dtype, std::vector<uint8_t>& dst, std::string& err) {
    const size_t n = src.size();
    if (dtype == NeuralDType::Float32) {
        if (n > SIZE_MAX / sizeof(float)) {
            err = "Golden input FP32 size overflows byte size";
            return false;
        }
        dst.resize(n * sizeof(float));
        auto* out = reinterpret_cast<float*>(dst.data());
        for (size_t i = 0; i < n; ++i) {
            const float f = static_cast<float>(src[i]);
            if (!std::isfinite(f)) {
                err = "Golden input overflows FP32 at index " + std::to_string(i);
                return false;
            }
            out[i] = f;
        }
        return true;
    }
    if (dtype == NeuralDType::Float16) {
        if (n > SIZE_MAX / sizeof(uint16_t)) {
            err = "Golden input FP16 size overflows byte size";
            return false;
        }
        dst.resize(n * sizeof(uint16_t));
        auto* out = reinterpret_cast<uint16_t*>(dst.data());
        for (size_t i = 0; i < n; ++i) {
            const float c = std::clamp(static_cast<float>(src[i]), -65504.0f, 65504.0f);
            out[i] = glm::packHalf1x16(c);
        }
        return true;
    }
    if (dtype == NeuralDType::Int8) {
        dst.resize(n);
        auto* out = reinterpret_cast<int8_t*>(dst.data());
        for (size_t i = 0; i < n; ++i) {
            const long v = std::lround(std::clamp(src[i], -128.0, 127.0));
            out[i] = static_cast<int8_t>(v);
        }
        return true;
    }
    err = "Unsupported dtype for golden vector packing";
    return false;
}

bool UnpackDtypeToDoubles(const std::vector<uint8_t>& src, size_t n, NeuralDType dtype, std::vector<double>& dst, std::string& err) {
    if (dtype == NeuralDType::Float32) {
        if (src.size() / sizeof(float) < n) {
            err = "Truncated FP32 buffer for golden output unpacking";
            return false;
        }
        dst.resize(n);
        const auto* in = reinterpret_cast<const float*>(src.data());
        for (size_t i = 0; i < n; ++i) dst[i] = static_cast<double>(in[i]);
        return true;
    }
    if (dtype == NeuralDType::Float16) {
        if (src.size() / sizeof(uint16_t) < n) {
            err = "Truncated FP16 buffer for golden output unpacking";
            return false;
        }
        dst.resize(n);
        const auto* in = reinterpret_cast<const uint16_t*>(src.data());
        for (size_t i = 0; i < n; ++i) dst[i] = static_cast<double>(glm::unpackHalf1x16(in[i]));
        return true;
    }
    if (dtype == NeuralDType::Int8) {
        if (src.size() < n) {
            err = "Truncated INT8 buffer for golden output unpacking";
            return false;
        }
        dst.resize(n);
        const auto* in = reinterpret_cast<const int8_t*>(src.data());
        for (size_t i = 0; i < n; ++i) dst[i] = static_cast<double>(in[i]);
        return true;
    }
    err = "Unsupported dtype for golden output unpacking";
    return false;
}

} // namespace

NeuralModelPackage ModelBundle::ToModelPackage() const {
    NeuralModelPackage pkg{};
    pkg.featureId = id;
    pkg.onnxPath = onnxPath;
    pkg.mnrwPath = mnrwPath;
    pkg.qnnBinPath = qnnBinPath;
    pkg.mtkPath = mtkPath;
    pkg.coreMlPath = coreMlPath;
    if (!inputs.empty()) pkg.inputDesc = inputs[0];
    if (!outputs.empty()) pkg.outputDesc = outputs[0];
    return pkg;
}

std::string ComputeSha256Hex(const uint8_t* data, size_t byteLen) {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };

    const uint64_t totalBits = static_cast<uint64_t>(byteLen) * 8ull;
    size_t offset = 0;
    while (byteLen - offset >= 64u) {
        Sha256Transform(state, data + offset);
        offset += 64u;
    }

    uint8_t tail[128]{};
    const size_t rem = byteLen - offset;
    if (rem > 0 && data) {
        std::memcpy(tail, data + offset, rem);
    }
    tail[rem] = 0x80u;
    const size_t padLen = (rem < 56u) ? 64u : 128u;
    for (int i = 0; i < 8; ++i) {
        tail[padLen - 1u - static_cast<size_t>(i)] = static_cast<uint8_t>((totalBits >> (i * 8)) & 0xFFu);
    }
    Sha256Transform(state, tail);
    if (padLen == 128u) {
        Sha256Transform(state, tail + 64u);
    }

    char hex[65]{};
    for (int i = 0; i < 8; ++i) {
        std::snprintf(hex + i * 8, 9, "%08x", state[i]);
    }
    return std::string(hex, 64u);
}

bool VerifyFileSha256(const std::string& filePath,
                      const std::string& expectedHex,
                      std::string& outActualHex,
                      std::string& outError) {
    outActualHex.clear();
    if (!IsValidSha256Hex(expectedHex)) {
        outError = "Invalid expected SHA-256 hex digest: '" + expectedHex + "'";
        return false;
    }
    std::vector<uint8_t> bytes;
    if (!FileSystem::ReadBinary(filePath, bytes)) {
        outError = "Cannot read file for SHA-256 verification: " + filePath;
        return false;
    }
    outActualHex = ComputeSha256Hex(bytes.empty() ? nullptr : bytes.data(), bytes.size());
    if (outActualHex != ToLowerAscii(expectedHex)) {
        outError = "SHA-256 mismatch for '" + filePath + "': expected=" + ToLowerAscii(expectedHex) +
                   " actual=" + outActualHex;
        return false;
    }
    return true;
}

bool IsSafeBundleRelativePath(const std::string& relPath) {
    if (relPath.empty()) return false;
    if (relPath[0] == '/' || relPath[0] == '\\') return false;
    for (unsigned char c : relPath) {
        if (c < 0x20u || c == ':' || c == '\\') return false;
    }
    size_t pos = 0;
    while (pos <= relPath.size()) {
        const size_t sep = relPath.find('/', pos);
        const std::string seg = (sep == std::string::npos) ? relPath.substr(pos) : relPath.substr(pos, sep - pos);
        if (seg.empty() || seg == ".." || seg == ".") return false;
        if (sep == std::string::npos) break;
        pos = sep + 1;
    }
    return true;
}

bool ParseModelBundleManifestJson(const std::string& jsonText,
                                  const std::string& bundleDir,
                                  ModelBundle& outBundle,
                                  std::string& outError) {
    outBundle = {};
    outBundle.bundleDir = bundleDir;

    JsonVal root{};
    JsonParser parser(jsonText);
    if (!parser.Parse(root, outError)) return false;
    if (root.kind != JsonVal::Kind::Object) {
        outError = "Manifest root must be a JSON object";
        return false;
    }

    const JsonVal* verV = root.Find("schema_version");
    if (!verV || verV->kind != JsonVal::Kind::Number || verV->nVal != 1.0) {
        outError = "Manifest requires integer schema_version == 1";
        return false;
    }
    outBundle.schemaVersion = 1u;

    const JsonVal* idV = root.Find("id");
    if (!idV || idV->kind != JsonVal::Kind::String || idV->sVal.empty()) {
        outError = "Manifest requires non-empty string 'id'";
        return false;
    }
    outBundle.id = idV->sVal;

    auto resolveRel = [&](const std::string& rel, const char* fieldName, std::string& dst) -> bool {
        if (!IsSafeBundleRelativePath(rel)) {
            outError = std::string("Unsafe relative path in field '") + fieldName + "': " + rel;
            return false;
        }
        dst = bundleDir.empty() ? rel : FileSystem::JoinPath(bundleDir, rel);
        return true;
    };

    const JsonVal* artsV = root.Find("artifacts");
    if (!artsV || artsV->kind != JsonVal::Kind::Object) {
        outError = "Manifest requires 'artifacts' object";
        return false;
    }
    auto readArtifact = [&](const char* key, const char* shaKey, std::string& outPath, std::string& outSha) -> bool {
        if (const JsonVal* pv = artsV->Find(key)) {
            if (pv->kind != JsonVal::Kind::String) {
                outError = std::string("Artifact '") + key + "' must be a string";
                return false;
            }
            if (!pv->sVal.empty() && !resolveRel(pv->sVal, key, outPath)) return false;
        }
        if (const JsonVal* sv = artsV->Find(shaKey)) {
            if (sv->kind != JsonVal::Kind::String) {
                outError = std::string("Digest '") + shaKey + "' must be a hex string";
                return false;
            }
            if (!sv->sVal.empty()) {
                if (!IsValidSha256Hex(sv->sVal)) {
                    outError = std::string("Invalid 64-hex SHA-256 in '") + shaKey + "'";
                    return false;
                }
                outSha = ToLowerAscii(sv->sVal);
            }
        }
        return true;
    };
    if (!readArtifact("onnx", "onnx_sha256", outBundle.onnxPath, outBundle.onnxSha256) ||
        !readArtifact("mnrw", "mnrw_sha256", outBundle.mnrwPath, outBundle.mnrwSha256) ||
        !readArtifact("qnn", "qnn_sha256", outBundle.qnnBinPath, outBundle.qnnSha256) ||
        !readArtifact("mtk", "mtk_sha256", outBundle.mtkPath, outBundle.mtkSha256) ||
        !readArtifact("coreml", "coreml_sha256", outBundle.coreMlPath, outBundle.coreMlSha256)) {
        return false;
    }
    if (outBundle.onnxPath.empty() && outBundle.mnrwPath.empty() &&
        outBundle.qnnBinPath.empty() && outBundle.mtkPath.empty() && outBundle.coreMlPath.empty()) {
        outError = "Manifest 'artifacts' must declare at least one model file";
        return false;
    }

    const JsonVal* insV = root.Find("inputs");
    const JsonVal* outsV = root.Find("outputs");
    if (!insV || insV->kind != JsonVal::Kind::Array || insV->arr.empty() ||
        !outsV || outsV->kind != JsonVal::Kind::Array || outsV->arr.empty()) {
        outError = "Manifest requires non-empty 'inputs' and 'outputs' arrays";
        return false;
    }
    for (const auto& iv : insV->arr) {
        NeuralTensorDesc td{};
        if (!ParseTensorDescJson(iv, td, outError)) return false;
        outBundle.inputs.push_back(std::move(td));
    }
    for (const auto& ov : outsV->arr) {
        NeuralTensorDesc td{};
        if (!ParseTensorDescJson(ov, td, outError)) return false;
        outBundle.outputs.push_back(std::move(td));
    }

    if (const JsonVal* gv = root.Find("golden")) {
        if (gv->kind != JsonVal::Kind::Object) {
            outError = "Manifest 'golden' must be a JSON object";
            return false;
        }
        outBundle.golden.present = true;
        auto readGoldenList = [&](const char* singleKey, const char* listKey, std::vector<std::string>& dst) -> bool {
            if (const JsonVal* lv = gv->Find(listKey)) {
                if (lv->kind != JsonVal::Kind::Array || lv->arr.empty()) {
                    outError = std::string("Golden '") + listKey + "' must be a non-empty array";
                    return false;
                }
                for (const auto& item : lv->arr) {
                    if (item.kind != JsonVal::Kind::String) {
                        outError = std::string("Golden '") + listKey + "' entries must be strings";
                        return false;
                    }
                    std::string resolved;
                    if (!resolveRel(item.sVal, listKey, resolved)) return false;
                    dst.push_back(std::move(resolved));
                }
                return true;
            }
            if (const JsonVal* sv = gv->Find(singleKey)) {
                if (sv->kind != JsonVal::Kind::String || sv->sVal.empty()) {
                    outError = std::string("Golden '") + singleKey + "' must be a non-empty string";
                    return false;
                }
                std::string resolved;
                if (!resolveRel(sv->sVal, singleKey, resolved)) return false;
                dst.push_back(std::move(resolved));
                return true;
            }
            outError = std::string("Golden missing '") + singleKey + "' or '" + listKey + "'";
            return false;
        };
        if (!readGoldenList("input_f64", "inputs_f64", outBundle.golden.inputPaths) ||
            !readGoldenList("output_f64", "outputs_f64", outBundle.golden.outputPaths)) {
            return false;
        }
        if (outBundle.golden.inputPaths.size() != outBundle.inputs.size() ||
            outBundle.golden.outputPaths.size() != outBundle.outputs.size()) {
            outError = "Golden input/output tensor file counts must match manifest inputs/outputs counts";
            return false;
        }
        if (const JsonVal* tolV = gv->Find("max_abs_err")) {
            if (tolV->kind != JsonVal::Kind::Number || tolV->nVal < 0.0 || !std::isfinite(tolV->nVal)) {
                outError = "Golden 'max_abs_err' must be a non-negative finite number";
                return false;
            }
            outBundle.golden.maxAbsErr = tolV->nVal;
        }
        if (const JsonVal* psnrV = gv->Find("min_psnr_db")) {
            if (psnrV->kind != JsonVal::Kind::Number || !std::isfinite(psnrV->nVal)) {
                outError = "Golden 'min_psnr_db' must be a finite number";
                return false;
            }
            outBundle.golden.minPsnrDb = psnrV->nVal;
        }
    }
    return true;
}

bool LoadModelBundle(const std::string& bundlePath,
                     ModelBundle& outBundle,
                     std::string& outError,
                     bool verifyHashes) {
    if (bundlePath.empty()) {
        outError = "ModelBundle path is empty";
        return false;
    }

    std::string manifestPath = bundlePath;
    std::string bundleDir = bundlePath;
    const bool isJson = bundlePath.size() >= 5u &&
                        ToLowerAscii(bundlePath.substr(bundlePath.size() - 5u)) == ".json";
    if (isJson) {
        const size_t slash = bundlePath.find_last_of("/\\");
        if (slash == std::string::npos) {
            bundleDir = ".";
        } else if (slash == 0u) {
            bundleDir = bundlePath.substr(0, 1);
        } else {
            bundleDir = bundlePath.substr(0, slash);
        }
    } else {
        manifestPath = FileSystem::JoinPath(bundlePath, "manifest.json");
    }

    std::vector<uint8_t> rawJson;
    if (!FileSystem::ReadBinary(manifestPath, rawJson) || rawJson.empty()) {
        outError = "Failed to read ModelBundle manifest: " + manifestPath;
        return false;
    }
    const std::string jsonText(reinterpret_cast<const char*>(rawJson.data()), rawJson.size());
    if (!ParseModelBundleManifestJson(jsonText, bundleDir, outBundle, outError)) {
        return false;
    }

    if (verifyHashes) {
        auto checkHash = [&](const std::string& path, const std::string& expected) -> bool {
            if (path.empty() || expected.empty()) return true;
            std::string actual;
            return VerifyFileSha256(path, expected, actual, outError);
        };
        if (!checkHash(outBundle.onnxPath, outBundle.onnxSha256) ||
            !checkHash(outBundle.mnrwPath, outBundle.mnrwSha256) ||
            !checkHash(outBundle.qnnBinPath, outBundle.qnnSha256) ||
            !checkHash(outBundle.mtkPath, outBundle.mtkSha256) ||
            !checkHash(outBundle.coreMlPath, outBundle.coreMlSha256)) {
            return false;
        }
    }
    return true;
}

bool RunModelBundleSelfTest(const std::string& bundlePath,
                            NeuralBackendKind preference,
                            std::string* outReport) {
    std::ostringstream log;
    ModelBundle bundle{};
    std::string err;
    if (!LoadModelBundle(bundlePath, bundle, err, true)) {
        log << "[FAIL] ModelBundle load/SHA-256 verification failed: " << err << "\n";
        if (outReport) *outReport = log.str();
        return false;
    }
    log << "[PASS] ModelBundle '" << bundle.id << "' manifest & SHA-256 verified (inputs="
        << bundle.inputs.size() << ", outputs=" << bundle.outputs.size() << ")\n";

    if (!bundle.golden.present) {
        log << "[FAIL] ModelBundle '" << bundle.id << "' does not define a 'golden' section for --model-self-test\n";
        if (outReport) *outReport = log.str();
        return false;
    }

    NeuralRuntimeManager mgr;
    mgr.Initialize();
    std::string fallbackReason;
    auto runtime = mgr.CreateRuntimeForPackage(bundle.ToModelPackage(), preference, fallbackReason);
    if (!runtime || !runtime->IsModelLoaded()) {
        log << "[FAIL] No external INeuralRuntime loaded bundle '" << bundle.id << "': " << fallbackReason << "\n";
        mgr.Shutdown();
        if (outReport) *outReport = log.str();
        return false;
    }
    if (preference != NeuralBackendKind::Auto && runtime->GetKind() != preference) {
        log << "[FAIL] Requested backend '" << NeuralBackendName(preference)
            << "' but runtime fell back to '" << runtime->GetName() << "'";
        if (!fallbackReason.empty()) {
            log << " (" << fallbackReason << ")";
        }
        log << "\n";
        runtime->Unload();
        mgr.Shutdown();
        if (outReport) *outReport = log.str();
        return false;
    }
    log << "[PASS] Loaded ModelBundle on runtime: " << runtime->GetName() << "\n";

    // Prepare & validate multi-tensor golden inputs and golden expected outputs BEFORE allocating output buffers
    std::vector<std::vector<uint8_t>> inRawBufs(bundle.inputs.size());
    std::vector<NamedTensorView> inViews(bundle.inputs.size());
    for (size_t i = 0; i < bundle.inputs.size(); ++i) {
        std::vector<double> goldenIn;
        if (!ReadDoubleVector(bundle.golden.inputPaths[i], bundle.inputs[i].ElementCount(), goldenIn, err) ||
            !PackDoublesToDtype(goldenIn, bundle.inputs[i].dtype, inRawBufs[i], err)) {
            log << "[FAIL] Golden input[" << i << "]: " << err << "\n";
            runtime->Unload();
            mgr.Shutdown();
            if (outReport) *outReport = log.str();
            return false;
        }
        inViews[i] = {bundle.inputs[i].name, inRawBufs[i].data(), nullptr, inRawBufs[i].size(), 0u, bundle.inputs[i]};
    }

    std::vector<std::vector<double>> expectedOutputs(bundle.outputs.size());
    std::vector<std::vector<uint8_t>> outRawBufs(bundle.outputs.size());
    std::vector<NamedTensorView> outViews(bundle.outputs.size());
    for (size_t i = 0; i < bundle.outputs.size(); ++i) {
        if (!ReadDoubleVector(bundle.golden.outputPaths[i], bundle.outputs[i].ElementCount(), expectedOutputs[i], err)) {
            log << "[FAIL] Golden output[" << i << "]: " << err << "\n";
            runtime->Unload();
            mgr.Shutdown();
            if (outReport) *outReport = log.str();
            return false;
        }
        const size_t outBytes = bundle.outputs[i].ByteSize();
        if (outBytes == 0u) {
            log << "[FAIL] Golden output[" << i << "]: invalid zero/overflowing byte size\n";
            runtime->Unload();
            mgr.Shutdown();
            if (outReport) *outReport = log.str();
            return false;
        }
        outRawBufs[i].assign(outBytes, 0u);
        outViews[i] = {bundle.outputs[i].name, outRawBufs[i].data(), nullptr, outRawBufs[i].size(), 0u, bundle.outputs[i]};
    }

    const float inferMs = runtime->InferNamedSync(inViews, outViews, err);
    if (inferMs < 0.0f) {
        log << "[FAIL] InferNamedSync failed: " << err << "\n";
        runtime->Unload();
        mgr.Shutdown();
        if (outReport) *outReport = log.str();
        return false;
    }
    log << "[PASS] InferNamedSync completed in " << inferMs << " ms\n";

    bool allOk = true;
    for (size_t i = 0; i < bundle.outputs.size(); ++i) {
        const auto& expected = expectedOutputs[i];
        std::vector<double> actual;
        if (!UnpackDtypeToDoubles(outRawBufs[i], bundle.outputs[i].ElementCount(), bundle.outputs[i].dtype, actual, err)) {
            log << "[FAIL] Golden output[" << i << "]: " << err << "\n";
            allOk = false;
            continue;
        }
        double maxAbs = 0.0;
        double sumSq = 0.0;
        double peak = 0.0;
        bool finiteOk = true;
        for (size_t k = 0; k < expected.size(); ++k) {
            if (!std::isfinite(actual[k])) {
                finiteOk = false;
                break;
            }
            const double diff = std::abs(actual[k] - expected[k]);
            maxAbs = std::max(maxAbs, diff);
            sumSq += diff * diff;
            peak = std::max(peak, std::abs(expected[k]));
        }
        if (!finiteOk) {
            log << "[FAIL] Golden output[" << i << "] '" << bundle.outputs[i].name
                << "' | NON-FINITE output detected (NaN/Inf)\n";
            allOk = false;
            continue;
        }
        const double mse = expected.empty() ? 0.0 : (sumSq / static_cast<double>(expected.size()));
        const double refPeak = std::max(peak, 1.0);
        const double psnr = (mse <= 1e-24) ? 120.0 : (10.0 * std::log10((refPeak * refPeak) / mse));
        const bool ok = (maxAbs <= bundle.golden.maxAbsErr) && (psnr >= bundle.golden.minPsnrDb);
        log << (ok ? "[PASS] " : "[FAIL] ") << "Golden output[" << i << "] '" << bundle.outputs[i].name
            << "' | maxAbsErr=" << maxAbs << " (limit<=" << bundle.golden.maxAbsErr
            << "), PSNR=" << psnr << " dB (limit>=" << bundle.golden.minPsnrDb << " dB)\n";
        if (!ok) allOk = false;
    }

    runtime->Unload();
    mgr.Shutdown();
    if (outReport) *outReport = log.str();
    return allOk;
}

} // namespace mnr
