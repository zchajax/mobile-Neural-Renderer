// Shared ABI for GPU ZeroConservingAnchorGNN (2-hop, 29,356 FP32 params).
// Matches python/gi_lab/n3_gnn.py & python/gi_lab/export_lab_gnn_weights.py bit-closely.
// Portable across Vulkan 1.1 (SPIR-V) and Apple Metal 2.4 (MSL) without Int16/Float64.
#ifndef MNR_LAB_GNN_LAYOUT_HLSLI
#define MNR_LAB_GNN_LAYOUT_HLSLI

#include "lab_transport.hlsli"

// Binding 2 (labGnn) is used by ALL 6 GNN compute shaders; binding 3 (labGnnWeights) is trailing so
// DXC stripping of unused weights in node/resolve leaves contiguous [[id(0..2)]] for Metal 2.4 Argument Buffers.
MNR_BIND(2, 0) RWStructuredBuffer<float4> labGnn;
MNR_BIND(3, 0) StructuredBuffer<float> labGnnWeights;

// Canonical flat float offsets inside labGnnWeights (29,356 floats total)
static const uint GNN_OFF_EDGE_LN_W   = 0;     // (29)
static const uint GNN_OFF_EDGE_LN_B   = 29;    // (29)
static const uint GNN_OFF_EDGE_L1_W   = 58;    // (32, 29)
static const uint GNN_OFF_EDGE_L1_B   = 986;   // (32)
static const uint GNN_OFF_EDGE_L2_W   = 1018;  // (16, 32)
static const uint GNN_OFF_EDGE_L2_B   = 1530;  // (16)
static const uint GNN_OFF_LIFT_W      = 1546;  // (16, 6)
static const uint GNN_OFF_HOP_MIX_W   = 1642;  // (16, 16)
static const uint GNN_OFF_GATE_LN_W   = 1898;  // (26)
static const uint GNN_OFF_GATE_LN_B   = 1924;  // (26)
static const uint GNN_OFF_GATE_L1_W   = 1950;  // (64, 26)
static const uint GNN_OFF_GATE_L1_B   = 3614;  // (64)
static const uint GNN_OFF_GATE_L2_W   = 3678;  // (16, 64)
static const uint GNN_OFF_GATE_L2_B   = 4702;  // (16)
static const uint GNN_OFF_MSG_RGB0_W  = 4718;  // (3, 16)
static const uint GNN_OFF_MSG_RGB1_W  = 4766;  // (3, 16)
static const uint GNN_OFF_READ_LN0_W  = 4814;  // (103)
static const uint GNN_OFF_READ_LN0_B  = 4917;  // (103)
static const uint GNN_OFF_READ_L1_W   = 5020;  // (96, 103)
static const uint GNN_OFF_READ_L1_B   = 14908; // (96)
static const uint GNN_OFF_READ_LN1_W  = 15004; // (96)
static const uint GNN_OFF_READ_LN1_B  = 15100; // (96)
static const uint GNN_OFF_READ_L2_W   = 15196; // (96, 96)
static const uint GNN_OFF_READ_L2_B   = 24412; // (96)
static const uint GNN_OFF_READ_LN2_W  = 24508; // (96)
static const uint GNN_OFF_READ_LN2_B  = 24604; // (96)
static const uint GNN_OFF_READ_L3_W   = 24700; // (48, 96)
static const uint GNN_OFF_READ_L3_B   = 29308; // (48)

// labGnn float4 scratch addressing (16-byte words):
// Light-independent section:
//   [0 .. 3*R)               : node_geom (3 float4 per row = 10 floats + 2 pad)
//   [3*R .. 7*R)             : f_cap (4 float4 per row = 16 floats)
//   [7*R .. 71*R)            : eff_w (16 edges * 4 float4 = 64 float4 per row)
// Per-light section (stride = 16*R float4 per light):
//   + [0*R  .. 4*R)          : lat0 (4 float4 per row; valid for r < AnchorCount())
//   + [4*R  .. 8*R)          : lat1 (4 float4 per row; valid for r < AnchorCount())
//   + [8*R  .. 12*R)         : msg1 (4 float4 per row)
//   + [12*R .. 13*R)         : b3_1 (float4(b3_1.rgb, 0))
//   + [13*R .. 14*R)         : b3_max1 (float4(b3_max1.rgb, 0))
//   + [14*R .. 15*R)         : d_unit (float4(d_unit, 0, 0, 0))
//   + [15*R .. 16*R)         : t_out (float4(T_l.rgb, 0))
inline uint GnnNodeGeomBase(uint r)           { return r * 3u; }
inline uint GnnFCapBase(uint r)               { return 3u * RowCount() + r * 4u; }
inline uint GnnEffWBase(uint r, uint k)       { return 7u * RowCount() + (r * LAB_D + k) * 4u; }
inline uint GnnLightBase(uint l)              { return 71u * RowCount() + l * (16u * RowCount()); }
inline uint GnnLat0Base(uint l, uint r)       { return GnnLightBase(l) + r * 4u; }
inline uint GnnLat1Base(uint l, uint r)       { return GnnLightBase(l) + 4u * RowCount() + r * 4u; }
inline uint GnnMsg1Base(uint l, uint r)       { return GnnLightBase(l) + 8u * RowCount() + r * 4u; }
inline uint GnnB3Hop1Base(uint l, uint r)     { return GnnLightBase(l) + 12u * RowCount() + r; }
inline uint GnnMaxHop1Base(uint l, uint r)    { return GnnLightBase(l) + 13u * RowCount() + r; }
inline uint GnnDUnitBase(uint l, uint r)      { return GnnLightBase(l) + 14u * RowCount() + r; }
inline uint GnnTOutBase(uint l, uint r)       { return GnnLightBase(l) + 15u * RowCount() + r; }

inline float GnnReadFCap(uint r, uint k) {
    float4 w = labGnn[GnnFCapBase(r) + (k >> 2u)];
    uint lane = k & 3u;
    if (lane == 0u) return w.x;
    if (lane == 1u) return w.y;
    if (lane == 2u) return w.z;
    return w.w;
}

inline float GnnSafeSiLU(float x) {
    if (isnan(x) || isinf(x)) return 0.0;
    float c = clamp(-x, -40.0, 40.0);
    return x / (1.0 + exp(c));
}

inline float GnnSafeTanh(float x) {
    float c = clamp(x, -20.0, 20.0);
    float e2 = exp(-2.0 * abs(c));
    float t = (1.0 - e2) / (1.0 + e2);
    return (c >= 0.0) ? t : -t;
}

inline float GnnLhdr(float v) {
    return log(1.0 + max(v, 0.0) * 100.0);
}

inline float GnnLhdrSigned(float v) {
    float a = log(1.0 + abs(v) * 100.0);
    return (v > 0.0) ? a : ((v < 0.0) ? -a : 0.0);
}

inline float GnnFiniteNonNeg(float v) {
    return (isnan(v) || isinf(v) || v < 0.0) ? 0.0 : v;
}

inline float3 GnnFiniteNonNeg3(float3 v) {
    return float3(GnnFiniteNonNeg(v.x), GnnFiniteNonNeg(v.y), GnnFiniteNonNeg(v.z));
}

#endif // MNR_LAB_GNN_LAYOUT_HLSLI
