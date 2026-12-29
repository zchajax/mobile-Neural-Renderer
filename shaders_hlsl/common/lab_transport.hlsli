// Fixed-point E4/B3 lab. Every address is a 16-byte word, component type by field,
// not a packed C struct. See LabTransportPass.cpp and gi_lab/transport_check.py.
#ifndef MNR_LAB_TRANSPORT
#define MNR_LAB_TRANSPORT
#include "rhi_compat.hlsli"

MNR_BIND(0, 0) StructuredBuffer<uint4> labIn;
MNR_BIND(1, 0) RWStructuredBuffer<uint4> labWork;

static const float LAB_PI = 3.141592653589793;
static const uint LAB_N = 144;
static const uint LAB_K = 16;
static const uint LAB_D = 16;
static const uint LAB_CELLS = 32 * 16 * 32;

// Input: counts, grid min, cell size, (H0/P1 gains, H0/P2 gains); then boxes,
// lights, receiver rows [anchors, queries], and projection solid-angle tables.
uint BoxCount()    { return labIn[0].x; }
uint LightCount()  { return labIn[0].y; }
uint AnchorCount() { return labIn[0].z; }
uint RowCount()    { return labIn[0].z + labIn[0].w; }
float3 GridMin()   { return asfloat(labIn[1].xyz); }
float3 CellSize()  { return asfloat(labIn[2].xyz); }
// (center,stableId), (half,cos), (albedo,sin), (quantized half,_), (broad half,_)
uint BoxBase(uint b) { return 4 + b * 5; }
// (pos,PCG seed), (axis,softeningSq), (intensity,innerCos), (outerCos,tanHalfFov|0,LUT base,work base)
uint LightBase(uint l) { return BoxBase(BoxCount()) + l * 4; }
// (pos,stableId), (normal,area), (albedo,_)
uint RowBase(uint r) { return LightBase(LightCount()) + r * 3; }
float3 ToLocal(float3 v, float c, float s) { return float3(c*v.x - s*v.z, v.y, s*v.x + c*v.z); }

// Output: grid cells (uint2 mask,0,0), D edges per row (index,mass,visible,0),
// two float4s (calibrated RGB,0) per row. Each light then has a variable-length block.
uint EdgeBase(uint r) { return LAB_CELLS + r * LAB_D; }
uint FinalBase(uint r) { return EdgeBase(RowCount()) + r * 2; }
uint TexelCount(uint l) { return labIn[LightBase(l) + 3].y == 0 ? 6144 : 1024; }
// (valid texels, sum of weights, N or 0, K or 0), then K representative indices .x
uint MetaBase(uint l) { return labIn[LightBase(l) + 3].w; }
uint RepBase(uint l) { return MetaBase(l) + 1; }
// N * (pos,stableId), (normal,area), (B_unit,texelIndex), (clusterId,0,0,0)
uint VplBase(uint l, uint i) { return RepBase(l) + LAB_K + i * 4; }
// 32 contiguous FP32 features, (16-bit visibility mask,0,0,0), (P1,0), (P1+second hop,0)
uint FeatureBase(uint l, uint r) { return VplBase(l, LAB_N) + r * 11; }
// Per 64 texels: (weight sum,valid count,inclusive block CDF in weight units,0).
uint BlockBase(uint l) { return FeatureBase(l, RowCount()); }
// Texels: (pos,stableId), (normal,area), (flux,weight). Misses are zero.
uint TexelBase(uint l, uint i) { return BlockBase(l) + TexelCount(l) / 64 + i * 3; }
#endif
