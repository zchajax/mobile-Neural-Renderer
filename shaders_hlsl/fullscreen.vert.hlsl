// Fullscreen triangle vertex shader (3 vertices, no vertex buffer needed)
struct VsOut {
    float4 pos : SV_Position;
    [[vk::location(0)]] float2 uv : TEXCOORD0;
};

VsOut main(uint vertexId : SV_VertexID) {
    VsOut o;
    float2 pos = float2((vertexId << 1) & 2, vertexId & 2);
    o.uv = pos;
    o.pos = float4(pos * 2.0 - 1.0, 0.0, 1.0);
    return o;
}
