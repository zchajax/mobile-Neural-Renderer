#define CGLTF_IMPLEMENTATION
#define STB_IMAGE_IMPLEMENTATION
#include "scene/Scene.h"
#include "core/FileSystem.h"
#include "core/Log.h"
#include "rhi/VulkanResources.h"

#include <cgltf.h>
#include <stb_image.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace mnr {

namespace {

constexpr float kPi = 3.14159265359f;

void MakeBox(std::vector<Vertex>& v, std::vector<uint32_t>& idx, float sx = 1.0f, float sy = 1.0f, float sz = 1.0f, float uvScale = 1.0f) {
    const glm::vec3 normals[6] = {
        { 0, 0, 1}, { 0, 0,-1}, { 1, 0, 0},
        {-1, 0, 0}, { 0, 1, 0}, { 0,-1, 0}
    };
    const glm::vec3 tangents[6] = {
        { 1, 0, 0}, {-1, 0, 0}, { 0, 0,-1},
        { 0, 0, 1}, { 1, 0, 0}, { 1, 0, 0}
    };
    const glm::vec3 bitangents[6] = {
        { 0, 1, 0}, { 0, 1, 0}, { 0, 1, 0},
        { 0, 1, 0}, { 0, 0,-1}, { 0, 0, 1}
    };
    const glm::vec3 half(sx * 0.5f, sy * 0.5f, sz * 0.5f);

    for (int f = 0; f < 6; ++f) {
        uint32_t base = static_cast<uint32_t>(v.size());
        glm::vec3 n = normals[f];
        glm::vec3 t = tangents[f];
        glm::vec3 b = bitangents[f];
        const glm::vec2 corners[4] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
        for (int c = 0; c < 4; ++c) {
            glm::vec3 p = (n + t * corners[c].x + b * corners[c].y) * half;
            glm::vec2 uv = (corners[c] * 0.5f + 0.5f) * uvScale;
            v.push_back({p, n, uv, glm::vec4(1.0f)});
        }
        idx.insert(idx.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
    }
}

void MakeSphere(std::vector<Vertex>& v, std::vector<uint32_t>& idx, float radius = 0.5f, int rings = 24, int sectors = 36) {
    for (int r = 0; r <= rings; ++r) {
        float phi = kPi * static_cast<float>(r) / static_cast<float>(rings);
        float y = std::cos(phi);
        float sinPhi = std::sin(phi);
        for (int s = 0; s <= sectors; ++s) {
            float theta = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(sectors);
            glm::vec3 n(sinPhi * std::cos(theta), y, sinPhi * std::sin(theta));
            glm::vec2 uv(static_cast<float>(s) / sectors, static_cast<float>(r) / rings);
            v.push_back({n * radius, n, uv, glm::vec4(1.0f)});
        }
    }
    for (int r = 0; r < rings; ++r) {
        for (int s = 0; s < sectors; ++s) {
            uint32_t i0 = static_cast<uint32_t>(r * (sectors + 1) + s);
            uint32_t i1 = i0 + 1;
            uint32_t i2 = static_cast<uint32_t>((r + 1) * (sectors + 1) + s);
            uint32_t i3 = i2 + 1;
            idx.insert(idx.end(), {i0, i2, i1, i1, i2, i3});
        }
    }
}

void MakeTorus(std::vector<Vertex>& v, std::vector<uint32_t>& idx, float R = 0.85f, float r = 0.28f, int majorSeg = 48, int minorSeg = 24) {
    for (int i = 0; i <= majorSeg; ++i) {
        float u = 2.0f * kPi * static_cast<float>(i) / majorSeg;
        float cu = std::cos(u), su = std::sin(u);
        for (int j = 0; j <= minorSeg; ++j) {
            float w = 2.0f * kPi * static_cast<float>(j) / minorSeg;
            float cw = std::cos(w), sw = std::sin(w);
            glm::vec3 center(R * cu, 0.0f, R * su);
            glm::vec3 n(cw * cu, sw, cw * su);
            glm::vec3 p = center + n * r;
            glm::vec2 uv(static_cast<float>(i) / majorSeg * 4.0f, static_cast<float>(j) / minorSeg * 2.0f);
            v.push_back({p, glm::normalize(n), uv, glm::vec4(1.0f)});
        }
    }
    for (int i = 0; i < majorSeg; ++i) {
        for (int j = 0; j < minorSeg; ++j) {
            uint32_t i0 = static_cast<uint32_t>(i * (minorSeg + 1) + j);
            uint32_t i1 = i0 + 1;
            uint32_t i2 = static_cast<uint32_t>((i + 1) * (minorSeg + 1) + j);
            uint32_t i3 = i2 + 1;
            idx.insert(idx.end(), {i0, i1, i2, i1, i3, i2});
        }
    }
}

} // namespace

void Scene::CreateDefaultTextures(VulkanContext& ctx) {
    // Texture 0: 4x4 pure white
    std::vector<uint8_t> white(4 * 4 * 4, 255);
    mTextures.push_back(rhi::CreateTexture2DFromRGBA8(ctx, white.data(), 4, 4, true, "Tex_White"));

    // Texture 1: 256x256 high-frequency PBR checkerboard + micro-grid (ideal for testing NSS / NTC aliasing!)
    const uint32_t sz = 256;
    std::vector<uint8_t> checker(sz * sz * 4);
    for (uint32_t y = 0; y < sz; ++y) {
        for (uint32_t x = 0; x < sz; ++x) {
            bool tile = ((x / 32) + (y / 32)) % 2 == 0;
            bool fineLine = (x % 32 == 0) || (y % 32 == 0);
            bool subGrid = ((x % 8) == 0) || ((y % 8) == 0);
            uint8_t c = tile ? 215 : 58;
            if (subGrid) c = tile ? 190 : 75;
            if (fineLine) c = 240;
            size_t o = (static_cast<size_t>(y) * sz + x) * 4;
            checker[o + 0] = c;
            checker[o + 1] = c;
            checker[o + 2] = c;
            checker[o + 3] = 255;
        }
    }
    mTextures.push_back(rhi::CreateTexture2DFromRGBA8(ctx, checker.data(), sz, sz, true, "Tex_CheckerGrid"));

    // Texture 2: 256x256 colored diagonal stripe pattern (stress-tests edge reconstruction in neural upscalers)
    std::vector<uint8_t> stripes(sz * sz * 4);
    for (uint32_t y = 0; y < sz; ++y) {
        for (uint32_t x = 0; x < sz; ++x) {
            int d = static_cast<int>(x + y) % 32;
            uint8_t r = (d < 8) ? 235 : ((d < 16) ? 45 : 210);
            uint8_t g = (d < 8) ? 95  : ((d < 16) ? 165 : 215);
            uint8_t b = (d < 8) ? 55  : ((d < 16) ? 230 : 220);
            size_t o = (static_cast<size_t>(y) * sz + x) * 4;
            stripes[o + 0] = r;
            stripes[o + 1] = g;
            stripes[o + 2] = b;
            stripes[o + 3] = 255;
        }
    }
    mTextures.push_back(rhi::CreateTexture2DFromRGBA8(ctx, stripes.data(), sz, sz, true, "Tex_DiagonalStripes"));
}

uint32_t Scene::UploadMesh(VulkanContext& ctx, const std::vector<Vertex>& verts, const std::vector<uint32_t>& indices) {
    GpuMesh mesh{};
    mesh.indexCount = static_cast<uint32_t>(indices.size());
    mesh.vertexBuffer = rhi::CreateDeviceBufferWithData(
        ctx, verts.data(), verts.size() * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, "MeshVB");
    mesh.indexBuffer = rhi::CreateDeviceBufferWithData(
        ctx, indices.data(), indices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, "MeshIB");
    mMeshes.push_back(mesh);
    return static_cast<uint32_t>(mMeshes.size() - 1);
}

void Scene::BuildShowcaseScene(VulkanContext& ctx) {
    Destroy(ctx);
    mSceneName = "NeuralShowcase_PBR";
    CreateDefaultTextures(ctx);

    std::vector<Vertex> v;
    std::vector<uint32_t> idx;

    // Mesh 0: Floor box (tiled UV)
    MakeBox(v, idx, 14.0f, 0.2f, 14.0f, 6.0f);
    uint32_t floorMesh = UploadMesh(ctx, v, idx);

    // Mesh 1: Unit box
    v.clear(); idx.clear();
    MakeBox(v, idx, 1.0f, 1.0f, 1.0f, 1.0f);
    uint32_t boxMesh = UploadMesh(ctx, v, idx);

    // Mesh 2: Sphere
    v.clear(); idx.clear();
    MakeSphere(v, idx, 0.48f, 28, 40);
    uint32_t sphereMesh = UploadMesh(ctx, v, idx);

    // Mesh 3: Hero Torus
    v.clear(); idx.clear();
    MakeTorus(v, idx, 0.9f, 0.28f, 56, 28);
    uint32_t torusMesh = UploadMesh(ctx, v, idx);

    // 1. Checkered PBR floor
    {
        SceneObject o{};
        o.meshIndex = floorMesh;
        o.basePos = {0.0f, -0.1f, 0.0f};
        o.material = {{0.92f, 0.93f, 0.95f, 1.0f}, 0.35f, 0.05f, 0.0f, 1};
        mObjects.push_back(o);
    }

    // 2. Cornell-inspired back/side walls
    {
        SceneObject backWall{};
        backWall.meshIndex = boxMesh;
        backWall.basePos = {0.0f, 2.6f, -5.2f};
        backWall.scale = {11.0f, 5.4f, 0.25f};
        backWall.material = {{0.82f, 0.84f, 0.88f, 1.0f}, 0.78f, 0.0f, 0.0f, 1};
        mObjects.push_back(backWall);

        SceneObject leftWall{};
        leftWall.meshIndex = boxMesh;
        leftWall.basePos = {-5.4f, 2.6f, -1.0f};
        leftWall.scale = {0.25f, 5.4f, 8.6f};
        leftWall.material = {{0.85f, 0.22f, 0.18f, 1.0f}, 0.75f, 0.0f, 0.0f, 0};
        mObjects.push_back(leftWall);

        SceneObject rightWall{};
        rightWall.meshIndex = boxMesh;
        rightWall.basePos = {5.4f, 2.6f, -1.0f};
        rightWall.scale = {0.25f, 5.4f, 8.6f};
        rightWall.material = {{0.16f, 0.72f, 0.36f, 1.0f}, 0.75f, 0.0f, 0.0f, 0};
        mObjects.push_back(rightWall);
    }

    // 3. Thin high-frequency fence bars (classic sub-pixel aliasing / NSS reconstruction torture test!)
    for (int i = 0; i < 9; ++i) {
        SceneObject bar{};
        bar.meshIndex = boxMesh;
        bar.basePos = {-3.6f + i * 0.9f, 1.8f, -3.4f};
        bar.scale = {0.06f, 3.6f, 0.06f};
        bar.material = {{0.92f, 0.85f, 0.65f, 1.0f}, 0.25f, 0.85f, 0.0f, 0};
        mObjects.push_back(bar);
    }

    // 4. Centerpiece rotating metallic-striped Torus (strong dynamic Motion Vectors)
    {
        SceneObject hero{};
        hero.meshIndex = torusMesh;
        hero.basePos = {0.0f, 1.65f, 0.0f};
        hero.material = {{0.98f, 0.82f, 0.42f, 1.0f}, 0.22f, 0.85f, 0.0f, 2};
        hero.animated = true;
        hero.spinSpeed = 0.85f;
        mObjects.push_back(hero);
    }

    // 5. PBR Roughness/Metallic calibration spheres + orbiting satellites
    for (int i = 0; i < 5; ++i) {
        float t = static_cast<float>(i) / 4.0f;
        SceneObject s{};
        s.meshIndex = sphereMesh;
        s.basePos = {-2.8f + i * 1.4f, 0.55f, 1.9f};
        s.material = {{0.95f - 0.5f * t, 0.45f + 0.35f * t, 0.90f, 1.0f}, 0.12f + 0.78f * t, (i % 2 == 0) ? 0.95f : 0.05f, 0.0f, 0};
        mObjects.push_back(s);
    }

    // 6. Two orbiting colored spheres (testing temporal history disocclusion & anti-ghosting)
    for (int i = 0; i < 2; ++i) {
        SceneObject orb{};
        orb.meshIndex = sphereMesh;
        orb.basePos = {0.0f, 1.55f + 0.35f * i, 0.0f};
        orb.scale = glm::vec3(0.62f);
        orb.material = (i == 0)
                           ? PbrMaterial{{0.15f, 0.78f, 0.98f, 1.0f}, 0.18f, 0.2f, 0.25f, 0}
                           : PbrMaterial{{0.98f, 0.32f, 0.65f, 1.0f}, 0.22f, 0.7f, 0.20f, 2};
        orb.animated = true;
        orb.orbitRadius = 2.15f + 0.4f * i;
        orb.orbitSpeed = (i == 0) ? 1.1f : -0.85f;
        orb.orbitPhase = i * 3.14159f;
        orb.spinSpeed = 1.4f;
        mObjects.push_back(orb);
    }

    // 7. Textured pedestal cube
    {
        SceneObject ped{};
        ped.meshIndex = boxMesh;
        ped.basePos = {0.0f, 0.3f, 0.0f};
        ped.scale = {1.5f, 0.6f, 1.5f};
        ped.material = {{0.88f, 0.88f, 0.90f, 1.0f}, 0.42f, 0.15f, 0.0f, 2};
        mObjects.push_back(ped);
    }

    mCameraTarget = {0.0f, 1.35f, 0.0f};
    mCameraDistance = 7.4f;
    mElapsedTime = 0.0f;
    UpdateTransforms(false);
    // Sync prevModel == model on frame 0
    for (auto& o : mObjects) o.prevModel = o.model;

    MNR_LOG_INFO("Built showcase scene '%s' (%zu meshes, %zu objects, %zu textures)",
                 mSceneName.c_str(), mMeshes.size(), mObjects.size(), mTextures.size());
}

bool Scene::LoadGltf(VulkanContext& ctx, const std::string& gltfPath) {
    std::vector<uint8_t> raw;
    if (!FileSystem::ReadBinary(gltfPath, raw) || raw.empty()) {
        MNR_LOG_ERROR("Cannot read glTF file: %s", gltfPath.c_str());
        return false;
    }

    cgltf_options options{};
    cgltf_data* data = nullptr;
    cgltf_result res = cgltf_parse(&options, raw.data(), raw.size(), &data);
    if (res != cgltf_result_success) {
        MNR_LOG_ERROR("cgltf_parse failed (%d) for %s", static_cast<int>(res), gltfPath.c_str());
        return false;
    }

    res = cgltf_load_buffers(&options, data, gltfPath.c_str());
    if (res != cgltf_result_success) {
        MNR_LOG_ERROR("cgltf_load_buffers failed (%d) for %s", static_cast<int>(res), gltfPath.c_str());
        cgltf_free(data);
        return false;
    }

    Destroy(ctx);
    mSceneName = gltfPath;
    CreateDefaultTextures(ctx);

    // Load up to remaining texture slots from glTF images
    std::vector<uint32_t> imgToTexIndex(data->images_count, 0);
    std::string baseDir = gltfPath;
    size_t slash = baseDir.find_last_of("/\\");
    baseDir = (slash != std::string::npos) ? baseDir.substr(0, slash) : ".";

    for (size_t i = 0; i < data->images_count && mTextures.size() < kMaxTextures; ++i) {
        const cgltf_image& img = data->images[i];
        int w = 0, h = 0, comp = 0;
        stbi_uc* pixels = nullptr;
        if (img.buffer_view && img.buffer_view->buffer->data) {
            const uint8_t* ptr = static_cast<const uint8_t*>(img.buffer_view->buffer->data) + img.buffer_view->offset;
            pixels = stbi_load_from_memory(ptr, static_cast<int>(img.buffer_view->size), &w, &h, &comp, 4);
        } else if (img.uri) {
            std::string texPath = FileSystem::JoinPath(baseDir, img.uri);
            std::vector<uint8_t> texBytes;
            if (FileSystem::ReadBinary(texPath, texBytes)) {
                pixels = stbi_load_from_memory(texBytes.data(), static_cast<int>(texBytes.size()), &w, &h, &comp, 4);
            }
        }
        if (pixels && w > 0 && h > 0) {
            imgToTexIndex[i] = static_cast<uint32_t>(mTextures.size());
            mTextures.push_back(rhi::CreateTexture2DFromRGBA8(ctx, pixels, static_cast<uint32_t>(w), static_cast<uint32_t>(h), true, "Tex_glTF"));
            stbi_image_free(pixels);
        }
    }

    glm::vec3 minB(std::numeric_limits<float>::max());
    glm::vec3 maxB(std::numeric_limits<float>::lowest());

    for (size_t n = 0; n < data->nodes_count; ++n) {
        const cgltf_node& node = data->nodes[n];
        if (!node.mesh) continue;

        float worldMatRaw[16];
        cgltf_node_transform_world(&node, worldMatRaw);
        glm::mat4 nodeWorld = glm::make_mat4(worldMatRaw);

        for (size_t p = 0; p < node.mesh->primitives_count; ++p) {
            const cgltf_primitive& prim = node.mesh->primitives[p];
            if (prim.type != cgltf_primitive_type_triangles) continue;

            const cgltf_accessor* posAcc = nullptr;
            const cgltf_accessor* normAcc = nullptr;
            const cgltf_accessor* uvAcc = nullptr;
            for (size_t a = 0; a < prim.attributes_count; ++a) {
                if (prim.attributes[a].type == cgltf_attribute_type_position) posAcc = prim.attributes[a].data;
                else if (prim.attributes[a].type == cgltf_attribute_type_normal) normAcc = prim.attributes[a].data;
                else if (prim.attributes[a].type == cgltf_attribute_type_texcoord && prim.attributes[a].index == 0) uvAcc = prim.attributes[a].data;
            }
            if (!posAcc) continue;

            std::vector<Vertex> verts(posAcc->count);
            for (size_t k = 0; k < posAcc->count; ++k) {
                float pos[3] = {0, 0, 0};
                cgltf_accessor_read_float(posAcc, k, pos, 3);
                verts[k].pos = {pos[0], pos[1], pos[2]};
                glm::vec3 wp = glm::vec3(nodeWorld * glm::vec4(verts[k].pos, 1.0f));
                minB = glm::min(minB, wp);
                maxB = glm::max(maxB, wp);

                if (normAcc) {
                    float nrm[3] = {0, 1, 0};
                    cgltf_accessor_read_float(normAcc, k, nrm, 3);
                    verts[k].normal = glm::normalize(glm::vec3(nrm[0], nrm[1], nrm[2]));
                } else {
                    verts[k].normal = {0.0f, 1.0f, 0.0f};
                }
                if (uvAcc) {
                    float uv[2] = {0, 0};
                    cgltf_accessor_read_float(uvAcc, k, uv, 2);
                    verts[k].uv = {uv[0], uv[1]};
                }
                verts[k].color = glm::vec4(1.0f);
            }

            std::vector<uint32_t> indices;
            if (prim.indices) {
                indices.resize(prim.indices->count);
                for (size_t k = 0; k < prim.indices->count; ++k) {
                    indices[k] = static_cast<uint32_t>(cgltf_accessor_read_index(prim.indices, k));
                }
            } else {
                indices.resize(verts.size());
                for (size_t k = 0; k < verts.size(); ++k) indices[k] = static_cast<uint32_t>(k);
            }

            uint32_t meshIdx = UploadMesh(ctx, verts, indices);
            SceneObject obj{};
            obj.meshIndex = meshIdx;
            obj.model = nodeWorld;
            obj.prevModel = nodeWorld;
            obj.animated = false;

            if (prim.material && prim.material->has_pbr_metallic_roughness) {
                const auto& pbr = prim.material->pbr_metallic_roughness;
                obj.material.baseColor = {pbr.base_color_factor[0], pbr.base_color_factor[1],
                                          pbr.base_color_factor[2], pbr.base_color_factor[3]};
                obj.material.metallic = pbr.metallic_factor;
                obj.material.roughness = std::clamp(pbr.roughness_factor, 0.04f, 1.0f);
                if (pbr.base_color_texture.texture && pbr.base_color_texture.texture->image) {
                    size_t imgIdx = static_cast<size_t>(pbr.base_color_texture.texture->image - data->images);
                    if (imgIdx < imgToTexIndex.size()) {
                        obj.material.textureIndex = imgToTexIndex[imgIdx];
                    }
                }
            }
            mObjects.push_back(obj);
        }
    }

    cgltf_free(data);

    if (mObjects.empty()) {
        MNR_LOG_WARN("glTF scene contained no triangle primitives, falling back to Showcase.");
        BuildShowcaseScene(ctx);
        return false;
    }

    glm::vec3 center = 0.5f * (minB + maxB);
    float radius = glm::length(maxB - minB) * 0.5f;
    mCameraTarget = center;
    mCameraDistance = std::max(1.5f, radius * 2.2f);
    MNR_LOG_INFO("Loaded glTF '%s': %zu meshes, %zu objects, %zu textures",
                 gltfPath.c_str(), mMeshes.size(), mObjects.size(), mTextures.size());
    return true;
}

void Scene::UpdateTransforms(bool savePrev) {
    for (auto& o : mObjects) {
        if (savePrev) o.prevModel = o.model;
        if (!o.animated && o.scale == glm::vec3(1.0f) && o.basePos == glm::vec3(0.0f) && o.model != glm::mat4(1.0f)) {
            continue; // Preserve static glTF world matrix
        }
        glm::vec3 pos = o.basePos;
        if (o.animated && o.orbitRadius > 0.0f) {
            float a = mElapsedTime * o.orbitSpeed + o.orbitPhase;
            pos.x += std::cos(a) * o.orbitRadius;
            pos.z += std::sin(a) * o.orbitRadius;
            pos.y += 0.25f * std::sin(a * 2.0f);
        }
        glm::mat4 m = glm::translate(glm::mat4(1.0f), pos);
        if (o.animated && std::abs(o.spinSpeed) > 1e-4f) {
            m = glm::rotate(m, mElapsedTime * o.spinSpeed, glm::vec3(0.35f, 1.0f, 0.2f));
        }
        m = glm::scale(m, o.scale);
        o.model = m;
    }
}

void Scene::Update(float dt, bool animate) {
    if (animate) {
        mElapsedTime += dt;
    }
    UpdateTransforms(true);
}

void Scene::SetDeterministicTime(float timeSec) {
    mElapsedTime = timeSec;
    UpdateTransforms(true);
}

void Scene::Destroy(VulkanContext& ctx) {
    for (auto& m : mMeshes) {
        rhi::DestroyBuffer(ctx, m.vertexBuffer);
        rhi::DestroyBuffer(ctx, m.indexBuffer);
    }
    mMeshes.clear();
    for (auto& t : mTextures) {
        rhi::DestroyImage(ctx, t);
    }
    mTextures.clear();
    mObjects.clear();
}

} // namespace mnr
