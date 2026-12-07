#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    VkDeviceSize size;
    VkDeviceAddress addr;
} GpuBuf;

typedef struct {
    VkInstance inst;
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue queue;
    uint32_t q_family;
    VkCommandPool pool;
    char gpu_name[256];

    PFN_vkGetAccelerationStructureBuildSizesKHR pfnGetASBuildSizes;
    PFN_vkCreateAccelerationStructureKHR pfnCreateAS;
    PFN_vkDestroyAccelerationStructureKHR pfnDestroyAS;
    PFN_vkCmdBuildAccelerationStructuresKHR pfnCmdBuildAS;
    PFN_vkGetAccelerationStructureDeviceAddressKHR pfnGetASAddr;
} RtCtx;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static uint32_t find_mem_type(VkPhysicalDevice phys, uint32_t bits, VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props) {
            return i;
        }
    }
    return UINT32_MAX;
}

static int create_buf(const RtCtx *ctx, VkDeviceSize size, VkBufferUsageFlags usage,
                      VkMemoryPropertyFlags props, int need_addr, GpuBuf *out) {
    memset(out, 0, sizeof(*out));
    out->size = size > 0 ? size : 16;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = out->size,
        .usage = usage | (need_addr ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0),
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (vkCreateBuffer(ctx->dev, &bci, NULL, &out->buf) != VK_SUCCESS) return -1;

    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(ctx->dev, out->buf, &mr);
    uint32_t mt = find_mem_type(ctx->phys, mr.memoryTypeBits, props);
    if (mt == UINT32_MAX) return -2;

    VkMemoryAllocateFlagsInfo flags = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        .flags = need_addr ? VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT : 0,
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = need_addr ? &flags : NULL,
        .allocationSize = mr.size,
        .memoryTypeIndex = mt,
    };
    if (vkAllocateMemory(ctx->dev, &mai, NULL, &out->mem) != VK_SUCCESS) return -3;
    if (vkBindBufferMemory(ctx->dev, out->buf, out->mem, 0) != VK_SUCCESS) return -4;

    if (need_addr) {
        VkBufferDeviceAddressInfo ai = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            .buffer = out->buf,
        };
        out->addr = vkGetBufferDeviceAddress(ctx->dev, &ai);
    }
    return 0;
}

static void destroy_buf(const RtCtx *ctx, GpuBuf *b) {
    if (b->buf) vkDestroyBuffer(ctx->dev, b->buf, NULL);
    if (b->mem) vkFreeMemory(ctx->dev, b->mem, NULL);
    memset(b, 0, sizeof(*b));
}

static int run_one_shot(const RtCtx *ctx, void (*record)(VkCommandBuffer, void *), void *ud) {
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = ctx->pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cb = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(ctx->dev, &cbai, &cb) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkBeginCommandBuffer(cb, &bi);
    record(cb, ud);
    vkEndCommandBuffer(cb);

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb,
    };
    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    vkCreateFence(ctx->dev, &fci, NULL, &fence);
    VkResult r = vkQueueSubmit(ctx->queue, 1, &si, fence);
    if (r == VK_SUCCESS) {
        r = vkWaitForFences(ctx->dev, 1, &fence, VK_TRUE, UINT64_MAX);
    }
    vkDestroyFence(ctx->dev, fence, NULL);
    vkFreeCommandBuffers(ctx->dev, ctx->pool, 1, &cb);
    return (r == VK_SUCCESS) ? 0 : -2;
}

typedef struct { VkBuffer src; VkBuffer dst; VkDeviceSize size; } CopyArgs;
static void rec_copy(VkCommandBuffer cb, void *ud) {
    CopyArgs *a = (CopyArgs *)ud;
    VkBufferCopy reg = { 0, 0, a->size };
    vkCmdCopyBuffer(cb, a->src, a->dst, 1, &reg);
}

static int upload_device_buf(const RtCtx *ctx, const void *data, VkDeviceSize size,
                             VkBufferUsageFlags usage, int need_addr, GpuBuf *out) {
    GpuBuf stg;
    if (create_buf(ctx, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                   0, &stg) != 0) return -10;
    void *mapped = NULL;
    if (vkMapMemory(ctx->dev, stg.mem, 0, size, 0, &mapped) != VK_SUCCESS) {
        destroy_buf(ctx, &stg);
        return -11;
    }
    memcpy(mapped, data, (size_t)size);
    vkUnmapMemory(ctx->dev, stg.mem);

    if (create_buf(ctx, size, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, need_addr, out) != 0) {
        destroy_buf(ctx, &stg);
        return -12;
    }
    CopyArgs ca = { stg.buf, out->buf, size };
    int rc = run_one_shot(ctx, rec_copy, &ca);
    destroy_buf(ctx, &stg);
    return rc;
}

static int download_device_buf(const RtCtx *ctx, const GpuBuf *src, void *dst, VkDeviceSize size) {
    GpuBuf stg;
    if (create_buf(ctx, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                   0, &stg) != 0) return -20;
    CopyArgs ca = { src->buf, stg.buf, size };
    int rc = run_one_shot(ctx, rec_copy, &ca);
    if (rc == 0) {
        void *mapped = NULL;
        if (vkMapMemory(ctx->dev, stg.mem, 0, size, 0, &mapped) == VK_SUCCESS) {
            memcpy(dst, mapped, (size_t)size);
            vkUnmapMemory(ctx->dev, stg.mem);
        } else {
            rc = -21;
        }
    }
    destroy_buf(ctx, &stg);
    return rc;
}

static int init_ctx(RtCtx *ctx, int require_f64) {
    memset(ctx, 0, sizeof(*ctx));
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "bioem-rt",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    if (vkCreateInstance(&ici, NULL, &ctx->inst) != VK_SUCCESS) return -1;

    uint32_t dev_cnt = 0;
    vkEnumeratePhysicalDevices(ctx->inst, &dev_cnt, NULL);
    if (dev_cnt == 0) return -2;
    VkPhysicalDevice *devs = calloc(dev_cnt, sizeof(VkPhysicalDevice));
    vkEnumeratePhysicalDevices(ctx->inst, &dev_cnt, devs);

    ctx->phys = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < dev_cnt; ++i) {
        uint32_t ec = 0;
        vkEnumerateDeviceExtensionProperties(devs[i], NULL, &ec, NULL);
        VkExtensionProperties *exts = calloc(ec, sizeof(VkExtensionProperties));
        vkEnumerateDeviceExtensionProperties(devs[i], NULL, &ec, exts);
        int has_as = 0, has_rq = 0, has_dho = 0;
        for (uint32_t j = 0; j < ec; ++j) {
            if (!strcmp(exts[j].extensionName, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME)) has_as = 1;
            if (!strcmp(exts[j].extensionName, VK_KHR_RAY_QUERY_EXTENSION_NAME)) has_rq = 1;
            if (!strcmp(exts[j].extensionName, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME)) has_dho = 1;
        }
        free(exts);
        VkPhysicalDeviceFeatures feats;
        vkGetPhysicalDeviceFeatures(devs[i], &feats);
        if (has_as && has_rq && has_dho && (!require_f64 || feats.shaderFloat64)) {
            VkPhysicalDeviceProperties props;
            vkGetPhysicalDeviceProperties(devs[i], &props);
            ctx->phys = devs[i];
            snprintf(ctx->gpu_name, sizeof(ctx->gpu_name), "%s", props.deviceName);
            break;
        }
    }
    free(devs);
    if (ctx->phys == VK_NULL_HANDLE) return -3;

    uint32_t qfc = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->phys, &qfc, NULL);
    VkQueueFamilyProperties *qfp = calloc(qfc, sizeof(VkQueueFamilyProperties));
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->phys, &qfc, qfp);
    ctx->q_family = UINT32_MAX;
    for (uint32_t i = 0; i < qfc; ++i) {
        if (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            ctx->q_family = i;
            break;
        }
    }
    free(qfp);
    if (ctx->q_family == UINT32_MAX) return -4;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = ctx->q_family,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    const char *req_exts[] = {
        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
        VK_KHR_RAY_QUERY_EXTENSION_NAME,
        VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
    };
    VkPhysicalDeviceRayQueryFeaturesKHR rq_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
        .rayQuery = VK_TRUE,
    };
    VkPhysicalDeviceAccelerationStructureFeaturesKHR as_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
        .pNext = &rq_feat,
        .accelerationStructure = VK_TRUE,
    };
    VkPhysicalDeviceBufferDeviceAddressFeatures bda_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
        .pNext = &as_feat,
        .bufferDeviceAddress = VK_TRUE,
    };
    VkPhysicalDeviceFeatures enabled_feats = {0};
    if (require_f64) enabled_feats.shaderFloat64 = VK_TRUE;

    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &bda_feat,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 3,
        .ppEnabledExtensionNames = req_exts,
        .pEnabledFeatures = &enabled_feats,
    };
    if (vkCreateDevice(ctx->phys, &dci, NULL, &ctx->dev) != VK_SUCCESS) return -5;
    vkGetDeviceQueue(ctx->dev, ctx->q_family, 0, &ctx->queue);

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
        .queueFamilyIndex = ctx->q_family,
    };
    if (vkCreateCommandPool(ctx->dev, &cpci, NULL, &ctx->pool) != VK_SUCCESS) return -6;

    ctx->pfnGetASBuildSizes = (PFN_vkGetAccelerationStructureBuildSizesKHR)
        vkGetDeviceProcAddr(ctx->dev, "vkGetAccelerationStructureBuildSizesKHR");
    ctx->pfnCreateAS = (PFN_vkCreateAccelerationStructureKHR)
        vkGetDeviceProcAddr(ctx->dev, "vkCreateAccelerationStructureKHR");
    ctx->pfnDestroyAS = (PFN_vkDestroyAccelerationStructureKHR)
        vkGetDeviceProcAddr(ctx->dev, "vkDestroyAccelerationStructureKHR");
    ctx->pfnCmdBuildAS = (PFN_vkCmdBuildAccelerationStructuresKHR)
        vkGetDeviceProcAddr(ctx->dev, "vkCmdBuildAccelerationStructuresKHR");
    ctx->pfnGetASAddr = (PFN_vkGetAccelerationStructureDeviceAddressKHR)
        vkGetDeviceProcAddr(ctx->dev, "vkGetAccelerationStructureDeviceAddressKHR");
    if (!ctx->pfnGetASBuildSizes || !ctx->pfnCreateAS || !ctx->pfnDestroyAS ||
        !ctx->pfnCmdBuildAS || !ctx->pfnGetASAddr) return -7;
    return 0;
}

static void destroy_ctx(RtCtx *ctx) {
    if (ctx->pool) vkDestroyCommandPool(ctx->dev, ctx->pool, NULL);
    if (ctx->dev) vkDestroyDevice(ctx->dev, NULL);
    if (ctx->inst) vkDestroyInstance(ctx->inst, NULL);
    memset(ctx, 0, sizeof(*ctx));
}

typedef struct {
    const RtCtx *ctx;
    VkAccelerationStructureBuildGeometryInfoKHR info;
    VkAccelerationStructureBuildRangeInfoKHR range;
} BuildAsArgs;

static void rec_build_as(VkCommandBuffer cb, void *ud) {
    BuildAsArgs *a = (BuildAsArgs *)ud;
    const VkAccelerationStructureBuildRangeInfoKHR *pr = &a->range;
    a->ctx->pfnCmdBuildAS(cb, 1, &a->info, &pr);
}

typedef struct {
    VkAccelerationStructureKHR blas;
    GpuBuf blas_buf;
    VkAccelerationStructureKHR tlas;
    GpuBuf tlas_buf;
    GpuBuf vert_buf;
    GpuBuf idx_buf;
    GpuBuf inst_buf;
    double build_ms;
    uint64_t blas_bytes;
} AccelMesh;

static int build_triangle_bvh(const RtCtx *ctx, const float *verts_xyz, uint32_t n_verts,
                              const uint32_t *indices, uint32_t n_tris, AccelMesh *out) {
    memset(out, 0, sizeof(*out));
    double t0 = now_ms();

    VkBufferUsageFlags as_in = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    if (upload_device_buf(ctx, verts_xyz, (VkDeviceSize)n_verts * 3 * sizeof(float), as_in, 1, &out->vert_buf) != 0)
        return -30;
    if (upload_device_buf(ctx, indices, (VkDeviceSize)n_tris * 3 * sizeof(uint32_t), as_in, 1, &out->idx_buf) != 0)
        return -31;

    VkAccelerationStructureGeometryKHR geom = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
        .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
        .geometry.triangles = {
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
            .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
            .vertexData.deviceAddress = out->vert_buf.addr,
            .vertexStride = 3 * sizeof(float),
            .maxVertex = n_verts - 1,
            .indexType = VK_INDEX_TYPE_UINT32,
            .indexData.deviceAddress = out->idx_buf.addr,
        },
    };
    VkAccelerationStructureBuildGeometryInfoKHR binfo = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
        .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        .geometryCount = 1,
        .pGeometries = &geom,
    };
    VkAccelerationStructureBuildSizesInfoKHR sz = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
    };
    ctx->pfnGetASBuildSizes(ctx->dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &binfo, &n_tris, &sz);
    out->blas_bytes = (uint64_t)sz.accelerationStructureSize;

    if (create_buf(ctx, sz.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1, &out->blas_buf) != 0) return -32;
    VkAccelerationStructureCreateInfoKHR asci = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
        .buffer = out->blas_buf.buf,
        .size = sz.accelerationStructureSize,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
    };
    if (ctx->pfnCreateAS(ctx->dev, &asci, NULL, &out->blas) != VK_SUCCESS) return -33;

    GpuBuf scratch;
    if (create_buf(ctx, sz.buildScratchSize + 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1, &scratch) != 0) return -34;
    binfo.dstAccelerationStructure = out->blas;
    binfo.scratchData.deviceAddress = (scratch.addr + 255ull) & ~255ull;

    BuildAsArgs ba = { .ctx = ctx, .info = binfo, .range = { .primitiveCount = n_tris } };
    int rc = run_one_shot(ctx, rec_build_as, &ba);
    destroy_buf(ctx, &scratch);
    if (rc != 0) return -35;

    VkAccelerationStructureDeviceAddressInfoKHR dai = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
        .accelerationStructure = out->blas,
    };
    VkDeviceAddress blas_addr = ctx->pfnGetASAddr(ctx->dev, &dai);

    VkAccelerationStructureInstanceKHR inst = {0};
    inst.transform.matrix[0][0] = 1.0f;
    inst.transform.matrix[1][1] = 1.0f;
    inst.transform.matrix[2][2] = 1.0f;
    inst.mask = 0xFF;
    inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    inst.accelerationStructureReference = blas_addr;

    if (upload_device_buf(ctx, &inst, sizeof(inst), as_in, 1, &out->inst_buf) != 0) return -36;

    VkAccelerationStructureGeometryKHR tgeom = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
        .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
        .geometry.instances = {
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
            .data.deviceAddress = out->inst_buf.addr,
        },
    };
    VkAccelerationStructureBuildGeometryInfoKHR tinfo = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
        .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        .geometryCount = 1,
        .pGeometries = &tgeom,
    };
    uint32_t one = 1;
    VkAccelerationStructureBuildSizesInfoKHR tsz = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
    };
    ctx->pfnGetASBuildSizes(ctx->dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &tinfo, &one, &tsz);
    if (create_buf(ctx, tsz.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1, &out->tlas_buf) != 0) return -37;
    VkAccelerationStructureCreateInfoKHR tasci = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
        .buffer = out->tlas_buf.buf,
        .size = tsz.accelerationStructureSize,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
    };
    if (ctx->pfnCreateAS(ctx->dev, &tasci, NULL, &out->tlas) != VK_SUCCESS) return -38;

    if (create_buf(ctx, tsz.buildScratchSize + 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1, &scratch) != 0) return -39;
    tinfo.dstAccelerationStructure = out->tlas;
    tinfo.scratchData.deviceAddress = (scratch.addr + 255ull) & ~255ull;
    BuildAsArgs tba = { .ctx = ctx, .info = tinfo, .range = { .primitiveCount = 1 } };
    rc = run_one_shot(ctx, rec_build_as, &tba);
    destroy_buf(ctx, &scratch);
    if (rc != 0) return -40;

    out->build_ms = now_ms() - t0;
    return 0;
}

static void destroy_accel(const RtCtx *ctx, AccelMesh *m) {
    if (m->tlas) ctx->pfnDestroyAS(ctx->dev, m->tlas, NULL);
    if (m->blas) ctx->pfnDestroyAS(ctx->dev, m->blas, NULL);
    destroy_buf(ctx, &m->tlas_buf);
    destroy_buf(ctx, &m->blas_buf);
    destroy_buf(ctx, &m->inst_buf);
    destroy_buf(ctx, &m->idx_buf);
    destroy_buf(ctx, &m->vert_buf);
}

typedef struct {
    VkPipeline pipe;
    VkPipelineLayout layout;
    VkDescriptorSet dset;
    uint32_t n_queries;
    float t_max;
} DispatchArgs;

static void rec_dispatch(VkCommandBuffer cb, void *ud) {
    DispatchArgs *a = (DispatchArgs *)ud;
    struct { uint32_t n; float tmax; } pc = { a->n_queries, a->t_max };
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, a->pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, a->layout, 0, 1, &a->dset, 0, NULL);
    vkCmdPushConstants(cb, a->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    uint32_t groups = (a->n_queries + 127u) / 128u;
    vkCmdDispatch(cb, groups, 1, 1);
}

static int run_rt_compute(const RtCtx *ctx, const uint8_t *spv, size_t spv_len,
                          VkAccelerationStructureKHR tlas, const GpuBuf *ssbos, uint32_t n_ssbos,
                          uint32_t n_queries, float t_max, double *dispatch_ms_out) {
    VkDescriptorSetLayoutBinding bindings[8];
    bindings[0] = (VkDescriptorSetLayoutBinding){
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
    };
    for (uint32_t i = 0; i < n_ssbos; ++i) {
        bindings[1 + i] = (VkDescriptorSetLayoutBinding){
            .binding = 1 + i,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        };
    }
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1 + n_ssbos,
        .pBindings = bindings,
    };
    if (vkCreateDescriptorSetLayout(ctx->dev, &dslci, NULL, &dsl) != VK_SUCCESS) return -50;

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = 8,
    };
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    if (vkCreatePipelineLayout(ctx->dev, &plci, NULL, &layout) != VK_SUCCESS) return -51;

    VkShaderModule sm = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_len,
        .pCode = (const uint32_t *)spv,
    };
    if (vkCreateShaderModule(ctx->dev, &smci, NULL, &sm) != VK_SUCCESS) return -52;

    VkPipeline pipe = VK_NULL_HANDLE;
    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = sm,
            .pName = "main",
        },
        .layout = layout,
    };
    if (vkCreateComputePipelines(ctx->dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe) != VK_SUCCESS) return -53;

    VkDescriptorPoolSize psizes[2] = {
        { VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1 },
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, n_ssbos },
    };
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 2,
        .pPoolSizes = psizes,
    };
    vkCreateDescriptorPool(ctx->dev, &dpci, NULL, &dpool);
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dpool,
        .descriptorSetCount = 1,
        .pSetLayouts = &dsl,
    };
    vkAllocateDescriptorSets(ctx->dev, &dsai, &dset);

    VkWriteDescriptorSetAccelerationStructureKHR as_write = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
        .accelerationStructureCount = 1,
        .pAccelerationStructures = &tlas,
    };
    VkWriteDescriptorSet writes[8];
    VkDescriptorBufferInfo binfos[8];
    memset(writes, 0, sizeof(writes));
    writes[0] = (VkWriteDescriptorSet){
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .pNext = &as_write,
        .dstSet = dset,
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
    };
    for (uint32_t i = 0; i < n_ssbos; ++i) {
        binfos[i] = (VkDescriptorBufferInfo){ ssbos[i].buf, 0, ssbos[i].size };
        writes[1 + i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = dset,
            .dstBinding = 1 + i,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &binfos[i],
        };
    }
    vkUpdateDescriptorSets(ctx->dev, 1 + n_ssbos, writes, 0, NULL);

    DispatchArgs da = { pipe, layout, dset, n_queries, t_max };
    double t0 = now_ms();
    int rc = run_one_shot(ctx, rec_dispatch, &da);
    *dispatch_ms_out = now_ms() - t0;

    vkDestroyDescriptorPool(ctx->dev, dpool, NULL);
    vkDestroyPipeline(ctx->dev, pipe, NULL);
    vkDestroyShaderModule(ctx->dev, sm, NULL);
    vkDestroyPipelineLayout(ctx->dev, layout, NULL);
    vkDestroyDescriptorSetLayout(ctx->dev, dsl, NULL);
    return rc;
}

typedef struct {
    double blas_build_ms;
    double rt_dispatch_ms;
    uint64_t blas_bytes;
    char gpu_name[256];
} VkRtMetrics;

int vk_rt_point_in_tet(
    const uint8_t *spv, size_t spv_len,
    const float *verts_f32, const double *nodes_f64, uint32_t n_nodes,
    const uint32_t *tet_v_u32, uint32_t n_tets,
    const uint32_t *face_idx_u32, const int32_t *face_adj_i32, uint32_t n_faces,
    const double *queries_f64, uint32_t n_queries, float t_max,
    int32_t *out_res_i32, VkRtMetrics *metrics_out
) {
    RtCtx ctx;
    int rc = init_ctx(&ctx, 1);
    if (rc != 0) return rc;

    AccelMesh mesh;
    rc = build_triangle_bvh(&ctx, verts_f32, n_nodes, face_idx_u32, n_faces, &mesh);
    if (rc != 0) { destroy_ctx(&ctx); return rc; }

    GpuBuf ssbos[5] = {0};
    VkBufferUsageFlags sb = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    rc = upload_device_buf(&ctx, nodes_f64, (VkDeviceSize)n_nodes * 3 * sizeof(double), sb, 0, &ssbos[0]);
    if (rc == 0) rc = upload_device_buf(&ctx, tet_v_u32, (VkDeviceSize)n_tets * 4 * sizeof(uint32_t), sb, 0, &ssbos[1]);
    if (rc == 0) rc = upload_device_buf(&ctx, face_adj_i32, (VkDeviceSize)n_faces * 2 * sizeof(int32_t), sb, 0, &ssbos[2]);
    if (rc == 0) rc = upload_device_buf(&ctx, queries_f64, (VkDeviceSize)n_queries * 3 * sizeof(double), sb, 0, &ssbos[3]);
    VkDeviceSize out_bytes = (VkDeviceSize)n_queries * 2 * sizeof(int32_t);
    if (rc == 0) rc = create_buf(&ctx, out_bytes, sb | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &ssbos[4]);

    double disp_ms = 0.0;
    if (rc == 0) rc = run_rt_compute(&ctx, spv, spv_len, mesh.tlas, ssbos, 5, n_queries, t_max, &disp_ms);
    if (rc == 0) rc = download_device_buf(&ctx, &ssbos[4], out_res_i32, out_bytes);

    if (metrics_out) {
        metrics_out->blas_build_ms = mesh.build_ms;
        metrics_out->rt_dispatch_ms = disp_ms;
        metrics_out->blas_bytes = mesh.blas_bytes;
        snprintf(metrics_out->gpu_name, sizeof(metrics_out->gpu_name), "%s", ctx.gpu_name);
    }

    for (int i = 0; i < 5; ++i) destroy_buf(&ctx, &ssbos[i]);
    destroy_accel(&ctx, &mesh);
    destroy_ctx(&ctx);
    return rc;
}

int vk_rt_interface_probe(
    const uint8_t *spv, size_t spv_len,
    const float *verts_f32, uint32_t n_nodes,
    const uint32_t *face_idx_u32, const int32_t *face_lbl_i32, uint32_t n_faces,
    const float *rays_f32, uint32_t n_queries, float t_max,
    float *out_hits_f32, VkRtMetrics *metrics_out
) {
    RtCtx ctx;
    int rc = init_ctx(&ctx, 0);
    if (rc != 0) return rc;

    AccelMesh mesh;
    rc = build_triangle_bvh(&ctx, verts_f32, n_nodes, face_idx_u32, n_faces, &mesh);
    if (rc != 0) { destroy_ctx(&ctx); return rc; }

    GpuBuf ssbos[3] = {0};
    VkBufferUsageFlags sb = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    rc = upload_device_buf(&ctx, face_lbl_i32, (VkDeviceSize)n_faces * 2 * sizeof(int32_t), sb, 0, &ssbos[0]);
    if (rc == 0) rc = upload_device_buf(&ctx, rays_f32, (VkDeviceSize)n_queries * 6 * sizeof(float), sb, 0, &ssbos[1]);
    VkDeviceSize out_bytes = (VkDeviceSize)n_queries * 4 * sizeof(float);
    if (rc == 0) rc = create_buf(&ctx, out_bytes, sb | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &ssbos[2]);

    double disp_ms = 0.0;
    if (rc == 0) rc = run_rt_compute(&ctx, spv, spv_len, mesh.tlas, ssbos, 3, n_queries, t_max, &disp_ms);
    if (rc == 0) rc = download_device_buf(&ctx, &ssbos[2], out_hits_f32, out_bytes);

    if (metrics_out) {
        metrics_out->blas_build_ms = mesh.build_ms;
        metrics_out->rt_dispatch_ms = disp_ms;
        metrics_out->blas_bytes = mesh.blas_bytes;
        snprintf(metrics_out->gpu_name, sizeof(metrics_out->gpu_name), "%s", ctx.gpu_name);
    }

    for (int i = 0; i < 3; ++i) destroy_buf(&ctx, &ssbos[i]);
    destroy_accel(&ctx, &mesh);
    destroy_ctx(&ctx);
    return rc;
}
