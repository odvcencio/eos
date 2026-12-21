//go:build (linux || windows) && cgo

#include "recurrent_moe_vk.h"
#include "vulkan_abi.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
typedef HMODULE vkq4_lib;
static vkq4_lib vkq4_open_lib(void) { return LoadLibraryA("vulkan-1.dll"); }
static FARPROC vkq4_sym(vkq4_lib lib, const char *name) { return GetProcAddress(lib, name); }
static void vkq4_close_lib(vkq4_lib lib) { FreeLibrary(lib); }
#else
#include <dlfcn.h>
typedef void *vkq4_lib;
static vkq4_lib vkq4_open_lib(void) { return dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL); }
static void *vkq4_sym(vkq4_lib lib, const char *name) { return dlsym(lib, name); }
static void vkq4_close_lib(vkq4_lib lib) { dlclose(lib); }
#endif

#define VKQ4_API11 ((1u << 22) | (1u << 12))
#ifndef VK_WHOLE_SIZE
#define VK_WHOLE_SIZE (~(uint64_t)0)
#endif
#ifndef VK_ERROR_OUT_OF_DEVICE_MEMORY
#define VK_ERROR_OUT_OF_DEVICE_MEMORY ((VkResult)-2)
#endif
#ifndef VK_ERROR_INITIALIZATION_FAILED
#define VK_ERROR_INITIALIZATION_FAILED ((VkResult)-3)
#endif

#define VKQ4_FUNCS(X) \
    X(CreateInstance) \
    X(DestroyInstance) \
    X(EnumeratePhysicalDevices) \
    X(GetPhysicalDeviceProperties) \
    X(GetPhysicalDeviceQueueFamilyProperties) \
    X(GetPhysicalDeviceMemoryProperties) \
    X(CreateDevice) \
    X(DestroyDevice) \
    X(GetDeviceQueue) \
    X(CreateDescriptorSetLayout) \
    X(DestroyDescriptorSetLayout) \
    X(CreatePipelineLayout) \
    X(DestroyPipelineLayout) \
    X(CreateShaderModule) \
    X(DestroyShaderModule) \
    X(CreateComputePipelines) \
    X(DestroyPipeline) \
    X(CreateDescriptorPool) \
    X(DestroyDescriptorPool) \
    X(AllocateDescriptorSets) \
    X(UpdateDescriptorSets) \
    X(CreateCommandPool) \
    X(DestroyCommandPool) \
    X(AllocateCommandBuffers) \
    X(ResetCommandPool) \
    X(BeginCommandBuffer) \
    X(EndCommandBuffer) \
    X(CmdBindPipeline) \
    X(CmdBindDescriptorSets) \
    X(CmdPushConstants) \
    X(CmdDispatch) \
    X(CmdCopyBuffer) \
    X(CmdPipelineBarrier) \
    X(QueueSubmit) \
    X(QueueWaitIdle) \
    X(CreateBuffer) \
    X(DestroyBuffer) \
    X(GetBufferMemoryRequirements) \
    X(AllocateMemory) \
    X(FreeMemory) \
    X(BindBufferMemory) \
    X(MapMemory) \
    X(UnmapMemory) \
    X(FlushMappedMemoryRanges) \
    X(InvalidateMappedMemoryRanges)

struct vkq4_buf {
    VkBuffer buffer;
    VkDeviceMemory memory;
    size_t size;
    void *mapping;
    int coherent;
};

struct vkq4_ctx {
    vkq4_lib lib;
#define DECL(name) PFN_vk##name name;
    VKQ4_FUNCS(DECL)
#undef DECL
    PFN_vkGetPhysicalDeviceProperties2 GetPhysicalDeviceProperties2;
    VkInstance instance;
    VkDevice device;
    VkQueue queue;
    VkPhysicalDeviceMemoryProperties mem;
    VkDescriptorSetLayout set_layout;
    VkPipelineLayout pipe_layout;
    VkPipeline pipes[VKQ4_PIPE_COUNT];
    VkCommandPool cmd_pool;
    VkCommandBuffer cmd;
    VkDescriptorPool desc_pool;
    VkDescriptorSet *desc_sets;
    uint32_t desc_cap;
    vkq4_buf *dummy;
};

static int vkq4_fail(vkq4_error *err, const char *what, VkResult rc) {
    if (err) snprintf(err->message, sizeof(err->message), "%s (VkResult %d)", what, (int)rc);
    return -1;
}

#define VKQ4_CHK(call) do { \
    VkResult _rc = ctx->call; \
    if (_rc != VK_SUCCESS) return vkq4_fail(err, #call, _rc); \
} while (0)

static VkMappedMemoryRange vkq4_range(vkq4_buf *b) {
    VkMappedMemoryRange r = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = b->memory,
        .offset = 0,
        .size = VK_WHOLE_SIZE
    };
    return r;
}

void vkq4_free_buf(vkq4_ctx *ctx, vkq4_buf *b) {
    if (!ctx || !b) return;
    if (b->mapping) ctx->UnmapMemory(ctx->device, b->memory);
    if (b->buffer) ctx->DestroyBuffer(ctx->device, b->buffer, NULL);
    if (b->memory) ctx->FreeMemory(ctx->device, b->memory, NULL);
    free(b);
}

void *vkq4_buf_mapping(vkq4_buf *b) {
    return b ? b->mapping : NULL;
}

int vkq4_flush_host(vkq4_ctx *ctx, vkq4_buf *b, vkq4_error *err) {
    if (!ctx || !b || !b->mapping || b->coherent) return 0;
    VkMappedMemoryRange r = vkq4_range(b);
    VKQ4_CHK(FlushMappedMemoryRanges(ctx->device, 1, &r));
    return 0;
}

int vkq4_invalidate_host(vkq4_ctx *ctx, vkq4_buf *b, vkq4_error *err) {
    if (!ctx || !b || !b->mapping || b->coherent) return 0;
    VkMappedMemoryRange r = vkq4_range(b);
    VKQ4_CHK(InvalidateMappedMemoryRanges(ctx->device, 1, &r));
    return 0;
}

static int vkq4_find_mem(vkq4_ctx *ctx, uint32_t bits, VkMemoryPropertyFlags want,
                         uint32_t *idxOut, int *coherentOut) {
    // Prefer coherent if host-visible requested
    if (want & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        VkMemoryPropertyFlags coh = want | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < ctx->mem.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && ((ctx->mem.memoryTypes[i].propertyFlags & coh) == coh)) {
                *idxOut = i;
                *coherentOut = 1;
                return 0;
            }
        }
    }
    for (uint32_t i = 0; i < ctx->mem.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && ((ctx->mem.memoryTypes[i].propertyFlags & want) == want)) {
            *idxOut = i;
            *coherentOut = (ctx->mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
            return 0;
        }
    }
    return -1;
}

static int vkq4_alloc_raw(vkq4_ctx *ctx, size_t bytes, VkMemoryPropertyFlags props,
                          int map_it, vkq4_buf **out, vkq4_error *err) {
    if (bytes < 16) bytes = 16;
    bytes = (bytes + 15) & ~(size_t)15;
    vkq4_buf *b = calloc(1, sizeof(*b));
    if (!b) return vkq4_fail(err, "alloc vkq4_buf", VK_ERROR_OUT_OF_HOST_MEMORY);
    b->size = bytes;

    VkBufferCreateInfo bi = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = (VkDeviceSize)bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };
    VkResult rc = ctx->CreateBuffer(ctx->device, &bi, NULL, &b->buffer);
    if (rc != VK_SUCCESS) { vkq4_free_buf(ctx, b); return vkq4_fail(err, "vkCreateBuffer", rc); }

    VkMemoryRequirements req;
    ctx->GetBufferMemoryRequirements(ctx->device, b->buffer, &req);
    uint32_t memIdx = 0;
    if (vkq4_find_mem(ctx, req.memoryTypeBits, props, &memIdx, &b->coherent) != 0) {
        // Fallback to host-visible if device-local unavailable
        if (vkq4_find_mem(ctx, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, &memIdx, &b->coherent) != 0) {
            vkq4_free_buf(ctx, b);
            return vkq4_fail(err, "no suitable Vulkan memory type", VK_ERROR_OUT_OF_DEVICE_MEMORY);
        }
    }

    VkMemoryAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = memIdx
    };
    rc = ctx->AllocateMemory(ctx->device, &ai, NULL, &b->memory);
    if (rc != VK_SUCCESS) { vkq4_free_buf(ctx, b); return vkq4_fail(err, "vkAllocateMemory", rc); }

    rc = ctx->BindBufferMemory(ctx->device, b->buffer, b->memory, 0);
    if (rc != VK_SUCCESS) { vkq4_free_buf(ctx, b); return vkq4_fail(err, "vkBindBufferMemory", rc); }

    if (map_it) {
        rc = ctx->MapMemory(ctx->device, b->memory, 0, VK_WHOLE_SIZE, 0, &b->mapping);
        if (rc != VK_SUCCESS) { vkq4_free_buf(ctx, b); return vkq4_fail(err, "vkMapMemory", rc); }
    }
    *out = b;
    return 0;
}

static int vkq4_begin_cmd(vkq4_ctx *ctx, vkq4_error *err) {
    VKQ4_CHK(ResetCommandPool(ctx->device, ctx->cmd_pool, 0));
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    VKQ4_CHK(BeginCommandBuffer(ctx->cmd, &bi));
    return 0;
}

static int vkq4_submit_cmd(vkq4_ctx *ctx, vkq4_error *err) {
    VKQ4_CHK(EndCommandBuffer(ctx->cmd));
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &ctx->cmd
    };
    VKQ4_CHK(QueueSubmit(ctx->queue, 1, &si, 0));
    VKQ4_CHK(QueueWaitIdle(ctx->queue));
    return 0;
}

int vkq4_alloc_host(vkq4_ctx *ctx, size_t bytes, const void *data, vkq4_buf **out, vkq4_error *err) {
    vkq4_buf *b = NULL;
    if (vkq4_alloc_raw(ctx, bytes, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 1, &b, err) != 0) return -1;
    if (data && bytes > 0) {
        memcpy(b->mapping, data, bytes);
    } else {
        memset(b->mapping, 0, b->size);
    }
    if (!b->coherent && vkq4_flush_host(ctx, b, err) != 0) {
        vkq4_free_buf(ctx, b);
        return -1;
    }
    *out = b;
    return 0;
}

int vkq4_alloc_device(vkq4_ctx *ctx, size_t bytes, const void *data, int zero_init,
                      vkq4_buf **out, vkq4_error *err) {
    vkq4_buf *dev = NULL;
    if (vkq4_alloc_raw(ctx, bytes, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &dev, err) != 0) return -1;
    if (data || zero_init) {
        vkq4_buf *stage = NULL;
        if (vkq4_alloc_host(ctx, bytes, data, &stage, err) != 0) {
            vkq4_free_buf(ctx, dev);
            return -1;
        }
        size_t zero = 0, sz = dev->size;
        int rc = vkq4_copy_multi(ctx, &stage, &zero, &dev, &zero, &sz, 1, err);
        vkq4_free_buf(ctx, stage);
        if (rc != 0) {
            vkq4_free_buf(ctx, dev);
            return -1;
        }
    }
    *out = dev;
    return 0;
}

int vkq4_copy_multi(vkq4_ctx *ctx, vkq4_buf **srcs, const size_t *src_offs,
                    vkq4_buf **dsts, const size_t *dst_offs, const size_t *sizes,
                    int count, vkq4_error *err) {
    if (count <= 0) return 0;
    if (vkq4_begin_cmd(ctx, err) != 0) return -1;
    for (int i = 0; i < count; ++i) {
        if (sizes[i] == 0) continue;
        VkBufferCopy cp = {
            .srcOffset = (VkDeviceSize)src_offs[i],
            .dstOffset = (VkDeviceSize)dst_offs[i],
            .size = (VkDeviceSize)sizes[i]
        };
        ctx->CmdCopyBuffer(ctx->cmd, srcs[i]->buffer, dsts[i]->buffer, 1, &cp);
    }
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT
    };
    ctx->CmdPipelineBarrier(ctx->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
        0, 1, &mb, 0, NULL, 0, NULL);
    return vkq4_submit_cmd(ctx, err);
}

static int vkq4_ensure_desc_sets(vkq4_ctx *ctx, uint32_t need, vkq4_error *err) {
    if (need <= ctx->desc_cap) return 0;
    uint32_t cap = need < 256 ? 256 : need;
    if (ctx->desc_pool) {
        ctx->DestroyDescriptorPool(ctx->device, ctx->desc_pool, NULL);
        ctx->desc_pool = 0;
    }
    free(ctx->desc_sets);
    ctx->desc_sets = NULL;
    ctx->desc_cap = 0;

    VkDescriptorPoolSize ps = {
        .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = cap * 8u
    };
    VkDescriptorPoolCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = cap,
        .poolSizeCount = 1,
        .pPoolSizes = &ps
    };
    VKQ4_CHK(CreateDescriptorPool(ctx->device, &pci, NULL, &ctx->desc_pool));

    VkDescriptorSetLayout *layouts = calloc(cap, sizeof(*layouts));
    VkDescriptorSet *sets = calloc(cap, sizeof(*sets));
    if (!layouts || !sets) {
        free(layouts); free(sets);
        return vkq4_fail(err, "alloc descriptor set arrays", VK_ERROR_OUT_OF_HOST_MEMORY);
    }
    for (uint32_t i = 0; i < cap; ++i) layouts[i] = ctx->set_layout;
    VkDescriptorSetAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = ctx->desc_pool,
        .descriptorSetCount = cap,
        .pSetLayouts = layouts
    };
    VkResult rc = ctx->AllocateDescriptorSets(ctx->device, &ai, sets);
    free(layouts);
    if (rc != VK_SUCCESS) {
        free(sets);
        return vkq4_fail(err, "vkAllocateDescriptorSets", rc);
    }
    ctx->desc_sets = sets;
    ctx->desc_cap = cap;
    return 0;
}

int vkq4_exec_ops(vkq4_ctx *ctx, const vkq4_op *ops, size_t count, vkq4_error *err) {
    if (count == 0) return 0;
    uint32_t dispatches = 0;
    for (size_t i = 0; i < count; ++i) {
        if (ops[i].pipe >= VKQ4_PIPE_COUNT) {
            return vkq4_fail(err, "invalid pipeline slot", VK_ERROR_INITIALIZATION_FAILED);
        }
        if (ops[i].pipe >= 0) dispatches++;
    }
    if (vkq4_ensure_desc_sets(ctx, dispatches, err) != 0) return -1;

    uint32_t setIdx = 0;
    for (size_t i = 0; i < count; ++i) {
        if (ops[i].pipe < 0) continue;
        VkDescriptorBufferInfo bi[8];
        VkWriteDescriptorSet ws[8];
        for (uint32_t b = 0; b < 8u; ++b) {
            vkq4_buf *buf = ops[i].bufs[b] ? ops[i].bufs[b] : ctx->dummy;
            bi[b] = (VkDescriptorBufferInfo){.buffer = buf->buffer, .offset = 0, .range = VK_WHOLE_SIZE};
            ws[b] = (VkWriteDescriptorSet){
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = ctx->desc_sets[setIdx],
                .dstBinding = b,
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .pBufferInfo = &bi[b]
            };
        }
        ctx->UpdateDescriptorSets(ctx->device, 8, ws, 0, NULL);
        setIdx++;
    }

    if (vkq4_begin_cmd(ctx, err) != 0) return -1;
    int lastPipe = -2;
    setIdx = 0;
    for (size_t i = 0; i < count; ++i) {
        const vkq4_op *op = &ops[i];
        if (op->pipe < 0) {
            VkMemoryBarrier mb = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
            };
            ctx->CmdPipelineBarrier(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
            continue;
        }
        if (op->pipe != lastPipe) {
            ctx->CmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipes[op->pipe]);
            lastPipe = op->pipe;
        }
        ctx->CmdBindDescriptorSets(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_layout,
            0, 1, &ctx->desc_sets[setIdx], 0, NULL);
        ctx->CmdPushConstants(ctx->cmd, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
            0, sizeof(op->params), op->params);
        ctx->CmdDispatch(ctx->cmd, op->gx, op->gy, op->gz ? op->gz : 1u);
        setIdx++;
    }
    VkMemoryBarrier readback = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT
    };
    ctx->CmdPipelineBarrier(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
        0, 1, &readback, 0, NULL, 0, NULL);
    return vkq4_submit_cmd(ctx, err);
}

static int vkq4_create_pipe(vkq4_ctx *ctx, const uint32_t *code, size_t bytes,
                            VkPipeline *out, vkq4_error *err) {
    VkShaderModuleCreateInfo smi = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = bytes,
        .pCode = code
    };
    VkShaderModule mod = 0;
    VKQ4_CHK(CreateShaderModule(ctx->device, &smi, NULL, &mod));
    VkComputePipelineCreateInfo cpi = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = mod,
            .pName = "main"
        },
        .layout = ctx->pipe_layout
    };
    VkResult rc = ctx->CreateComputePipelines(ctx->device, 0, 1, &cpi, NULL, out);
    ctx->DestroyShaderModule(ctx->device, mod, NULL);
    if (rc != VK_SUCCESS) return vkq4_fail(err, "vkCreateComputePipelines", rc);
    return 0;
}

int vkq4_load_pipe(vkq4_ctx *ctx, int slot, const uint32_t *spv, size_t bytes, vkq4_error *err) {
    if (!ctx || !spv || bytes == 0) {
        return vkq4_fail(err, "invalid vkq4_load_pipe args", VK_ERROR_INITIALIZATION_FAILED);
    }
    if (slot < 0 || slot >= VKQ4_PIPE_COUNT) {
        return vkq4_fail(err, "invalid vkq4_load_pipe slot", VK_ERROR_INITIALIZATION_FAILED);
    }
    VkPipeline pipe = 0;
    if (vkq4_create_pipe(ctx, spv, bytes, &pipe, err) != 0) return -1;
    if (ctx->pipes[slot]) ctx->DestroyPipeline(ctx->device, ctx->pipes[slot], NULL);
    ctx->pipes[slot] = pipe;
    return 0;
}

void vkq4_close(vkq4_ctx *ctx) {
    if (!ctx) return;
    if (ctx->device) {
        if (ctx->dummy) vkq4_free_buf(ctx, ctx->dummy);
        if (ctx->desc_pool) ctx->DestroyDescriptorPool(ctx->device, ctx->desc_pool, NULL);
        free(ctx->desc_sets);
        if (ctx->cmd_pool) ctx->DestroyCommandPool(ctx->device, ctx->cmd_pool, NULL);
        for (int i = 0; i < VKQ4_PIPE_COUNT; ++i) {
            if (ctx->pipes[i]) ctx->DestroyPipeline(ctx->device, ctx->pipes[i], NULL);
        }
        if (ctx->pipe_layout) ctx->DestroyPipelineLayout(ctx->device, ctx->pipe_layout, NULL);
        if (ctx->set_layout) ctx->DestroyDescriptorSetLayout(ctx->device, ctx->set_layout, NULL);
        ctx->DestroyDevice(ctx->device, NULL);
    }
    if (ctx->instance) ctx->DestroyInstance(ctx->instance, NULL);
    if (ctx->lib) vkq4_close_lib(ctx->lib);
    free(ctx);
}

int vkq4_open(const uint32_t *lin_spv, size_t lin_bytes,
              const uint32_t *moe_spv, size_t moe_bytes,
              const uint32_t *stv_spv, size_t stv_bytes,
              vkq4_ctx **out, vkq4_info *info, vkq4_error *err) {
    *out = NULL;
    vkq4_ctx *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) return vkq4_fail(err, "alloc vkq4_ctx", VK_ERROR_OUT_OF_HOST_MEMORY);
    ctx->lib = vkq4_open_lib();
    if (!ctx->lib) {
        free(ctx);
        return vkq4_fail(err, "libvulkan not found", VK_ERROR_INITIALIZATION_FAILED);
    }
#define LOAD(name) ctx->name = (PFN_vk##name)vkq4_sym(ctx->lib, "vk" #name); \
    if (!ctx->name) { vkq4_close(ctx); return vkq4_fail(err, "missing vk" #name, VK_ERROR_INITIALIZATION_FAILED); }
    VKQ4_FUNCS(LOAD)
#undef LOAD
    ctx->GetPhysicalDeviceProperties2 = (PFN_vkGetPhysicalDeviceProperties2)vkq4_sym(ctx->lib, "vkGetPhysicalDeviceProperties2");

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "eos-rmoe",
        .apiVersion = VKQ4_API11
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app
    };
    VkResult rc = ctx->CreateInstance(&ici, NULL, &ctx->instance);
    if (rc != VK_SUCCESS) { vkq4_close(ctx); return vkq4_fail(err, "vkCreateInstance", rc); }

    uint32_t devCount = 0;
    rc = ctx->EnumeratePhysicalDevices(ctx->instance, &devCount, NULL);
    if (rc != VK_SUCCESS || devCount == 0) {
        vkq4_close(ctx);
        return vkq4_fail(err, "no Vulkan physical devices", rc);
    }
    VkPhysicalDevice *devs = calloc(devCount, sizeof(*devs));
    if (!devs) { vkq4_close(ctx); return vkq4_fail(err, "alloc physical devices", VK_ERROR_OUT_OF_HOST_MEMORY); }
    rc = ctx->EnumeratePhysicalDevices(ctx->instance, &devCount, devs);
    if (rc != VK_SUCCESS && rc != VK_INCOMPLETE) {
        free(devs); vkq4_close(ctx); return vkq4_fail(err, "vkEnumeratePhysicalDevices", rc);
    }

    VkPhysicalDevice bestDev = 0;
    uint32_t bestFamily = 0;
    int bestScore = -1;
    VkPhysicalDeviceProperties bestProps;
    memset(&bestProps, 0, sizeof(bestProps));
    for (uint32_t i = 0; i < devCount; ++i) {
        VkPhysicalDeviceProperties props;
        ctx->GetPhysicalDeviceProperties(devs[i], &props);
        if (props.apiVersion < VKQ4_API11) continue;
        int score = 1;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 3;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 2;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) score = 0;
        if (score <= bestScore) continue;
        uint32_t qCount = 0;
        ctx->GetPhysicalDeviceQueueFamilyProperties(devs[i], &qCount, NULL);
        if (qCount == 0) continue;
        VkQueueFamilyProperties *qps = calloc(qCount, sizeof(*qps));
        if (!qps) continue;
        ctx->GetPhysicalDeviceQueueFamilyProperties(devs[i], &qCount, qps);
        for (uint32_t q = 0; q < qCount; ++q) {
            if (qps[q].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                bestDev = devs[i];
                bestFamily = q;
                bestScore = score;
                bestProps = props;
                break;
            }
        }
        free(qps);
    }
    free(devs);
    if (!bestDev) {
        vkq4_close(ctx);
        return vkq4_fail(err, "no Vulkan 1.1 compute device found", VK_ERROR_INITIALIZATION_FAILED);
    }
    ctx->GetPhysicalDeviceMemoryProperties(bestDev, &ctx->mem);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = bestFamily,
        .queueCount = 1,
        .pQueuePriorities = &prio
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci
    };
    rc = ctx->CreateDevice(bestDev, &dci, NULL, &ctx->device);
    if (rc != VK_SUCCESS) { vkq4_close(ctx); return vkq4_fail(err, "vkCreateDevice", rc); }
    ctx->GetDeviceQueue(ctx->device, bestFamily, 0, &ctx->queue);

    VkDescriptorSetLayoutBinding binds[8];
    for (uint32_t b = 0; b < 8u; ++b) {
        binds[b] = (VkDescriptorSetLayoutBinding){
            .binding = b,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT
        };
    }
    VkDescriptorSetLayoutCreateInfo dsl = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 8,
        .pBindings = binds
    };
    rc = ctx->CreateDescriptorSetLayout(ctx->device, &dsl, NULL, &ctx->set_layout);
    if (rc != VK_SUCCESS) { vkq4_close(ctx); return vkq4_fail(err, "vkCreateDescriptorSetLayout", rc); }

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = 64
    };
    VkPipelineLayoutCreateInfo pli = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &ctx->set_layout,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr
    };
    rc = ctx->CreatePipelineLayout(ctx->device, &pli, NULL, &ctx->pipe_layout);
    if (rc != VK_SUCCESS) { vkq4_close(ctx); return vkq4_fail(err, "vkCreatePipelineLayout", rc); }

    if (vkq4_create_pipe(ctx, lin_spv, lin_bytes, &ctx->pipes[VKQ4_PIPE_LINEAR], err) != 0 ||
        vkq4_create_pipe(ctx, moe_spv, moe_bytes, &ctx->pipes[VKQ4_PIPE_MOE_TQ3], err) != 0 ||
        vkq4_create_pipe(ctx, stv_spv, stv_bytes, &ctx->pipes[VKQ4_PIPE_STATE_VOCAB], err) != 0) {
        vkq4_close(ctx);
        return -1;
    }

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = bestFamily
    };
    rc = ctx->CreateCommandPool(ctx->device, &cpci, NULL, &ctx->cmd_pool);
    if (rc != VK_SUCCESS) { vkq4_close(ctx); return vkq4_fail(err, "vkCreateCommandPool", rc); }

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = ctx->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1
    };
    rc = ctx->AllocateCommandBuffers(ctx->device, &cbai, &ctx->cmd);
    if (rc != VK_SUCCESS) { vkq4_close(ctx); return vkq4_fail(err, "vkAllocateCommandBuffers", rc); }

    if (vkq4_alloc_device(ctx, 16, NULL, 1, &ctx->dummy, err) != 0) {
        vkq4_close(ctx);
        return -1;
    }

    if (info) {
        snprintf(info->device_name, sizeof(info->device_name), "%s", bestProps.deviceName);
        info->device_type = (uint32_t)bestProps.deviceType;
        info->max_storage_range = bestProps.limits.maxStorageBufferRange;
        info->max_groups[0] = bestProps.limits.maxComputeWorkGroupCount[0];
        info->max_groups[1] = bestProps.limits.maxComputeWorkGroupCount[1];
        info->max_groups[2] = bestProps.limits.maxComputeWorkGroupCount[2];
        info->subgroup_size = 0;
        info->subgroup_supported_stages = 0;
        info->subgroup_supported_ops = 0;
        info->has_subgroup_arith = 0;
        if (ctx->GetPhysicalDeviceProperties2) {
            VkPhysicalDeviceSubgroupProperties sg = {
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
                .pNext = NULL
            };
            VkPhysicalDeviceProperties2 p2 = {
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                .pNext = &sg
            };
            ctx->GetPhysicalDeviceProperties2(bestDev, &p2);
            info->subgroup_size = sg.subgroupSize;
            info->subgroup_supported_stages = (uint32_t)sg.supportedStages;
            info->subgroup_supported_ops = (uint32_t)sg.supportedOperations;
            if ((sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                (sg.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT)) {
                info->has_subgroup_arith = 1;
            }
        }
    }
    *out = ctx;
    return 0;
}
