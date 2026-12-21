//go:build (linux || windows) && cgo

#include "matmul.h"
#include "vulkan_abi.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
typedef HMODULE vkmm_library;
static vkmm_library open_library(void) { return LoadLibraryA("vulkan-1.dll"); }
static FARPROC load_symbol(vkmm_library lib, const char *name) { return GetProcAddress(lib, name); }
static void close_library(vkmm_library lib) { FreeLibrary(lib); }
#else
#include <dlfcn.h>
typedef void *vkmm_library;
static vkmm_library open_library(void) { return dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL); }
static void *load_symbol(vkmm_library lib, const char *name) { return dlsym(lib, name); }
static void close_library(vkmm_library lib) { dlclose(lib); }
#endif

#define VK11 ((1u << 22) | (1u << 12))
#define VK_FUNCTIONS(X) \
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

struct vkmm_device {
    vkmm_library library;
#define DECLARE(name) PFN_vk##name name;
    VK_FUNCTIONS(DECLARE)
#undef DECLARE
    VkInstance instance;
    VkDevice device;
    VkQueue queue;
    VkPhysicalDeviceMemoryProperties memory;
    VkDescriptorSetLayout set_layout;
    VkPipelineLayout layout;
    VkPipeline pipeline, pipeline_tiled, rowwise, decoder;
    PFN_vkGetPhysicalDeviceProperties2 GetPhysicalDeviceProperties2;
    int no_tiled;
    VkDescriptorPool pool;
    VkDescriptorSet set;
    VkDescriptorPool decoder_pool;
    VkDescriptorSet *decoder_sets;
    uint32_t decoder_set_count;
    vkmm_buffer *readback;
    VkCommandPool commands;
    VkCommandBuffer cmd;
};

struct vkmm_buffer {
    VkBuffer buffer;
    VkDeviceMemory memory;
    size_t size;
    void *mapping;
    int coherent;
};

static int fail(vkmm_error *error, const char *what, VkResult status) {
    snprintf(error->message, sizeof(error->message), "%s (VkResult %d)", what, (int)status);
    return -1;
}

#define CHECK(call) do { \
    VkResult status = d->call; \
    if (status != VK_SUCCESS) return fail(error, #call, status); \
} while (0)

void vkmm_close(vkmm_device *d) {
    if (!d) return;
    if (d->commands) d->DestroyCommandPool(d->device, d->commands, NULL);
    if (d->pool) d->DestroyDescriptorPool(d->device, d->pool, NULL);
    if (d->decoder_pool) d->DestroyDescriptorPool(d->device, d->decoder_pool, NULL);
    free(d->decoder_sets);
    vkmm_free(d, d->readback);
    if (d->decoder) d->DestroyPipeline(d->device, d->decoder, NULL);
    if (d->rowwise) d->DestroyPipeline(d->device, d->rowwise, NULL);
    if (d->pipeline_tiled) d->DestroyPipeline(d->device, d->pipeline_tiled, NULL);
    if (d->pipeline) d->DestroyPipeline(d->device, d->pipeline, NULL);
    if (d->layout) d->DestroyPipelineLayout(d->device, d->layout, NULL);
    if (d->set_layout) d->DestroyDescriptorSetLayout(d->device, d->set_layout, NULL);
    if (d->device) d->DestroyDevice(d->device, NULL);
    if (d->instance) d->DestroyInstance(d->instance, NULL);
    if (d->library) close_library(d->library);
    free(d);
}

// Pick a compute queue and prefer hardware over software implementations.
static int select_device(vkmm_device *d, VkPhysicalDevice *physical, uint32_t *family,
                         vkmm_limits *limits, vkmm_error *error) {
    int best = -1;
    uint32_t count;
    VkPhysicalDevice *devices = NULL;
    VkResult status;
    do {
        free(devices);
        CHECK(EnumeratePhysicalDevices(d->instance, &count, NULL));
        if (count == 0) return 0;
        devices = calloc(count, sizeof(*devices));
        if (!devices) return fail(error, "physical device list", VK_ERROR_OUT_OF_HOST_MEMORY);
        status = d->EnumeratePhysicalDevices(d->instance, &count, devices);
    } while (status == VK_INCOMPLETE);
    if (status != VK_SUCCESS) {
        free(devices);
        return fail(error, "vkEnumeratePhysicalDevices", status);
    }
    for (uint32_t i = 0; i < count; ++i) {
        VkPhysicalDeviceProperties props;
        d->GetPhysicalDeviceProperties(devices[i], &props);
        if (props.apiVersion < VK11) continue;
        int score = 1;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 3;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 2;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) score = 0;
        if (score <= best) continue;
        uint32_t n;
        d->GetPhysicalDeviceQueueFamilyProperties(devices[i], &n, NULL);
        if (!n) continue;
        VkQueueFamilyProperties *queues = calloc(n, sizeof(*queues));
        if (!queues) {
            free(devices);
            return fail(error, "queue family list", VK_ERROR_OUT_OF_HOST_MEMORY);
        }
        d->GetPhysicalDeviceQueueFamilyProperties(devices[i], &n, queues);
        for (uint32_t q = 0; q < n; ++q) {
            if (!queues[q].queueCount || !(queues[q].queueFlags & VK_QUEUE_COMPUTE_BIT)) continue;
            *physical = devices[i];
            *family = q;
            best = score;
            memcpy(limits->name, props.deviceName, sizeof(limits->name));
            limits->device_type = props.deviceType;
            limits->max_buffer_bytes = props.limits.maxStorageBufferRange;
            memcpy(limits->max_groups, props.limits.maxComputeWorkGroupCount, sizeof(limits->max_groups));
            limits->subgroup_size = 0;
            limits->subgroup_supported_stages = 0;
            limits->subgroup_supported_ops = 0;
            limits->has_subgroup_arith = 0;
            if (d->GetPhysicalDeviceProperties2) {
                VkPhysicalDeviceSubgroupProperties sg = {
                    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
                    .pNext = NULL
                };
                VkPhysicalDeviceProperties2 p2 = {
                    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                    .pNext = &sg
                };
                d->GetPhysicalDeviceProperties2(devices[i], &p2);
                limits->subgroup_size = sg.subgroupSize;
                limits->subgroup_supported_stages = (uint32_t)sg.supportedStages;
                limits->subgroup_supported_ops = (uint32_t)sg.supportedOperations;
                if ((sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                    (sg.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT)) {
                    limits->has_subgroup_arith = 1;
                }
            }
            break;
        }
        free(queues);
    }
    free(devices);
    return 0;
}

static int init_pipeline(vkmm_device *d, const uint32_t *code, size_t bytes,
                         VkPipeline *target, vkmm_error *error) {
    VkShaderModule module;
    VkShaderModuleCreateInfo shader = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = bytes, .pCode = code};
    CHECK(CreateShaderModule(d->device, &shader, NULL, &module));
    VkComputePipelineCreateInfo pipeline = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module, .pName = "main"},
        .layout = d->layout};
    VkResult status = d->CreateComputePipelines(d->device, 0, 1, &pipeline, NULL, target);
    d->DestroyShaderModule(d->device, module, NULL);
    if (status != VK_SUCCESS) return fail(error, "vkCreateComputePipelines", status);
    return 0;
}

int vkmm_enable_tiled(vkmm_device *d, const uint32_t *code, size_t bytes, vkmm_error *error) {
    if (d->pipeline_tiled) return 0;
    return init_pipeline(d, code, bytes, &d->pipeline_tiled, error);
}

int vkmm_enable_rowwise(vkmm_device *d, const uint32_t *code, size_t bytes, vkmm_error *error) {
    if (d->rowwise) return 0;
    return init_pipeline(d, code, bytes, &d->rowwise, error);
}

int vkmm_enable_decoder(vkmm_device *d, const uint32_t *code, size_t bytes, vkmm_error *error) {
    VkPipeline next = 0;
    if (init_pipeline(d, code, bytes, &next, error)) return -1;
    if (d->decoder) d->DestroyPipeline(d->device, d->decoder, NULL);
    d->decoder = next;
    return 0;
}

static int init_compute(vkmm_device *d, VkPhysicalDevice physical, uint32_t family,
                        const uint32_t *code, size_t bytes, vkmm_error *error) {
    float priority = 1;
    VkDeviceQueueCreateInfo queue = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority};
    VkDeviceCreateInfo device = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &queue};
    CHECK(CreateDevice(physical, &device, NULL, &d->device));
    d->GetDeviceQueue(d->device, family, 0, &d->queue);
    d->GetPhysicalDeviceMemoryProperties(physical, &d->memory);

    VkDescriptorSetLayoutBinding bindings[3];
    for (uint32_t i = 0; i < 3; ++i)
        bindings[i] = (VkDescriptorSetLayoutBinding){.binding = i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo set_layout = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3, .pBindings = bindings};
    CHECK(CreateDescriptorSetLayout(d->device, &set_layout, NULL, &d->set_layout));
    VkPushConstantRange push = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = sizeof(eos_decoder_params)};
    VkPipelineLayoutCreateInfo layout = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &d->set_layout, .pushConstantRangeCount = 1, .pPushConstantRanges = &push};
    CHECK(CreatePipelineLayout(d->device, &layout, NULL, &d->layout));

    if (init_pipeline(d, code, bytes, &d->pipeline, error)) return -1;

    VkDescriptorPoolSize size = {.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 3};
    VkDescriptorPoolCreateInfo pool = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &size};
    CHECK(CreateDescriptorPool(d->device, &pool, NULL, &d->pool));
    VkDescriptorSetAllocateInfo set = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = d->pool, .descriptorSetCount = 1, .pSetLayouts = &d->set_layout};
    CHECK(AllocateDescriptorSets(d->device, &set, &d->set));
    VkCommandPoolCreateInfo commands = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = family};
    CHECK(CreateCommandPool(d->device, &commands, NULL, &d->commands));
    VkCommandBufferAllocateInfo cmd = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = d->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    CHECK(AllocateCommandBuffers(d->device, &cmd, &d->cmd));
    return 0;
}

int vkmm_open(const uint32_t *code, size_t bytes, vkmm_device **out, vkmm_limits *limits, vkmm_error *error) {
    vkmm_device *d = calloc(1, sizeof(*d));
    if (!d) return fail(error, "device context", VK_ERROR_OUT_OF_HOST_MEMORY);
    int rc = 0;
    d->library = open_library();
    if (!d->library) goto cleanup;
#define LOAD(name) do { \
    d->name = (PFN_vk##name)load_symbol(d->library, "vk" #name); \
    if (!d->name) { snprintf(error->message, sizeof(error->message), "missing vk" #name); rc = -1; goto cleanup; } \
} while (0);
    VK_FUNCTIONS(LOAD)
#undef LOAD
    d->GetPhysicalDeviceProperties2 = (PFN_vkGetPhysicalDeviceProperties2)load_symbol(d->library, "vkGetPhysicalDeviceProperties2");
    {
        const char *env = getenv("EOS_VULKAN_NO_TILED");
        d->no_tiled = (env && env[0] == '1');
    }
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "Eos", .apiVersion = VK11};
    VkInstanceCreateInfo instance = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VkResult status = d->CreateInstance(&instance, NULL, &d->instance);
    if (status == VK_ERROR_INCOMPATIBLE_DRIVER) goto cleanup;
    if (status != VK_SUCCESS) {
        rc = fail(error, "vkCreateInstance", status);
        goto cleanup;
    }
    VkPhysicalDevice physical = NULL;
    uint32_t family = 0;
    rc = select_device(d, &physical, &family, limits, error);
    if (rc || !physical) goto cleanup;
    rc = init_compute(d, physical, family, code, bytes, error);
    if (rc) goto cleanup;
    *out = d;
    return 0;
cleanup:
    vkmm_close(d);
    return rc;
}

void vkmm_free(vkmm_device *d, vkmm_buffer *buf) {
    if (!buf) return;
    if (buf->mapping) d->UnmapMemory(d->device, buf->memory);
    if (buf->buffer) d->DestroyBuffer(d->device, buf->buffer, NULL);
    if (buf->memory) d->FreeMemory(d->device, buf->memory, NULL);
    free(buf);
}

static VkMappedMemoryRange mapped_range(vkmm_buffer *buf) {
    return (VkMappedMemoryRange){.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, .memory = buf->memory, .size = UINT64_MAX};
}

static int init_buffer(vkmm_device *d, vkmm_buffer *buf, const void *data, VkMemoryPropertyFlags memory, vkmm_error *error) {
    VkBufferCreateInfo info = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = buf->size, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    CHECK(CreateBuffer(d->device, &info, NULL, &buf->buffer));
    VkMemoryRequirements req;
    d->GetBufferMemoryRequirements(d->device, buf->buffer, &req);
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < d->memory.memoryTypeCount; ++i) {
        VkMemoryPropertyFlags flags = d->memory.memoryTypes[i].propertyFlags;
        if (!(req.memoryTypeBits & (1u << i)) || !(flags & memory)) continue;
        type = i;
        if (memory == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) break;
        if (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) {
            buf->coherent = 1;
            break;
        }
    }
    if (type == UINT32_MAX) return fail(error, "no compatible Vulkan buffer memory", VK_ERROR_FEATURE_NOT_PRESENT);
    VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = type};
    CHECK(AllocateMemory(d->device, &alloc, NULL, &buf->memory));
    CHECK(BindBufferMemory(d->device, buf->buffer, buf->memory, 0));
    if (memory == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) return 0;
    CHECK(MapMemory(d->device, buf->memory, 0, UINT64_MAX, 0, &buf->mapping));
    if (data) {
        memcpy(buf->mapping, data, buf->size);
        if (!buf->coherent) {
            VkMappedMemoryRange range = mapped_range(buf);
            CHECK(FlushMappedMemoryRanges(d->device, 1, &range));
        }
    }
    return 0;
}

static int alloc_buffer(vkmm_device *d, size_t bytes, const void *data, VkMemoryPropertyFlags memory, vkmm_buffer **out, vkmm_error *error) {
    vkmm_buffer *buf = calloc(1, sizeof(*buf));
    if (!buf) return fail(error, "buffer context", VK_ERROR_OUT_OF_HOST_MEMORY);
    buf->size = bytes;
    if (init_buffer(d, buf, data, memory, error)) {
        vkmm_free(d, buf);
        return -1;
    }
    *out = buf;
    return 0;
}

int vkmm_alloc(vkmm_device *d, size_t bytes, const float *data, vkmm_buffer **out, vkmm_error *error) {
    return alloc_buffer(d, bytes, data, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, out, error);
}

static void write_descriptors(vkmm_device *d, VkDescriptorSet set, vkmm_buffer *left, vkmm_buffer *right, vkmm_buffer *out) {
    vkmm_buffer *buffers[] = {left, right, out};
    VkDescriptorBufferInfo infos[3];
    VkWriteDescriptorSet writes[3];
    for (uint32_t i = 0; i < 3; ++i) {
        infos[i] = (VkDescriptorBufferInfo){.buffer = buffers[i]->buffer, .range = buffers[i]->size};
        writes[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = set, .dstBinding = i, .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &infos[i]};
    }
    d->UpdateDescriptorSets(d->device, 3, writes, 0, NULL);
}

static int run_grid(vkmm_device *d, VkPipeline pipeline, vkmm_buffer *left,
                    vkmm_buffer *right, vkmm_buffer *out, vkmm_layout layout,
                    uint32_t x, uint32_t y, uint32_t z, float *result, vkmm_error *error) {
    CHECK(ResetCommandPool(d->device, d->commands, 0));
    write_descriptors(d, d->set, left, right, out);
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    CHECK(BeginCommandBuffer(d->cmd, &begin));
    d->CmdBindPipeline(d->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    d->CmdBindDescriptorSets(d->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d->layout, 0, 1, &d->set, 0, NULL);
    d->CmdPushConstants(d->cmd, d->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(layout), &layout);
    d->CmdDispatch(d->cmd, x, y, z);
    VkMemoryBarrier readback = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
    d->CmdPipelineBarrier(d->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
        0, 1, &readback, 0, NULL, 0, NULL);
    CHECK(EndCommandBuffer(d->cmd));
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &d->cmd};
    CHECK(QueueSubmit(d->queue, 1, &submit, 0));
    CHECK(QueueWaitIdle(d->queue));
    if (!out->coherent) {
        VkMappedMemoryRange range = mapped_range(out);
        CHECK(InvalidateMappedMemoryRanges(d->device, 1, &range));
    }
    memcpy(result, out->mapping, out->size);
    return 0;
}

int vkmm_run_baseline(vkmm_device *d, vkmm_buffer *left, vkmm_buffer *right, vkmm_buffer *out,
                      vkmm_layout layout, uint32_t batches, float *result, vkmm_error *error) {
    return run_grid(d, d->pipeline, left, right, out, layout, (layout.cols + 7)/8,
                    (layout.rows + 7)/8, batches, result, error);
}

int vkmm_run_tiled(vkmm_device *d, vkmm_buffer *left, vkmm_buffer *right, vkmm_buffer *out,
                   vkmm_layout layout, uint32_t batches, float *result, vkmm_error *error) {
    if (!d->pipeline_tiled) {
        return fail(error, "tiled matmul pipeline not enabled", VK_ERROR_FEATURE_NOT_PRESENT);
    }
    return run_grid(d, d->pipeline_tiled, left, right, out, layout, (layout.cols + 63)/64,
                    (layout.rows + 63)/64, batches, result, error);
}

int vkmm_run(vkmm_device *d, vkmm_buffer *left, vkmm_buffer *right, vkmm_buffer *out,
             vkmm_layout layout, uint32_t batches, float *result, vkmm_error *error) {
    if (d->pipeline_tiled && !d->no_tiled &&
        layout.rows >= 16 && layout.cols >= 16 && layout.inner >= 16) {
        return vkmm_run_tiled(d, left, right, out, layout, batches, result, error);
    }
    return vkmm_run_baseline(d, left, right, out, layout, batches, result, error);
}

int vkmm_dispatch_bench(vkmm_device *d, vkmm_buffer *left, vkmm_buffer *right, vkmm_buffer *out,
                        vkmm_layout layout, uint32_t batches, uint32_t iters, int tiled, vkmm_error *error) {
    VkPipeline pipe = tiled ? d->pipeline_tiled : d->pipeline;
    if (!pipe) return fail(error, "pipeline not enabled", VK_ERROR_FEATURE_NOT_PRESENT);
    uint32_t gx = tiled ? (layout.cols + 63) / 64 : (layout.cols + 7) / 8;
    uint32_t gy = tiled ? (layout.rows + 63) / 64 : (layout.rows + 7) / 8;
    CHECK(ResetCommandPool(d->device, d->commands, 0));
    write_descriptors(d, d->set, left, right, out);
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    CHECK(BeginCommandBuffer(d->cmd, &begin));
    d->CmdBindPipeline(d->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    d->CmdBindDescriptorSets(d->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d->layout, 0, 1, &d->set, 0, NULL);
    d->CmdPushConstants(d->cmd, d->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(layout), &layout);
    VkMemoryBarrier mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT};
    for (uint32_t i = 0; i < iters; ++i) {
        d->CmdDispatch(d->cmd, gx, gy, batches);
        if (i + 1 < iters) {
            d->CmdPipelineBarrier(d->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
        }
    }
    CHECK(EndCommandBuffer(d->cmd));
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &d->cmd};
    CHECK(QueueSubmit(d->queue, 1, &submit, 0));
    CHECK(QueueWaitIdle(d->queue));
    return 0;
}

int vkmm_run_rowwise(vkmm_device *d, vkmm_buffer *in, vkmm_buffer *out,
                     vkmm_layout layout, float *result, vkmm_error *error) {
    return run_grid(d, d->rowwise, in, in, out, layout, layout.rows, 1, 1, result, error);
}

static int begin_commands(vkmm_device *d, vkmm_error *error) {
    CHECK(ResetCommandPool(d->device, d->commands, 0));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    CHECK(BeginCommandBuffer(d->cmd, &begin));
    return 0;
}

static int submit_commands(vkmm_device *d, vkmm_error *error) {
    CHECK(EndCommandBuffer(d->cmd));
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1, .pCommandBuffers = &d->cmd};
    CHECK(QueueSubmit(d->queue, 1, &submit, 0));
    CHECK(QueueWaitIdle(d->queue));
    return 0;
}

static void memory_barrier(vkmm_device *d, VkPipelineStageFlags from_stage, VkPipelineStageFlags to_stage,
                           VkAccessFlags from_access, VkAccessFlags to_access) {
    VkMemoryBarrier barrier = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = from_access, .dstAccessMask = to_access};
    d->CmdPipelineBarrier(d->cmd, from_stage, to_stage, 0, 1, &barrier, 0, NULL, 0, NULL);
}

static int upload_buffer(vkmm_device *d, vkmm_buffer *src, vkmm_buffer *dst, vkmm_error *error) {
    if (begin_commands(d, error)) return -1;
    VkBufferCopy copy = {.size = dst->size};
    d->CmdCopyBuffer(d->cmd, src->buffer, dst->buffer, 1, &copy);
    memory_barrier(d, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                   VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    return submit_commands(d, error);
}

int vkmm_alloc_device(vkmm_device *d, size_t bytes, const void *data, vkmm_buffer **out, vkmm_error *error) {
    vkmm_buffer *buffer = NULL, *staging = NULL;
    int rc = alloc_buffer(d, bytes, NULL, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &buffer, error);
    if (!rc && data) {
        rc = alloc_buffer(d, bytes, data, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, &staging, error);
        if (!rc) rc = upload_buffer(d, staging, buffer, error);
        vkmm_free(d, staging);
    }
    if (rc) {
        vkmm_free(d, buffer);
        return rc;
    }
    *out = buffer;
    return 0;
}

static int prepare_decoder_sets(vkmm_device *d, uint32_t count, vkmm_error *error) {
    if (count <= d->decoder_set_count) return 0;
    VkDescriptorSetLayout *layouts = calloc(count, sizeof(*layouts));
    VkDescriptorSet *sets = calloc(count, sizeof(*sets));
    VkDescriptorPool pool = 0;
    VkResult status = VK_ERROR_OUT_OF_HOST_MEMORY;
    if (!layouts || !sets) goto cleanup;
    VkDescriptorPoolSize size = {.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = count * 3};
    VkDescriptorPoolCreateInfo info = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = count, .poolSizeCount = 1, .pPoolSizes = &size};
    status = d->CreateDescriptorPool(d->device, &info, NULL, &pool);
    if (status != VK_SUCCESS) goto cleanup;
    for (uint32_t i = 0; i < count; ++i) layouts[i] = d->set_layout;
    VkDescriptorSetAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = pool, .descriptorSetCount = count, .pSetLayouts = layouts};
    status = d->AllocateDescriptorSets(d->device, &alloc, sets);
    if (status == VK_SUCCESS) {
        if (d->decoder_pool) d->DestroyDescriptorPool(d->device, d->decoder_pool, NULL);
        free(d->decoder_sets);
        d->decoder_pool = pool;
        d->decoder_sets = sets;
        d->decoder_set_count = count;
        free(layouts);
        return 0;
    }
cleanup:
    if (pool) d->DestroyDescriptorPool(d->device, pool, NULL);
    free(sets);
    free(layouts);
    return fail(error, "decoder descriptors", status);
}

int vkmm_run_decoder(vkmm_device *d, const vkmm_decoder_group *groups, uint32_t group_count,
                     const eos_decoder_dispatch *steps, size_t count, size_t offset, size_t bytes,
                     float *result, vkmm_error *error) {
    if (prepare_decoder_sets(d, group_count, error)) return -1;
    if (bytes && (!d->readback || d->readback->size < bytes)) {
        vkmm_buffer *readback = NULL;
        if (vkmm_alloc(d, bytes, NULL, &readback, error)) return -1;
        vkmm_free(d, d->readback);
        d->readback = readback;
    }
    if (begin_commands(d, error)) return -1;
    for (uint32_t i = 0; i < group_count; ++i)
        write_descriptors(d, d->decoder_sets[i], groups[i].weights, groups[i].scratch, groups[i].kv);
    d->CmdBindPipeline(d->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d->decoder);
    uint32_t last_set = UINT32_MAX;
    for (size_t i = 0; i < count; ++i) {
        const eos_decoder_dispatch *step = &steps[i];
        if (step->set != last_set) {
            d->CmdBindDescriptorSets(d->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d->layout, 0, 1,
                                     &d->decoder_sets[step->set], 0, NULL);
            last_set = step->set;
        }
        d->CmdPushConstants(d->cmd, d->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(step->params), &step->params);
        d->CmdDispatch(d->cmd, step->x, step->y, 1);
        memory_barrier(d, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }
    if (bytes) {
        memory_barrier(d, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferCopy copy = {.srcOffset = offset, .size = bytes};
        d->CmdCopyBuffer(d->cmd, groups[0].scratch->buffer, d->readback->buffer, 1, &copy);
        memory_barrier(d, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                       VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
    }
    if (submit_commands(d, error)) return -1;
    if (bytes) {
        if (!d->readback->coherent) {
            VkMappedMemoryRange range = mapped_range(d->readback);
            CHECK(InvalidateMappedMemoryRanges(d->device, 1, &range));
        }
        memcpy(result, d->readback->mapping, bytes);
    }
    return 0;
}
