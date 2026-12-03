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
    VkPipeline pipeline;
    VkDescriptorPool pool;
    VkDescriptorSet set;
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
            limits->max_buffer_bytes = props.limits.maxStorageBufferRange;
            memcpy(limits->max_groups, props.limits.maxComputeWorkGroupCount, sizeof(limits->max_groups));
            break;
        }
        free(queues);
    }
    free(devices);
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
    VkPushConstantRange push = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = sizeof(vkmm_layout)};
    VkPipelineLayoutCreateInfo layout = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &d->set_layout, .pushConstantRangeCount = 1, .pPushConstantRanges = &push};
    CHECK(CreatePipelineLayout(d->device, &layout, NULL, &d->layout));

    VkShaderModule module;
    VkShaderModuleCreateInfo shader = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = bytes, .pCode = code};
    CHECK(CreateShaderModule(d->device, &shader, NULL, &module));
    VkComputePipelineCreateInfo pipeline = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module, .pName = "main"},
        .layout = d->layout};
    VkResult status = d->CreateComputePipelines(d->device, 0, 1, &pipeline, NULL, &d->pipeline);
    d->DestroyShaderModule(d->device, module, NULL);
    if (status != VK_SUCCESS) return fail(error, "vkCreateComputePipelines", status);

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

static int init_buffer(vkmm_device *d, vkmm_buffer *buf, const float *data, vkmm_error *error) {
    VkBufferCreateInfo info = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = buf->size, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    CHECK(CreateBuffer(d->device, &info, NULL, &buf->buffer));
    VkMemoryRequirements req;
    d->GetBufferMemoryRequirements(d->device, buf->buffer, &req);
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < d->memory.memoryTypeCount; ++i) {
        VkMemoryPropertyFlags flags = d->memory.memoryTypes[i].propertyFlags;
        if (!(req.memoryTypeBits & (1u << i)) || !(flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) continue;
        type = i;
        if (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) {
            buf->coherent = 1;
            break;
        }
    }
    if (type == UINT32_MAX) return fail(error, "no host-visible storage buffer memory", VK_ERROR_FEATURE_NOT_PRESENT);
    VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = type};
    CHECK(AllocateMemory(d->device, &alloc, NULL, &buf->memory));
    CHECK(BindBufferMemory(d->device, buf->buffer, buf->memory, 0));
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

int vkmm_alloc(vkmm_device *d, size_t bytes, const float *data, vkmm_buffer **out, vkmm_error *error) {
    vkmm_buffer *buf = calloc(1, sizeof(*buf));
    if (!buf) return fail(error, "buffer context", VK_ERROR_OUT_OF_HOST_MEMORY);
    buf->size = bytes;
    if (init_buffer(d, buf, data, error)) {
        vkmm_free(d, buf);
        return -1;
    }
    *out = buf;
    return 0;
}

int vkmm_run(vkmm_device *d, vkmm_buffer *left, vkmm_buffer *right, vkmm_buffer *out,
             vkmm_layout layout, uint32_t batches, float *result, vkmm_error *error) {
    vkmm_buffer *buffers[] = {left, right, out};
    VkDescriptorBufferInfo infos[3];
    VkWriteDescriptorSet writes[3];
    for (uint32_t i = 0; i < 3; ++i) {
        infos[i] = (VkDescriptorBufferInfo){.buffer = buffers[i]->buffer, .range = buffers[i]->size};
        writes[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = d->set, .dstBinding = i, .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &infos[i]};
    }
    CHECK(ResetCommandPool(d->device, d->commands, 0));
    d->UpdateDescriptorSets(d->device, 3, writes, 0, NULL);
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    CHECK(BeginCommandBuffer(d->cmd, &begin));
    d->CmdBindPipeline(d->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d->pipeline);
    d->CmdBindDescriptorSets(d->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d->layout, 0, 1, &d->set, 0, NULL);
    d->CmdPushConstants(d->cmd, d->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(layout), &layout);
    d->CmdDispatch(d->cmd, (layout.cols + 7)/8, (layout.rows + 7)/8, batches);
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
