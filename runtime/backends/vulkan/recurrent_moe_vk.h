#ifndef EOS_VULKAN_RECURRENT_MOE_H
#define EOS_VULKAN_RECURRENT_MOE_H

#include <stddef.h>
#include <stdint.h>

typedef struct vkq4_ctx vkq4_ctx;
typedef struct vkq4_buf vkq4_buf;

typedef struct {
    char message[256];
} vkq4_error;

typedef struct {
    char device_name[256];
    uint32_t device_type;
    uint32_t max_storage_range;
    uint32_t max_groups[3];
    uint32_t subgroup_size;
    uint32_t subgroup_supported_stages;
    uint32_t subgroup_supported_ops;
    uint32_t has_subgroup_arith;
} vkq4_info;

enum {
    VKQ4_PIPE_LINEAR = 0,
    VKQ4_PIPE_MOE_TQ3 = 1,
    VKQ4_PIPE_STATE_VOCAB = 2,
    VKQ4_PIPE_LOOPED_MOE = 3,
    VKQ4_PIPE_GLIMMER_NVFP4 = 4,
    VKQ4_PIPE_COUNT = 5
};

typedef struct {
    int pipe; // 0..3, or -1 => compute memory barrier
    uint32_t gx, gy, gz;
    vkq4_buf *bufs[8]; // NULL slots automatically bind dummy 16-byte buffer
    uint32_t params[16]; // 64 bytes push constants
} vkq4_op;

int vkq4_open(const uint32_t *lin_spv, size_t lin_bytes,
              const uint32_t *moe_spv, size_t moe_bytes,
              const uint32_t *stv_spv, size_t stv_bytes,
              vkq4_ctx **out, vkq4_info *info, vkq4_error *err);
void vkq4_close(vkq4_ctx *ctx);

int vkq4_alloc_device(vkq4_ctx *ctx, size_t bytes, const void *data, int zero_init,
                      vkq4_buf **out, vkq4_error *err);
int vkq4_alloc_host(vkq4_ctx *ctx, size_t bytes, const void *data,
                    vkq4_buf **out, vkq4_error *err);
void vkq4_free_buf(vkq4_ctx *ctx, vkq4_buf *buf);
void *vkq4_buf_mapping(vkq4_buf *buf);
int vkq4_flush_host(vkq4_ctx *ctx, vkq4_buf *buf, vkq4_error *err);
int vkq4_invalidate_host(vkq4_ctx *ctx, vkq4_buf *buf, vkq4_error *err);

int vkq4_copy_multi(vkq4_ctx *ctx, vkq4_buf **srcs, const size_t *src_offs,
                    vkq4_buf **dsts, const size_t *dst_offs, const size_t *sizes,
                    int count, vkq4_error *err);

int vkq4_exec_ops(vkq4_ctx *ctx, const vkq4_op *ops, size_t count, vkq4_error *err);
int vkq4_load_pipe(vkq4_ctx *ctx, int slot, const uint32_t *spv, size_t bytes, vkq4_error *err);

#endif
