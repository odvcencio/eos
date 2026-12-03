#ifndef EOS_VULKAN_MATMUL_H
#define EOS_VULKAN_MATMUL_H
#include <stddef.h>
#include <stdint.h>

typedef struct vkmm_device vkmm_device;
typedef struct vkmm_buffer vkmm_buffer;
typedef struct {
    uint32_t rows, inner, cols, rhs_batch_stride, transpose_left, transpose_right;
} vkmm_layout;
typedef struct {
    char message[256];
} vkmm_error;
typedef struct {
    char name[256];
    uint32_t max_buffer_bytes, max_groups[3];
} vkmm_limits;

// A successful open with a null device means no Vulkan 1.1 compute device.
int vkmm_open(const uint32_t *code, size_t bytes, vkmm_device **out, vkmm_limits *limits, vkmm_error *error);
void vkmm_close(vkmm_device *d);
int vkmm_alloc(vkmm_device *d, size_t bytes, const float *data, vkmm_buffer **out, vkmm_error *error);
void vkmm_free(vkmm_device *d, vkmm_buffer *buf);
int vkmm_run(vkmm_device *d, vkmm_buffer *left, vkmm_buffer *right, vkmm_buffer *out,
             vkmm_layout layout, uint32_t batches, float *result, vkmm_error *error);
#endif
