#ifndef EOS_PORTABLE_DECODER_DISPATCH_H
#define EOS_PORTABLE_DECODER_DISPATCH_H
#include <stdint.h>

typedef struct {
    uint32_t op, src, dst, width;
    uint32_t weights, scales, bias, group_size;
    uint32_t format, a, b, c, d, e, f, g;
} eos_decoder_params;

typedef struct {
    uint32_t x, y, set;
    eos_decoder_params params;
} eos_decoder_dispatch;

#endif
