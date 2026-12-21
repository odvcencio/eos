//go:build darwin && cgo

package metal

/*
#cgo CFLAGS: -x objective-c -fobjc-arc
#cgo LDFLAGS: -framework Metal -framework Foundation

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t rows, batch, tokens, hidden, heads, headDim, inter;
    uint32_t vocab, maxPos, typeVocab;
    float eps, attnScale;
    uint32_t isCLS;
} EosBERTParams;

typedef struct {
    uint32_t M, N, K, hasBias, fuseGELU;
} EosBERTGemmParams;

typedef struct {
    void *device;
    void *queue;
    void *pEmbedLN;
    void *pGemm;
    void *pFA2;
    void *pBiasResLN;
    void *pPoolL2;
} EosMetalBERTCtx;

typedef struct {
    void *buf;
} EosMetalBERTBuf;

typedef struct {
    void *wQKV;
    void *bQKV;
    void *wO;
    void *bO;
    void *ln1W;
    void *ln1B;
    void *wFF1;
    void *bFF1;
    void *wFF2;
    void *bFF2;
    void *ln2W;
    void *ln2B;
} EosMetalBERTLayer;

static char *eos_bert_dup_err(NSString *s) {
    if (!s) return NULL;
    const char *c = [s UTF8String];
    return c ? strdup(c) : NULL;
}

static int eos_bert_ctx_create(const char *src, EosMetalBERTCtx **outCtx, char **errOut) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            *errOut = strdup("no Metal device available");
            return -1;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) {
            *errOut = strdup("failed to create Metal command queue");
            return -1;
        }
        NSError *err = nil;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:opts error:&err];
        if (!lib) {
            *errOut = eos_bert_dup_err(err ? [err localizedDescription] : @"failed to compile bert_encoder.metal");
            return -1;
        }
        id<MTLComputePipelineState> (^mkPipe)(NSString *) = ^id<MTLComputePipelineState>(NSString *name) {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) {
                *errOut = eos_bert_dup_err([NSString stringWithFormat:@"missing Metal kernel %@", name]);
                return nil;
            }
            NSError *pe = nil;
            id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&pe];
            if (!ps) {
                *errOut = eos_bert_dup_err(pe ? [pe localizedDescription] : name);
                return nil;
            }
            return ps;
        };
        id<MTLComputePipelineState> pEmbedLN = mkPipe(@"eos_bert_embed_ln_fp16");
        if (!pEmbedLN) return -1;
        id<MTLComputePipelineState> pGemm = mkPipe(@"eos_bert_gemm_f16_bias_gelu");
        if (!pGemm) return -1;
        id<MTLComputePipelineState> pFA2 = mkPipe(@"eos_bert_fa2_bidir_fp16");
        if (!pFA2) return -1;
        id<MTLComputePipelineState> pBiasResLN = mkPipe(@"eos_bert_bias_res_ln_fp16");
        if (!pBiasResLN) return -1;
        id<MTLComputePipelineState> pPoolL2 = mkPipe(@"eos_bert_pool_l2_fp16");
        if (!pPoolL2) return -1;

        EosMetalBERTCtx *ctx = (EosMetalBERTCtx *)calloc(1, sizeof(EosMetalBERTCtx));
        ctx->device = (__bridge_retained void *)dev;
        ctx->queue = (__bridge_retained void *)q;
        ctx->pEmbedLN = (__bridge_retained void *)pEmbedLN;
        ctx->pGemm = (__bridge_retained void *)pGemm;
        ctx->pFA2 = (__bridge_retained void *)pFA2;
        ctx->pBiasResLN = (__bridge_retained void *)pBiasResLN;
        ctx->pPoolL2 = (__bridge_retained void *)pPoolL2;
        *outCtx = ctx;
        return 0;
    }
}

static void *eos_bert_alloc_shared(EosMetalBERTCtx *ctx, size_t nbytes, const void *initData) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
        id<MTLBuffer> buf = initData
            ? [dev newBufferWithBytes:initData length:nbytes options:MTLResourceStorageModeShared]
            : [dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
        if (!buf) return NULL;
        return (__bridge_retained void *)buf;
    }
}

static void *eos_bert_alloc_private(EosMetalBERTCtx *ctx, size_t nbytes) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
        id<MTLBuffer> buf = [dev newBufferWithLength:nbytes options:MTLResourceStorageModePrivate];
        if (!buf) return NULL;
        return (__bridge_retained void *)buf;
    }
}

static void eos_bert_release_buf(void *ptr) {
    if (ptr) {
        id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)ptr;
        (void)buf;
    }
}

static int eos_bert_run_forward(
    EosMetalBERTCtx *ctx,
    const EosBERTParams *bp,
    int numLayers,
    void *inputIDsBuf,
    void *maskBuf,
    void *typeIDsBuf,
    void *wordEmbBuf,
    void *posEmbBuf,
    void *typeEmbBuf,
    void *embLNWBuf,
    void *embLNBBuf,
    const EosMetalBERTLayer *layers,
    void *hiddenBuf,
    void *residualBuf,
    void *workBuf,
    void *ctxBuf,
    void *outBuf,
    double *gpuMsOut,
    char **errOut
) {
    @autoreleasepool {
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx->queue;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        if (!cb) {
            *errOut = strdup("failed to create Metal command buffer");
            return -1;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) {
            *errOut = strdup("failed to create Metal compute encoder");
            return -1;
        }

        id<MTLBuffer> bInputIDs = (__bridge id<MTLBuffer>)inputIDsBuf;
        id<MTLBuffer> bMask = (__bridge id<MTLBuffer>)maskBuf;
        id<MTLBuffer> bTypeIDs = (__bridge id<MTLBuffer>)typeIDsBuf;
        id<MTLBuffer> bWordEmb = (__bridge id<MTLBuffer>)wordEmbBuf;
        id<MTLBuffer> bPosEmb = (__bridge id<MTLBuffer>)posEmbBuf;
        id<MTLBuffer> bTypeEmb = (__bridge id<MTLBuffer>)typeEmbBuf;
        id<MTLBuffer> bEmbLNW = (__bridge id<MTLBuffer>)embLNWBuf;
        id<MTLBuffer> bEmbLNB = (__bridge id<MTLBuffer>)embLNBBuf;
        id<MTLBuffer> bHidden = (__bridge id<MTLBuffer>)hiddenBuf;
        id<MTLBuffer> bResidual = (__bridge id<MTLBuffer>)residualBuf;
        id<MTLBuffer> bWork = (__bridge id<MTLBuffer>)workBuf;
        id<MTLBuffer> bCtx = (__bridge id<MTLBuffer>)ctxBuf;
        id<MTLBuffer> bOut = (__bridge id<MTLBuffer>)outBuf;

        id<MTLComputePipelineState> pEmbedLN = (__bridge id<MTLComputePipelineState>)ctx->pEmbedLN;
        id<MTLComputePipelineState> pGemm = (__bridge id<MTLComputePipelineState>)ctx->pGemm;
        id<MTLComputePipelineState> pFA2 = (__bridge id<MTLComputePipelineState>)ctx->pFA2;
        id<MTLComputePipelineState> pBiasResLN = (__bridge id<MTLComputePipelineState>)ctx->pBiasResLN;
        id<MTLComputePipelineState> pPoolL2 = (__bridge id<MTLComputePipelineState>)ctx->pPoolL2;

        // 1. Fused Embed + LN -> bHidden
        [enc setComputePipelineState:pEmbedLN];
        [enc setBuffer:bInputIDs offset:0 atIndex:0];
        [enc setBuffer:bTypeIDs offset:0 atIndex:1];
        [enc setBuffer:bWordEmb offset:0 atIndex:2];
        [enc setBuffer:bPosEmb offset:0 atIndex:3];
        [enc setBuffer:bTypeEmb offset:0 atIndex:4];
        [enc setBuffer:bEmbLNW offset:0 atIndex:5];
        [enc setBuffer:bEmbLNB offset:0 atIndex:6];
        [enc setBuffer:bHidden offset:0 atIndex:7];
        [enc setBytes:bp length:sizeof(EosBERTParams) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(bp->rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        uint32_t M = bp->rows;
        uint32_t H = bp->hidden;
        uint32_t I = bp->inter;
        uint32_t qBlocks = (bp->tokens + 15u) / 16u;
        uint32_t mTiles = (M + 63u) / 64u;

        // All encoder layers in ONE command buffer!
        for (int l = 0; l < numLayers; ++l) {
            const EosMetalBERTLayer *lr = &layers[l];
            id<MTLBuffer> wQKV = (__bridge id<MTLBuffer>)lr->wQKV;
            id<MTLBuffer> bQKV = (__bridge id<MTLBuffer>)lr->bQKV;
            id<MTLBuffer> wO = (__bridge id<MTLBuffer>)lr->wO;
            id<MTLBuffer> bO = (__bridge id<MTLBuffer>)lr->bO;
            id<MTLBuffer> ln1W = (__bridge id<MTLBuffer>)lr->ln1W;
            id<MTLBuffer> ln1B = (__bridge id<MTLBuffer>)lr->ln1B;
            id<MTLBuffer> wFF1 = (__bridge id<MTLBuffer>)lr->wFF1;
            id<MTLBuffer> bFF1 = (__bridge id<MTLBuffer>)lr->bFF1;
            id<MTLBuffer> wFF2 = (__bridge id<MTLBuffer>)lr->wFF2;
            id<MTLBuffer> bFF2 = (__bridge id<MTLBuffer>)lr->bFF2;
            id<MTLBuffer> ln2W = (__bridge id<MTLBuffer>)lr->ln2W;
            id<MTLBuffer> ln2B = (__bridge id<MTLBuffer>)lr->ln2B;

            // QKV = hidden @ wQKV^T + bQKV -> bWork
            EosBERTGemmParams gpQKV = {M, 3u * H, H, 1u, 0u};
            [enc setComputePipelineState:pGemm];
            [enc setBuffer:bHidden offset:0 atIndex:0];
            [enc setBuffer:wQKV offset:0 atIndex:1];
            [enc setBuffer:bQKV offset:0 atIndex:2];
            [enc setBuffer:bWork offset:0 atIndex:3];
            [enc setBytes:&gpQKV length:sizeof(gpQKV) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((3u * H + 63u) / 64u, mTiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // FA2 bidirectional masked self-attention: bWork -> bCtx
            [enc setComputePipelineState:pFA2];
            [enc setBuffer:bWork offset:0 atIndex:0];
            [enc setBuffer:bMask offset:0 atIndex:1];
            [enc setBuffer:bCtx offset:0 atIndex:2];
            [enc setBytes:bp length:sizeof(EosBERTParams) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(bp->heads, qBlocks, bp->batch) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // O proj: bCtx @ wO^T -> bWork
            EosBERTGemmParams gpO = {M, H, H, 0u, 0u};
            [enc setComputePipelineState:pGemm];
            [enc setBuffer:bCtx offset:0 atIndex:0];
            [enc setBuffer:wO offset:0 atIndex:1];
            [enc setBuffer:bO offset:0 atIndex:2];
            [enc setBuffer:bWork offset:0 atIndex:3];
            [enc setBytes:&gpO length:sizeof(gpO) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((H + 63u) / 64u, mTiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // bResidual = LN(bWork + bO + bHidden)
            [enc setComputePipelineState:pBiasResLN];
            [enc setBuffer:bWork offset:0 atIndex:0];
            [enc setBuffer:bO offset:0 atIndex:1];
            [enc setBuffer:bHidden offset:0 atIndex:2];
            [enc setBuffer:ln1W offset:0 atIndex:3];
            [enc setBuffer:ln1B offset:0 atIndex:4];
            [enc setBuffer:bResidual offset:0 atIndex:5];
            [enc setBytes:bp length:sizeof(EosBERTParams) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // FF1 + bias + GELU: bResidual @ wFF1^T + bFF1 -> bWork
            EosBERTGemmParams gpFF1 = {M, I, H, 1u, 1u};
            [enc setComputePipelineState:pGemm];
            [enc setBuffer:bResidual offset:0 atIndex:0];
            [enc setBuffer:wFF1 offset:0 atIndex:1];
            [enc setBuffer:bFF1 offset:0 atIndex:2];
            [enc setBuffer:bWork offset:0 atIndex:3];
            [enc setBytes:&gpFF1 length:sizeof(gpFF1) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((I + 63u) / 64u, mTiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // FF2: bWork @ wFF2^T -> bCtx
            EosBERTGemmParams gpFF2 = {M, H, I, 0u, 0u};
            [enc setComputePipelineState:pGemm];
            [enc setBuffer:bWork offset:0 atIndex:0];
            [enc setBuffer:wFF2 offset:0 atIndex:1];
            [enc setBuffer:bFF2 offset:0 atIndex:2];
            [enc setBuffer:bCtx offset:0 atIndex:3];
            [enc setBytes:&gpFF2 length:sizeof(gpFF2) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((H + 63u) / 64u, mTiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // bHidden = LN(bCtx + bFF2 + bResidual)
            [enc setComputePipelineState:pBiasResLN];
            [enc setBuffer:bCtx offset:0 atIndex:0];
            [enc setBuffer:bFF2 offset:0 atIndex:1];
            [enc setBuffer:bResidual offset:0 atIndex:2];
            [enc setBuffer:ln2W offset:0 atIndex:3];
            [enc setBuffer:ln2B offset:0 atIndex:4];
            [enc setBuffer:bHidden offset:0 atIndex:5];
            [enc setBytes:bp length:sizeof(EosBERTParams) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // Pool + L2 norm -> bOut (FP32)
        [enc setComputePipelineState:pPoolL2];
        [enc setBuffer:bHidden offset:0 atIndex:0];
        [enc setBuffer:bMask offset:0 atIndex:1];
        [enc setBuffer:bOut offset:0 atIndex:2];
        [enc setBytes:bp length:sizeof(EosBERTParams) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(bp->batch, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            *errOut = eos_bert_dup_err(cb.error ? [cb.error localizedDescription] : @"Metal BERT CB failed");
            return -1;
        }
        if (gpuMsOut) {
            *gpuMsOut = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        return 0;
    }
}

static void *eos_bert_buf_contents(void *ptr) {
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)ptr;
    return [buf contents];
}
*/
import "C"

import (
	_ "embed"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"sync"
	"unsafe"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
)

//go:embed bert_encoder.metal
var metalBERTEncoderSource string

type metalBERTModelKey struct {
	generation string
	layers     int
	hidden     int
	heads      int
	inter      int
	vocab      int
	maxPos     int
	typeVocab  int
	tokPtr     uintptr
	q0Ptr      uintptr
}

type metalBERTLayerResident struct {
	wQKV, bQKV unsafe.Pointer
	wO, bO     unsafe.Pointer
	ln1W, ln1B unsafe.Pointer
	wFF1, bFF1 unsafe.Pointer
	wFF2, bFF2 unsafe.Pointer
	ln2W, ln2B unsafe.Pointer
}

type metalBERTModelResident struct {
	wordEmb  unsafe.Pointer
	posEmb   unsafe.Pointer
	typeEmb  unsafe.Pointer
	embLNW   unsafe.Pointer
	embLNB   unsafe.Pointer
	layers   []metalBERTLayerResident
	cLayers  []C.EosMetalBERTLayer
	lastUsed uint64
}

func (m *metalBERTModelResident) release() {
	for _, p := range []unsafe.Pointer{m.wordEmb, m.posEmb, m.typeEmb, m.embLNW, m.embLNB} {
		C.eos_bert_release_buf(p)
	}
	for _, l := range m.layers {
		for _, p := range []unsafe.Pointer{l.wQKV, l.bQKV, l.wO, l.bO, l.ln1W, l.ln1B, l.wFF1, l.bFF1, l.wFF2, l.bFF2, l.ln2W, l.ln2B} {
			C.eos_bert_release_buf(p)
		}
	}
	m.layers = nil
	m.cLayers = nil
}

type metalBERTState struct {
	mu       sync.Mutex
	ctx      *C.EosMetalBERTCtx
	models   map[metalBERTModelKey]*metalBERTModelResident
	useClock uint64

	inputIDsBuf unsafe.Pointer
	inputIDsCap int
	maskBuf     unsafe.Pointer
	maskCap     int
	typeIDsBuf  unsafe.Pointer
	typeIDsCap  int
	hiddenBuf   unsafe.Pointer
	hiddenCap   int
	resBuf      unsafe.Pointer
	resCap      int
	workBuf     unsafe.Pointer
	workCap     int
	ctxBuf      unsafe.Pointer
	ctxCap      int
	outBuf      unsafe.Pointer
	outCap      int
	lastGPUMs   float64
}

var (
	metalBERTOnce  sync.Once
	metalBERTCache *metalBERTState
	metalBERTErr   error
)

func getMetalBERTState() (*metalBERTState, error) {
	metalBERTOnce.Do(func() {
		csrc := C.CString(metalBERTEncoderSource)
		defer C.free(unsafe.Pointer(csrc))
		var ctx *C.EosMetalBERTCtx
		var cErr *C.char
		if C.eos_bert_ctx_create(csrc, &ctx, &cErr) != 0 {
			defer C.free(unsafe.Pointer(cErr))
			metalBERTErr = fmt.Errorf("metal fast BERT init: %s", C.GoString(cErr))
			return
		}
		metalBERTCache = &metalBERTState{
			ctx:    ctx,
			models: make(map[metalBERTModelKey]*metalBERTModelResident),
		}
	})
	return metalBERTCache, metalBERTErr
}

func f32ToF16Bits(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xff) - 127 + 15
	mant := bits & 0x7fffff
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		mant = (mant | 0x800000) >> uint(1-exp)
		return sign | uint16((mant+0x1000)>>13)
	}
	if exp >= 31 {
		if mant != 0 && (bits&0x7f800000) == 0x7f800000 {
			return sign | 0x7e00
		}
		return sign | 0x7c00
	}
	return sign | uint16(exp<<10) | uint16((mant+0x1000)>>13)
}

func (st *metalBERTState) uploadF16(data []float32, scratch *[]uint16) (unsafe.Pointer, error) {
	if cap(*scratch) < len(data) {
		*scratch = make([]uint16, len(data))
	}
	buf := (*scratch)[:len(data)]
	for i, v := range data {
		buf[i] = f32ToF16Bits(v)
	}
	ptr := C.eos_bert_alloc_shared(st.ctx, C.size_t(len(buf)*2), unsafe.Pointer(&buf[0]))
	if ptr == nil {
		return nil, fmt.Errorf("metal fast BERT: failed to allocate FP16 buffer (%d bytes)", len(buf)*2)
	}
	return ptr, nil
}

func (st *metalBERTState) uploadF32(data []float32) (unsafe.Pointer, error) {
	ptr := C.eos_bert_alloc_shared(st.ctx, C.size_t(len(data)*4), unsafe.Pointer(&data[0]))
	if ptr == nil {
		return nil, fmt.Errorf("metal fast BERT: failed to allocate FP32 buffer (%d bytes)", len(data)*4)
	}
	return ptr, nil
}

func (st *metalBERTState) ensureShared(ptr *unsafe.Pointer, curCap *int, needBytes int) error {
	if *ptr != nil && *curCap >= needBytes {
		return nil
	}
	C.eos_bert_release_buf(*ptr)
	*ptr = C.eos_bert_alloc_shared(st.ctx, C.size_t(needBytes), nil)
	if *ptr == nil {
		*curCap = 0
		return fmt.Errorf("metal fast BERT: failed to allocate shared scratch (%d bytes)", needBytes)
	}
	*curCap = needBytes
	return nil
}

func (st *metalBERTState) ensurePrivate(ptr *unsafe.Pointer, curCap *int, needBytes int) error {
	if *ptr != nil && *curCap >= needBytes {
		return nil
	}
	C.eos_bert_release_buf(*ptr)
	*ptr = C.eos_bert_alloc_private(st.ctx, C.size_t(needBytes))
	if *ptr == nil {
		*curCap = 0
		return fmt.Errorf("metal fast BERT: failed to allocate private scratch (%d bytes)", needBytes)
	}
	*curCap = needBytes
	return nil
}

type metalBERTConfig struct {
	layers, hidden, heads, headDim, inter int
	vocab, maxPos, typeVocab              int
	eps                                   float64
	isCLS                                 bool
}

func parseMetalBERTConfig(attrs map[string]string, inputs []*backend.Tensor) (metalBERTConfig, bool) {
	var cfg metalBERTConfig
	if os.Getenv("EOS_METAL_BERT_FAST") == "0" {
		return cfg, false
	}
	if attrs != nil {
		if k := strings.TrimSpace(attrs["dflash_conv_kernel_size"]); k != "" && k != "0" {
			return cfg, false
		}
		if strings.TrimSpace(attrs["dflash_tap_layer_ids"]) != "" {
			return cfg, false
		}
	}
	layers := 1
	heads := 1
	eps := 1e-12
	act := "gelu"
	pooling := "masked_mean"
	if attrs != nil {
		if s := strings.TrimSpace(attrs["num_hidden_layers"]); s != "" {
			v, err := strconv.Atoi(s)
			if err != nil || v <= 0 {
				return cfg, false
			}
			layers = v
		}
		if s := strings.TrimSpace(attrs["num_attention_heads"]); s != "" {
			v, err := strconv.Atoi(s)
			if err != nil || v <= 0 {
				return cfg, false
			}
			heads = v
		}
		if s := strings.TrimSpace(attrs["epsilon"]); s != "" {
			v, err := strconv.ParseFloat(s, 64)
			if err != nil || v < 0 {
				return cfg, false
			}
			eps = v
		}
		if s := strings.TrimSpace(attrs["hidden_act"]); s != "" {
			act = strings.ToLower(s)
		}
		if s := strings.TrimSpace(attrs["pooling"]); s != "" {
			pooling = strings.ToLower(s)
		}
	}
	if act != "gelu" {
		return cfg, false
	}
	isCLS := false
	switch pooling {
	case "cls":
		isCLS = true
	case "mean", "masked_mean":
	default:
		return cfg, false
	}
	if len(inputs) != 8+layers*16 {
		return cfg, false
	}
	if len(inputs[0].Shape) != 2 || len(inputs[1].Shape) != 2 || len(inputs[2].Shape) != 2 {
		return cfg, false
	}
	if len(inputs[3].Shape) != 2 || len(inputs[4].Shape) != 2 || len(inputs[5].Shape) != 2 {
		return cfg, false
	}
	if len(inputs[0].I32) == 0 || len(inputs[1].I32) == 0 || len(inputs[2].I32) == 0 {
		return cfg, false
	}
	if len(inputs[3].F32) == 0 || len(inputs[8].F32) == 0 || len(inputs[18].F32) == 0 {
		return cfg, false
	}
	vocab, hidden := inputs[3].Shape[0], inputs[3].Shape[1]
	maxPos := inputs[4].Shape[0]
	typeVocab := inputs[5].Shape[0]
	inter := inputs[18].Shape[0]
	if hidden <= 0 || heads <= 0 || hidden%heads != 0 || inter <= 0 {
		return cfg, false
	}
	headDim := hidden / heads
	if hidden%8 != 0 || inter%8 != 0 || headDim%8 != 0 || headDim > 128 {
		return cfg, false
	}
	if inputs[0].Shape[1] > maxPos {
		return cfg, false
	}
	return metalBERTConfig{
		layers: layers, hidden: hidden, heads: heads, headDim: headDim, inter: inter,
		vocab: vocab, maxPos: maxPos, typeVocab: typeVocab, eps: eps, isCLS: isCLS,
	}, true
}

func (st *metalBERTState) getOrBindModel(cfg metalBERTConfig, inputs []*backend.Tensor, generation string) (*metalBERTModelResident, error) {
	var tokPtr, q0Ptr uintptr
	if len(inputs[3].F32) > 0 {
		tokPtr = uintptr(unsafe.Pointer(&inputs[3].F32[0]))
	}
	if len(inputs[8].F32) > 0 {
		q0Ptr = uintptr(unsafe.Pointer(&inputs[8].F32[0]))
	}
	key := metalBERTModelKey{
		generation: generation,
		layers:     cfg.layers, hidden: cfg.hidden, heads: cfg.heads, inter: cfg.inter,
		vocab: cfg.vocab, maxPos: cfg.maxPos, typeVocab: cfg.typeVocab,
		tokPtr: tokPtr, q0Ptr: q0Ptr,
	}
	st.useClock++
	if m, ok := st.models[key]; ok {
		m.lastUsed = st.useClock
		return m, nil
	}
	const maxResident = 4
	if len(st.models) >= maxResident {
		var oldestK metalBERTModelKey
		var oldest *metalBERTModelResident
		for k, m := range st.models {
			if oldest == nil || m.lastUsed < oldest.lastUsed {
				oldest = m
				oldestK = k
			}
		}
		if oldest != nil {
			oldest.release()
			delete(st.models, oldestK)
		}
	}

	m := &metalBERTModelResident{
		layers:   make([]metalBERTLayerResident, cfg.layers),
		cLayers:  make([]C.EosMetalBERTLayer, cfg.layers),
		lastUsed: st.useClock,
	}
	ok := false
	defer func() {
		if !ok {
			m.release()
		}
	}()
	var f16Scratch []uint16
	var err error
	if m.wordEmb, err = st.uploadF32(inputs[3].F32); err != nil {
		return nil, err
	}
	if m.posEmb, err = st.uploadF32(inputs[4].F32); err != nil {
		return nil, err
	}
	if m.typeEmb, err = st.uploadF32(inputs[5].F32); err != nil {
		return nil, err
	}
	if m.embLNW, err = st.uploadF32(inputs[6].F32); err != nil {
		return nil, err
	}
	if m.embLNB, err = st.uploadF32(inputs[7].F32); err != nil {
		return nil, err
	}

	hh := cfg.hidden * cfg.hidden
	qkvMat := make([]float32, 3*hh)
	qkvBias := make([]float32, 3*cfg.hidden)
	for l := 0; l < cfg.layers; l++ {
		base := 8 + l*16
		copy(qkvMat[0:hh], inputs[base+0].F32)
		copy(qkvMat[hh:2*hh], inputs[base+2].F32)
		copy(qkvMat[2*hh:3*hh], inputs[base+4].F32)
		copy(qkvBias[0:cfg.hidden], inputs[base+1].F32)
		copy(qkvBias[cfg.hidden:2*cfg.hidden], inputs[base+3].F32)
		copy(qkvBias[2*cfg.hidden:3*cfg.hidden], inputs[base+5].F32)
		var lr metalBERTLayerResident
		if lr.wQKV, err = st.uploadF16(qkvMat, &f16Scratch); err != nil {
			return nil, err
		}
		if lr.bQKV, err = st.uploadF32(qkvBias); err != nil {
			return nil, err
		}
		if lr.wO, err = st.uploadF16(inputs[base+6].F32, &f16Scratch); err != nil {
			return nil, err
		}
		if lr.bO, err = st.uploadF32(inputs[base+7].F32); err != nil {
			return nil, err
		}
		if lr.ln1W, err = st.uploadF32(inputs[base+8].F32); err != nil {
			return nil, err
		}
		if lr.ln1B, err = st.uploadF32(inputs[base+9].F32); err != nil {
			return nil, err
		}
		if lr.wFF1, err = st.uploadF16(inputs[base+10].F32, &f16Scratch); err != nil {
			return nil, err
		}
		if lr.bFF1, err = st.uploadF32(inputs[base+11].F32); err != nil {
			return nil, err
		}
		if lr.wFF2, err = st.uploadF16(inputs[base+12].F32, &f16Scratch); err != nil {
			return nil, err
		}
		if lr.bFF2, err = st.uploadF32(inputs[base+13].F32); err != nil {
			return nil, err
		}
		if lr.ln2W, err = st.uploadF32(inputs[base+14].F32); err != nil {
			return nil, err
		}
		if lr.ln2B, err = st.uploadF32(inputs[base+15].F32); err != nil {
			return nil, err
		}
		m.layers[l] = lr
		m.cLayers[l] = C.EosMetalBERTLayer{
			wQKV: lr.wQKV, bQKV: lr.bQKV,
			wO: lr.wO, bO: lr.bO,
			ln1W: lr.ln1W, ln1B: lr.ln1B,
			wFF1: lr.wFF1, bFF1: lr.bFF1,
			wFF2: lr.wFF2, bFF2: lr.bFF2,
			ln2W: lr.ln2W, ln2B: lr.ln2B,
		}
	}
	ok = true
	st.models[key] = m
	return m, nil
}

func runFastBERTMetalDirect(attrs map[string]string, generation string, inputs []*backend.Tensor) (*backend.Tensor, float64, bool, error) {
	cfg, ok := parseMetalBERTConfig(attrs, inputs)
	if !ok {
		return nil, 0, false, nil
	}
	st, err := getMetalBERTState()
	if err != nil {
		return nil, 0, false, nil
	}
	st.mu.Lock()
	defer st.mu.Unlock()

	batch, tokens := inputs[0].Shape[0], inputs[0].Shape[1]
	rows := batch * tokens
	m, err := st.getOrBindModel(cfg, inputs, generation)
	if err != nil {
		return nil, 0, true, err
	}

	if err := st.ensureShared(&st.inputIDsBuf, &st.inputIDsCap, rows*4); err != nil {
		return nil, 0, true, err
	}
	if err := st.ensureShared(&st.maskBuf, &st.maskCap, rows*4); err != nil {
		return nil, 0, true, err
	}
	if err := st.ensureShared(&st.typeIDsBuf, &st.typeIDsCap, rows*4); err != nil {
		return nil, 0, true, err
	}
	if err := st.ensurePrivate(&st.hiddenBuf, &st.hiddenCap, rows*cfg.hidden*2); err != nil {
		return nil, 0, true, err
	}
	if err := st.ensurePrivate(&st.resBuf, &st.resCap, rows*cfg.hidden*2); err != nil {
		return nil, 0, true, err
	}
	workElems := rows * max(3*cfg.hidden, cfg.inter)
	if err := st.ensurePrivate(&st.workBuf, &st.workCap, workElems*2); err != nil {
		return nil, 0, true, err
	}
	if err := st.ensurePrivate(&st.ctxBuf, &st.ctxCap, rows*cfg.hidden*2); err != nil {
		return nil, 0, true, err
	}
	outElems := batch * cfg.hidden
	if err := st.ensureShared(&st.outBuf, &st.outCap, outElems*4); err != nil {
		return nil, 0, true, err
	}

	copy(unsafe.Slice((*int32)(C.eos_bert_buf_contents(st.inputIDsBuf)), rows), inputs[0].I32)
	copy(unsafe.Slice((*int32)(C.eos_bert_buf_contents(st.maskBuf)), rows), inputs[1].I32)
	copy(unsafe.Slice((*int32)(C.eos_bert_buf_contents(st.typeIDsBuf)), rows), inputs[2].I32)

	isCLS := C.uint32_t(0)
	if cfg.isCLS {
		isCLS = 1
	}
	bp := C.EosBERTParams{
		rows: C.uint32_t(rows), batch: C.uint32_t(batch), tokens: C.uint32_t(tokens),
		hidden: C.uint32_t(cfg.hidden), heads: C.uint32_t(cfg.heads), headDim: C.uint32_t(cfg.headDim),
		inter: C.uint32_t(cfg.inter), vocab: C.uint32_t(cfg.vocab), maxPos: C.uint32_t(cfg.maxPos),
		typeVocab: C.uint32_t(cfg.typeVocab), eps: C.float(cfg.eps),
		attnScale: C.float(1.0 / math.Sqrt(float64(cfg.headDim))),
		isCLS:     isCLS,
	}
	var gpuMs C.double
	var cErr *C.char
	rc := C.eos_bert_run_forward(
		st.ctx, &bp, C.int(cfg.layers),
		st.inputIDsBuf, st.maskBuf, st.typeIDsBuf,
		m.wordEmb, m.posEmb, m.typeEmb, m.embLNW, m.embLNB,
		&m.cLayers[0],
		st.hiddenBuf, st.resBuf, st.workBuf, st.ctxBuf, st.outBuf,
		&gpuMs, &cErr,
	)
	if rc != 0 {
		defer C.free(unsafe.Pointer(cErr))
		return nil, 0, true, fmt.Errorf("metal fast BERT run: %s", C.GoString(cErr))
	}
	st.lastGPUMs = float64(gpuMs)
	out := make([]float32, outElems)
	copy(out, unsafe.Slice((*float32)(C.eos_bert_buf_contents(st.outBuf)), outElems))
	return backend.NewTensorF32([]int{batch, cfg.hidden}, out), float64(gpuMs), true, nil
}

func (e *executor) runFastBERTMetal(step eosartifact.Step, _ eosartifact.ValueType, inputs []*backend.Tensor) (backend.StepDispatchResult, bool, error) {
	generation := "generic"
	if e.module != nil && e.module.Metadata != nil {
		if gen, ok := e.module.Metadata["pretrained_bert_package_weight_set_generation"].(string); ok {
			if trimmed := strings.TrimSpace(gen); trimmed != "" {
				generation = trimmed
			}
		}
	}
	out, gpuMs, handled, err := runFastBERTMetalDirect(step.Attributes, generation, inputs)
	if err != nil || !handled {
		return backend.StepDispatchResult{}, handled, err
	}
	return backend.StepDispatchResult{
		Outputs:      []*backend.Tensor{out},
		VariantEntry: "bert_fast_metal",
		Metadata: map[string]any{
			"execution_mode":  "device",
			"dispatch_mode":   "device",
			"launch_api":      "metal_fast_bert",
			"bert_precision":  "fp16",
			"gpu_elapsed_ms":  gpuMs,
		},
	}, true, nil
}
