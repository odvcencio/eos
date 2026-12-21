//go:build (linux || windows) && cgo

package vulkan

/*
#include "recurrent_moe_vk.h"
*/
import "C"

import (
	"fmt"
	"math"
	"os"
	"sync"
	"time"
	"unsafe"
)

// GlimmerNVFP4Compiled reports whether this build includes native Vulkan NVFP4 + Q4 KV compute.
const GlimmerNVFP4Compiled = true

// GlimmerNVFP4 executes NVFP4 (E2M1 + UE4M3 + scale2) GEMV/GEMM and byte-identical
// symmetric EOSKV1 Q4 KV GQA online-softmax decode attention on any Vulkan 1.1 GPU.
type GlimmerNVFP4 struct {
	mu             sync.Mutex
	ctx            *C.vkq4_ctx
	info           C.vkq4_info
	usingSubgroups bool
	closed         bool
}

// NewGlimmerNVFP4 opens a Vulkan 1.1 compute device and loads glimmer_nvfp4 (preferring
// the GL_KHR_shader_subgroup_arithmetic variant when supported with subgroupSize == 32).
func NewGlimmerNVFP4() (*GlimmerNVFP4, error) {
	linW, err := decodeSPIRVWords(recurrentMoELinearSPIRV)
	if err != nil {
		return nil, err
	}
	moeW, err := decodeSPIRVWords(recurrentMoEMoETQ3SPIRV)
	if err != nil {
		return nil, err
	}
	stvW, err := decodeSPIRVWords(recurrentMoEStateVocabSPIRV)
	if err != nil {
		return nil, err
	}
	var ctx *C.vkq4_ctx
	var info C.vkq4_info
	var verr C.vkq4_error
	if C.vkq4_open(
		(*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(linW))), C.size_t(len(recurrentMoELinearSPIRV)),
		(*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(moeW))), C.size_t(len(recurrentMoEMoETQ3SPIRV)),
		(*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(stvW))), C.size_t(len(recurrentMoEStateVocabSPIRV)),
		&ctx, &info, &verr) != 0 {
		return nil, vkq4Err(&verr)
	}

	g := &GlimmerNVFP4{ctx: ctx, info: info}
	wantSub := info.has_subgroup_arith != 0 && info.subgroup_size == 32 && os.Getenv("EOS_VULKAN_NO_SUBGROUPS") != "1"
	loaded := false
	if wantSub {
		subW, serr := decodeSPIRVWords(glimmerNVFP4SubgroupSPIRV)
		if serr == nil && C.vkq4_load_pipe(ctx, C.VKQ4_PIPE_GLIMMER_NVFP4,
			(*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(subW))), C.size_t(len(glimmerNVFP4SubgroupSPIRV)), &verr) == 0 {
			g.usingSubgroups = true
			loaded = true
		}
	}
	if !loaded {
		baseW, berr := decodeSPIRVWords(glimmerNVFP4SPIRV)
		if berr != nil {
			C.vkq4_close(ctx)
			return nil, berr
		}
		if C.vkq4_load_pipe(ctx, C.VKQ4_PIPE_GLIMMER_NVFP4,
			(*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(baseW))), C.size_t(len(glimmerNVFP4SPIRV)), &verr) != 0 {
			C.vkq4_close(ctx)
			return nil, vkq4Err(&verr)
		}
	}
	return g, nil
}

func (g *GlimmerNVFP4) Close() {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.closed {
		return
	}
	g.closed = true
	if g.ctx != nil {
		C.vkq4_close(g.ctx)
		g.ctx = nil
	}
}

func (g *GlimmerNVFP4) DeviceName() string   { return C.GoString(&g.info.device_name[0]) }
func (g *GlimmerNVFP4) UsingSubgroups() bool { return g.usingSubgroups }
func (g *GlimmerNVFP4) SubgroupSize() uint32 { return uint32(g.info.subgroup_size) }

func (g *GlimmerNVFP4) allocDeviceBytes(data []byte) (*C.vkq4_buf, error) {
	var b *C.vkq4_buf
	var verr C.vkq4_error
	var ptr unsafe.Pointer
	if len(data) > 0 {
		ptr = unsafe.Pointer(unsafe.SliceData(data))
	}
	if C.vkq4_alloc_device(g.ctx, C.size_t(len(data)), ptr, 1, &b, &verr) != 0 {
		return nil, vkq4Err(&verr)
	}
	return b, nil
}

func (g *GlimmerNVFP4) allocHostF32(n int, data []float32) (*C.vkq4_buf, error) {
	var b *C.vkq4_buf
	var verr C.vkq4_error
	var ptr unsafe.Pointer
	if len(data) > 0 {
		ptr = unsafe.Pointer(unsafe.SliceData(data))
	}
	if C.vkq4_alloc_host(g.ctx, C.size_t(n)*4, ptr, &b, &verr) != 0 {
		return nil, vkq4Err(&verr)
	}
	return b, nil
}

func (g *GlimmerNVFP4) readHostF32(b *C.vkq4_buf, n int) ([]float32, error) {
	var verr C.vkq4_error
	if C.vkq4_invalidate_host(g.ctx, b, &verr) != 0 {
		return nil, vkq4Err(&verr)
	}
	out := make([]float32, n)
	copy(out, unsafe.Slice((*float32)(C.vkq4_buf_mapping(b)), n))
	return out, nil
}

// NVFP4Linear runs NVFP4 (E2M1 + UE4M3 + scale2) matrix-vector (batch==1) or
// register-blocked tiled GEMM (batch>1). cols must be a positive multiple of 16.
func (g *GlimmerNVFP4) NVFP4Linear(wCodes, wScales []byte, scale2 float32, x []float32, rows, cols, batch int) ([]float32, error) {
	out, _, err := g.nvfp4Run(wCodes, wScales, scale2, x, rows, cols, batch, batch > 1, 1)
	return out, err
}

func (g *GlimmerNVFP4) nvfp4Run(wCodes, wScales []byte, scale2 float32, x []float32, rows, cols, batch int, tiled bool, benchIters int) ([]float32, time.Duration, error) {
	if rows <= 0 || cols <= 0 || cols%16 != 0 || batch <= 0 {
		return nil, 0, fmt.Errorf("vulkan nvfp4: invalid shape rows=%d cols=%d batch=%d", rows, cols, batch)
	}
	wantCodes := rows * (cols / 2)
	wantScales := rows * (cols / 16)
	if len(wCodes) != wantCodes || len(wScales) != wantScales || len(x) != batch*cols {
		return nil, 0, fmt.Errorf("vulkan nvfp4: buffer length mismatch codes=%d/%d scales=%d/%d x=%d/%d",
			len(wCodes), wantCodes, len(wScales), wantScales, len(x), batch*cols)
	}

	g.mu.Lock()
	defer g.mu.Unlock()
	if g.closed || g.ctx == nil {
		return nil, 0, fmt.Errorf("vulkan nvfp4: context closed")
	}

	bCodes, err := g.allocDeviceBytes(wCodes)
	if err != nil {
		return nil, 0, err
	}
	defer C.vkq4_free_buf(g.ctx, bCodes)
	bScales, err := g.allocDeviceBytes(wScales)
	if err != nil {
		return nil, 0, err
	}
	defer C.vkq4_free_buf(g.ctx, bScales)
	bX, err := g.allocHostF32(len(x), x)
	if err != nil {
		return nil, 0, err
	}
	defer C.vkq4_free_buf(g.ctx, bX)
	bOut, err := g.allocHostF32(batch*rows, nil)
	if err != nil {
		return nil, 0, err
	}
	defer C.vkq4_free_buf(g.ctx, bOut)

	var op C.vkq4_op
	op.pipe = C.VKQ4_PIPE_GLIMMER_NVFP4
	op.bufs[0] = bCodes
	op.bufs[1] = bScales
	op.bufs[2] = bX
	op.bufs[4] = bOut
	if tiled {
		op.params[0] = 1
		op.gx = C.uint32_t((rows + 15) / 16)
		op.gy = C.uint32_t((batch + 7) / 8)
	} else {
		op.params[0] = 0
		op.gx = C.uint32_t((rows + 3) / 4)
		op.gy = C.uint32_t(batch)
	}
	op.gz = 1
	op.params[1] = C.uint32_t(rows)
	op.params[2] = C.uint32_t(cols)
	op.params[3] = C.uint32_t(batch)
	op.params[4] = C.uint32_t(math.Float32bits(scale2))

	var verr C.vkq4_error
	// Warmup + parity readback
	if C.vkq4_exec_ops(g.ctx, &op, 1, &verr) != 0 {
		return nil, 0, vkq4Err(&verr)
	}
	res, err := g.readHostF32(bOut, batch*rows)
	if err != nil {
		return nil, 0, err
	}
	if benchIters <= 1 {
		return res, 0, nil
	}

	// Amortized GPU-only dispatch timing with DEVICE_LOCAL X and Out buffers
	xBytes := make([]byte, len(x)*4)
	copy(xBytes, unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(x))), len(xBytes)))
	bXDev, err := g.allocDeviceBytes(xBytes)
	if err != nil {
		return nil, 0, err
	}
	defer C.vkq4_free_buf(g.ctx, bXDev)
	var bOutDev *C.vkq4_buf
	if C.vkq4_alloc_device(g.ctx, C.size_t(batch*rows)*4, nil, 0, &bOutDev, &verr) != 0 {
		return nil, 0, vkq4Err(&verr)
	}
	defer C.vkq4_free_buf(g.ctx, bOutDev)
	op.bufs[2] = bXDev
	op.bufs[4] = bOutDev

	var barrier C.vkq4_op
	barrier.pipe = -1
	ops1 := []C.vkq4_op{op}
	opsN := make([]C.vkq4_op, 0, (benchIters+1)*2)
	for i := range benchIters + 1 {
		opsN = append(opsN, op)
		if i < benchIters {
			opsN = append(opsN, barrier)
		}
	}
	t1 := time.Now()
	if C.vkq4_exec_ops(g.ctx, unsafe.SliceData(ops1), C.size_t(len(ops1)), &verr) != 0 {
		return nil, 0, vkq4Err(&verr)
	}
	d1 := time.Since(t1)
	tN := time.Now()
	if C.vkq4_exec_ops(g.ctx, unsafe.SliceData(opsN), C.size_t(len(opsN)), &verr) != 0 {
		return nil, 0, vkq4Err(&verr)
	}
	dN := time.Since(tN)
	per := (dN - d1) / time.Duration(benchIters)
	if per <= 0 {
		per = dN / time.Duration(benchIters+1)
	}
	return res, per, nil
}

// Q4KVGQADecode runs byte-identical symmetric EOSKV1 Q4 KV GQA online-softmax decode attention.
// Group size is 16, scales are IEEE FP16 LE (m/7.0), nibbles are q+8 (low nibble = even elem).
func (g *GlimmerNVFP4) Q4KVGQADecode(
	kCodes, kScales, vCodes, vScales []byte,
	q []float32,
	nQ, nKV, headDim, maxSlots, ringStart, seqLen, batch int,
	scale float32,
) ([]float32, error) {
	out, _, err := g.q4KVGQARun(kCodes, kScales, vCodes, vScales, q, nQ, nKV, headDim, maxSlots, ringStart, seqLen, batch, scale, 1)
	return out, err
}

func (g *GlimmerNVFP4) q4KVGQARun(
	kCodes, kScales, vCodes, vScales []byte,
	q []float32,
	nQ, nKV, headDim, maxSlots, ringStart, seqLen, batch int,
	scale float32, benchIters int,
) ([]float32, time.Duration, error) {
	if nQ <= 0 || nKV <= 0 || nQ%nKV != 0 || headDim <= 0 || headDim%16 != 0 || headDim > 256 ||
		maxSlots <= 0 || seqLen <= 0 || seqLen > maxSlots || batch <= 0 {
		return nil, 0, fmt.Errorf("vulkan q4kv: invalid dims nQ=%d nKV=%d headDim=%d maxSlots=%d seqLen=%d batch=%d",
			nQ, nKV, headDim, maxSlots, seqLen, batch)
	}
	wantCodes := maxSlots * nKV * (headDim / 2)
	wantScales := maxSlots * nKV * (headDim / 16) * 2
	if len(kCodes) < wantCodes || len(vCodes) < wantCodes || len(kScales) < wantScales || len(vScales) < wantScales {
		return nil, 0, fmt.Errorf("vulkan q4kv: KV buffer too small")
	}
	if len(q) != batch*nQ*headDim {
		return nil, 0, fmt.Errorf("vulkan q4kv: q len %d, want %d", len(q), batch*nQ*headDim)
	}

	g.mu.Lock()
	defer g.mu.Unlock()
	if g.closed || g.ctx == nil {
		return nil, 0, fmt.Errorf("vulkan q4kv: context closed")
	}

	bkC, err := g.allocDeviceBytes(kCodes)
	if err != nil {
		return nil, 0, err
	}
	defer C.vkq4_free_buf(g.ctx, bkC)
	bkS, err := g.allocDeviceBytes(kScales)
	if err != nil {
		return nil, 0, err
	}
	defer C.vkq4_free_buf(g.ctx, bkS)
	bvC, err := g.allocDeviceBytes(vCodes)
	if err != nil {
		return nil, 0, err
	}
	defer C.vkq4_free_buf(g.ctx, bvC)
	bvS, err := g.allocDeviceBytes(vScales)
	if err != nil {
		return nil, 0, err
	}
	defer C.vkq4_free_buf(g.ctx, bvS)
	bQ, err := g.allocHostF32(len(q), q)
	if err != nil {
		return nil, 0, err
	}
	defer C.vkq4_free_buf(g.ctx, bQ)
	bOut, err := g.allocHostF32(len(q), nil)
	if err != nil {
		return nil, 0, err
	}
	defer C.vkq4_free_buf(g.ctx, bOut)

	var op C.vkq4_op
	op.pipe = C.VKQ4_PIPE_GLIMMER_NVFP4
	op.gx = C.uint32_t(nQ)
	op.gy = C.uint32_t(batch)
	op.gz = 1
	op.bufs[0] = bkC
	op.bufs[1] = bkS
	op.bufs[2] = bvC
	op.bufs[3] = bvS
	op.bufs[4] = bOut
	op.bufs[5] = bQ
	op.params[0] = 2
	op.params[1] = C.uint32_t(nQ)
	op.params[2] = C.uint32_t(nKV)
	op.params[3] = C.uint32_t(headDim)
	op.params[4] = C.uint32_t(maxSlots)
	op.params[5] = C.uint32_t(ringStart)
	op.params[6] = C.uint32_t(seqLen)
	op.params[7] = C.uint32_t(math.Float32bits(scale))
	op.params[8] = C.uint32_t(nQ * headDim)
	op.params[9] = 0 // shared KV cache unless caller passes per-batch stride

	var verr C.vkq4_error
	if C.vkq4_exec_ops(g.ctx, &op, 1, &verr) != 0 {
		return nil, 0, vkq4Err(&verr)
	}
	res, err := g.readHostF32(bOut, len(q))
	if err != nil {
		return nil, 0, err
	}
	if benchIters <= 1 {
		return res, 0, nil
	}

	var barrier C.vkq4_op
	barrier.pipe = -1
	ops1 := []C.vkq4_op{op}
	opsN := make([]C.vkq4_op, 0, (benchIters+1)*2)
	for i := range benchIters + 1 {
		opsN = append(opsN, op)
		if i < benchIters {
			opsN = append(opsN, barrier)
		}
	}
	t1 := time.Now()
	if C.vkq4_exec_ops(g.ctx, unsafe.SliceData(ops1), C.size_t(len(ops1)), &verr) != 0 {
		return nil, 0, vkq4Err(&verr)
	}
	d1 := time.Since(t1)
	tN := time.Now()
	if C.vkq4_exec_ops(g.ctx, unsafe.SliceData(opsN), C.size_t(len(opsN)), &verr) != 0 {
		return nil, 0, vkq4Err(&verr)
	}
	dN := time.Since(tN)
	per := (dN - d1) / time.Duration(benchIters)
	if per <= 0 {
		per = dN / time.Duration(benchIters+1)
	}
	return res, per, nil
}
