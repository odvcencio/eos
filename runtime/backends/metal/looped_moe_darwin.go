//go:build darwin && cgo

package metal

import (
	"bytes"
	_ "embed"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"strings"
	"sync"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

/*
#cgo CFLAGS: -x objective-c -fobjc-arc
#cgo LDFLAGS: -framework Metal -framework Foundation
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static void *loopedMMABufAlloc(void *dev, unsigned long n) {
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)dev;
        return (__bridge_retained void *)[device newBufferWithLength:n options:MTLResourceStorageModeShared];
    }
}

static void loopedMMABufRelease(void *obj) {
    if (obj) (void)(__bridge_transfer id)obj;
}

static void *loopedMMABufContents(void *buf) {
    return buf ? [(__bridge id<MTLBuffer>)buf contents] : NULL;
}

static int loopedQ4MMADispatch(
    void *queue, void *pipeCvt, void *pipeMMA,
    void *weightBuf, void *xF32Buf, void *xH16Buf, void *dstBuf, void *biasBuf,
    unsigned rows, unsigned cols, unsigned batch, unsigned accum, unsigned hasBias,
    double *gpuSecOut)
{
    @autoreleasepool {
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        if (!cb || !e) return 1;
        id<MTLComputePipelineState> pCvt = (__bridge id<MTLComputePipelineState>)pipeCvt;
        id<MTLComputePipelineState> pMMA = (__bridge id<MTLComputePipelineState>)pipeMMA;
        if (pMMA.threadExecutionWidth != 32) return 1;

        unsigned nElem = batch * cols;
        [e setComputePipelineState:pCvt];
        [e setBuffer:(__bridge id<MTLBuffer>)xF32Buf offset:0 atIndex:0];
        [e setBuffer:(__bridge id<MTLBuffer>)xH16Buf offset:0 atIndex:1];
        [e setBytes:&nElem length:4 atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake((nElem + 255u) / 256u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        struct { unsigned rows, cols, batch, accum, hasBias; } params = { rows, cols, batch, accum, hasBias };
        [e setComputePipelineState:pMMA];
        [e setBuffer:(__bridge id<MTLBuffer>)weightBuf offset:0 atIndex:0];
        [e setBuffer:(__bridge id<MTLBuffer>)xH16Buf offset:0 atIndex:1];
        [e setBuffer:(__bridge id<MTLBuffer>)dstBuf offset:0 atIndex:2];
        [e setBuffer:(__bridge id<MTLBuffer>)(biasBuf ? biasBuf : dstBuf) offset:0 atIndex:3];
        [e setBytes:&params length:sizeof(params) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((rows + 63u) / 64u, (batch + 7u) / 8u, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (gpuSecOut) *gpuSecOut = cb.GPUEndTime - cb.GPUStartTime;
        return cb.status != MTLCommandBufferStatusCompleted;
    }
}
*/
import "C"

//go:embed looped_moe.metal
var loopedMetalSource string

var (
	_ backend.LoopedMoEDeviceExecutor       = (*RecurrentMoEResident)(nil)
	_ backend.LoopedMoETrainAccelerator     = (*RecurrentMoEResident)(nil)
	_ backend.LoopedMoEBatchPrefillExecutor = (*RecurrentMoEResident)(nil)
	_ backend.LoopedMoEDraftExecutor        = (*RecurrentMoEResident)(nil)
)

type loopedMetalMMACache struct {
	mu      sync.Mutex
	rt      *deviceRuntime
	pCvt    *deviceKernel
	pMMA    *deviceKernel
	xH16    unsafe.Pointer
	xH16Cap int
	err     error
}

var loopedMetalMMA loopedMetalMMACache

func getLoopedMetalMMA() (*loopedMetalMMACache, error) {
	loopedMetalMMA.mu.Lock()
	defer loopedMetalMMA.mu.Unlock()
	if loopedMetalMMA.pMMA != nil {
		return &loopedMetalMMA, nil
	}
	if loopedMetalMMA.err != nil {
		return nil, loopedMetalMMA.err
	}
	rt, err := newDeviceRuntime()
	if err != nil {
		loopedMetalMMA.err = err
		return nil, err
	}
	mmaSrc := loopedMetalSource
	if idx := strings.Index(mmaSrc, "// Convert FP32 activations"); idx >= 0 {
		mmaSrc = "#include <metal_stdlib>\nusing namespace metal;\n" + mmaSrc[idx:]
	}
	pCvt, err := rt.compileKernel(backend.CompiledKernel{Source: mmaSrc, Entry: "eos_mtl_looped_f32_to_f16"}, 0)
	if err != nil {
		rt.close()
		loopedMetalMMA.err = err
		return nil, err
	}
	pMMA, err := rt.compileKernel(backend.CompiledKernel{Source: mmaSrc, Entry: "eos_mtl_looped_q4_gemm_mma"}, 0)
	if err != nil {
		pCvt.close()
		rt.close()
		loopedMetalMMA.err = err
		return nil, err
	}
	loopedMetalMMA.rt = rt
	loopedMetalMMA.pCvt = pCvt
	loopedMetalMMA.pMMA = pMMA
	return &loopedMetalMMA, nil
}

func mtlLoopBufContents(buf unsafe.Pointer) unsafe.Pointer {
	return C.loopedMMABufContents(buf)
}

func (c *loopedMetalMMACache) run(weightBuf, xF32Buf, dstBuf, biasBuf unsafe.Pointer, rows, cols, batch, accum int) (float64, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	need := batch * cols * 2
	if need > c.xH16Cap {
		nCap := 4 << 20
		if c.xH16Cap*2 > nCap {
			nCap = c.xH16Cap * 2
		}
		for nCap < need {
			nCap *= 2
		}
		buf := C.loopedMMABufAlloc(c.rt.ptr.device, C.ulong(nCap))
		if buf == nil {
			return 0, fmt.Errorf("Metal: allocate looped MMA FP16 scratch (%d bytes)", nCap)
		}
		if c.xH16 != nil {
			C.loopedMMABufRelease(c.xH16)
		}
		c.xH16 = buf
		c.xH16Cap = nCap
	}
	hasBias := C.uint(0)
	if biasBuf != nil {
		hasBias = 1
	}
	var gpuSec C.double
	rc := C.loopedQ4MMADispatch(
		c.rt.ptr.queue, c.pCvt.ptr.pipeline, c.pMMA.ptr.pipeline,
		weightBuf, xF32Buf, c.xH16, dstBuf, biasBuf,
		C.uint(rows), C.uint(cols), C.uint(batch), C.uint(accum), hasBias,
		&gpuSec,
	)
	if rc != 0 {
		return 0, fmt.Errorf("Metal: eos_mtl_looped_q4_gemm_mma dispatch failed")
	}
	return float64(gpuSec), nil
}

const (
	loopedMaxPositionsMetal     = 4096
	loopedSnapshotVersionMetal  = 1
	loopedSnapshotMaxBytesMetal = 64 << 20
	loopedBlockAttnResMaxStates = 256
)

const loopedSnapshotMagicMetal = "MLM1"

type mtlLoopedRMSParams struct {
	n   uint32
	eps float32
}
type mtlLoopedBlockAttnResParams struct {
	numStates, numQueries, hidden uint32
	eps                           float32
}
type mtlLoopedMatvecParams struct{ rows, cols, accum, hasBias uint32 }
type mtlLoopedLoRAApplyParams struct {
	inDim, outDim, rank uint32
	scale               float32
	isBF16              uint32
}
type mtlLoopedMsgGateParams struct{ hidden, gateCols, forgetQ4, gainQ4, hasForget, hasGain uint32 }
type mtlLoopedConcatRMSParams struct {
	hidden uint32
	eps    float32
}
type mtlLoopedL2ClipParams struct {
	numHeads, headDim uint32
	clip, globalScale float32
	hasPerElem        uint32
}
type mtlLoopedStaticSConvParams struct{ channels, kernel uint32 }
type mtlLoopedDynSConvParams  struct{ channels, kvHeads, kernel, hasDyn uint32 }
type mtlLoopedVRMSParams      struct {
	kvHeads, headDim uint32
	eps              float32
}
type mtlLoopedKVStoreParams   struct{ kvDim, maxLen, ring, entryPos uint32 }
type mtlLoopedKVStoreQ4Params struct{ kvDim, kvHeads, headDim, maxLen, ring, entryPos uint32 }
type mtlLoopedAttnParams      struct {
	heads, kvHeads, headDim, dRel, relExtent uint32
	pos, maxLen, sliding, windowEff, kvFormat uint32
	attnScale                                 float32
	hasRel, hasSinks, hasGate                 uint32
}
type mtlLoopedBiasedTopKParams struct {
	numExperts, topK, isSoftmax uint32
	routeScale                  float32
	hasBias                     uint32
}
type mtlLoopedVecParams        struct{ n uint32 }
type mtlLoopedVecScaleAddParams struct {
	n     uint32
	alpha float32
}
type mtlLoopedSoftcapParams struct {
	n   uint32
	cap float32
}
type mtlLoopedArgmaxParams    struct{ n uint32 }
type mtlLoopedLoRABatchParams struct {
	batch, inDim, outDim, rank uint32
	scale                      float32
}
type mtlLoopedAdamWParams struct {
	n uint32
	lr, beta1, beta2, eps, weightDecay, bc1, bc2 float32
}

func loopedValidateQ4ProjectionMetal(p backend.Q4Projection) error {
	if p.Rows <= 0 || p.Cols <= 0 {
		return fmt.Errorf("invalid Q4 projection shape %dx%d", p.Rows, p.Cols)
	}
	if p.Cols%backend.RoutedQ4GroupSize != 0 {
		return fmt.Errorf("Q4 projection cols %d not multiple of %d", p.Cols, backend.RoutedQ4GroupSize)
	}
	if want := p.Rows * p.Cols / 2; len(p.Codes) != want {
		return fmt.Errorf("Q4 projection codes %d bytes, want %d", len(p.Codes), want)
	}
	if want := p.Rows * p.Cols / backend.RoutedQ4GroupSize; len(p.Scales) != want {
		return fmt.Errorf("Q4 projection scales %d, want %d", len(p.Scales), want)
	}
	return nil
}

func loopedQ4ProjBytesMetal(rows, cols int) int {
	if rows <= 0 || cols <= 0 {
		return 0
	}
	return rows*(cols/2) + 4*rows*(cols/backend.RoutedQ4GroupSize)
}

func mtlLoopedKVMaxLen(sliding bool, slidingWindow, relExtent, maxPositions int) int {
	if maxPositions <= 0 {
		maxPositions = loopedMaxPositionsMetal
	}
	if !sliding {
		return min(maxPositions, loopedMaxPositionsMetal)
	}
	if slidingWindow > 0 {
		return slidingWindow
	}
	if relExtent > 0 {
		return relExtent
	}
	return min(maxPositions, loopedMaxPositionsMetal)
}

func mtlLoopedTotalLogical(numLayers, loopStart, loopEnd, passes int) int {
	core := loopEnd - loopStart
	if passes <= 1 || core <= 0 {
		return numLayers
	}
	return numLayers + (passes-1)*core
}

func mtlLoopedLogicalSlot(layer, pass, loopStart, loopEnd, passes int) int {
	core := loopEnd - loopStart
	if core <= 0 || passes <= 1 {
		return layer
	}
	if layer < loopStart {
		return layer
	}
	if layer < loopEnd {
		if pass < 0 {
			pass = 0
		}
		return layer + pass*core
	}
	return layer + (passes-1)*core
}

func mtlLoopedPhysicalLayer(slot, loopStart, loopEnd, passes, numLayers int) int {
	core := loopEnd - loopStart
	phys := slot
	if core > 0 && passes > 1 {
		if slot < loopStart {
			phys = slot
		} else if slot < loopStart+passes*core {
			phys = loopStart + (slot-loopStart)%core
		} else {
			phys = slot - (passes-1)*core
		}
	}
	if phys < 0 {
		phys = 0
	}
	if numLayers > 0 && phys >= numLayers {
		phys = numLayers - 1
	}
	return phys
}

func mtlLoopedIsBoundary(layer, blockSize, numLayers int) bool {
	if blockSize <= 0 || layer < 0 {
		return false
	}
	if numLayers > 0 && layer >= numLayers {
		return false
	}
	return layer%blockSize == 0
}

func mtlLoopedPositionLogScale(pos, floor int, alpha float32) float32 {
	if floor <= 0 {
		return 1
	}
	ratio := float64(pos+1) / float64(floor)
	if ratio < 1 {
		ratio = 1
	}
	return float32(1 + float64(alpha)*math.Log(ratio))
}

func mtlLoopedConvFloats(kvDim, histS, hidden, histC int) int {
	if histS < 0 {
		histS = 0
	}
	if histC < 0 {
		histC = 0
	}
	return 2*kvDim*histS + 2*hidden*histC
}

func loopedHostArgmaxMetal(logits []float32) int32 {
	best := int32(0)
	for i := range logits {
		if logits[i] > logits[best] {
			best = int32(i)
		}
	}
	return best
}

// Holds one uploaded looped projection.
type mtlLoopedProj struct {
	buf        *mtlBuf
	rows, cols int
	isQ4       bool
	valid      bool
}

// Holds gated controller projections.
type mtlLoopedGate struct {
	down, forget, gain mtlLoopedProj
	rank               int
}

// Holds device weights for one physical layer.
type mtlLoopedLayer struct {
	heads, kvHeads, headDim             int
	dRel, relExtent                     int
	sconvKernel, convKernel             int
	slidingWindow                       int
	sliding                             bool
	qkClip, relClip                     float32
	logFloor                            int
	logFloorAlpha                       float32
	wq, wk, wv, wr, gateAttn, wo        mtlLoopedProj
	router, sink                        mtlLoopedProj
	kWeightProj, vWeightProj            mtlLoopedProj
	attnNorm, qNorm, kNorm, vNorm       *mtlBuf
	ksconv, vsconv                      *mtlBuf
	kStaticW, vStaticW                  *mtlBuf
	qL2Scale, relL2Scale                *mtlBuf
	relProj                             *mtlBuf
	attnSconv, mlpSconv                 *mtlBuf
	mlpNorm, mlpQuery                   *mtlBuf
	routerBiasHost                      []float32
	routerBiasEff                       *mtlBuf
	attnQueries                         *mtlBuf
	attnQueryCount                      int
	ctrl                                [4]mtlLoopedGate
}

// Holds recurrent state for one logical slot.
type mtlLoopedSlot struct {
	kConv, vConv                       *mtlBuf
	postAttnConv, postMLPConv          *mtlBuf
	kCache, vCache                     *mtlBuf
	kScales, vScales                   *mtlBuf
	posCache                           *mtlBuf
	maxLen, kvDim                      int
	kvHeads, headDim                   int
	histS, histC                       int
	visit                              int
	cacheWords                         int
	scaleWords                         int
	ringPos                            []int32
}

// Holds looped workspace and handles.
type mtlLoopedDeviceState struct {
	model *RecurrentMoEResident

	cfg          backend.LoopedModelDeviceConfig
	hidden       int
	numLayers    int
	loopStart    int
	loopEnd      int
	passes       int
	gateRank     int
	blockSize    int
	numExperts   int
	topK         int
	vocabRows    int
	totalLogical int
	eps          float32
	routeScale   float32
	finalSoftcap float32
	isSoftmax    bool
	kvFormat     int

	layers       []mtlLoopedLayer
	layerLoaded  []bool
	layersLoaded int
	slots        []mtlLoopedSlot

	embedNorm, finalNorm *mtlBuf
	outputQuery          *mtlBuf
	hasOutputQuery       bool
	msgQueries           *mtlBuf
	msgPresent           []bool
	hasMsg               []bool

	blocks       *mtlBuf
	blockCount   int
	preLoopH     *mtlBuf
	prevHidden   *mtlBuf
	pendingBlock *mtlBuf
	embedBuf     *mtlBuf
	hCur, hNext  *mtlBuf
	idsDev       *mtlBuf
	coefDev      *mtlBuf
	argmaxOut    *mtlBuf
	logits       *mtlBuf
	msgsAll      *mtlBuf

	hAttn, rawBuf, tmpBuf     *mtlBuf
	qIn, kIn, vIn             *mtlBuf
	qBuf, gateBuf, relBuf     *mtlBuf
	attnOut, sinksBuf         *mtlBuf
	kProj, vProj              *mtlBuf
	kBuf, vBuf                *mtlBuf
	attnProj, postAttn        *mtlBuf
	residual, postMLP         *mtlBuf
	hMLP, mlpNormed           *mtlBuf
	finalBuf, normBuf         *mtlBuf
	routerBuf, combined       *mtlBuf
	gateInput, dynBuf         *mtlBuf
	zeroBuf                   *mtlBuf
	scratchReady              bool

	maxQDim, maxKVDim   int
	maxHeads, maxRelDim int
	maxDyn, maxGateCols int

	active   *mtlLoopedLoRAHandle
	handles  []*mtlLoopedLoRAHandle
	priors   []*mtlLoopedLoRAHandle
	kvBytes  int
	pos      int
}

func (ld *mtlLoopedDeviceState) allocFloats(n int) (*mtlBuf, error) {
	return ld.model.allocSharedLocked(4*max(n, 1), nil)
}

func (ld *mtlLoopedDeviceState) allocBytes(n int) (*mtlBuf, error) {
	return ld.model.allocSharedLocked(max(n, 16), nil)
}

func mtlBufByteSlice(b *mtlBuf, n int) []byte {
	if b == nil || n <= 0 {
		return nil
	}
	s := b.f32Slice((n + 3) / 4)
	return unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), n)
}

func (ld *mtlLoopedDeviceState) uploadF32At(dst *mtlBuf, off int, src []float32) error {
	if len(src) == 0 || dst == nil {
		return nil
	}
	copy(dst.f32Slice(off+len(src))[off:], src)
	return nil
}

func (ld *mtlLoopedDeviceState) uploadVec(what string, vals []float32, want int) (*mtlBuf, error) {
	if want > 0 && len(vals) != want && len(vals) != 0 {
		return nil, fmt.Errorf("looped %s has %d values, want %d", what, len(vals), want)
	}
	n := want
	if n <= 0 {
		n = len(vals)
	}
	if n <= 0 {
		return nil, nil
	}
	b, err := ld.allocFloats(n)
	if err != nil {
		return nil, err
	}
	if len(vals) > 0 {
		copy(b.f32Slice(len(vals)), vals)
	}
	return b, nil
}

func (ld *mtlLoopedDeviceState) uploadRMSVec(what string, vals []float32, want int) (*mtlBuf, error) {
	if len(vals) == 0 {
		b, err := ld.allocFloats(want)
		if err != nil {
			return nil, err
		}
		s := b.f32Slice(want)
		for i := range s {
			s[i] = 1
		}
		return b, nil
	}
	return ld.uploadVec(what, vals, want)
}

func (ld *mtlLoopedDeviceState) loadProj(q4 backend.Q4Projection, f32 []float32, rows, cols int, what string) (mtlLoopedProj, error) {
	out := mtlLoopedProj{rows: rows, cols: cols}
	if len(f32) > 0 {
		if rows <= 0 || cols <= 0 || len(f32) != rows*cols {
			return out, fmt.Errorf("looped %s F32 has %d values, want %dx%d", what, len(f32), rows, cols)
		}
		b, err := ld.allocFloats(len(f32))
		if err != nil {
			return out, err
		}
		copy(b.f32Slice(len(f32)), f32)
		out.buf, out.valid = b, true
		return out, nil
	}
	if len(q4.Codes) > 0 {
		if rows > 0 && q4.Rows != rows {
			return out, fmt.Errorf("looped %s Q4 rows %d, want %d", what, q4.Rows, rows)
		}
		if cols > 0 && q4.Cols != cols {
			return out, fmt.Errorf("looped %s Q4 cols %d, want %d", what, q4.Cols, cols)
		}
		if err := loopedValidateQ4ProjectionMetal(q4); err != nil {
			return out, fmt.Errorf("looped %s: %w", what, err)
		}
		out.rows, out.cols = q4.Rows, q4.Cols
		raw := make([]byte, len(q4.Codes)+4*len(q4.Scales))
		copy(raw, q4.Codes)
		sDst := raw[len(q4.Codes):]
		for i, s := range q4.Scales {
			binary.LittleEndian.PutUint32(sDst[4*i:], math.Float32bits(s))
		}
		b, err := ld.model.allocSharedLocked(len(raw), unsafe.Pointer(&raw[0]))
		if err != nil {
			return out, err
		}
		out.buf, out.isQ4, out.valid = b, true, true
		return out, nil
	}
	return out, nil
}

func (ld *mtlLoopedDeviceState) loadGate(c backend.LoopedGateControllerWeights, what string) (mtlLoopedGate, error) {
	var g mtlLoopedGate
	rank := c.GateRank
	if rank <= 0 {
		rank = ld.gateRank
	}
	downRows := rank
	if downRows <= 0 && len(c.DownF32) > 0 && ld.hidden > 0 {
		downRows = len(c.DownF32) / (2 * ld.hidden)
	}
	var err error
	if g.down, err = ld.loadProj(c.Down, c.DownF32, downRows, 2*ld.hidden, what+".down"); err != nil {
		return g, err
	}
	forgetCols := rank
	if forgetCols <= 0 && len(c.ForgetF32) > 0 && ld.hidden > 0 {
		forgetCols = len(c.ForgetF32) / ld.hidden
	}
	if g.forget, err = ld.loadProj(c.Forget, c.ForgetF32, ld.hidden, forgetCols, what+".forget"); err != nil {
		return g, err
	}
	gainCols := rank
	if gainCols <= 0 && len(c.GainF32) > 0 && ld.hidden > 0 {
		gainCols = len(c.GainF32) / ld.hidden
	}
	if g.gain, err = ld.loadProj(c.Gain, c.GainF32, ld.hidden, gainCols, what+".gain"); err != nil {
		return g, err
	}
	g.rank = rank
	if g.rank <= 0 && g.down.valid {
		g.rank = g.down.rows
	}
	if g.rank <= 0 && g.forget.valid {
		g.rank = g.forget.cols
	}
	return g, nil
}

func (ld *mtlLoopedDeviceState) rollbackLocked(start int) {
	m := ld.model
	if m == nil || start < 0 || start > len(m.buffers) {
		return
	}
	doomed := append([]*mtlBuf(nil), m.buffers[start:]...)
	for _, b := range doomed {
		m.freeBufLocked(b)
	}
}
func (ld *mtlLoopedDeviceState) slotKVBytes(s *mtlLoopedSlot) int {
	var n int
	if ld.kvFormat == 1 {
		n += 2 * ((s.maxLen*s.kvDim/2 + 3) &^ 3)
		n += 2 * (s.maxLen * s.kvHeads * 4)
	} else {
		n += 2 * (s.maxLen * s.kvDim * 4)
	}
	n += s.maxLen * 4
	return n
}

func (ld *mtlLoopedDeviceState) zeroSlotKV(s *mtlLoopedSlot) {
	clearF := func(b *mtlBuf, n int) { if b != nil && n > 0 { clear(b.f32Slice(n)) } }
	if ld.kvFormat == 1 {
		if s.kCache != nil { clear(mtlBufByteSlice(s.kCache, s.cacheWords*4)) }
		if s.vCache != nil { clear(mtlBufByteSlice(s.vCache, s.cacheWords*4)) }
		clearF(s.kScales, s.scaleWords)
		clearF(s.vScales, s.scaleWords)
	} else {
		w := s.maxLen * s.kvDim
		clearF(s.kCache, w)
		clearF(s.vCache, w)
	}
	if s.posCache != nil && s.maxLen > 0 {
		sl := s.posCache.i32Slice(s.maxLen)
		for i := range sl {
			sl[i] = -1
		}
	}
}

func (ld *mtlLoopedDeviceState) zeroSlotConv(s *mtlLoopedSlot) {
	clearF := func(b *mtlBuf, n int) { if b != nil && n > 0 { clear(b.f32Slice(n)) } }
	clearF(s.kConv, s.kvDim*s.histS)
	clearF(s.vConv, s.kvDim*s.histS)
	clearF(s.postAttnConv, ld.hidden*s.histC)
	clearF(s.postMLPConv, ld.hidden*s.histC)
}

// InitLoopedDevice initializes looped device state.
func (m *RecurrentMoEResident) InitLoopedDevice(cfg backend.LoopedModelDeviceConfig) error {
	if m == nil {
		return fmt.Errorf("Metal RecurrentMoE resident is unavailable")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed || m.ctx == nil {
		return fmt.Errorf("Metal RecurrentMoE resident workspace is closed")
	}
	if m.looped != nil {
		return fmt.Errorf("looped Metal device is already initialized")
	}
	hidden := cfg.Hidden
	if hidden <= 0 || (m.hidden > 0 && hidden != m.hidden) {
		return fmt.Errorf("looped hidden %d does not match resident hidden %d", hidden, m.hidden)
	}
	if m.hidden == 0 {
		m.hidden = hidden
	}
	numLayers := cfg.NumLayers
	if numLayers <= 0 {
		return fmt.Errorf("looped num layers %d is invalid", numLayers)
	}
	if m.numLayers > 0 && numLayers != m.numLayers {
		return fmt.Errorf("looped layers %d do not match resident layers %d", numLayers, m.numLayers)
	}
	topK := cfg.TopK
	if m.topK > 0 && topK != m.topK {
		return fmt.Errorf("looped top-k %d does not match resident top-k %d", topK, m.topK)
	}
	if topK <= 0 {
		return fmt.Errorf("looped top-k %d is invalid", topK)
	}
	numExperts := cfg.NumExperts
	if m.numExperts > 0 {
		if numExperts > 0 && numExperts != m.numExperts {
			return fmt.Errorf("looped experts %d do not match resident experts %d", numExperts, m.numExperts)
		}
		numExperts = m.numExperts
	}
	if numExperts <= 0 || numExperts > 4096 {
		return fmt.Errorf("looped num experts %d is invalid", numExperts)
	}
	loopStart := cfg.LoopStart
	if loopStart < 0 {
		loopStart = 0
	}
	if loopStart > numLayers {
		loopStart = numLayers
	}
	loopEnd := cfg.LoopEnd
	if loopEnd < loopStart {
		loopEnd = loopStart
	}
	if loopEnd > numLayers {
		loopEnd = numLayers
	}
	passes := cfg.LoopPasses
	if passes <= 0 {
		passes = 1
	}
	blockSize := cfg.AttnResBlockSize
	if blockSize <= 0 {
		blockSize = numLayers
	}
	routeScale := cfg.RouteScale
	if routeScale == 0 {
		routeScale = 1
	}
	var isSoftmax bool
	switch strings.ToLower(strings.TrimSpace(cfg.ScoringFunc)) {
	case "", "sigmoid":
	case "softmax":
		isSoftmax = true
	default:
		return fmt.Errorf("unsupported looped scoring function %q", cfg.ScoringFunc)
	}
	kvFormat := 0
	switch strings.ToLower(strings.TrimSpace(cfg.KVFormat)) {
	case "", "fp32":
	case "q4":
		kvFormat = 1
	default:
		return fmt.Errorf("unsupported looped KV format %q", cfg.KVFormat)
	}
	totalLogical := mtlLoopedTotalLogical(numLayers, loopStart, loopEnd, passes)
	if totalLogical+4 > loopedBlockAttnResMaxStates {
		return fmt.Errorf("looped total logical layers %d exceeds Metal block-attention-residual capacity %d", totalLogical, loopedBlockAttnResMaxStates)
	}
	if err := m.compileLoopedPipelinesLocked(); err != nil {
		return err
	}
	ld := &mtlLoopedDeviceState{
		model: m, cfg: cfg, hidden: hidden, numLayers: numLayers,
		loopStart: loopStart, loopEnd: loopEnd, passes: passes,
		gateRank: cfg.GateRank, blockSize: blockSize,
		numExperts: numExperts, topK: topK, vocabRows: cfg.VocabRows,
		totalLogical: totalLogical, eps: cfg.RMSNormEps,
		routeScale: routeScale, finalSoftcap: cfg.FinalSoftcap,
		isSoftmax: isSoftmax, kvFormat: kvFormat,
		layers: make([]mtlLoopedLayer, numLayers), layerLoaded: make([]bool, numLayers),
		slots: make([]mtlLoopedSlot, totalLogical),
	}
	core := loopEnd - loopStart
	if core > 0 {
		ld.hasMsg = make([]bool, core)
		ld.msgPresent = make([]bool, core*4)
	}
	mark := len(m.buffers)
	fail := func(err error) error {
		ld.rollbackLocked(mark)
		return err
	}
	var err error
	if ld.embedNorm, err = ld.uploadRMSVec("embed norm", cfg.EmbedNorm, hidden); err != nil {
		return fail(err)
	}
	if ld.finalNorm, err = ld.uploadRMSVec("final norm", cfg.FinalNorm, hidden); err != nil {
		return fail(err)
	}
	if len(cfg.OutputQuery) > 0 {
		if ld.outputQuery, err = ld.uploadVec("output query", cfg.OutputQuery, hidden); err != nil {
			return fail(err)
		}
		ld.hasOutputQuery = true
	}
	if len(cfg.MsgQueries) > 0 {
		if core <= 0 {
			return fail(fmt.Errorf("looped message queries present without a loop core"))
		}
		if len(cfg.MsgQueries) > core {
			return fail(fmt.Errorf("looped message queries %d exceed loop core %d", len(cfg.MsgQueries), core))
		}
		if ld.msgQueries, err = ld.allocFloats(core * 4 * hidden); err != nil {
			return fail(err)
		}
		for idx, queries := range cfg.MsgQueries {
			if len(queries) > 4 {
				return fail(fmt.Errorf("looped message queries for layer %d exceed four", idx))
			}
			ld.hasMsg[idx] = len(queries) > 0
			for qi, q := range queries {
				if len(q) != hidden {
					return fail(fmt.Errorf("looped message query %d/%d has %d values, want %d", idx, qi, len(q), hidden))
				}
				if err = ld.uploadF32At(ld.msgQueries, (idx*4+qi)*hidden, q); err != nil {
					return fail(err)
				}
				ld.msgPresent[idx*4+qi] = true
			}
		}
	}
	if ld.blocks, err = ld.allocFloats((totalLogical + 4) * hidden); err != nil {
		return fail(err)
	}
	if ld.preLoopH, err = ld.allocFloats(hidden); err != nil {
		return fail(err)
	}
	if ld.prevHidden, err = ld.allocFloats(hidden); err != nil {
		return fail(err)
	}
	if ld.pendingBlock, err = ld.allocFloats(hidden); err != nil {
		return fail(err)
	}
	if ld.embedBuf, err = ld.allocFloats(hidden); err != nil {
		return fail(err)
	}
	if ld.hCur, err = ld.allocFloats(hidden); err != nil {
		return fail(err)
	}
	if ld.hNext, err = ld.allocFloats(hidden); err != nil {
		return fail(err)
	}
	if ld.idsDev, err = ld.allocFloats(topK); err != nil {
		return fail(err)
	}
	if ld.coefDev, err = ld.allocFloats(topK); err != nil {
		return fail(err)
	}
	if ld.argmaxOut, err = ld.allocFloats(1); err != nil {
		return fail(err)
	}
	if passes > 1 && core > 0 {
		if ld.msgsAll, err = ld.allocFloats(core * 4 * hidden); err != nil {
			return fail(err)
		}
	}
	m.looped = ld
	return nil
}

// LoadLoopedDenseLayer loads one dense layer.
func (m *RecurrentMoEResident) LoadLoopedDenseLayer(w backend.LoopedLayerDenseWeightsQ4) error {
	if m == nil {
		return fmt.Errorf("Metal RecurrentMoE resident is unavailable")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	ld := m.looped
	if ld == nil {
		return fmt.Errorf("looped Metal device is not initialized")
	}
	if m.closed || m.ctx == nil {
		return fmt.Errorf("Metal RecurrentMoE resident workspace is closed")
	}
	if w.Layer < 0 || w.Layer >= ld.numLayers {
		return fmt.Errorf("looped layer %d is out of range", w.Layer)
	}
	if ld.layerLoaded[w.Layer] {
		return fmt.Errorf("looped layer %d is already loaded", w.Layer)
	}
	if w.Heads <= 0 || w.KVHeads <= 0 || w.HeadDim <= 0 || w.SConvKernel <= 0 || w.ConvKernel <= 0 {
		return fmt.Errorf("looped layer %d has invalid attention geometry", w.Layer)
	}
	if ld.kvFormat == 1 && w.HeadDim%2 != 0 {
		return fmt.Errorf("looped layer %d Q4 KV requires even head dim", w.Layer)
	}
	hidden := ld.hidden
	kvDim := w.KVHeads * w.HeadDim
	qDim := w.Heads * w.HeadDim
	mark := len(m.buffers)
	var layer mtlLoopedLayer
	layer.heads, layer.kvHeads, layer.headDim = w.Heads, w.KVHeads, w.HeadDim
	layer.dRel, layer.relExtent = w.DRel, w.RelExtent
	layer.sconvKernel, layer.convKernel = w.SConvKernel, w.ConvKernel
	layer.slidingWindow, layer.sliding = w.SlidingWindow, w.Sliding
	layer.qkClip, layer.relClip = w.QKClip, w.RelClip
	layer.logFloor, layer.logFloorAlpha = w.LogFloor, w.LogFloorAlpha
	fail := func(err error) error {
		ld.rollbackLocked(mark)
		for s := range ld.slots {
			if mtlLoopedPhysicalLayer(s, ld.loopStart, ld.loopEnd, ld.passes, ld.numLayers) == w.Layer {
				ld.slots[s] = mtlLoopedSlot{}
			}
		}
		ld.layers[w.Layer] = mtlLoopedLayer{}
		return err
	}
	var err error
	if layer.wq, err = ld.loadProj(w.WQ, nil, qDim, hidden, "wq"); err != nil {
		return fail(err)
	}
	if layer.wk, err = ld.loadProj(w.WK, nil, kvDim, hidden, "wk"); err != nil {
		return fail(err)
	}
	if layer.wv, err = ld.loadProj(w.WV, nil, kvDim, hidden, "wv"); err != nil {
		return fail(err)
	}
	relRows := w.Heads * w.DRel
	if relRows > 0 {
		if layer.wr, err = ld.loadProj(w.WR, w.WRF32, relRows, hidden, "wr"); err != nil {
			return fail(err)
		}
	}
	if layer.gateAttn, err = ld.loadProj(w.GateAttn, nil, qDim, hidden, "gate_attn"); err != nil {
		return fail(err)
	}
	if layer.wo, err = ld.loadProj(w.WO, nil, hidden, qDim, "wo"); err != nil {
		return fail(err)
	}
	if layer.router, err = ld.loadProj(backend.Q4Projection{}, w.RouterF32, ld.numExperts, hidden, "router"); err != nil {
		return fail(err)
	}
	if layer.sink, err = ld.loadProj(backend.Q4Projection{}, w.SinkProjF32, w.Heads, hidden, "sink"); err != nil {
		return fail(err)
	}
	if layer.kWeightProj, err = ld.loadProj(backend.Q4Projection{}, w.KWeightProjF32, w.KVHeads*w.SConvKernel, hidden, "k_weight_proj"); err != nil {
		return fail(err)
	}
	if layer.vWeightProj, err = ld.loadProj(backend.Q4Projection{}, w.VWeightProjF32, w.KVHeads*w.SConvKernel, hidden, "v_weight_proj"); err != nil {
		return fail(err)
	}
	if layer.attnNorm, err = ld.uploadRMSVec("attn norm", w.AttnNorm, hidden); err != nil {
		return fail(err)
	}
	if layer.qNorm, err = ld.uploadRMSVec("q input norm", w.QInputNorm, hidden); err != nil {
		return fail(err)
	}
	if layer.kNorm, err = ld.uploadRMSVec("k input norm", w.KInputNorm, hidden); err != nil {
		return fail(err)
	}
	if layer.vNorm, err = ld.uploadRMSVec("v input norm", w.VInputNorm, hidden); err != nil {
		return fail(err)
	}
	if layer.ksconv, err = ld.uploadVec("k sconv", w.KSConv, kvDim*w.SConvKernel); err != nil {
		return fail(err)
	}
	if layer.vsconv, err = ld.uploadVec("v sconv", w.VSConv, kvDim*w.SConvKernel); err != nil {
		return fail(err)
	}
	if layer.kStaticW, err = ld.uploadVec("k static w", w.KStaticW, w.SConvKernel*kvDim); err != nil {
		return fail(err)
	}
	if layer.vStaticW, err = ld.uploadVec("v static w", w.VStaticW, w.SConvKernel*kvDim); err != nil {
		return fail(err)
	}
	if layer.qL2Scale, err = ld.uploadVec("q l2 scale", w.QL2Scale, qDim); err != nil {
		return fail(err)
	}
	if layer.relL2Scale, err = ld.uploadVec("rel l2 scale", w.RelL2Scale, relRows); err != nil {
		return fail(err)
	}
	if layer.relProj, err = ld.uploadVec("rel proj", w.RelProj, w.DRel*w.RelExtent); err != nil {
		return fail(err)
	}
	if layer.attnSconv, err = ld.uploadVec("attn sconv", w.AttnSConv, hidden*w.ConvKernel); err != nil {
		return fail(err)
	}
	if layer.mlpNorm, err = ld.uploadRMSVec("mlp norm", w.MLPNorm, hidden); err != nil {
		return fail(err)
	}
	if layer.mlpSconv, err = ld.uploadVec("mlp sconv", w.MLPSConv, hidden*w.ConvKernel); err != nil {
		return fail(err)
	}
	if layer.mlpQuery, err = ld.uploadVec("mlp query", w.MLPQuery, hidden); err != nil {
		return fail(err)
	}
	if len(w.RouterBias) > 0 {
		if len(w.RouterBias) != ld.numExperts {
			return fail(fmt.Errorf("looped router bias has %d values, want %d", len(w.RouterBias), ld.numExperts))
		}
		layer.routerBiasHost = append([]float32(nil), w.RouterBias...)
		effBias := append([]float32(nil), w.RouterBias...)
		if ld.active != nil && !ld.active.released {
			for i := range ld.active.projs {
				p := &ld.active.projs[i]
				if p.target == backend.MoETargetRouterBias && p.hasBias && (p.layer == w.Layer || p.layer < 0) && len(p.biasHost) == len(effBias) {
					for j := range effBias {
						effBias[j] += p.biasHost[j]
					}
				}
			}
		}
		if layer.routerBiasEff, err = ld.uploadVec("router bias", effBias, ld.numExperts); err != nil {
			return fail(err)
		}
	}
	if len(w.AttnQueries) > 0 {
		layer.attnQueryCount = len(w.AttnQueries)
		if layer.attnQueries, err = ld.allocFloats(len(w.AttnQueries) * hidden); err != nil {
			return fail(err)
		}
		for qi, q := range w.AttnQueries {
			if len(q) != hidden {
				return fail(fmt.Errorf("looped attn query %d has %d values, want %d", qi, len(q), hidden))
			}
			if err = ld.uploadF32At(layer.attnQueries, qi*hidden, q); err != nil {
				return fail(err)
			}
		}
	}
	ctrls := [4]backend.LoopedGateControllerWeights{w.CtrlAttn, w.CtrlK, w.CtrlV, w.CtrlMLP}
	names := [4]string{"ctrl_attn", "ctrl_k", "ctrl_v", "ctrl_mlp"}
	for i := range ctrls {
		if layer.ctrl[i], err = ld.loadGate(ctrls[i], names[i]); err != nil {
			return fail(err)
		}
	}
	histS := w.SConvKernel - 1
	if histS < 0 {
		histS = 0
	}
	histC := w.ConvKernel - 1
	if histC < 0 {
		histC = 0
	}
	maxLen := ld.cfg.KVCapacity(mtlLoopedKVMaxLen(w.Sliding, w.SlidingWindow, w.RelExtent, loopedMaxPositionsMetal))
	var slotList []int
	for s := 0; s < ld.totalLogical; s++ {
		if mtlLoopedPhysicalLayer(s, ld.loopStart, ld.loopEnd, ld.passes, ld.numLayers) == w.Layer {
			slotList = append(slotList, s)
		}
	}
	for _, s := range slotList {
		slot := &ld.slots[s]
		slot.maxLen, slot.kvDim, slot.kvHeads, slot.headDim = maxLen, kvDim, w.KVHeads, w.HeadDim
		slot.histS, slot.histC = histS, histC
		slot.ringPos = make([]int32, maxLen)
		for i := range slot.ringPos {
			slot.ringPos[i] = -1
		}
		if slot.kConv, err = ld.allocFloats(kvDim * histS); err != nil {
			return fail(err)
		}
		if slot.vConv, err = ld.allocFloats(kvDim * histS); err != nil {
			return fail(err)
		}
		if slot.postAttnConv, err = ld.allocFloats(hidden * histC); err != nil {
			return fail(err)
		}
		if slot.postMLPConv, err = ld.allocFloats(hidden * histC); err != nil {
			return fail(err)
		}
		if ld.kvFormat == 1 {
			packed := (maxLen*kvDim/2 + 3) &^ 3
			slot.cacheWords = packed / 4
			slot.scaleWords = maxLen * w.KVHeads
			if slot.kCache, err = ld.allocBytes(packed); err != nil {
				return fail(err)
			}
			if slot.vCache, err = ld.allocBytes(packed); err != nil {
				return fail(err)
			}
			if slot.kScales, err = ld.allocFloats(slot.scaleWords); err != nil {
				return fail(err)
			}
			if slot.vScales, err = ld.allocFloats(slot.scaleWords); err != nil {
				return fail(err)
			}
		} else {
			if slot.kCache, err = ld.allocFloats(maxLen * kvDim); err != nil {
				return fail(err)
			}
			if slot.vCache, err = ld.allocFloats(maxLen * kvDim); err != nil {
				return fail(err)
			}
		}
		if slot.posCache, err = ld.allocFloats(maxLen); err != nil {
			return fail(err)
		}
		ld.zeroSlotConv(slot)
		ld.zeroSlotKV(slot)
		ld.kvBytes += ld.slotKVBytes(slot)
	}
	ld.layers[w.Layer] = layer
	ld.maxQDim = max(ld.maxQDim, qDim)
	ld.maxKVDim = max(ld.maxKVDim, kvDim)
	ld.maxHeads = max(ld.maxHeads, w.Heads)
	ld.maxRelDim = max(ld.maxRelDim, relRows)
	ld.maxDyn = max(ld.maxDyn, w.KVHeads*w.SConvKernel)
	for i := range layer.ctrl {
		ld.maxGateCols = max(ld.maxGateCols, 2*hidden, layer.ctrl[i].rank)
		if layer.ctrl[i].forget.valid {
			ld.maxGateCols = max(ld.maxGateCols, layer.ctrl[i].forget.cols)
		}
		if layer.ctrl[i].gain.valid {
			ld.maxGateCols = max(ld.maxGateCols, layer.ctrl[i].gain.cols)
		}
	}
	ld.layerLoaded[w.Layer] = true
	ld.layersLoaded++
	return nil
}

type mtlLoopedLoRAKey struct {
	layer  int
	target backend.MoENeedleTarget
}

type mtlLoopedLoRAProj struct {
	layer    int
	target   backend.MoENeedleTarget
	inDim    int
	outDim   int
	rank     int
	scale    float32
	isBF16   bool
	aBuf     *mtlBuf
	bBuf     *mtlBuf
	biasBuf  *mtlBuf
	biasHost []float32
	hasBias  bool
}

// Holds one resident looped adapter.
type mtlLoopedLoRAHandle struct {
	model    *RecurrentMoEResident
	id       string
	digest   string
	bytes    int
	released bool
	bufs     []*mtlBuf
	projs    []mtlLoopedLoRAProj
	byKey    map[mtlLoopedLoRAKey]*mtlLoopedLoRAProj
}

// Returns adapter identifier.
func (h *mtlLoopedLoRAHandle) AdapterID() string { return h.id }

// Returns adapter digest.
func (h *mtlLoopedLoRAHandle) Digest() string { return h.digest }

// Returns resident adapter bytes.
func (h *mtlLoopedLoRAHandle) DeviceBytes() int { return h.bytes }

func (h *mtlLoopedLoRAHandle) freeAllocsLocked() error {
	if h == nil {
		return nil
	}
	for _, b := range h.bufs {
		h.model.freeBufLocked(b)
	}
	h.bufs = nil
	h.bytes = 0
	return nil
}

// Releases resident adapter allocations.
func (h *mtlLoopedLoRAHandle) Release() error {
	if h == nil || h.model == nil {
		return nil
	}
	h.model.mu.Lock()
	defer h.model.mu.Unlock()
	if h.released {
		return nil
	}
	h.released = true
	ld := h.model.looped
	if ld != nil {
		if ld.active == h {
			ld.active = nil
			_ = ld.refreshRouterBiasLocked()
		}
		for i, other := range ld.handles {
			if other == h {
				ld.handles = append(ld.handles[:i], ld.handles[i+1:]...)
				break
			}
		}
	}
	return h.freeAllocsLocked()
}

func (ld *mtlLoopedDeviceState) refreshRouterBiasLocked() error {
	for li := range ld.layers {
		layer := &ld.layers[li]
		if layer.routerBiasEff == nil || len(layer.routerBiasHost) == 0 {
			continue
		}
		eff := append([]float32(nil), layer.routerBiasHost...)
		if ld.active != nil && !ld.active.released {
			for i := range ld.active.projs {
				p := &ld.active.projs[i]
				if p.target != backend.MoETargetRouterBias || !p.hasBias {
					continue
				}
				if p.layer != li && p.layer >= 0 {
					continue
				}
				if len(p.biasHost) != len(eff) {
					continue
				}
				for j := range eff {
					eff[j] += p.biasHost[j]
				}
			}
		}
		copy(layer.routerBiasEff.f32Slice(len(eff)), eff)
	}
	return nil
}

func (ld *mtlLoopedDeviceState) findLoRA(layer int, target backend.MoENeedleTarget) *mtlLoopedLoRAProj {
	h := ld.active
	if h == nil || h.released {
		return nil
	}
	if p, ok := h.byKey[mtlLoopedLoRAKey{layer: layer, target: target}]; ok {
		return p
	}
	for i := range h.projs {
		p := &h.projs[i]
		if p.target == target && (p.layer < 0 || target == backend.MoETargetVocabHead) {
			return p
		}
	}
	return nil
}

// LoadLoopedLoRA uploads a needle adapter.
func (m *RecurrentMoEResident) LoadLoopedLoRA(weights backend.MoELoRAWeights) (backend.MoELoRAHandle, error) {
	if m == nil {
		return nil, fmt.Errorf("Metal RecurrentMoE resident is unavailable")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	ld := m.looped
	if ld == nil {
		return nil, fmt.Errorf("looped Metal device is not initialized")
	}
	if m.closed || m.ctx == nil {
		return nil, fmt.Errorf("Metal RecurrentMoE resident workspace is closed")
	}
	h := &mtlLoopedLoRAHandle{model: m, id: weights.AdapterID, digest: weights.Digest, byKey: map[mtlLoopedLoRAKey]*mtlLoopedLoRAProj{}}
	allocF := func(n int) (*mtlBuf, error) {
		if n <= 0 {
			return nil, nil
		}
		b, err := ld.allocFloats(n)
		if err != nil {
			return nil, err
		}
		h.bufs = append(h.bufs, b)
		h.bytes += 4 * n
		return b, nil
	}
	allocB := func(n int) (*mtlBuf, error) {
		if n <= 0 {
			return nil, nil
		}
		b, err := ld.allocBytes(n)
		if err != nil {
			return nil, err
		}
		h.bufs = append(h.bufs, b)
		h.bytes += n
		return b, nil
	}
	fail := func(err error) (backend.MoELoRAHandle, error) {
		_ = h.freeAllocsLocked()
		return nil, err
	}
	for _, src := range weights.Projections {
		if !backend.ValidMoENeedleTarget(src.Target) {
			return fail(fmt.Errorf("unsupported looped LoRA target %q", src.Target))
		}
		key := mtlLoopedLoRAKey{layer: src.Layer, target: src.Target}
		if _, dup := h.byKey[key]; dup {
			return fail(fmt.Errorf("duplicate looped LoRA projection %s at layer %d", src.Target, src.Layer))
		}
		p := mtlLoopedLoRAProj{layer: src.Layer, target: src.Target, inDim: src.InDim, outDim: src.OutDim, rank: src.Rank, scale: src.Scale}
		isBiasOnly := src.Target == backend.MoETargetRouterBias && len(src.BiasDelta) > 0
		if !isBiasOnly {
			if src.InDim <= 0 || src.OutDim <= 0 || src.Rank <= 0 || src.Rank > 4096 {
				return fail(fmt.Errorf("looped LoRA %s has invalid dims rank=%d in=%d out=%d", src.Target, src.Rank, src.InDim, src.OutDim))
			}
			switch strings.ToLower(strings.TrimSpace(src.DType)) {
			case "bf16", "q4", "":
				if len(src.ABF16) == 0 && len(src.AF32) > 0 {
					p.isBF16 = false
				} else {
					p.isBF16 = true
				}
				if p.isBF16 {
					if len(src.ABF16) != src.Rank*src.InDim || len(src.BBF16) != src.OutDim*src.Rank {
						return fail(fmt.Errorf("looped LoRA %s BF16 payload has invalid size", src.Target))
					}
					var err error
					if p.aBuf, err = allocB(len(src.ABF16) * 2); err != nil {
						return fail(err)
					}
					copy(mtlBufByteSlice(p.aBuf, len(src.ABF16)*2), unsafe.Slice((*byte)(unsafe.Pointer(&src.ABF16[0])), len(src.ABF16)*2))
					if p.bBuf, err = allocB(len(src.BBF16) * 2); err != nil {
						return fail(err)
					}
					copy(mtlBufByteSlice(p.bBuf, len(src.BBF16)*2), unsafe.Slice((*byte)(unsafe.Pointer(&src.BBF16[0])), len(src.BBF16)*2))
				} else {
					if len(src.AF32) != src.Rank*src.InDim || len(src.BF32) != src.OutDim*src.Rank {
						return fail(fmt.Errorf("looped LoRA %s F32 payload has invalid size", src.Target))
					}
					var err error
					if p.aBuf, err = allocF(len(src.AF32)); err != nil {
						return fail(err)
					}
					copy(p.aBuf.f32Slice(len(src.AF32)), src.AF32)
					if p.bBuf, err = allocF(len(src.BF32)); err != nil {
						return fail(err)
					}
					copy(p.bBuf.f32Slice(len(src.BF32)), src.BF32)
				}
			case "f32":
				if len(src.AF32) != src.Rank*src.InDim || len(src.BF32) != src.OutDim*src.Rank {
					return fail(fmt.Errorf("looped LoRA %s F32 payload has invalid size", src.Target))
				}
				var err error
				if p.aBuf, err = allocF(len(src.AF32)); err != nil {
					return fail(err)
				}
				copy(p.aBuf.f32Slice(len(src.AF32)), src.AF32)
				if p.bBuf, err = allocF(len(src.BF32)); err != nil {
					return fail(err)
				}
				copy(p.bBuf.f32Slice(len(src.BF32)), src.BF32)
			default:
				return fail(fmt.Errorf("unsupported looped LoRA dtype %q for %s", src.DType, src.Target))
			}
		}
		if len(src.BiasDelta) > 0 {
			p.biasHost = append([]float32(nil), src.BiasDelta...)
			p.hasBias = true
			var err error
			if p.biasBuf, err = allocF(len(src.BiasDelta)); err != nil {
				return fail(err)
			}
			copy(p.biasBuf.f32Slice(len(src.BiasDelta)), src.BiasDelta)
		}
		h.projs = append(h.projs, p)
		h.byKey[key] = &h.projs[len(h.projs)-1]
	}
	ld.handles = append(ld.handles, h)
	return h, nil
}

// SetActiveLoopedLoRA activates a loaded adapter.
func (m *RecurrentMoEResident) SetActiveLoopedLoRA(handle backend.MoELoRAHandle) error {
	if m == nil {
		return fmt.Errorf("Metal RecurrentMoE resident is unavailable")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	ld := m.looped
	if ld == nil {
		return fmt.Errorf("looped Metal device is not initialized")
	}
	if m.closed || m.ctx == nil {
		return fmt.Errorf("Metal RecurrentMoE resident workspace is closed")
	}
	if handle == nil {
		ld.active = nil
		return ld.refreshRouterBiasLocked()
	}
	h, ok := handle.(*mtlLoopedLoRAHandle)
	if !ok || h.model != m {
		return fmt.Errorf("looped LoRA handle belongs to another device")
	}
	if h.released {
		return fmt.Errorf("looped LoRA handle has been released")
	}
	ld.active = h
	return ld.refreshRouterBiasLocked()
}
func (ld *mtlLoopedDeviceState) ensureScratchLocked() error {
	if ld.scratchReady {
		return nil
	}
	hidden := ld.hidden
	alloc := func(dst **mtlBuf, n int) error {
		b, err := ld.allocFloats(max(n, 1))
		if err != nil {
			return err
		}
		*dst = b
		return nil
	}
	gateSize := max(2*hidden, ld.maxGateCols)
	zeroN := max(hidden, ld.maxQDim, ld.maxKVDim, ld.maxRelDim, ld.numExperts, ld.maxHeads, ld.maxDyn, ld.maxGateCols, 1)
	for _, a := range []struct {
		dst **mtlBuf
		n   int
	}{
		{&ld.hAttn, hidden}, {&ld.rawBuf, 3 * hidden}, {&ld.tmpBuf, 3 * hidden},
		{&ld.qIn, hidden}, {&ld.kIn, hidden}, {&ld.vIn, hidden},
		{&ld.qBuf, ld.maxQDim}, {&ld.gateBuf, ld.maxQDim}, {&ld.relBuf, ld.maxRelDim},
		{&ld.attnOut, ld.maxQDim}, {&ld.sinksBuf, ld.maxHeads},
		{&ld.kProj, ld.maxKVDim}, {&ld.vProj, ld.maxKVDim},
		{&ld.kBuf, ld.maxKVDim}, {&ld.vBuf, ld.maxKVDim},
		{&ld.attnProj, hidden}, {&ld.postAttn, hidden}, {&ld.residual, hidden},
		{&ld.postMLP, hidden}, {&ld.hMLP, hidden}, {&ld.mlpNormed, hidden},
		{&ld.finalBuf, hidden}, {&ld.normBuf, hidden}, {&ld.routerBuf, ld.numExperts},
		{&ld.combined, gateSize}, {&ld.gateInput, gateSize}, {&ld.dynBuf, ld.maxDyn},
		{&ld.zeroBuf, zeroN},
	} {
		if err := alloc(a.dst, a.n); err != nil {
			return err
		}
	}
	ld.scratchReady = true
	return nil
}

func (ld *mtlLoopedDeviceState) dummy() *mtlBuf { return ld.zeroBuf }

func (ld *mtlLoopedDeviceState) orDummy(b *mtlBuf) *mtlBuf {
	if b != nil {
		return b
	}
	return ld.zeroBuf
}

func (ld *mtlLoopedDeviceState) launchRMS(x, w, dst *mtlBuf, n int) error {
	p := mtlLoopedRMSParams{uint32(n), ld.eps}
	ld.model.appendOpLocked(mtlPipeLoopedRMSNorm, 1, 1, 256, []*mtlBuf{x, ld.orDummy(w), dst}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
	ld.model.appendBarrierLocked()
	return nil
}

func (ld *mtlLoopedDeviceState) rmsWeighted(x, w, dst *mtlBuf, n int) error {
	return ld.launchRMS(x, w, dst, n)
}

func (ld *mtlLoopedDeviceState) launchBlockAttnResOff(states *mtlBuf, statesOff, numStates int, queries *mtlBuf, queriesOff int, out *mtlBuf, outOff, numQueries int) error {
	p := mtlLoopedBlockAttnResParams{uint32(numStates), uint32(numQueries), uint32(ld.hidden), ld.eps}
	ld.model.appendOpLocked(mtlPipeLoopedBlockAttnRes, numQueries, 1, 256,
		[]*mtlBuf{states, queries, out}, []int{4 * statesOff, 4 * queriesOff, 4 * outOff}, unsafe.Pointer(&p), unsafe.Sizeof(p))
	ld.model.appendBarrierLocked()
	return nil
}

func (ld *mtlLoopedDeviceState) launchBlockAttnRes(states *mtlBuf, numStates int, queries, out *mtlBuf, numQueries int) error {
	return ld.launchBlockAttnResOff(states, 0, numStates, queries, 0, out, 0, numQueries)
}

func (ld *mtlLoopedDeviceState) launchQ4Matvec(weight, bias, x, dst *mtlBuf, rows, cols, accum int) error {
	hasBias := uint32(0)
	b := bias
	if b != nil {
		hasBias = 1
	} else {
		b = ld.dummy()
	}
	p := mtlLoopedMatvecParams{uint32(rows), uint32(cols), uint32(accum), hasBias}
	ld.model.appendOpLocked(mtlPipeLoopedQ4MatVecAdd, (rows+3)/4, 1, 128, []*mtlBuf{weight, x, dst, b}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
	ld.model.appendBarrierLocked()
	return nil
}

func (ld *mtlLoopedDeviceState) launchF32Matvec(weight, bias, x, dst *mtlBuf, rows, cols, accum int) error {
	hasBias := uint32(0)
	b := bias
	if b != nil {
		hasBias = 1
	} else {
		b = ld.dummy()
	}
	p := mtlLoopedMatvecParams{uint32(rows), uint32(cols), uint32(accum), hasBias}
	ld.model.appendOpLocked(mtlPipeLoopedF32MatVecAdd, (rows+3)/4, 1, 128, []*mtlBuf{weight, x, dst, b}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
	ld.model.appendBarrierLocked()
	return nil
}

func (ld *mtlLoopedDeviceState) launchLoRA(x, a, b, dst *mtlBuf, inDim, outDim, rank int, scale float32, isBF16 bool) error {
	if rank > 1024 {
		return fmt.Errorf("looped LoRA rank %d exceeds Metal capacity 1024", rank)
	}
	var bf uint32
	if isBF16 {
		bf = 1
	}
	p := mtlLoopedLoRAApplyParams{uint32(inDim), uint32(outDim), uint32(rank), scale, bf}
	ld.model.appendOpLocked(mtlPipeLoopedLoRAApply, (outDim+3)/4, 1, 128, []*mtlBuf{x, a, b, dst}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
	ld.model.appendBarrierLocked()
	return nil
}

func (ld *mtlLoopedDeviceState) launchMsgGate(h, msg *mtlBuf, msgOff int, downOut *mtlBuf, downOff int, forgetW, gainW *mtlBuf, forgetQ4, gainQ4 bool, dst *mtlBuf, hidden, gateCols int) error {
	var fq, gq, hf, hg uint32
	if forgetQ4 {
		fq = 1
	}
	if gainQ4 {
		gq = 1
	}
	fw, gw := forgetW, gainW
	if fw != nil {
		hf = 1
	} else {
		fw = ld.dummy()
	}
	if gw != nil {
		hg = 1
	} else {
		gw = ld.dummy()
	}
	p := mtlLoopedMsgGateParams{uint32(hidden), uint32(gateCols), fq, gq, hf, hg}
	ld.model.appendOpLocked(mtlPipeLoopedMsgGate, (hidden+255)/256, 1, 256,
		[]*mtlBuf{h, msg, downOut, fw, gw, dst}, []int{0, 4 * msgOff, 4 * downOff, 0, 0, 0}, unsafe.Pointer(&p), unsafe.Sizeof(p))
	ld.model.appendBarrierLocked()
	return nil
}

func (ld *mtlLoopedDeviceState) launchConcatRMS(h, msg *mtlBuf, msgOff int, combined *mtlBuf) error {
	p := mtlLoopedConcatRMSParams{uint32(ld.hidden), ld.eps}
	ld.model.appendOpLocked(mtlPipeLoopedConcatRMS, 1, 1, 256,
		[]*mtlBuf{h, msg, combined}, []int{0, 4 * msgOff, 0}, unsafe.Pointer(&p), unsafe.Sizeof(p))
	ld.model.appendBarrierLocked()
	return nil
}

func (ld *mtlLoopedDeviceState) launchL2Clip(x *mtlBuf, numHeads, headDim int, clip float32, perElem *mtlBuf, global float32) error {
	if numHeads <= 0 || headDim <= 0 {
		return nil
	}
	has := uint32(0)
	pe := perElem
	if pe != nil {
		has = 1
	} else {
		pe = ld.dummy()
	}
	p := mtlLoopedL2ClipParams{uint32(numHeads), uint32(headDim), clip, global, has}
	ld.model.appendOpLocked(mtlPipeLoopedL2Clip, numHeads, 1, 256, []*mtlBuf{x, pe}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
	ld.model.appendBarrierLocked()
	return nil
}

func (ld *mtlLoopedDeviceState) launchStaticSConv(x, w, state, dst *mtlBuf, channels, kernel int) error {
	p := mtlLoopedStaticSConvParams{uint32(channels), uint32(kernel)}
	ld.model.appendOpLocked(mtlPipeLoopedStaticSConv, (channels+255)/256, 1, 256,
		[]*mtlBuf{x, ld.orDummy(w), ld.orDummy(state), dst}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
	ld.model.appendBarrierLocked()
	return nil
}

func (ld *mtlLoopedDeviceState) launchDynSConv(x, staticW, dyn, state, dst *mtlBuf, channels, kvHeads, kernel int) error {
	has := uint32(0)
	d := dyn
	if d != nil {
		has = 1
	} else {
		d = ld.dummy()
	}
	p := mtlLoopedDynSConvParams{uint32(channels), uint32(kvHeads), uint32(kernel), has}
	ld.model.appendOpLocked(mtlPipeLoopedDynSConv, (channels+255)/256, 1, 256,
		[]*mtlBuf{x, ld.orDummy(staticW), d, ld.orDummy(state), dst}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
	ld.model.appendBarrierLocked()
	return nil
}

func (ld *mtlLoopedDeviceState) launchVRMS(v *mtlBuf, kvHeads, headDim int) error {
	p := mtlLoopedVRMSParams{uint32(kvHeads), uint32(headDim), ld.eps}
	ld.model.appendOpLocked(mtlPipeLoopedVRMSNorm, kvHeads, 1, 256, []*mtlBuf{v}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
	ld.model.appendBarrierLocked()
	return nil
}

func (ld *mtlLoopedDeviceState) launchKVStoreF32(slot *mtlLoopedSlot, k, v *mtlBuf, ring, entryPos int) error {
	p := mtlLoopedKVStoreParams{uint32(slot.kvDim), uint32(slot.maxLen), uint32(ring), uint32(entryPos)}
	ld.model.appendOpLocked(mtlPipeLoopedKVStoreFP32, 1, 1, 256,
		[]*mtlBuf{k, v, slot.kCache, slot.vCache, slot.posCache}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
	ld.model.appendBarrierLocked()
	return nil
}

func (ld *mtlLoopedDeviceState) launchKVStoreQ4(slot *mtlLoopedSlot, k, v *mtlBuf, ring, entryPos int) error {
	p := mtlLoopedKVStoreQ4Params{uint32(slot.kvDim), uint32(slot.kvHeads), uint32(slot.headDim), uint32(slot.maxLen), uint32(ring), uint32(entryPos)}
	ld.model.appendOpLocked(mtlPipeLoopedKVStoreQ4, slot.kvHeads, 1, 256,
		[]*mtlBuf{k, v, slot.kCache, slot.vCache, slot.kScales, slot.vScales, slot.posCache}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
	ld.model.appendBarrierLocked()
	return nil
}

func (ld *mtlLoopedDeviceState) launchAttnForward(layer *mtlLoopedLayer, slot *mtlLoopedSlot, q, rel, sinks, gatePtr *mtlBuf, windowEff int) error {
	attnScale := float32(1)
	if layer.headDim > 0 {
		attnScale = float32(1 / math.Sqrt(float64(layer.headDim)))
	}
	var sliding uint32
	if layer.sliding {
		sliding = 1
	}
	hasRel, hasSinks := uint32(0), uint32(0)
	relB, sinkB := rel, sinks
	if layer.dRel > 0 && relB != nil {
		hasRel = 1
	} else {
		relB = ld.dummy()
	}
	if sinkB != nil {
		hasSinks = 1
	} else {
		sinkB = ld.dummy()
	}
	p := mtlLoopedAttnParams{
		heads: uint32(layer.heads), kvHeads: uint32(layer.kvHeads), headDim: uint32(layer.headDim),
		dRel: uint32(layer.dRel), relExtent: uint32(layer.relExtent),
		pos: uint32(ld.pos), maxLen: uint32(slot.maxLen), sliding: sliding,
		windowEff: uint32(windowEff), kvFormat: uint32(ld.kvFormat),
		attnScale: attnScale, hasRel: hasRel, hasSinks: hasSinks, hasGate: 1,
	}
	ld.model.appendOpLocked(mtlPipeLoopedAttnForward, layer.heads, 1, 256,
		[]*mtlBuf{q, relB, ld.orDummy(layer.relProj), sinkB, gatePtr, slot.kCache, slot.vCache, ld.orDummy(slot.kScales), ld.orDummy(slot.vScales), slot.posCache, ld.attnOut},
		nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
	ld.model.appendBarrierLocked()
	return nil
}

func (ld *mtlLoopedDeviceState) launchBiasedTopK(logits, bias, ids, coefs *mtlBuf) error {
	var sm uint32
	if ld.isSoftmax {
		sm = 1
	}
	has := uint32(0)
	b := bias
	if b != nil {
		has = 1
	} else {
		b = ld.dummy()
	}
	p := mtlLoopedBiasedTopKParams{uint32(ld.numExperts), uint32(ld.topK), sm, ld.routeScale, has}
	ld.model.appendOpLocked(mtlPipeLoopedBiasedTopK, 1, 1, 256, []*mtlBuf{logits, b, ids, coefs}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
	ld.model.appendBarrierLocked()
	return nil
}

func (ld *mtlLoopedDeviceState) launchVecAddOff(a *mtlBuf, aOff int, b *mtlBuf, bOff int, dst *mtlBuf, dstOff, n int) error {
	if n <= 0 {
		return nil
	}
	p := mtlLoopedVecParams{uint32(n)}
	ld.model.appendOpLocked(mtlPipeLoopedVecAdd, (n+255)/256, 1, 256,
		[]*mtlBuf{a, b, dst}, []int{4 * aOff, 4 * bOff, 4 * dstOff}, unsafe.Pointer(&p), unsafe.Sizeof(p))
	ld.model.appendBarrierLocked()
	return nil
}

func (ld *mtlLoopedDeviceState) launchVecAdd(a, b, dst *mtlBuf, n int) error {
	return ld.launchVecAddOff(a, 0, b, 0, dst, 0, n)
}

func (ld *mtlLoopedDeviceState) copyFloats(dst *mtlBuf, src *mtlBuf, n int) error {
	return ld.launchVecAddOff(src, 0, ld.zeroBuf, 0, dst, 0, n)
}

func (ld *mtlLoopedDeviceState) copyFloatsOff(dst *mtlBuf, dstOff int, src *mtlBuf, srcOff, n int) error {
	return ld.launchVecAddOff(src, srcOff, ld.zeroBuf, 0, dst, dstOff, n)
}

func (ld *mtlLoopedDeviceState) launchScaleAdd(dst, src *mtlBuf, alpha float32, n int) error {
	if n <= 0 {
		return nil
	}
	p := mtlLoopedVecScaleAddParams{uint32(n), alpha}
	ld.model.appendOpLocked(mtlPipeLoopedVecScaleAdd, (n+255)/256, 1, 256, []*mtlBuf{dst, src}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
	ld.model.appendBarrierLocked()
	return nil
}

func (ld *mtlLoopedDeviceState) launchSoftcap(v *mtlBuf, n int, cap float32) error {
	p := mtlLoopedSoftcapParams{uint32(n), cap}
	ld.model.appendOpLocked(mtlPipeLoopedSoftcapVec, (n+255)/256, 1, 256, []*mtlBuf{v}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
	ld.model.appendBarrierLocked()
	return nil
}

func (ld *mtlLoopedDeviceState) launchArgmax(logits, out *mtlBuf, n int) error {
	p := mtlLoopedArgmaxParams{uint32(n)}
	ld.model.appendOpLocked(mtlPipeLoopedArgmax, 1, 1, 256, []*mtlBuf{logits, out}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
	ld.model.appendBarrierLocked()
	return nil
}

func (ld *mtlLoopedDeviceState) projMatVec(pr mtlLoopedProj, x, dst *mtlBuf) error {
	if !pr.valid || pr.rows <= 0 || pr.buf == nil {
		return ld.launchVecAddOff(ld.zeroBuf, 0, ld.zeroBuf, 0, dst, 0, max(pr.rows, 0))
	}
	if pr.isQ4 {
		return ld.launchQ4Matvec(pr.buf, nil, x, dst, pr.rows, pr.cols, 0)
	}
	return ld.launchF32Matvec(pr.buf, nil, x, dst, pr.rows, pr.cols, 0)
}

func (ld *mtlLoopedDeviceState) appendBlockState(src *mtlBuf, srcOff, at int) error {
	return ld.copyFloatsOff(ld.blocks, at*ld.hidden, src, srcOff, ld.hidden)
}

func (ld *mtlLoopedDeviceState) applyLoRA(layer int, target backend.MoENeedleTarget, x, dst *mtlBuf, inDim, outDim int) error {
	pr := ld.findLoRA(layer, target)
	if pr == nil {
		return nil
	}
	if pr.aBuf != nil && pr.bBuf != nil {
		if pr.inDim != inDim || pr.outDim != outDim {
			return fmt.Errorf("looped LoRA %s dims %dx%d do not match %dx%d", target, pr.inDim, pr.outDim, inDim, outDim)
		}
		if err := ld.launchLoRA(x, pr.aBuf, pr.bBuf, dst, inDim, outDim, pr.rank, pr.scale, pr.isBF16); err != nil {
			return err
		}
	}
	if pr.hasBias && target != backend.MoETargetRouterBias && pr.biasBuf != nil {
		if len(pr.biasHost) != outDim {
			return fmt.Errorf("looped LoRA %s bias has %d values, want %d", target, len(pr.biasHost), outDim)
		}
		return ld.launchScaleAdd(dst, pr.biasBuf, 1, outDim)
	}
	return nil
}

var loopedCtrlTargetsMetal = [4]backend.MoENeedleTarget{
	backend.MoETargetCtrlAttn, backend.MoETargetCtrlK,
	backend.MoETargetCtrlV, backend.MoETargetCtrlMLP,
}

func (ld *mtlLoopedDeviceState) msgGateFor(layerIdx, ctrlIdx int, layer *mtlLoopedLayer, basePtr, msgPtr *mtlBuf, msgOff int, dstPtr *mtlBuf) error {
	ctrl := layer.ctrl[ctrlIdx]
	hidden := ld.hidden
	if err := ld.launchConcatRMS(basePtr, msgPtr, msgOff, ld.combined); err != nil {
		return err
	}
	gateInputPtr := ld.combined
	gateInputLen := 2 * hidden
	if ctrl.down.valid {
		if err := ld.projMatVec(ctrl.down, ld.combined, ld.gateInput); err != nil {
			return err
		}
		gateInputPtr, gateInputLen = ld.gateInput, ctrl.down.rows
	}
	target := loopedCtrlTargetsMetal[ctrlIdx]
	if pr := ld.findLoRA(layerIdx, target); pr != nil && pr.aBuf != nil && pr.bBuf != nil {
		var xPtr *mtlBuf
		switch pr.inDim {
		case 2 * hidden:
			xPtr = ld.combined
		case gateInputLen:
			xPtr = gateInputPtr
		default:
			return fmt.Errorf("looped LoRA %s input %d does not match gate shape", target, pr.inDim)
		}
		dstLoRA := gateInputPtr
		if dstLoRA == ld.combined {
			if err := ld.copyFloats(ld.gateInput, ld.combined, 2*hidden); err != nil {
				return err
			}
			dstLoRA = ld.gateInput
			gateInputPtr, gateInputLen = ld.gateInput, 2*hidden
		}
		if pr.outDim != gateInputLen {
			return fmt.Errorf("looped LoRA %s output %d does not match gate size %d", target, pr.outDim, gateInputLen)
		}
		if err := ld.launchLoRA(xPtr, pr.aBuf, pr.bBuf, dstLoRA, pr.inDim, pr.outDim, pr.rank, pr.scale, pr.isBF16); err != nil {
			return err
		}
		if pr.hasBias && pr.biasBuf != nil {
			if len(pr.biasHost) != pr.outDim {
				return fmt.Errorf("looped LoRA %s bias has invalid size", target)
			}
			if err := ld.launchScaleAdd(dstLoRA, pr.biasBuf, 1, pr.outDim); err != nil {
				return err
			}
		}
	}
	inputPtr, inputLen := gateInputPtr, gateInputLen
	if ctrl.forget.valid && ctrl.forget.cols == 2*hidden && gateInputLen != 2*hidden {
		inputPtr, inputLen = ld.combined, 2*hidden
	}
	if ctrl.forget.valid && ctrl.gain.valid && ctrl.forget.cols != ctrl.gain.cols {
		return fmt.Errorf("looped ctrl %d forget/gain cols differ", ctrlIdx)
	}
	gateCols := inputLen
	if ctrl.forget.valid {
		gateCols = ctrl.forget.cols
	} else if ctrl.gain.valid {
		gateCols = ctrl.gain.cols
	}
	if gateCols > inputLen {
		if err := ld.copyFloatsOff(inputPtr, inputLen, ld.zeroBuf, 0, gateCols-inputLen); err != nil {
			return err
		}
	}
	var forgetPtr, gainPtr *mtlBuf
	if ctrl.forget.valid {
		forgetPtr = ctrl.forget.buf
	}
	if ctrl.gain.valid {
		gainPtr = ctrl.gain.buf
	}
	return ld.launchMsgGate(basePtr, msgPtr, msgOff, inputPtr, 0, forgetPtr, gainPtr,
		ctrl.forget.valid && ctrl.forget.isQ4, ctrl.gain.valid && ctrl.gain.isQ4,
		dstPtr, hidden, gateCols)
}
// TQ3 gate-up matvec pipe index: in the resident C enum it follows
// TQ3_MATVEC, TQ3_GROUP_ROUTES, TQ3_SINGLE, TQ3_PAIR, TQ3_MULTI.
const mtlPipeTQ3GateUpMatVecMetal = mtlPipeTQ3MatVec + 5

func (ld *mtlLoopedDeviceState) zeroFloatsOff(dst *mtlBuf, off, n int) error {
	return ld.launchVecAddOff(ld.zeroBuf, 0, ld.zeroBuf, 0, dst, off, n)
}

// Clears recurrent looped state.
func (m *RecurrentMoEResident) ResetLoopedStateGPU() error {
	if m == nil || m.looped == nil {
		return fmt.Errorf("looped Metal device is not initialized")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed || m.ctx == nil {
		return fmt.Errorf("Metal RecurrentMoE resident workspace is closed")
	}
	ld := m.looped
	for i := range ld.slots {
		s := &ld.slots[i]
		if s.maxLen <= 0 {
			continue
		}
		ld.zeroSlotConv(s)
		ld.zeroSlotKV(s)
	}
	for i := range ld.slots {
		ld.slots[i].visit = 0
		for j := range ld.slots[i].ringPos {
			ld.slots[i].ringPos[j] = -1
		}
	}
	ld.pos = 0
	ld.blockCount = 0
	return nil
}

func (ld *mtlLoopedDeviceState) forwardLayer(l, pass int, msgPtr *mtlBuf, msgOff int, hasMsg bool) error {
	layer := &ld.layers[l]
	slotIdx := mtlLoopedLogicalSlot(l, pass, ld.loopStart, ld.loopEnd, ld.passes)
	slot := &ld.slots[slotIdx]
	hidden := ld.hidden
	numBlocks := ld.blockCount
	hIn := ld.hCur
	boundary := mtlLoopedIsBoundary(l, ld.blockSize, ld.numLayers)
	if boundary {
		if err := ld.copyFloats(ld.pendingBlock, hIn, hidden); err != nil {
			return err
		}
	}
	if layer.sliding {
		if l > 0 && layer.attnQueryCount > 0 {
			if err := ld.appendBlockState(hIn, 0, numBlocks); err != nil {
				return err
			}
			if err := ld.launchBlockAttnResOff(ld.blocks, 0, numBlocks+1, layer.attnQueries, 0, ld.hAttn, 0, 1); err != nil {
				return err
			}
		} else if err := ld.copyFloats(ld.hAttn, hIn, hidden); err != nil {
			return err
		}
		if !hasMsg {
			if err := ld.rmsWeighted(ld.hAttn, layer.attnNorm, ld.qIn, hidden); err != nil {
				return err
			}
			if err := ld.copyFloats(ld.kIn, ld.qIn, hidden); err != nil {
				return err
			}
			if err := ld.copyFloats(ld.vIn, ld.qIn, hidden); err != nil {
				return err
			}
		} else {
			tmps := [3]*mtlBuf{ld.rawBuf, ld.tmpBuf, ld.postAttn}
			ins := [3]*mtlBuf{ld.qIn, ld.kIn, ld.vIn}
			for qi := 0; qi < 3; qi++ {
				if err := ld.msgGateFor(l, qi, layer, ld.hAttn, msgPtr, msgOff+qi*hidden, tmps[qi]); err != nil {
					return err
				}
			}
			for qi := 0; qi < 3; qi++ {
				if err := ld.rmsWeighted(tmps[qi], layer.attnNorm, ins[qi], hidden); err != nil {
					return err
				}
			}
		}
	} else {
		tmps := [3]*mtlBuf{ld.hAttn, ld.rawBuf, ld.tmpBuf}
		if l > 0 && layer.attnQueryCount > 0 {
			if err := ld.appendBlockState(hIn, 0, numBlocks); err != nil {
				return err
			}
			nq := min(layer.attnQueryCount, 3)
			for qi := 0; qi < nq; qi++ {
				if err := ld.launchBlockAttnResOff(ld.blocks, 0, numBlocks+1, layer.attnQueries, qi*hidden, tmps[qi], 0, 1); err != nil {
					return err
				}
			}
			for qi := nq; qi < 3; qi++ {
				if err := ld.zeroFloatsOff(tmps[qi], 0, hidden); err != nil {
					return err
				}
			}
		} else {
			for qi := 0; qi < 3; qi++ {
				if err := ld.copyFloats(tmps[qi], hIn, hidden); err != nil {
					return err
				}
			}
		}
		if hasMsg {
			for qi := 0; qi < 3; qi++ {
				if err := ld.msgGateFor(l, qi, layer, tmps[qi], msgPtr, msgOff+qi*hidden, tmps[qi]); err != nil {
					return err
				}
			}
		}
		if err := ld.rmsWeighted(tmps[0], layer.qNorm, ld.qIn, hidden); err != nil {
			return err
		}
		if err := ld.rmsWeighted(tmps[1], layer.kNorm, ld.kIn, hidden); err != nil {
			return err
		}
		if err := ld.rmsWeighted(tmps[2], layer.vNorm, ld.vIn, hidden); err != nil {
			return err
		}
	}
	kvDim := layer.kvHeads * layer.headDim
	if err := ld.projMatVec(layer.wq, ld.qIn, ld.qBuf); err != nil {
		return err
	}
	if err := ld.applyLoRA(l, backend.MoETargetAttnQ, ld.qIn, ld.qBuf, hidden, layer.heads*layer.headDim); err != nil {
		return err
	}
	globalScale := float32(1)
	if !layer.sliding {
		globalScale = mtlLoopedPositionLogScale(ld.pos, layer.logFloor, layer.logFloorAlpha)
	}
	if err := ld.launchL2Clip(ld.qBuf, layer.heads, layer.headDim, layer.qkClip, layer.qL2Scale, globalScale); err != nil {
		return err
	}
	if err := ld.projMatVec(layer.wk, ld.kIn, ld.kProj); err != nil {
		return err
	}
	if err := ld.applyLoRA(l, backend.MoETargetAttnK, ld.kIn, ld.kProj, hidden, kvDim); err != nil {
		return err
	}
	if layer.sliding {
		if err := ld.launchStaticSConv(ld.kProj, layer.ksconv, slot.kConv, ld.kBuf, kvDim, layer.sconvKernel); err != nil {
			return err
		}
	} else {
		var dynPtr *mtlBuf
		if layer.kWeightProj.valid {
			if err := ld.launchF32Matvec(layer.kWeightProj.buf, nil, ld.kIn, ld.dynBuf, layer.kWeightProj.rows, layer.kWeightProj.cols, 0); err != nil {
				return err
			}
			dynPtr = ld.dynBuf
		}
		if err := ld.launchDynSConv(ld.kProj, layer.kStaticW, dynPtr, slot.kConv, ld.kBuf, kvDim, layer.kvHeads, layer.sconvKernel); err != nil {
			return err
		}
	}
	if err := ld.launchL2Clip(ld.kBuf, layer.kvHeads, layer.headDim, layer.qkClip, nil, 1); err != nil {
		return err
	}
	if err := ld.projMatVec(layer.wv, ld.vIn, ld.vProj); err != nil {
		return err
	}
	if err := ld.applyLoRA(l, backend.MoETargetAttnV, ld.vIn, ld.vProj, hidden, kvDim); err != nil {
		return err
	}
	if layer.sliding {
		if err := ld.launchStaticSConv(ld.vProj, layer.vsconv, slot.vConv, ld.vBuf, kvDim, layer.sconvKernel); err != nil {
			return err
		}
	} else {
		var dynPtr *mtlBuf
		if layer.vWeightProj.valid {
			if err := ld.launchF32Matvec(layer.vWeightProj.buf, nil, ld.vIn, ld.dynBuf, layer.vWeightProj.rows, layer.vWeightProj.cols, 0); err != nil {
				return err
			}
			dynPtr = ld.dynBuf
		}
		if err := ld.launchDynSConv(ld.vProj, layer.vStaticW, dynPtr, slot.vConv, ld.vBuf, kvDim, layer.kvHeads, layer.sconvKernel); err != nil {
			return err
		}
	}
	if err := ld.launchVRMS(ld.vBuf, layer.kvHeads, layer.headDim); err != nil {
		return err
	}
	if slot.maxLen <= 0 {
		return fmt.Errorf("looped slot %d has no KV capacity", slotIdx)
	}
	ring := slot.visit % slot.maxLen
	if ld.kvFormat == 1 {
		if err := ld.launchKVStoreQ4(slot, ld.kBuf, ld.vBuf, ring, ld.pos); err != nil {
			return err
		}
	} else {
		if err := ld.launchKVStoreF32(slot, ld.kBuf, ld.vBuf, ring, ld.pos); err != nil {
			return err
		}
	}
	slot.ringPos[ring] = int32(ld.pos)
	slot.visit++
	if err := ld.projMatVec(layer.gateAttn, ld.qIn, ld.gateBuf); err != nil {
		return err
	}
	if err := ld.applyLoRA(l, backend.MoETargetAttnGate, ld.qIn, ld.gateBuf, hidden, layer.heads*layer.headDim); err != nil {
		return err
	}
	if layer.dRel > 0 {
		if err := ld.projMatVec(layer.wr, ld.qIn, ld.relBuf); err != nil {
			return err
		}
		relGlobal := float32(1)
		if !layer.sliding {
			relGlobal = mtlLoopedPositionLogScale(ld.pos, layer.logFloor, layer.logFloorAlpha)
		}
		if err := ld.launchL2Clip(ld.relBuf, layer.heads, layer.dRel, layer.relClip, layer.relL2Scale, relGlobal); err != nil {
			return err
		}
	}
	var sinkPtr *mtlBuf
	if layer.sink.valid {
		if err := ld.launchF32Matvec(layer.sink.buf, nil, ld.qIn, ld.sinksBuf, layer.sink.rows, layer.sink.cols, 0); err != nil {
			return err
		}
		sinkPtr = ld.sinksBuf
	}
	windowEff := 0
	if layer.sliding {
		windowEff = layer.slidingWindow
		if windowEff <= 0 {
			windowEff = layer.relExtent
		}
	}
	if err := ld.launchAttnForward(layer, slot, ld.qBuf, ld.relBuf, sinkPtr, ld.gateBuf, windowEff); err != nil {
		return err
	}
	if err := ld.projMatVec(layer.wo, ld.attnOut, ld.attnProj); err != nil {
		return err
	}
	if err := ld.applyLoRA(l, backend.MoETargetAttnOut, ld.attnOut, ld.attnProj, layer.heads*layer.headDim, hidden); err != nil {
		return err
	}
	if err := ld.launchStaticSConv(ld.attnProj, layer.attnSconv, slot.postAttnConv, ld.postAttn, hidden, layer.convKernel); err != nil {
		return err
	}
	var residualPtr *mtlBuf
	var mlpStates int
	if boundary {
		residualPtr = ld.postAttn
		if err := ld.appendBlockState(hIn, 0, numBlocks); err != nil {
			return err
		}
		if err := ld.appendBlockState(ld.postAttn, 0, numBlocks+1); err != nil {
			return err
		}
		mlpStates = numBlocks + 2
	} else {
		if err := ld.launchVecAdd(hIn, ld.postAttn, ld.residual, hidden); err != nil {
			return err
		}
		residualPtr = ld.residual
		if err := ld.appendBlockState(ld.residual, 0, numBlocks); err != nil {
			return err
		}
		mlpStates = numBlocks + 1
	}
	if err := ld.launchBlockAttnResOff(ld.blocks, 0, mlpStates, ld.orDummy(layer.mlpQuery), 0, ld.hMLP, 0, 1); err != nil {
		return err
	}
	if hasMsg {
		if err := ld.msgGateFor(l, 3, layer, ld.hMLP, msgPtr, msgOff+3*hidden, ld.tmpBuf); err != nil {
			return err
		}
		if err := ld.copyFloats(ld.hMLP, ld.tmpBuf, hidden); err != nil {
			return err
		}
	}
	if err := ld.rmsWeighted(ld.hMLP, layer.mlpNorm, ld.mlpNormed, hidden); err != nil {
		return err
	}
	if layer.router.valid {
		if err := ld.launchF32Matvec(layer.router.buf, nil, ld.mlpNormed, ld.routerBuf, layer.router.rows, layer.router.cols, 0); err != nil {
			return err
		}
	} else if err := ld.zeroFloatsOff(ld.routerBuf, 0, ld.numExperts); err != nil {
		return err
	}
	if err := ld.applyLoRA(l, backend.MoETargetRouter, ld.mlpNormed, ld.routerBuf, hidden, ld.numExperts); err != nil {
		return err
	}
	if err := ld.launchBiasedTopK(ld.routerBuf, layer.routerBiasEff, ld.idsDev, ld.coefDev); err != nil {
		return err
	}
	expOut, err := ld.appendLoopedExpertsLocked(l)
	if err != nil {
		return err
	}
	if err := ld.applyLoRA(l, backend.MoETargetMLPParallel, ld.mlpNormed, expOut, hidden, hidden); err != nil {
		return err
	}
	if err := ld.launchStaticSConv(expOut, layer.mlpSconv, slot.postMLPConv, ld.postMLP, hidden, layer.convKernel); err != nil {
		return err
	}
	if err := ld.launchVecAdd(residualPtr, ld.postMLP, ld.hNext, hidden); err != nil {
		return err
	}
	if boundary {
		if err := ld.appendBlockState(ld.pendingBlock, 0, ld.blockCount); err != nil {
			return err
		}
		ld.blockCount++
	}
	ld.hCur, ld.hNext = ld.hNext, ld.hCur
	return nil
}

// Queues resident expert waves for the biased-topk routes in idsDev/coefDev.
func (ld *mtlLoopedDeviceState) appendLoopedExpertsLocked(l int) (*mtlBuf, error) {
	m := ld.model
	hidden := ld.hidden
	if m == nil || l < 0 || l >= len(m.banks) || m.banks[l][0] == nil || m.banks[l][1] == nil {
		return nil, fmt.Errorf("looped Metal experts are not loaded for layer %d", l)
	}
	if err := m.ensureScratchLocked(); err != nil {
		return nil, err
	}
	if m.expertWidth <= 0 || m.expInRotBuf == nil || m.expGateUpBuf == nil || m.expActRotBuf == nil ||
		m.expPartBuf == nil || m.expOutBuf == nil || m.sharedOutBuf == nil ||
		m.permBuf == nil || m.sign1Buf == nil || m.sign2Buf == nil || m.centroids == nil {
		return nil, fmt.Errorf("looped Metal expert scratch is unavailable")
	}
	routes := ld.topK
	rotInP := mtlRotateParams{uint32(hidden), m.rotRounds, m.gateSoftcap, m.upSoftcap}
	m.appendOpLocked(mtlPipeTQ3Rotate, hidden/128, 1, 128,
		[]*mtlBuf{ld.mlpNormed, m.expInRotBuf, m.permBuf, m.sign1Buf, m.sign2Buf}, nil, unsafe.Pointer(&rotInP), unsafe.Sizeof(rotInP))
	m.appendBarrierLocked()
	var sh mtlSharedLayer
	if l < len(m.shared) {
		sh = m.shared[l]
	}
	shp := mtlSharedParams{uint32(hidden), uint32(m.sharedWidth), 1, 1, m.gateSoftcap, m.upSoftcap}
	if sh.gate != nil && sh.up != nil && sh.down != nil && sh.score != nil && m.sharedActBuf != nil && m.sharedWBuf != nil {
		m.appendOpLocked(mtlPipeSharedGUB1, (m.sharedWidth+1+3)/4, 1, 128,
			[]*mtlBuf{sh.gate, sh.up, sh.score, ld.mlpNormed, m.sharedActBuf, m.sharedWBuf}, nil, unsafe.Pointer(&shp), unsafe.Sizeof(shp))
		m.appendBarrierLocked()
		m.appendOpLocked(mtlPipeSharedDownB1, (hidden+7)/8, 1, 128,
			[]*mtlBuf{sh.down, m.sharedActBuf, m.sharedWBuf, m.sharedOutBuf}, nil, unsafe.Pointer(&shp), unsafe.Sizeof(shp))
		m.appendBarrierLocked()
	} else if err := ld.zeroFloatsOff(m.sharedOutBuf, 0, hidden); err != nil {
		return nil, err
	}
	gateP := mtlTQ3Params{uint32(m.expertWidth), uint32(hidden), uint32(m.gateBytes), uint32(hidden), uint32(ld.topK), m.tq3Mode, 1}
	m.appendOpLocked(mtlPipeTQ3GateUpMatVecMetal, (m.expertWidth+3)/4, routes, 128,
		[]*mtlBuf{m.banks[l][0], m.expInRotBuf, m.expGateUpBuf, ld.idsDev, m.centroids}, nil, unsafe.Pointer(&gateP), unsafe.Sizeof(gateP))
	m.appendBarrierLocked()
	rotActP := mtlRotateParams{uint32(m.expertWidth), m.rotRounds, m.gateSoftcap, m.upSoftcap}
	m.appendOpLocked(mtlPipeTQ3Rotate, m.expertWidth/128, routes, 128,
		[]*mtlBuf{m.expGateUpBuf, m.expActRotBuf, m.permBuf, m.sign1Buf, m.sign2Buf}, nil, unsafe.Pointer(&rotActP), unsafe.Sizeof(rotActP))
	m.appendBarrierLocked()
	downGX := (hidden + 7) / 8
	if m.expertWidth == 512 {
		downGX = (hidden + 15) / 16
	}
	downP := mtlTQ3Params{uint32(hidden), uint32(m.expertWidth), uint32(m.downBytes), uint32(m.expertWidth), uint32(ld.topK), m.tq3Mode, 0}
	m.appendOpLocked(mtlPipeTQ3MatVec, downGX, routes, 128,
		[]*mtlBuf{m.banks[l][1], m.expActRotBuf, m.expPartBuf, ld.idsDev, m.centroids}, nil, unsafe.Pointer(&downP), unsafe.Sizeof(downP))
	m.appendBarrierLocked()
	redP := mtlReduceParams{uint32(hidden), uint32(ld.topK), 1}
	m.appendOpLocked(mtlPipeExpertReduce, (hidden/4+255)/256, 1, 256,
		[]*mtlBuf{m.expPartBuf, ld.coefDev, m.sharedOutBuf, m.expOutBuf}, nil, unsafe.Pointer(&redP), unsafe.Sizeof(redP))
	m.appendBarrierLocked()
	return m.expOutBuf, nil
}

// Advances one token on device.
func (m *RecurrentMoEResident) ForwardLoopedTokenGPU(embedRow []float32, computeLogits bool, logitsOut []float32, maxPass int) (int32, error) {
	if m == nil || m.looped == nil {
		return 0, fmt.Errorf("looped Metal device is not initialized")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed || m.ctx == nil {
		return 0, fmt.Errorf("Metal RecurrentMoE resident workspace is closed")
	}
	ld := m.looped
	if ld.layersLoaded != ld.numLayers {
		return 0, fmt.Errorf("looped device has %d of %d layers loaded", ld.layersLoaded, ld.numLayers)
	}
	if len(embedRow) != ld.hidden {
		return 0, fmt.Errorf("looped embed row has %d values, want %d", len(embedRow), ld.hidden)
	}
	if m.vocabBuf == nil {
		return 0, fmt.Errorf("looped token forward requires a loaded Q4 vocabulary head")
	}
	vocabRows := m.vocabRows
	if ld.vocabRows > 0 && ld.vocabRows != vocabRows {
		return 0, fmt.Errorf("looped vocab rows %d do not match vocabulary head %d", ld.vocabRows, vocabRows)
	}
	if computeLogits && len(logitsOut) != vocabRows {
		return 0, fmt.Errorf("looped logits have %d values, want %d", len(logitsOut), vocabRows)
	}
	effectivePasses := ld.passes
	if maxPass > 0 && maxPass < effectivePasses {
		effectivePasses = maxPass
	}
	if effectivePasses < 1 {
		effectivePasses = 1
	}
	if ld.logits == nil || ld.logits.bytes < 4*vocabRows {
		b, err := ld.allocFloats(vocabRows)
		if err != nil {
			return 0, err
		}
		ld.logits = b
	}
	if err := ld.ensureScratchLocked(); err != nil {
		return 0, err
	}
	m.ops = m.ops[:0]
	m.useRes = m.useRes[:0]
	m.useWritable = m.useWritable[:0]
	copy(ld.embedBuf.f32Slice(ld.hidden), embedRow)
	ld.blockCount = 0
	err := func() error {
		if err := ld.rmsWeighted(ld.embedBuf, ld.embedNorm, ld.hCur, ld.hidden); err != nil {
			return err
		}
		for l := 0; l < ld.loopStart; l++ {
			if err := ld.forwardLayer(l, 0, nil, 0, false); err != nil {
				return err
			}
		}
		if err := ld.copyFloats(ld.preLoopH, ld.hCur, ld.hidden); err != nil {
			return err
		}
		preLoopBlocks := ld.blockCount
		core := ld.loopEnd - ld.loopStart
		for l := ld.loopStart; l < ld.loopEnd; l++ {
			if err := ld.forwardLayer(l, 0, nil, 0, false); err != nil {
				return err
			}
		}
		for pass := 1; pass < effectivePasses; pass++ {
			if core > 0 && len(ld.hasMsg) > 0 {
				if ld.msgsAll == nil {
					return fmt.Errorf("looped message workspace is unavailable")
				}
				if err := ld.copyFloats(ld.prevHidden, ld.hCur, ld.hidden); err != nil {
					return err
				}
				start := preLoopBlocks + 1
				numPrev := ld.blockCount - start
				if numPrev < 0 {
					numPrev = 0
					start = ld.blockCount
				}
				if err := ld.appendBlockState(ld.prevHidden, 0, ld.blockCount); err != nil {
					return err
				}
				for idx := 0; idx < core; idx++ {
					if !ld.hasMsg[idx] {
						continue
					}
					segOff := idx * 4 * ld.hidden
					if err := ld.zeroFloatsOff(ld.msgsAll, segOff, 4*ld.hidden); err != nil {
						return err
					}
					for qi := 0; qi < 4; qi++ {
						if ld.msgPresent == nil || !ld.msgPresent[idx*4+qi] {
							continue
						}
						if err := ld.launchBlockAttnResOff(ld.blocks, start*ld.hidden, numPrev+1, ld.msgQueries, (idx*4+qi)*ld.hidden, ld.msgsAll, segOff+qi*ld.hidden, 1); err != nil {
							return err
						}
					}
				}
			}
			if err := ld.copyFloats(ld.hCur, ld.preLoopH, ld.hidden); err != nil {
				return err
			}
			ld.blockCount = preLoopBlocks
			for idx, l := 0, ld.loopStart; l < ld.loopEnd; idx, l = idx+1, l+1 {
				var mp *mtlBuf
				mpOff := 0
				has := false
				if len(ld.hasMsg) > idx && ld.hasMsg[idx] {
					has = true
					mp = ld.msgsAll
					mpOff = idx * 4 * ld.hidden
				}
				if err := ld.forwardLayer(l, pass, mp, mpOff, has); err != nil {
					return err
				}
			}
		}
		for l := ld.loopEnd; l < ld.numLayers; l++ {
			if err := ld.forwardLayer(l, 0, nil, 0, false); err != nil {
				return err
			}
		}
		if ld.hasOutputQuery {
			if err := ld.appendBlockState(ld.hCur, 0, ld.blockCount); err != nil {
				return err
			}
			if err := ld.launchBlockAttnResOff(ld.blocks, 0, ld.blockCount+1, ld.outputQuery, 0, ld.finalBuf, 0, 1); err != nil {
				return err
			}
		} else if err := ld.copyFloats(ld.finalBuf, ld.hCur, ld.hidden); err != nil {
			return err
		}
		if err := ld.rmsWeighted(ld.finalBuf, ld.finalNorm, ld.normBuf, ld.hidden); err != nil {
			return err
		}
		m.appendQ4MatVecLocked(m.vocabBuf, ld.normBuf, ld.logits, vocabRows, ld.hidden, 1, 0, 0, 0)
		m.appendBarrierLocked()
		if err := ld.applyLoRA(-1, backend.MoETargetVocabHead, ld.normBuf, ld.logits, ld.hidden, vocabRows); err != nil {
			return err
		}
		if ld.finalSoftcap > 0 {
			if err := ld.launchSoftcap(ld.logits, vocabRows, ld.finalSoftcap); err != nil {
				return err
			}
		}
		return nil
	}()
	if err != nil {
		m.ops = m.ops[:0]
		return 0, err
	}
	if _, err := m.execOpsLocked(); err != nil {
		m.ops = m.ops[:0]
		return 0, err
	}
	m.ops = m.ops[:0]
	var nextToken int32
	if computeLogits {
		copy(logitsOut, ld.logits.f32Slice(vocabRows))
		nextToken = loopedHostArgmaxMetal(logitsOut)
	} else {
		if err := ld.launchArgmax(ld.logits, ld.argmaxOut, vocabRows); err != nil {
			m.ops = m.ops[:0]
			return 0, err
		}
		if _, err := m.execOpsLocked(); err != nil {
			m.ops = m.ops[:0]
			return 0, err
		}
		m.ops = m.ops[:0]
		nextToken = ld.argmaxOut.i32Slice(1)[0]
	}
	ld.pos++
	return nextToken, nil
}

// forwardLoopedBodyLocked enqueues one full token body + final RMSNorm into m.ops
// (leaving normalized hidden state in ld.normBuf).
func (ld *mtlLoopedDeviceState) forwardLoopedBodyLocked(effectivePasses int) error {
	ld.blockCount = 0
	if err := ld.rmsWeighted(ld.embedBuf, ld.embedNorm, ld.hCur, ld.hidden); err != nil {
		return err
	}
	for l := 0; l < ld.loopStart; l++ {
		if err := ld.forwardLayer(l, 0, nil, 0, false); err != nil {
			return err
		}
	}
	if err := ld.copyFloats(ld.preLoopH, ld.hCur, ld.hidden); err != nil {
		return err
	}
	preLoopBlocks := ld.blockCount
	core := ld.loopEnd - ld.loopStart
	for l := ld.loopStart; l < ld.loopEnd; l++ {
		if err := ld.forwardLayer(l, 0, nil, 0, false); err != nil {
			return err
		}
	}
	for pass := 1; pass < effectivePasses; pass++ {
		if core > 0 && len(ld.hasMsg) > 0 {
			if ld.msgsAll == nil {
				return fmt.Errorf("looped message workspace is unavailable")
			}
			if err := ld.copyFloats(ld.prevHidden, ld.hCur, ld.hidden); err != nil {
				return err
			}
			start := preLoopBlocks + 1
			numPrev := ld.blockCount - start
			if numPrev < 0 {
				numPrev = 0
				start = ld.blockCount
			}
			if err := ld.appendBlockState(ld.prevHidden, 0, ld.blockCount); err != nil {
				return err
			}
			for idx := 0; idx < core; idx++ {
				if !ld.hasMsg[idx] {
					continue
				}
				segOff := idx * 4 * ld.hidden
				if err := ld.zeroFloatsOff(ld.msgsAll, segOff, 4*ld.hidden); err != nil {
					return err
				}
				for qi := 0; qi < 4; qi++ {
					if ld.msgPresent == nil || !ld.msgPresent[idx*4+qi] {
						continue
					}
					if err := ld.launchBlockAttnResOff(ld.blocks, start*ld.hidden, numPrev+1, ld.msgQueries, (idx*4+qi)*ld.hidden, ld.msgsAll, segOff+qi*ld.hidden, 1); err != nil {
						return err
					}
				}
			}
		}
		if err := ld.copyFloats(ld.hCur, ld.preLoopH, ld.hidden); err != nil {
			return err
		}
		ld.blockCount = preLoopBlocks
		for idx, l := 0, ld.loopStart; l < ld.loopEnd; idx, l = idx+1, l+1 {
			var mp *mtlBuf
			mpOff := 0
			has := false
			if len(ld.hasMsg) > idx && ld.hasMsg[idx] {
				has = true
				mp = ld.msgsAll
				mpOff = idx * 4 * ld.hidden
			}
			if err := ld.forwardLayer(l, pass, mp, mpOff, has); err != nil {
				return err
			}
		}
	}
	for l := ld.loopEnd; l < ld.numLayers; l++ {
		if err := ld.forwardLayer(l, 0, nil, 0, false); err != nil {
			return err
		}
	}
	if ld.hasOutputQuery {
		if err := ld.appendBlockState(ld.hCur, 0, ld.blockCount); err != nil {
			return err
		}
		if err := ld.launchBlockAttnResOff(ld.blocks, 0, ld.blockCount+1, ld.outputQuery, 0, ld.finalBuf, 0, 1); err != nil {
			return err
		}
	} else if err := ld.copyFloats(ld.finalBuf, ld.hCur, ld.hidden); err != nil {
		return err
	}
	return ld.rmsWeighted(ld.finalBuf, ld.finalNorm, ld.normBuf, ld.hidden)
}

func (ld *mtlLoopedDeviceState) advanceHostCountersLocked(effectivePasses int) {
	for l := 0; l < ld.loopStart; l++ {
		slot := mtlLoopedLogicalSlot(l, 0, ld.loopStart, ld.loopEnd, ld.passes)
		ld.slots[slot].visit++
	}
	for pass := 0; pass < effectivePasses; pass++ {
		for l := ld.loopStart; l < ld.loopEnd; l++ {
			slot := mtlLoopedLogicalSlot(l, pass, ld.loopStart, ld.loopEnd, ld.passes)
			ld.slots[slot].visit++
		}
	}
	for l := ld.loopEnd; l < ld.numLayers; l++ {
		slot := mtlLoopedLogicalSlot(l, 0, ld.loopStart, ld.loopEnd, ld.passes)
		ld.slots[slot].visit++
	}
	ld.pos++
}

// PrefillLoopedTokensGPU advances a batch of prompt embed rows through the
// Metal looped body without running the vocabulary head or downloading logits.
func (m *RecurrentMoEResident) PrefillLoopedTokensGPU(embedRows [][]float32, maxPass int) error {
	if m == nil || m.looped == nil {
		return fmt.Errorf("looped Metal device is not initialized")
	}
	if len(embedRows) == 0 {
		return nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed || m.ctx == nil {
		return fmt.Errorf("Metal RecurrentMoE resident workspace is closed")
	}
	ld := m.looped
	if ld.layersLoaded != ld.numLayers {
		return fmt.Errorf("looped device has %d of %d layers loaded", ld.layersLoaded, ld.numLayers)
	}
	for _, row := range embedRows {
		if len(row) != ld.hidden {
			return fmt.Errorf("looped embed row has %d values, want %d", len(row), ld.hidden)
		}
	}
	effectivePasses := ld.passes
	if maxPass > 0 && maxPass < effectivePasses {
		effectivePasses = maxPass
	}
	if effectivePasses < 1 {
		effectivePasses = 1
	}
	if err := ld.ensureScratchLocked(); err != nil {
		return err
	}
	for _, row := range embedRows {
		m.ops = m.ops[:0]
		m.useRes = m.useRes[:0]
		m.useWritable = m.useWritable[:0]
		copy(ld.embedBuf.f32Slice(ld.hidden), row)
		if err := ld.forwardLoopedBodyLocked(effectivePasses); err != nil {
			m.ops = m.ops[:0]
			return err
		}
		if _, err := m.execOpsLocked(); err != nil {
			m.ops = m.ops[:0]
			return err
		}
		m.ops = m.ops[:0]
		ld.advanceHostCountersLocked(effectivePasses)
	}
	return nil
}

// VerifyLoopedDraftGPU advances candidate draft inputs through the full Metal
// model, runs the batched Q4 vocabulary head ONCE using hardware
// simdgroup_half8x8 MMA when eligible, writes greedy next-token predictions,
// and returns a rewind closure restoring pre-verify state.
func (m *RecurrentMoEResident) VerifyLoopedDraftGPU(embedRows [][]float32, predictions []int32) (func() error, error) {
	n := len(embedRows)
	if n < 2 || n > backend.MaxLoopedVerifyTokens || len(predictions) != n {
		return nil, fmt.Errorf("invalid looped verification block: %d inputs and %d outputs", n, len(predictions))
	}
	if m == nil || m.looped == nil {
		return nil, fmt.Errorf("looped Metal device is not initialized")
	}
	snap, err := m.SnapshotLoopedStateGPU()
	if err != nil {
		return nil, err
	}
	rewind := func() error { return m.RestoreLoopedStateGPU(snap) }

	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed || m.ctx == nil {
		return rewind, fmt.Errorf("Metal RecurrentMoE resident workspace is closed")
	}
	ld := m.looped
	if ld.layersLoaded != ld.numLayers {
		return rewind, fmt.Errorf("looped device has %d of %d layers loaded", ld.layersLoaded, ld.numLayers)
	}
	if m.vocabBuf == nil || m.vocabRows <= 0 {
		return rewind, fmt.Errorf("looped verification requires a loaded Q4 vocabulary head")
	}
	if ld.vocabRows > 0 && ld.vocabRows != m.vocabRows {
		return rewind, fmt.Errorf("looped vocab rows %d do not match vocabulary head %d", ld.vocabRows, m.vocabRows)
	}
	for _, row := range embedRows {
		if len(row) != ld.hidden {
			return rewind, fmt.Errorf("looped embed row has %d values, want %d", len(row), ld.hidden)
		}
	}
	if err := ld.ensureScratchLocked(); err != nil {
		return rewind, err
	}
	vocabRows := m.vocabRows
	xBatch, err := ld.allocFloats(n * ld.hidden)
	if err != nil {
		return rewind, err
	}
	defer m.freeBufLocked(xBatch)
	logitsBatch, err := ld.allocFloats(n * vocabRows)
	if err != nil {
		return rewind, err
	}
	defer m.freeBufLocked(logitsBatch)

	effectivePasses := max(1, ld.passes)
	for t, row := range embedRows {
		m.ops = m.ops[:0]
		m.useRes = m.useRes[:0]
		m.useWritable = m.useWritable[:0]
		copy(ld.embedBuf.f32Slice(ld.hidden), row)
		if err := ld.forwardLoopedBodyLocked(effectivePasses); err != nil {
			m.ops = m.ops[:0]
			return rewind, err
		}
		if _, err := m.execOpsLocked(); err != nil {
			m.ops = m.ops[:0]
			return rewind, err
		}
		m.ops = m.ops[:0]
		copy(xBatch.f32Slice((t+1)*ld.hidden)[t*ld.hidden:], ld.normBuf.f32Slice(ld.hidden))
		ld.advanceHostCountersLocked(effectivePasses)
	}

	// Batched Q4 vocab projection: use hardware simdgroup_half8x8 MMA when cols%64==0.
	usedMMA := false
	if ld.hidden%64 == 0 && os.Getenv("EOS_LOOPED_NO_MMA") != "1" {
		if mma, merr := getLoopedMetalMMA(); merr == nil {
			if _, rerr := mma.run(m.vocabBuf.ptr, xBatch.ptr, logitsBatch.ptr, nil, vocabRows, ld.hidden, n, 0); rerr == nil {
				usedMMA = true
			}
		}
	}
	if !usedMMA {
		for t := 0; t < n; t++ {
			m.ops = m.ops[:0]
			m.useRes = m.useRes[:0]
			m.useWritable = m.useWritable[:0]
			copy(ld.normBuf.f32Slice(ld.hidden), xBatch.f32Slice((t+1)*ld.hidden)[t*ld.hidden:])
			m.appendQ4MatVecLocked(m.vocabBuf, ld.normBuf, ld.logits, vocabRows, ld.hidden, 1, 0, 0, 0)
			m.appendBarrierLocked()
			if _, err := m.execOpsLocked(); err != nil {
				m.ops = m.ops[:0]
				return rewind, err
			}
			m.ops = m.ops[:0]
			copy(logitsBatch.f32Slice((t+1)*vocabRows)[t*vocabRows:], ld.logits.f32Slice(vocabRows))
		}
	}

	// Apply optional LoRA + softcap + exact argmax per row (zero-copy unified memory).
	if ld.logits == nil || ld.logits.bytes < 4*vocabRows {
		b, aerr := ld.allocFloats(vocabRows)
		if aerr != nil {
			return rewind, aerr
		}
		ld.logits = b
	}
	allLogits := logitsBatch.f32Slice(n * vocabRows)
	for t := 0; t < n; t++ {
		rowLogits := allLogits[t*vocabRows : (t+1)*vocabRows]
		if ld.findLoRA(-1, backend.MoETargetVocabHead) != nil || ld.finalSoftcap > 0 {
			m.ops = m.ops[:0]
			m.useRes = m.useRes[:0]
			m.useWritable = m.useWritable[:0]
			copy(ld.normBuf.f32Slice(ld.hidden), xBatch.f32Slice((t+1)*ld.hidden)[t*ld.hidden:])
			copy(ld.logits.f32Slice(vocabRows), rowLogits)
			if err := ld.applyLoRA(-1, backend.MoETargetVocabHead, ld.normBuf, ld.logits, ld.hidden, vocabRows); err != nil {
				m.ops = m.ops[:0]
				return rewind, err
			}
			if ld.finalSoftcap > 0 {
				if err := ld.launchSoftcap(ld.logits, vocabRows, ld.finalSoftcap); err != nil {
					m.ops = m.ops[:0]
					return rewind, err
				}
			}
			if _, err := m.execOpsLocked(); err != nil {
				m.ops = m.ops[:0]
				return rewind, err
			}
			m.ops = m.ops[:0]
			rowLogits = ld.logits.f32Slice(vocabRows)
		}
		predictions[t] = loopedHostArgmaxMetal(rowLogits)
	}
	return rewind, nil
}

func mtlLoopedEntryBytesMetal(ld *mtlLoopedDeviceState, s *mtlLoopedSlot) int {
	if ld.kvFormat == 1 {
		return s.kvDim/2 + s.kvHeads*4 + s.kvDim/2 + s.kvHeads*4
	}
	return 2 * s.kvDim * 4
}

func mtlLoopedConvSectionBytesMetal(ld *mtlLoopedDeviceState) int {
	n := 0
	for i := range ld.slots {
		s := &ld.slots[i]
		n += 4 * mtlLoopedConvFloats(s.kvDim, s.histS, ld.hidden, s.histC)
	}
	return n
}

// Captures recurrent looped state.
func (m *RecurrentMoEResident) SnapshotLoopedStateGPU() (*backend.LoopedMoEStateSnapshot, error) {
	if m == nil || m.looped == nil {
		return nil, fmt.Errorf("looped Metal device is not initialized")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed || m.ctx == nil {
		return nil, fmt.Errorf("Metal RecurrentMoE resident workspace is closed")
	}
	ld := m.looped
	tails := make([]int, len(ld.slots))
	perVisit := 0
	for i := range ld.slots {
		s := &ld.slots[i]
		tails[i] = min(s.visit, s.maxLen)
		perVisit += mtlLoopedEntryBytesMetal(ld, s)
	}
	convBytes := mtlLoopedConvSectionBytesMetal(ld)
	entryBytesFor := func() int {
		n := 0
		for i := range ld.slots {
			n += tails[i] * (mtlLoopedEntryBytesMetal(ld, &ld.slots[i]) + 8)
		}
		return n
	}
	if est := convBytes + entryBytesFor(); est > loopedSnapshotMaxBytesMetal && perVisit > 0 {
		tailCap := loopedSnapshotMaxBytesMetal / perVisit
		if tailCap < 1 {
			tailCap = 1
		}
		for i := range tails {
			tails[i] = min(tails[i], tailCap)
		}
	}
	var buf bytes.Buffer
	buf.WriteString(loopedSnapshotMagicMetal)
	put := func(v uint32) { _ = binary.Write(&buf, binary.LittleEndian, v) }
	put(loopedSnapshotVersionMetal)
	put(uint32(ld.pos))
	put(uint32(len(ld.slots)))
	put(uint32(ld.kvFormat))
	put(uint32(ld.hidden))
	appendF32s := func(b *mtlBuf, off, n int) {
		if b == nil || n <= 0 {
			return
		}
		src := b.f32Slice(off + n)[off:]
		tmp := make([]byte, 4*n)
		for i, v := range src {
			binary.LittleEndian.PutUint32(tmp[4*i:], math.Float32bits(v))
		}
		buf.Write(tmp)
	}
	appendBytes := func(b *mtlBuf, off, n int) {
		if b == nil || n <= 0 {
			return
		}
		buf.Write(mtlBufByteSlice(b, off+n)[off : off+n])
	}
	for i := range ld.slots {
		s := &ld.slots[i]
		parts := []struct {
			b      *mtlBuf
			floats int
		}{
			{s.kConv, s.kvDim * s.histS}, {s.vConv, s.kvDim * s.histS},
			{s.postAttnConv, ld.hidden * s.histC}, {s.postMLPConv, ld.hidden * s.histC},
		}
		for _, part := range parts {
			appendF32s(part.b, 0, part.floats)
		}
	}
	for i := range ld.slots {
		put(uint32(ld.slots[i].visit))
		put(uint32(tails[i]))
	}
	for i := range ld.slots {
		s := &ld.slots[i]
		for seq := s.visit - tails[i]; seq < s.visit; seq++ {
			ring := seq % s.maxLen
			put(uint32(s.ringPos[ring]))
			put(uint32(seq))
			if ld.kvFormat == 1 {
				packed := s.kvDim / 2
				appendBytes(s.kCache, ring*packed, packed)
				appendF32s(s.kScales, ring*s.kvHeads, s.kvHeads)
				appendBytes(s.vCache, ring*packed, packed)
				appendF32s(s.vScales, ring*s.kvHeads, s.kvHeads)
			} else {
				appendF32s(s.kCache, ring*s.kvDim, s.kvDim)
				appendF32s(s.vCache, ring*s.kvDim, s.kvDim)
			}
		}
	}
	return &backend.LoopedMoEStateSnapshot{Pos: ld.pos, Data: buf.Bytes()}, nil
}

// Restores recurrent looped state.
func (m *RecurrentMoEResident) RestoreLoopedStateGPU(snap *backend.LoopedMoEStateSnapshot) error {
	if m == nil || m.looped == nil {
		return fmt.Errorf("looped Metal device is not initialized")
	}
	if snap == nil {
		return fmt.Errorf("looped snapshot is nil")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed || m.ctx == nil {
		return fmt.Errorf("Metal RecurrentMoE resident workspace is closed")
	}
	ld := m.looped
	data := snap.Data
	off := 0
	need := func(n int) error {
		if n < 0 || off+n > len(data) {
			return fmt.Errorf("looped snapshot is truncated")
		}
		return nil
	}
	u32 := func() (uint32, error) {
		if err := need(4); err != nil {
			return 0, err
		}
		v := binary.LittleEndian.Uint32(data[off:])
		off += 4
		return v, nil
	}
	if err := need(4); err != nil {
		return err
	}
	if string(data[off:off+4]) != loopedSnapshotMagicMetal {
		return fmt.Errorf("looped snapshot has invalid magic")
	}
	off += 4
	ver, err := u32()
	if err != nil {
		return err
	}
	if ver != loopedSnapshotVersionMetal {
		return fmt.Errorf("looped snapshot version %d is unsupported", ver)
	}
	posU, err := u32()
	if err != nil {
		return err
	}
	numSlots, err := u32()
	if err != nil {
		return err
	}
	kvFmt, err := u32()
	if err != nil {
		return err
	}
	hid, err := u32()
	if err != nil {
		return err
	}
	if int(numSlots) != len(ld.slots) || int(kvFmt) != ld.kvFormat || int(hid) != ld.hidden {
		return fmt.Errorf("looped snapshot does not match device state")
	}
	if snap.Pos != int(posU) {
		return fmt.Errorf("looped snapshot position %d does not match header %d", snap.Pos, posU)
	}
	convStart := off
	if err := need(mtlLoopedConvSectionBytesMetal(ld)); err != nil {
		return err
	}
	off += mtlLoopedConvSectionBytesMetal(ld)
	visits := make([]int, len(ld.slots))
	tails := make([]int, len(ld.slots))
	for i := range ld.slots {
		v, err := u32()
		if err != nil {
			return err
		}
		t, err := u32()
		if err != nil {
			return err
		}
		visits[i], tails[i] = int(v), int(t)
		if tails[i] < 0 || tails[i] > min(visits[i], ld.slots[i].maxLen) {
			return fmt.Errorf("looped snapshot tail for slot %d is invalid", i)
		}
	}
	entriesStart := off
	for i := range ld.slots {
		if err := need(tails[i] * (mtlLoopedEntryBytesMetal(ld, &ld.slots[i]) + 8)); err != nil {
			return err
		}
		off += tails[i] * (mtlLoopedEntryBytesMetal(ld, &ld.slots[i]) + 8)
	}
	if off != len(data) {
		return fmt.Errorf("looped snapshot has %d trailing bytes", len(data)-off)
	}
	readF32s := func(dst *mtlBuf, off int, n int, src []byte) {
		if dst == nil || n <= 0 {
			return
		}
		s := dst.f32Slice(off + n)[off:]
		for i := range s {
			s[i] = math.Float32frombits(binary.LittleEndian.Uint32(src[4*i:]))
		}
	}
	coff := convStart
	for i := range ld.slots {
		s := &ld.slots[i]
		parts := []struct {
			b      *mtlBuf
			floats int
		}{
			{s.kConv, s.kvDim * s.histS}, {s.vConv, s.kvDim * s.histS},
			{s.postAttnConv, ld.hidden * s.histC}, {s.postMLPConv, ld.hidden * s.histC},
		}
		for _, part := range parts {
			if part.floats <= 0 {
				continue
			}
			readF32s(part.b, 0, part.floats, data[coff:coff+part.floats*4])
			coff += part.floats * 4
		}
	}
	for i := range ld.slots {
		ld.zeroSlotKV(&ld.slots[i])
	}
	eoff := entriesStart
	for i := range ld.slots {
		s := &ld.slots[i]
		for t := 0; t < tails[i]; t++ {
			entryPos := int32(binary.LittleEndian.Uint32(data[eoff:]))
			seq := int(binary.LittleEndian.Uint32(data[eoff+4:]))
			eoff += 8
			ring := seq % s.maxLen
			if ld.kvFormat == 1 {
				packed := s.kvDim / 2
				copy(mtlBufByteSlice(s.kCache, s.cacheWords*4)[ring*packed:ring*packed+packed], data[eoff:eoff+packed])
				eoff += packed
				readF32s(s.kScales, ring*s.kvHeads, s.kvHeads, data[eoff:eoff+s.kvHeads*4])
				eoff += s.kvHeads * 4
				copy(mtlBufByteSlice(s.vCache, s.cacheWords*4)[ring*packed:ring*packed+packed], data[eoff:eoff+packed])
				eoff += packed
				readF32s(s.vScales, ring*s.kvHeads, s.kvHeads, data[eoff:eoff+s.kvHeads*4])
				eoff += s.kvHeads * 4
			} else {
				readF32s(s.kCache, ring*s.kvDim, s.kvDim, data[eoff:eoff+s.kvDim*4])
				eoff += s.kvDim * 4
				readF32s(s.vCache, ring*s.kvDim, s.kvDim, data[eoff:eoff+s.kvDim*4])
				eoff += s.kvDim * 4
			}
			if s.posCache != nil && s.maxLen > 0 {
				s.posCache.i32Slice(s.maxLen)[ring] = entryPos
			}
			s.ringPos[ring] = entryPos
		}
		s.visit = visits[i]
	}
	ld.pos = snap.Pos
	ld.blockCount = 0
	return nil
}

// Reports training accelerator name.
func (m *RecurrentMoEResident) TrainBackendName() string {
	if m == nil {
		return "cpu"
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if !m.closed && m.ctx != nil {
		return "metal"
	}
	return "cpu"
}

func loopedTrainValidateShapes(batch, inDim, outDim, rank int) (bool, error) {
	if batch < 0 || inDim < 0 || outDim < 0 || rank < 0 {
		return false, fmt.Errorf("looped LoRA shapes must be non-negative: batch=%d in=%d out=%d rank=%d", batch, inDim, outDim, rank)
	}
	if batch == 0 || inDim == 0 || outDim == 0 || rank == 0 {
		return true, nil
	}
	return false, nil
}

func loopedLoRAForwardCPU(x, a, b, dst []float32, batch, inDim, outDim, rank int, scale float32) {
	for bi := 0; bi < batch; bi++ {
		xRow := x[bi*inDim : bi*inDim+inDim]
		for o := 0; o < outDim; o++ {
			acc := float32(0)
			for r := 0; r < rank; r++ {
				h := float32(0)
				aRow := a[r*inDim : r*inDim+inDim]
				for i := 0; i < inDim; i++ {
					h += aRow[i] * xRow[i]
				}
				acc += b[o*rank+r] * h
			}
			dst[bi*outDim+o] += scale * acc
		}
	}
}

func loopedLoRABackwardCPU(x, dy, a, b, dA, dB, dx []float32, batch, inDim, outDim, rank int, scale float32) {
	h := make([]float32, rank)
	dh := make([]float32, rank)
	for bi := 0; bi < batch; bi++ {
		xRow := x[bi*inDim : bi*inDim+inDim]
		dyRow := dy[bi*outDim : bi*outDim+outDim]
		for r := 0; r < rank; r++ {
			acc := float32(0)
			aRow := a[r*inDim : r*inDim+inDim]
			for i := 0; i < inDim; i++ {
				acc += aRow[i] * xRow[i]
			}
			h[r] = acc
		}
		if len(dB) > 0 {
			for o := 0; o < outDim; o++ {
				for r := 0; r < rank; r++ {
					dB[o*rank+r] += scale * dyRow[o] * h[r]
				}
			}
		}
		for r := 0; r < rank; r++ {
			acc := float32(0)
			for o := 0; o < outDim; o++ {
				acc += dyRow[o] * b[o*rank+r]
			}
			dh[r] = scale * acc
		}
		if len(dA) > 0 {
			for r := 0; r < rank; r++ {
				for i := 0; i < inDim; i++ {
					dA[r*inDim+i] += dh[r] * xRow[i]
				}
			}
		}
		if len(dx) > 0 {
			for i := 0; i < inDim; i++ {
				acc := float32(0)
				for r := 0; r < rank; r++ {
					acc += dh[r] * a[r*inDim+i]
				}
				dx[bi*inDim+i] += acc
			}
		}
	}
}

func loopedAdamWStepCPU(param, grad, mState, vState []float32, lr, beta1, beta2, eps, weightDecay, bc1, bc2 float32) {
	for i := range param {
		g := grad[i]
		mi := beta1*mState[i] + (1-beta1)*g
		vi := beta2*vState[i] + (1-beta2)*g*g
		mState[i] = mi
		vState[i] = vi
		mhat := mi / bc1
		vhat := vi / bc2
		denom := float32(math.Sqrt(float64(vhat))) + eps
		adapt := float32(0)
		if denom > 0 {
			adapt = mhat / denom
		}
		param[i] -= lr * (adapt + weightDecay*param[i])
	}
}

func loopedAdamWBiasCorrections(beta1, beta2 float32, step int) (float32, float32) {
	bc1 := float32(1 - math.Pow(float64(beta1), float64(step)))
	bc2 := float32(1 - math.Pow(float64(beta2), float64(step)))
	if !(bc1 > 0) {
		bc1 = 1
	}
	if !(bc2 > 0) {
		bc2 = 1
	}
	return bc1, bc2
}

func loopedCrossEntropyKLBackward(logits, baseLogits []float32, targets []int32, mask []uint8, lambdaKL float32, dLogits []float32) (float64, float64, int, error) {
	tokens := len(targets)
	if tokens == 0 {
		return 0, 0, 0, nil
	}
	if len(logits) == 0 || len(logits)%tokens != 0 {
		return 0, 0, 0, fmt.Errorf("looped CE/KL logits %d not divisible by tokens %d", len(logits), tokens)
	}
	vocab := len(logits) / tokens
	if vocab <= 0 {
		return 0, 0, 0, fmt.Errorf("looped CE/KL vocab must be positive")
	}
	if len(baseLogits) != 0 && len(baseLogits) != len(logits) {
		return 0, 0, 0, fmt.Errorf("looped CE/KL base logits %d, want %d", len(baseLogits), len(logits))
	}
	if len(dLogits) != 0 && len(dLogits) != len(logits) {
		return 0, 0, 0, fmt.Errorf("looped CE/KL dLogits %d, want %d", len(dLogits), len(logits))
	}
	if len(mask) != 0 && len(mask) != tokens {
		return 0, 0, 0, fmt.Errorf("looped CE/KL mask %d, want %d", len(mask), tokens)
	}
	hasTeacher := len(baseLogits) != 0
	lam := float64(lambdaKL)
	for i := range dLogits {
		dLogits[i] = 0
	}
	probs := make([]float64, vocab)
	var qprobs []float64
	if hasTeacher {
		qprobs = make([]float64, vocab)
	}
	var ceSum, klSum float64
	valid := 0
	for t := 0; t < tokens; t++ {
		if len(mask) != 0 && mask[t] == 0 {
			continue
		}
		target := targets[t]
		if target < 0 || int(target) >= vocab {
			return 0, 0, 0, fmt.Errorf("looped CE/KL target %d out of range for vocab %d", target, vocab)
		}
		row := logits[t*vocab : t*vocab+vocab]
		mx := float64(row[0])
		for _, v := range row[1:] {
			if float64(v) > mx {
				mx = float64(v)
			}
		}
		var sumExp float64
		for i, v := range row {
			e := math.Exp(float64(v) - mx)
			probs[i] = e
			sumExp += e
		}
		lse := mx + math.Log(sumExp)
		for i := range probs {
			probs[i] /= sumExp
		}
		ceSum += lse - float64(row[target])
		if hasTeacher {
			brow := baseLogits[t*vocab : t*vocab+vocab]
			bmx := float64(brow[0])
			for _, v := range brow[1:] {
				if float64(v) > bmx {
					bmx = float64(v)
				}
			}
			var bSum float64
			for i, v := range brow {
				e := math.Exp(float64(v) - bmx)
				qprobs[i] = e
				bSum += e
			}
			blse := bmx + math.Log(bSum)
			for i := range qprobs {
				qprobs[i] /= bSum
				logq := float64(brow[i]) - blse
				logp := float64(row[i]) - lse
				klSum += qprobs[i] * (logq - logp)
			}
		}
		if len(dLogits) != 0 {
			for i := range probs {
				g := probs[i]
				if int32(i) == target {
					g--
				}
				if hasTeacher {
					g += lam * (probs[i] - qprobs[i])
				}
				dLogits[t*vocab+i] = float32(g)
			}
		}
		valid++
	}
	if valid == 0 {
		return 0, 0, 0, nil
	}
	if len(dLogits) != 0 {
		inv := float32(1.0 / float64(valid))
		for i := range dLogits {
			dLogits[i] *= inv
		}
	}
	return ceSum / float64(valid), klSum / float64(valid), valid, nil
}

func (m *RecurrentMoEResident) mtlLoopedTrainReadyLocked() bool {
	return m != nil && !m.closed && m.ctx != nil && m.looped != nil
}

func (m *RecurrentMoEResident) mtlLoopedTrainBufLocked(n int) (*mtlBuf, error) {
	return m.allocSharedLocked(4*max(n, 1), nil)
}

func (m *RecurrentMoEResident) mtlLoopedTrainExecLocked() error {
	_, err := m.execOpsLocked()
	m.ops = m.ops[:0]
	return err
}

func (m *RecurrentMoEResident) mtlLoopedTrainResetOpsLocked() {
	m.ops = m.ops[:0]
	m.useRes = m.useRes[:0]
	m.useWritable = m.useWritable[:0]
}

// Accumulates low-rank forward output.
func (m *RecurrentMoEResident) LoRAForwardBatch(x, a, b, dst []float32, batch, inDim, outDim, rank int, scale float32) error {
	noop, err := loopedTrainValidateShapes(batch, inDim, outDim, rank)
	if err != nil || noop {
		return err
	}
	needX, needA, needB, needDst := batch*inDim, rank*inDim, outDim*rank, batch*outDim
	if len(x) < needX || len(a) < needA || len(b) < needB || len(dst) < needDst {
		return fmt.Errorf("looped LoRA forward slices too short: x=%d/%d a=%d/%d b=%d/%d dst=%d/%d",
			len(x), needX, len(a), needA, len(b), needB, len(dst), needDst)
	}
	if !m.mtlLoopedTrainReadyLocked() {
		loopedLoRAForwardCPU(x, a, b, dst, batch, inDim, outDim, rank, scale)
		return nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if !m.mtlLoopedTrainReadyLocked() {
		loopedLoRAForwardCPU(x, a, b, dst, batch, inDim, outDim, rank, scale)
		return nil
	}
	xBuf, err := m.mtlLoopedTrainBufLocked(needX)
	if err != nil {
		return err
	}
	defer m.freeBufLocked(xBuf)
	aBuf, err := m.mtlLoopedTrainBufLocked(needA)
	if err != nil {
		return err
	}
	defer m.freeBufLocked(aBuf)
	bBuf, err := m.mtlLoopedTrainBufLocked(needB)
	if err != nil {
		return err
	}
	defer m.freeBufLocked(bBuf)
	dstBuf, err := m.mtlLoopedTrainBufLocked(needDst)
	if err != nil {
		return err
	}
	defer m.freeBufLocked(dstBuf)
	copy(xBuf.f32Slice(needX), x[:needX])
	copy(aBuf.f32Slice(needA), a[:needA])
	copy(bBuf.f32Slice(needB), b[:needB])
	copy(dstBuf.f32Slice(needDst), dst[:needDst])
	m.mtlLoopedTrainResetOpsLocked()
	p := mtlLoopedLoRABatchParams{uint32(batch), uint32(inDim), uint32(outDim), uint32(rank), scale}
	m.appendOpLocked(mtlPipeLoopedLoRAFwdBatch, outDim, batch, 128, []*mtlBuf{xBuf, aBuf, bBuf, dstBuf}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
	m.appendBarrierLocked()
	if err := m.mtlLoopedTrainExecLocked(); err != nil {
		return err
	}
	copy(dst[:needDst], dstBuf.f32Slice(needDst))
	return nil
}

// Accumulates low-rank gradients.
func (m *RecurrentMoEResident) LoRABackwardBatch(x, dy, a, b, dA, dB, dx []float32, batch, inDim, outDim, rank int, scale float32) error {
	noop, err := loopedTrainValidateShapes(batch, inDim, outDim, rank)
	if err != nil || noop {
		return err
	}
	needX, needDY, needA, needB := batch*inDim, batch*outDim, rank*inDim, outDim*rank
	needDA, needDB, needDX := rank*inDim, outDim*rank, batch*inDim
	if len(x) < needX || len(dy) < needDY || len(a) < needA || len(b) < needB {
		return fmt.Errorf("looped LoRA backward inputs too short: x=%d/%d dy=%d/%d a=%d/%d b=%d/%d",
			len(x), needX, len(dy), needDY, len(a), needA, len(b), needB)
	}
	if (len(dA) > 0 && len(dA) < needDA) || (len(dB) > 0 && len(dB) < needDB) || (len(dx) > 0 && len(dx) < needDX) {
		return fmt.Errorf("looped LoRA backward gradient slices too short: dA=%d/%d dB=%d/%d dx=%d/%d",
			len(dA), needDA, len(dB), needDB, len(dx), needDX)
	}
	if !m.mtlLoopedTrainReadyLocked() {
		loopedLoRABackwardCPU(x, dy, a, b, dA, dB, dx, batch, inDim, outDim, rank, scale)
		return nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if !m.mtlLoopedTrainReadyLocked() {
		loopedLoRABackwardCPU(x, dy, a, b, dA, dB, dx, batch, inDim, outDim, rank, scale)
		return nil
	}
	xBuf, err := m.mtlLoopedTrainBufLocked(needX)
	if err != nil {
		return err
	}
	defer m.freeBufLocked(xBuf)
	dyBuf, err := m.mtlLoopedTrainBufLocked(needDY)
	if err != nil {
		return err
	}
	defer m.freeBufLocked(dyBuf)
	aBuf, err := m.mtlLoopedTrainBufLocked(needA)
	if err != nil {
		return err
	}
	defer m.freeBufLocked(aBuf)
	bBuf, err := m.mtlLoopedTrainBufLocked(needB)
	if err != nil {
		return err
	}
	defer m.freeBufLocked(bBuf)
	copy(xBuf.f32Slice(needX), x[:needX])
	copy(dyBuf.f32Slice(needDY), dy[:needDY])
	copy(aBuf.f32Slice(needA), a[:needA])
	copy(bBuf.f32Slice(needB), b[:needB])
	p := mtlLoopedLoRABatchParams{uint32(batch), uint32(inDim), uint32(outDim), uint32(rank), scale}
	m.mtlLoopedTrainResetOpsLocked()
	var dABuf, dBBuf, dxBuf *mtlBuf
	if len(dA) > 0 {
		if dABuf, err = m.mtlLoopedTrainBufLocked(needDA); err != nil {
			return err
		}
		defer m.freeBufLocked(dABuf)
		copy(dABuf.f32Slice(needDA), dA[:needDA])
		m.appendOpLocked(mtlPipeLoopedLoRABwdDA, rank, inDim, 128, []*mtlBuf{xBuf, dyBuf, bBuf, dABuf}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
		m.appendBarrierLocked()
	}
	if len(dB) > 0 {
		if dBBuf, err = m.mtlLoopedTrainBufLocked(needDB); err != nil {
			return err
		}
		defer m.freeBufLocked(dBBuf)
		copy(dBBuf.f32Slice(needDB), dB[:needDB])
		m.appendOpLocked(mtlPipeLoopedLoRABwdDB, outDim, rank, 128, []*mtlBuf{xBuf, dyBuf, aBuf, dBBuf}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
		m.appendBarrierLocked()
	}
	if len(dx) > 0 {
		if dxBuf, err = m.mtlLoopedTrainBufLocked(needDX); err != nil {
			return err
		}
		defer m.freeBufLocked(dxBuf)
		copy(dxBuf.f32Slice(needDX), dx[:needDX])
		m.appendOpLocked(mtlPipeLoopedLoRABwdDX, inDim, batch, 128, []*mtlBuf{dyBuf, aBuf, bBuf, dxBuf}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
		m.appendBarrierLocked()
	}
	if err := m.mtlLoopedTrainExecLocked(); err != nil {
		return err
	}
	if dABuf != nil {
		copy(dA[:needDA], dABuf.f32Slice(needDA))
	}
	if dBBuf != nil {
		copy(dB[:needDB], dBBuf.f32Slice(needDB))
	}
	if dxBuf != nil {
		copy(dx[:needDX], dxBuf.f32Slice(needDX))
	}
	return nil
}

// Applies one optimizer step.
func (m *RecurrentMoEResident) AdamWUpdate(param, grad, mState, vState []float32, lr, beta1, beta2, eps, weightDecay float32, step int) error {
	if len(param) == 0 {
		return nil
	}
	if len(grad) != len(param) || len(mState) != len(param) || len(vState) != len(param) {
		return fmt.Errorf("looped AdamW slices must match: param=%d grad=%d m=%d v=%d", len(param), len(grad), len(mState), len(vState))
	}
	if step < 1 {
		step = 1
	}
	bc1, bc2 := loopedAdamWBiasCorrections(beta1, beta2, step)
	if !m.mtlLoopedTrainReadyLocked() {
		loopedAdamWStepCPU(param, grad, mState, vState, lr, beta1, beta2, eps, weightDecay, bc1, bc2)
		return nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if !m.mtlLoopedTrainReadyLocked() {
		loopedAdamWStepCPU(param, grad, mState, vState, lr, beta1, beta2, eps, weightDecay, bc1, bc2)
		return nil
	}
	n := len(param)
	paramBuf, err := m.mtlLoopedTrainBufLocked(n)
	if err != nil {
		return err
	}
	defer m.freeBufLocked(paramBuf)
	gradBuf, err := m.mtlLoopedTrainBufLocked(n)
	if err != nil {
		return err
	}
	defer m.freeBufLocked(gradBuf)
	mBuf, err := m.mtlLoopedTrainBufLocked(n)
	if err != nil {
		return err
	}
	defer m.freeBufLocked(mBuf)
	vBuf, err := m.mtlLoopedTrainBufLocked(n)
	if err != nil {
		return err
	}
	defer m.freeBufLocked(vBuf)
	copy(paramBuf.f32Slice(n), param)
	copy(gradBuf.f32Slice(n), grad)
	copy(mBuf.f32Slice(n), mState)
	copy(vBuf.f32Slice(n), vState)
	m.mtlLoopedTrainResetOpsLocked()
	p := mtlLoopedAdamWParams{uint32(n), lr, beta1, beta2, eps, weightDecay, bc1, bc2}
	m.appendOpLocked(mtlPipeLoopedAdamW, (n+255)/256, 1, 256, []*mtlBuf{paramBuf, gradBuf, mBuf, vBuf}, nil, unsafe.Pointer(&p), unsafe.Sizeof(p))
	m.appendBarrierLocked()
	if err := m.mtlLoopedTrainExecLocked(); err != nil {
		return err
	}
	copy(param, paramBuf.f32Slice(n))
	copy(mState, mBuf.f32Slice(n))
	copy(vState, vBuf.f32Slice(n))
	return nil
}

// Computes CE/KL losses gradients.
func (m *RecurrentMoEResident) CrossEntropyKLBackward(logits, baseLogits []float32, targets []int32, mask []uint8, lambdaKL float32, dLogits []float32) (float64, float64, int, error) {
	return loopedCrossEntropyKLBackward(logits, baseLogits, targets, mask, lambdaKL, dLogits)
}
