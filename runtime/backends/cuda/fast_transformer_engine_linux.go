//go:build linux && cgo

package cuda

/*
#cgo CFLAGS: -I/usr/local/cuda/include -I${SRCDIR}
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <cuda.h>
#include "eos_cuda_abi.h"

static char* eosFastEngDupCuError(const char* prefix, CUresult res) {
	const char* name = NULL;
	const char* detail = NULL;
	cuGetErrorName(res, &name);
	cuGetErrorString(res, &detail);
	if (name == NULL) name = "CU_UNKNOWN";
	if (detail == NULL) detail = "unknown";
	size_t n = strlen(prefix) + strlen(name) + strlen(detail) + 6;
	char* out = (char*)malloc(n);
	if (out == NULL) return NULL;
	snprintf(out, n, "%s: %s (%s)", prefix, name, detail);
	return out;
}

static int eosFastEngAllocDevice(EosCudaRuntime* rt, size_t bytes, CUdeviceptr* out, char** err) {
	CUresult res = cuCtxSetCurrent(rt->ctx);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuCtxSetCurrent", res);
		return 1;
	}
	res = cuMemAlloc(out, bytes);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuMemAlloc", res);
		return 1;
	}
	return 0;
}

static int eosFastEngAllocPinned(EosCudaRuntime* rt, size_t bytes, void** out, char** err) {
	CUresult res = cuCtxSetCurrent(rt->ctx);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuCtxSetCurrent", res);
		return 1;
	}
	res = cuMemAllocHost(out, bytes);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuMemAllocHost", res);
		return 1;
	}
	return 0;
}

static void eosFastEngFreePinned(EosCudaRuntime* rt, void* ptr) {
	if (ptr == NULL) return;
	if (rt != NULL && rt->ctx != NULL) {
		cuCtxSetCurrent(rt->ctx);
	}
	cuMemFreeHost(ptr);
}

static int eosFastEngStreamCreate(EosCudaRuntime* rt, CUstream* out, char** err) {
	CUresult res = cuCtxSetCurrent(rt->ctx);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuCtxSetCurrent", res);
		return 1;
	}
	res = cuStreamCreate(out, CU_STREAM_DEFAULT);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuStreamCreate", res);
		return 1;
	}
	return 0;
}

static void eosFastEngStreamDestroy(EosCudaRuntime* rt, CUstream stream) {
	if (stream == NULL) return;
	if (rt != NULL && rt->ctx != NULL) {
		cuCtxSetCurrent(rt->ctx);
	}
	cuStreamDestroy(stream);
}

static int eosFastEngEventCreate(EosCudaRuntime* rt, CUevent* out, char** err) {
	CUresult res = cuCtxSetCurrent(rt->ctx);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuCtxSetCurrent", res);
		return 1;
	}
	res = cuEventCreate(out, CU_EVENT_DISABLE_TIMING);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuEventCreate", res);
		return 1;
	}
	return 0;
}

static void eosFastEngEventDestroy(EosCudaRuntime* rt, CUevent ev) {
	if (ev == NULL) return;
	if (rt != NULL && rt->ctx != NULL) {
		cuCtxSetCurrent(rt->ctx);
	}
	cuEventDestroy(ev);
}

static int eosFastEngMemcpyHtoDAsync(EosCudaRuntime* rt, CUdeviceptr dst, const void* src, size_t bytes, CUstream stream, char** err) {
	CUresult res = cuCtxSetCurrent(rt->ctx);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuCtxSetCurrent", res);
		return 1;
	}
	res = cuMemcpyHtoDAsync(dst, src, bytes, stream);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuMemcpyHtoDAsync", res);
		return 1;
	}
	return 0;
}

static int eosFastEngMemcpyDtoHAsync(EosCudaRuntime* rt, void* dst, CUdeviceptr src, size_t bytes, CUstream stream, char** err) {
	CUresult res = cuCtxSetCurrent(rt->ctx);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuCtxSetCurrent", res);
		return 1;
	}
	res = cuMemcpyDtoHAsync(dst, src, bytes, stream);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuMemcpyDtoHAsync", res);
		return 1;
	}
	return 0;
}

static int eosFastEngMemcpyHtoD(EosCudaRuntime* rt, CUdeviceptr dst, const void* src, size_t bytes, char** err) {
	CUresult res = cuCtxSetCurrent(rt->ctx);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuCtxSetCurrent", res);
		return 1;
	}
	res = cuMemcpyHtoD(dst, src, bytes);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuMemcpyHtoD", res);
		return 1;
	}
	return 0;
}

static int eosFastEngMemcpyDtoH(EosCudaRuntime* rt, void* dst, CUdeviceptr src, size_t bytes, char** err) {
	CUresult res = cuCtxSetCurrent(rt->ctx);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuCtxSetCurrent", res);
		return 1;
	}
	res = cuMemcpyDtoH(dst, src, bytes);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuMemcpyDtoH", res);
		return 1;
	}
	return 0;
}

static int eosFastEngMemcpyDtoDAsync(EosCudaRuntime* rt, CUdeviceptr dst, CUdeviceptr src, size_t bytes, CUstream stream, char** err) {
	CUresult res = cuCtxSetCurrent(rt->ctx);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuCtxSetCurrent", res);
		return 1;
	}
	res = cuMemcpyDtoDAsync(dst, src, bytes, stream);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuMemcpyDtoDAsync", res);
		return 1;
	}
	return 0;
}

static int eosFastEngEventRecord(EosCudaRuntime* rt, CUevent ev, CUstream stream, char** err) {
	CUresult res = cuCtxSetCurrent(rt->ctx);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuCtxSetCurrent", res);
		return 1;
	}
	res = cuEventRecord(ev, stream);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuEventRecord", res);
		return 1;
	}
	return 0;
}

static int eosFastEngStreamWaitEvent(EosCudaRuntime* rt, CUstream stream, CUevent ev, char** err) {
	CUresult res = cuCtxSetCurrent(rt->ctx);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuCtxSetCurrent", res);
		return 1;
	}
	res = cuStreamWaitEvent(stream, ev, 0);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuStreamWaitEvent", res);
		return 1;
	}
	return 0;
}

static int eosFastEngStreamSynchronize(EosCudaRuntime* rt, CUstream stream, char** err) {
	CUresult res = cuCtxSetCurrent(rt->ctx);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuCtxSetCurrent", res);
		return 1;
	}
	res = cuStreamSynchronize(stream);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuStreamSynchronize", res);
		return 1;
	}
	return 0;
}

static int eosFastEngBeginCapture(EosCudaRuntime* rt, CUstream stream, char** err) {
	CUresult res = cuCtxSetCurrent(rt->ctx);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuCtxSetCurrent", res);
		return 1;
	}
	res = cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuStreamBeginCapture", res);
		return 1;
	}
	return 0;
}

static int eosFastEngEndCapture(EosCudaRuntime* rt, CUstream stream, CUgraph* outGraph, CUgraphExec* outExec, char** err) {
	CUresult res = cuCtxSetCurrent(rt->ctx);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuCtxSetCurrent", res);
		return 1;
	}
	CUgraph graph = NULL;
	res = cuStreamEndCapture(stream, &graph);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuStreamEndCapture", res);
		return 1;
	}
	CUgraphExec exec = NULL;
	res = cuGraphInstantiate(&exec, graph, 0);
	if (res != CUDA_SUCCESS) {
		cuGraphDestroy(graph);
		*err = eosFastEngDupCuError("cuGraphInstantiate", res);
		return 1;
	}
	*outGraph = graph;
	*outExec = exec;
	return 0;
}

static int eosFastEngLaunchGraph(EosCudaRuntime* rt, CUgraphExec exec, CUstream stream, char** err) {
	CUresult res = cuCtxSetCurrent(rt->ctx);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuCtxSetCurrent", res);
		return 1;
	}
	res = cuGraphLaunch(exec, stream);
	if (res != CUDA_SUCCESS) {
		*err = eosFastEngDupCuError("cuGraphLaunch", res);
		return 1;
	}
	return 0;
}

static void eosFastEngDestroyGraph(EosCudaRuntime* rt, CUgraph graph, CUgraphExec exec) {
	if (rt != NULL && rt->ctx != NULL) {
		cuCtxSetCurrent(rt->ctx);
	}
	if (exec != NULL) cuGraphExecDestroy(exec);
	if (graph != NULL) cuGraphDestroy(graph);
}
*/
import "C"

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"unsafe"
)

// FastTransformerConfig configures a unified encoder/decoder transformer engine.
type FastTransformerConfig struct {
	VocabSize               int
	MaxSeqLen               int
	MaxBatchSize            int
	ModelDim                int
	FFNDim                  int
	NumLayers               int
	NumQHeads               int
	NumKVHeads              int
	Causal                  bool
	UseRMSNorm              bool
	UseSwiGLU               bool
	UseBF16                 bool
	ActivationCheckpointing bool
	UseCUDAGraph            bool
	TieEmbeddings           bool
	NormEps                 float32
	RoPEBase                float32
	RoPEScale               float32
	LearningRate            float32
	WeightDecay             float32
	Beta1                   float32
	Beta2                   float32
	AdamEps                 float32
	MaxGradNorm             float32
	VocabChunkSize          int
	LoopStart               int
	LoopEnd                 int
	LoopPasses              int
	SlidingWindowSize       int
	GlobalLayerStride       int
	FinalLogitSoftcap       float32
	UseQKNorm               bool
	UseQ4Base               bool
	Q4GroupSize             int
	EmbeddingOnly           bool
	QATBits                 int
	QATGroupSize            int
	UseDocMask              bool
	LoRARank                int
	LoRAAlpha               float32
	LoRATargets             string
}

// LogicalLayers returns the number of logical transformer steps executed per forward pass.
func (c FastTransformerConfig) LogicalLayers() int {
	if c.NumLayers <= 0 {
		return 0
	}
	if c.LoopPasses <= 1 || c.LoopStart < 0 || c.LoopStart >= c.LoopEnd || c.LoopEnd > c.NumLayers {
		return c.NumLayers
	}
	return c.LoopStart + (c.LoopEnd-c.LoopStart)*c.LoopPasses + (c.NumLayers - c.LoopEnd)
}

// LogicalLayerSchedule returns the physical layer index executed at each logical step.
func (c FastTransformerConfig) LogicalLayerSchedule() []int {
	if c.NumLayers <= 0 {
		return nil
	}
	if c.LoopPasses <= 1 || c.LoopStart < 0 || c.LoopStart >= c.LoopEnd || c.LoopEnd > c.NumLayers {
		sched := make([]int, c.NumLayers)
		for i := 0; i < c.NumLayers; i++ {
			sched[i] = i
		}
		return sched
	}
	sched := make([]int, 0, c.LogicalLayers())
	for l := 0; l < c.LoopStart; l++ {
		sched = append(sched, l)
	}
	for p := 0; p < c.LoopPasses; p++ {
		for l := c.LoopStart; l < c.LoopEnd; l++ {
			sched = append(sched, l)
		}
	}
	for l := c.LoopEnd; l < c.NumLayers; l++ {
		sched = append(sched, l)
	}
	return sched
}

// WindowForLayer returns the sliding attention window size for logical layer logicalIdx (0 = full global attention).
func (c FastTransformerConfig) WindowForLayer(logicalIdx int) int {
	if c.SlidingWindowSize <= 0 {
		return 0
	}
	if c.GlobalLayerStride > 0 && (logicalIdx+1)%c.GlobalLayerStride == 0 {
		return 0
	}
	return c.SlidingWindowSize
}

// FastTransformerStepResult reports metrics from one training step.
type FastTransformerStepResult struct {
	Loss        float32
	Step        int
	GraphReplay bool
}

type fastParamRange struct {
	offset int // element offset in masterParams / gradSlab / bf16Params
	size   int // logical element count
}

type fastLayerParamRanges struct {
	wq      fastParamRange
	wk      fastParamRange
	wv      fastParamRange
	wo      fastParamRange
	wGateUp fastParamRange // SwiGLU [2*FFN, D]
	w1      fastParamRange // GELU [FFN, D]
	wDown   fastParamRange // [D, FFN]
	norm1W  fastParamRange
	norm1B  fastParamRange
	norm2W  fastParamRange
	norm2B  fastParamRange
	qNormW  fastParamRange // per-head QK-RMSNorm [headDim] (when UseQKNorm)
	kNormW  fastParamRange // per-head QK-RMSNorm [headDim] (when UseQKNorm)
}

type fastQ4ParamRange struct {
	dataOff    int
	scaleOff   int // float32 element offset
	rows       int
	cols       int
	dataBytes  int
	scaleElems int
}

type fastLayerQ4Ranges struct {
	wq      fastQ4ParamRange
	wk      fastQ4ParamRange
	wv      fastQ4ParamRange
	wo      fastQ4ParamRange
	wGateUp fastQ4ParamRange
	w1      fastQ4ParamRange
	wDown   fastQ4ParamRange
}

// FastQ4Weight holds row-major group-quantized Q4 weights for frozen-base QLoRA training.
type FastQ4Weight struct {
	Rows      int
	Cols      int
	GroupSize int
	Q4        []byte
	Scales    []float32
}

type fastLoRATargets struct {
	q    bool
	k    bool
	v    bool
	o    bool
	gate bool
	up   bool
	down bool
}

type fastLoRAPair struct {
	enabled bool
	a       fastParamRange // [rank, inDim]
	b       fastParamRange // [outDim, rank]
	inDim   int
	outDim  int
}

type fastLayerLoRARanges struct {
	q    fastLoRAPair
	k    fastLoRAPair
	v    fastLoRAPair
	o    fastLoRAPair
	gate fastLoRAPair
	up   fastLoRAPair
	down fastLoRAPair
}

type fastLayerActBufs struct {
	n1       C.CUdeviceptr
	qPreNorm C.CUdeviceptr
	kPreNorm C.CUdeviceptr
	invRmsQ  C.CUdeviceptr
	invRmsK  C.CUdeviceptr
	q        C.CUdeviceptr
	k        C.CUdeviceptr
	v        C.CUdeviceptr
	attnOut  C.CUdeviceptr
	hMid     C.CUdeviceptr
	n2       C.CUdeviceptr
	ffnPre   C.CUdeviceptr
	ffnAct   C.CUdeviceptr
	invRms1  C.CUdeviceptr
	mean1    C.CUdeviceptr
	invRms2  C.CUdeviceptr
	mean2    C.CUdeviceptr
	lse      C.CUdeviceptr
}

type fastGraphKey struct {
	batchSize int
	seqLen    int
}

type fastDistillGraphKey struct {
	batchSize int
	seqLen    int
	topK      int
	alphaBits uint32
}

type fastCapturedGraph struct {
	graph C.CUgraph
	exec  C.CUgraphExec
}

// FastTransformerEngine executes bidirectional encoders and causal GQA/SwiGLU decoders
// using cublasLt BF16/TF32 Tensor Cores, FlashAttention-2, static 4-slab memory,
// dual-stream pinned host prefetch, and optional CUDA Graph capture.
type FastTransformerEngine struct {
	cfg         FastTransformerConfig
	pedanticF32 bool
	headDim     int
	qDim    int
	kvDim   int

	rt      *deviceRuntime
	lt      *FastCublasLt
	kernels *FastKernels

	computeStream  C.CUstream
	transferStream C.CUstream
	transferEvent  C.CUevent

	// Static 4 device slabs.
	slabWeights     C.CUdeviceptr
	slabGrads       C.CUdeviceptr
	slabCheckpoints C.CUdeviceptr
	slabScratch     C.CUdeviceptr

	weightsBytes     int
	gradsBytes       int
	checkpointsBytes int
	scratchBytes     int

	// Parameter slab layout.
	totalParams int
	decayCutoff int
	paramMap    map[string]fastParamRange
	paramOrder  []string
	layerParams []fastLayerParamRanges
	tokEmbed    fastParamRange
	lmHead      fastParamRange
	finalNormW  fastParamRange
	finalNormB  fastParamRange
	schedule    []int

	// Slab 1 pointers.
	masterParams  C.CUdeviceptr
	mSlab         C.CUdeviceptr
	vSlab         C.CUdeviceptr
	bf16Params    C.CUdeviceptr
	qatF32Params  C.CUdeviceptr
	cosTable      C.CUdeviceptr
	sinTable      C.CUdeviceptr
	devStep       C.CUdeviceptr
	devInvCorr    C.CUdeviceptr
	devLR         C.CUdeviceptr
	devNormSq     C.CUdeviceptr
	devTokens     C.CUdeviceptr
	devTargets    C.CUdeviceptr
	devDocIDs     C.CUdeviceptr
	devLoss       C.CUdeviceptr
	devValidCount C.CUdeviceptr

	// Slab 2 pointer.
	gradSlab C.CUdeviceptr

	// Slab 3 pointers.
	layerIn      []C.CUdeviceptr
	finalPreNorm C.CUdeviceptr

	// Layer activation buffers (length 1 in Slab 4 if ActivationCheckpointing, else L in Slab 3).
	layerActs []fastLayerActBufs

	// Slab 4 scratch pointers.
	dH            C.CUdeviceptr
	dHNext        C.CUdeviceptr
	dN            C.CUdeviceptr
	dFfnAct       C.CUdeviceptr
	dFfnPre       C.CUdeviceptr
	dAttnOut      C.CUdeviceptr
	dRowScratch   C.CUdeviceptr
	dQF32         C.CUdeviceptr
	dKF32         C.CUdeviceptr
	dVF32         C.CUdeviceptr
	dQAct         C.CUdeviceptr
	dKAct         C.CUdeviceptr
	dVAct         C.CUdeviceptr
	finalNormOut  C.CUdeviceptr
	finalInvRms   C.CUdeviceptr
	finalMean     C.CUdeviceptr
	dFinalNormOut C.CUdeviceptr
	chunkLogits   C.CUdeviceptr
	ceRowMax      C.CUdeviceptr
	ceRowSumExp   C.CUdeviceptr
	ceTargetLogit C.CUdeviceptr

	// Pinned host staging buffers.
	pinnedTokens     unsafe.Pointer
	pinnedTargets    unsafe.Pointer
	pinnedDocIDs     unsafe.Pointer
	pinnedLoss       unsafe.Pointer
	pinnedValidCount unsafe.Pointer
	maxTokens        int

	// Lazy sparse teacher logit distillation buffers (allocated on first AccumulateGradientsDistill call).
	dTeacherIDs        C.CUdeviceptr
	dTeacherProbs      C.CUdeviceptr
	teacherBufElems    int
	pinnedTeacherIDs   unsafe.Pointer
	pinnedTeacherProbs unsafe.Pointer

	hasPrefetched   bool
	prefetchedBatch int
	prefetchedSeq   int

	stepCount     int
	graphs        map[fastGraphKey]*fastCapturedGraph
	accumGraphs   map[fastGraphKey]*fastCapturedGraph
	distillGraphs map[fastDistillGraphKey]*fastCapturedGraph

	// Frozen-base LoRA state (active when cfg.LoRARank > 0).
	loraTargets       fastLoRATargets
	slabLoRA          C.CUdeviceptr
	loraSlabBytes     int
	loraTotalParams   int // padded element count in LoRA slab
	loraLogicalParams int // exact unpadded LoRA parameter count
	loraParamMap      map[string]fastParamRange
	loraParamOrder    []string
	layerLoRAs        []fastLayerLoRARanges

	loraMaster C.CUdeviceptr
	loraM      C.CUdeviceptr
	loraV      C.CUdeviceptr
	loraGrad   C.CUdeviceptr
	loraBF16   C.CUdeviceptr

	// LoRA scratch buffers (allocated in slabScratch when cfg.LoRARank > 0).
	loraTmp     C.CUdeviceptr
	loraDTmp    C.CUdeviceptr
	loraHalfTmp C.CUdeviceptr
	dNormDummy  C.CUdeviceptr

	// Frozen Q4 base weight slabs (allocated when cfg.UseQ4Base).
	slabQ4Data   C.CUdeviceptr
	slabQ4Scales C.CUdeviceptr
	q4DataBytes  int
	q4ScaleElems int
	q4ParamMap   map[string]fastQ4ParamRange
	layerQ4s     []fastLayerQ4Ranges
	tokEmbedQ4   fastQ4ParamRange
	lmHeadQ4     fastQ4ParamRange
	dDequantW    C.CUdeviceptr
	dHiddenF32   C.CUdeviceptr
}

func parseLoRATargets(targets string) (fastLoRATargets, error) {
	t := strings.TrimSpace(targets)
	switch t {
	case "", "slim":
		return fastLoRATargets{q: true, v: true, o: true, down: true}, nil
	case "attn":
		return fastLoRATargets{q: true, k: true, v: true, o: true}, nil
	case "all":
		return fastLoRATargets{q: true, k: true, v: true, o: true, gate: true, up: true, down: true}, nil
	}
	var out fastLoRATargets
	for _, part := range strings.Split(t, ",") {
		name := strings.TrimSpace(part)
		switch name {
		case "q_proj":
			out.q = true
		case "k_proj":
			out.k = true
		case "v_proj":
			out.v = true
		case "o_proj":
			out.o = true
		case "gate_proj":
			out.gate = true
		case "up_proj":
			out.up = true
		case "down_proj":
			out.down = true
		default:
			return fastLoRATargets{}, fmt.Errorf("invalid LoRATargets entry %q", name)
		}
	}
	return out, nil
}

func alignUp(v, align int) int {
	return (v + align - 1) &^ (align - 1)
}

func normalizeFastConfig(cfg FastTransformerConfig) (FastTransformerConfig, error) {
	if cfg.VocabSize <= 0 {
		return cfg, fmt.Errorf("VocabSize must be > 0, got %d", cfg.VocabSize)
	}
	if cfg.MaxSeqLen <= 0 {
		return cfg, fmt.Errorf("MaxSeqLen must be > 0, got %d", cfg.MaxSeqLen)
	}
	if cfg.MaxBatchSize <= 0 {
		cfg.MaxBatchSize = 1
	}
	if cfg.ModelDim <= 0 || cfg.FFNDim <= 0 || cfg.NumLayers <= 0 || cfg.NumQHeads <= 0 {
		return cfg, fmt.Errorf("invalid model dims: D=%d FFN=%d L=%d QHeads=%d", cfg.ModelDim, cfg.FFNDim, cfg.NumLayers, cfg.NumQHeads)
	}
	if cfg.NumKVHeads <= 0 {
		cfg.NumKVHeads = cfg.NumQHeads
	}
	if cfg.ModelDim%cfg.NumQHeads != 0 {
		return cfg, fmt.Errorf("ModelDim %d must be divisible by NumQHeads %d", cfg.ModelDim, cfg.NumQHeads)
	}
	if cfg.NumQHeads%cfg.NumKVHeads != 0 {
		return cfg, fmt.Errorf("NumQHeads %d must be divisible by NumKVHeads %d", cfg.NumQHeads, cfg.NumKVHeads)
	}
	headDim := cfg.ModelDim / cfg.NumQHeads
	if headDim%2 != 0 || headDim > 256 {
		return cfg, fmt.Errorf("headDim %d must be even and <= 256", headDim)
	}
	if cfg.NormEps <= 0 {
		cfg.NormEps = 1e-5
	}
	if cfg.RoPEBase <= 0 {
		cfg.RoPEBase = 10000.0
	}
	if math.IsNaN(float64(cfg.RoPEScale)) || math.IsInf(float64(cfg.RoPEScale), 0) || cfg.RoPEScale < 0 {
		return cfg, fmt.Errorf("invalid RoPEScale %v", cfg.RoPEScale)
	}
	if cfg.RoPEScale == 0 {
		cfg.RoPEScale = 1.0
	}
	if cfg.LearningRate <= 0 {
		cfg.LearningRate = 1e-3
	}
	if cfg.Beta1 <= 0 {
		cfg.Beta1 = 0.9
	}
	if cfg.Beta2 <= 0 {
		cfg.Beta2 = 0.999
	}
	if cfg.AdamEps <= 0 {
		cfg.AdamEps = 1e-8
	}
	if cfg.VocabChunkSize <= 0 {
		cfg.VocabChunkSize = 2048
	}
	if cfg.VocabChunkSize > cfg.VocabSize {
		cfg.VocabChunkSize = cfg.VocabSize
	}
	if cfg.LoopPasses > 1 && (cfg.LoopStart < 0 || cfg.LoopStart >= cfg.LoopEnd || cfg.LoopEnd > cfg.NumLayers) {
		return cfg, fmt.Errorf("invalid loop range [%d, %d) for NumLayers=%d with LoopPasses=%d", cfg.LoopStart, cfg.LoopEnd, cfg.NumLayers, cfg.LoopPasses)
	}
	if cfg.SlidingWindowSize < 0 {
		return cfg, fmt.Errorf("SlidingWindowSize must be >= 0, got %d", cfg.SlidingWindowSize)
	}
	if cfg.GlobalLayerStride < 0 {
		return cfg, fmt.Errorf("GlobalLayerStride must be >= 0, got %d", cfg.GlobalLayerStride)
	}
	if cfg.FinalLogitSoftcap < 0 || math.IsNaN(float64(cfg.FinalLogitSoftcap)) || math.IsInf(float64(cfg.FinalLogitSoftcap), 0) {
		return cfg, fmt.Errorf("invalid FinalLogitSoftcap %v", cfg.FinalLogitSoftcap)
	}
	if cfg.QATBits != 0 && cfg.QATBits != 4 {
		return cfg, fmt.Errorf("unsupported QATBits %d (supported: 0 or 4)", cfg.QATBits)
	}
	if cfg.QATBits == 4 {
		if cfg.QATGroupSize <= 0 {
			cfg.QATGroupSize = 64
		}
		if cfg.QATGroupSize%32 != 0 {
			return cfg, fmt.Errorf("QATGroupSize %d must be divisible by 32", cfg.QATGroupSize)
		}
	}
	if cfg.LoRARank < 0 || cfg.LoRARank > 64 {
		return cfg, fmt.Errorf("LoRARank must be in [0, 64], got %d", cfg.LoRARank)
	}
	if cfg.LoRARank > 0 || strings.TrimSpace(cfg.LoRATargets) != "" {
		if _, err := parseLoRATargets(cfg.LoRATargets); err != nil {
			return cfg, err
		}
	}
	if cfg.LoRARank > 0 {
		if math.IsNaN(float64(cfg.LoRAAlpha)) || math.IsInf(float64(cfg.LoRAAlpha), 0) {
			return cfg, fmt.Errorf("invalid LoRAAlpha %v", cfg.LoRAAlpha)
		}
		if cfg.LoRAAlpha <= 0 {
			cfg.LoRAAlpha = float32(cfg.LoRARank) * 2
		}
	}
	if cfg.UseQ4Base {
		if cfg.LoRARank <= 0 {
			return cfg, fmt.Errorf("UseQ4Base requires LoRARank > 0")
		}
		if cfg.Q4GroupSize <= 0 {
			cfg.Q4GroupSize = 64
		}
	}
	return cfg, nil
}

// NewFastTransformerEngine allocates static 4-slab GPU memory, compiles NVRTC kernels,
// initializes cublasLt, and precomputes RoPE cos/sin tables.
func NewFastTransformerEngine(cfg FastTransformerConfig) (*FastTransformerEngine, error) {
	cfg, err := normalizeFastConfig(cfg)
	if err != nil {
		return nil, err
	}
	rt, err := newDeviceRuntime()
	if err != nil {
		return nil, err
	}
	if rt == nil {
		return nil, fmt.Errorf("cuda runtime unavailable")
	}
	if cfg.UseBF16 && rt.ptr != nil && rt.ptr.major < 8 {
		fmt.Fprintf(os.Stderr, "[eos] GPU SM %d.%d < 8.0 (BF16 unsupported); falling back to FP32 compute\n", rt.ptr.major, rt.ptr.minor)
		cfg.UseBF16 = false
	}

	lt, err := NewFastCublasLt(rt)
	if err != nil {
		rt.close()
		return nil, err
	}
	kernels, err := NewFastKernels(rt)
	if err != nil {
		lt.Close()
		rt.close()
		return nil, err
	}

	var loraTargets fastLoRATargets
	if cfg.LoRARank > 0 {
		loraTargets, err = parseLoRATargets(cfg.LoRATargets)
		if err != nil {
			kernels.Close()
			lt.Close()
			rt.close()
			return nil, err
		}
	}

	e := &FastTransformerEngine{
		cfg:           cfg,
		headDim:       cfg.ModelDim / cfg.NumQHeads,
		qDim:          cfg.ModelDim,
		kvDim:         cfg.NumKVHeads * (cfg.ModelDim / cfg.NumQHeads),
		rt:            rt,
		lt:            lt,
		kernels:       kernels,
		computeStream: rt.ptr.stream,
		paramMap:      make(map[string]fastParamRange),
		loraTargets:   loraTargets,
		loraParamMap:  make(map[string]fastParamRange),
		schedule:      cfg.LogicalLayerSchedule(),
		graphs:        make(map[fastGraphKey]*fastCapturedGraph),
		accumGraphs:   make(map[fastGraphKey]*fastCapturedGraph),
		distillGraphs: make(map[fastDistillGraphKey]*fastCapturedGraph),
		maxTokens:     cfg.MaxBatchSize * cfg.MaxSeqLen,
	}

	var errStr *C.char
	if C.eosFastEngStreamCreate(rt.ptr, &e.transferStream, &errStr) != 0 {
		e.Close()
		return nil, cStringError(errStr)
	}
	if C.eosFastEngEventCreate(rt.ptr, &e.transferEvent, &errStr) != 0 {
		e.Close()
		return nil, cStringError(errStr)
	}

	if err := e.buildLayoutAndAllocate(); err != nil {
		e.Close()
		return nil, err
	}
	if err := e.initParametersAndTables(); err != nil {
		e.Close()
		return nil, err
	}
	return e, nil
}

func (e *FastTransformerEngine) allocParam(name string, elems int) fastParamRange {
	r := fastParamRange{offset: e.totalParams, size: elems}
	e.paramMap[name] = r
	e.paramOrder = append(e.paramOrder, name)
	// Pad element offset to 128 elements so every tensor starts at >=256-byte alignment in BF16 and >=512-byte in FP32.
	e.totalParams += alignUp(elems, 128)
	return r
}

func (e *FastTransformerEngine) allocLoRAParam(name string, elems int) fastParamRange {
	r := fastParamRange{offset: e.loraTotalParams, size: elems}
	e.loraParamMap[name] = r
	e.loraParamOrder = append(e.loraParamOrder, name)
	e.loraTotalParams += alignUp(elems, 128)
	e.loraLogicalParams += elems
	return r
}

func (e *FastTransformerEngine) allocDeviceBytes(bytes int) (C.CUdeviceptr, error) {
	var ptr C.CUdeviceptr
	var errStr *C.char
	if C.eosFastEngAllocDevice(e.rt.ptr, C.size_t(bytes), &ptr, &errStr) != 0 {
		return 0, cStringError(errStr)
	}
	return ptr, nil
}

func (e *FastTransformerEngine) allocQ4Param(name string, rows, cols int) fastQ4ParamRange {
	if e.q4ParamMap == nil {
		e.q4ParamMap = make(map[string]fastQ4ParamRange)
	}
	bytesPerRow := (cols + 1) / 2
	groupsPerRow := (cols + e.cfg.Q4GroupSize - 1) / e.cfg.Q4GroupSize
	dataBytes := rows * bytesPerRow
	scaleElems := rows * groupsPerRow
	r := fastQ4ParamRange{
		dataOff:    e.q4DataBytes,
		scaleOff:   e.q4ScaleElems,
		rows:       rows,
		cols:       cols,
		dataBytes:  dataBytes,
		scaleElems: scaleElems,
	}
	e.q4ParamMap[name] = r
	e.q4DataBytes = alignUp(e.q4DataBytes+dataBytes, 256)
	e.q4ScaleElems = alignUp(e.q4ScaleElems+scaleElems, 128)
	return r
}

func (e *FastTransformerEngine) buildLayoutAndAllocate() error {
	cfg := e.cfg
	d := cfg.ModelDim
	ffn := cfg.FFNDim

	e.layerParams = make([]fastLayerParamRanges, cfg.NumLayers)
	if cfg.UseQ4Base {
		e.layerQ4s = make([]fastLayerQ4Ranges, cfg.NumLayers)
		for l := 0; l < cfg.NumLayers; l++ {
			lq := &e.layerQ4s[l]
			lq.wq = e.allocQ4Param(fmt.Sprintf("layer.%d.wq", l), e.qDim, d)
			lq.wk = e.allocQ4Param(fmt.Sprintf("layer.%d.wk", l), e.kvDim, d)
			lq.wv = e.allocQ4Param(fmt.Sprintf("layer.%d.wv", l), e.kvDim, d)
			lq.wo = e.allocQ4Param(fmt.Sprintf("layer.%d.wo", l), d, e.qDim)
			if cfg.UseSwiGLU {
				lq.wGateUp = e.allocQ4Param(fmt.Sprintf("layer.%d.wgate_up", l), 2*ffn, d)
			} else {
				lq.w1 = e.allocQ4Param(fmt.Sprintf("layer.%d.w1", l), ffn, d)
			}
			lq.wDown = e.allocQ4Param(fmt.Sprintf("layer.%d.wdown", l), d, ffn)
		}
		e.tokEmbedQ4 = e.allocQ4Param("tok_embed", cfg.VocabSize, d)
		if cfg.TieEmbeddings {
			e.lmHeadQ4 = e.tokEmbedQ4
		} else if !cfg.EmbeddingOnly {
			e.lmHeadQ4 = e.allocQ4Param("lm_head", cfg.VocabSize, d)
		}
		e.decayCutoff = 0
	} else {
		for l := 0; l < cfg.NumLayers; l++ {
			lp := &e.layerParams[l]
			lp.wq = e.allocParam(fmt.Sprintf("layer.%d.wq", l), e.qDim*d)
			lp.wk = e.allocParam(fmt.Sprintf("layer.%d.wk", l), e.kvDim*d)
			lp.wv = e.allocParam(fmt.Sprintf("layer.%d.wv", l), e.kvDim*d)
			lp.wo = e.allocParam(fmt.Sprintf("layer.%d.wo", l), d*e.qDim)
			if cfg.UseSwiGLU {
				lp.wGateUp = e.allocParam(fmt.Sprintf("layer.%d.wgate_up", l), 2*ffn*d)
			} else {
				lp.w1 = e.allocParam(fmt.Sprintf("layer.%d.w1", l), ffn*d)
			}
			lp.wDown = e.allocParam(fmt.Sprintf("layer.%d.wdown", l), d*ffn)
		}
		e.tokEmbed = e.allocParam("tok_embed", cfg.VocabSize*d)
		if cfg.TieEmbeddings {
			e.lmHead = e.tokEmbed
		} else if !cfg.EmbeddingOnly {
			e.lmHead = e.allocParam("lm_head", cfg.VocabSize*d)
		}
		e.decayCutoff = e.totalParams
	}

	for l := 0; l < cfg.NumLayers; l++ {
		lp := &e.layerParams[l]
		lp.norm1W = e.allocParam(fmt.Sprintf("layer.%d.norm1_w", l), d)
		if !cfg.UseRMSNorm {
			lp.norm1B = e.allocParam(fmt.Sprintf("layer.%d.norm1_b", l), d)
		}
		lp.norm2W = e.allocParam(fmt.Sprintf("layer.%d.norm2_w", l), d)
		if !cfg.UseRMSNorm {
			lp.norm2B = e.allocParam(fmt.Sprintf("layer.%d.norm2_b", l), d)
		}
		if cfg.UseQKNorm {
			lp.qNormW = e.allocParam(fmt.Sprintf("layer.%d.q_norm", l), e.headDim)
			lp.kNormW = e.allocParam(fmt.Sprintf("layer.%d.k_norm", l), e.headDim)
		}
	}
	e.finalNormW = e.allocParam("final_norm_w", d)
	if !cfg.UseRMSNorm {
		e.finalNormB = e.allocParam("final_norm_b", d)
	}

	actElemBytes := 4
	if cfg.UseBF16 {
		actElemBytes = 2
	}
	maxN := e.maxTokens
	halfDim := e.headDim / 2
	ropeElems := cfg.MaxSeqLen * halfDim
	lseElems := cfg.MaxBatchSize * cfg.NumQHeads * cfg.MaxSeqLen

	// Slab 1: Weights / Master / Moments / Static Tables & Scalar State.
	// In frozen-base LoRA mode (cfg.LoRARank > 0), skip base mSlab/vSlab (and base masterParams in BF16 mode).
	isLoRA := cfg.LoRARank > 0
	wOff := 0
	allocW := func(bytes int) int {
		off := alignUp(wOff, 256)
		wOff = off + alignUp(bytes, 256)
		return off
	}
	masterOff := -1
	mOff := -1
	vOff := -1
	bf16Off := -1
	qatF32Off := -1
	if isLoRA {
		if cfg.UseBF16 {
			bf16Off = allocW(e.totalParams * 2)
		} else {
			masterOff = allocW(e.totalParams * 4)
		}
	} else {
		masterOff = allocW(e.totalParams * 4)
		mOff = allocW(e.totalParams * 4)
		vOff = allocW(e.totalParams * 4)
		if cfg.UseBF16 {
			bf16Off = allocW(e.totalParams * 2)
		} else if cfg.QATBits == 4 {
			qatF32Off = allocW(e.totalParams * 4)
		}
	}
	cosOff := allocW(ropeElems * 4)
	sinOff := allocW(ropeElems * 4)
	stepOff := allocW(4)
	invCorrOff := allocW(8)
	lrOff := allocW(4)
	normSqOff := allocW(4)
	tokensOff := allocW(maxN * 4)
	targetsOff := allocW(maxN * 4)
	docIDsOff := -1
	if cfg.UseDocMask {
		docIDsOff = allocW(maxN * 4)
	}
	lossOff := allocW(4)
	validCntOff := allocW(4)
	baseWeightsBytes := alignUp(wOff, 256)

	var err error
	e.slabWeights, err = e.allocDeviceBytes(baseWeightsBytes)
	if err != nil {
		return fmt.Errorf("alloc slabWeights (%d bytes): %w", baseWeightsBytes, err)
	}
	if masterOff >= 0 {
		e.masterParams = e.slabWeights + C.CUdeviceptr(masterOff)
	}
	if mOff >= 0 {
		e.mSlab = e.slabWeights + C.CUdeviceptr(mOff)
	}
	if vOff >= 0 {
		e.vSlab = e.slabWeights + C.CUdeviceptr(vOff)
	}
	if bf16Off >= 0 {
		e.bf16Params = e.slabWeights + C.CUdeviceptr(bf16Off)
	}
	if qatF32Off >= 0 {
		e.qatF32Params = e.slabWeights + C.CUdeviceptr(qatF32Off)
	}
	e.cosTable = e.slabWeights + C.CUdeviceptr(cosOff)
	e.sinTable = e.slabWeights + C.CUdeviceptr(sinOff)
	e.devStep = e.slabWeights + C.CUdeviceptr(stepOff)
	e.devInvCorr = e.slabWeights + C.CUdeviceptr(invCorrOff)
	e.devLR = e.slabWeights + C.CUdeviceptr(lrOff)
	e.devNormSq = e.slabWeights + C.CUdeviceptr(normSqOff)
	e.devTokens = e.slabWeights + C.CUdeviceptr(tokensOff)
	e.devTargets = e.slabWeights + C.CUdeviceptr(targetsOff)
	if docIDsOff >= 0 {
		e.devDocIDs = e.slabWeights + C.CUdeviceptr(docIDsOff)
	}
	e.devLoss = e.slabWeights + C.CUdeviceptr(lossOff)
	e.devValidCount = e.slabWeights + C.CUdeviceptr(validCntOff)

	// Slab 2: Contiguous Gradient Slab (FP32) — skipped in frozen-base LoRA mode.
	if isLoRA {
		e.gradsBytes = 0
		e.gradSlab = 0
		e.layerLoRAs = make([]fastLayerLoRARanges, cfg.NumLayers)
		addLoRA := func(l int, modName string, inDim, outDim int) fastLoRAPair {
			a := e.allocLoRAParam(fmt.Sprintf("layer.%d.%s.lora_A", l, modName), cfg.LoRARank*inDim)
			b := e.allocLoRAParam(fmt.Sprintf("layer.%d.%s.lora_B", l, modName), outDim*cfg.LoRARank)
			return fastLoRAPair{enabled: true, a: a, b: b, inDim: inDim, outDim: outDim}
		}
		for l := 0; l < cfg.NumLayers; l++ {
			ll := &e.layerLoRAs[l]
			if e.loraTargets.q {
				ll.q = addLoRA(l, "q_proj", d, e.qDim)
			}
			if e.loraTargets.k {
				ll.k = addLoRA(l, "k_proj", d, e.kvDim)
			}
			if e.loraTargets.v {
				ll.v = addLoRA(l, "v_proj", d, e.kvDim)
			}
			if e.loraTargets.o {
				ll.o = addLoRA(l, "o_proj", e.qDim, d)
			}
			if e.loraTargets.gate {
				ll.gate = addLoRA(l, "gate_proj", d, ffn)
			}
			if cfg.UseSwiGLU && e.loraTargets.up {
				ll.up = addLoRA(l, "up_proj", d, ffn)
			}
			if e.loraTargets.down {
				ll.down = addLoRA(l, "down_proj", ffn, d)
			}
		}

		lOff := 0
		allocL := func(bytes int) int {
			off := alignUp(lOff, 256)
			lOff = off + alignUp(bytes, 256)
			return off
		}
		loraMasterOff := allocL(e.loraTotalParams * 4)
		loraMOff := allocL(e.loraTotalParams * 4)
		loraVOff := allocL(e.loraTotalParams * 4)
		loraGradOff := allocL(e.loraTotalParams * 4)
		loraBF16Off := -1
		if cfg.UseBF16 {
			loraBF16Off = allocL(e.loraTotalParams * 2)
		}
		e.loraSlabBytes = alignUp(lOff, 256)
		e.slabLoRA, err = e.allocDeviceBytes(e.loraSlabBytes)
		if err != nil {
			return fmt.Errorf("alloc slabLoRA (%d bytes): %w", e.loraSlabBytes, err)
		}
		e.loraMaster = e.slabLoRA + C.CUdeviceptr(loraMasterOff)
		e.loraM = e.slabLoRA + C.CUdeviceptr(loraMOff)
		e.loraV = e.slabLoRA + C.CUdeviceptr(loraVOff)
		e.loraGrad = e.slabLoRA + C.CUdeviceptr(loraGradOff)
		if loraBF16Off >= 0 {
			e.loraBF16 = e.slabLoRA + C.CUdeviceptr(loraBF16Off)
		}
		e.weightsBytes = baseWeightsBytes + e.loraSlabBytes
	} else {
		e.weightsBytes = baseWeightsBytes
		e.gradsBytes = alignUp(e.totalParams*4, 256)
		e.slabGrads, err = e.allocDeviceBytes(e.gradsBytes)
		if err != nil {
			return fmt.Errorf("alloc slabGrads (%d bytes): %w", e.gradsBytes, err)
		}
		e.gradSlab = e.slabGrads
	}
	if cfg.UseQ4Base {
		if e.q4DataBytes > 0 {
			e.slabQ4Data, err = e.allocDeviceBytes(e.q4DataBytes)
			if err != nil {
				return fmt.Errorf("alloc slabQ4Data (%d bytes): %w", e.q4DataBytes, err)
			}
			e.weightsBytes += e.q4DataBytes
		}
		if e.q4ScaleElems > 0 {
			scaleBytes := alignUp(e.q4ScaleElems*4, 256)
			e.slabQ4Scales, err = e.allocDeviceBytes(scaleBytes)
			if err != nil {
				return fmt.Errorf("alloc slabQ4Scales (%d bytes): %w", scaleBytes, err)
			}
			e.weightsBytes += scaleBytes
		}
	}

	// Helper for allocating layer activation structs inside a slab.
	ffnPreCols := ffn
	if cfg.UseSwiGLU {
		ffnPreCols = 2 * ffn
	}
	allocLayerActs := func(allocFn func(int) int, basePtr *C.CUdeviceptr) fastLayerActBufs {
		bufs := fastLayerActBufs{
			n1:      C.CUdeviceptr(allocFn(maxN * d * actElemBytes)),
			q:       C.CUdeviceptr(allocFn(maxN * e.qDim * actElemBytes)),
			k:       C.CUdeviceptr(allocFn(maxN * e.kvDim * actElemBytes)),
			v:       C.CUdeviceptr(allocFn(maxN * e.kvDim * actElemBytes)),
			attnOut: C.CUdeviceptr(allocFn(maxN * e.qDim * actElemBytes)),
			hMid:    C.CUdeviceptr(allocFn(maxN * d * actElemBytes)),
			n2:      C.CUdeviceptr(allocFn(maxN * d * actElemBytes)),
			ffnPre:  C.CUdeviceptr(allocFn(maxN * ffnPreCols * actElemBytes)),
			ffnAct:  C.CUdeviceptr(allocFn(maxN * ffn * actElemBytes)),
			invRms1: C.CUdeviceptr(allocFn(maxN * 4)),
			mean1:   C.CUdeviceptr(allocFn(maxN * 4)),
			invRms2: C.CUdeviceptr(allocFn(maxN * 4)),
			mean2:   C.CUdeviceptr(allocFn(maxN * 4)),
			lse:     C.CUdeviceptr(allocFn(lseElems * 4)),
		}
		if cfg.UseQKNorm {
			bufs.qPreNorm = C.CUdeviceptr(allocFn(maxN * e.qDim * actElemBytes))
			bufs.kPreNorm = C.CUdeviceptr(allocFn(maxN * e.kvDim * actElemBytes))
			bufs.invRmsQ = C.CUdeviceptr(allocFn(maxN * cfg.NumQHeads * 4))
			bufs.invRmsK = C.CUdeviceptr(allocFn(maxN * cfg.NumKVHeads * 4))
		}
		return bufs
	}
	resolveLayerActs := func(base C.CUdeviceptr, rel fastLayerActBufs) fastLayerActBufs {
		out := fastLayerActBufs{
			n1:      base + rel.n1,
			q:       base + rel.q,
			k:       base + rel.k,
			v:       base + rel.v,
			attnOut: base + rel.attnOut,
			hMid:    base + rel.hMid,
			n2:      base + rel.n2,
			ffnPre:  base + rel.ffnPre,
			ffnAct:  base + rel.ffnAct,
			invRms1: base + rel.invRms1,
			mean1:   base + rel.mean1,
			invRms2: base + rel.invRms2,
			mean2:   base + rel.mean2,
			lse:     base + rel.lse,
		}
		if cfg.UseQKNorm {
			out.qPreNorm = base + rel.qPreNorm
			out.kPreNorm = base + rel.kPreNorm
			out.invRmsQ = base + rel.invRmsQ
			out.invRmsK = base + rel.invRmsK
		}
		return out
	}

	// Slab 3: Layer-Input Checkpoints (plus per-layer acts if !ActivationCheckpointing).
	// Allocated per logical step so looped physical layers preserve distinct depth activations.
	logicalLayers := len(e.schedule)
	cOff := 0
	allocC := func(bytes int) int {
		off := alignUp(cOff, 256)
		cOff = off + alignUp(bytes, 256)
		return off
	}
	layerInOffs := make([]int, logicalLayers)
	for l := 0; l < logicalLayers; l++ {
		layerInOffs[l] = allocC(maxN * d * actElemBytes)
	}
	finalPreNormOff := allocC(maxN * d * actElemBytes)

	var ckptActRels []fastLayerActBufs
	if !cfg.ActivationCheckpointing {
		ckptActRels = make([]fastLayerActBufs, logicalLayers)
		for l := 0; l < logicalLayers; l++ {
			ckptActRels[l] = allocLayerActs(allocC, nil)
		}
	}
	e.checkpointsBytes = alignUp(cOff, 256)
	e.slabCheckpoints, err = e.allocDeviceBytes(e.checkpointsBytes)
	if err != nil {
		return fmt.Errorf("alloc slabCheckpoints (%d bytes): %w", e.checkpointsBytes, err)
	}
	e.layerIn = make([]C.CUdeviceptr, logicalLayers)
	for l := 0; l < logicalLayers; l++ {
		e.layerIn[l] = e.slabCheckpoints + C.CUdeviceptr(layerInOffs[l])
	}
	e.finalPreNorm = e.slabCheckpoints + C.CUdeviceptr(finalPreNormOff)

	// Slab 4: Shared Layer Scratch & Backward Buffers.
	sOff := 0
	allocS := func(bytes int) int {
		off := alignUp(sOff, 256)
		sOff = off + alignUp(bytes, 256)
		return off
	}
	var scratchActRel fastLayerActBufs
	if cfg.ActivationCheckpointing {
		scratchActRel = allocLayerActs(allocS, nil)
	}
	dHOff := allocS(maxN * d * actElemBytes)
	dHNextOff := allocS(maxN * d * actElemBytes)
	dNOff := allocS(maxN * d * actElemBytes)
	dFfnActOff := allocS(maxN * ffn * actElemBytes)
	dFfnPreOff := allocS(maxN * ffnPreCols * actElemBytes)
	dAttnOutOff := allocS(maxN * e.qDim * actElemBytes)
	dRowOff := allocS(lseElems * 4)
	dQF32Off := allocS(maxN * e.qDim * 4)
	dKF32Off := allocS(maxN * e.kvDim * 4)
	dVF32Off := allocS(maxN * e.kvDim * 4)
	dQActOff, dKActOff, dVActOff := dQF32Off, dKF32Off, dVF32Off
	if cfg.UseBF16 {
		dQActOff = allocS(maxN * e.qDim * 2)
		dKActOff = allocS(maxN * e.kvDim * 2)
		dVActOff = allocS(maxN * e.kvDim * 2)
	}
	finalNormOutOff := allocS(maxN * d * actElemBytes)
	finalInvRmsOff := allocS(maxN * 4)
	finalMeanOff := allocS(maxN * 4)
	dFinalNormOutOff := allocS(maxN * d * actElemBytes)
	chunkLogitsOff := -1
	ceRowMaxOff := -1
	ceRowSumExpOff := -1
	ceTargetLogitOff := -1
	if !cfg.EmbeddingOnly {
		chunkLogitsOff = allocS(maxN * cfg.VocabChunkSize * actElemBytes)
		ceRowMaxOff = allocS(maxN * 4)
		ceRowSumExpOff = allocS(maxN * 4)
		ceTargetLogitOff = allocS(maxN * 4)
	}
	dDequantWOff := -1
	if cfg.UseQ4Base {
		maxLinearElems := e.qDim * d
		if e.kvDim*d > maxLinearElems {
			maxLinearElems = e.kvDim * d
		}
		ffnMul := 1
		if cfg.UseSwiGLU {
			ffnMul = 2
		}
		if ffnMul*ffn*d > maxLinearElems {
			maxLinearElems = ffnMul * ffn * d
		}
		if d*ffn > maxLinearElems {
			maxLinearElems = d * ffn
		}
		if !cfg.TieEmbeddings && !cfg.EmbeddingOnly && cfg.VocabSize*d > maxLinearElems {
			maxLinearElems = cfg.VocabSize * d
		}
		dDequantWOff = allocS(maxLinearElems * actElemBytes)
	}
	dHiddenF32Off := -1
	if cfg.UseBF16 && e.qDim < d {
		dHiddenF32Off = allocS(maxN * d * 4)
	}
	loraTmpOff := -1
	loraDTmpOff := -1
	loraHalfTmpOff := -1
	dNormDummyOff := -1
	if isLoRA {
		loraTmpOff = allocS(maxN * cfg.LoRARank * actElemBytes)
		loraDTmpOff = allocS(maxN * cfg.LoRARank * actElemBytes)
		if cfg.UseSwiGLU && (e.loraTargets.gate || e.loraTargets.up) {
			loraHalfTmpOff = allocS(maxN * ffn * actElemBytes)
		}
		normDummyElems := d
		if normDummyElems < 256 {
			normDummyElems = 256
		}
		dNormDummyOff = allocS(normDummyElems * 4)
	}

	e.scratchBytes = alignUp(sOff, 256)
	e.slabScratch, err = e.allocDeviceBytes(e.scratchBytes)
	if err != nil {
		return fmt.Errorf("alloc slabScratch (%d bytes): %w", e.scratchBytes, err)
	}

	if cfg.ActivationCheckpointing {
		e.layerActs = []fastLayerActBufs{resolveLayerActs(e.slabScratch, scratchActRel)}
	} else {
		e.layerActs = make([]fastLayerActBufs, logicalLayers)
		for l := 0; l < logicalLayers; l++ {
			e.layerActs[l] = resolveLayerActs(e.slabCheckpoints, ckptActRels[l])
		}
	}

	e.dH = e.slabScratch + C.CUdeviceptr(dHOff)
	e.dHNext = e.slabScratch + C.CUdeviceptr(dHNextOff)
	e.dN = e.slabScratch + C.CUdeviceptr(dNOff)
	e.dFfnAct = e.slabScratch + C.CUdeviceptr(dFfnActOff)
	e.dFfnPre = e.slabScratch + C.CUdeviceptr(dFfnPreOff)
	e.dAttnOut = e.slabScratch + C.CUdeviceptr(dAttnOutOff)
	e.dRowScratch = e.slabScratch + C.CUdeviceptr(dRowOff)
	e.dQF32 = e.slabScratch + C.CUdeviceptr(dQF32Off)
	e.dKF32 = e.slabScratch + C.CUdeviceptr(dKF32Off)
	e.dVF32 = e.slabScratch + C.CUdeviceptr(dVF32Off)
	e.dQAct = e.slabScratch + C.CUdeviceptr(dQActOff)
	e.dKAct = e.slabScratch + C.CUdeviceptr(dKActOff)
	e.dVAct = e.slabScratch + C.CUdeviceptr(dVActOff)
	e.finalNormOut = e.slabScratch + C.CUdeviceptr(finalNormOutOff)
	e.finalInvRms = e.slabScratch + C.CUdeviceptr(finalInvRmsOff)
	e.finalMean = e.slabScratch + C.CUdeviceptr(finalMeanOff)
	e.dFinalNormOut = e.slabScratch + C.CUdeviceptr(dFinalNormOutOff)
	if chunkLogitsOff >= 0 {
		e.chunkLogits = e.slabScratch + C.CUdeviceptr(chunkLogitsOff)
		e.ceRowMax = e.slabScratch + C.CUdeviceptr(ceRowMaxOff)
		e.ceRowSumExp = e.slabScratch + C.CUdeviceptr(ceRowSumExpOff)
		e.ceTargetLogit = e.slabScratch + C.CUdeviceptr(ceTargetLogitOff)
	}
	if dDequantWOff >= 0 {
		e.dDequantW = e.slabScratch + C.CUdeviceptr(dDequantWOff)
	}
	if dHiddenF32Off >= 0 {
		e.dHiddenF32 = e.slabScratch + C.CUdeviceptr(dHiddenF32Off)
	}
	if loraTmpOff >= 0 {
		e.loraTmp = e.slabScratch + C.CUdeviceptr(loraTmpOff)
	}
	if loraDTmpOff >= 0 {
		e.loraDTmp = e.slabScratch + C.CUdeviceptr(loraDTmpOff)
	}
	if loraHalfTmpOff >= 0 {
		e.loraHalfTmp = e.slabScratch + C.CUdeviceptr(loraHalfTmpOff)
	}
	if dNormDummyOff >= 0 {
		e.dNormDummy = e.slabScratch + C.CUdeviceptr(dNormDummyOff)
	}

	// Pinned host staging buffers.
	var errStr *C.char
	if C.eosFastEngAllocPinned(e.rt.ptr, C.size_t(maxN*4), &e.pinnedTokens, &errStr) != 0 {
		return cStringError(errStr)
	}
	if C.eosFastEngAllocPinned(e.rt.ptr, C.size_t(maxN*4), &e.pinnedTargets, &errStr) != 0 {
		return cStringError(errStr)
	}
	if cfg.UseDocMask {
		if C.eosFastEngAllocPinned(e.rt.ptr, C.size_t(maxN*4), &e.pinnedDocIDs, &errStr) != 0 {
			return cStringError(errStr)
		}
	}
	if C.eosFastEngAllocPinned(e.rt.ptr, C.size_t(4), &e.pinnedLoss, &errStr) != 0 {
		return cStringError(errStr)
	}
	if C.eosFastEngAllocPinned(e.rt.ptr, C.size_t(4), &e.pinnedValidCount, &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (e *FastTransformerEngine) initParametersAndTables() error {
	cfg := e.cfg
	rng := rand.New(rand.NewSource(42))

	logicalLayers := len(e.schedule)
	if logicalLayers < 1 {
		logicalLayers = cfg.NumLayers
	}
	stdProj := 0.02
	stdOut := 0.02 / math.Sqrt(2.0*float64(logicalLayers))

	if e.masterParams == 0 && e.bf16Params != 0 {
		bf16Host := make([]uint16, e.totalParams)
		initNormalBF16 := func(r fastParamRange, std float64) {
			for i := 0; i < r.size; i++ {
				bf16Host[r.offset+i] = f32ToBF16Host(float32(rng.NormFloat64() * std))
			}
		}
		initOnesBF16 := func(r fastParamRange) {
			one := f32ToBF16Host(1.0)
			for i := 0; i < r.size; i++ {
				bf16Host[r.offset+i] = one
			}
		}
		for l := 0; l < cfg.NumLayers; l++ {
			lp := &e.layerParams[l]
			if !cfg.UseQ4Base {
				initNormalBF16(lp.wq, stdProj)
				initNormalBF16(lp.wk, stdProj)
				initNormalBF16(lp.wv, stdProj)
				initNormalBF16(lp.wo, stdOut)
				if cfg.UseSwiGLU {
					initNormalBF16(lp.wGateUp, stdProj)
				} else {
					initNormalBF16(lp.w1, stdProj)
				}
				initNormalBF16(lp.wDown, stdOut)
			}
			initOnesBF16(lp.norm1W)
			initOnesBF16(lp.norm2W)
			if cfg.UseQKNorm {
				initOnesBF16(lp.qNormW)
				initOnesBF16(lp.kNormW)
			}
		}
		if !cfg.UseQ4Base {
			initNormalBF16(e.tokEmbed, 0.02)
			if !cfg.TieEmbeddings && !cfg.EmbeddingOnly {
				initNormalBF16(e.lmHead, 0.02)
			}
		}
		initOnesBF16(e.finalNormW)
		if err := e.copyUint16ToDevice(e.bf16Params, bf16Host); err != nil {
			return err
		}
	} else {
		params := make([]float32, e.totalParams)
		initNormal := func(r fastParamRange, std float64) {
			for i := 0; i < r.size; i++ {
				params[r.offset+i] = float32(rng.NormFloat64() * std)
			}
		}
		initOnes := func(r fastParamRange) {
			for i := 0; i < r.size; i++ {
				params[r.offset+i] = 1.0
			}
		}
		for l := 0; l < cfg.NumLayers; l++ {
			lp := &e.layerParams[l]
			if !cfg.UseQ4Base {
				initNormal(lp.wq, stdProj)
				initNormal(lp.wk, stdProj)
				initNormal(lp.wv, stdProj)
				initNormal(lp.wo, stdOut)
				if cfg.UseSwiGLU {
					initNormal(lp.wGateUp, stdProj)
				} else {
					initNormal(lp.w1, stdProj)
				}
				initNormal(lp.wDown, stdOut)
			}
			initOnes(lp.norm1W)
			initOnes(lp.norm2W)
			if cfg.UseQKNorm {
				initOnes(lp.qNormW)
				initOnes(lp.kNormW)
			}
		}
		if !cfg.UseQ4Base {
			initNormal(e.tokEmbed, 0.02)
			if !cfg.TieEmbeddings && !cfg.EmbeddingOnly {
				initNormal(e.lmHead, 0.02)
			}
		}
		initOnes(e.finalNormW)
		if err := e.WriteMasterParams(params); err != nil {
			return err
		}
	}

	// Zero optimizer moments, step counter, and grad slab (or initialize LoRA adapters).
	cs := uintptr(unsafe.Pointer(e.computeStream))
	if cfg.LoRARank > 0 {
		if err := e.ResetLoRA(42); err != nil {
			return err
		}
	} else {
		if err := e.kernels.ZeroF32(cs, uint64(e.mSlab), e.totalParams); err != nil {
			return err
		}
		if err := e.kernels.ZeroF32(cs, uint64(e.vSlab), e.totalParams); err != nil {
			return err
		}
		if err := e.kernels.ZeroF32(cs, uint64(e.gradSlab), e.totalParams); err != nil {
			return err
		}
		if err := e.kernels.ZeroF32(cs, uint64(e.devStep), 1); err != nil {
			return err
		}
		if err := e.rt.copyFloat32ToBuffer(e.devInvCorr, []float32{1.0, 1.0}); err != nil {
			return err
		}
	}
	if cfg.UseDocMask {
		if err := e.kernels.ZeroF32(cs, uint64(e.devDocIDs), e.maxTokens); err != nil {
			return err
		}
	}
	if err := e.rt.copyFloat32ToBuffer(e.devLR, []float32{cfg.LearningRate}); err != nil {
		return err
	}

	// Precompute RoPE cos/sin tables [MaxSeqLen, headDim/2] in FP32.
	cosData, sinData := buildRoPETables(cfg.MaxSeqLen, e.headDim, cfg.RoPEBase, cfg.RoPEScale)
	if err := e.rt.copyFloat32ToBuffer(e.cosTable, cosData); err != nil {
		return err
	}
	if err := e.rt.copyFloat32ToBuffer(e.sinTable, sinData); err != nil {
		return err
	}
	return e.rt.synchronize()
}

func buildRoPETables(maxSeqLen, headDim int, ropeBase, ropeScale float32) ([]float32, []float32) {
	halfDim := headDim / 2
	cosData := make([]float32, maxSeqLen*halfDim)
	sinData := make([]float32, maxSeqLen*halfDim)
	scale := float64(ropeScale)
	if scale <= 0 {
		scale = 1.0
	}
	for pos := 0; pos < maxSeqLen; pos++ {
		scaledPos := float64(pos) / scale
		for i := 0; i < halfDim; i++ {
			freq := 1.0 / math.Pow(float64(ropeBase), float64(2*i)/float64(headDim))
			theta := scaledPos * freq
			cosData[pos*halfDim+i] = float32(math.Cos(theta))
			sinData[pos*halfDim+i] = float32(math.Sin(theta))
		}
	}
	return cosData, sinData
}

// Close releases all captured CUDA graphs, pinned host buffers, streams, events, 4 slabs, kernels, and cublasLt.
func (e *FastTransformerEngine) Close() {
	if e == nil {
		return
	}
	if e.rt != nil && e.rt.ptr != nil {
		for k, g := range e.graphs {
			C.eosFastEngDestroyGraph(e.rt.ptr, g.graph, g.exec)
			delete(e.graphs, k)
		}
		for k, g := range e.accumGraphs {
			C.eosFastEngDestroyGraph(e.rt.ptr, g.graph, g.exec)
			delete(e.accumGraphs, k)
		}
		for k, g := range e.distillGraphs {
			C.eosFastEngDestroyGraph(e.rt.ptr, g.graph, g.exec)
			delete(e.distillGraphs, k)
		}
		C.eosFastEngFreePinned(e.rt.ptr, e.pinnedTokens)
		C.eosFastEngFreePinned(e.rt.ptr, e.pinnedTargets)
		C.eosFastEngFreePinned(e.rt.ptr, e.pinnedDocIDs)
		C.eosFastEngFreePinned(e.rt.ptr, e.pinnedLoss)
		C.eosFastEngFreePinned(e.rt.ptr, e.pinnedValidCount)
		C.eosFastEngFreePinned(e.rt.ptr, e.pinnedTeacherIDs)
		C.eosFastEngFreePinned(e.rt.ptr, e.pinnedTeacherProbs)
		e.pinnedTokens = nil
		e.pinnedTargets = nil
		e.pinnedDocIDs = nil
		e.pinnedLoss = nil
		e.pinnedValidCount = nil
		e.pinnedTeacherIDs = nil
		e.pinnedTeacherProbs = nil
		e.teacherBufElems = 0
		C.eosFastEngEventDestroy(e.rt.ptr, e.transferEvent)
		C.eosFastEngStreamDestroy(e.rt.ptr, e.transferStream)
		e.transferEvent = nil
		e.transferStream = nil
		if e.dTeacherIDs != 0 {
			_ = e.rt.freeBuffer(e.dTeacherIDs)
			e.dTeacherIDs = 0
		}
		if e.dTeacherProbs != 0 {
			_ = e.rt.freeBuffer(e.dTeacherProbs)
			e.dTeacherProbs = 0
		}
		if e.slabScratch != 0 {
			_ = e.rt.freeBuffer(e.slabScratch)
			e.slabScratch = 0
		}
		if e.slabCheckpoints != 0 {
			_ = e.rt.freeBuffer(e.slabCheckpoints)
			e.slabCheckpoints = 0
		}
		if e.slabGrads != 0 {
			_ = e.rt.freeBuffer(e.slabGrads)
			e.slabGrads = 0
		}
		if e.slabLoRA != 0 {
			_ = e.rt.freeBuffer(e.slabLoRA)
			e.slabLoRA = 0
		}
		e.loraMaster = 0
		e.loraM = 0
		e.loraV = 0
		e.loraGrad = 0
		e.loraBF16 = 0
		e.loraTmp = 0
		e.loraDTmp = 0
		e.loraHalfTmp = 0
		e.dNormDummy = 0
		if e.slabWeights != 0 {
			_ = e.rt.freeBuffer(e.slabWeights)
			e.slabWeights = 0
		}
		if e.slabQ4Data != 0 {
			_ = e.rt.freeBuffer(e.slabQ4Data)
			e.slabQ4Data = 0
		}
		if e.slabQ4Scales != 0 {
			_ = e.rt.freeBuffer(e.slabQ4Scales)
			e.slabQ4Scales = 0
		}
		e.dDequantW = 0
		e.dHiddenF32 = 0
	}
	if e.kernels != nil {
		e.kernels.Close()
		e.kernels = nil
	}
	if e.lt != nil {
		e.lt.Close()
		e.lt = nil
	}
	if e.rt != nil {
		e.rt.close()
		e.rt = nil
	}
}

func (e *FastTransformerEngine) Config() FastTransformerConfig {
	return e.cfg
}

func (e *FastTransformerEngine) TotalParams() int {
	return e.totalParams
}

func (e *FastTransformerEngine) SlabBytes() (weightsBytes, gradsBytes, checkpointsBytes, scratchBytes int) {
	return e.weightsBytes, e.gradsBytes, e.checkpointsBytes, e.scratchBytes
}

func (e *FastTransformerEngine) ParamOffset(name string) (int, int, bool) {
	r, ok := e.paramMap[name]
	return r.offset, r.size, ok
}

func f32ToBF16Host(f float32) uint16 {
	u := math.Float32bits(f)
	if (u & 0x7FFFFFFF) > 0x7F800000 {
		return uint16((u >> 16) | 0x0040)
	}
	bias := uint32(0x00007FFF) + ((u >> 16) & 1)
	return uint16((u + bias) >> 16)
}

func bf16ToF32Host(h uint16) float32 {
	return math.Float32frombits(uint32(h) << 16)
}

func (e *FastTransformerEngine) copyUint16ToDevice(dst C.CUdeviceptr, data []uint16) error {
	if len(data) == 0 {
		return nil
	}
	var errStr *C.char
	if C.eosFastEngMemcpyHtoD(e.rt.ptr, dst, unsafe.Pointer(&data[0]), C.size_t(len(data)*2), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (e *FastTransformerEngine) downloadUint16FromDevice(dst []uint16, src C.CUdeviceptr) error {
	if len(dst) == 0 {
		return nil
	}
	var errStr *C.char
	if C.eosFastEngMemcpyDtoH(e.rt.ptr, unsafe.Pointer(&dst[0]), src, C.size_t(len(dst)*2), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (e *FastTransformerEngine) ReadMasterParams() ([]float32, error) {
	if e.masterParams == 0 && e.bf16Params != 0 {
		bf16Host := make([]uint16, e.totalParams)
		if err := e.downloadUint16FromDevice(bf16Host, e.bf16Params); err != nil {
			return nil, err
		}
		out := make([]float32, e.totalParams)
		for i, v := range bf16Host {
			out[i] = bf16ToF32Host(v)
		}
		return out, nil
	}
	out := make([]float32, e.totalParams)
	if err := e.rt.downloadFloat32(out, e.masterParams); err != nil {
		return nil, err
	}
	return out, nil
}

func (e *FastTransformerEngine) applyQATShadow(stream C.CUstream) error {
	if e.cfg.QATBits != 4 || e.cfg.LoRARank > 0 || e.masterParams == 0 {
		return nil
	}
	s := uintptr(unsafe.Pointer(stream))
	if e.cfg.UseBF16 {
		return e.kernels.QATFakeQuantQ4(s, uint64(e.masterParams), uint64(e.bf16Params), e.decayCutoff, e.cfg.QATGroupSize, true)
	}
	if e.qatF32Params == 0 {
		return nil
	}
	var errStr *C.char
	if C.eosFastEngMemcpyDtoDAsync(e.rt.ptr, e.qatF32Params, e.masterParams, C.size_t(e.totalParams*4), stream, &errStr) != 0 {
		return cStringError(errStr)
	}
	return e.kernels.QATFakeQuantQ4(s, uint64(e.masterParams), uint64(e.qatF32Params), e.decayCutoff, e.cfg.QATGroupSize, false)
}

func (e *FastTransformerEngine) WriteMasterParams(params []float32) error {
	if len(params) != e.totalParams {
		return fmt.Errorf("WriteMasterParams len=%d want %d", len(params), e.totalParams)
	}
	if e.masterParams == 0 && e.bf16Params != 0 {
		bf16Host := make([]uint16, e.totalParams)
		for i, v := range params {
			bf16Host[i] = f32ToBF16Host(v)
		}
		return e.copyUint16ToDevice(e.bf16Params, bf16Host)
	}
	if err := e.rt.copyFloat32ToBuffer(e.masterParams, params); err != nil {
		return err
	}
	if e.cfg.UseBF16 {
		if err := e.kernels.F32ToBF16(uintptr(unsafe.Pointer(e.computeStream)), uint64(e.masterParams), uint64(e.bf16Params), e.totalParams); err != nil {
			return err
		}
		if err := e.applyQATShadow(e.computeStream); err != nil {
			return err
		}
		return e.rt.synchronize()
	}
	if e.qatF32Params != 0 {
		if err := e.applyQATShadow(e.computeStream); err != nil {
			return err
		}
		return e.rt.synchronize()
	}
	return nil
}

func (e *FastTransformerEngine) ReadGradSlab() ([]float32, error) {
	if e.gradSlab == 0 {
		return nil, fmt.Errorf("base gradSlab is not allocated in LoRA mode")
	}
	out := make([]float32, e.totalParams)
	if err := e.rt.downloadFloat32(out, e.gradSlab); err != nil {
		return nil, err
	}
	return out, nil
}

func (e *FastTransformerEngine) loraParamOffset(name string) (int, int, bool) {
	r, ok := e.loraParamMap[name]
	return r.offset, r.size, ok
}

func (e *FastTransformerEngine) readLoRAMasterParams() ([]float32, error) {
	if e.loraMaster == 0 {
		return nil, fmt.Errorf("LoRA is not enabled")
	}
	if err := e.rt.synchronize(); err != nil {
		return nil, err
	}
	out := make([]float32, e.loraTotalParams)
	if err := e.rt.downloadFloat32(out, e.loraMaster); err != nil {
		return nil, err
	}
	return out, nil
}

func (e *FastTransformerEngine) writeLoRAMasterParams(params []float32) error {
	if e.loraMaster == 0 {
		return fmt.Errorf("LoRA is not enabled")
	}
	if len(params) != e.loraTotalParams {
		return fmt.Errorf("writeLoRAMasterParams len=%d want %d", len(params), e.loraTotalParams)
	}
	if err := e.rt.copyFloat32ToBuffer(e.loraMaster, params); err != nil {
		return err
	}
	if e.cfg.UseBF16 {
		if err := e.kernels.F32ToBF16(uintptr(unsafe.Pointer(e.computeStream)), uint64(e.loraMaster), uint64(e.loraBF16), e.loraTotalParams); err != nil {
			return err
		}
		return e.rt.synchronize()
	}
	return nil
}

func (e *FastTransformerEngine) readLoRAGradSlab() ([]float32, error) {
	if e.loraGrad == 0 {
		return nil, fmt.Errorf("LoRA is not enabled")
	}
	if err := e.rt.synchronize(); err != nil {
		return nil, err
	}
	out := make([]float32, e.loraTotalParams)
	if err := e.rt.downloadFloat32(out, e.loraGrad); err != nil {
		return nil, err
	}
	return out, nil
}

func (e *FastTransformerEngine) weightPtr(r fastParamRange) C.CUdeviceptr {
	if e.cfg.UseBF16 {
		return e.bf16Params + C.CUdeviceptr(r.offset*2)
	}
	if e.qatF32Params != 0 {
		return e.qatF32Params + C.CUdeviceptr(r.offset*4)
	}
	return e.masterParams + C.CUdeviceptr(r.offset*4)
}

func (e *FastTransformerEngine) linearWeightPtr(stream C.CUstream, r fastParamRange, q4 fastQ4ParamRange) (C.CUdeviceptr, error) {
	if !e.cfg.UseQ4Base {
		return e.weightPtr(r), nil
	}
	s := uintptr(unsafe.Pointer(stream))
	if err := e.kernels.DequantQ4(
		s,
		uint64(e.slabQ4Data)+uint64(q4.dataOff),
		uint64(e.slabQ4Scales)+uint64(q4.scaleOff*4),
		uint64(e.dDequantW),
		q4.rows,
		q4.cols,
		e.cfg.Q4GroupSize,
		e.cfg.UseBF16,
	); err != nil {
		return 0, err
	}
	return e.dDequantW, nil
}

func (e *FastTransformerEngine) copyBytesToDevice(dst C.CUdeviceptr, data []byte) error {
	if len(data) == 0 {
		return nil
	}
	var errStr *C.char
	if C.eosFastEngMemcpyHtoD(e.rt.ptr, dst, unsafe.Pointer(&data[0]), C.size_t(len(data)), &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (e *FastTransformerEngine) gradPtr(r fastParamRange) C.CUdeviceptr {
	if e.gradSlab == 0 {
		return 0
	}
	return e.gradSlab + C.CUdeviceptr(r.offset*4)
}

func (e *FastTransformerEngine) loraWeightPtr(r fastParamRange) C.CUdeviceptr {
	if e.cfg.UseBF16 {
		return e.loraBF16 + C.CUdeviceptr(r.offset*2)
	}
	return e.loraMaster + C.CUdeviceptr(r.offset*4)
}

func (e *FastTransformerEngine) loraGradPtr(r fastParamRange) C.CUdeviceptr {
	return e.loraGrad + C.CUdeviceptr(r.offset*4)
}

func (e *FastTransformerEngine) loraScale() float32 {
	if e.cfg.LoRARank <= 0 {
		return 0
	}
	return e.cfg.LoRAAlpha / float32(e.cfg.LoRARank)
}

func (e *FastTransformerEngine) actElemSize() int {
	if e.cfg.UseBF16 {
		return 2
	}
	return 4
}

func (e *FastTransformerEngine) gemmAct(stream C.CUstream, a, b, c C.CUdeviceptr, m, n, k int, transA, transB bool, alpha, beta float32) error {
	s := uintptr(unsafe.Pointer(stream))
	if e.cfg.UseBF16 {
		return e.lt.MatMulBF16(s, uint64(a), uint64(b), uint64(c), m, n, k, transA, transB, alpha, beta)
	}
	if e.pedanticF32 {
		return e.lt.MatMulF32Pedantic(s, uint64(a), uint64(b), uint64(c), m, n, k, transA, transB, alpha, beta)
	}
	return e.lt.MatMulTF32(s, uint64(a), uint64(b), uint64(c), m, n, k, transA, transB, alpha, beta)
}

func (e *FastTransformerEngine) gemmGradW(stream C.CUstream, a, b, c C.CUdeviceptr, m, n, k int, transA, transB bool, alpha, beta float32) error {
	s := uintptr(unsafe.Pointer(stream))
	if e.cfg.UseBF16 {
		return e.lt.MatMulBF16ToF32(s, uint64(a), uint64(b), uint64(c), m, n, k, transA, transB, alpha, beta)
	}
	if e.pedanticF32 {
		return e.lt.MatMulF32Pedantic(s, uint64(a), uint64(b), uint64(c), m, n, k, transA, transB, alpha, beta)
	}
	return e.lt.MatMulTF32(s, uint64(a), uint64(b), uint64(c), m, n, k, transA, transB, alpha, beta)
}

func (e *FastTransformerEngine) validateBatchShape(batchSize, seqLen int) error {
	if batchSize <= 0 || batchSize > e.cfg.MaxBatchSize {
		return fmt.Errorf("batchSize=%d out of range [1, %d]", batchSize, e.cfg.MaxBatchSize)
	}
	if seqLen <= 0 || seqLen > e.cfg.MaxSeqLen {
		return fmt.Errorf("seqLen=%d out of range [1, %d]", seqLen, e.cfg.MaxSeqLen)
	}
	return nil
}

// SetDocIDs uploads per-token document IDs [batchSize*seqLen] for document-isolated
// packed sequence attention when UseDocMask is enabled.
func (e *FastTransformerEngine) SetDocIDs(docIDs []int32, batchSize, seqLen int) error {
	if e == nil || e.rt == nil {
		return fmt.Errorf("FastTransformerEngine is closed")
	}
	if !e.cfg.UseDocMask || e.devDocIDs == 0 {
		return nil
	}
	if err := e.validateBatchShape(batchSize, seqLen); err != nil {
		return err
	}
	n := batchSize * seqLen
	if len(docIDs) != n {
		return fmt.Errorf("docIDs len=%d want %d", len(docIDs), n)
	}
	hostDocs := unsafe.Slice((*int32)(e.pinnedDocIDs), n)
	copy(hostDocs, docIDs)
	var errStr *C.char
	if C.eosFastEngMemcpyHtoDAsync(e.rt.ptr, e.devDocIDs, e.pinnedDocIDs, C.size_t(n*4), e.transferStream, &errStr) != 0 {
		return cStringError(errStr)
	}
	if C.eosFastEngEventRecord(e.rt.ptr, e.transferEvent, e.transferStream, &errStr) != 0 {
		return cStringError(errStr)
	}
	if C.eosFastEngStreamWaitEvent(e.rt.ptr, e.computeStream, e.transferEvent, &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

// PrefetchBatch stages tokens and targets into pinned host memory and starts an async H2D copy
// on transferStream, recording transferEvent for computeStream to synchronize on.
func (e *FastTransformerEngine) PrefetchBatch(tokens, targets []int32, batchSize, seqLen int) error {
	if err := e.validateBatchShape(batchSize, seqLen); err != nil {
		return err
	}
	n := batchSize * seqLen
	if len(tokens) != n {
		return fmt.Errorf("tokens len=%d want %d", len(tokens), n)
	}
	if targets != nil && len(targets) != n {
		return fmt.Errorf("targets len=%d want %d", len(targets), n)
	}
	hostTok := unsafe.Slice((*int32)(e.pinnedTokens), n)
	copy(hostTok, tokens)
	var errStr *C.char
	if C.eosFastEngMemcpyHtoDAsync(e.rt.ptr, e.devTokens, e.pinnedTokens, C.size_t(n*4), e.transferStream, &errStr) != 0 {
		return cStringError(errStr)
	}
	if targets != nil {
		hostTgt := unsafe.Slice((*int32)(e.pinnedTargets), n)
		copy(hostTgt, targets)
		if C.eosFastEngMemcpyHtoDAsync(e.rt.ptr, e.devTargets, e.pinnedTargets, C.size_t(n*4), e.transferStream, &errStr) != 0 {
			return cStringError(errStr)
		}
	}
	if C.eosFastEngEventRecord(e.rt.ptr, e.transferEvent, e.transferStream, &errStr) != 0 {
		return cStringError(errStr)
	}
	e.hasPrefetched = true
	e.prefetchedBatch = batchSize
	e.prefetchedSeq = seqLen
	return nil
}

func (e *FastTransformerEngine) ensureBatchOnDevice(tokens, targets []int32, batchSize, seqLen int) error {
	if !e.hasPrefetched || e.prefetchedBatch != batchSize || e.prefetchedSeq != seqLen || tokens != nil || targets != nil {
		if err := e.PrefetchBatch(tokens, targets, batchSize, seqLen); err != nil {
			return err
		}
	}
	e.hasPrefetched = false
	var errStr *C.char
	if C.eosFastEngStreamWaitEvent(e.rt.ptr, e.computeStream, e.transferEvent, &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

func (e *FastTransformerEngine) forwardNorm(stream C.CUstream, x C.CUdeviceptr, wRange, bRange fastParamRange, out, invRms, mean C.CUdeviceptr, rows int) error {
	s := uintptr(unsafe.Pointer(stream))
	if e.cfg.UseRMSNorm {
		return e.kernels.RMSNormFwd(s, uint64(x), uint64(e.weightPtr(wRange)), uint64(out), uint64(invRms), rows, e.cfg.ModelDim, e.cfg.NormEps, e.cfg.UseBF16)
	}
	return e.kernels.LayerNormFwd(s, uint64(x), uint64(e.weightPtr(wRange)), uint64(e.weightPtr(bRange)), uint64(out), uint64(mean), uint64(invRms), rows, e.cfg.ModelDim, e.cfg.NormEps, e.cfg.UseBF16)
}

func (e *FastTransformerEngine) backwardNorm(stream C.CUstream, gradOut, x C.CUdeviceptr, wRange, bRange fastParamRange, mean, invRms, gradIn C.CUdeviceptr, rows int) error {
	s := uintptr(unsafe.Pointer(stream))
	gw := uint64(e.gradPtr(wRange))
	gb := uint64(e.gradPtr(bRange))
	if e.cfg.LoRARank > 0 {
		gw = uint64(e.dNormDummy)
		gb = uint64(e.dNormDummy)
	}
	if e.cfg.UseRMSNorm {
		return e.kernels.RMSNormBwd(s, uint64(gradOut), uint64(x), uint64(e.weightPtr(wRange)), uint64(invRms), uint64(gradIn), gw, rows, e.cfg.ModelDim, e.cfg.UseBF16)
	}
	return e.kernels.LayerNormBwd(s, uint64(gradOut), uint64(x), uint64(e.weightPtr(wRange)), uint64(mean), uint64(invRms), uint64(gradIn), gw, gb, rows, e.cfg.ModelDim, e.cfg.UseBF16)
}

func (e *FastTransformerEngine) applyLoRAForward(stream C.CUstream, x, out C.CUdeviceptr, mod fastLoRAPair, n int) error {
	if e.cfg.LoRARank <= 0 || !mod.enabled {
		return nil
	}
	r := e.cfg.LoRARank
	scale := e.loraScale()
	if err := e.gemmAct(stream, x, e.loraWeightPtr(mod.a), e.loraTmp, n, r, mod.inDim, false, true, 1.0, 0.0); err != nil {
		return err
	}
	return e.gemmAct(stream, e.loraTmp, e.loraWeightPtr(mod.b), out, n, mod.outDim, r, false, true, scale, 1.0)
}

func (e *FastTransformerEngine) applyLoRAForwardSlice(stream C.CUstream, x, dst2D C.CUdeviceptr, mod fastLoRAPair, n, dstCols, colOffset int) error {
	if e.cfg.LoRARank <= 0 || !mod.enabled {
		return nil
	}
	r := e.cfg.LoRARank
	scale := e.loraScale()
	if err := e.gemmAct(stream, x, e.loraWeightPtr(mod.a), e.loraTmp, n, r, mod.inDim, false, true, 1.0, 0.0); err != nil {
		return err
	}
	if err := e.gemmAct(stream, e.loraTmp, e.loraWeightPtr(mod.b), e.loraHalfTmp, n, mod.outDim, r, false, true, scale, 0.0); err != nil {
		return err
	}
	return e.kernels.AddColSlice2D(uintptr(unsafe.Pointer(stream)), uint64(dst2D), uint64(e.loraHalfTmp), n, dstCols, mod.outDim, colOffset, e.cfg.UseBF16)
}

func (e *FastTransformerEngine) applyLoRABackward(stream C.CUstream, dY, x, dX C.CUdeviceptr, mod fastLoRAPair, n int) error {
	if e.cfg.LoRARank <= 0 || !mod.enabled {
		return nil
	}
	r := e.cfg.LoRARank
	scale := e.loraScale()
	if err := e.gemmAct(stream, x, e.loraWeightPtr(mod.a), e.loraTmp, n, r, mod.inDim, false, true, 1.0, 0.0); err != nil {
		return err
	}
	if err := e.gemmGradW(stream, dY, e.loraTmp, e.loraGradPtr(mod.b), mod.outDim, r, n, true, false, scale, 1.0); err != nil {
		return err
	}
	if err := e.gemmAct(stream, dY, e.loraWeightPtr(mod.b), e.loraDTmp, n, r, mod.outDim, false, false, scale, 0.0); err != nil {
		return err
	}
	if err := e.gemmGradW(stream, e.loraDTmp, x, e.loraGradPtr(mod.a), r, mod.inDim, n, true, false, 1.0, 1.0); err != nil {
		return err
	}
	return e.gemmAct(stream, e.loraDTmp, e.loraWeightPtr(mod.a), dX, n, mod.inDim, r, false, false, 1.0, 1.0)
}

func (e *FastTransformerEngine) applyLoRABackwardSlice(stream C.CUstream, src2D, x, dX C.CUdeviceptr, mod fastLoRAPair, n, srcCols, colOffset int) error {
	if e.cfg.LoRARank <= 0 || !mod.enabled {
		return nil
	}
	if err := e.kernels.ExtractColSlice2D(uintptr(unsafe.Pointer(stream)), uint64(src2D), uint64(e.loraHalfTmp), n, srcCols, mod.outDim, colOffset, e.cfg.UseBF16); err != nil {
		return err
	}
	return e.applyLoRABackward(stream, e.loraHalfTmp, x, dX, mod, n)
}

func (e *FastTransformerEngine) forwardLayer(
	stream C.CUstream,
	logicalIdx, physIdx, batchSize, seqLen int,
	hIn C.CUdeviceptr,
	acts fastLayerActBufs,
	hOut C.CUdeviceptr,
	skipNorm1 bool,
	fuseNextNorm bool,
	nextNormW fastParamRange,
	nextNormOut C.CUdeviceptr,
	nextInvRms C.CUdeviceptr,
	recomputeOnly bool,
) error {
	cfg := e.cfg
	lp := &e.layerParams[physIdx]
	var lq4 fastLayerQ4Ranges
	if cfg.UseQ4Base {
		lq4 = e.layerQ4s[physIdx]
	}
	var ll fastLayerLoRARanges
	if cfg.LoRARank > 0 {
		ll = e.layerLoRAs[physIdx]
	}
	n := batchSize * seqLen
	d := cfg.ModelDim
	ffn := cfg.FFNDim
	bf16 := cfg.UseBF16
	s := uintptr(unsafe.Pointer(stream))

	// 1. Pre-Attention Norm (skipped when previous layer fused FFN residual + this layer's RMSNorm1).
	if !skipNorm1 {
		if err := e.forwardNorm(stream, hIn, lp.norm1W, lp.norm1B, acts.n1, acts.invRms1, acts.mean1, n); err != nil {
			return err
		}
	}
	// 2. Q, K, V projections
	qTarget := acts.q
	kTarget := acts.k
	if cfg.UseQKNorm {
		qTarget = acts.qPreNorm
		kTarget = acts.kPreNorm
	}
	wqPtr, err := e.linearWeightPtr(stream, lp.wq, lq4.wq)
	if err != nil {
		return err
	}
	if err := e.gemmAct(stream, acts.n1, wqPtr, qTarget, n, e.qDim, d, false, true, 1.0, 0.0); err != nil {
		return err
	}
	if err := e.applyLoRAForward(stream, acts.n1, qTarget, ll.q, n); err != nil {
		return err
	}
	wkPtr, err := e.linearWeightPtr(stream, lp.wk, lq4.wk)
	if err != nil {
		return err
	}
	if err := e.gemmAct(stream, acts.n1, wkPtr, kTarget, n, e.kvDim, d, false, true, 1.0, 0.0); err != nil {
		return err
	}
	if err := e.applyLoRAForward(stream, acts.n1, kTarget, ll.k, n); err != nil {
		return err
	}
	wvPtr, err := e.linearWeightPtr(stream, lp.wv, lq4.wv)
	if err != nil {
		return err
	}
	if err := e.gemmAct(stream, acts.n1, wvPtr, acts.v, n, e.kvDim, d, false, true, 1.0, 0.0); err != nil {
		return err
	}
	if err := e.applyLoRAForward(stream, acts.n1, acts.v, ll.v, n); err != nil {
		return err
	}
	if cfg.UseQKNorm {
		if err := e.kernels.RMSNormFwd(s, uint64(acts.qPreNorm), uint64(e.weightPtr(lp.qNormW)), uint64(acts.q), uint64(acts.invRmsQ), n*cfg.NumQHeads, e.headDim, cfg.NormEps, bf16); err != nil {
			return err
		}
		if err := e.kernels.RMSNormFwd(s, uint64(acts.kPreNorm), uint64(e.weightPtr(lp.kNormW)), uint64(acts.k), uint64(acts.invRmsK), n*cfg.NumKVHeads, e.headDim, cfg.NormEps, bf16); err != nil {
			return err
		}
	}
	// 3. RoPE on Q, K (in-place)
	if err := e.kernels.RoPEFwd(s, uint64(acts.q), uint64(acts.q), uint64(e.cosTable), uint64(e.sinTable), batchSize, seqLen, cfg.NumQHeads, e.headDim, 0, bf16); err != nil {
		return err
	}
	if err := e.kernels.RoPEFwd(s, uint64(acts.k), uint64(acts.k), uint64(e.cosTable), uint64(e.sinTable), batchSize, seqLen, cfg.NumKVHeads, e.headDim, 0, bf16); err != nil {
		return err
	}
	// 4. FlashAttention-2 (with optional SWA per logical layer and optional doc_id boundary isolation)
	attnScale := float32(1.0 / math.Sqrt(float64(e.headDim)))
	windowSize := cfg.WindowForLayer(logicalIdx)
	if err := e.kernels.FlashAttnFwdWindowDoc(s, uint64(acts.q), uint64(acts.k), uint64(acts.v), uint64(acts.attnOut), uint64(acts.lse), 0, uint64(e.devDocIDs), batchSize, seqLen, cfg.NumQHeads, cfg.NumKVHeads, e.headDim, attnScale, cfg.Causal, windowSize, bf16); err != nil {
		return err
	}
	// 5. Output projection + residual add -> hMid, fused with Pre-FFN RMSNorm when UseRMSNorm is enabled.
	woPtr, err := e.linearWeightPtr(stream, lp.wo, lq4.wo)
	if err != nil {
		return err
	}
	if err := e.gemmAct(stream, acts.attnOut, woPtr, acts.hMid, n, d, e.qDim, false, true, 1.0, 0.0); err != nil {
		return err
	}
	if err := e.applyLoRAForward(stream, acts.attnOut, acts.hMid, ll.o, n); err != nil {
		return err
	}
	if cfg.UseRMSNorm {
		if err := e.kernels.ResidualRMSNormFwd(s, uint64(acts.hMid), uint64(hIn), uint64(e.weightPtr(lp.norm2W)), uint64(acts.hMid), uint64(acts.n2), uint64(acts.invRms2), n, d, cfg.NormEps, bf16); err != nil {
			return err
		}
	} else {
		if err := e.kernels.AddInplace(s, uint64(acts.hMid), uint64(hIn), n*d, bf16); err != nil {
			return err
		}
		// 6. Pre-FFN Norm
		if err := e.forwardNorm(stream, acts.hMid, lp.norm2W, lp.norm2B, acts.n2, acts.invRms2, acts.mean2, n); err != nil {
			return err
		}
	}
	// 7. FFN (SwiGLU or GELU) + residual add -> hOut
	if cfg.UseSwiGLU {
		wGateUpPtr, err := e.linearWeightPtr(stream, lp.wGateUp, lq4.wGateUp)
		if err != nil {
			return err
		}
		if err := e.gemmAct(stream, acts.n2, wGateUpPtr, acts.ffnPre, n, 2*ffn, d, false, true, 1.0, 0.0); err != nil {
			return err
		}
		if err := e.applyLoRAForwardSlice(stream, acts.n2, acts.ffnPre, ll.gate, n, 2*ffn, 0); err != nil {
			return err
		}
		if err := e.applyLoRAForwardSlice(stream, acts.n2, acts.ffnPre, ll.up, n, 2*ffn, ffn); err != nil {
			return err
		}
		upPtr := acts.ffnPre + C.CUdeviceptr(ffn*e.actElemSize())
		if err := e.kernels.SwiGLUFwd(s, uint64(acts.ffnPre), uint64(upPtr), uint64(acts.ffnAct), n, ffn, 2*ffn, bf16); err != nil {
			return err
		}
	} else {
		w1Ptr, err := e.linearWeightPtr(stream, lp.w1, lq4.w1)
		if err != nil {
			return err
		}
		if err := e.gemmAct(stream, acts.n2, w1Ptr, acts.ffnPre, n, ffn, d, false, true, 1.0, 0.0); err != nil {
			return err
		}
		if err := e.applyLoRAForward(stream, acts.n2, acts.ffnPre, ll.gate, n); err != nil {
			return err
		}
		if err := e.kernels.GELUFwd(s, uint64(acts.ffnPre), uint64(acts.ffnAct), n*ffn, bf16); err != nil {
			return err
		}
	}
	if recomputeOnly {
		return nil
	}
	wDownPtr, err := e.linearWeightPtr(stream, lp.wDown, lq4.wDown)
	if err != nil {
		return err
	}
	if err := e.gemmAct(stream, acts.ffnAct, wDownPtr, hOut, n, d, ffn, false, true, 1.0, 0.0); err != nil {
		return err
	}
	if err := e.applyLoRAForward(stream, acts.ffnAct, hOut, ll.down, n); err != nil {
		return err
	}
	if fuseNextNorm && cfg.UseRMSNorm {
		return e.kernels.ResidualRMSNormFwd(s, uint64(hOut), uint64(acts.hMid), uint64(e.weightPtr(nextNormW)), uint64(hOut), uint64(nextNormOut), uint64(nextInvRms), n, d, cfg.NormEps, bf16)
	}
	return e.kernels.AddInplace(s, uint64(hOut), uint64(acts.hMid), n*d, bf16)
}

func (e *FastTransformerEngine) backwardLayer(stream C.CUstream, logicalIdx, physIdx, batchSize, seqLen int, hIn C.CUdeviceptr, acts fastLayerActBufs) error {
	cfg := e.cfg
	isLoRA := cfg.LoRARank > 0
	lp := &e.layerParams[physIdx]
	var lq4 fastLayerQ4Ranges
	if cfg.UseQ4Base {
		lq4 = e.layerQ4s[physIdx]
	}
	var ll fastLayerLoRARanges
	if isLoRA {
		ll = e.layerLoRAs[physIdx]
	}
	n := batchSize * seqLen
	d := cfg.ModelDim
	ffn := cfg.FFNDim
	bf16 := cfg.UseBF16
	elemSize := e.actElemSize()
	s := uintptr(unsafe.Pointer(stream))

	// 1. FFN backward (input grad is in e.dH)
	wDownPtr, err := e.linearWeightPtr(stream, lp.wDown, lq4.wDown)
	if err != nil {
		return err
	}
	if err := e.gemmAct(stream, e.dH, wDownPtr, e.dFfnAct, n, ffn, d, false, false, 1.0, 0.0); err != nil {
		return err
	}
	if isLoRA {
		if err := e.applyLoRABackward(stream, e.dH, acts.ffnAct, e.dFfnAct, ll.down, n); err != nil {
			return err
		}
	} else {
		if err := e.gemmGradW(stream, e.dH, acts.ffnAct, e.gradPtr(lp.wDown), d, ffn, n, true, false, 1.0, 1.0); err != nil {
			return err
		}
	}
	if cfg.UseSwiGLU {
		upPtr := acts.ffnPre + C.CUdeviceptr(ffn*elemSize)
		dUpPtr := e.dFfnPre + C.CUdeviceptr(ffn*elemSize)
		if err := e.kernels.SwiGLUBwd(s, uint64(e.dFfnAct), uint64(acts.ffnPre), uint64(upPtr), uint64(e.dFfnPre), uint64(dUpPtr), n, ffn, 2*ffn, bf16); err != nil {
			return err
		}
		wGateUpPtr, err := e.linearWeightPtr(stream, lp.wGateUp, lq4.wGateUp)
		if err != nil {
			return err
		}
		if err := e.gemmAct(stream, e.dFfnPre, wGateUpPtr, e.dN, n, d, 2*ffn, false, false, 1.0, 0.0); err != nil {
			return err
		}
		if isLoRA {
			if err := e.applyLoRABackwardSlice(stream, e.dFfnPre, acts.n2, e.dN, ll.gate, n, 2*ffn, 0); err != nil {
				return err
			}
			if err := e.applyLoRABackwardSlice(stream, e.dFfnPre, acts.n2, e.dN, ll.up, n, 2*ffn, ffn); err != nil {
				return err
			}
		} else {
			if err := e.gemmGradW(stream, e.dFfnPre, acts.n2, e.gradPtr(lp.wGateUp), 2*ffn, d, n, true, false, 1.0, 1.0); err != nil {
				return err
			}
		}
	} else {
		if err := e.kernels.GELUBwd(s, uint64(e.dFfnAct), uint64(acts.ffnPre), uint64(e.dFfnPre), n*ffn, bf16); err != nil {
			return err
		}
		w1Ptr, err := e.linearWeightPtr(stream, lp.w1, lq4.w1)
		if err != nil {
			return err
		}
		if err := e.gemmAct(stream, e.dFfnPre, w1Ptr, e.dN, n, d, ffn, false, false, 1.0, 0.0); err != nil {
			return err
		}
		if isLoRA {
			if err := e.applyLoRABackward(stream, e.dFfnPre, acts.n2, e.dN, ll.gate, n); err != nil {
				return err
			}
		} else {
			if err := e.gemmGradW(stream, e.dFfnPre, acts.n2, e.gradPtr(lp.w1), ffn, d, n, true, false, 1.0, 1.0); err != nil {
				return err
			}
		}
	}

	// 2. Norm2 backward + FFN residual skip -> e.dHNext holds dH_mid
	if err := e.backwardNorm(stream, e.dN, acts.hMid, lp.norm2W, lp.norm2B, acts.mean2, acts.invRms2, e.dHNext, n); err != nil {
		return err
	}
	if err := e.kernels.AddInplace(s, uint64(e.dHNext), uint64(e.dH), n*d, bf16); err != nil {
		return err
	}

	// 3. Attention backward (input grad is in e.dHNext)
	woPtr, err := e.linearWeightPtr(stream, lp.wo, lq4.wo)
	if err != nil {
		return err
	}
	if err := e.gemmAct(stream, e.dHNext, woPtr, e.dAttnOut, n, e.qDim, d, false, false, 1.0, 0.0); err != nil {
		return err
	}
	if isLoRA {
		if err := e.applyLoRABackward(stream, e.dHNext, acts.attnOut, e.dAttnOut, ll.o, n); err != nil {
			return err
		}
	} else {
		if err := e.gemmGradW(stream, e.dHNext, acts.attnOut, e.gradPtr(lp.wo), d, e.qDim, n, true, false, 1.0, 1.0); err != nil {
			return err
		}
	}
	attnScale := float32(1.0 / math.Sqrt(float64(e.headDim)))
	windowSize := cfg.WindowForLayer(logicalIdx)
	if err := e.kernels.FlashAttnBwdWindowDoc(s, uint64(acts.q), uint64(acts.k), uint64(acts.v), uint64(acts.attnOut), uint64(e.dAttnOut), uint64(acts.lse), uint64(e.dRowScratch), uint64(e.dQF32), uint64(e.dKF32), uint64(e.dVF32), 0, uint64(e.devDocIDs), batchSize, seqLen, cfg.NumQHeads, cfg.NumKVHeads, e.headDim, attnScale, cfg.Causal, windowSize, bf16); err != nil {
		return err
	}
	if bf16 {
		if err := e.kernels.F32ToBF16(s, uint64(e.dQF32), uint64(e.dQAct), n*e.qDim); err != nil {
			return err
		}
		if err := e.kernels.F32ToBF16(s, uint64(e.dKF32), uint64(e.dKAct), n*e.kvDim); err != nil {
			return err
		}
		if err := e.kernels.F32ToBF16(s, uint64(e.dVF32), uint64(e.dVAct), n*e.kvDim); err != nil {
			return err
		}
	}
	if err := e.kernels.RoPEBwd(s, uint64(e.dQAct), uint64(e.dQAct), uint64(e.cosTable), uint64(e.sinTable), batchSize, seqLen, cfg.NumQHeads, e.headDim, 0, bf16); err != nil {
		return err
	}
	if err := e.kernels.RoPEBwd(s, uint64(e.dKAct), uint64(e.dKAct), uint64(e.cosTable), uint64(e.sinTable), batchSize, seqLen, cfg.NumKVHeads, e.headDim, 0, bf16); err != nil {
		return err
	}
	if cfg.UseQKNorm {
		dqW := uint64(e.gradPtr(lp.qNormW))
		dkW := uint64(e.gradPtr(lp.kNormW))
		if isLoRA {
			dqW = uint64(e.dNormDummy)
			dkW = uint64(e.dNormDummy)
		}
		if err := e.kernels.RMSNormBwd(s, uint64(e.dQAct), uint64(acts.qPreNorm), uint64(e.weightPtr(lp.qNormW)), uint64(acts.invRmsQ), uint64(e.dQAct), dqW, n*cfg.NumQHeads, e.headDim, bf16); err != nil {
			return err
		}
		if err := e.kernels.RMSNormBwd(s, uint64(e.dKAct), uint64(acts.kPreNorm), uint64(e.weightPtr(lp.kNormW)), uint64(acts.invRmsK), uint64(e.dKAct), dkW, n*cfg.NumKVHeads, e.headDim, bf16); err != nil {
			return err
		}
	}

	// dN1 = dQ @ Wq + dK @ Wk + dV @ Wv
	wqPtr, err := e.linearWeightPtr(stream, lp.wq, lq4.wq)
	if err != nil {
		return err
	}
	if err := e.gemmAct(stream, e.dQAct, wqPtr, e.dN, n, d, e.qDim, false, false, 1.0, 0.0); err != nil {
		return err
	}
	wkPtr, err := e.linearWeightPtr(stream, lp.wk, lq4.wk)
	if err != nil {
		return err
	}
	if err := e.gemmAct(stream, e.dKAct, wkPtr, e.dN, n, d, e.kvDim, false, false, 1.0, 1.0); err != nil {
		return err
	}
	wvPtr, err := e.linearWeightPtr(stream, lp.wv, lq4.wv)
	if err != nil {
		return err
	}
	if err := e.gemmAct(stream, e.dVAct, wvPtr, e.dN, n, d, e.kvDim, false, false, 1.0, 1.0); err != nil {
		return err
	}
	if isLoRA {
		if err := e.applyLoRABackward(stream, e.dQAct, acts.n1, e.dN, ll.q, n); err != nil {
			return err
		}
		if err := e.applyLoRABackward(stream, e.dKAct, acts.n1, e.dN, ll.k, n); err != nil {
			return err
		}
		if err := e.applyLoRABackward(stream, e.dVAct, acts.n1, e.dN, ll.v, n); err != nil {
			return err
		}
	} else {
		if err := e.gemmGradW(stream, e.dQAct, acts.n1, e.gradPtr(lp.wq), e.qDim, d, n, true, false, 1.0, 1.0); err != nil {
			return err
		}
		if err := e.gemmGradW(stream, e.dKAct, acts.n1, e.gradPtr(lp.wk), e.kvDim, d, n, true, false, 1.0, 1.0); err != nil {
			return err
		}
		if err := e.gemmGradW(stream, e.dVAct, acts.n1, e.gradPtr(lp.wv), e.kvDim, d, n, true, false, 1.0, 1.0); err != nil {
			return err
		}
	}

	// 4. Norm1 backward + Attention residual skip -> e.dH holds dH_in
	if err := e.backwardNorm(stream, e.dN, hIn, lp.norm1W, lp.norm1B, acts.mean1, acts.invRms1, e.dH, n); err != nil {
		return err
	}
	return e.kernels.AddInplace(s, uint64(e.dH), uint64(e.dHNext), n*d, bf16)
}

func (e *FastTransformerEngine) runForwardBackbone(stream C.CUstream, batchSize, seqLen int) error {
	cfg := e.cfg
	n := batchSize * seqLen
	s := uintptr(unsafe.Pointer(stream))
	if cfg.UseQ4Base {
		if err := e.kernels.EmbedGatherQ4(
			s,
			uint64(e.devTokens),
			uint64(e.slabQ4Data)+uint64(e.tokEmbedQ4.dataOff),
			uint64(e.slabQ4Scales)+uint64(e.tokEmbedQ4.scaleOff*4),
			uint64(e.layerIn[0]),
			n,
			cfg.ModelDim,
			cfg.VocabSize,
			cfg.Q4GroupSize,
			cfg.UseBF16,
		); err != nil {
			return err
		}
	} else {
		if err := e.kernels.EmbedGatherFwd(s, uint64(e.devTokens), uint64(e.weightPtr(e.tokEmbed)), uint64(e.layerIn[0]), n, cfg.ModelDim, cfg.VocabSize, cfg.UseBF16); err != nil {
			return err
		}
	}
	logicalLayers := len(e.schedule)
	for l := 0; l < logicalLayers; l++ {
		physIdx := e.schedule[l]
		hOut := e.finalPreNorm
		if l+1 < logicalLayers {
			hOut = e.layerIn[l+1]
		}
		acts := e.layerActs[0]
		if !cfg.ActivationCheckpointing {
			acts = e.layerActs[l]
		}
		skipNorm1 := cfg.UseRMSNorm && l > 0
		fuseNextNorm := cfg.UseRMSNorm
		var nextNormW fastParamRange
		var nextNormOut, nextInvRms C.CUdeviceptr
		if fuseNextNorm {
			if l+1 < logicalLayers {
				nextActs := e.layerActs[0]
				if !cfg.ActivationCheckpointing {
					nextActs = e.layerActs[l+1]
				}
				nextNormW = e.layerParams[e.schedule[l+1]].norm1W
				nextNormOut = nextActs.n1
				nextInvRms = nextActs.invRms1
			} else {
				nextNormW = e.finalNormW
				nextNormOut = e.finalNormOut
				nextInvRms = e.finalInvRms
			}
		}
		if err := e.forwardLayer(stream, l, physIdx, batchSize, seqLen, e.layerIn[l], acts, hOut, skipNorm1, fuseNextNorm, nextNormW, nextNormOut, nextInvRms, false); err != nil {
			return err
		}
	}
	if cfg.UseRMSNorm && logicalLayers > 0 {
		return nil
	}
	return e.forwardNorm(stream, e.finalPreNorm, e.finalNormW, e.finalNormB, e.finalNormOut, e.finalInvRms, e.finalMean, n)
}

func (e *FastTransformerEngine) runChunkedCEAndBackward(stream C.CUstream, batchSize, seqLen int, zeroGrads bool) error {
	return e.runChunkedCEAndBackwardCore(stream, batchSize, seqLen, 0, 0, zeroGrads)
}

func (e *FastTransformerEngine) runChunkedCEAndBackwardCore(stream C.CUstream, batchSize, seqLen, topK int, distillAlpha float32, zeroGrads bool) error {
	cfg := e.cfg
	if cfg.EmbeddingOnly || cfg.UseQ4Base {
		return fmt.Errorf("cross-entropy LM head disabled (EmbeddingOnly=%t UseQ4Base=%t)", cfg.EmbeddingOnly, cfg.UseQ4Base)
	}
	n := batchSize * seqLen
	d := cfg.ModelDim
	bf16 := cfg.UseBF16
	elemSize := e.actElemSize()
	s := uintptr(unsafe.Pointer(stream))

	// Zero gradient slab (unless accumulating) and CE scalar accumulators.
	if zeroGrads {
		if cfg.LoRARank > 0 {
			if err := e.kernels.ZeroF32(s, uint64(e.loraGrad), e.loraTotalParams); err != nil {
				return err
			}
		} else {
			if err := e.kernels.ZeroF32(s, uint64(e.gradSlab), e.totalParams); err != nil {
				return err
			}
		}
	}
	if err := e.kernels.ZeroF32(s, uint64(e.devLoss), 1); err != nil {
		return err
	}
	if err := e.kernels.ZeroF32(s, uint64(e.devValidCount), 1); err != nil {
		return err
	}

	lmWBase := e.weightPtr(e.lmHead)
	lmGBase := e.gradPtr(e.lmHead)
	vChunk := cfg.VocabChunkSize

	// Pass 1: online softmax stats across vocab chunks without materializing [N, V].
	for vStart := 0; vStart < cfg.VocabSize; vStart += vChunk {
		vc := cfg.VocabSize - vStart
		if vc > vChunk {
			vc = vChunk
		}
		wSlice := lmWBase + C.CUdeviceptr(vStart*d*elemSize)
		if err := e.gemmAct(stream, e.finalNormOut, wSlice, e.chunkLogits, n, vc, d, false, true, 1.0, 0.0); err != nil {
			return err
		}
		if err := e.kernels.CEChunkStatsSoftcap(s, uint64(e.chunkLogits), uint64(e.devTargets), uint64(e.ceRowMax), uint64(e.ceRowSumExp), uint64(e.ceTargetLogit), uint64(e.devValidCount), n, vStart, vc, cfg.VocabSize, cfg.FinalLogitSoftcap, vStart == 0, bf16); err != nil {
			return err
		}
	}

	// Pass 2: loss + dFinalNormOut + dLMHead over vocab chunks.
	if err := e.kernels.ZeroF32(s, uint64(e.dFinalNormOut), (n*d*elemSize+3)/4); err != nil {
		return err
	}
	useDistill := topK > 0 && distillAlpha != 0
	for vStart := 0; vStart < cfg.VocabSize; vStart += vChunk {
		vc := cfg.VocabSize - vStart
		if vc > vChunk {
			vc = vChunk
		}
		wSlice := lmWBase + C.CUdeviceptr(vStart*d*elemSize)
		gSlice := lmGBase + C.CUdeviceptr(vStart*d*4)
		if err := e.gemmAct(stream, e.finalNormOut, wSlice, e.chunkLogits, n, vc, d, false, true, 1.0, 0.0); err != nil {
			return err
		}
		if useDistill {
			if err := e.kernels.CEChunkDistillGradSoftcap(s, uint64(e.chunkLogits), uint64(e.devTargets), uint64(e.dTeacherIDs), uint64(e.dTeacherProbs), uint64(e.ceRowMax), uint64(e.ceRowSumExp), uint64(e.ceTargetLogit), uint64(e.devValidCount), uint64(e.devLoss), n, vStart, vc, cfg.VocabSize, topK, distillAlpha, cfg.FinalLogitSoftcap, vStart == 0, bf16); err != nil {
				return err
			}
		} else {
			if err := e.kernels.CEChunkGradSoftcap(s, uint64(e.chunkLogits), uint64(e.devTargets), uint64(e.ceRowMax), uint64(e.ceRowSumExp), uint64(e.ceTargetLogit), uint64(e.devValidCount), uint64(e.devLoss), n, vStart, vc, cfg.VocabSize, cfg.FinalLogitSoftcap, vStart == 0, bf16); err != nil {
				return err
			}
		}
		if err := e.gemmAct(stream, e.chunkLogits, wSlice, e.dFinalNormOut, n, d, vc, false, false, 1.0, 1.0); err != nil {
			return err
		}
		if cfg.LoRARank == 0 {
			if err := e.gemmGradW(stream, e.chunkLogits, e.finalNormOut, gSlice, vc, d, n, true, false, 1.0, 1.0); err != nil {
				return err
			}
		}
	}

	// Final Norm backward -> e.dH
	if err := e.backwardNorm(stream, e.dFinalNormOut, e.finalPreNorm, e.finalNormW, e.finalNormB, e.finalMean, e.finalInvRms, e.dH, n); err != nil {
		return err
	}

	// Layer backward loop in reverse logical order (accumulating weight grads into shared physical layers).
	logicalLayers := len(e.schedule)
	for l := logicalLayers - 1; l >= 0; l-- {
		physIdx := e.schedule[l]
		var acts fastLayerActBufs
		if cfg.ActivationCheckpointing {
			acts = e.layerActs[0]
			hOut := e.finalPreNorm
			if l+1 < logicalLayers {
				hOut = e.layerIn[l+1]
			}
			// Recompute logical step l forward activations into shared Slab 4 scratch.
			if err := e.forwardLayer(stream, l, physIdx, batchSize, seqLen, e.layerIn[l], acts, hOut, false, false, fastParamRange{}, 0, 0, true); err != nil {
				return err
			}
		} else {
			acts = e.layerActs[l]
		}
		if err := e.backwardLayer(stream, l, physIdx, batchSize, seqLen, e.layerIn[l], acts); err != nil {
			return err
		}
	}

	if cfg.LoRARank > 0 {
		return nil
	}
	// O(B*T*D) embedding scatter backward into gradSlab[tokEmbed].
	return e.kernels.EmbedScatterBwd(s, uint64(e.devTokens), uint64(e.dH), uint64(e.gradPtr(e.tokEmbed)), n, d, cfg.VocabSize, bf16)
}

func (e *FastTransformerEngine) runOptimizerStep(stream C.CUstream, gradScale float32) error {
	cfg := e.cfg
	s := uintptr(unsafe.Pointer(stream))
	if err := e.kernels.IncAdamStep(s, uint64(e.devStep), uint64(e.devInvCorr), cfg.Beta1, cfg.Beta2); err != nil {
		return err
	}
	if cfg.LoRARank > 0 {
		var normPtr uint64
		if cfg.MaxGradNorm > 0 {
			if err := e.kernels.GradNormSq(s, uint64(e.loraGrad), uint64(e.devNormSq), e.loraTotalParams); err != nil {
				return err
			}
			normPtr = uint64(e.devNormSq)
		}
		return e.kernels.AdamWSlabStepWithLR(
			s,
			uint64(e.loraMaster),
			uint64(e.loraM),
			uint64(e.loraV),
			uint64(e.loraGrad),
			uint64(e.loraBF16),
			e.loraTotalParams,
			e.loraTotalParams,
			cfg.LearningRate,
			uint64(e.devLR),
			cfg.Beta1,
			cfg.Beta2,
			cfg.AdamEps,
			cfg.WeightDecay,
			uint64(e.devInvCorr),
			1.0,
			1.0,
			gradScale,
			normPtr,
			cfg.MaxGradNorm,
		)
	}
	var normPtr uint64
	if cfg.MaxGradNorm > 0 {
		if err := e.kernels.GradNormSq(s, uint64(e.gradSlab), uint64(e.devNormSq), e.totalParams); err != nil {
			return err
		}
		normPtr = uint64(e.devNormSq)
	}
	if err := e.kernels.AdamWSlabStepWithLR(
		s,
		uint64(e.masterParams),
		uint64(e.mSlab),
		uint64(e.vSlab),
		uint64(e.gradSlab),
		uint64(e.bf16Params),
		e.totalParams,
		e.decayCutoff,
		cfg.LearningRate,
		uint64(e.devLR),
		cfg.Beta1,
		cfg.Beta2,
		cfg.AdamEps,
		cfg.WeightDecay,
		uint64(e.devInvCorr),
		1.0,
		1.0,
		gradScale,
		normPtr,
		cfg.MaxGradNorm,
	); err != nil {
		return err
	}
	return e.applyQATShadow(stream)
}

func (e *FastTransformerEngine) readPinnedLoss() (float32, error) {
	var errStr *C.char
	if C.eosFastEngMemcpyDtoHAsync(e.rt.ptr, e.pinnedLoss, e.devLoss, 4, e.computeStream, &errStr) != 0 {
		return 0, cStringError(errStr)
	}
	if C.eosFastEngStreamSynchronize(e.rt.ptr, e.computeStream, &errStr) != 0 {
		return 0, cStringError(errStr)
	}
	return *(*float32)(e.pinnedLoss), nil
}

func (e *FastTransformerEngine) readPinnedLossAndValidCount() (float32, int, error) {
	var errStr *C.char
	if C.eosFastEngMemcpyDtoHAsync(e.rt.ptr, e.pinnedLoss, e.devLoss, 4, e.computeStream, &errStr) != 0 {
		return 0, 0, cStringError(errStr)
	}
	if C.eosFastEngMemcpyDtoHAsync(e.rt.ptr, e.pinnedValidCount, e.devValidCount, 4, e.computeStream, &errStr) != 0 {
		return 0, 0, cStringError(errStr)
	}
	if C.eosFastEngStreamSynchronize(e.rt.ptr, e.computeStream, &errStr) != 0 {
		return 0, 0, cStringError(errStr)
	}
	return *(*float32)(e.pinnedLoss), int(*(*int32)(e.pinnedValidCount)), nil
}

// SetLearningRate updates the device-side learning rate used by AdamW (including replayed CUDA graphs).
func (e *FastTransformerEngine) SetLearningRate(lr float32) error {
	if e == nil || e.rt == nil {
		return fmt.Errorf("FastTransformerEngine is closed")
	}
	if lr < 0 || math.IsNaN(float64(lr)) || math.IsInf(float64(lr), 0) {
		return fmt.Errorf("invalid learning rate %v", lr)
	}
	e.cfg.LearningRate = lr
	return e.rt.copyFloat32ToBuffer(e.devLR, []float32{lr})
}

// ZeroGrads zeroes the FP32 gradient slab in preparation for gradient accumulation.
func (e *FastTransformerEngine) ZeroGrads() error {
	if e == nil || e.rt == nil {
		return fmt.Errorf("FastTransformerEngine is closed")
	}
	if e.cfg.LoRARank > 0 {
		if err := e.kernels.ZeroF32(uintptr(unsafe.Pointer(e.computeStream)), uint64(e.loraGrad), e.loraTotalParams); err != nil {
			return err
		}
	} else {
		if err := e.kernels.ZeroF32(uintptr(unsafe.Pointer(e.computeStream)), uint64(e.gradSlab), e.totalParams); err != nil {
			return err
		}
	}
	var errStr *C.char
	if C.eosFastEngStreamSynchronize(e.rt.ptr, e.computeStream, &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

// AccumulateGradients runs forward + chunked CE + backward WITHOUT zeroing gradSlab,
// accumulating parameter gradients into gradSlab and returning (meanLoss, validTokens, err).
// Note that CEChunkGrad already divides this microbatch's loss and gradients by validTokens;
// for K equal-valid-token microbatches, pass gradScale = 1.0/float32(K) to StepOptimizer.
func (e *FastTransformerEngine) AccumulateGradients(tokens, targets []int32, batchSize, seqLen int) (float32, int, error) {
	if e == nil || e.rt == nil {
		return 0, 0, fmt.Errorf("FastTransformerEngine is closed")
	}
	if err := e.validateBatchShape(batchSize, seqLen); err != nil {
		return 0, 0, err
	}
	if err := e.ensureBatchOnDevice(tokens, targets, batchSize, seqLen); err != nil {
		return 0, 0, err
	}
	if e.cfg.UseCUDAGraph {
		key := fastGraphKey{batchSize: batchSize, seqLen: seqLen}
		g, ok := e.accumGraphs[key]
		if !ok {
			runtime.LockOSThread()
			var errStr *C.char
			if C.eosFastEngBeginCapture(e.rt.ptr, e.computeStream, &errStr) != 0 {
				runtime.UnlockOSThread()
				return 0, 0, cStringError(errStr)
			}
			capErr := e.runForwardBackbone(e.computeStream, batchSize, seqLen)
			if capErr == nil {
				capErr = e.runChunkedCEAndBackward(e.computeStream, batchSize, seqLen, false)
			}
			var graph C.CUgraph
			var exec C.CUgraphExec
			var endErrStr *C.char
			endRC := C.eosFastEngEndCapture(e.rt.ptr, e.computeStream, &graph, &exec, &endErrStr)
			runtime.UnlockOSThread()
			if capErr != nil {
				if endRC == 0 {
					C.eosFastEngDestroyGraph(e.rt.ptr, graph, exec)
				} else if endErrStr != nil {
					C.free(unsafe.Pointer(endErrStr))
				}
				return 0, 0, capErr
			}
			if endRC != 0 {
				return 0, 0, cStringError(endErrStr)
			}
			g = &fastCapturedGraph{graph: graph, exec: exec}
			e.accumGraphs[key] = g
		}
		var errStr *C.char
		if C.eosFastEngLaunchGraph(e.rt.ptr, g.exec, e.computeStream, &errStr) != 0 {
			return 0, 0, cStringError(errStr)
		}
	} else {
		if err := e.runForwardBackbone(e.computeStream, batchSize, seqLen); err != nil {
			return 0, 0, err
		}
		if err := e.runChunkedCEAndBackward(e.computeStream, batchSize, seqLen, false); err != nil {
			return 0, 0, err
		}
	}
	return e.readPinnedLossAndValidCount()
}

func (e *FastTransformerEngine) ensureTeacherBuffers(elems int) error {
	if elems <= e.teacherBufElems && e.dTeacherIDs != 0 && e.dTeacherProbs != 0 && e.pinnedTeacherIDs != nil && e.pinnedTeacherProbs != nil {
		return nil
	}
	for k, g := range e.distillGraphs {
		C.eosFastEngDestroyGraph(e.rt.ptr, g.graph, g.exec)
		delete(e.distillGraphs, k)
	}
	if e.pinnedTeacherIDs != nil {
		C.eosFastEngFreePinned(e.rt.ptr, e.pinnedTeacherIDs)
		e.pinnedTeacherIDs = nil
	}
	if e.pinnedTeacherProbs != nil {
		C.eosFastEngFreePinned(e.rt.ptr, e.pinnedTeacherProbs)
		e.pinnedTeacherProbs = nil
	}
	if e.dTeacherIDs != 0 {
		_ = e.rt.freeBuffer(e.dTeacherIDs)
		e.dTeacherIDs = 0
	}
	if e.dTeacherProbs != 0 {
		_ = e.rt.freeBuffer(e.dTeacherProbs)
		e.dTeacherProbs = 0
	}
	e.teacherBufElems = 0

	capElems := e.maxTokens * 16
	if elems > capElems {
		capElems = elems
	}
	bytes := alignUp(capElems*4, 256)
	dIDs, err := e.allocDeviceBytes(bytes)
	if err != nil {
		return fmt.Errorf("alloc dTeacherIDs (%d bytes): %w", bytes, err)
	}
	dProbs, err := e.allocDeviceBytes(bytes)
	if err != nil {
		_ = e.rt.freeBuffer(dIDs)
		return fmt.Errorf("alloc dTeacherProbs (%d bytes): %w", bytes, err)
	}
	var errStr *C.char
	var pIDs, pProbs unsafe.Pointer
	if C.eosFastEngAllocPinned(e.rt.ptr, C.size_t(bytes), &pIDs, &errStr) != 0 {
		_ = e.rt.freeBuffer(dIDs)
		_ = e.rt.freeBuffer(dProbs)
		return cStringError(errStr)
	}
	if C.eosFastEngAllocPinned(e.rt.ptr, C.size_t(bytes), &pProbs, &errStr) != 0 {
		C.eosFastEngFreePinned(e.rt.ptr, pIDs)
		_ = e.rt.freeBuffer(dIDs)
		_ = e.rt.freeBuffer(dProbs)
		return cStringError(errStr)
	}
	e.dTeacherIDs = dIDs
	e.dTeacherProbs = dProbs
	e.pinnedTeacherIDs = pIDs
	e.pinnedTeacherProbs = pProbs
	e.teacherBufElems = capElems
	return nil
}

func (e *FastTransformerEngine) prefetchDistillBatch(tokens, targets, teacherIDs []int32, teacherProbs []float32, topK, batchSize, seqLen int) error {
	n := batchSize * seqLen
	if len(tokens) != n {
		return fmt.Errorf("tokens len=%d want %d", len(tokens), n)
	}
	if len(targets) != n {
		return fmt.Errorf("targets len=%d want %d", len(targets), n)
	}
	elems := n * topK
	if len(teacherIDs) != elems {
		return fmt.Errorf("teacherIDs len=%d want %d", len(teacherIDs), elems)
	}
	if len(teacherProbs) != elems {
		return fmt.Errorf("teacherProbs len=%d want %d", len(teacherProbs), elems)
	}
	if err := e.ensureTeacherBuffers(elems); err != nil {
		return err
	}

	copy(unsafe.Slice((*int32)(e.pinnedTokens), n), tokens)
	copy(unsafe.Slice((*int32)(e.pinnedTargets), n), targets)
	copy(unsafe.Slice((*int32)(e.pinnedTeacherIDs), elems), teacherIDs)
	copy(unsafe.Slice((*float32)(e.pinnedTeacherProbs), elems), teacherProbs)

	var errStr *C.char
	if C.eosFastEngMemcpyHtoDAsync(e.rt.ptr, e.devTokens, e.pinnedTokens, C.size_t(n*4), e.transferStream, &errStr) != 0 {
		return cStringError(errStr)
	}
	if C.eosFastEngMemcpyHtoDAsync(e.rt.ptr, e.devTargets, e.pinnedTargets, C.size_t(n*4), e.transferStream, &errStr) != 0 {
		return cStringError(errStr)
	}
	if C.eosFastEngMemcpyHtoDAsync(e.rt.ptr, e.dTeacherIDs, e.pinnedTeacherIDs, C.size_t(elems*4), e.transferStream, &errStr) != 0 {
		return cStringError(errStr)
	}
	if C.eosFastEngMemcpyHtoDAsync(e.rt.ptr, e.dTeacherProbs, e.pinnedTeacherProbs, C.size_t(elems*4), e.transferStream, &errStr) != 0 {
		return cStringError(errStr)
	}
	if C.eosFastEngEventRecord(e.rt.ptr, e.transferEvent, e.transferStream, &errStr) != 0 {
		return cStringError(errStr)
	}
	e.hasPrefetched = false
	if C.eosFastEngStreamWaitEvent(e.rt.ptr, e.computeStream, e.transferEvent, &errStr) != 0 {
		return cStringError(errStr)
	}
	return nil
}

// AccumulateGradientsDistill runs forward + sparse top-K teacher logit KL-blended chunked CE + backward
// WITHOUT zeroing gradSlab, accumulating parameter gradients and returning (meanLoss, validTokens, err).
// Per valid row (targets[row] in [0, VocabSize)), the blended objective is:
//   L_row = (1 - distillAlpha) * (-log p_S(target)) + distillAlpha * sum_{k=0..topK-1} q_k * (-log p_S(teacherID_k))
func (e *FastTransformerEngine) AccumulateGradientsDistill(tokens, targets, teacherIDs []int32, teacherProbs []float32, topK int, distillAlpha float32, batchSize, seqLen int) (float32, int, error) {
	if e == nil || e.rt == nil {
		return 0, 0, fmt.Errorf("FastTransformerEngine is closed")
	}
	if topK < 0 {
		return 0, 0, fmt.Errorf("topK must be >= 0, got %d", topK)
	}
	if distillAlpha < 0 || distillAlpha > 1 || math.IsNaN(float64(distillAlpha)) || math.IsInf(float64(distillAlpha), 0) {
		return 0, 0, fmt.Errorf("distillAlpha must be in [0, 1], got %v", distillAlpha)
	}
	if topK == 0 || distillAlpha == 0 {
		return e.AccumulateGradients(tokens, targets, batchSize, seqLen)
	}
	if err := e.validateBatchShape(batchSize, seqLen); err != nil {
		return 0, 0, err
	}
	if err := e.prefetchDistillBatch(tokens, targets, teacherIDs, teacherProbs, topK, batchSize, seqLen); err != nil {
		return 0, 0, err
	}
	if e.cfg.UseCUDAGraph {
		key := fastDistillGraphKey{
			batchSize: batchSize,
			seqLen:    seqLen,
			topK:      topK,
			alphaBits: math.Float32bits(distillAlpha),
		}
		g, ok := e.distillGraphs[key]
		if !ok {
			runtime.LockOSThread()
			var errStr *C.char
			if C.eosFastEngBeginCapture(e.rt.ptr, e.computeStream, &errStr) != 0 {
				runtime.UnlockOSThread()
				return 0, 0, cStringError(errStr)
			}
			capErr := e.runForwardBackbone(e.computeStream, batchSize, seqLen)
			if capErr == nil {
				capErr = e.runChunkedCEAndBackwardCore(e.computeStream, batchSize, seqLen, topK, distillAlpha, false)
			}
			var graph C.CUgraph
			var exec C.CUgraphExec
			var endErrStr *C.char
			endRC := C.eosFastEngEndCapture(e.rt.ptr, e.computeStream, &graph, &exec, &endErrStr)
			runtime.UnlockOSThread()
			if capErr != nil {
				if endRC == 0 {
					C.eosFastEngDestroyGraph(e.rt.ptr, graph, exec)
				} else if endErrStr != nil {
					C.free(unsafe.Pointer(endErrStr))
				}
				return 0, 0, capErr
			}
			if endRC != 0 {
				return 0, 0, cStringError(endErrStr)
			}
			g = &fastCapturedGraph{graph: graph, exec: exec}
			e.distillGraphs[key] = g
		}
		var errStr *C.char
		if C.eosFastEngLaunchGraph(e.rt.ptr, g.exec, e.computeStream, &errStr) != 0 {
			return 0, 0, cStringError(errStr)
		}
	} else {
		if err := e.runForwardBackbone(e.computeStream, batchSize, seqLen); err != nil {
			return 0, 0, err
		}
		if err := e.runChunkedCEAndBackwardCore(e.computeStream, batchSize, seqLen, topK, distillAlpha, false); err != nil {
			return 0, 0, err
		}
	}
	return e.readPinnedLossAndValidCount()
}

// StepOptimizer scales accumulated gradients by gradScale, clips by MaxGradNorm if > 0,
// runs AdamW using devLR, syncs BF16 shadows, increments stepCount, and returns the new step count.
func (e *FastTransformerEngine) StepOptimizer(gradScale float32) (int, error) {
	if e == nil || e.rt == nil {
		return 0, fmt.Errorf("FastTransformerEngine is closed")
	}
	if gradScale <= 0 || math.IsNaN(float64(gradScale)) || math.IsInf(float64(gradScale), 0) {
		return 0, fmt.Errorf("invalid gradScale %v", gradScale)
	}
	e.stepCount++
	if err := e.runOptimizerStep(e.computeStream, gradScale); err != nil {
		e.stepCount--
		return e.stepCount, err
	}
	var errStr *C.char
	if C.eosFastEngStreamSynchronize(e.rt.ptr, e.computeStream, &errStr) != 0 {
		return e.stepCount, cStringError(errStr)
	}
	return e.stepCount, nil
}

// TrainStep executes one complete forward + chunked cross-entropy + backward + AdamW step.
// When UseCUDAGraph is enabled, the first call per (batchSize, seqLen) captures the full
// training graph and subsequent calls replay it in a single launch.
func (e *FastTransformerEngine) TrainStep(tokens, targets []int32, batchSize, seqLen int) (FastTransformerStepResult, error) {
	if err := e.validateBatchShape(batchSize, seqLen); err != nil {
		return FastTransformerStepResult{}, err
	}
	if err := e.ensureBatchOnDevice(tokens, targets, batchSize, seqLen); err != nil {
		return FastTransformerStepResult{}, err
	}

	e.stepCount++
	replayed := false

	if e.cfg.UseCUDAGraph {
		key := fastGraphKey{batchSize: batchSize, seqLen: seqLen}
		g, ok := e.graphs[key]
		if !ok {
			runtime.LockOSThread()
			var errStr *C.char
			if C.eosFastEngBeginCapture(e.rt.ptr, e.computeStream, &errStr) != 0 {
				runtime.UnlockOSThread()
				return FastTransformerStepResult{}, cStringError(errStr)
			}
			capErr := e.runForwardBackbone(e.computeStream, batchSize, seqLen)
			if capErr == nil {
				capErr = e.runChunkedCEAndBackward(e.computeStream, batchSize, seqLen, true)
			}
			if capErr == nil {
				capErr = e.runOptimizerStep(e.computeStream, 1.0)
			}
			var graph C.CUgraph
			var exec C.CUgraphExec
			var endErrStr *C.char
			endRC := C.eosFastEngEndCapture(e.rt.ptr, e.computeStream, &graph, &exec, &endErrStr)
			runtime.UnlockOSThread()
			if capErr != nil {
				if endRC == 0 {
					C.eosFastEngDestroyGraph(e.rt.ptr, graph, exec)
				} else if endErrStr != nil {
					C.free(unsafe.Pointer(endErrStr))
				}
				return FastTransformerStepResult{}, capErr
			}
			if endRC != 0 {
				return FastTransformerStepResult{}, cStringError(endErrStr)
			}
			g = &fastCapturedGraph{graph: graph, exec: exec}
			e.graphs[key] = g
		}
		var errStr *C.char
		if C.eosFastEngLaunchGraph(e.rt.ptr, g.exec, e.computeStream, &errStr) != 0 {
			return FastTransformerStepResult{}, cStringError(errStr)
		}
		replayed = ok
	} else {
		if err := e.runForwardBackbone(e.computeStream, batchSize, seqLen); err != nil {
			return FastTransformerStepResult{}, err
		}
		if err := e.runChunkedCEAndBackward(e.computeStream, batchSize, seqLen, true); err != nil {
			return FastTransformerStepResult{}, err
		}
		if err := e.runOptimizerStep(e.computeStream, 1.0); err != nil {
			return FastTransformerStepResult{}, err
		}
	}

	loss, err := e.readPinnedLoss()
	if err != nil {
		return FastTransformerStepResult{}, err
	}
	return FastTransformerStepResult{
		Loss:        loss,
		Step:        e.stepCount,
		GraphReplay: replayed,
	}, nil
}

// EvalLoss runs forward + Pass-1 chunked CE loss evaluation without mutating gradients or optimizer state.
func (e *FastTransformerEngine) EvalLoss(tokens, targets []int32, batchSize, seqLen int) (float32, int, error) {
	if e == nil || e.rt == nil {
		return 0, 0, fmt.Errorf("FastTransformerEngine is closed")
	}
	if e.cfg.EmbeddingOnly || e.cfg.UseQ4Base {
		return 0, 0, fmt.Errorf("EvalLoss disabled on EmbeddingOnly/UseQ4Base engine")
	}
	if err := e.validateBatchShape(batchSize, seqLen); err != nil {
		return 0, 0, err
	}
	if err := e.ensureBatchOnDevice(tokens, targets, batchSize, seqLen); err != nil {
		return 0, 0, err
	}
	if err := e.runForwardBackbone(e.computeStream, batchSize, seqLen); err != nil {
		return 0, 0, err
	}
	cfg := e.cfg
	n := batchSize * seqLen
	d := cfg.ModelDim
	bf16 := cfg.UseBF16
	elemSize := e.actElemSize()
	s := uintptr(unsafe.Pointer(e.computeStream))

	if err := e.kernels.ZeroF32(s, uint64(e.devLoss), 1); err != nil {
		return 0, 0, err
	}
	if err := e.kernels.ZeroF32(s, uint64(e.devValidCount), 1); err != nil {
		return 0, 0, err
	}
	lmWBase := e.weightPtr(e.lmHead)
	vChunk := cfg.VocabChunkSize
	for vStart := 0; vStart < cfg.VocabSize; vStart += vChunk {
		vc := cfg.VocabSize - vStart
		if vc > vChunk {
			vc = vChunk
		}
		wSlice := lmWBase + C.CUdeviceptr(vStart*d*elemSize)
		if err := e.gemmAct(e.computeStream, e.finalNormOut, wSlice, e.chunkLogits, n, vc, d, false, true, 1.0, 0.0); err != nil {
			return 0, 0, err
		}
		if err := e.kernels.CEChunkStatsSoftcap(s, uint64(e.chunkLogits), uint64(e.devTargets), uint64(e.ceRowMax), uint64(e.ceRowSumExp), uint64(e.ceTargetLogit), uint64(e.devValidCount), n, vStart, vc, cfg.VocabSize, cfg.FinalLogitSoftcap, vStart == 0, bf16); err != nil {
			return 0, 0, err
		}
	}
	if err := e.kernels.CEEvalLoss(s, uint64(e.devTargets), uint64(e.ceRowMax), uint64(e.ceRowSumExp), uint64(e.ceTargetLogit), uint64(e.devValidCount), uint64(e.devLoss), n, cfg.VocabSize); err != nil {
		return 0, 0, err
	}
	return e.readPinnedLossAndValidCount()
}

// ComputeGradients runs forward + chunked CE + backward without updating parameters,
// leaving FP32 gradients in gradSlab for inspection or finite-difference checks.
func (e *FastTransformerEngine) ComputeGradients(tokens, targets []int32, batchSize, seqLen int) (float32, error) {
	if err := e.validateBatchShape(batchSize, seqLen); err != nil {
		return 0, err
	}
	if err := e.ensureBatchOnDevice(tokens, targets, batchSize, seqLen); err != nil {
		return 0, err
	}
	if err := e.runForwardBackbone(e.computeStream, batchSize, seqLen); err != nil {
		return 0, err
	}
	if err := e.runChunkedCEAndBackward(e.computeStream, batchSize, seqLen, true); err != nil {
		return 0, err
	}
	return e.readPinnedLoss()
}

// ExportWeightsF32 downloads the FP32 master parameter slab and returns named copies of each weight tensor.
func (e *FastTransformerEngine) ExportWeightsF32() (map[string][]float32, error) {
	if e == nil || e.rt == nil {
		return nil, fmt.Errorf("FastTransformerEngine is closed")
	}
	if err := e.rt.synchronize(); err != nil {
		return nil, err
	}
	params, err := e.ReadMasterParams()
	if err != nil {
		return nil, err
	}
	out := make(map[string][]float32, len(e.paramOrder))
	for _, name := range e.paramOrder {
		r := e.paramMap[name]
		buf := make([]float32, r.size)
		copy(buf, params[r.offset:r.offset+r.size])
		out[name] = buf
	}
	return out, nil
}

// LoadWeightsF32 validates and loads named FP32 tensors into masterParams (and syncs BF16 shadows).
func (e *FastTransformerEngine) LoadWeightsF32(weights map[string][]float32) error {
	if e == nil || e.rt == nil {
		return fmt.Errorf("FastTransformerEngine is closed")
	}
	if e.masterParams == 0 && e.bf16Params != 0 {
		bf16Host := make([]uint16, e.totalParams)
		for _, name := range e.paramOrder {
			r := e.paramMap[name]
			w, ok := weights[name]
			if !ok {
				return fmt.Errorf("LoadWeightsF32 missing parameter %q", name)
			}
			if len(w) != r.size {
				return fmt.Errorf("LoadWeightsF32 parameter %q len=%d want %d", name, len(w), r.size)
			}
			dst := bf16Host[r.offset : r.offset+r.size]
			for i, v := range w {
				dst[i] = f32ToBF16Host(v)
			}
		}
		return e.copyUint16ToDevice(e.bf16Params, bf16Host)
	}
	params := make([]float32, e.totalParams)
	for _, name := range e.paramOrder {
		r := e.paramMap[name]
		w, ok := weights[name]
		if !ok {
			return fmt.Errorf("LoadWeightsF32 missing parameter %q", name)
		}
		if len(w) != r.size {
			return fmt.Errorf("LoadWeightsF32 parameter %q len=%d want %d", name, len(w), r.size)
		}
		copy(params[r.offset:r.offset+r.size], w)
	}
	return e.WriteMasterParams(params)
}

// LoRAParams returns the total number of trainable LoRA adapter elements (0 if LoRA is disabled).
func (e *FastTransformerEngine) LoRAParams() int {
	if e == nil || e.cfg.LoRARank <= 0 {
		return 0
	}
	return e.loraLogicalParams
}

// ExportLoRAF32 downloads the FP32 LoRA adapter slab and returns named copies of each lora_A / lora_B tensor.
func (e *FastTransformerEngine) ExportLoRAF32() (map[string][]float32, error) {
	if e == nil || e.rt == nil {
		return nil, fmt.Errorf("FastTransformerEngine is closed")
	}
	if e.cfg.LoRARank <= 0 {
		return nil, fmt.Errorf("LoRA is disabled (LoRARank=%d)", e.cfg.LoRARank)
	}
	params, err := e.readLoRAMasterParams()
	if err != nil {
		return nil, err
	}
	out := make(map[string][]float32, len(e.loraParamOrder))
	for _, name := range e.loraParamOrder {
		r := e.loraParamMap[name]
		buf := make([]float32, r.size)
		copy(buf, params[r.offset:r.offset+r.size])
		out[name] = buf
	}
	return out, nil
}

// LoadLoRAF32 validates and loads named FP32 LoRA adapter tensors into loraMaster (and syncs loraBF16).
func (e *FastTransformerEngine) LoadLoRAF32(weights map[string][]float32) error {
	if e == nil || e.rt == nil {
		return fmt.Errorf("FastTransformerEngine is closed")
	}
	if e.cfg.LoRARank <= 0 {
		return fmt.Errorf("LoRA is disabled (LoRARank=%d)", e.cfg.LoRARank)
	}
	params := make([]float32, e.loraTotalParams)
	for _, name := range e.loraParamOrder {
		r := e.loraParamMap[name]
		w, ok := weights[name]
		if !ok {
			return fmt.Errorf("LoadLoRAF32 missing parameter %q", name)
		}
		if len(w) != r.size {
			return fmt.Errorf("LoadLoRAF32 parameter %q len=%d want %d", name, len(w), r.size)
		}
		copy(params[r.offset:r.offset+r.size], w)
	}
	return e.writeLoRAMasterParams(params)
}

// ResetLoRA re-initializes lora_A (Kaiming uniform with bound 1/sqrt(inDim)) and lora_B (zeros),
// zeroes LoRA optimizer moments and gradients, and resets the step counter while keeping any
// cached CUDA graphs valid.
func (e *FastTransformerEngine) ResetLoRA(seed int64) error {
	if e == nil || e.rt == nil {
		return fmt.Errorf("FastTransformerEngine is closed")
	}
	if e.cfg.LoRARank <= 0 {
		return fmt.Errorf("LoRA is disabled (LoRARank=%d)", e.cfg.LoRARank)
	}
	rng := rand.New(rand.NewSource(seed))
	params := make([]float32, e.loraTotalParams)
	initPair := func(p fastLoRAPair) {
		if !p.enabled {
			return
		}
		bound := 1.0 / math.Sqrt(float64(p.inDim))
		for i := 0; i < p.a.size; i++ {
			params[p.a.offset+i] = float32((rng.Float64()*2.0 - 1.0) * bound)
		}
		// lora_B stays exact 0.0.
	}
	for l := range e.layerLoRAs {
		ll := &e.layerLoRAs[l]
		initPair(ll.q)
		initPair(ll.k)
		initPair(ll.v)
		initPair(ll.o)
		initPair(ll.gate)
		initPair(ll.up)
		initPair(ll.down)
	}
	if err := e.writeLoRAMasterParams(params); err != nil {
		return err
	}
	cs := uintptr(unsafe.Pointer(e.computeStream))
	if err := e.kernels.ZeroF32(cs, uint64(e.loraM), e.loraTotalParams); err != nil {
		return err
	}
	if err := e.kernels.ZeroF32(cs, uint64(e.loraV), e.loraTotalParams); err != nil {
		return err
	}
	if err := e.kernels.ZeroF32(cs, uint64(e.loraGrad), e.loraTotalParams); err != nil {
		return err
	}
	if err := e.kernels.ZeroF32(cs, uint64(e.devStep), 1); err != nil {
		return err
	}
	if err := e.rt.copyFloat32ToBuffer(e.devInvCorr, []float32{1.0, 1.0}); err != nil {
		return err
	}
	e.stepCount = 0
	return e.rt.synchronize()
}

const fastTransformerCheckpointMagic = "EOSFTC01"

type fastCheckpointParamHeader struct {
	Name   string `json:"name"`
	Offset int    `json:"offset"`
	Size   int    `json:"size"`
}

type fastTransformerCheckpointHeader struct {
	Version      int                         `json:"version"`
	Config       FastTransformerConfig       `json:"config"`
	StepCount    int                         `json:"step_count"`
	LearningRate float32                     `json:"learning_rate"`
	TotalParams  int                         `json:"total_params"`
	DecayCutoff  int                         `json:"decay_cutoff"`
	Params       []fastCheckpointParamHeader `json:"params"`
}

func writeFloat32SliceLE(w io.Writer, data []float32) error {
	const chunkElems = 16384
	buf := make([]byte, chunkElems*4)
	for off := 0; off < len(data); off += chunkElems {
		end := off + chunkElems
		if end > len(data) {
			end = len(data)
		}
		n := end - off
		for i := 0; i < n; i++ {
			binary.LittleEndian.PutUint32(buf[i*4:(i+1)*4], math.Float32bits(data[off+i]))
		}
		if _, err := w.Write(buf[:n*4]); err != nil {
			return err
		}
	}
	return nil
}

func readFloat32SliceLE(r io.Reader, count int) ([]float32, error) {
	out := make([]float32, count)
	const chunkElems = 16384
	buf := make([]byte, chunkElems*4)
	for off := 0; off < count; off += chunkElems {
		end := off + chunkElems
		if end > count {
			end = count
		}
		n := end - off
		if _, err := io.ReadFull(r, buf[:n*4]); err != nil {
			return nil, err
		}
		for i := 0; i < n; i++ {
			out[off+i] = math.Float32frombits(binary.LittleEndian.Uint32(buf[i*4 : (i+1)*4]))
		}
	}
	return out, nil
}

// ExportCheckpoint writes a resumable binary checkpoint containing config, step count,
// learning rate, FP32 master weights, and AdamW first/second moment slabs.
func (e *FastTransformerEngine) ExportCheckpoint(path string) error {
	if e == nil || e.rt == nil {
		return fmt.Errorf("FastTransformerEngine is closed")
	}
	if e.cfg.LoRARank > 0 {
		return fmt.Errorf("ExportCheckpoint is not supported in LoRA mode; use ExportLoRAF32")
	}
	if path == "" {
		return fmt.Errorf("ExportCheckpoint: empty path")
	}
	if err := e.rt.synchronize(); err != nil {
		return err
	}
	master, err := e.ReadMasterParams()
	if err != nil {
		return err
	}
	mHost := make([]float32, e.totalParams)
	if err := e.rt.downloadFloat32(mHost, e.mSlab); err != nil {
		return err
	}
	vHost := make([]float32, e.totalParams)
	if err := e.rt.downloadFloat32(vHost, e.vSlab); err != nil {
		return err
	}

	hdr := fastTransformerCheckpointHeader{
		Version:      1,
		Config:       e.cfg,
		StepCount:    e.stepCount,
		LearningRate: e.cfg.LearningRate,
		TotalParams:  e.totalParams,
		DecayCutoff:  e.decayCutoff,
		Params:       make([]fastCheckpointParamHeader, len(e.paramOrder)),
	}
	for i, name := range e.paramOrder {
		r := e.paramMap[name]
		hdr.Params[i] = fastCheckpointParamHeader{Name: name, Offset: r.offset, Size: r.size}
	}
	hdrBytes, err := json.Marshal(hdr)
	if err != nil {
		return err
	}

	dir := filepath.Dir(path)
	if dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0755); err != nil {
			return err
		}
	}
	tmp, err := os.CreateTemp(dir, ".ckpt-*.tmp")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()

	bw := bufio.NewWriterSize(tmp, 1<<20)
	if _, err := bw.WriteString(fastTransformerCheckpointMagic); err != nil {
		_ = tmp.Close()
		return err
	}
	var lenBuf [4]byte
	binary.LittleEndian.PutUint32(lenBuf[:], uint32(len(hdrBytes)))
	if _, err := bw.Write(lenBuf[:]); err != nil {
		_ = tmp.Close()
		return err
	}
	if _, err := bw.Write(hdrBytes); err != nil {
		_ = tmp.Close()
		return err
	}
	for _, slab := range [][]float32{master, mHost, vHost} {
		if err := writeFloat32SliceLE(bw, slab); err != nil {
			_ = tmp.Close()
			return err
		}
	}
	if err := bw.Flush(); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpPath, path); err != nil {
		return err
	}
	cleanup = false
	return nil
}

func readCheckpointHeader(r io.Reader) (fastTransformerCheckpointHeader, error) {
	var magic [8]byte
	if _, err := io.ReadFull(r, magic[:]); err != nil {
		return fastTransformerCheckpointHeader{}, err
	}
	if string(magic[:]) != fastTransformerCheckpointMagic {
		return fastTransformerCheckpointHeader{}, fmt.Errorf("invalid checkpoint magic %q", string(magic[:]))
	}
	var lenBuf [4]byte
	if _, err := io.ReadFull(r, lenBuf[:]); err != nil {
		return fastTransformerCheckpointHeader{}, err
	}
	hdrLen := binary.LittleEndian.Uint32(lenBuf[:])
	if hdrLen == 0 || hdrLen > 64<<20 {
		return fastTransformerCheckpointHeader{}, fmt.Errorf("invalid checkpoint header len %d", hdrLen)
	}
	hdrBytes := make([]byte, hdrLen)
	if _, err := io.ReadFull(r, hdrBytes); err != nil {
		return fastTransformerCheckpointHeader{}, err
	}
	var hdr fastTransformerCheckpointHeader
	if err := json.Unmarshal(hdrBytes, &hdr); err != nil {
		return fastTransformerCheckpointHeader{}, err
	}
	if hdr.Version != 1 {
		return fastTransformerCheckpointHeader{}, fmt.Errorf("unsupported checkpoint version %d", hdr.Version)
	}
	if hdr.TotalParams <= 0 {
		return fastTransformerCheckpointHeader{}, fmt.Errorf("invalid checkpoint total_params %d", hdr.TotalParams)
	}
	return hdr, nil
}

// LoadFastTransformerCheckpointWeights reads a checkpoint file and extracts its config and named FP32 weights.
func LoadFastTransformerCheckpointWeights(path string) (FastTransformerConfig, map[string][]float32, error) {
	f, err := os.Open(path)
	if err != nil {
		return FastTransformerConfig{}, nil, err
	}
	defer f.Close()

	br := bufio.NewReaderSize(f, 1<<20)
	hdr, err := readCheckpointHeader(br)
	if err != nil {
		return FastTransformerConfig{}, nil, err
	}
	master, err := readFloat32SliceLE(br, hdr.TotalParams)
	if err != nil {
		return FastTransformerConfig{}, nil, err
	}
	out := make(map[string][]float32, len(hdr.Params))
	for _, p := range hdr.Params {
		if p.Offset < 0 || p.Size < 0 || p.Offset+p.Size > len(master) {
			return FastTransformerConfig{}, nil, fmt.Errorf("checkpoint param %q out of bounds [%d+%d > %d]", p.Name, p.Offset, p.Size, len(master))
		}
		buf := make([]float32, p.Size)
		copy(buf, master[p.Offset:p.Offset+p.Size])
		out[p.Name] = buf
	}
	return hdr.Config, out, nil
}

// LoadCheckpoint restores weights, AdamW moment slabs, step count, and learning rate from a checkpoint file.
func (e *FastTransformerEngine) LoadCheckpoint(path string) error {
	if e == nil || e.rt == nil {
		return fmt.Errorf("FastTransformerEngine is closed")
	}
	if e.cfg.LoRARank > 0 {
		return fmt.Errorf("LoadCheckpoint is not supported in LoRA mode; use LoadLoRAF32")
	}
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()

	br := bufio.NewReaderSize(f, 1<<20)
	hdr, err := readCheckpointHeader(br)
	if err != nil {
		return err
	}
	if hdr.TotalParams != e.totalParams || hdr.DecayCutoff != e.decayCutoff {
		return fmt.Errorf("checkpoint layout mismatch: totalParams=%d/%d decayCutoff=%d/%d", hdr.TotalParams, e.totalParams, hdr.DecayCutoff, e.decayCutoff)
	}
	if hdr.Config.VocabSize != e.cfg.VocabSize || hdr.Config.ModelDim != e.cfg.ModelDim || hdr.Config.FFNDim != e.cfg.FFNDim ||
		hdr.Config.NumLayers != e.cfg.NumLayers || hdr.Config.NumQHeads != e.cfg.NumQHeads || hdr.Config.NumKVHeads != e.cfg.NumKVHeads ||
		hdr.Config.UseRMSNorm != e.cfg.UseRMSNorm || hdr.Config.UseSwiGLU != e.cfg.UseSwiGLU || hdr.Config.TieEmbeddings != e.cfg.TieEmbeddings ||
		hdr.Config.UseQKNorm != e.cfg.UseQKNorm {
		return fmt.Errorf("checkpoint architecture mismatch with engine config")
	}
	if len(hdr.Params) != len(e.paramOrder) {
		return fmt.Errorf("checkpoint param count=%d want %d", len(hdr.Params), len(e.paramOrder))
	}
	for i, p := range hdr.Params {
		name := e.paramOrder[i]
		r := e.paramMap[name]
		if p.Name != name || p.Offset != r.offset || p.Size != r.size {
			return fmt.Errorf("checkpoint param[%d]=(%s,%d,%d) want (%s,%d,%d)", i, p.Name, p.Offset, p.Size, name, r.offset, r.size)
		}
	}

	master, err := readFloat32SliceLE(br, e.totalParams)
	if err != nil {
		return err
	}
	mHost, err := readFloat32SliceLE(br, e.totalParams)
	if err != nil {
		return err
	}
	vHost, err := readFloat32SliceLE(br, e.totalParams)
	if err != nil {
		return err
	}

	if err := e.WriteMasterParams(master); err != nil {
		return err
	}
	if err := e.rt.copyFloat32ToBuffer(e.mSlab, mHost); err != nil {
		return err
	}
	if err := e.rt.copyFloat32ToBuffer(e.vSlab, vHost); err != nil {
		return err
	}
	if err := e.rt.copyInt32ToBuffer(e.devStep, []int32{int32(hdr.StepCount)}); err != nil {
		return err
	}
	invC1, invC2 := float32(1.0), float32(1.0)
	if hdr.StepCount > 0 {
		c1 := 1.0 - math.Pow(float64(e.cfg.Beta1), float64(hdr.StepCount))
		c2 := 1.0 - math.Pow(float64(e.cfg.Beta2), float64(hdr.StepCount))
		if c1 > 1e-12 {
			invC1 = float32(1.0 / c1)
		}
		if c2 > 1e-12 {
			invC2 = float32(1.0 / c2)
		}
	}
	if err := e.rt.copyFloat32ToBuffer(e.devInvCorr, []float32{invC1, invC2}); err != nil {
		return err
	}
	if err := e.SetLearningRate(hdr.LearningRate); err != nil {
		return err
	}
	e.stepCount = hdr.StepCount
	e.hasPrefetched = false
	return e.ZeroGrads()
}

// LoadWeightsQ4 uploads frozen group-quantized Q4 base matrices into slabQ4Data/slabQ4Scales
// and converts 1D norm vectors to BF16 in bf16Params.
func (e *FastTransformerEngine) LoadWeightsQ4(q4Weights map[string]FastQ4Weight, normsF32 map[string][]float32) error {
	if e == nil || e.rt == nil {
		return fmt.Errorf("FastTransformerEngine is closed")
	}
	if !e.cfg.UseQ4Base {
		return fmt.Errorf("LoadWeightsQ4 requires UseQ4Base=true")
	}
	uploadQ4Slice := func(dstDataOff, dstScaleOff, rows, cols, wantDataBytes, wantScaleElems int, w FastQ4Weight, label string) error {
		gs := w.GroupSize
		if gs == 0 {
			gs = e.cfg.Q4GroupSize
		}
		if gs != e.cfg.Q4GroupSize {
			return fmt.Errorf("LoadWeightsQ4 %q group_size=%d want %d", label, gs, e.cfg.Q4GroupSize)
		}
		if w.Rows != rows || w.Cols != cols {
			return fmt.Errorf("LoadWeightsQ4 %q shape=[%d,%d] want [%d,%d]", label, w.Rows, w.Cols, rows, cols)
		}
		if len(w.Q4) != wantDataBytes {
			return fmt.Errorf("LoadWeightsQ4 %q q4 bytes=%d want %d", label, len(w.Q4), wantDataBytes)
		}
		if len(w.Scales) != wantScaleElems {
			return fmt.Errorf("LoadWeightsQ4 %q scales=%d want %d", label, len(w.Scales), wantScaleElems)
		}
		if err := e.copyBytesToDevice(e.slabQ4Data+C.CUdeviceptr(dstDataOff), w.Q4); err != nil {
			return err
		}
		return e.rt.copyFloat32ToBuffer(e.slabQ4Scales+C.CUdeviceptr(dstScaleOff*4), w.Scales)
	}
	uploadQ4Full := func(name string, dst fastQ4ParamRange) error {
		w, ok := q4Weights[name]
		if !ok {
			return fmt.Errorf("LoadWeightsQ4 missing Q4 weight %q", name)
		}
		return uploadQ4Slice(dst.dataOff, dst.scaleOff, dst.rows, dst.cols, dst.dataBytes, dst.scaleElems, w, name)
	}

	if err := uploadQ4Full("tok_embed", e.tokEmbedQ4); err != nil {
		return err
	}
	if !e.cfg.TieEmbeddings && !e.cfg.EmbeddingOnly {
		if err := uploadQ4Full("lm_head", e.lmHeadQ4); err != nil {
			return err
		}
	}
	for l := 0; l < e.cfg.NumLayers; l++ {
		lq := e.layerQ4s[l]
		if err := uploadQ4Full(fmt.Sprintf("layer.%d.wq", l), lq.wq); err != nil {
			return err
		}
		if err := uploadQ4Full(fmt.Sprintf("layer.%d.wk", l), lq.wk); err != nil {
			return err
		}
		if err := uploadQ4Full(fmt.Sprintf("layer.%d.wv", l), lq.wv); err != nil {
			return err
		}
		if err := uploadQ4Full(fmt.Sprintf("layer.%d.wo", l), lq.wo); err != nil {
			return err
		}
		if e.cfg.UseSwiGLU {
			guName := fmt.Sprintf("layer.%d.wgate_up", l)
			if _, hasConcat := q4Weights[guName]; hasConcat {
				if err := uploadQ4Full(guName, lq.wGateUp); err != nil {
					return err
				}
			} else {
				gateName := fmt.Sprintf("layer.%d.wgate", l)
				upName := fmt.Sprintf("layer.%d.wup", l)
				wg, okG := q4Weights[gateName]
				wu, okU := q4Weights[upName]
				if !okG || !okU {
					return fmt.Errorf("LoadWeightsQ4 missing %q (or %q + %q)", guName, gateName, upName)
				}
				ffn := e.cfg.FFNDim
				halfBytes := lq.wGateUp.dataBytes / 2
				halfScales := lq.wGateUp.scaleElems / 2
				if err := uploadQ4Slice(lq.wGateUp.dataOff, lq.wGateUp.scaleOff, ffn, e.cfg.ModelDim, halfBytes, halfScales, wg, gateName); err != nil {
					return err
				}
				if err := uploadQ4Slice(lq.wGateUp.dataOff+halfBytes, lq.wGateUp.scaleOff+halfScales, ffn, e.cfg.ModelDim, halfBytes, halfScales, wu, upName); err != nil {
					return err
				}
			}
		} else {
			if err := uploadQ4Full(fmt.Sprintf("layer.%d.w1", l), lq.w1); err != nil {
				return err
			}
		}
		if err := uploadQ4Full(fmt.Sprintf("layer.%d.wdown", l), lq.wDown); err != nil {
			return err
		}
	}

	if e.masterParams == 0 && e.bf16Params != 0 {
		bf16Host := make([]uint16, e.totalParams)
		for _, name := range e.paramOrder {
			r := e.paramMap[name]
			w, ok := normsF32[name]
			if !ok {
				return fmt.Errorf("LoadWeightsQ4 missing norm parameter %q", name)
			}
			if len(w) != r.size {
				return fmt.Errorf("LoadWeightsQ4 norm %q len=%d want %d", name, len(w), r.size)
			}
			dst := bf16Host[r.offset : r.offset+r.size]
			for i, v := range w {
				dst[i] = f32ToBF16Host(v)
			}
		}
		return e.copyUint16ToDevice(e.bf16Params, bf16Host)
	}
	params := make([]float32, e.totalParams)
	for _, name := range e.paramOrder {
		r := e.paramMap[name]
		w, ok := normsF32[name]
		if !ok {
			return fmt.Errorf("LoadWeightsQ4 missing norm parameter %q", name)
		}
		if len(w) != r.size {
			return fmt.Errorf("LoadWeightsQ4 norm %q len=%d want %d", name, len(w), r.size)
		}
		copy(params[r.offset:r.offset+r.size], w)
	}
	return e.WriteMasterParams(params)
}

// BackwardFromHidden runs reverse-mode backpropagation from explicit final-norm hidden
// gradients ([batchSize * seqLen * ModelDim] FP32) using activations saved during ForwardHidden.
func (e *FastTransformerEngine) BackwardFromHidden(dFinalNormOut []float32, batchSize, seqLen int, zeroGrads bool) error {
	if e == nil || e.rt == nil {
		return fmt.Errorf("FastTransformerEngine is closed")
	}
	if err := e.validateBatchShape(batchSize, seqLen); err != nil {
		return err
	}
	n := batchSize * seqLen
	d := e.cfg.ModelDim
	if len(dFinalNormOut) != n*d {
		return fmt.Errorf("BackwardFromHidden grad len = %d, want %d", len(dFinalNormOut), n*d)
	}

	stream := e.computeStream
	s := uintptr(unsafe.Pointer(stream))
	cfg := e.cfg

	if zeroGrads {
		if cfg.LoRARank > 0 {
			if err := e.kernels.ZeroF32(s, uint64(e.loraGrad), e.loraTotalParams); err != nil {
				return err
			}
		} else {
			if err := e.kernels.ZeroF32(s, uint64(e.gradSlab), e.totalParams); err != nil {
				return err
			}
		}
	}

	if cfg.UseBF16 {
		f32Buf := e.dHiddenF32
		if f32Buf == 0 {
			f32Buf = e.dQF32
		}
		if err := e.rt.copyFloat32ToBuffer(f32Buf, dFinalNormOut); err != nil {
			return err
		}
		if err := e.kernels.F32ToBF16(s, uint64(f32Buf), uint64(e.dFinalNormOut), n*d); err != nil {
			return err
		}
	} else {
		if err := e.rt.copyFloat32ToBuffer(e.dFinalNormOut, dFinalNormOut); err != nil {
			return err
		}
	}

	if err := e.backwardNorm(stream, e.dFinalNormOut, e.finalPreNorm, e.finalNormW, e.finalNormB, e.finalMean, e.finalInvRms, e.dH, n); err != nil {
		return err
	}

	logicalLayers := len(e.schedule)
	for l := logicalLayers - 1; l >= 0; l-- {
		physIdx := e.schedule[l]
		var acts fastLayerActBufs
		if cfg.ActivationCheckpointing {
			acts = e.layerActs[0]
			hOut := e.finalPreNorm
			if l+1 < logicalLayers {
				hOut = e.layerIn[l+1]
			}
			if err := e.forwardLayer(stream, l, physIdx, batchSize, seqLen, e.layerIn[l], acts, hOut, false, false, fastParamRange{}, 0, 0, true); err != nil {
				return err
			}
		} else {
			acts = e.layerActs[l]
		}
		if err := e.backwardLayer(stream, l, physIdx, batchSize, seqLen, e.layerIn[l], acts); err != nil {
			return err
		}
	}

	if cfg.LoRARank == 0 && !cfg.UseQ4Base {
		if err := e.kernels.EmbedScatterBwd(s, uint64(e.devTokens), uint64(e.dH), uint64(e.gradPtr(e.tokEmbed)), n, d, cfg.VocabSize, cfg.UseBF16); err != nil {
			return err
		}
	}
	return e.rt.synchronize()
}

// ForwardHidden runs the forward backbone and final norm, returning [batchSize * seqLen * ModelDim] FP32 hidden states.
func (e *FastTransformerEngine) ForwardHidden(tokens []int32, batchSize, seqLen int) ([]float32, error) {
	if err := e.validateBatchShape(batchSize, seqLen); err != nil {
		return nil, err
	}
	if err := e.ensureBatchOnDevice(tokens, nil, batchSize, seqLen); err != nil {
		return nil, err
	}
	if err := e.runForwardBackbone(e.computeStream, batchSize, seqLen); err != nil {
		return nil, err
	}
	n := batchSize * seqLen * e.cfg.ModelDim
	out := make([]float32, n)
	src := e.finalNormOut
	if e.cfg.UseBF16 {
		if err := e.kernels.BF16ToF32(uintptr(unsafe.Pointer(e.computeStream)), uint64(e.finalNormOut), uint64(e.dQF32), n); err != nil {
			return nil, err
		}
		src = e.dQF32
	}
	if err := e.rt.synchronize(); err != nil {
		return nil, err
	}
	if err := e.rt.downloadFloat32(out, src); err != nil {
		return nil, err
	}
	return out, nil
}
