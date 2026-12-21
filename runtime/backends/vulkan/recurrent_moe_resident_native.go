//go:build (linux || windows) && cgo

package vulkan

/*
#include "recurrent_moe_vk.h"
*/
import "C"

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"strings"
	"sync"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

const (
	vkRecurrentMoEMaxBatch   = 16
	vkRecurrentMoETopKBlocks = 32
	vkRecurrentMoETopKWords  = 64 + 64 + 4
	vkRecurrentMoERouterOK   = math.MaxInt32
)

// RecurrentMoEResidentStats reports Vulkan resident RecurrentMoE memory and execution telemetry.
type RecurrentMoEResidentStats struct {
	Device                 string
	Packing                backend.ExpertPacking
	TQ3NormBytes           int
	ResidentExpertBytes    uint64
	StartupExpertBytes     uint64
	ReusedExpertBytes      uint64
	ResidentVocabHeadBytes uint64
	TotalDeviceBufferBytes uint64
	ExpertEvaluations      uint64
	RoutedDecodeTokens     uint64
	RoutedDecodeNanos      uint64
	VocabHeadEvaluations   uint64
	UsingSubgroups         bool
	SubgroupSize           uint32
}

var (
	_ backend.ResidentExpertExecutor        = (*RecurrentMoEResident)(nil)
	_ backend.ResidentExpertBlockExecutor   = (*RecurrentMoEResident)(nil)
	_ backend.ResidentSharedExpertExecutor  = (*RecurrentMoEResident)(nil)
	_ backend.ResidentRouterPrefillExecutor = (*RecurrentMoEResident)(nil)
	_ backend.DeltaNetPrefillExecutor       = (*RecurrentMoEResident)(nil)
	_ backend.ResidualMixExecutor           = (*RecurrentMoEResident)(nil)
	_ backend.IndexedAttentionExecutor      = (*RecurrentMoEResident)(nil)
	_ backend.DeltaNetDecodeExecutor        = (*RecurrentMoEResident)(nil)
	_ backend.DeltaNetZeroDecodeExecutor    = (*RecurrentMoEResident)(nil)
	_ backend.RecurrentMoERoutedDecodeExecutor     = (*RecurrentMoEResident)(nil)
	_ backend.RecurrentMoEGreedyReadoutExecutor    = (*RecurrentMoEResident)(nil)
	_ backend.RecurrentMoEBatchExecutor            = (*RecurrentMoEResident)(nil)
	_ backend.RecurrentMoECompactReadoutExecutor   = (*RecurrentMoEResident)(nil)
	_ backend.RecurrentMoELoRAManager              = (*RecurrentMoEResident)(nil)
	_ backend.ResidentSoftcapExecutor             = (*RecurrentMoEResident)(nil)

	_ backend.DeltaNetDecodeSession         = (*vkRecurrentMoESession)(nil)
	_ backend.IndexedAttentionDecodeSession = (*vkRecurrentMoESession)(nil)
	_ backend.RecurrentMoERoutedDecodeSession      = (*vkRecurrentMoESession)(nil)
	_ backend.RecurrentMoEGreedyReadoutSession     = (*vkRecurrentMoESession)(nil)
	_ backend.RecurrentMoEResidentPrefillSession   = (*vkRecurrentMoESession)(nil)
	_ backend.RecurrentMoECloneableSession         = (*vkRecurrentMoESession)(nil)
	_ backend.RecurrentMoEAdapterSession           = (*vkRecurrentMoESession)(nil)
)

type vkBuf struct {
	ptr   *C.vkq4_buf
	bytes int
}

type vkMixLayer struct {
	down, up, norm, injection *vkBuf
	epsilon                   float32
}

type vkSharedLayer struct {
	gate, up, down, score *vkBuf
}

type vkDeltaLayer struct {
	qkv, z, a, b, output *vkBuf
	convParams           *vkBuf // [convW: qkvRows*convW][aLog: vh][dtBias: vh]
	aLogWordOff          uint32
	norm                 *vkBuf
	epsilon              float32
	siluGate             uint32
}

type vkIndexedLayer struct {
	q, k, v, output *vkBuf
	qkNorm          *vkBuf // [qNorm: width][kNorm: width]
	epsilon         float32
}

type vkPLELayer struct {
	key, value, keyNorm, queryNorm *vkBuf
	convParams                     *vkBuf // [convNorm: width][convW: width*kernel]
	embedWidth                     int
	kernel, ngram                  int
	epsilon                        float32
}

// RecurrentMoEResident executes the complete RecurrentMoE-35B-A3B model natively on any Vulkan 1.1 GPU.
type RecurrentMoEResident struct {
	mu     sync.Mutex
	ctx    *C.vkq4_ctx
	info   C.vkq4_info
	closed bool

	hidden, expertWidth, sharedWidth, topK, numLayers, numExperts int
	streams, resRank                                              int
	packing                                                       backend.ExpertPacking
	tq3Mode                                                       uint32
	tq3NormBytes                                                  int
	gateBytes, downBytes                                          int
	rotRounds                                                     uint32

	stats RecurrentMoEResidentStats

	permBuf, sign1Buf, sign2Buf, centroids *vkBuf
	banks                                  [][2]*vkBuf
	routers                                []*vkBuf
	shared                                 []vkSharedLayer
	mixLayers                              [][2]vkMixLayer
	readoutMix                             vkMixLayer
	isDelta                                []bool
	deltaLayers                            []vkDeltaLayer
	deltaShape                             struct {
		keyHeads, valueHeads, keyWidth, valueWidth, convWidth int
	}
	idxLayers []vkIndexedLayer
	idxShape  struct {
		heads, kvHeads, width, rotaryHalf, maxVisible int
	}
	pleLayers []vkPLELayer
	pleOrder  []int
	vocabBuf  *vkBuf
	vocabRows int

	scratchReady bool
	logitCap     int
	streamsBuf   *vkBuf
	normedBuf    *vkBuf
	mixLowBuf    *vkBuf
	mixUpBuf     *vkBuf
	mixedBuf     *vkBuf
	injGateBuf   *vkBuf
	deltaQKVBuf  *vkBuf
	deltaConvBuf *vkBuf
	deltaDotBuf  *vkBuf
	deltaABuf    *vkBuf
	deltaBBuf    *vkBuf
	deltaDecBeta *vkBuf // [dec: maxBatch*vh][beta: maxBatch*vh]
	deltaZBuf    *vkBuf
	deltaGateBuf *vkBuf
	deltaOutBuf  *vkBuf
	idxQBuf      *vkBuf
	idxKBuf      *vkBuf
	idxVBuf      *vkBuf
	idxAttnBuf   *vkBuf
	idxOutBuf    *vkBuf
	pleKeyBuf    *vkBuf
	pleQueryBuf  *vkBuf
	pleValBuf    *vkBuf
	pleGatedBuf  *vkBuf
	routerScrBuf *vkBuf
	routeIDsBuf  *vkBuf
	routeWBuf    *vkBuf
	sharedActBuf *vkBuf
	sharedWBuf   *vkBuf
	sharedOutBuf *vkBuf
	expInRotBuf  *vkBuf
	expGateUpBuf *vkBuf
	expActRotBuf *vkBuf
	expPartBuf   *vkBuf
	expOutBuf    *vkBuf
	logitsBuf    *vkBuf // host-visible for zero-copy readback when NeedLogits
	argmaxPart   *vkBuf
	topkPartBuf  *vkBuf
	loraMidBuf   *vkBuf

	// Host-visible persistently-mapped staging buffers
	inputStage     *vkBuf
	rotaryStage    *vkBuf
	pleEmbStage    *vkBuf
	statusStage    *vkBuf
	choicesStage   *vkBuf
	topkOutStage   *vkBuf
	selCountsStage *vkBuf
	selIDsStage    *vkBuf
	selValsStage   *vkBuf

	gateSoftcap, upSoftcap float32
	looped                 *vkLoopedModel
	loopedPipe             bool

	fp16KV    bool
	fp16Delta bool
	ops       []C.vkq4_op
}

func vkq4Err(e *C.vkq4_error) error {
	return fmt.Errorf("Vulkan RecurrentMoE: %s", C.GoString(&e.message[0]))
}

func decodeSPIRVWords(b []byte) ([]uint32, error) {
	if len(b) == 0 || len(b)%4 != 0 {
		return nil, fmt.Errorf("invalid SPIR-V byte length %d", len(b))
	}
	w := make([]uint32, len(b)/4)
	if _, err := binary.Decode(b, binary.LittleEndian, w); err != nil {
		return nil, err
	}
	return w, nil
}

func (v *RecurrentMoEResident) allocDeviceLocked(bytes int, data unsafe.Pointer, zeroInit bool) (*vkBuf, error) {
	var b *C.vkq4_buf
	var verr C.vkq4_error
	z := C.int(0)
	if zeroInit {
		z = 1
	}
	if C.vkq4_alloc_device(v.ctx, C.size_t(bytes), data, z, &b, &verr) != 0 {
		return nil, vkq4Err(&verr)
	}
	v.stats.TotalDeviceBufferBytes += uint64(bytes)
	return &vkBuf{ptr: b, bytes: bytes}, nil
}

func (v *RecurrentMoEResident) allocHostLocked(bytes int, data unsafe.Pointer) (*vkBuf, error) {
	var b *C.vkq4_buf
	var verr C.vkq4_error
	if C.vkq4_alloc_host(v.ctx, C.size_t(bytes), data, &b, &verr) != 0 {
		return nil, vkq4Err(&verr)
	}
	v.stats.TotalDeviceBufferBytes += uint64(bytes)
	return &vkBuf{ptr: b, bytes: bytes}, nil
}

func (v *RecurrentMoEResident) freeBufLocked(b *vkBuf) {
	if b == nil || b.ptr == nil {
		return
	}
	C.vkq4_free_buf(v.ctx, b.ptr)
	if v.stats.TotalDeviceBufferBytes >= uint64(b.bytes) {
		v.stats.TotalDeviceBufferBytes -= uint64(b.bytes)
	}
	b.ptr = nil
}

func (v *RecurrentMoEResident) uploadBytesLocked(data []byte) (*vkBuf, error) {
	if len(data) == 0 {
		return v.allocDeviceLocked(16, nil, true)
	}
	return v.allocDeviceLocked(len(data), unsafe.Pointer(unsafe.SliceData(data)), false)
}

func (v *RecurrentMoEResident) uploadF32Locked(vals []float32) (*vkBuf, error) {
	if len(vals) == 0 {
		return v.allocDeviceLocked(16, nil, true)
	}
	return v.allocDeviceLocked(4*len(vals), unsafe.Pointer(unsafe.SliceData(vals)), false)
}

func (v *RecurrentMoEResident) uploadI32Locked(vals []int32) (*vkBuf, error) {
	if len(vals) == 0 {
		return v.allocDeviceLocked(16, nil, true)
	}
	return v.allocDeviceLocked(4*len(vals), unsafe.Pointer(unsafe.SliceData(vals)), false)
}

func (v *RecurrentMoEResident) uploadQ4Locked(w backend.Q4Projection, rows, cols int) (*vkBuf, error) {
	codeBytes := rows * (cols / 2)
	scaleBytes := rows * (cols / 64) * 4
	if len(w.Codes) != codeBytes || len(w.Scales) != rows*(cols/64) {
		return nil, fmt.Errorf("Vulkan Q4 projection shape mismatch (%dx%d): codes=%d scales=%d", rows, cols, len(w.Codes), len(w.Scales))
	}
	packed := make([]byte, codeBytes+scaleBytes)
	copy(packed[:codeBytes], w.Codes)
	copy(packed[codeBytes:], unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(w.Scales))), scaleBytes))
	return v.uploadBytesLocked(packed)
}

func vkPackTQ3Log8(bank []byte, rows, cols, numExperts int) ([]byte, error) {
	groups := cols / backend.RoutedTQ3GroupSize
	codeBytes := rows * cols * 3 / 8
	f32Page := codeBytes + rows*groups*4
	log8Page := (codeBytes + rows*groups + 3) &^ 3 // 4-byte aligned for uint32 word stride
	out := make([]byte, numExperts*log8Page)
	minNorm, maxNorm := math.Exp2(-16), math.Exp2(15.75)
	for e := range numExperts {
		src := bank[e*f32Page : (e+1)*f32Page]
		dst := out[e*log8Page : (e+1)*log8Page]
		copy(dst[:codeBytes], src[:codeBytes])
		for g := range rows * groups {
			norm := float64(math.Float32frombits(binary.LittleEndian.Uint32(src[codeBytes+4*g:])))
			if norm == 0 {
				continue
			}
			if norm < minNorm || norm > maxNorm || math.IsNaN(norm) {
				return nil, fmt.Errorf("Vulkan TQ3 expert %d norm %g outside log8 range", e, norm)
			}
			dst[codeBytes+g] = byte(int(math.Round(math.Log2(norm)*8)) + 129)
		}
	}
	return out, nil
}

// NewRecurrentMoEResident creates a native Vulkan 1.1 resident RecurrentMoE-35B-A3B executor.
func NewRecurrentMoEResident(ctx context.Context, hidden, expertWidth, topK, numLayers, numExperts int,
	packing backend.ExpertPacking, spec turboquant.QuantizerSpec,
	readBank backend.ExpertBankReader, normBytes int) (*RecurrentMoEResident, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if packing != backend.ExpertTQ3 {
		return nil, fmt.Errorf("Vulkan RecurrentMoE resident engine requires TQ3 expert packing, got %s", packing)
	}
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
	var vkCtx *C.vkq4_ctx
	var info C.vkq4_info
	var verr C.vkq4_error
	if C.vkq4_open(
		(*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(linW))), C.size_t(len(recurrentMoELinearSPIRV)),
		(*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(moeW))), C.size_t(len(recurrentMoEMoETQ3SPIRV)),
		(*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(stvW))), C.size_t(len(recurrentMoEStateVocabSPIRV)),
		&vkCtx, &info, &verr) != 0 {
		return nil, vkq4Err(&verr)
	}
	if normBytes == 0 {
		normBytes = 1
	}
	if normBytes != 1 && normBytes != 4 {
		C.vkq4_close(vkCtx)
		return nil, fmt.Errorf("Vulkan RecurrentMoE TQ3 normBytes must be 1 or 4, got %d", normBytes)
	}
	usingSubgroups := false
	if info.has_subgroup_arith != 0 && info.subgroup_size == 32 && os.Getenv("EOS_VULKAN_NO_SUBGROUPS") != "1" {
		linSubW, lerr := decodeSPIRVWords(recurrentMoELinearSubgroupSPIRV)
		moeSubW, merr := decodeSPIRVWords(recurrentMoEMoETQ3SubgroupSPIRV)
		if lerr == nil && merr == nil {
			if C.vkq4_load_pipe(vkCtx, C.VKQ4_PIPE_LINEAR,
				(*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(linSubW))), C.size_t(len(recurrentMoELinearSubgroupSPIRV)), &verr) == 0 {
				if C.vkq4_load_pipe(vkCtx, C.VKQ4_PIPE_MOE_TQ3,
					(*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(moeSubW))), C.size_t(len(recurrentMoEMoETQ3SubgroupSPIRV)), &verr) == 0 {
					usingSubgroups = true
				} else {
					// Restore baseline linear pipeline so both stay matched on fallback.
					_ = C.vkq4_load_pipe(vkCtx, C.VKQ4_PIPE_LINEAR,
						(*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(linW))), C.size_t(len(recurrentMoELinearSPIRV)), &verr)
				}
			}
		}
	}
	v := &RecurrentMoEResident{
		ctx:          vkCtx,
		info:         info,
		hidden:       hidden,
		expertWidth:  expertWidth,
		topK:         topK,
		numLayers:    numLayers,
		numExperts:   numExperts,
		packing:      packing,
		tq3NormBytes: normBytes,
		tq3Mode:      1,
		banks:        make([][2]*vkBuf, numLayers),
		routers:      make([]*vkBuf, numLayers),
		shared:       make([]vkSharedLayer, numLayers),
		mixLayers:    make([][2]vkMixLayer, numLayers),
		isDelta:      make([]bool, numLayers),
		deltaLayers:  make([]vkDeltaLayer, numLayers),
		idxLayers:    make([]vkIndexedLayer, numLayers),
		pleLayers:    make([]vkPLELayer, numLayers),
	}
	if normBytes == 1 {
		v.tq3Mode = 2
	}
	v.stats.Device = C.GoString(&info.device_name[0])
	v.stats.Packing = packing
	v.stats.TQ3NormBytes = normBytes
	v.stats.UsingSubgroups = usingSubgroups
	v.stats.SubgroupSize = uint32(info.subgroup_size)

	if spec.Dim != backend.RoutedTQ3GroupSize || spec.BitWidth != 3 || len(spec.Centroids) != 8 || len(spec.Rounds) < 1 {
		_ = v.Close()
		return nil, fmt.Errorf("invalid Vulkan TQ3 rotation spec")
	}
	v.rotRounds = uint32(len(spec.Rounds))
	var perm []int32
	var sign1, sign2 []float32
	for _, rd := range spec.Rounds {
		for _, idx := range rd.Perm {
			perm = append(perm, int32(idx))
		}
		sign1 = append(sign1, rd.Signs1...)
		sign2 = append(sign2, rd.Signs2...)
	}
	if v.permBuf, err = v.uploadI32Locked(perm); err != nil {
		_ = v.Close()
		return nil, err
	}
	if v.sign1Buf, err = v.uploadF32Locked(sign1); err != nil {
		_ = v.Close()
		return nil, err
	}
	if v.sign2Buf, err = v.uploadF32Locked(sign2); err != nil {
		_ = v.Close()
		return nil, err
	}

	cents := append([]float32(nil), spec.Centroids...)
	cents = append(cents, 0)
	for i := 1; i < 256; i++ {
		cents = append(cents, float32(math.Exp2(float64(i-129)/8)))
	}
	if v.centroids, err = v.uploadF32Locked(cents); err != nil {
		_ = v.Close()
		return nil, err
	}

	for l := range numLayers {
		for dIdx, down := range []bool{false, true} {
			raw, rerr := readBank(l, down)
			if rerr != nil {
				_ = v.Close()
				return nil, rerr
			}
			rows, cols := 2*expertWidth, hidden
			if down {
				rows, cols = hidden, expertWidth
			}
			payload := raw
			if normBytes == 1 {
				var perr error
				payload, perr = vkPackTQ3Log8(raw, rows, cols, numExperts)
				if perr != nil {
					_ = v.Close()
					return nil, perr
				}
			}
			buf, uerr := v.uploadBytesLocked(payload)
			if uerr != nil {
				_ = v.Close()
				return nil, uerr
			}
			v.banks[l][dIdx] = buf
			page := len(payload) / numExperts
			if down {
				v.downBytes = page
			} else {
				v.gateBytes = page
			}
			v.stats.ResidentExpertBytes += uint64(len(payload))
			v.stats.StartupExpertBytes += uint64(len(payload))
		}
	}
	switch strings.ToLower(strings.TrimSpace(os.Getenv("EOS_RECURRENT_MOE_FP16_STATE"))) {
	case "kv":
		v.fp16KV = true
	case "delta":
		v.fp16Delta = true
	case "all", "1", "true":
		v.fp16KV = true
		v.fp16Delta = true
	}
	return v, nil
}

func (v *RecurrentMoEResident) Stats() RecurrentMoEResidentStats {
	v.mu.Lock()
	defer v.mu.Unlock()
	return v.stats
}

func (v *RecurrentMoEResident) MaxStorageBufferRange() uint32 { return uint32(v.info.max_storage_range) }
func (v *RecurrentMoEResident) MaxResidentBatch() int         { return vkRecurrentMoEMaxBatch }
func (v *RecurrentMoEResident) SupportsCompactReadout() bool  { return true }
func (v *RecurrentMoEResident) SetFP16State(kv, delta bool) {
	v.mu.Lock()
	defer v.mu.Unlock()
	v.fp16KV = kv
	v.fp16Delta = delta
}
func (v *RecurrentMoEResident) EnableTQ3PrefillWithTile(_, _ int) error { return nil }
func (v *RecurrentMoEResident) EnableRoutedDecodeGraph() error          { return nil }

// Sets SwiGLU softcap values.
func (v *RecurrentMoEResident) SetSoftcaps(gateSoftcap, upSoftcap float32) error {
	if v == nil || math.IsNaN(float64(gateSoftcap)) || math.IsNaN(float64(upSoftcap)) ||
		math.IsInf(float64(gateSoftcap), 0) || math.IsInf(float64(upSoftcap), 0) ||
		gateSoftcap < 0 || upSoftcap < 0 {
		return fmt.Errorf("invalid Vulkan softcap values gate=%g up=%g", gateSoftcap, upSoftcap)
	}
	v.mu.Lock()
	defer v.mu.Unlock()
	v.gateSoftcap = gateSoftcap
	v.upSoftcap = upSoftcap
	return nil
}

func (v *RecurrentMoEResident) Close() error {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.closed {
		return nil
	}
	v.closed = true
	v.freeLoopedLocked()
	freeAll := []*vkBuf{
		v.permBuf, v.sign1Buf, v.sign2Buf, v.centroids, v.vocabBuf,
		v.readoutMix.down, v.readoutMix.up, v.readoutMix.norm, v.readoutMix.injection,
		v.streamsBuf, v.normedBuf, v.mixLowBuf, v.mixUpBuf, v.mixedBuf, v.injGateBuf,
		v.deltaQKVBuf, v.deltaConvBuf, v.deltaDotBuf, v.deltaABuf, v.deltaBBuf, v.deltaDecBeta,
		v.deltaZBuf, v.deltaGateBuf, v.deltaOutBuf,
		v.idxQBuf, v.idxKBuf, v.idxVBuf, v.idxAttnBuf, v.idxOutBuf,
		v.pleKeyBuf, v.pleQueryBuf, v.pleValBuf, v.pleGatedBuf,
		v.routerScrBuf, v.routeIDsBuf, v.routeWBuf,
		v.sharedActBuf, v.sharedWBuf, v.sharedOutBuf,
		v.expInRotBuf, v.expGateUpBuf, v.expActRotBuf, v.expPartBuf, v.expOutBuf,
		v.logitsBuf, v.argmaxPart, v.topkPartBuf, v.loraMidBuf,
		v.inputStage, v.rotaryStage, v.pleEmbStage, v.statusStage, v.choicesStage,
		v.topkOutStage, v.selCountsStage, v.selIDsStage, v.selValsStage,
	}
	for _, b := range freeAll {
		v.freeBufLocked(b)
	}
	for l := range v.numLayers {
		v.freeBufLocked(v.banks[l][0])
		v.freeBufLocked(v.banks[l][1])
		v.freeBufLocked(v.routers[l])
		v.freeBufLocked(v.shared[l].gate)
		v.freeBufLocked(v.shared[l].up)
		v.freeBufLocked(v.shared[l].down)
		v.freeBufLocked(v.shared[l].score)
		for k := range 2 {
			v.freeBufLocked(v.mixLayers[l][k].down)
			v.freeBufLocked(v.mixLayers[l][k].up)
			v.freeBufLocked(v.mixLayers[l][k].norm)
			v.freeBufLocked(v.mixLayers[l][k].injection)
		}
		v.freeBufLocked(v.deltaLayers[l].qkv)
		v.freeBufLocked(v.deltaLayers[l].z)
		v.freeBufLocked(v.deltaLayers[l].a)
		v.freeBufLocked(v.deltaLayers[l].b)
		v.freeBufLocked(v.deltaLayers[l].output)
		v.freeBufLocked(v.deltaLayers[l].convParams)
		v.freeBufLocked(v.deltaLayers[l].norm)
		v.freeBufLocked(v.idxLayers[l].q)
		v.freeBufLocked(v.idxLayers[l].k)
		v.freeBufLocked(v.idxLayers[l].v)
		v.freeBufLocked(v.idxLayers[l].output)
		v.freeBufLocked(v.idxLayers[l].qkNorm)
		v.freeBufLocked(v.pleLayers[l].key)
		v.freeBufLocked(v.pleLayers[l].value)
		v.freeBufLocked(v.pleLayers[l].keyNorm)
		v.freeBufLocked(v.pleLayers[l].queryNorm)
		v.freeBufLocked(v.pleLayers[l].convParams)
	}
	if v.ctx != nil {
		C.vkq4_close(v.ctx)
		v.ctx = nil
		v.loopedPipe = false
	}
	return nil
}

// ---------------------------------------------------------------------------
// Layer Weight Loaders
// ---------------------------------------------------------------------------

func (v *RecurrentMoEResident) LoadResidualMix(layer int, mlp bool, w backend.ResidualMixWeights) error {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.closed || layer < 0 || layer >= v.numLayers {
		return fmt.Errorf("invalid Vulkan ResidualMix layer %d", layer)
	}
	width := w.Streams * v.hidden
	down, err := v.uploadQ4Locked(w.Down, w.Down.Rows, width)
	if err != nil {
		return err
	}
	up, err := v.uploadQ4Locked(w.Up, width, w.Down.Rows)
	if err != nil {
		return err
	}
	norm, err := v.uploadF32Locked(w.Norm)
	if err != nil {
		return err
	}
	var inj *vkBuf
	if len(w.Injection) > 0 {
		if inj, err = v.uploadF32Locked(w.Injection); err != nil {
			return err
		}
	}
	v.streams = w.Streams
	v.resRank = w.Down.Rows
	slot := 0
	if mlp {
		slot = 1
	}
	v.mixLayers[layer][slot] = vkMixLayer{down: down, up: up, norm: norm, injection: inj, epsilon: w.Epsilon}
	return nil
}

func (v *RecurrentMoEResident) LoadGreedyReadout(w backend.ResidualMixWeights) error {
	v.mu.Lock()
	defer v.mu.Unlock()
	width := w.Streams * v.hidden
	down, err := v.uploadQ4Locked(w.Down, w.Down.Rows, width)
	if err != nil {
		return err
	}
	up, err := v.uploadQ4Locked(w.Up, width, w.Down.Rows)
	if err != nil {
		return err
	}
	norm, err := v.uploadF32Locked(w.Norm)
	if err != nil {
		return err
	}
	v.readoutMix = vkMixLayer{down: down, up: up, norm: norm, epsilon: w.Epsilon}
	return nil
}

func (v *RecurrentMoEResident) LoadSharedExpertBF16(layer int, w backend.SharedExpertBF16Weights) error {
	v.mu.Lock()
	defer v.mu.Unlock()
	v.sharedWidth = w.Width
	gate, err := v.uploadBytesLocked(w.Gate)
	if err != nil {
		return err
	}
	up, err := v.uploadBytesLocked(w.Up)
	if err != nil {
		return err
	}
	down, err := v.uploadBytesLocked(w.Down)
	if err != nil {
		return err
	}
	score, err := v.uploadBytesLocked(w.Score)
	if err != nil {
		return err
	}
	v.shared[layer] = vkSharedLayer{gate: gate, up: up, down: down, score: score}
	return nil
}

func (v *RecurrentMoEResident) LoadPrefillRouterBF16(layer int, weights []byte) error {
	v.mu.Lock()
	defer v.mu.Unlock()
	buf, err := v.uploadBytesLocked(weights)
	if err != nil {
		return err
	}
	v.routers[layer] = buf
	return nil
}

func (v *RecurrentMoEResident) LoadDeltaNetPrefillLayer(layer int, w backend.DeltaNetPrefillWeights) error {
	v.mu.Lock()
	defer v.mu.Unlock()
	qkvRows := (2*w.KeyHeads + w.ValueHeads) * w.KeyWidth
	valDim := w.ValueHeads * w.ValueWidth
	qkv, err := v.uploadQ4Locked(w.QKV, qkvRows, v.hidden)
	if err != nil {
		return err
	}
	z, err := v.uploadQ4Locked(w.Z, valDim, v.hidden)
	if err != nil {
		return err
	}
	a, err := v.uploadQ4Locked(w.A, w.ValueHeads, v.hidden)
	if err != nil {
		return err
	}
	b, err := v.uploadQ4Locked(w.B, w.ValueHeads, v.hidden)
	if err != nil {
		return err
	}
	out, err := v.uploadQ4Locked(w.Output, v.hidden, valDim)
	if err != nil {
		return err
	}
	// Pack [convW][aLog][dtBias] into 1 contiguous float32 buffer!
	packedConv := make([]float32, len(w.Convolution)+len(w.DecayLog)+len(w.TimeBias))
	copy(packedConv, w.Convolution)
	copy(packedConv[len(w.Convolution):], w.DecayLog)
	copy(packedConv[len(w.Convolution)+len(w.DecayLog):], w.TimeBias)
	convParams, err := v.uploadF32Locked(packedConv)
	if err != nil {
		return err
	}
	norm, err := v.uploadF32Locked(w.Norm)
	if err != nil {
		return err
	}
	silu := uint32(0)
	if w.SiLUOutputGate {
		silu = 1
	}
	v.deltaShape.keyHeads = w.KeyHeads
	v.deltaShape.valueHeads = w.ValueHeads
	v.deltaShape.keyWidth = w.KeyWidth
	v.deltaShape.valueWidth = w.ValueWidth
	v.deltaShape.convWidth = w.ConvolutionWidth
	v.deltaLayers[layer] = vkDeltaLayer{
		qkv: qkv, z: z, a: a, b: b, output: out,
		convParams: convParams, aLogWordOff: uint32(len(w.Convolution)),
		norm: norm, epsilon: w.Epsilon, siluGate: silu,
	}
	v.isDelta[layer] = true
	return nil
}

func (v *RecurrentMoEResident) LoadIndexedAttention(layer int, w backend.IndexedAttentionWeights) error {
	v.mu.Lock()
	defer v.mu.Unlock()
	qRows := 2 * w.Heads * w.Width
	kvRows := w.KVHeads * w.Width
	outCols := w.Heads * w.Width
	q, err := v.uploadQ4Locked(w.Q, qRows, v.hidden)
	if err != nil {
		return err
	}
	k, err := v.uploadQ4Locked(w.K, kvRows, v.hidden)
	if err != nil {
		return err
	}
	val, err := v.uploadQ4Locked(w.V, kvRows, v.hidden)
	if err != nil {
		return err
	}
	out, err := v.uploadQ4Locked(w.Output, v.hidden, outCols)
	if err != nil {
		return err
	}
	qkNormSlice := make([]float32, len(w.QueryNorm)+len(w.KeyNorm))
	copy(qkNormSlice, w.QueryNorm)
	copy(qkNormSlice[len(w.QueryNorm):], w.KeyNorm)
	qkNorm, err := v.uploadF32Locked(qkNormSlice)
	if err != nil {
		return err
	}
	v.idxShape.heads = w.Heads
	v.idxShape.kvHeads = w.KVHeads
	v.idxShape.width = w.Width
	v.idxShape.rotaryHalf = w.RotaryHalf
	v.idxShape.maxVisible = w.MaxVisible
	v.idxLayers[layer] = vkIndexedLayer{q: q, k: k, v: val, output: out, qkNorm: qkNorm, epsilon: w.Epsilon}
	v.isDelta[layer] = false
	return nil
}

func (v *RecurrentMoEResident) LoadDecodePLE(layer int, w backend.RecurrentMoEDecodePLEWeights) error {
	v.mu.Lock()
	defer v.mu.Unlock()
	width := v.streams * v.hidden
	embedWidth := w.Key.Cols
	key, err := v.uploadQ4Locked(w.Key, width, embedWidth)
	if err != nil {
		return err
	}
	val, err := v.uploadQ4Locked(w.Value, v.hidden, embedWidth)
	if err != nil {
		return err
	}
	kn, err := v.uploadF32Locked(w.KeyNorm)
	if err != nil {
		return err
	}
	qn, err := v.uploadF32Locked(w.QueryNorm)
	if err != nil {
		return err
	}
	cpSlice := make([]float32, len(w.ConvNorm)+len(w.Conv))
	copy(cpSlice, w.ConvNorm)
	copy(cpSlice[len(w.ConvNorm):], w.Conv)
	cp, err := v.uploadF32Locked(cpSlice)
	if err != nil {
		return err
	}
	v.pleLayers[layer] = vkPLELayer{
		key: key, value: val, keyNorm: kn, queryNorm: qn, convParams: cp,
		embedWidth: embedWidth, kernel: w.Kernel, ngram: w.NGram, epsilon: w.Epsilon,
	}
	found := false
	for _, x := range v.pleOrder {
		if x == layer {
			found = true
			break
		}
	}
	if !found {
		v.pleOrder = append(v.pleOrder, layer)
	}
	return nil
}

func (v *RecurrentMoEResident) LoadQ4VocabHead(rows, cols int, codes []byte, scales []float32) error {
	v.mu.Lock()
	defer v.mu.Unlock()
	buf, err := v.uploadQ4Locked(backend.Q4Projection{Rows: rows, Cols: cols, Codes: codes, Scales: scales}, rows, cols)
	if err != nil {
		return err
	}
	v.vocabBuf = buf
	v.vocabRows = rows
	v.stats.ResidentVocabHeadBytes = uint64(buf.bytes)
	return nil
}

func (v *RecurrentMoEResident) ensureScratchLocked() error {
	if v.scratchReady {
		return nil
	}
	const maxB = vkRecurrentMoEMaxBatch
	width := v.streams * v.hidden
	qkvRows := (2*v.deltaShape.keyHeads + v.deltaShape.valueHeads) * v.deltaShape.keyWidth
	valDim := v.deltaShape.valueHeads * v.deltaShape.valueWidth
	attnOut := v.idxShape.heads * v.idxShape.width
	kvDim := v.idxShape.kvHeads * v.idxShape.width
	allocD := func(dst **vkBuf, floats int) error {
		b, err := v.allocDeviceLocked(4*max(floats, 4), nil, false)
		if err != nil {
			return err
		}
		*dst = b
		return nil
	}
	allocH := func(dst **vkBuf, bytes int) error {
		b, err := v.allocHostLocked(max(bytes, 16), nil)
		if err != nil {
			return err
		}
		*dst = b
		return nil
	}
	v.logitCap = 8
	if v.vocabRows > 0 && v.vocabRows <= 8192 {
		v.logitCap = maxB
	}
	pleEmbed := v.hidden
	if len(v.pleOrder) > 0 && v.pleLayers[v.pleOrder[0]].embedWidth > 0 {
		pleEmbed = v.pleLayers[v.pleOrder[0]].embedWidth
	}
	for _, fn := range []func() error{
		func() error { return allocD(&v.streamsBuf, maxB*width) },
		func() error { return allocD(&v.normedBuf, maxB*width) },
		func() error { return allocD(&v.mixLowBuf, maxB*v.resRank) },
		func() error { return allocD(&v.mixUpBuf, maxB*width) },
		func() error { return allocD(&v.mixedBuf, maxB*v.hidden) },
		func() error { return allocD(&v.injGateBuf, maxB*v.streams) },
		func() error { return allocD(&v.deltaQKVBuf, maxB*qkvRows) },
		func() error { return allocD(&v.deltaConvBuf, maxB*qkvRows) },
		func() error { return allocD(&v.deltaDotBuf, maxB*max(1, v.deltaShape.keyHeads)) },
		func() error { return allocD(&v.deltaABuf, maxB*max(1, v.deltaShape.valueHeads)) },
		func() error { return allocD(&v.deltaBBuf, maxB*max(1, v.deltaShape.valueHeads)) },
		func() error { return allocD(&v.deltaDecBeta, 2*maxB*max(1, v.deltaShape.valueHeads)) },
		func() error { return allocD(&v.deltaZBuf, maxB*max(1, valDim)) },
		func() error { return allocD(&v.deltaGateBuf, maxB*max(1, valDim)) },
		func() error { return allocD(&v.deltaOutBuf, maxB*v.hidden) },
		func() error { return allocD(&v.idxQBuf, maxB*max(1, 2*attnOut)) },
		func() error { return allocD(&v.idxKBuf, maxB*max(1, kvDim)) },
		func() error { return allocD(&v.idxVBuf, maxB*max(1, kvDim)) },
		func() error { return allocD(&v.idxAttnBuf, maxB*max(1, attnOut)) },
		func() error { return allocD(&v.idxOutBuf, maxB*v.hidden) },
		func() error { return allocD(&v.pleKeyBuf, maxB*width) },
		func() error { return allocD(&v.pleQueryBuf, maxB*width) },
		func() error { return allocD(&v.pleValBuf, maxB*v.hidden) },
		func() error { return allocD(&v.pleGatedBuf, maxB*width) },
		func() error { return allocD(&v.routerScrBuf, maxB*v.numExperts) },
		func() error { return allocD(&v.routeIDsBuf, maxB*v.topK) },
		func() error { return allocD(&v.routeWBuf, maxB*v.topK) },
		func() error { return allocD(&v.sharedActBuf, maxB*max(1, v.sharedWidth)) },
		func() error { return allocD(&v.sharedWBuf, maxB) },
		func() error { return allocD(&v.sharedOutBuf, maxB*v.hidden) },
		func() error { return allocD(&v.expInRotBuf, maxB*v.hidden) },
		func() error { return allocD(&v.expGateUpBuf, maxB*v.topK*2*v.expertWidth) },
		func() error { return allocD(&v.expActRotBuf, maxB*v.topK*v.expertWidth) },
		func() error { return allocD(&v.expPartBuf, maxB*v.topK*v.hidden) },
		func() error { return allocD(&v.expOutBuf, maxB*v.hidden) },
		func() error { return allocH(&v.logitsBuf, 4*v.logitCap*max(1, v.vocabRows)) },
		func() error { return allocD(&v.argmaxPart, v.logitCap*128*3) },
		func() error { return allocD(&v.topkPartBuf, v.logitCap*vkRecurrentMoETopKBlocks*vkRecurrentMoETopKWords) },
		func() error { return allocD(&v.loraMidBuf, maxB*backend.RecurrentMoELoRAMaxRank) },
		func() error { return allocH(&v.inputStage, 4*maxB*v.hidden) },
		func() error { return allocH(&v.rotaryStage, 4*maxB*max(2, 2*v.idxShape.rotaryHalf)) },
		func() error { return allocH(&v.pleEmbStage, 4*max(1, len(v.pleOrder))*maxB*pleEmbed) },
		func() error { return allocH(&v.statusStage, 16) },
		func() error { return allocH(&v.choicesStage, 4*maxB*2) },
		func() error { return allocH(&v.topkOutStage, 4*maxB*vkRecurrentMoETopKWords) },
		func() error { return allocH(&v.selCountsStage, 4*maxB) },
		func() error { return allocH(&v.selIDsStage, 4*maxB*backend.RecurrentMoEBatchMaxSelectedLogits) },
		func() error { return allocH(&v.selValsStage, 4*maxB*backend.RecurrentMoEBatchMaxSelectedLogits) },
	} {
		if err := fn(); err != nil {
			return err
		}
	}
	v.scratchReady = true
	return nil
}

// ---------------------------------------------------------------------------
// 5.31 MiB Path A BF16 Multi-LoRA (Reference-counted immutable device buffer)
// ---------------------------------------------------------------------------

type vkRecurrentMoELoRA struct {
	model     *RecurrentMoEResident
	adapterID string
	digest    string
	buf       *vkBuf
	refs      int
	released  bool
}

func (h *vkRecurrentMoELoRA) AdapterID() string { return h.adapterID }
func (h *vkRecurrentMoELoRA) Digest() string    { return h.digest }
func (h *vkRecurrentMoELoRA) DeviceBytes() int {
	if h.buf == nil {
		return 0
	}
	return h.buf.bytes
}

func (h *vkRecurrentMoELoRA) Release() error {
	if h == nil || h.model == nil {
		return nil
	}
	h.model.mu.Lock()
	defer h.model.mu.Unlock()
	if h.released {
		return nil
	}
	h.released = true
	h.releaseLocked()
	return nil
}

func (h *vkRecurrentMoELoRA) acquireLocked() {
	if h != nil {
		h.refs++
	}
}

func (h *vkRecurrentMoELoRA) releaseLocked() {
	if h == nil || h.refs <= 0 {
		return
	}
	h.refs--
	if h.refs == 0 && h.buf != nil {
		h.model.freeBufLocked(h.buf)
		h.buf = nil
	}
}

func (v *RecurrentMoEResident) LoadRecurrentMoELoRA(weights backend.RecurrentMoELoRAWeights) (backend.RecurrentMoELoRAHandle, error) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.closed {
		return nil, fmt.Errorf("Vulkan RecurrentMoE workspace is closed")
	}
	totalSlots := v.numLayers * backend.RecurrentMoELoRATargetCount
	// Descriptor table: 4 uint32s per slot: [aWordOff, bWordOff, floatBits(scale), rank]
	descWords := totalSlots * 4
	payloadWords := 0
	type packed struct {
		slot, rank, inDim, outDim, aWordOff, bWordOff int
		scale                                         float32
		src                                           backend.RecurrentMoELoRAProjection
	}
	var items []packed
	seen := make([]bool, totalSlots)
	for _, pr := range weights.Projections {
		if pr.Layer < 0 || pr.Layer >= v.numLayers {
			return nil, fmt.Errorf("Vulkan LoRA layer %d out of range", pr.Layer)
		}
		if pr.Target < 0 || pr.Target >= backend.RecurrentMoELoRATargetCount {
			return nil, fmt.Errorf("Vulkan LoRA target %d invalid", pr.Target)
		}
		if pr.Rank < 1 || pr.Rank > backend.RecurrentMoELoRAMaxRank {
			return nil, fmt.Errorf("Vulkan LoRA rank %d out of range [1,%d]", pr.Rank, backend.RecurrentMoELoRAMaxRank)
		}
		if pr.InDim%2 != 0 || pr.OutDim%2 != 0 {
			return nil, fmt.Errorf("Vulkan LoRA dims must be even (%d,%d)", pr.InDim, pr.OutDim)
		}
		slot := pr.Layer*backend.RecurrentMoELoRATargetCount + pr.Target
		if seen[slot] {
			return nil, fmt.Errorf("duplicate Vulkan LoRA projection layer=%d target=%d", pr.Layer, pr.Target)
		}
		seen[slot] = true
		if len(pr.A) != pr.Rank*pr.InDim || len(pr.B) != pr.OutDim*pr.Rank {
			return nil, fmt.Errorf("Vulkan LoRA A/B length mismatch")
		}
		aW := (pr.Rank * pr.InDim) / 2
		bW := (pr.Rank * pr.OutDim) / 2
		items = append(items, packed{
			slot: slot, rank: pr.Rank, inDim: pr.InDim, outDim: pr.OutDim,
			aWordOff: descWords + payloadWords, bWordOff: descWords + payloadWords + aW,
			scale: pr.Scale, src: pr,
		})
		payloadWords += aW + bW
	}
	words := make([]uint32, descWords+payloadWords)
	for _, it := range items {
		words[it.slot*4+0] = uint32(it.aWordOff)
		words[it.slot*4+1] = uint32(it.bWordOff)
		words[it.slot*4+2] = math.Float32bits(it.scale)
		words[it.slot*4+3] = uint32(it.rank)
		for idx := 0; idx < len(it.src.A); idx += 2 {
			words[it.aWordOff+idx/2] = uint32(it.src.A[idx]) | (uint32(it.src.A[idx+1]) << 16)
		}
		// Transpose B[OutDim, Rank] -> B_T[Rank, OutDim]
		for r := range it.rank {
			rowBase := it.bWordOff + r*(it.outDim/2)
			for o := 0; o < it.outDim; o += 2 {
				lo := uint32(it.src.B[o*it.rank+r])
				hi := uint32(it.src.B[(o+1)*it.rank+r])
				words[rowBase+o/2] = lo | (hi << 16)
			}
		}
	}
	buf, err := v.allocDeviceLocked(4*len(words), unsafe.Pointer(unsafe.SliceData(words)), false)
	if err != nil {
		return nil, err
	}
	return &vkRecurrentMoELoRA{
		model: v, adapterID: weights.AdapterID, digest: weights.Digest, buf: buf, refs: 1,
	}, nil
}

// ---------------------------------------------------------------------------
// Resident Decode Session + D2D Clone / CopyFrom + Activated LoRA
// ---------------------------------------------------------------------------

type vkRecurrentMoESession struct {
	model        *RecurrentMoEResident
	deltaBuf     *vkBuf
	deltaConvOff []int // uint32 word offsets into deltaBuf
	deltaRecOff  []int
	deltaBytes   int
	fp16Delta    bool
	kvBuf        *vkBuf
	kvKeyOff     []int // uint32 word offsets into kvBuf
	kvValOff     []int
	kvBytes      int
	kvCap        int
	kvPos        int
	fp16KV       bool
	pleBuf       *vkBuf
	pleOff       []int // uint32 word offsets into pleBuf
	pleBytes     int
	normalize    bool
	adapter      *vkRecurrentMoELoRA
	adapterIdent backend.RecurrentMoEAdapterIdentity
	closed       bool
}

func (v *RecurrentMoEResident) StartZeroDeltaNetDecode(layers []int) (backend.DeltaNetDecodeSession, error) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.closed {
		return nil, fmt.Errorf("Vulkan RecurrentMoE workspace is closed")
	}
	qkvRows := (2*v.deltaShape.keyHeads + v.deltaShape.valueHeads) * v.deltaShape.keyWidth
	convWords := qkvRows * max(1, v.deltaShape.convWidth-1)
	recWords := v.deltaShape.valueHeads * 128 * 128
	if v.fp16Delta {
		recWords /= 2 // 2 FP16 per uint32 word
	}
	convOff := make([]int, v.numLayers)
	recOff := make([]int, v.numLayers)
	for i := range v.numLayers {
		convOff[i] = -1
		recOff[i] = -1
	}
	deltaWords := 0
	for _, l := range layers {
		if l < 0 || l >= v.numLayers {
			continue
		}
		convOff[l] = deltaWords
		deltaWords += convWords
		recOff[l] = deltaWords
		deltaWords += recWords
	}
	deltaBytes := 4 * max(deltaWords, 4)
	deltaBuf, err := v.allocDeviceLocked(deltaBytes, nil, true)
	if err != nil {
		return nil, err
	}

	kvCap := max(1, v.idxShape.maxVisible)
	kvRowElems := v.idxShape.kvHeads * v.idxShape.width
	kvBufWords := kvCap * kvRowElems
	if v.fp16KV {
		kvBufWords /= 2
	}
	kvKeyOff := make([]int, v.numLayers)
	kvValOff := make([]int, v.numLayers)
	for i := range v.numLayers {
		kvKeyOff[i] = -1
		kvValOff[i] = -1
	}
	kvWords := 0
	for l := range v.numLayers {
		if !v.isDelta[l] && v.idxLayers[l].q != nil {
			kvKeyOff[l] = kvWords
			kvWords += kvBufWords
			kvValOff[l] = kvWords
			kvWords += kvBufWords
		}
	}
	var kvBuf *vkBuf
	kvBytes := 0
	if kvWords > 0 {
		kvBytes = 4 * kvWords
		if kvBuf, err = v.allocDeviceLocked(kvBytes, nil, true); err != nil {
			v.freeBufLocked(deltaBuf)
			return nil, err
		}
	}

	pleOff := make([]int, v.numLayers)
	for i := range v.numLayers {
		pleOff[i] = -1
	}
	pleWords := 0
	width := v.streams * v.hidden
	for _, l := range v.pleOrder {
		pl := v.pleLayers[l]
		pleOff[l] = pleWords
		pleWords += width * max(1, (pl.kernel-1)*pl.ngram)
	}
	var pleBuf *vkBuf
	pleBytes := 0
	if pleWords > 0 {
		pleBytes = 4 * pleWords
		if pleBuf, err = v.allocDeviceLocked(pleBytes, nil, true); err != nil {
			v.freeBufLocked(kvBuf)
			v.freeBufLocked(deltaBuf)
			return nil, err
		}
	}
	return &vkRecurrentMoESession{
		model: v, deltaBuf: deltaBuf, deltaConvOff: convOff, deltaRecOff: recOff, deltaBytes: deltaBytes, fp16Delta: v.fp16Delta,
		kvBuf: kvBuf, kvKeyOff: kvKeyOff, kvValOff: kvValOff, kvBytes: kvBytes, kvCap: kvCap, fp16KV: v.fp16KV,
		pleBuf: pleBuf, pleOff: pleOff, pleBytes: pleBytes, normalize: true,
		adapterIdent: backend.RecurrentMoEAdapterIdentity{ActivatedAtPos: -1},
	}, nil
}

func (v *RecurrentMoEResident) StartDeltaNetDecode(state []backend.DeltaNetBoundary) (backend.DeltaNetDecodeSession, error) {
	layers := make([]int, len(state))
	for i, b := range state {
		layers[i] = b.Layer
	}
	return v.StartZeroDeltaNetDecode(layers)
}

func (s *vkRecurrentMoESession) LoadIndexedAttentionContext(layers []backend.IndexedAttentionBoundary, capacity int) (bool, error) {
	v := s.model
	v.mu.Lock()
	defer v.mu.Unlock()
	if s.closed || v.closed {
		return false, fmt.Errorf("Vulkan RecurrentMoE session closed")
	}
	if capacity < 1 {
		capacity = max(1, v.idxShape.maxVisible)
	}
	kvRowElems := v.idxShape.kvHeads * v.idxShape.width
	kvBufWords := capacity * kvRowElems
	if v.fp16KV {
		kvBufWords /= 2
	}
	kvKeyOff := make([]int, v.numLayers)
	kvValOff := make([]int, v.numLayers)
	for i := range v.numLayers {
		kvKeyOff[i] = -1
		kvValOff[i] = -1
	}
	kvWords := 0
	for _, lb := range layers {
		if lb.Layer < 0 || lb.Layer >= v.numLayers {
			continue
		}
		kvKeyOff[lb.Layer] = kvWords
		kvWords += kvBufWords
		kvValOff[lb.Layer] = kvWords
		kvWords += kvBufWords
	}
	if kvWords > 0 {
		kvBytes := 4 * kvWords
		buf, err := v.allocDeviceLocked(kvBytes, nil, true)
		if err != nil {
			return false, err
		}
		v.freeBufLocked(s.kvBuf)
		s.kvBuf = buf
		s.kvBytes = kvBytes
		s.kvCap = capacity
		s.kvPos = 0
		s.fp16KV = v.fp16KV
		s.kvKeyOff = kvKeyOff
		s.kvValOff = kvValOff
	}
	return true, nil
}

func (s *vkRecurrentMoESession) StartRoutedDecode(ple []backend.RecurrentMoEDecodePLEBoundary, normalizeTopK bool) (bool, error) {
	v := s.model
	v.mu.Lock()
	defer v.mu.Unlock()
	if s.closed || v.closed {
		return false, fmt.Errorf("Vulkan RecurrentMoE session closed")
	}
	s.normalize = normalizeTopK
	if len(ple) > 0 && s.pleBuf == nil {
		pleOff := make([]int, v.numLayers)
		for i := range v.numLayers {
			pleOff[i] = -1
		}
		pleWords := 0
		for _, p := range ple {
			if p.Layer < 0 || p.Layer >= v.numLayers {
				continue
			}
			pleOff[p.Layer] = pleWords
			pleWords += len(p.History)
		}
		if pleWords > 0 {
			pleBytes := 4 * pleWords
			buf, err := v.allocDeviceLocked(pleBytes, nil, true)
			if err != nil {
				return false, err
			}
			s.pleBuf = buf
			s.pleBytes = pleBytes
			s.pleOff = pleOff
		}
	}
	return true, nil
}

func (s *vkRecurrentMoESession) StartResidentPrefill() (bool, error) {
	v := s.model
	v.mu.Lock()
	defer v.mu.Unlock()
	if err := v.ensureScratchLocked(); err != nil {
		return false, err
	}
	return true, nil
}

func (s *vkRecurrentMoESession) ForwardDeltaNetToken(_ int, _, _ []float32) error {
	return fmt.Errorf("Vulkan resident session does not support standalone ForwardDeltaNetToken; use ForwardRoutedDecodeToken")
}
func (s *vkRecurrentMoESession) ForwardIndexedAttentionToken(_ int, _, _, _ []float32) error {
	return fmt.Errorf("Vulkan resident session does not support standalone ForwardIndexedAttentionToken; use ForwardRoutedDecodeToken")
}
func (s *vkRecurrentMoESession) ForwardRoutedDecodeToken(streams, rotary []float32, embeddings [][]float32) error {
	v := s.model
	if len(streams) < v.hidden {
		return fmt.Errorf("Vulkan routed decode streams too short (%d < %d)", len(streams), v.hidden)
	}
	if _, err := v.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
		Session:     s,
		Input:       streams[:v.hidden],
		Rotary:      rotary,
		Embeddings:  embeddings,
		SkipReadout: true,
	}}); err != nil {
		return err
	}
	if len(streams) >= v.streams*v.hidden {
		v.mu.Lock()
		nBytes := 4 * v.streams * v.hidden
		stage, err := v.allocHostLocked(nBytes, nil)
		if err == nil {
			srcs := []*C.vkq4_buf{v.streamsBuf.ptr}
			dsts := []*C.vkq4_buf{stage.ptr}
			zero := []C.size_t{0}
			sz := []C.size_t{C.size_t(nBytes)}
			var verr C.vkq4_error
			if C.vkq4_copy_multi(v.ctx, &srcs[0], &zero[0], &dsts[0], &zero[0], &sz[0], 1, &verr) == 0 {
				_ = C.vkq4_invalidate_host(v.ctx, stage.ptr, &verr)
				copy(streams[:v.streams*v.hidden], unsafe.Slice((*float32)(C.vkq4_buf_mapping(stage.ptr)), v.streams*v.hidden))
			}
			v.freeBufLocked(stage)
		}
		v.mu.Unlock()
	}
	return nil
}
func (s *vkRecurrentMoESession) ForwardRoutedDecodeGreedy(streams, rotary []float32, embeddings [][]float32) (int32, error) {
	v := s.model
	if len(streams) < v.hidden {
		return 0, fmt.Errorf("Vulkan routed greedy streams too short (%d < %d)", len(streams), v.hidden)
	}
	res, err := v.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
		Session:    s,
		Input:      streams[:v.hidden],
		Rotary:     rotary,
		Embeddings: embeddings,
	}})
	if err != nil {
		return 0, err
	}
	return res[0].GreedyToken, nil
}
func (s *vkRecurrentMoESession) ForwardResidentPrefill(lastStreams, input, rotary []float32, embeddings [][]float32) error {
	v := s.model
	tokens := len(input) / v.hidden
	if tokens < 1 {
		return fmt.Errorf("empty Vulkan resident prefill")
	}
	rotWords := len(rotary) / tokens
	for t := range tokens {
		pleIn := make([][]float32, len(embeddings))
		for i, emb := range embeddings {
			w := len(emb) / tokens
			pleIn[i] = emb[t*w : (t+1)*w]
		}
		if _, err := v.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
			Session: s, Input: input[t*v.hidden : (t+1)*v.hidden],
			Rotary: rotary[t*rotWords : (t+1)*rotWords], Embeddings: pleIn, SkipReadout: true,
		}}); err != nil {
			return err
		}
	}
	if len(lastStreams) == v.streams*v.hidden {
		v.mu.Lock()
		stage, err := v.allocHostLocked(4*len(lastStreams), nil)
		if err == nil {
			srcs := []*C.vkq4_buf{v.streamsBuf.ptr}
			dsts := []*C.vkq4_buf{stage.ptr}
			zero := []C.size_t{0}
			sz := []C.size_t{C.size_t(4 * len(lastStreams))}
			var verr C.vkq4_error
			if C.vkq4_copy_multi(v.ctx, &srcs[0], &zero[0], &dsts[0], &zero[0], &sz[0], 1, &verr) == 0 {
				_ = C.vkq4_invalidate_host(v.ctx, stage.ptr, &verr)
				copy(lastStreams, unsafe.Slice((*float32)(C.vkq4_buf_mapping(stage.ptr)), len(lastStreams)))
			}
			v.freeBufLocked(stage)
		}
		v.mu.Unlock()
	}
	return nil
}

func (s *vkRecurrentMoESession) AdapterIdentity() backend.RecurrentMoEAdapterIdentity {
	s.model.mu.Lock()
	defer s.model.mu.Unlock()
	return s.adapterIdent
}

func (s *vkRecurrentMoESession) ActivateAdapter(raw backend.RecurrentMoELoRAHandle, atPos int) error {
	v := s.model
	v.mu.Lock()
	defer v.mu.Unlock()
	if s.closed || v.closed {
		return fmt.Errorf("cannot activate adapter on closed Vulkan session")
	}
	if raw == nil {
		if s.adapterIdent.Active {
			return fmt.Errorf("cannot deactivate adapter %q on mutated Vulkan session", s.adapterIdent.AdapterID)
		}
		return nil
	}
	h, ok := raw.(*vkRecurrentMoELoRA)
	if !ok || h == nil || h.model != v || h.buf == nil || h.refs <= 0 {
		return fmt.Errorf("invalid or released Vulkan RecurrentMoE LoRA handle")
	}
	if s.adapterIdent.Active {
		if s.adapter == h || (s.adapterIdent.Digest != "" && s.adapterIdent.Digest == h.digest) {
			return nil
		}
		return fmt.Errorf("cannot switch Vulkan session adapter from %q to %q", s.adapterIdent.AdapterID, h.adapterID)
	}
	h.acquireLocked()
	s.adapter = h
	s.adapterIdent = backend.RecurrentMoEAdapterIdentity{
		AdapterID: h.adapterID, Digest: h.digest, ActivatedAtPos: atPos, Active: true,
	}
	return nil
}

func copyVulkanSessionD2DLocked(v *RecurrentMoEResident, dst, src *vkRecurrentMoESession) error {
	var srcs, dsts [3]*C.vkq4_buf
	var srcOffs, dstOffs, sizes [3]C.size_t
	n := 0
	if src.deltaBuf != nil && src.deltaBytes > 0 {
		srcs[n], dsts[n], sizes[n] = src.deltaBuf.ptr, dst.deltaBuf.ptr, C.size_t(src.deltaBytes)
		n++
	}
	if src.kvBuf != nil && src.kvBytes > 0 {
		srcs[n], dsts[n], sizes[n] = src.kvBuf.ptr, dst.kvBuf.ptr, C.size_t(src.kvBytes)
		n++
	}
	if src.pleBuf != nil && src.pleBytes > 0 {
		srcs[n], dsts[n], sizes[n] = src.pleBuf.ptr, dst.pleBuf.ptr, C.size_t(src.pleBytes)
		n++
	}
	var verr C.vkq4_error
	if C.vkq4_copy_multi(v.ctx, &srcs[0], &srcOffs[0], &dsts[0], &dstOffs[0], &sizes[0], C.int(n), &verr) != 0 {
		return vkq4Err(&verr)
	}
	return nil
}

func (s *vkRecurrentMoESession) Clone() (backend.DeltaNetDecodeSession, error) {
	v := s.model
	v.mu.Lock()
	defer v.mu.Unlock()
	if s.closed || v.closed {
		return nil, fmt.Errorf("cannot clone closed Vulkan session")
	}
	dst := &vkRecurrentMoESession{
		model: v, deltaConvOff: append([]int(nil), s.deltaConvOff...), deltaRecOff: append([]int(nil), s.deltaRecOff...),
		deltaBytes: s.deltaBytes, fp16Delta: s.fp16Delta,
		kvKeyOff: append([]int(nil), s.kvKeyOff...), kvValOff: append([]int(nil), s.kvValOff...),
		kvBytes: s.kvBytes, kvCap: s.kvCap, kvPos: s.kvPos, fp16KV: s.fp16KV,
		pleOff: append([]int(nil), s.pleOff...), pleBytes: s.pleBytes,
		normalize: s.normalize, adapter: s.adapter, adapterIdent: s.adapterIdent,
	}
	var err error
	if dst.deltaBuf, err = v.allocDeviceLocked(s.deltaBytes, nil, false); err != nil {
		return nil, err
	}
	if s.kvBuf != nil {
		if dst.kvBuf, err = v.allocDeviceLocked(s.kvBytes, nil, false); err != nil {
			v.freeBufLocked(dst.deltaBuf)
			return nil, err
		}
	}
	if s.pleBuf != nil {
		if dst.pleBuf, err = v.allocDeviceLocked(s.pleBytes, nil, false); err != nil {
			v.freeBufLocked(dst.kvBuf)
			v.freeBufLocked(dst.deltaBuf)
			return nil, err
		}
	}
	if err := copyVulkanSessionD2DLocked(v, dst, s); err != nil {
		v.freeBufLocked(dst.pleBuf)
		v.freeBufLocked(dst.kvBuf)
		v.freeBufLocked(dst.deltaBuf)
		return nil, err
	}
	if dst.adapter != nil {
		dst.adapter.acquireLocked()
	}
	return dst, nil
}

func (s *vkRecurrentMoESession) CopyFrom(raw backend.DeltaNetDecodeSession) error {
	if raw == s {
		return nil
	}
	src, ok := raw.(*vkRecurrentMoESession)
	if !ok || src == nil || src.model != s.model {
		return fmt.Errorf("Vulkan CopyFrom requires session from same model")
	}
	v := s.model
	v.mu.Lock()
	defer v.mu.Unlock()
	if s.closed || src.closed || v.closed {
		return fmt.Errorf("cannot CopyFrom closed Vulkan session")
	}
	if err := copyVulkanSessionD2DLocked(v, s, src); err != nil {
		return err
	}
	s.kvPos = src.kvPos
	if s.adapter != src.adapter {
		if src.adapter != nil {
			src.adapter.acquireLocked()
		}
		if s.adapter != nil {
			s.adapter.releaseLocked()
		}
		s.adapter = src.adapter
	}
	s.adapterIdent = src.adapterIdent
	return nil
}

func (s *vkRecurrentMoESession) Close() error {
	v := s.model
	v.mu.Lock()
	defer v.mu.Unlock()
	if s.closed {
		return nil
	}
	s.closed = true
	v.freeBufLocked(s.deltaBuf)
	v.freeBufLocked(s.kvBuf)
	v.freeBufLocked(s.pleBuf)
	if s.adapter != nil {
		s.adapter.releaseLocked()
		s.adapter = nil
	}
	return nil
}

// ---------------------------------------------------------------------------
// Single-Command-Buffer Batched Decode on Vulkan 1.1
// ---------------------------------------------------------------------------

func (v *RecurrentMoEResident) addOp(pipe int, gx, gy int, bufs [8]*vkBuf, params [16]uint32) {
	var op C.vkq4_op
	op.pipe = C.int(pipe)
	op.gx = C.uint32_t(gx)
	op.gy = C.uint32_t(gy)
	op.gz = 1
	for i := range 8 {
		if bufs[i] != nil {
			op.bufs[i] = bufs[i].ptr
		}
	}
	for i := range 16 {
		op.params[i] = C.uint32_t(params[i])
	}
	v.ops = append(v.ops, op)
}

func (v *RecurrentMoEResident) addBarrier() {
	var op C.vkq4_op
	op.pipe = -1
	v.ops = append(v.ops, op)
}

func (v *RecurrentMoEResident) execOpsLocked() error {
	if len(v.ops) == 0 {
		return nil
	}
	var verr C.vkq4_error
	if C.vkq4_exec_ops(v.ctx, &v.ops[0], C.size_t(len(v.ops)), &verr) != 0 {
		return vkq4Err(&verr)
	}
	return nil
}

func (v *RecurrentMoEResident) StepResidentBatch(items []backend.RecurrentMoEBatchStepItem) ([]backend.RecurrentMoEBatchStepResult, error) {
	batch := len(items)
	if batch < 1 || batch > vkRecurrentMoEMaxBatch {
		return nil, fmt.Errorf("invalid Vulkan RecurrentMoE batch size %d", batch)
	}
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.closed {
		return nil, fmt.Errorf("Vulkan RecurrentMoE workspace is closed")
	}
	if err := v.ensureScratchLocked(); err != nil {
		return nil, err
	}

	allSkip, wantTopK, wantSel, wantFull := true, false, false, false
	sessions := make([]*vkRecurrentMoESession, batch)
	for b, it := range items {
		s, ok := it.Session.(*vkRecurrentMoESession)
		if !ok || s == nil || s.model != v || s.closed {
			return nil, fmt.Errorf("invalid Vulkan RecurrentMoE session at slot %d", b)
		}
		if it.NeedLogits {
			wantFull = true
		}
		if it.TopK > 0 {
			wantTopK = true
		}
		if len(it.SelectedLogits) > 0 {
			wantSel = true
		}
		if !it.SkipReadout || it.NeedLogits || it.TopK > 0 || len(it.SelectedLogits) > 0 {
			allSkip = false
		}
		sessions[b] = s
	}

	started := time.Now()
	const maxB = vkRecurrentMoEMaxBatch
	width := v.streams * v.hidden
	rotWords := 2 * v.idxShape.rotaryHalf
	pleEmbed := v.hidden
	if len(v.pleOrder) > 0 && v.pleLayers[v.pleOrder[0]].embedWidth > 0 {
		pleEmbed = v.pleLayers[v.pleOrder[0]].embedWidth
	}

	inDst := unsafe.Slice((*float32)(C.vkq4_buf_mapping(v.inputStage.ptr)), maxB*v.hidden)
	rotDst := unsafe.Slice((*float32)(C.vkq4_buf_mapping(v.rotaryStage.ptr)), maxB*max(2, rotWords))
	pleDst := unsafe.Slice((*float32)(C.vkq4_buf_mapping(v.pleEmbStage.ptr)), max(1, len(v.pleOrder))*maxB*pleEmbed)
	statusDst := unsafe.Slice((*int32)(C.vkq4_buf_mapping(v.statusStage.ptr)), 4)
	statusDst[0] = vkRecurrentMoERouterOK

	for b := range batch {
		copy(inDst[b*v.hidden:(b+1)*v.hidden], items[b].Input)
		if rotWords > 0 && len(items[b].Rotary) == rotWords {
			copy(rotDst[b*rotWords:(b+1)*rotWords], items[b].Rotary)
		}
		for pIdx := range v.pleOrder {
			if pIdx < len(items[b].Embeddings) {
				copy(pleDst[(pIdx*maxB+b)*pleEmbed:(pIdx*maxB+b+1)*pleEmbed], items[b].Embeddings[pIdx])
			}
		}
	}
	if wantSel {
		cntDst := unsafe.Slice((*int32)(C.vkq4_buf_mapping(v.selCountsStage.ptr)), maxB)
		idsDst := unsafe.Slice((*int32)(C.vkq4_buf_mapping(v.selIDsStage.ptr)), maxB*backend.RecurrentMoEBatchMaxSelectedLogits)
		for b := range batch {
			sel := items[b].SelectedLogits
			cntDst[b] = int32(len(sel))
			for j, id := range sel {
				idsDst[b*backend.RecurrentMoEBatchMaxSelectedLogits+j] = id
			}
		}
	}
	var verr C.vkq4_error
	for _, hb := range []*vkBuf{v.inputStage, v.rotaryStage, v.pleEmbStage, v.statusStage, v.selCountsStage, v.selIDsStage} {
		_ = C.vkq4_flush_host(v.ctx, hb.ptr, &verr)
	}

	v.ops = v.ops[:0]
	q4MatVec := func(w, in, out *vkBuf, rows, cols, toks, inOff, outOff int, invStreams float32) {
		v.addOp(C.VKQ4_PIPE_LINEAR, (rows+3)/4, (toks+3)/4,
			[8]*vkBuf{w, in, nil, nil, out},
			[16]uint32{5, uint32(rows), uint32(cols), uint32(toks), uint32(inOff), uint32(outOff), math.Float32bits(invStreams)})
	}
	invStreams := float32(1.0 / float64(v.streams))
	runResMix := func(mix vkMixLayer, pending *vkBuf, hasInj bool) {
		hasP := uint32(0)
		pBuf := v.mixedBuf
		if pending != nil {
			hasP = 1
			pBuf = pending
		}
		v.addOp(C.VKQ4_PIPE_LINEAR, v.streams, batch,
			[8]*vkBuf{pBuf, v.injGateBuf, mix.norm, nil, v.streamsBuf, v.normedBuf},
			[16]uint32{2, uint32(v.hidden), uint32(v.streams), math.Float32bits(mix.epsilon), hasP})
		v.addBarrier()
		q4MatVec(mix.down, v.normedBuf, v.mixLowBuf, v.resRank, width, batch, 0, 0, invStreams)
		if hasInj && mix.injection != nil {
			v.addOp(C.VKQ4_PIPE_LINEAR, v.streams, batch,
				[8]*vkBuf{v.normedBuf, mix.injection, nil, nil, v.injGateBuf},
				[16]uint32{4, uint32(v.hidden), uint32(v.streams)})
		}
		v.addBarrier()
		q4MatVec(mix.up, v.mixLowBuf, v.mixUpBuf, width, v.resRank, batch, 0, 0, 0)
		v.addBarrier()
		v.addOp(C.VKQ4_PIPE_LINEAR, (v.hidden+127)/128, batch,
			[8]*vkBuf{v.normedBuf, v.mixUpBuf, nil, nil, v.mixedBuf},
			[16]uint32{3, uint32(v.hidden), uint32(v.streams)})
		v.addBarrier()
	}
	runLoRA := func(x, gate, out *vkBuf, targetIdx, inDim, outDim int) {
		hasG := uint32(0)
		gBuf := v.sharedWBuf
		if gate != nil {
			hasG = 1
			gBuf = gate
		}
		any := false
		for b, s := range sessions {
			if s.adapter == nil || s.adapter.buf == nil {
				continue
			}
			any = true
			v.addOp(C.VKQ4_PIPE_LINEAR, backend.RecurrentMoELoRAMaxRank, 1,
				[8]*vkBuf{x, gBuf, s.adapter.buf, nil, v.loraMidBuf},
				[16]uint32{9, uint32(targetIdx), uint32(inDim), uint32(b), hasG})
		}
		if !any {
			return
		}
		v.addBarrier()
		for b, s := range sessions {
			if s.adapter == nil || s.adapter.buf == nil {
				continue
			}
			v.addOp(C.VKQ4_PIPE_LINEAR, (outDim+127)/128, 1,
				[8]*vkBuf{v.loraMidBuf, nil, s.adapter.buf, nil, out},
				[16]uint32{10, uint32(targetIdx), uint32(outDim), uint32(b)})
		}
		v.addBarrier()
	}

	// 1. Seed 4 residual streams.
	v.addOp(C.VKQ4_PIPE_LINEAR, (width+127)/128, batch,
		[8]*vkBuf{v.inputStage, nil, nil, nil, v.streamsBuf},
		[16]uint32{0, uint32(v.hidden), uint32(width)})
	v.addBarrier()

	pleIdx := 0
	var pendingUpdate *vkBuf
	qkvRows := (2*v.deltaShape.keyHeads + v.deltaShape.valueHeads) * v.deltaShape.keyWidth
	valDim := v.deltaShape.valueHeads * v.deltaShape.valueWidth
	attnOut := v.idxShape.heads * v.idxShape.width
	kvDim := v.idxShape.kvHeads * v.idxShape.width
	normFlag := uint32(0)
	if sessions[0].normalize {
		normFlag = 1
	}

	for l := range v.numLayers {
		if pleIdx < len(v.pleOrder) && v.pleOrder[pleIdx] == l {
			if pendingUpdate != nil {
				v.addOp(C.VKQ4_PIPE_LINEAR, (width+127)/128, batch,
					[8]*vkBuf{pendingUpdate, v.injGateBuf, nil, nil, v.streamsBuf},
					[16]uint32{1, uint32(v.hidden), uint32(v.streams)})
				v.addBarrier()
				pendingUpdate = nil
			}
			pl := v.pleLayers[l]
			embOff := pleIdx * maxB * pleEmbed
			q4MatVec(pl.key, v.pleEmbStage, v.pleKeyBuf, width, pl.embedWidth, batch, embOff, 0, 0)
			q4MatVec(pl.value, v.pleEmbStage, v.pleValBuf, v.hidden, pl.embedWidth, batch, embOff, 0, 0)
			v.addBarrier()
			v.addOp(C.VKQ4_PIPE_STATE_VOCAB, 2*v.streams, batch,
				[8]*vkBuf{v.streamsBuf, pl.keyNorm, pl.queryNorm, nil, v.pleKeyBuf, v.pleQueryBuf},
				[16]uint32{5, uint32(v.hidden), uint32(v.streams), math.Float32bits(pl.epsilon)})
			v.addBarrier()
			invSqrtBits := math.Float32bits(float32(1.0 / math.Sqrt(float64(v.hidden))))
			for b, s := range sessions {
				v.addOp(C.VKQ4_PIPE_STATE_VOCAB, v.streams, 1,
					[8]*vkBuf{v.pleKeyBuf, v.pleQueryBuf, v.pleValBuf, pl.convParams, v.streamsBuf, v.pleGatedBuf, s.pleBuf},
					[16]uint32{6, uint32(v.hidden), uint32(v.streams), uint32(pl.ngram), uint32(pl.kernel), invSqrtBits, math.Float32bits(pl.epsilon), uint32(b), uint32(s.pleOff[l])})
			}
			v.addBarrier()
			pleIdx++
		}

		runResMix(v.mixLayers[l][0], pendingUpdate, true)
		pendingUpdate = nil

		var attnUpdate *vkBuf
		if v.isDelta[l] {
			dl := v.deltaLayers[l]
			q4MatVec(dl.qkv, v.mixedBuf, v.deltaQKVBuf, qkvRows, v.hidden, batch, 0, 0, 0)
			q4MatVec(dl.z, v.mixedBuf, v.deltaZBuf, valDim, v.hidden, batch, 0, 0, 0)
			q4MatVec(dl.a, v.mixedBuf, v.deltaABuf, v.deltaShape.valueHeads, v.hidden, batch, 0, 0, 0)
			q4MatVec(dl.b, v.mixedBuf, v.deltaBBuf, v.deltaShape.valueHeads, v.hidden, batch, 0, 0, 0)
			v.addBarrier()
			betaBaseOff := uint32(maxB * v.deltaShape.valueHeads)
			for b, s := range sessions {
				v.addOp(C.VKQ4_PIPE_STATE_VOCAB, v.deltaShape.keyHeads+v.deltaShape.valueHeads, 1,
					[8]*vkBuf{v.deltaQKVBuf, dl.convParams, v.deltaABuf, v.deltaBBuf, s.deltaBuf, v.deltaConvBuf, v.deltaDotBuf, v.deltaDecBeta},
					[16]uint32{0, uint32(v.deltaShape.keyHeads), uint32(v.deltaShape.valueHeads), uint32(v.deltaShape.keyWidth),
						uint32(qkvRows), uint32(v.deltaShape.convWidth), dl.aLogWordOff, uint32(b), uint32(s.deltaConvOff[l]), betaBaseOff})
			}
			v.addBarrier()
			for b, s := range sessions {
				fp16D := uint32(0)
				if s.fp16Delta {
					fp16D = 1
				}
				v.addOp(C.VKQ4_PIPE_STATE_VOCAB, v.deltaShape.valueHeads, 1,
					[8]*vkBuf{v.deltaConvBuf, v.deltaDotBuf, v.deltaDecBeta, nil, s.deltaBuf, v.deltaGateBuf},
					[16]uint32{1, uint32(v.deltaShape.keyHeads), uint32(v.deltaShape.valueHeads), uint32(qkvRows),
						fp16D, betaBaseOff, uint32(s.deltaRecOff[l]), uint32(b)})
			}
			v.addBarrier()
			v.addOp(C.VKQ4_PIPE_STATE_VOCAB, v.deltaShape.valueHeads, batch,
				[8]*vkBuf{v.deltaZBuf, dl.norm, nil, nil, v.deltaGateBuf},
				[16]uint32{2, uint32(v.deltaShape.valueHeads), math.Float32bits(dl.epsilon), dl.siluGate})
			v.addBarrier()
			q4MatVec(dl.output, v.deltaGateBuf, v.deltaOutBuf, v.hidden, valDim, batch, 0, 0, 0)
			v.addBarrier()
			runLoRA(v.deltaGateBuf, nil, v.deltaOutBuf, l*backend.RecurrentMoELoRATargetCount+backend.RecurrentMoELoRATargetAttnOut, valDim, v.hidden)
			attnUpdate = v.deltaOutBuf
		} else {
			il := v.idxLayers[l]
			q4MatVec(il.q, v.mixedBuf, v.idxQBuf, 2*attnOut, v.hidden, batch, 0, 0, 0)
			q4MatVec(il.k, v.mixedBuf, v.idxKBuf, kvDim, v.hidden, batch, 0, 0, 0)
			q4MatVec(il.v, v.mixedBuf, v.idxVBuf, kvDim, v.hidden, batch, 0, 0, 0)
			v.addBarrier()
			scaleBits := math.Float32bits(float32(1.0 / math.Sqrt(float64(v.idxShape.width))))
			for b, s := range sessions {
				fp16K := uint32(0)
				if s.fp16KV {
					fp16K = 1
				}
				v.addOp(C.VKQ4_PIPE_STATE_VOCAB, v.idxShape.heads+v.idxShape.kvHeads, 1,
					[8]*vkBuf{v.idxKBuf, v.idxVBuf, il.qkNorm, v.rotaryStage, v.idxQBuf, s.kvBuf},
					[16]uint32{3, uint32(v.idxShape.heads), uint32(v.idxShape.kvHeads), uint32(v.idxShape.width),
						uint32(v.idxShape.rotaryHalf), math.Float32bits(il.epsilon), fp16K, uint32(b),
						uint32(s.kvKeyOff[l]), uint32(s.kvValOff[l]), uint32(s.kvPos)})
			}
			v.addBarrier()
			for b, s := range sessions {
				fp16K := uint32(0)
				if s.fp16KV {
					fp16K = 1
				}
				v.addOp(C.VKQ4_PIPE_STATE_VOCAB, v.idxShape.heads, 1,
					[8]*vkBuf{v.idxQBuf, s.kvBuf, nil, nil, v.idxAttnBuf},
					[16]uint32{4, uint32(v.idxShape.heads), uint32(v.idxShape.kvHeads), uint32(v.idxShape.width),
						scaleBits, fp16K, 0, uint32(b), uint32(s.kvKeyOff[l]), uint32(s.kvValOff[l]), uint32(s.kvPos)})
			}
			v.addBarrier()
			q4MatVec(il.output, v.idxAttnBuf, v.idxOutBuf, v.hidden, attnOut, batch, 0, 0, 0)
			v.addBarrier()
			runLoRA(v.idxAttnBuf, nil, v.idxOutBuf, l*backend.RecurrentMoELoRATargetCount+backend.RecurrentMoELoRATargetAttnOut, attnOut, v.hidden)
			attnUpdate = v.idxOutBuf
		}

		runResMix(v.mixLayers[l][1], attnUpdate, true)

		// Shared expert + Router + TQ3 input rotate (all read mixedBuf concurrently!)
		sh := v.shared[l]
		v.addOp(C.VKQ4_PIPE_LINEAR, (v.sharedWidth+1+3)/4, (batch+3)/4,
			[8]*vkBuf{sh.gate, sh.up, sh.score, v.mixedBuf, v.sharedActBuf, v.sharedWBuf},
			[16]uint32{7, uint32(v.hidden), uint32(v.sharedWidth), uint32(batch)})
		v.addOp(C.VKQ4_PIPE_LINEAR, (v.numExperts+3)/4, (batch+3)/4,
			[8]*vkBuf{v.routers[l], v.mixedBuf, nil, nil, v.routerScrBuf},
			[16]uint32{6, uint32(v.hidden), uint32(v.numExperts), uint32(batch)})
		v.addOp(C.VKQ4_PIPE_MOE_TQ3, v.hidden/128, batch,
			[8]*vkBuf{v.mixedBuf, v.permBuf, v.sign1Buf, v.sign2Buf, v.expInRotBuf},
			[16]uint32{0, uint32(v.hidden), v.rotRounds})
		v.addBarrier()

		v.addOp(C.VKQ4_PIPE_LINEAR, (v.hidden+3)/4, (batch+3)/4,
			[8]*vkBuf{sh.down, v.sharedActBuf, v.sharedWBuf, nil, v.sharedOutBuf},
			[16]uint32{8, uint32(v.hidden), uint32(v.sharedWidth), uint32(batch), 1})
		v.addOp(C.VKQ4_PIPE_MOE_TQ3, batch, 1,
			[8]*vkBuf{v.routerScrBuf, nil, nil, nil, v.routeIDsBuf, v.routeWBuf, nil, v.statusStage},
			[16]uint32{3, uint32(v.numExperts), uint32(v.topK), normFlag, uint32(l)})
		v.addBarrier()

		runLoRA(v.sharedActBuf, v.sharedWBuf, v.sharedOutBuf, l*backend.RecurrentMoELoRATargetCount+backend.RecurrentMoELoRATargetSharedDown, v.sharedWidth, v.hidden)

		routes := batch * v.topK
		v.addOp(C.VKQ4_PIPE_MOE_TQ3, (2*v.expertWidth+3)/4, routes,
			[8]*vkBuf{v.banks[l][0], v.expInRotBuf, v.routeIDsBuf, v.centroids, v.expGateUpBuf},
			[16]uint32{2, uint32(2 * v.expertWidth), uint32(v.hidden), uint32(v.gateBytes / 4), uint32(v.hidden), uint32(v.topK), v.tq3Mode, 1})
		v.addBarrier()
		v.addOp(C.VKQ4_PIPE_MOE_TQ3, v.expertWidth/128, routes,
			[8]*vkBuf{v.expGateUpBuf, v.permBuf, v.sign1Buf, v.sign2Buf, v.expActRotBuf},
			[16]uint32{1, uint32(v.expertWidth), v.rotRounds, 0, 0, 0, 0, math.Float32bits(v.gateSoftcap), math.Float32bits(v.upSoftcap)})
		v.addBarrier()
		v.addOp(C.VKQ4_PIPE_MOE_TQ3, (v.hidden+3)/4, routes,
			[8]*vkBuf{v.banks[l][1], v.expActRotBuf, v.routeIDsBuf, v.centroids, v.expPartBuf},
			[16]uint32{2, uint32(v.hidden), uint32(v.expertWidth), uint32(v.downBytes / 4), uint32(v.expertWidth), uint32(v.topK), v.tq3Mode, 0})
		v.addBarrier()
		v.addOp(C.VKQ4_PIPE_MOE_TQ3, (v.hidden+127)/128, batch,
			[8]*vkBuf{v.expPartBuf, v.routeWBuf, v.sharedOutBuf, nil, v.expOutBuf},
			[16]uint32{4, uint32(v.hidden), uint32(v.topK), 1})
		v.addBarrier()
		pendingUpdate = v.expOutBuf
	}

	if !allSkip {
		runResMix(v.readoutMix, pendingUpdate, false)
		for off := 0; off < batch; off += v.logitCap {
			chunk := min(v.logitCap, batch-off)
			q4MatVec(v.vocabBuf, v.mixedBuf, v.logitsBuf, v.vocabRows, v.hidden, chunk, off*v.hidden, 0, 0)
			v.addBarrier()
			if wantSel {
				v.addOp(C.VKQ4_PIPE_STATE_VOCAB, chunk, 1,
					[8]*vkBuf{v.logitsBuf, v.selIDsStage, v.selCountsStage, nil, v.selValsStage},
					[16]uint32{11, uint32(v.vocabRows), backend.RecurrentMoEBatchMaxSelectedLogits, uint32(off)})
			}
			if wantTopK || wantSel {
				blocks := min(vkRecurrentMoETopKBlocks, max(1, (v.vocabRows+127)/128))
				v.addOp(C.VKQ4_PIPE_STATE_VOCAB, blocks, chunk,
					[8]*vkBuf{v.logitsBuf, nil, nil, nil, v.topkPartBuf},
					[16]uint32{7, uint32(v.vocabRows), uint32(blocks)})
				v.addBarrier()
				v.addOp(C.VKQ4_PIPE_STATE_VOCAB, 1, chunk,
					[8]*vkBuf{v.topkPartBuf, nil, nil, nil, v.topkOutStage, v.choicesStage},
					[16]uint32{8, uint32(v.vocabRows), uint32(blocks), uint32(off)})
			} else {
				blocks := min(128, max(1, (v.vocabRows+127)/128))
				v.addOp(C.VKQ4_PIPE_STATE_VOCAB, blocks, chunk,
					[8]*vkBuf{v.logitsBuf, nil, nil, nil, v.argmaxPart},
					[16]uint32{9, uint32(v.vocabRows), uint32(blocks)})
				v.addBarrier()
				v.addOp(C.VKQ4_PIPE_STATE_VOCAB, 1, chunk,
					[8]*vkBuf{v.argmaxPart, nil, nil, nil, v.choicesStage},
					[16]uint32{10, uint32(v.vocabRows), uint32(blocks), uint32(off)})
			}
			if off+v.logitCap < batch {
				v.addBarrier()
			}
		}
	}

	if err := v.execOpsLocked(); err != nil {
		return nil, err
	}
	for _, hb := range []*vkBuf{v.statusStage, v.choicesStage, v.topkOutStage, v.selValsStage, v.logitsBuf} {
		_ = C.vkq4_invalidate_host(v.ctx, hb.ptr, &verr)
	}
	if statusDst[0] != vkRecurrentMoERouterOK {
		bad := int(statusDst[0])
		return nil, fmt.Errorf("Vulkan RecurrentMoE router layer %d non-finite expert %d", bad/v.numExperts, bad%v.numExperts)
	}

	results := make([]backend.RecurrentMoEBatchStepResult, batch)
	for _, s := range sessions {
		s.kvPos++
	}
	if !allSkip {
		chSrc := unsafe.Slice((*int32)(C.vkq4_buf_mapping(v.choicesStage.ptr)), maxB*2)
		for b := range batch {
			tok, inv := chSrc[2*b], chSrc[2*b+1]
			if inv != math.MaxInt32 || tok < 0 || int(tok) >= v.vocabRows {
				return nil, fmt.Errorf("Vulkan RecurrentMoE slot %d non-finite vocab logit %d", b, inv)
			}
			results[b].GreedyToken = tok
		}
		if wantTopK {
			topSrc := unsafe.Slice((*uint32)(C.vkq4_buf_mapping(v.topkOutStage.ptr)), batch*vkRecurrentMoETopKWords)
			for b := range batch {
				k := min(items[b].TopK, v.vocabRows)
				if k <= 0 {
					continue
				}
				base := b * vkRecurrentMoETopKWords
				ids := make([]int32, k)
				vals := make([]float32, k)
				for j := range k {
					ids[j] = int32(topSrc[base+j])
					vals[j] = math.Float32frombits(topSrc[base+64+j])
				}
				results[b].TopKIDs = ids
				results[b].TopKLogits = vals
				results[b].LogitMax = math.Float32frombits(topSrc[base+128])
				results[b].LogZ = math.Float32frombits(topSrc[base+129])
				results[b].Entropy = math.Float32frombits(topSrc[base+130])
			}
		}
		if wantSel {
			selSrc := unsafe.Slice((*float32)(C.vkq4_buf_mapping(v.selValsStage.ptr)), maxB*backend.RecurrentMoEBatchMaxSelectedLogits)
			for b := range batch {
				n := len(items[b].SelectedLogits)
				if n == 0 {
					continue
				}
				vals := make([]float32, n)
				copy(vals, selSrc[b*backend.RecurrentMoEBatchMaxSelectedLogits:b*backend.RecurrentMoEBatchMaxSelectedLogits+n])
				results[b].SelectedValues = vals
			}
		}
		if wantFull && batch <= v.logitCap {
			logSrc := unsafe.Slice((*float32)(C.vkq4_buf_mapping(v.logitsBuf.ptr)), batch*v.vocabRows)
			for b := range batch {
				if !items[b].NeedLogits {
					continue
				}
				out := make([]float32, v.vocabRows)
				copy(out, logSrc[b*v.vocabRows:(b+1)*v.vocabRows])
				results[b].Logits = out
			}
		}
		v.stats.VocabHeadEvaluations += uint64(batch)
	}
	v.stats.RoutedDecodeTokens += uint64(batch)
	v.stats.RoutedDecodeNanos += uint64(time.Since(started))
	v.stats.ExpertEvaluations += uint64(v.numLayers * batch * v.topK)
	return results, nil
}

func (v *RecurrentMoEResident) ForwardVocabHead(logits, input []float32) error {
	v.mu.Lock()
	defer v.mu.Unlock()
	if err := v.ensureScratchLocked(); err != nil {
		return err
	}
	copy(unsafe.Slice((*float32)(C.vkq4_buf_mapping(v.inputStage.ptr)), v.hidden), input)
	var verr C.vkq4_error
	_ = C.vkq4_flush_host(v.ctx, v.inputStage.ptr, &verr)
	v.ops = v.ops[:0]
	v.addOp(C.VKQ4_PIPE_LINEAR, (v.vocabRows+3)/4, 1,
		[8]*vkBuf{v.vocabBuf, v.inputStage, nil, nil, v.logitsBuf},
		[16]uint32{5, uint32(v.vocabRows), uint32(v.hidden), 1, 0, 0, 0})
	if err := v.execOpsLocked(); err != nil {
		return err
	}
	_ = C.vkq4_invalidate_host(v.ctx, v.logitsBuf.ptr, &verr)
	copy(logits, unsafe.Slice((*float32)(C.vkq4_buf_mapping(v.logitsBuf.ptr)), v.vocabRows))
	v.stats.VocabHeadEvaluations++
	return nil
}

func (v *RecurrentMoEResident) ForwardGreedyVocabHead(input []float32) (int32, error) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if err := v.ensureScratchLocked(); err != nil {
		return 0, err
	}
	copy(unsafe.Slice((*float32)(C.vkq4_buf_mapping(v.inputStage.ptr)), v.hidden), input)
	var verr C.vkq4_error
	_ = C.vkq4_flush_host(v.ctx, v.inputStage.ptr, &verr)
	v.ops = v.ops[:0]
	v.addOp(C.VKQ4_PIPE_LINEAR, (v.vocabRows+3)/4, 1,
		[8]*vkBuf{v.vocabBuf, v.inputStage, nil, nil, v.logitsBuf},
		[16]uint32{5, uint32(v.vocabRows), uint32(v.hidden), 1, 0, 0, 0})
	v.addBarrier()
	blocks := min(128, max(1, (v.vocabRows+127)/128))
	v.addOp(C.VKQ4_PIPE_STATE_VOCAB, blocks, 1,
		[8]*vkBuf{v.logitsBuf, nil, nil, nil, v.argmaxPart},
		[16]uint32{9, uint32(v.vocabRows), uint32(blocks)})
	v.addBarrier()
	v.addOp(C.VKQ4_PIPE_STATE_VOCAB, 1, 1,
		[8]*vkBuf{v.argmaxPart, nil, nil, nil, v.choicesStage},
		[16]uint32{10, uint32(v.vocabRows), uint32(blocks), 0})
	if err := v.execOpsLocked(); err != nil {
		return 0, err
	}
	_ = C.vkq4_invalidate_host(v.ctx, v.choicesStage.ptr, &verr)
	ch := unsafe.Slice((*int32)(C.vkq4_buf_mapping(v.choicesStage.ptr)), 2)
	v.stats.VocabHeadEvaluations++
	return ch[0], nil
}

func (v *RecurrentMoEResident) ForwardResident(_ int, _, _ []float32, _ []backend.ExpertRoute) error {
	return fmt.Errorf("Vulkan RecurrentMoE uses full resident batched path")
}
func (v *RecurrentMoEResident) ForwardResidentBlock(_ int, _, _ []float32, _ []backend.ExpertRoute) error {
	return fmt.Errorf("Vulkan RecurrentMoE uses full resident batched path")
}
func (v *RecurrentMoEResident) ForwardResidentBlockWithRouter(_ int, _, _ []float32, _ func([]float32) ([]backend.ExpertRoute, error)) error {
	return fmt.Errorf("Vulkan RecurrentMoE uses full resident batched path")
}
func (v *RecurrentMoEResident) ForwardDeltaNetPrefill(_ int, _, _, _, _ []float32) error {
	return fmt.Errorf("Vulkan RecurrentMoE uses full resident prefill path")
}
func (v *RecurrentMoEResident) ForwardResidualMix(_ int, _ bool, _, _, _ []float32) error {
	return fmt.Errorf("Vulkan RecurrentMoE uses full resident prefill path")
}
func (v *RecurrentMoEResident) ForwardIndexedAttention(_ int, _, _, _, _, _ []float32, _, _ []int32) error {
	return fmt.Errorf("Vulkan RecurrentMoE uses full resident prefill path")
}
