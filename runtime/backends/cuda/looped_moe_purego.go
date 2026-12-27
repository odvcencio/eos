//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"bytes"
	_ "embed"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"
	"sync"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

//go:generate nvcc -arch=compute_75 --fmad=false -ptx looped_moe_cuda.cu -o looped_moe_cuda.ptx
//go:generate nvcc -arch=compute_80 --fmad=false -ptx looped_moe_cuda.cu -o looped_moe_cuda_sm80.ptx

//go:embed looped_moe_cuda.ptx.gz
var loopedPTX []byte

//go:embed looped_moe_cuda_sm80.ptx.gz
var loopedSM80PTX []byte

var _ backend.LoopedMoEDeviceExecutor = (*ResidentExperts)(nil)
var _ backend.LoopedMoEDeviceTraceExecutor = (*ResidentExperts)(nil)
var _ backend.LoopedMoEFastExecutor = (*ResidentExperts)(nil)
var _ backend.LoopedMoETopKExecutor = (*ResidentExperts)(nil)
var _ backend.LoopedMoEBatchPrefillExecutor = (*ResidentExperts)(nil)

// Identifies a captured looped decode graph. Mode 0 is body-only
// (prefill), 1 is greedy (body plus head plus argmax), 2 is top-k,
// and 3 ends at the normalized input to the vocabulary head. The active
// adapter pointer is part of the key because LoRA kernels (and their
// device pointers) differ between adapters. Nil means no adapter.
type loopedGraphKey struct {
	mode       int
	maxPass    int
	activeLoRA *loopedLoRAHandleImpl
}

// Returned (wrapped by no error) when graph capture fails before any
// kernel ran, so callers can fall back to the direct enqueue path.
var errLoopedGraphFallback = errors.New("looped decode graph capture unavailable")

// Device allocations are tracked on RoutedQ4.allocations, so the existing
// ResidentExperts.Close path frees them. The registry maps a resident
// workspace to its looped device without changing its struct definition.
var loopedDevices = struct {
	sync.Mutex
	byModel map[*ResidentExperts]*residentLoopedDevice
}{byModel: make(map[*ResidentExperts]*residentLoopedDevice)}

func (m *ResidentExperts) loopedDevice() *residentLoopedDevice {
	if m == nil {
		return nil
	}
	loopedDevices.Lock()
	defer loopedDevices.Unlock()
	return loopedDevices.byModel[m]
}

func setLoopedDevice(m *ResidentExperts, ld *residentLoopedDevice) {
	loopedDevices.Lock()
	defer loopedDevices.Unlock()
	if ld == nil {
		delete(loopedDevices.byModel, m)
		return
	}
	loopedDevices.byModel[m] = ld
}

const (
	loopedMaxPositions     = 4096
	loopedSnapshotVersion  = 1
	loopedSnapshotMaxBytes = 64 << 20
)

const loopedSnapshotMagic = "ELM1"

func loopedQ4ProjBytes(rows, cols int) int {
	if rows <= 0 || cols <= 0 {
		return 0
	}
	return rows*(cols/2) + 4*rows*(cols/backend.RoutedQ4GroupSize)
}

func validateLoopedQ4Projection(p backend.Q4Projection) error {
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

func loopedKVMaxLen(sliding bool, slidingWindow, relExtent, maxPositions int) int {
	if maxPositions <= 0 {
		maxPositions = loopedMaxPositions
	}
	if !sliding {
		return min(maxPositions, loopedMaxPositions)
	}
	if slidingWindow > 0 {
		return slidingWindow
	}
	if relExtent > 0 {
		return relExtent
	}
	return min(maxPositions, loopedMaxPositions)
}

// All layers reuse one [heads, ring] score array. Bound it to 4 MiB, and
// keep the shared weights within the regular per-block memory limit.
func loopedParallelScoreWords(heads, ring int) int {
	const maxWords = 1 << 20
	if heads <= 0 || ring <= 0 || ring > loopedMaxPositions || heads > maxWords/ring {
		return 0
	}
	return heads * ring
}

func loopedTotalLogicalLayers(numLayers, loopStart, loopEnd, passes int) int {
	core := loopEnd - loopStart
	if passes <= 1 || core <= 0 {
		return numLayers
	}
	return numLayers + (passes-1)*core
}

func loopedLogicalSlot(layer, pass, loopStart, loopEnd, passes int) int {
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

func loopedPhysicalLayer(slot, loopStart, loopEnd, passes, numLayers int) int {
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

func loopedIsBoundary(layer, blockSize, numLayers int) bool {
	if blockSize <= 0 || layer < 0 {
		return false
	}
	if numLayers > 0 && layer >= numLayers {
		return false
	}
	return layer%blockSize == 0
}

func loopedPositionLogScale(pos, floor int, alpha float32) float32 {
	if floor <= 0 {
		return 1
	}
	ratio := float64(pos+1) / float64(floor)
	if ratio < 1 {
		ratio = 1
	}
	return float32(1 + float64(alpha)*math.Log(ratio))
}

func loopedConvFloats(kvDim, histS, hidden, histC int) int {
	if histS < 0 {
		histS = 0
	}
	if histC < 0 {
		histC = 0
	}
	return 2*kvDim*histS + 2*hidden*histC
}

func loopedHostArgmax(logits []float32) int32 {
	best := int32(0)
	for i := range logits {
		if logits[i] > logits[best] {
			best = int32(i)
		}
	}
	return best
}

func (ld *residentLoopedDevice) downloadF32(dstLen int, ptr uint64) ([]float32, error) {
	if dstLen <= 0 {
		return nil, nil
	}
	out := make([]float32, dstLen)
	if ptr == 0 {
		return out, nil
	}
	return out, routedCUDAError("download looped floats", ld.model.r.d.download(unsafe.Pointer(&out[0]), ptr, uintptr(dstLen*4)))
}

// dequantKVQ4 unpacks Q4 KV codes packed two elements per byte (low nibble
// first) with one scale per (entry, head), mirroring pack_head_q4/kv_read:
// value = (nibble-8) * scales[entry*kvHeads+head].
func dequantKVQ4(codes []byte, scales []float32, count, kvHeads, headDim int) []float32 {
	if count <= 0 || kvHeads <= 0 || headDim <= 0 {
		return nil
	}
	kvDim := kvHeads * headDim
	out := make([]float32, count*kvDim)
	for entry := 0; entry < count; entry++ {
		for elem := 0; elem < kvDim; elem++ {
			byteIdx := entry*(kvDim/2) + elem/2
			if byteIdx < 0 || byteIdx >= len(codes) {
				continue
			}
			b := codes[byteIdx]
			nib := int(b & 15)
			if elem&1 != 0 {
				nib = int(b >> 4)
			}
			var scale float32
			if sIdx := entry*kvHeads + elem/headDim; sIdx >= 0 && sIdx < len(scales) {
				scale = scales[sIdx]
			}
			out[entry*kvDim+elem] = float32(nib-8) * scale
		}
	}
	return out
}

// Holds one uploaded projection on device.
type loopedProjDev struct {
	ptr        uint64
	rows, cols int
	isQ4       bool
	valid      bool
}

// Holds gated controller projections on device.
type loopedGateDev struct {
	down, forget, gain loopedProjDev
	rank               int
}

// Holds device weights for one physical layer.
type loopedLayerDev struct {
	heads, kvHeads, headDim      int
	dRel, relExtent              int
	sconvKernel, convKernel      int
	slidingWindow                int
	sliding                      bool
	qkClip, relClip              float32
	logFloor                     int
	logFloorAlpha                float32
	wq, wk, wv, wr, gateAttn, wo loopedProjDev
	router, sink                 loopedProjDev
	kWeightProj, vWeightProj     loopedProjDev
	attnNorm, qNorm, kNorm       uint64
	vNorm                        uint64
	ksconv, vsconv               uint64
	kStaticW, vStaticW           uint64
	qL2Scale, relL2Scale         uint64
	relProj                      uint64
	attnSconv, mlpSconv          uint64
	mlpNorm, mlpQuery            uint64
	routerBiasHost               []float32
	routerBiasEff                uint64
	attnQueries                  uint64
	attnQueryCount               int
	ctrl                         [4]loopedGateDev
}

// Holds recurrent state for one logical slot.
type loopedSlotDev struct {
	kConv, vConv              uint64
	postAttnConv, postMLPConv uint64
	kCache, vCache            uint64
	kScales, vScales          uint64
	posCache                  uint64
	visitDev                  uint64
	maxLen, kvDim             int
	kvHeads, headDim          int
	histS, histC              int
	visit                     int
	ringPos                   []int32
	cacheWords                int
	scaleWords                int
}

// Holds looped device workspace and handles.
type residentLoopedDevice struct {
	model  *ResidentExperts
	module uintptr

	kRMS, kBlockAttnRes, kQ4Matvec, kF32Matvec uintptr
	kLoRA, kMsgGate, kConcatRMS, kL2Clip       uintptr
	kStaticSconv, kDynSconv, kVRMSNorm         uintptr
	kKVStoreF32, kKVStoreQ4, kAttnForward      uintptr
	kBiasedTopK, kVecAdd, kVecScaleAdd         uintptr
	kSoftcapVec, kArgmax                       uintptr

	kLoRAA, kLoRAB, kArgmaxS1, kArgmaxS2, kMemset32 uintptr

	// Optional graph-safe device-counter kernels. All five must load for
	// hasDevCounters to be true; older PTX without them leaves zeros and
	// the host-counter path below remains in use.
	kL2ClipDev, kKVStoreF32Dev, kKVStoreQ4Dev uintptr
	kIncSlotVisit, kAttnDev                   uintptr
	kAttnScoresDev, kAttnValuesDev            uintptr
	attnScores                                uint64
	attnScoreWords                            int
	// Optional batched dense projections for prefill; older PTX without
	// them leaves these handles zero and the per-token kernels stay in use.
	kQ4MMatvec, kF32MMatvec          uintptr
	hasDevCounters                   bool
	capturing                        bool
	inTrace                          bool
	captureFailed                    bool
	countersDirty                    bool
	posDev                           uint64
	topkPartial, topkOut, topkChoice uint64
	graphs                           map[loopedGraphKey]uintptr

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

	layers       []loopedLayerDev
	layerLoaded  []bool
	layersLoaded int
	slots        []loopedSlotDev

	embedNorm, finalNorm uint64
	outputQuery          uint64
	hasOutputQuery       bool
	msgQueries           uint64
	msgBatches           []loopedMessageBatch
	hasMsg               []bool

	blocks     uint64
	blockCount int
	preLoopH   uint64
	embedBuf   uint64
	// Reusable staging for flattened prefill embed rows.
	// prefillCap counts token rows (each ld.hidden floats wide).
	prefillEmbeds uint64
	prefillCap    int
	verify        loopedDraftWorkspace
	checkpoint    kudaCheckpointWorkspace
	hCur, hNext   uint64
	argmaxOut     uint64
	msgsAll       uint64

	loraTmp, argmaxPartVals, argmaxPartIdxs uint64

	rawBuf, tmpBuf        uint64
	qIn, kIn, vIn         uint64
	qBuf, gateBuf, relBuf uint64
	attnOut, sinksBuf     uint64
	kProj, vProj          uint64
	kBuf, vBuf            uint64
	attnProj, postAttn    uint64
	postMLP               uint64
	hMLP, mlpNormed       uint64
	finalBuf, normBuf     uint64
	routerBuf, combined   uint64
	gateInput, dynBuf     uint64
	dynV                  uint64
	zeroBuf               uint64
	scratchReady          bool

	maxQDim, maxKVDim   int
	maxHeads, maxRelDim int
	maxDyn, maxGateCols int

	active  *loopedLoRAHandleImpl
	handles []*loopedLoRAHandleImpl
	kvBytes uint64
	pos     int
}

func (ld *residentLoopedDevice) allocBytes(n int) (uint64, error) {
	if n <= 0 {
		return 0, nil
	}
	var p uint64
	if err := ld.model.r.allocate(&p, n, true); err != nil {
		return 0, err
	}
	return p, nil
}

func (ld *residentLoopedDevice) allocFloats(n int) (uint64, error) {
	return ld.allocBytes(4 * n)
}

func (ld *residentLoopedDevice) uploadBytes(dst uint64, src []byte) error {
	if len(src) == 0 {
		return nil
	}
	return routedCUDAError("upload looped bytes", ld.model.r.d.upload(dst, unsafe.Pointer(&src[0]), uintptr(len(src))))
}

func (ld *residentLoopedDevice) uploadF32(dst uint64, src []float32) error {
	if len(src) == 0 {
		return nil
	}
	return routedCUDAError("upload looped floats", ld.model.r.d.upload(dst, unsafe.Pointer(&src[0]), uintptr(len(src)*4)))
}

func (ld *residentLoopedDevice) uploadF32Slice(src []float32) (uint64, error) {
	if len(src) == 0 {
		return 0, nil
	}
	p, err := ld.allocFloats(len(src))
	if err != nil {
		return 0, err
	}
	if err := ld.uploadF32(p, src); err != nil {
		return 0, err
	}
	return p, nil
}

func (ld *residentLoopedDevice) uploadVec(what string, vals []float32, want int) (uint64, error) {
	if len(vals) == 0 {
		return 0, nil
	}
	if want > 0 && len(vals) != want {
		return 0, fmt.Errorf("looped %s has %d values, want %d", what, len(vals), want)
	}
	return ld.uploadF32Slice(vals)
}

func (ld *residentLoopedDevice) loadProj(q4 backend.Q4Projection, f32 []float32, rows, cols int, what string) (loopedProjDev, error) {
	out := loopedProjDev{rows: rows, cols: cols}
	if len(f32) > 0 {
		if rows <= 0 || cols <= 0 || len(f32) != rows*cols {
			return out, fmt.Errorf("looped %s F32 has %d values, want %dx%d", what, len(f32), rows, cols)
		}
		p, err := ld.allocFloats(len(f32))
		if err != nil {
			return out, err
		}
		if err := ld.uploadF32(p, f32); err != nil {
			return out, err
		}
		out.ptr, out.valid = p, true
		return out, nil
	}
	if len(q4.Codes) > 0 {
		if rows > 0 && q4.Rows != rows {
			return out, fmt.Errorf("looped %s Q4 rows %d, want %d", what, q4.Rows, rows)
		}
		if cols > 0 && q4.Cols != cols {
			return out, fmt.Errorf("looped %s Q4 cols %d, want %d", what, q4.Cols, cols)
		}
		if err := validateLoopedQ4Projection(q4); err != nil {
			return out, fmt.Errorf("looped %s: %w", what, err)
		}
		out.rows, out.cols = q4.Rows, q4.Cols
		p, err := ld.allocBytes(loopedQ4ProjBytes(q4.Rows, q4.Cols))
		if err != nil {
			return out, err
		}
		if err := ld.uploadBytes(p, q4.Codes); err != nil {
			return out, err
		}
		if err := ld.uploadF32(p+uint64(len(q4.Codes)), q4.Scales); err != nil {
			return out, err
		}
		out.ptr, out.isQ4, out.valid = p, true, true
		return out, nil
	}
	return out, nil
}

func (ld *residentLoopedDevice) loadGate(c backend.LoopedGateControllerWeights, what string) (loopedGateDev, error) {
	var g loopedGateDev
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

func (ld *residentLoopedDevice) rollbackAllocs(start int) {
	r := ld.model.r
	for _, p := range r.allocations[start:] {
		_ = r.d.free(p)
	}
	r.allocations = r.allocations[:start]
}

// Initializes looped device state.
func (m *ResidentExperts) InitLoopedDevice(cfg backend.LoopedModelDeviceConfig) error {
	if m == nil || m.r == nil {
		return fmt.Errorf("resident CUDA experts are unavailable")
	}
	r := m.r
	r.mu.Lock()
	unlocked := false
	defer func() {
		if !unlocked {
			r.mu.Unlock()
		}
	}()
	if r.lib == 0 {
		return fmt.Errorf("resident CUDA workspace is closed")
	}
	if m.loopedDevice() != nil {
		return fmt.Errorf("looped CUDA device is already initialized")
	}
	hidden := cfg.Hidden
	if hidden <= 0 || hidden != r.hidden {
		return fmt.Errorf("looped hidden %d does not match resident hidden %d", hidden, r.hidden)
	}
	numLayers := cfg.NumLayers
	if numLayers <= 0 {
		return fmt.Errorf("looped num layers %d is invalid", numLayers)
	}
	if len(m.banks) > 0 && numLayers != len(m.banks) {
		return fmt.Errorf("looped layers %d do not match resident banks %d", numLayers, len(m.banks))
	}
	if cfg.TopK != r.topK {
		return fmt.Errorf("looped top-k %d does not match resident top-k %d", cfg.TopK, r.topK)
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
	totalLogical := loopedTotalLogicalLayers(numLayers, loopStart, loopEnd, passes)
	ld := &residentLoopedDevice{
		model: m, cfg: cfg, hidden: hidden, numLayers: numLayers,
		loopStart: loopStart, loopEnd: loopEnd, passes: passes,
		gateRank: cfg.GateRank, blockSize: blockSize,
		numExperts: numExperts, topK: cfg.TopK, vocabRows: cfg.VocabRows,
		totalLogical: totalLogical, eps: cfg.RMSNormEps,
		routeScale: routeScale, finalSoftcap: cfg.FinalSoftcap,
		isSoftmax: isSoftmax, kvFormat: kvFormat,
		layers: make([]loopedLayerDev, numLayers), layerLoaded: make([]bool, numLayers),
		slots: make([]loopedSlotDev, totalLogical),
	}
	core := loopEnd - loopStart
	if core > 0 {
		ld.hasMsg = make([]bool, core)
	}
	allocStart := len(r.allocations)
	err := r.withContext(func() (err error) {
		var mod uintptr
		if code := loadPTXGZ(r.d.load, &mod, loopedSM80PTX); code != 0 {
			if e2 := routedCUDAError("load looped module", loadPTXGZ(r.d.load, &mod, loopedPTX)); e2 != nil {
				return errors.Join(routedCUDAError("load looped sm80 module", code), e2)
			}
		}
		ld.module = mod
		if err := r.loadKudaLooped(); err != nil {
			return err
		}
		for _, k := range []struct {
			name string
			fn   *uintptr
		}{
			{"eos_looped_rmsnorm", &ld.kRMS}, {"eos_looped_block_attnres", &ld.kBlockAttnRes},
			{"eos_looped_q4_matvec_add", &ld.kQ4Matvec}, {"eos_looped_f32_matvec_add", &ld.kF32Matvec},
			{"eos_looped_lora_apply", &ld.kLoRA}, {"eos_looped_msg_gate", &ld.kMsgGate},
			{"eos_looped_concat_rms", &ld.kConcatRMS}, {"eos_looped_l2clip_scale", &ld.kL2Clip},
			{"eos_looped_static_sconv", &ld.kStaticSconv}, {"eos_looped_dyn_sconv", &ld.kDynSconv},
			{"eos_looped_v_rmsnorm", &ld.kVRMSNorm}, {"eos_looped_kv_store_fp32", &ld.kKVStoreF32},
			{"eos_looped_kv_store_q4", &ld.kKVStoreQ4}, {"eos_looped_attn_forward", &ld.kAttnForward},
			{"eos_looped_biased_topk", &ld.kBiasedTopK}, {"eos_looped_vec_add", &ld.kVecAdd},
			{"eos_looped_vec_scale_add", &ld.kVecScaleAdd}, {"eos_looped_softcap_vec", &ld.kSoftcapVec},
			{"eos_looped_argmax", &ld.kArgmax},
		} {
			if err = routedCUDAError(k.name, r.d.function(k.fn, mod, k.name)); err != nil {
				return err
			}
		}
		_ = r.d.function(&ld.kLoRAA, mod, "eos_looped_lora_a")
		_ = r.d.function(&ld.kLoRAB, mod, "eos_looped_lora_b")
		_ = r.d.function(&ld.kArgmaxS1, mod, "eos_looped_argmax_stage1")
		_ = r.d.function(&ld.kArgmaxS2, mod, "eos_looped_argmax_stage2")
		_ = r.d.function(&ld.kMemset32, mod, "eos_looped_memset32")
		// Optional graph-safe kernels; older PTX lacks them and simply
		// leaves the handles zero, disabling device counters.
		_ = r.d.function(&ld.kL2ClipDev, mod, "eos_looped_l2clip_scale_dev")
		_ = r.d.function(&ld.kKVStoreF32Dev, mod, "eos_looped_kv_store_fp32_dev")
		_ = r.d.function(&ld.kKVStoreQ4Dev, mod, "eos_looped_kv_store_q4_dev")
		_ = r.d.function(&ld.kIncSlotVisit, mod, "eos_looped_inc_slot_visit")
		_ = r.d.function(&ld.kAttnDev, mod, "eos_looped_attn_forward_dev")
		_ = r.d.function(&ld.kAttnScoresDev, mod, "eos_looped_attn_scores_dev")
		_ = r.d.function(&ld.kAttnValuesDev, mod, "eos_looped_attn_values_dev")
		// Optional batched dense projection kernels; older PTX lacks them.
		_ = r.d.function(&ld.kQ4MMatvec, mod, "eos_looped_q4_mmatvec_add")
		_ = r.d.function(&ld.kF32MMatvec, mod, "eos_looped_f32_mmatvec_add")
		ld.hasDevCounters = ld.kL2ClipDev != 0 && ld.kKVStoreF32Dev != 0 && ld.kKVStoreQ4Dev != 0 && ld.kIncSlotVisit != 0 && ld.kAttnDev != 0
		ld.graphs = make(map[loopedGraphKey]uintptr)
		if ld.embedNorm, err = ld.uploadVec("embed norm", cfg.EmbedNorm, hidden); err != nil {
			return err
		}
		if ld.finalNorm, err = ld.uploadVec("final norm", cfg.FinalNorm, hidden); err != nil {
			return err
		}
		if len(cfg.OutputQuery) > 0 {
			if ld.outputQuery, err = ld.uploadVec("output query", cfg.OutputQuery, hidden); err != nil {
				return err
			}
			ld.hasOutputQuery = true
		}
		if len(cfg.MsgQueries) > 0 {
			if core <= 0 {
				return fmt.Errorf("looped message queries present without a loop core")
			}
			if len(cfg.MsgQueries) > core {
				return fmt.Errorf("looped message queries %d exceed loop core %d", len(cfg.MsgQueries), core)
			}
			if ld.msgQueries, err = ld.allocFloats(core * 4 * hidden); err != nil {
				return err
			}
			if err = ld.zeroWords(ld.msgQueries, core*4*hidden); err != nil {
				return err
			}
			for idx, queries := range cfg.MsgQueries {
				if len(queries) > 4 {
					return fmt.Errorf("looped message queries for layer %d exceed four", idx)
				}
				ld.hasMsg[idx] = len(queries) > 0
				for qi, q := range queries {
					if len(q) != hidden {
						return fmt.Errorf("looped message query %d/%d has %d values, want %d", idx, qi, len(q), hidden)
					}
					p := ld.msgQueries + uint64((idx*4+qi)*hidden*4)
					if err = ld.uploadF32(p, q); err != nil {
						return err
					}
				}
			}
			ld.msgBatches = loopedMessageBatches(cfg.MsgQueries)
		}
		if ld.blocks, err = ld.allocFloats((totalLogical + 4) * hidden); err != nil {
			return err
		}
		if ld.preLoopH, err = ld.allocFloats(hidden); err != nil {
			return err
		}
		if ld.embedBuf, err = ld.allocFloats(hidden); err != nil {
			return err
		}
		if ld.hCur, err = ld.allocFloats(hidden); err != nil {
			return err
		}
		if ld.hNext, err = ld.allocFloats(hidden); err != nil {
			return err
		}
		if ld.argmaxOut, err = ld.allocBytes(4); err != nil {
			return err
		}
		if ld.posDev, err = ld.allocBytes(4); err != nil {
			return err
		}
		if err = ld.zeroWords(ld.posDev, 1); err != nil {
			return err
		}
		for i := range ld.slots {
			if ld.slots[i].visitDev, err = ld.allocBytes(4); err != nil {
				return err
			}
			if err = ld.zeroWords(ld.slots[i].visitDev, 1); err != nil {
				return err
			}
		}
		if m.vocabTopKPartial != 0 {
			if ld.topkPartial, err = ld.allocBytes(4 * residentVocabTopKBlocks * residentVocabTopKWords); err != nil {
				return err
			}
			if ld.topkOut, err = ld.allocBytes(4 * residentVocabTopKWords); err != nil {
				return err
			}
			// The top-k final kernel writes two int32 choices per token.
			if ld.topkChoice, err = ld.allocBytes(8); err != nil {
				return err
			}
		}
		if passes > 1 && len(ld.msgBatches) > 0 {
			if ld.msgsAll, err = ld.allocFloats(core * 4 * hidden); err != nil {
				return err
			}
			// Only present rows are written by attention. Missing rows stay
			// zero for every token, including graph replays and traced runs.
			if err = ld.zeroWords(ld.msgsAll, core*4*hidden); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		_ = r.withContext(func() error {
			ld.rollbackAllocs(allocStart)
			if ld.module != 0 {
				_ = r.d.unload(ld.module)
				ld.module = 0
			}
			return nil
		})
		return err
	}
	setLoopedDevice(m, ld)
	// EnableRoutedDecodeGraph locks r.mu itself, so it must run after
	// releasing the lock held for the rest of initialization. Failure
	// only disables graph replay; direct execution remains available.
	wantGraph := ld.hasDevCounters && os.Getenv("EOS_LOOPED_NO_GRAPH") != "1"
	r.mu.Unlock()
	unlocked = true
	if wantGraph {
		_ = m.EnableRoutedDecodeGraph()
	}
	return nil
}

func (ld *residentLoopedDevice) zeroWords(ptr uint64, words int) error {
	if words <= 0 || ptr == 0 {
		return nil
	}
	if ld.kMemset32 != 0 {
		val := uint32(0)
		n := int32(words)
		return ld.model.r.gpuLaunch(ld.kMemset32, (words+255)/256, 1, 256, unsafe.Pointer(&ptr), unsafe.Pointer(&val), unsafe.Pointer(&n))
	}
	return routedCUDAError("memset looped buffer", ld.model.r.d.memset32(ptr, 0, uintptr(words)))
}

func (ld *residentLoopedDevice) fillWords(ptr uint64, value uint32, words int) error {
	if words <= 0 || ptr == 0 {
		return nil
	}
	if ld.kMemset32 != 0 {
		val := value
		n := int32(words)
		return ld.model.r.gpuLaunch(ld.kMemset32, (words+255)/256, 1, 256, unsafe.Pointer(&ptr), unsafe.Pointer(&val), unsafe.Pointer(&n))
	}
	return routedCUDAError("fill looped buffer", ld.model.r.d.memset32(ptr, value, uintptr(words)))
}

func (ld *residentLoopedDevice) copyBytes(dst, src uint64, n int) error {
	if n <= 0 {
		return nil
	}
	return routedCUDAError("copy looped buffer", ld.model.r.d.copyAsync(dst, src, uintptr(n), ld.model.r.launchStream))
}

func (ld *residentLoopedDevice) copyFloats(dst, src uint64, n int) error {
	return ld.copyBytes(dst, src, 4*n)
}

func (ld *residentLoopedDevice) slotKVBytes(s *loopedSlotDev) uint64 {
	var n uint64
	if ld.kvFormat == 1 {
		n += 2 * uint64((s.maxLen*s.kvDim/2+3)&^3)
		n += 2 * uint64(s.maxLen*s.kvHeads*4)
	} else {
		n += 2 * uint64(s.maxLen*s.kvDim*4)
	}
	n += uint64(s.maxLen * 4)
	return n
}

func (ld *residentLoopedDevice) zeroSlotKV(s *loopedSlotDev) error {
	if ld.kvFormat == 1 {
		if err := ld.zeroWords(s.kCache, s.cacheWords); err != nil {
			return err
		}
		if err := ld.zeroWords(s.vCache, s.cacheWords); err != nil {
			return err
		}
		if err := ld.zeroWords(s.kScales, s.scaleWords); err != nil {
			return err
		}
		if err := ld.zeroWords(s.vScales, s.scaleWords); err != nil {
			return err
		}
	} else {
		w := s.maxLen * s.kvDim
		if err := ld.zeroWords(s.kCache, w); err != nil {
			return err
		}
		if err := ld.zeroWords(s.vCache, w); err != nil {
			return err
		}
	}
	return ld.fillWords(s.posCache, 0xffffffff, s.maxLen)
}

// Snapshot, checkpoint and reset must agree on the order and extent of
// each recurrent buffer, including layers without convolution history.
type loopedConvBuffer struct {
	ptr    uint64
	floats int
}

func (ld *residentLoopedDevice) convBuffers(s *loopedSlotDev) [4]loopedConvBuffer {
	return [4]loopedConvBuffer{
		{s.kConv, s.kvDim * s.histS}, {s.vConv, s.kvDim * s.histS},
		{s.postAttnConv, ld.hidden * s.histC}, {s.postMLPConv, ld.hidden * s.histC},
	}
}

func (ld *residentLoopedDevice) zeroSlotConv(s *loopedSlotDev) error {
	for _, part := range ld.convBuffers(s) {
		if err := ld.zeroWords(part.ptr, part.floats); err != nil {
			return err
		}
	}
	return nil
}

// Loads one dense looped layer.
func (m *ResidentExperts) LoadLoopedDenseLayer(w backend.LoopedLayerDenseWeightsQ4) error {
	if m == nil || m.r == nil || m.loopedDevice() == nil {
		return fmt.Errorf("looped CUDA device is not initialized")
	}
	r := m.r
	ld := m.loopedDevice()
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 {
		return fmt.Errorf("resident CUDA workspace is closed")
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
	allocStart := len(r.allocations)
	err := r.withContext(func() (err error) {
		var layer loopedLayerDev
		layer.heads, layer.kvHeads, layer.headDim = w.Heads, w.KVHeads, w.HeadDim
		layer.dRel, layer.relExtent = w.DRel, w.RelExtent
		layer.sconvKernel, layer.convKernel = w.SConvKernel, w.ConvKernel
		layer.slidingWindow, layer.sliding = w.SlidingWindow, w.Sliding
		layer.qkClip, layer.relClip = w.QKClip, w.RelClip
		layer.logFloor, layer.logFloorAlpha = w.LogFloor, w.LogFloorAlpha
		if layer.wq, err = ld.loadProj(w.WQ, nil, qDim, hidden, "wq"); err != nil {
			return err
		}
		if layer.wk, err = ld.loadProj(w.WK, nil, kvDim, hidden, "wk"); err != nil {
			return err
		}
		if layer.wv, err = ld.loadProj(w.WV, nil, kvDim, hidden, "wv"); err != nil {
			return err
		}
		relRows := w.Heads * w.DRel
		if relRows > 0 {
			if layer.wr, err = ld.loadProj(w.WR, w.WRF32, relRows, hidden, "wr"); err != nil {
				return err
			}
		}
		if layer.gateAttn, err = ld.loadProj(w.GateAttn, nil, qDim, hidden, "gate_attn"); err != nil {
			return err
		}
		if layer.wo, err = ld.loadProj(w.WO, nil, hidden, qDim, "wo"); err != nil {
			return err
		}
		if layer.router, err = ld.loadProj(backend.Q4Projection{}, w.RouterF32, ld.numExperts, hidden, "router"); err != nil {
			return err
		}
		if layer.sink, err = ld.loadProj(backend.Q4Projection{}, w.SinkProjF32, w.Heads, hidden, "sink"); err != nil {
			return err
		}
		if layer.kWeightProj, err = ld.loadProj(backend.Q4Projection{}, w.KWeightProjF32, w.KVHeads*w.SConvKernel, hidden, "k_weight_proj"); err != nil {
			return err
		}
		if layer.vWeightProj, err = ld.loadProj(backend.Q4Projection{}, w.VWeightProjF32, w.KVHeads*w.SConvKernel, hidden, "v_weight_proj"); err != nil {
			return err
		}
		if layer.attnNorm, err = ld.uploadVec("attn norm", w.AttnNorm, hidden); err != nil {
			return err
		}
		if layer.qNorm, err = ld.uploadVec("q input norm", w.QInputNorm, hidden); err != nil {
			return err
		}
		if layer.kNorm, err = ld.uploadVec("k input norm", w.KInputNorm, hidden); err != nil {
			return err
		}
		if layer.vNorm, err = ld.uploadVec("v input norm", w.VInputNorm, hidden); err != nil {
			return err
		}
		if layer.ksconv, err = ld.uploadVec("k sconv", w.KSConv, kvDim*w.SConvKernel); err != nil {
			return err
		}
		if layer.vsconv, err = ld.uploadVec("v sconv", w.VSConv, kvDim*w.SConvKernel); err != nil {
			return err
		}
		if layer.kStaticW, err = ld.uploadVec("k static w", w.KStaticW, w.SConvKernel*kvDim); err != nil {
			return err
		}
		if layer.vStaticW, err = ld.uploadVec("v static w", w.VStaticW, w.SConvKernel*kvDim); err != nil {
			return err
		}
		if layer.qL2Scale, err = ld.uploadVec("q l2 scale", w.QL2Scale, qDim); err != nil {
			return err
		}
		if layer.relL2Scale, err = ld.uploadVec("rel l2 scale", w.RelL2Scale, relRows); err != nil {
			return err
		}
		if layer.relProj, err = ld.uploadVec("rel proj", w.RelProj, w.DRel*w.RelExtent); err != nil {
			return err
		}
		if layer.attnSconv, err = ld.uploadVec("attn sconv", w.AttnSConv, hidden*w.ConvKernel); err != nil {
			return err
		}
		if layer.mlpNorm, err = ld.uploadVec("mlp norm", w.MLPNorm, hidden); err != nil {
			return err
		}
		if layer.mlpSconv, err = ld.uploadVec("mlp sconv", w.MLPSConv, hidden*w.ConvKernel); err != nil {
			return err
		}
		if layer.mlpQuery, err = ld.uploadVec("mlp query", w.MLPQuery, hidden); err != nil {
			return err
		}
		if len(w.RouterBias) > 0 {
			if len(w.RouterBias) != ld.numExperts {
				return fmt.Errorf("looped router bias has %d values, want %d", len(w.RouterBias), ld.numExperts)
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
			if layer.routerBiasEff, err = ld.uploadF32Slice(effBias); err != nil {
				return err
			}
		}
		if len(w.AttnQueries) > 0 {
			layer.attnQueryCount = len(w.AttnQueries)
			if layer.attnQueries, err = ld.allocFloats(len(w.AttnQueries) * hidden); err != nil {
				return err
			}
			for qi, q := range w.AttnQueries {
				if len(q) != hidden {
					return fmt.Errorf("looped attn query %d has %d values, want %d", qi, len(q), hidden)
				}
				if err = ld.uploadF32(layer.attnQueries+uint64(qi*hidden*4), q); err != nil {
					return err
				}
			}
		}
		ctrls := [4]backend.LoopedGateControllerWeights{w.CtrlAttn, w.CtrlK, w.CtrlV, w.CtrlMLP}
		names := [4]string{"ctrl_attn", "ctrl_k", "ctrl_v", "ctrl_mlp"}
		for i := range ctrls {
			if layer.ctrl[i], err = ld.loadGate(ctrls[i], names[i]); err != nil {
				return err
			}
		}
		// Allocate recurrent state for every logical slot of this layer.
		histS := w.SConvKernel - 1
		if histS < 0 {
			histS = 0
		}
		histC := w.ConvKernel - 1
		if histC < 0 {
			histC = 0
		}
		maxLen := ld.cfg.KVCapacity(loopedKVMaxLen(w.Sliding, w.SlidingWindow, w.RelExtent, loopedMaxPositions))
		var slotList []int
		for s := 0; s < ld.totalLogical; s++ {
			if loopedPhysicalLayer(s, ld.loopStart, ld.loopEnd, ld.passes, ld.numLayers) == w.Layer {
				slotList = append(slotList, s)
			}
		}
		probe := loopedSlotDev{maxLen: maxLen, kvDim: kvDim, kvHeads: w.KVHeads, headDim: w.HeadDim}
		kvNeed := ld.slotKVBytes(&probe) * uint64(len(slotList))
		var freeBytes, totalBytes uintptr
		if err = routedCUDAError("query looped KV memory", r.d.memInfo(&freeBytes, &totalBytes)); err != nil {
			return err
		}
		const reserve = uint64(512) << 20
		if kvNeed > 0 && uint64(freeBytes) < kvNeed+reserve {
			return fmt.Errorf("looped KV needs %d bytes but only %d are free; use kvFormat q4 or a smaller context", kvNeed, freeBytes)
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
				return err
			}
			if slot.vConv, err = ld.allocFloats(kvDim * histS); err != nil {
				return err
			}
			if slot.postAttnConv, err = ld.allocFloats(hidden * histC); err != nil {
				return err
			}
			if slot.postMLPConv, err = ld.allocFloats(hidden * histC); err != nil {
				return err
			}
			if ld.kvFormat == 1 {
				packed := (maxLen*kvDim/2 + 3) &^ 3
				slot.cacheWords = packed / 4
				slot.scaleWords = maxLen * w.KVHeads
				if slot.kCache, err = ld.allocBytes(packed); err != nil {
					return err
				}
				if slot.vCache, err = ld.allocBytes(packed); err != nil {
					return err
				}
				if slot.kScales, err = ld.allocFloats(slot.scaleWords); err != nil {
					return err
				}
				if slot.vScales, err = ld.allocFloats(slot.scaleWords); err != nil {
					return err
				}
			} else {
				if slot.kCache, err = ld.allocFloats(maxLen * kvDim); err != nil {
					return err
				}
				if slot.vCache, err = ld.allocFloats(maxLen * kvDim); err != nil {
					return err
				}
			}
			if slot.posCache, err = ld.allocFloats(maxLen); err != nil {
				return err
			}
			if err = ld.zeroSlotConv(slot); err != nil {
				return err
			}
			if err = ld.zeroSlotKV(slot); err != nil {
				return err
			}
		}
		ld.kvBytes += kvNeed
		r.stats.ResidentLoopedKVBytes = ld.kvBytes
		ld.layers[w.Layer] = layer
		ld.maxQDim = max(ld.maxQDim, qDim)
		ld.maxKVDim = max(ld.maxKVDim, kvDim)
		ld.maxHeads = max(ld.maxHeads, w.Heads)
		ld.attnScoreWords = max(ld.attnScoreWords, loopedParallelScoreWords(w.Heads, maxLen))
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
		return nil
	})
	if err != nil {
		_ = r.withContext(func() error {
			ld.rollbackAllocs(allocStart)
			return nil
		})
		for s := range ld.slots {
			if loopedPhysicalLayer(s, ld.loopStart, ld.loopEnd, ld.passes, ld.numLayers) == w.Layer {
				ld.slots[s] = loopedSlotDev{}
			}
		}
		ld.layers[w.Layer] = loopedLayerDev{}
		return err
	}
	ld.layerLoaded[w.Layer] = true
	ld.layersLoaded++
	return nil
}

type loopedLoRAKey struct {
	layer  int
	target backend.MoENeedleTarget
}

type loopedLoRAProjDev struct {
	layer    int
	target   backend.MoENeedleTarget
	inDim    int
	outDim   int
	rank     int
	scale    float32
	isBF16   bool
	aPtr     uint64
	bPtr     uint64
	biasPtr  uint64
	biasHost []float32
	hasBias  bool
}

// Holds one resident looped adapter.
type loopedLoRAHandleImpl struct {
	model    *ResidentExperts
	id       string
	digest   string
	bytes    int
	released bool
	allocs   []uint64
	projs    []loopedLoRAProjDev
	byKey    map[loopedLoRAKey]*loopedLoRAProjDev
}

// Returns the adapter identifier.
func (h *loopedLoRAHandleImpl) AdapterID() string { return h.id }

// Returns the adapter digest.
func (h *loopedLoRAHandleImpl) Digest() string { return h.digest }

// Returns resident adapter bytes.
func (h *loopedLoRAHandleImpl) DeviceBytes() int { return h.bytes }

func (h *loopedLoRAHandleImpl) freeAllocsLocked() error {
	if h == nil || len(h.allocs) == 0 {
		return nil
	}
	r := h.model.r
	allocs := h.allocs
	h.allocs = nil
	h.bytes = 0
	return r.withContext(func() error {
		var err error
		for _, p := range allocs {
			err = errors.Join(err, routedCUDAError("free looped LoRA", r.d.free(p)))
		}
		return err
	})
}

// Releases resident adapter allocations.
func (h *loopedLoRAHandleImpl) Release() error {
	if h == nil || h.model == nil || h.model.r == nil {
		return nil
	}
	r := h.model.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if h.released {
		return nil
	}
	h.released = true
	var err error
	if ld := h.model.loopedDevice(); ld != nil {
		// Captured kernels retain the adapter's device addresses. Evict all
		// modes and pass counts before freeing any of its allocations.
		var execs []uintptr
		for key, exec := range ld.graphs {
			if key.activeLoRA == h {
				delete(ld.graphs, key)
				execs = append(execs, exec)
			}
		}
		if len(execs) > 0 {
			err = r.withContext(func() error {
				var releaseErr error
				for _, exec := range execs {
					releaseErr = errors.Join(releaseErr, r.decodeGraphs.release(exec))
				}
				return releaseErr
			})
		}
		if ld.active == h {
			ld.active = nil
			err = errors.Join(err, ld.refreshRouterBiasLocked())
		}
		for i, other := range ld.handles {
			if other == h {
				ld.handles = append(ld.handles[:i], ld.handles[i+1:]...)
				break
			}
		}
	}
	return errors.Join(err, h.freeAllocsLocked())
}

func (ld *residentLoopedDevice) refreshRouterBiasLocked() error {
	r := ld.model.r
	if r.lib == 0 {
		return nil
	}
	return r.withContext(func() error {
		for li := range ld.layers {
			layer := &ld.layers[li]
			if layer.routerBiasEff == 0 || len(layer.routerBiasHost) == 0 {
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
			if err := ld.uploadF32(layer.routerBiasEff, eff); err != nil {
				return err
			}
		}
		return nil
	})
}

func (ld *residentLoopedDevice) findLoRA(layer int, target backend.MoENeedleTarget) *loopedLoRAProjDev {
	h := ld.active
	if h == nil || h.released {
		return nil
	}
	if p, ok := h.byKey[loopedLoRAKey{layer: layer, target: target}]; ok {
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

// Uploads a generalized needle adapter.
func (m *ResidentExperts) LoadLoopedLoRA(weights backend.MoELoRAWeights) (backend.MoELoRAHandle, error) {
	if m == nil || m.r == nil || m.loopedDevice() == nil {
		return nil, fmt.Errorf("looped CUDA device is not initialized")
	}
	r := m.r
	ld := m.loopedDevice()
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 {
		return nil, fmt.Errorf("resident CUDA workspace is closed")
	}
	h := &loopedLoRAHandleImpl{model: m, id: weights.AdapterID, digest: weights.Digest, byKey: map[loopedLoRAKey]*loopedLoRAProjDev{}}
	err := r.withContext(func() (err error) {
		alloc := func(n int) (uint64, error) {
			if n <= 0 {
				return 0, nil
			}
			var p uint64
			if e := routedCUDAError("allocate looped LoRA", r.d.alloc(&p, uintptr(n))); e != nil {
				return 0, e
			}
			h.allocs = append(h.allocs, p)
			h.bytes += n
			return p, nil
		}
		for _, src := range weights.Projections {
			if !backend.ValidMoENeedleTarget(src.Target) {
				return fmt.Errorf("unsupported looped LoRA target %q", src.Target)
			}
			key := loopedLoRAKey{layer: src.Layer, target: src.Target}
			if _, dup := h.byKey[key]; dup {
				return fmt.Errorf("duplicate looped LoRA projection %s at layer %d", src.Target, src.Layer)
			}
			p := loopedLoRAProjDev{layer: src.Layer, target: src.Target, inDim: src.InDim, outDim: src.OutDim, rank: src.Rank, scale: src.Scale}
			isBiasOnly := src.Target == backend.MoETargetRouterBias && len(src.BiasDelta) > 0
			if !isBiasOnly {
				if src.InDim <= 0 || src.OutDim <= 0 || src.Rank <= 0 || src.Rank > 4096 {
					return fmt.Errorf("looped LoRA %s has invalid dims rank=%d in=%d out=%d", src.Target, src.Rank, src.InDim, src.OutDim)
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
							return fmt.Errorf("looped LoRA %s BF16 payload has invalid size", src.Target)
						}
						if p.aPtr, err = alloc(len(src.ABF16) * 2); err != nil {
							return err
						}
						if err = ld.uploadBytes(p.aPtr, unsafe.Slice((*byte)(unsafe.Pointer(&src.ABF16[0])), len(src.ABF16)*2)); err != nil {
							return err
						}
						if p.bPtr, err = alloc(len(src.BBF16) * 2); err != nil {
							return err
						}
						if err = ld.uploadBytes(p.bPtr, unsafe.Slice((*byte)(unsafe.Pointer(&src.BBF16[0])), len(src.BBF16)*2)); err != nil {
							return err
						}
					} else {
						if len(src.AF32) != src.Rank*src.InDim || len(src.BF32) != src.OutDim*src.Rank {
							return fmt.Errorf("looped LoRA %s F32 payload has invalid size", src.Target)
						}
						if p.aPtr, err = alloc(len(src.AF32) * 4); err != nil {
							return err
						}
						if err = ld.uploadF32(p.aPtr, src.AF32); err != nil {
							return err
						}
						if p.bPtr, err = alloc(len(src.BF32) * 4); err != nil {
							return err
						}
						if err = ld.uploadF32(p.bPtr, src.BF32); err != nil {
							return err
						}
					}
				case "f32":
					if len(src.AF32) != src.Rank*src.InDim || len(src.BF32) != src.OutDim*src.Rank {
						return fmt.Errorf("looped LoRA %s F32 payload has invalid size", src.Target)
					}
					if p.aPtr, err = alloc(len(src.AF32) * 4); err != nil {
						return err
					}
					if err = ld.uploadF32(p.aPtr, src.AF32); err != nil {
						return err
					}
					if p.bPtr, err = alloc(len(src.BF32) * 4); err != nil {
						return err
					}
					if err = ld.uploadF32(p.bPtr, src.BF32); err != nil {
						return err
					}
				default:
					return fmt.Errorf("unsupported looped LoRA dtype %q for %s", src.DType, src.Target)
				}
			}
			if len(src.BiasDelta) > 0 {
				p.biasHost = append([]float32(nil), src.BiasDelta...)
				p.hasBias = true
				if p.biasPtr, err = alloc(len(src.BiasDelta) * 4); err != nil {
					return err
				}
				if err = ld.uploadF32(p.biasPtr, src.BiasDelta); err != nil {
					return err
				}
			}
			h.projs = append(h.projs, p)
			h.byKey[key] = &h.projs[len(h.projs)-1]
		}
		return nil
	})
	if err != nil {
		_ = h.freeAllocsLocked()
		return nil, err
	}
	ld.handles = append(ld.handles, h)
	return h, nil
}

// Activates a previously loaded adapter.
func (m *ResidentExperts) SetActiveLoopedLoRA(handle backend.MoELoRAHandle) error {
	if m == nil || m.r == nil || m.loopedDevice() == nil {
		return fmt.Errorf("looped CUDA device is not initialized")
	}
	r := m.r
	ld := m.loopedDevice()
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 {
		return fmt.Errorf("resident CUDA workspace is closed")
	}
	if handle == nil {
		ld.active = nil
		return ld.refreshRouterBiasLocked()
	}
	h, ok := handle.(*loopedLoRAHandleImpl)
	if !ok || h.model != m {
		return fmt.Errorf("looped LoRA handle belongs to another device")
	}
	if h.released {
		return fmt.Errorf("looped LoRA handle has been released")
	}
	ld.active = h
	return ld.refreshRouterBiasLocked()
}

// Closes looped device state cleanly.
func (m *ResidentExperts) closeLoopedDevice() error {
	// Existing Close frees r.allocations; this helper additionally frees any
	// LoRA blobs and unloads the module when wired into Close.
	if m == nil || m.r == nil {
		return nil
	}
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	ld := m.loopedDevice()
	setLoopedDevice(m, nil)
	if ld != nil {
		ld.active = nil
	}
	if r.lib == 0 {
		clearLoopedTrainDevice(m)
		return nil
	}
	err := r.withContext(func() error {
		var freeErr error
		if ld != nil {
			for _, h := range ld.handles {
				h.released = true
				for _, p := range h.allocs {
					freeErr = errors.Join(freeErr, routedCUDAError("free looped LoRA", r.d.free(p)))
				}
				h.allocs = nil
				h.bytes = 0
			}
			ld.handles = nil
			if ld.module != 0 {
				freeErr = errors.Join(freeErr, routedCUDAError("unload looped module", r.d.unload(ld.module)))
				ld.module = 0
			}
		}
		freeErr = errors.Join(freeErr, m.releaseLoopedTrainLocked())
		return freeErr
	})
	return err
}

func (ld *residentLoopedDevice) ensureScratchLocked() error {
	if ld.scratchReady {
		return nil
	}
	hidden := ld.hidden
	alloc := func(dst *uint64, n int) error {
		var err error
		*dst, err = ld.allocFloats(max(n, 1))
		return err
	}
	gateSize := max(2*hidden, ld.maxGateCols)
	// Without a group the two convolutions reuse a single set of weights.
	dynSize := ld.maxDyn
	if ld.model.r.kuda.f32Group != 0 {
		dynSize *= 2
	}
	for _, a := range []struct {
		dst *uint64
		n   int
	}{
		{&ld.rawBuf, 3 * hidden}, {&ld.tmpBuf, 3 * hidden},
		{&ld.qIn, hidden}, {&ld.kIn, hidden}, {&ld.vIn, hidden},
		{&ld.qBuf, ld.maxQDim}, {&ld.gateBuf, ld.maxQDim}, {&ld.relBuf, ld.maxRelDim},
		{&ld.attnOut, ld.maxQDim}, {&ld.sinksBuf, ld.maxHeads},
		{&ld.kProj, ld.maxKVDim}, {&ld.vProj, ld.maxKVDim},
		{&ld.kBuf, ld.maxKVDim}, {&ld.vBuf, ld.maxKVDim},
		{&ld.attnProj, hidden}, {&ld.postAttn, hidden},
		{&ld.postMLP, hidden}, {&ld.hMLP, hidden}, {&ld.mlpNormed, hidden},
		{&ld.finalBuf, hidden}, {&ld.normBuf, hidden}, {&ld.routerBuf, ld.numExperts},
		{&ld.combined, gateSize}, {&ld.gateInput, gateSize}, {&ld.dynBuf, dynSize},
		{&ld.zeroBuf, hidden},
	} {
		if err := alloc(a.dst, a.n); err != nil {
			return err
		}
	}
	if dynSize > ld.maxDyn {
		ld.dynV = ld.dynBuf + uint64(ld.maxDyn)*4
	}
	if err := ld.zeroWords(ld.zeroBuf, hidden); err != nil {
		return err
	}
	if ld.loraTmp == 0 {
		p, err := ld.allocBytes(256 * 4)
		if err != nil {
			return err
		}
		ld.loraTmp = p
	}
	if ld.argmaxPartVals == 0 {
		p, err := ld.allocBytes(128 * 4)
		if err != nil {
			return err
		}
		ld.argmaxPartVals = p
	}
	if ld.argmaxPartIdxs == 0 {
		p, err := ld.allocBytes(128 * 4)
		if err != nil {
			return err
		}
		ld.argmaxPartIdxs = p
	}
	// Select the path once before capture so graph replay always uses the
	// same workspace. A model that just fits can still use scalar attention.
	if ld.hasDevCounters && ld.kAttnScoresDev != 0 && ld.kAttnValuesDev != 0 && ld.attnScoreWords > 0 && os.Getenv("EOS_LOOPED_PARALLEL_ATTN") != "0" {
		p, err := ld.allocFloats(ld.attnScoreWords)
		if err == nil {
			ld.attnScores = p
		}
		if os.Getenv("EOS_LOOPED_GRAPH_DEBUG") == "1" {
			fmt.Fprintf(os.Stderr, "looped parallel attention enabled=%t scratch_bytes=%d err=%v\n", p != 0, ld.attnScoreWords*4, err)
		}
	}
	ld.scratchReady = true
	return nil
}

func (ld *residentLoopedDevice) launchRMS(x, w, dst uint64, n int) error {
	r := ld.model.r
	nn, eps := int32(n), ld.eps
	return r.gpuLaunch(ld.kRMS, 1, 1, 256, unsafe.Pointer(&x), unsafe.Pointer(&w), unsafe.Pointer(&dst), unsafe.Pointer(&nn), unsafe.Pointer(&eps))
}

func (ld *residentLoopedDevice) launchBlockAttnRes(states uint64, numStates int, queries, out uint64, numQueries int) error {
	r := ld.model.r
	ns, nq, hid, eps := int32(numStates), int32(numQueries), int32(ld.hidden), ld.eps
	shared := (2*numStates + 32) * 4
	return r.gpuLaunchShared(ld.kBlockAttnRes, numQueries, 1, 256, shared,
		unsafe.Pointer(&states), unsafe.Pointer(&ns), unsafe.Pointer(&queries), unsafe.Pointer(&out), unsafe.Pointer(&nq), unsafe.Pointer(&hid), unsafe.Pointer(&eps))
}

func (ld *residentLoopedDevice) launchQ4Matvec(weight, x, dst uint64, rows, cols, accum int) error {
	r := ld.model.r
	if r.kuda.standalone && r.kuda.q4 != 0 && accum == 0 {
		if args, ok := kudaQ4Args(weight, x, dst, rows, cols); ok {
			return r.kudaQ4Matvec(args)
		}
	}
	var bias uint64
	rr, cc, ac := int32(rows), int32(cols), int32(accum)
	return r.gpuLaunch(ld.kQ4Matvec, (rows+3)/4, 1, 128, unsafe.Pointer(&weight), unsafe.Pointer(&x), unsafe.Pointer(&dst), unsafe.Pointer(&bias), unsafe.Pointer(&rr), unsafe.Pointer(&cc), unsafe.Pointer(&ac))
}

func (ld *residentLoopedDevice) launchF32Matvec(weight, x, dst uint64, rows, cols, accum int) error {
	r := ld.model.r
	if r.kuda.standalone && r.kuda.f32 != 0 && accum == 0 {
		if args, ok := kudaF32Args(weight, x, dst, rows, cols); ok {
			return r.kudaF32Matvec(args)
		}
	}
	var bias uint64
	rr, cc, ac := int32(rows), int32(cols), int32(accum)
	return r.gpuLaunch(ld.kF32Matvec, (rows+3)/4, 1, 128, unsafe.Pointer(&weight), unsafe.Pointer(&x), unsafe.Pointer(&dst), unsafe.Pointer(&bias), unsafe.Pointer(&rr), unsafe.Pointer(&cc), unsafe.Pointer(&ac))
}

func (ld *residentLoopedDevice) launchLoRA(x, a, b, dst uint64, inDim, outDim, rank int, scale float32, isBF16 bool) error {
	r := ld.model.r
	ib, ob, rk, sc := int32(inDim), int32(outDim), int32(rank), scale
	var bf int32
	if isBF16 {
		bf = 1
	}
	if ld.kLoRAA != 0 && ld.kLoRAB != 0 && ld.loraTmp != 0 && rank > 0 && rank <= 256 {
		if err := r.gpuLaunch(ld.kLoRAA, rank, 1, 256, unsafe.Pointer(&x), unsafe.Pointer(&a), unsafe.Pointer(&ld.loraTmp), unsafe.Pointer(&ib), unsafe.Pointer(&rk), unsafe.Pointer(&bf)); err != nil {
			return err
		}
		return r.gpuLaunchShared(ld.kLoRAB, (outDim+255)/256, 1, 256, rank*4, unsafe.Pointer(&ld.loraTmp), unsafe.Pointer(&b), unsafe.Pointer(&dst), unsafe.Pointer(&ob), unsafe.Pointer(&rk), unsafe.Pointer(&sc), unsafe.Pointer(&bf))
	}
	return r.gpuLaunchShared(ld.kLoRA, (outDim+3)/4, 1, 128, (rank+32)*4,
		unsafe.Pointer(&x), unsafe.Pointer(&a), unsafe.Pointer(&b), unsafe.Pointer(&dst),
		unsafe.Pointer(&ib), unsafe.Pointer(&ob), unsafe.Pointer(&rk), unsafe.Pointer(&sc), unsafe.Pointer(&bf))
}

func (ld *residentLoopedDevice) launchMsgGate(h, msg, down, forgetW, gainW uint64, forgetQ4, gainQ4 bool, dst uint64, hidden, gateCols int) error {
	r := ld.model.r
	var fq, gq int32
	if forgetQ4 {
		fq = 1
	}
	if gainQ4 {
		gq = 1
	}
	hid, gc := int32(hidden), int32(gateCols)
	blocks := (hidden + 255) / 256
	return r.gpuLaunch(ld.kMsgGate, blocks, 1, 256, unsafe.Pointer(&h), unsafe.Pointer(&msg), unsafe.Pointer(&down),
		unsafe.Pointer(&forgetW), unsafe.Pointer(&gainW), unsafe.Pointer(&fq), unsafe.Pointer(&gq),
		unsafe.Pointer(&dst), unsafe.Pointer(&hid), unsafe.Pointer(&gc))
}

func (ld *residentLoopedDevice) launchConcatRMS(h, msg, combined uint64) error {
	r := ld.model.r
	hid, eps := int32(ld.hidden), ld.eps
	return r.gpuLaunch(ld.kConcatRMS, 1, 1, 256, unsafe.Pointer(&h), unsafe.Pointer(&msg), unsafe.Pointer(&combined), unsafe.Pointer(&hid), unsafe.Pointer(&eps))
}

func (ld *residentLoopedDevice) launchL2Clip(x uint64, numHeads, headDim int, clip float32, perElem uint64, global float32) error {
	if numHeads <= 0 || headDim <= 0 {
		return nil
	}
	r := ld.model.r
	nh, hd, cl, gl := int32(numHeads), int32(headDim), clip, global
	return r.gpuLaunch(ld.kL2Clip, numHeads, 1, 256, unsafe.Pointer(&x), unsafe.Pointer(&nh), unsafe.Pointer(&hd), unsafe.Pointer(&cl), unsafe.Pointer(&perElem), unsafe.Pointer(&gl))
}

// devCountersActive reports whether token position and per-slot visit
// counters live on device (all five graph-safe kernels loaded).
func (ld *residentLoopedDevice) devCountersActive() bool {
	return ld.hasDevCounters && ld.posDev != 0
}

// launchL2ClipDev is launchL2Clip with the global log-floor scale derived
// from the device position instead of a host-computed float.
func (ld *residentLoopedDevice) launchL2ClipDev(x uint64, numHeads, headDim int, clip float32, perElem uint64, sliding bool, logFloor int, logFloorAlpha float32) error {
	if numHeads <= 0 || headDim <= 0 {
		return nil
	}
	r := ld.model.r
	nh, hd, cl := int32(numHeads), int32(headDim), clip
	lf, alpha := int32(logFloor), logFloorAlpha
	var slide int32
	if sliding {
		slide = 1
	}
	posPtr := ld.posDev
	return r.gpuLaunch(ld.kL2ClipDev, numHeads, 1, 256, unsafe.Pointer(&x), unsafe.Pointer(&nh), unsafe.Pointer(&hd), unsafe.Pointer(&cl), unsafe.Pointer(&perElem), unsafe.Pointer(&posPtr), unsafe.Pointer(&lf), unsafe.Pointer(&alpha), unsafe.Pointer(&slide))
}

func (ld *residentLoopedDevice) launchKVStoreF32Dev(slot *loopedSlotDev, k, v uint64) error {
	r := ld.model.r
	kd, ml := int32(slot.kvDim), int32(slot.maxLen)
	kc, vc, pc := slot.kCache, slot.vCache, slot.posCache
	posPtr, visitPtr := ld.posDev, slot.visitDev
	return r.gpuLaunch(ld.kKVStoreF32Dev, 1, 1, 256, unsafe.Pointer(&k), unsafe.Pointer(&v), unsafe.Pointer(&kc), unsafe.Pointer(&vc), unsafe.Pointer(&pc), unsafe.Pointer(&kd), unsafe.Pointer(&ml), unsafe.Pointer(&posPtr), unsafe.Pointer(&visitPtr))
}

func (ld *residentLoopedDevice) launchKVStoreQ4Dev(slot *loopedSlotDev, k, v uint64) error {
	r := ld.model.r
	kd, kh, hd := int32(slot.kvDim), int32(slot.kvHeads), int32(slot.headDim)
	ml := int32(slot.maxLen)
	kc, vc, ks, vs, pc := slot.kCache, slot.vCache, slot.kScales, slot.vScales, slot.posCache
	posPtr, visitPtr := ld.posDev, slot.visitDev
	return r.gpuLaunch(ld.kKVStoreQ4Dev, slot.kvHeads, 1, 256, unsafe.Pointer(&k), unsafe.Pointer(&v), unsafe.Pointer(&kc), unsafe.Pointer(&vc), unsafe.Pointer(&ks), unsafe.Pointer(&vs), unsafe.Pointer(&pc), unsafe.Pointer(&kd), unsafe.Pointer(&kh), unsafe.Pointer(&hd), unsafe.Pointer(&ml), unsafe.Pointer(&posPtr), unsafe.Pointer(&visitPtr))
}

// The Kuda module is fixed for the lifetime of a workspace, including
// all graphs captured for it. Native bodies advance only the slot visits.
func (ld *residentLoopedDevice) kudaAdvancesPosition() bool {
	return ld.devCountersActive() && ld.model.r.kuda.advance != 0
}

func (ld *residentLoopedDevice) incrementLoopedCounter(ptr uint64) error {
	r := ld.model.r
	if r.kuda.advance == 0 {
		return r.gpuLaunch(ld.kIncSlotVisit, 1, 1, 1, unsafe.Pointer(&ptr))
	}
	n := uint32(1)
	if err := r.gpuLaunch(r.kuda.advance, 1, 1, 1, unsafe.Pointer(&ptr), unsafe.Pointer(&n)); err != nil {
		return err
	}
	r.stats.KudaAdvance = true
	return nil
}

func (ld *residentLoopedDevice) launchStaticSConv(x, w, state, dst uint64, channels, kernel int) error {
	r := ld.model.r
	ch, ke := int32(channels), int32(kernel)
	return r.gpuLaunch(ld.kStaticSconv, (channels+255)/256, 1, 256, unsafe.Pointer(&x), unsafe.Pointer(&w), unsafe.Pointer(&state), unsafe.Pointer(&dst), unsafe.Pointer(&ch), unsafe.Pointer(&ke))
}

func (ld *residentLoopedDevice) launchDynSConv(x, staticW, dyn, state, dst uint64, channels, kvHeads, kernel int) error {
	r := ld.model.r
	ch, kh, ke := int32(channels), int32(kvHeads), int32(kernel)
	return r.gpuLaunch(ld.kDynSconv, (channels+255)/256, 1, 256, unsafe.Pointer(&x), unsafe.Pointer(&staticW), unsafe.Pointer(&dyn), unsafe.Pointer(&state), unsafe.Pointer(&dst), unsafe.Pointer(&ch), unsafe.Pointer(&kh), unsafe.Pointer(&ke))
}

func (ld *residentLoopedDevice) launchVRMS(v uint64, kvHeads, headDim int) error {
	r := ld.model.r
	kh, hd, eps := int32(kvHeads), int32(headDim), ld.eps
	return r.gpuLaunch(ld.kVRMSNorm, kvHeads, 1, 256, unsafe.Pointer(&v), unsafe.Pointer(&kh), unsafe.Pointer(&hd), unsafe.Pointer(&eps))
}

// K and V projections, adapter updates and any pre-convolution trace
// copies have completed. The two histories can now advance together.
func (ld *residentLoopedDevice) finishLoopedKV(layer *loopedLayerDev, slot *loopedSlotDev, inputs loopedAttentionInputs, controls bool) error {
	if ok, err := ld.kudaKV(layer, slot, controls); ok || err != nil {
		return err
	}
	kvDim := layer.kvHeads * layer.headDim
	if layer.sliding {
		if err := ld.launchStaticSConv(ld.kProj, layer.ksconv, slot.kConv, ld.kBuf, kvDim, layer.sconvKernel); err != nil {
			return err
		}
	} else {
		var dynPtr uint64
		if controls {
			dynPtr = ld.dynBuf
		} else if layer.kWeightProj.valid {
			if err := ld.launchF32Matvec(layer.kWeightProj.ptr, inputs.k, ld.dynBuf, layer.kWeightProj.rows, layer.kWeightProj.cols, 0); err != nil {
				return err
			}
			dynPtr = ld.dynBuf
		}
		if err := ld.launchDynSConv(ld.kProj, layer.kStaticW, dynPtr, slot.kConv, ld.kBuf, kvDim, layer.kvHeads, layer.sconvKernel); err != nil {
			return err
		}
	}
	if err := ld.launchL2Clip(ld.kBuf, layer.kvHeads, layer.headDim, layer.qkClip, 0, 1); err != nil {
		return err
	}
	if layer.sliding {
		if err := ld.launchStaticSConv(ld.vProj, layer.vsconv, slot.vConv, ld.vBuf, kvDim, layer.sconvKernel); err != nil {
			return err
		}
	} else {
		var dynPtr uint64
		if controls {
			dynPtr = ld.dynV
		} else if layer.vWeightProj.valid {
			if err := ld.launchF32Matvec(layer.vWeightProj.ptr, inputs.v, ld.dynBuf, layer.vWeightProj.rows, layer.vWeightProj.cols, 0); err != nil {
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
	return nil
}

func (ld *residentLoopedDevice) launchKVStoreF32(slot *loopedSlotDev, k, v uint64, ring, entryPos int) error {
	r := ld.model.r
	kd, ml, ri, ep := int32(slot.kvDim), int32(slot.maxLen), int32(ring), int32(entryPos)
	kc, vc, pc := slot.kCache, slot.vCache, slot.posCache
	return r.gpuLaunch(ld.kKVStoreF32, 1, 1, 256, unsafe.Pointer(&k), unsafe.Pointer(&v), unsafe.Pointer(&kc), unsafe.Pointer(&vc), unsafe.Pointer(&pc), unsafe.Pointer(&kd), unsafe.Pointer(&ml), unsafe.Pointer(&ri), unsafe.Pointer(&ep))
}

func (ld *residentLoopedDevice) launchKVStoreQ4(slot *loopedSlotDev, k, v uint64, ring, entryPos int) error {
	r := ld.model.r
	kd, kh, hd := int32(slot.kvDim), int32(slot.kvHeads), int32(slot.headDim)
	ml, ri, ep := int32(slot.maxLen), int32(ring), int32(entryPos)
	kc, vc, ks, vs, pc := slot.kCache, slot.vCache, slot.kScales, slot.vScales, slot.posCache
	return r.gpuLaunch(ld.kKVStoreQ4, slot.kvHeads, 1, 256, unsafe.Pointer(&k), unsafe.Pointer(&v), unsafe.Pointer(&kc), unsafe.Pointer(&vc), unsafe.Pointer(&ks), unsafe.Pointer(&vs), unsafe.Pointer(&pc), unsafe.Pointer(&kd), unsafe.Pointer(&kh), unsafe.Pointer(&hd), unsafe.Pointer(&ml), unsafe.Pointer(&ri), unsafe.Pointer(&ep))
}

func (ld *residentLoopedDevice) launchAttnForward(layer *loopedLayerDev, slot *loopedSlotDev, q, rel, sinks, gatePtr uint64, windowEff int) error {
	r := ld.model.r
	attnScale := float32(1)
	if layer.headDim > 0 {
		attnScale = float32(1 / math.Sqrt(float64(layer.headDim)))
	}
	relPtr := rel
	if layer.dRel <= 0 {
		relPtr = 0
	}
	var sliding int32
	if layer.sliding {
		sliding = 1
	}
	heads, kh, hd := int32(layer.heads), int32(layer.kvHeads), int32(layer.headDim)
	dr, re := int32(layer.dRel), int32(layer.relExtent)
	pos, ml := int32(ld.pos), int32(slot.maxLen)
	we, kf, sc := int32(windowEff), int32(ld.kvFormat), attnScale
	kc, vc, ks, vs, pc := slot.kCache, slot.vCache, slot.kScales, slot.vScales, slot.posCache
	out := ld.attnOut
	return r.gpuLaunchShared(ld.kAttnForward, layer.heads, 1, 256, (slot.maxLen+32)*4,
		unsafe.Pointer(&q), unsafe.Pointer(&relPtr), unsafe.Pointer(&layer.relProj), unsafe.Pointer(&sinks), unsafe.Pointer(&gatePtr),
		unsafe.Pointer(&kc), unsafe.Pointer(&vc), unsafe.Pointer(&ks), unsafe.Pointer(&vs), unsafe.Pointer(&pc), unsafe.Pointer(&out),
		unsafe.Pointer(&heads), unsafe.Pointer(&kh), unsafe.Pointer(&hd), unsafe.Pointer(&dr), unsafe.Pointer(&re),
		unsafe.Pointer(&pos), unsafe.Pointer(&ml), unsafe.Pointer(&sliding), unsafe.Pointer(&we), unsafe.Pointer(&kf), unsafe.Pointer(&sc))
}

// launchAttnForwardDev mirrors launchAttnForward but reads position and
// visit count from device and only scans rings below min(visit, maxLen).
func (ld *residentLoopedDevice) launchAttnForwardDev(layer *loopedLayerDev, slot *loopedSlotDev, q, rel, sinks, gatePtr uint64, windowEff int) error {
	r := ld.model.r
	attnScale := float32(1)
	if layer.headDim > 0 {
		attnScale = float32(1 / math.Sqrt(float64(layer.headDim)))
	}
	relPtr := rel
	if layer.dRel <= 0 {
		relPtr = 0
	}
	var sliding int32
	if layer.sliding {
		sliding = 1
	}
	heads, kh, hd := int32(layer.heads), int32(layer.kvHeads), int32(layer.headDim)
	dr, re := int32(layer.dRel), int32(layer.relExtent)
	ml := int32(slot.maxLen)
	we, kf, sc := int32(windowEff), int32(ld.kvFormat), attnScale
	kc, vc, ks, vs, pc := slot.kCache, slot.vCache, slot.kScales, slot.vScales, slot.posCache
	posPtr, visitPtr := ld.posDev, slot.visitDev
	out := ld.attnOut
	if words := loopedParallelScoreWords(layer.heads, slot.maxLen); ld.attnScores != 0 && words > 0 && words <= ld.attnScoreWords &&
		kh > 0 && hd > 0 && q != 0 && kc != 0 && vc != 0 && pc != 0 && posPtr != 0 && visitPtr != 0 && out != 0 {
		scores := ld.attnScores
		// Fixed grid for CUDA graphs. Score blocks stride through the live
		// entries instead of launching a block for every unused cache row.
		if err := r.gpuLaunch(ld.kAttnScoresDev, layer.heads, min(slot.maxLen, 32), 256,
			unsafe.Pointer(&q), unsafe.Pointer(&relPtr), unsafe.Pointer(&layer.relProj),
			unsafe.Pointer(&kc), unsafe.Pointer(&ks), unsafe.Pointer(&pc), unsafe.Pointer(&scores),
			unsafe.Pointer(&kh), unsafe.Pointer(&hd), unsafe.Pointer(&dr), unsafe.Pointer(&re),
			unsafe.Pointer(&posPtr), unsafe.Pointer(&visitPtr), unsafe.Pointer(&ml),
			unsafe.Pointer(&sliding), unsafe.Pointer(&we), unsafe.Pointer(&kf), unsafe.Pointer(&sc)); err != nil {
			return err
		}
		return r.gpuLaunchShared(ld.kAttnValuesDev, layer.heads, 1, 256, slot.maxLen*4,
			unsafe.Pointer(&scores), unsafe.Pointer(&sinks), unsafe.Pointer(&gatePtr),
			unsafe.Pointer(&vc), unsafe.Pointer(&vs), unsafe.Pointer(&out),
			unsafe.Pointer(&kh), unsafe.Pointer(&hd), unsafe.Pointer(&visitPtr), unsafe.Pointer(&ml), unsafe.Pointer(&kf))
	}
	return r.gpuLaunchShared(ld.kAttnDev, layer.heads, 1, 256, (slot.maxLen+32)*4,
		unsafe.Pointer(&q), unsafe.Pointer(&relPtr), unsafe.Pointer(&layer.relProj), unsafe.Pointer(&sinks), unsafe.Pointer(&gatePtr),
		unsafe.Pointer(&kc), unsafe.Pointer(&vc), unsafe.Pointer(&ks), unsafe.Pointer(&vs), unsafe.Pointer(&pc), unsafe.Pointer(&out),
		unsafe.Pointer(&heads), unsafe.Pointer(&kh), unsafe.Pointer(&hd), unsafe.Pointer(&dr), unsafe.Pointer(&re),
		unsafe.Pointer(&posPtr), unsafe.Pointer(&visitPtr), unsafe.Pointer(&ml), unsafe.Pointer(&sliding), unsafe.Pointer(&we), unsafe.Pointer(&kf), unsafe.Pointer(&sc))
}

func (ld *residentLoopedDevice) launchBiasedTopK(logits, bias uint64) error {
	r := ld.model.r
	ne, tk := int32(ld.numExperts), int32(ld.topK)
	var sm int32
	if ld.isSoftmax {
		sm = 1
	}
	rs := ld.routeScale
	// The expert matvec and reduction consume these buffers on the same stream.
	ids, coef := ld.model.ids, r.coef
	return r.gpuLaunchShared(ld.kBiasedTopK, 1, 1, 128, (2*ld.numExperts+32)*4,
		unsafe.Pointer(&logits), unsafe.Pointer(&bias), unsafe.Pointer(&ne), unsafe.Pointer(&tk),
		unsafe.Pointer(&sm), unsafe.Pointer(&rs), unsafe.Pointer(&ids), unsafe.Pointer(&coef))
}

func (ld *residentLoopedDevice) launchVecAdd(a, b, dst uint64, n int) error {
	r := ld.model.r
	nn := int32(n)
	return r.gpuLaunch(ld.kVecAdd, (n+255)/256, 1, 256, unsafe.Pointer(&a), unsafe.Pointer(&b), unsafe.Pointer(&dst), unsafe.Pointer(&nn))
}

func (ld *residentLoopedDevice) launchScaleAdd(dst, src uint64, alpha float32, n int) error {
	r := ld.model.r
	nn, al := int32(n), alpha
	return r.gpuLaunch(ld.kVecScaleAdd, (n+255)/256, 1, 256, unsafe.Pointer(&dst), unsafe.Pointer(&src), unsafe.Pointer(&al), unsafe.Pointer(&nn))
}

func (ld *residentLoopedDevice) launchSoftcap(v uint64, n int, cap float32) error {
	r := ld.model.r
	nn, cp := int32(n), cap
	return r.gpuLaunch(ld.kSoftcapVec, (n+255)/256, 1, 256, unsafe.Pointer(&v), unsafe.Pointer(&nn), unsafe.Pointer(&cp))
}

func (ld *residentLoopedDevice) launchArgmax(logits uint64, n int) error {
	r := ld.model.r
	nn := int32(n)
	if ld.kArgmaxS1 != 0 && ld.kArgmaxS2 != 0 && ld.argmaxPartVals != 0 && ld.argmaxPartIdxs != 0 && n > 1024 {
		parts := int32(128)
		if err := r.gpuLaunch(ld.kArgmaxS1, 128, 1, 256, unsafe.Pointer(&logits), unsafe.Pointer(&nn), unsafe.Pointer(&ld.argmaxPartVals), unsafe.Pointer(&ld.argmaxPartIdxs)); err != nil {
			return err
		}
		return r.gpuLaunch(ld.kArgmaxS2, 1, 1, 128, unsafe.Pointer(&ld.argmaxPartVals), unsafe.Pointer(&ld.argmaxPartIdxs), unsafe.Pointer(&parts), unsafe.Pointer(&ld.argmaxOut))
	}
	return r.gpuLaunch(ld.kArgmax, 1, 1, 256, unsafe.Pointer(&logits), unsafe.Pointer(&nn), unsafe.Pointer(&ld.argmaxOut))
}

func (ld *residentLoopedDevice) projMatVec(p loopedProjDev, x, dst uint64) error {
	if !p.valid || p.rows <= 0 {
		return ld.zeroWords(dst, max(p.rows, 0))
	}
	if p.isQ4 {
		return ld.launchQ4Matvec(p.ptr, x, dst, p.rows, p.cols, 0)
	}
	return ld.launchF32Matvec(p.ptr, x, dst, p.rows, p.cols, 0)
}

func (ld *residentLoopedDevice) rmsWeighted(x, w, dst uint64, n int) error {
	r := ld.model.r
	if r.kuda.standalone && r.kuda.rms4 != 0 {
		if job, ok := kudaRMSArgs(x, w, dst, n, ld.eps); ok {
			return r.kudaRMS(job)
		}
	}
	return ld.launchRMS(x, w, dst, n)
}

func (ld *residentLoopedDevice) appendBlockState(src uint64, at int) error {
	return ld.copyFloats(ld.blocks+uint64(at*ld.hidden*4), src, ld.hidden)
}

func (ld *residentLoopedDevice) applyLoRA(layer int, target backend.MoENeedleTarget, x, dst uint64, inDim, outDim int) error {
	p := ld.findLoRA(layer, target)
	if p == nil {
		return nil
	}
	if p.aPtr != 0 && p.bPtr != 0 {
		if p.inDim != inDim || p.outDim != outDim {
			return fmt.Errorf("looped LoRA %s dims %dx%d do not match %dx%d", target, p.inDim, p.outDim, inDim, outDim)
		}
		if err := ld.launchLoRA(x, p.aPtr, p.bPtr, dst, inDim, outDim, p.rank, p.scale, p.isBF16); err != nil {
			return err
		}
	}
	if p.hasBias && target != backend.MoETargetRouterBias && p.biasPtr != 0 {
		if len(p.biasHost) != outDim {
			return fmt.Errorf("looped LoRA %s bias has %d values, want %d", target, len(p.biasHost), outDim)
		}
		return ld.launchScaleAdd(dst, p.biasPtr, 1, outDim)
	}
	return nil
}

var loopedCtrlTargets = [4]backend.MoENeedleTarget{
	backend.MoETargetCtrlAttn, backend.MoETargetCtrlK,
	backend.MoETargetCtrlV, backend.MoETargetCtrlMLP,
}

// dst receives one recurrent message gate output.
func (ld *residentLoopedDevice) msgGateFor(layerIdx, ctrlIdx int, layer *loopedLayerDev, basePtr, msgPtr, dstPtr uint64) error {
	ctrl := layer.ctrl[ctrlIdx]
	hidden := ld.hidden
	if err := ld.launchConcatRMS(basePtr, msgPtr, ld.combined); err != nil {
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
	target := loopedCtrlTargets[ctrlIdx]
	if p := ld.findLoRA(layerIdx, target); p != nil && p.aPtr != 0 && p.bPtr != 0 {
		var xPtr uint64
		switch p.inDim {
		case 2 * hidden:
			xPtr = ld.combined
		case gateInputLen:
			xPtr = gateInputPtr
		default:
			return fmt.Errorf("looped LoRA %s input %d does not match gate shape", target, p.inDim)
		}
		dstLoRA := gateInputPtr
		if dstLoRA == ld.combined {
			if err := ld.copyFloats(ld.gateInput, ld.combined, 2*hidden); err != nil {
				return err
			}
			dstLoRA = ld.gateInput
			gateInputPtr, gateInputLen = ld.gateInput, 2*hidden
		}
		if p.outDim != gateInputLen {
			return fmt.Errorf("looped LoRA %s output %d does not match gate size %d", target, p.outDim, gateInputLen)
		}
		if err := ld.launchLoRA(xPtr, p.aPtr, p.bPtr, dstLoRA, p.inDim, p.outDim, p.rank, p.scale, p.isBF16); err != nil {
			return err
		}
		if p.hasBias && p.biasPtr != 0 {
			if len(p.biasHost) != p.outDim {
				return fmt.Errorf("looped LoRA %s bias has invalid size", target)
			}
			if err := ld.launchScaleAdd(dstLoRA, p.biasPtr, 1, p.outDim); err != nil {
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
		if err := ld.zeroWords(inputPtr+uint64(inputLen*4), gateCols-inputLen); err != nil {
			return err
		}
	}
	var forgetPtr, gainPtr uint64
	if ctrl.forget.valid {
		forgetPtr = ctrl.forget.ptr
	}
	if ctrl.gain.valid {
		gainPtr = ctrl.gain.ptr
	}
	return ld.launchMsgGate(basePtr, msgPtr, inputPtr, forgetPtr, gainPtr,
		ctrl.forget.valid && ctrl.forget.isQ4, ctrl.gain.valid && ctrl.gain.isQ4,
		dstPtr, hidden, gateCols)
}

// Outside graph capture, with the workspace lock and context held.
func (ld *residentLoopedDevice) syncLoopedDevCountersLocked(embedRow []float32) error {
	if err := ld.beginLoopedCountersLocked(); err != nil {
		return err
	}
	return ld.uploadF32(ld.embedBuf, embedRow)
}

// Kuda advances position in every device body. Skip the per-token
// position upload when both mirrors agree. Until the host commits the
// token, a failed launch or capture fallback must resync before retry.
func (ld *residentLoopedDevice) beginLoopedCountersLocked() error {
	if !ld.kudaAdvancesPosition() {
		return ld.uploadLoopedCountersLocked()
	}
	if ld.countersDirty {
		if err := ld.uploadLoopedCountersLocked(); err != nil {
			return err
		}
	}
	ld.countersDirty = true
	return nil
}

// The caller holds the workspace lock with a current context outside
// capture. Upload all counters only after changing the host visit counts.
func (ld *residentLoopedDevice) uploadLoopedCountersLocked() error {
	if ld.countersDirty && ld.model.r.kuda.fillGroup != 0 {
		if err := ld.restoreKudaCounters(); err != nil {
			return err
		}
		ld.countersDirty = false
		return nil
	}
	r := ld.model.r
	pos := int32(ld.pos)
	if err := routedCUDAError("upload looped position", r.d.upload(ld.posDev, unsafe.Pointer(&pos), 4)); err != nil {
		return err
	}
	if ld.countersDirty {
		for i := range ld.slots {
			visitPtr := ld.slots[i].visitDev
			if visitPtr == 0 {
				continue
			}
			v := int32(ld.slots[i].visit)
			if err := routedCUDAError("upload looped slot visit", r.d.upload(visitPtr, unsafe.Pointer(&v), 4)); err != nil {
				return err
			}
		}
		ld.countersDirty = false
	}
	return nil
}

// A Theseus draft skips physical layers on the first pass only.
func loopedSkipFirstPass(skipMask uint64, layer int) bool {
	return skipMask != 0 && layer < 64 && skipMask&(1<<uint(layer)) != 0
}

// advanceHostCountersLocked mirrors one token executed with device
// counters into host state: every logical slot visited by this pass
// records ringPos[visit%maxLen] = pos and increments visit, then pos
// increments. Kuda advances the device position after the last layer.
func (ld *residentLoopedDevice) advanceHostCountersLocked(maxPass int, skipMask uint64) {
	if maxPass < 1 {
		maxPass = 1
	}
	visitSlot := func(layer, pass int) {
		if pass == 0 && loopedSkipFirstPass(skipMask, layer) {
			return
		}
		slotIdx := loopedLogicalSlot(layer, pass, ld.loopStart, ld.loopEnd, ld.passes)
		if slotIdx < 0 || slotIdx >= len(ld.slots) {
			return
		}
		s := &ld.slots[slotIdx]
		if s.maxLen <= 0 || s.ringPos == nil {
			return
		}
		s.ringPos[s.visit%s.maxLen] = int32(ld.pos)
		s.visit++
	}
	for l := 0; l < ld.loopStart; l++ {
		visitSlot(l, 0)
	}
	for pass := 0; pass < maxPass; pass++ {
		for l := ld.loopStart; l < ld.loopEnd; l++ {
			visitSlot(l, pass)
		}
	}
	for l := ld.loopEnd; l < ld.numLayers; l++ {
		visitSlot(l, 0)
	}
	ld.pos++
	ld.countersDirty = false
	ld.blockCount = 0
}

func (ld *residentLoopedDevice) canLoopedTopK() bool {
	return ld.model != nil && ld.model.vocabTopKPartial != 0 && ld.model.vocabTopKFinal != 0 && ld.topkPartial != 0 && ld.topkOut != 0 && ld.topkChoice != 0
}

func loopedTopKFromWords(words []uint32, vocabRows int) *backend.LoopedTopKResult {
	res := &backend.LoopedTopKResult{}
	if len(words) > 129 {
		res.MaxLogit = math.Float32frombits(words[128])
		res.LogZ = math.Float32frombits(words[129])
	}
	for j := 0; j < 64 && 64+j < len(words); j++ {
		id := int32(words[j])
		if id < 0 || (vocabRows > 0 && int(id) >= vocabRows) {
			break
		}
		res.IDs = append(res.IDs, id)
		res.Logits = append(res.Logits, math.Float32frombits(words[64+j]))
	}
	return res
}

func loopedHostTopK(logits []float32) backend.LoopedTopKResult {
	res := backend.LoopedTopKResult{}
	if len(logits) == 0 {
		return res
	}
	idx := make([]int, len(logits))
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(a, b int) bool { return logits[idx[a]] > logits[idx[b]] })
	k := min(64, len(logits))
	for j := 0; j < k; j++ {
		res.IDs = append(res.IDs, int32(idx[j]))
		res.Logits = append(res.Logits, logits[idx[j]])
	}
	maxv := logits[idx[0]]
	sum := 0.0
	for _, v := range logits {
		sum += math.Exp(float64(v - maxv))
	}
	res.MaxLogit = maxv
	res.LogZ = float32(float64(maxv) + math.Log(sum))
	return res
}

func (ld *residentLoopedDevice) downloadLoopedTopKLocked(vocabRows int) (*backend.LoopedTopKResult, error) {
	words := make([]uint32, residentVocabTopKWords)
	r := ld.model.r
	if err := r.withContext(func() error {
		return routedCUDAError("download looped topk", r.d.download(unsafe.Pointer(&words[0]), ld.topkOut, uintptr(4*len(words))))
	}); err != nil {
		return nil, err
	}
	return loopedTopKFromWords(words, vocabRows), nil
}

type loopedMessageBatch struct {
	first, count int
}

// Each layer owns four consecutive rows for Q, K, V and MLP. A full
// checkpoint uses one grid across all layers. Partial layers leave gaps
// because a zero query would still return the mean of the states.
func loopedMessageBatches(groups [][][]float32) []loopedMessageBatch {
	var batches []loopedMessageBatch
	for i, group := range groups {
		if len(group) == 0 {
			continue
		}
		first := i * 4
		if n := len(batches); n > 0 && batches[n-1].first+batches[n-1].count == first {
			batches[n-1].count += len(group)
		} else {
			batches = append(batches, loopedMessageBatch{first, len(group)})
		}
	}
	return batches
}

func (ld *residentLoopedDevice) launchLoopedMessages(preLoopBlocks int) error {
	if len(ld.msgBatches) == 0 {
		return nil
	}
	start := min(preLoopBlocks+1, ld.blockCount)
	if err := ld.appendBlockState(ld.hCur, ld.blockCount); err != nil {
		return err
	}
	states := ld.blocks + uint64(start*ld.hidden*4)
	for _, batch := range ld.msgBatches {
		offset := uint64(batch.first * ld.hidden * 4)
		if err := ld.launchBlockAttnRes(states, ld.blockCount-start+1, ld.msgQueries+offset, ld.msgsAll+offset, batch.count); err != nil {
			return err
		}
	}
	return nil
}

// forwardLoopedBodyLocked enqueues the recurrent body for one token.
// embedBuf must already hold the embed row. The caller holds r.mu and a
// current context; during graph capture this only records launches.
func (ld *residentLoopedDevice) forwardLoopedBodyLocked(effectivePasses int) error {
	return ld.forwardLoopedBodyLockedWithSkip(effectivePasses, 0)
}

func (ld *residentLoopedDevice) forwardLoopedBodyLockedWithSkip(effectivePasses int, skipMask uint64) error {
	if effectivePasses < 1 {
		effectivePasses = 1
	}
	ld.blockCount = 0
	if err := ld.rmsWeighted(ld.embedBuf, ld.embedNorm, ld.hCur, ld.hidden); err != nil {
		return err
	}
	for l := 0; l < ld.loopStart; l++ {
		if loopedSkipFirstPass(skipMask, l) {
			continue
		}
		if err := ld.forwardLayerGPU(l, 0, 0, false); err != nil {
			return err
		}
	}
	if err := ld.copyFloats(ld.preLoopH, ld.hCur, ld.hidden); err != nil {
		return err
	}
	preLoopBlocks := ld.blockCount
	for l := ld.loopStart; l < ld.loopEnd; l++ {
		if loopedSkipFirstPass(skipMask, l) {
			continue
		}
		if err := ld.forwardLayerGPU(l, 0, 0, false); err != nil {
			return err
		}
	}
	for pass := 1; pass < effectivePasses; pass++ {
		if err := ld.launchLoopedMessages(preLoopBlocks); err != nil {
			return err
		}
		if err := ld.copyFloats(ld.hCur, ld.preLoopH, ld.hidden); err != nil {
			return err
		}
		ld.blockCount = preLoopBlocks
		for idx, l := 0, ld.loopStart; l < ld.loopEnd; idx, l = idx+1, l+1 {
			var mp uint64
			has := false
			if len(ld.hasMsg) > idx && ld.hasMsg[idx] {
				has = true
				mp = ld.msgsAll + uint64(idx*4*ld.hidden*4)
			}
			if err := ld.forwardLayerGPU(l, pass, mp, has); err != nil {
				return err
			}
		}
	}
	for l := ld.loopEnd; l < ld.numLayers; l++ {
		if loopedSkipFirstPass(skipMask, l) {
			continue
		}
		if err := ld.forwardLayerGPU(l, 0, 0, false); err != nil {
			return err
		}
	}
	// All layers consumed this position. Keep this increment in the
	// body shared by direct decode, graph replay, prefill and verification.
	if ld.kudaAdvancesPosition() {
		return ld.incrementLoopedCounter(ld.posDev)
	}
	return nil
}

// Finish the causal body before projecting one or more vocabulary rows.
func (ld *residentLoopedDevice) normalizeLoopedHeadLocked() error {
	if ld.hasOutputQuery {
		if err := ld.appendBlockState(ld.hCur, ld.blockCount); err != nil {
			return err
		}
		if err := ld.launchBlockAttnRes(ld.blocks, ld.blockCount+1, ld.outputQuery, ld.finalBuf, 1); err != nil {
			return err
		}
	} else if err := ld.copyFloats(ld.finalBuf, ld.hCur, ld.hidden); err != nil {
		return err
	}
	return ld.rmsWeighted(ld.finalBuf, ld.finalNorm, ld.normBuf, ld.hidden)
}

// forwardLoopedHeadLocked enqueues the output head for one token. With
// topK set it also enqueues the compact GPU vocab top-k readout.
func (ld *residentLoopedDevice) forwardLoopedHeadLocked(vocabRows int, computeLogits bool, topK bool) error {
	m := ld.model
	if err := ld.normalizeLoopedHeadLocked(); err != nil {
		return err
	}
	if err := ld.launchQ4Matvec(m.vocabWeights, ld.normBuf, m.vocabLogits, vocabRows, ld.hidden, 0); err != nil {
		return err
	}
	if err := ld.applyLoRA(-1, backend.MoETargetVocabHead, ld.normBuf, m.vocabLogits, ld.hidden, vocabRows); err != nil {
		return err
	}
	if ld.finalSoftcap > 0 {
		if err := ld.launchSoftcap(m.vocabLogits, vocabRows, ld.finalSoftcap); err != nil {
			return err
		}
	}
	if topK {
		return m.enqueueVocabTopK(m.vocabLogits, ld.topkPartial, ld.topkOut, ld.topkChoice, 1)
	}
	return nil
}

// launchLoopedGraphInContextLocked syncs inputs, captures the graph for
// (mode, effectivePasses, active adapter) on first use, and launches it.
// The caller holds r.mu and a current context and has ensured scratch.
// A capture failure returns errLoopedGraphFallback with nothing executed,
// so the caller can safely run the direct path for this token.
func (ld *residentLoopedDevice) launchLoopedGraphInContextLocked(mode, effectivePasses, vocabRows int, embedRow []float32) (bool, error) {
	r := ld.model.r
	m := ld.model
	if !ld.devCountersActive() || r.decodeGraphs == nil || ld.graphs == nil || ld.captureFailed || os.Getenv("EOS_LOOPED_NO_GRAPH") == "1" {
		return false, nil
	}
	if mode == 2 && !ld.canLoopedTopK() {
		return false, nil
	}
	if err := ld.syncLoopedDevCountersLocked(embedRow); err != nil {
		return false, err
	}
	key := loopedGraphKey{mode: mode, maxPass: effectivePasses, activeLoRA: ld.active}
	exec, ok := ld.graphs[key]
	if !ok {
		ld.capturing = true
		var capErr error
		exec, capErr = r.decodeGraphs.capture(r, func() error {
			if err := ld.forwardLoopedBodyLocked(effectivePasses); err != nil {
				return err
			}
			if mode == 0 {
				return nil
			}
			if err := ld.forwardLoopedHeadLocked(vocabRows, false, mode == 2); err != nil {
				return err
			}
			if mode == 1 {
				return ld.launchArgmax(m.vocabLogits, vocabRows)
			}
			return nil
		})
		ld.capturing = false
		if capErr != nil || exec == 0 {
			if os.Getenv("EOS_LOOPED_GRAPH_DEBUG") == "1" {
				fmt.Fprintf(os.Stderr, "looped graph capture failed (mode=%d passes=%d): err=%v exec=%d\n", mode, effectivePasses, capErr, exec)
			}
			ld.captureFailed = true
			return false, errLoopedGraphFallback
		}
		ld.graphs[key] = exec
	}
	if err := routedCUDAError("launch looped decode graph", r.decodeGraphs.launch(exec, r.decodeGraphs.stream)); err != nil {
		return false, err
	}
	return true, nil
}

func (ld *residentLoopedDevice) runLoopedGraphLocked(mode, effectivePasses, vocabRows int, embedRow []float32) (bool, error) {
	r := ld.model.r
	if !ld.devCountersActive() || r.decodeGraphs == nil || ld.graphs == nil || ld.captureFailed || os.Getenv("EOS_LOOPED_NO_GRAPH") == "1" {
		return false, nil
	}
	if mode == 2 && !ld.canLoopedTopK() {
		return false, nil
	}
	handled := false
	err := r.withContext(func() error {
		if err := ld.ensureScratchLocked(); err != nil {
			return err
		}
		h, err := ld.launchLoopedGraphInContextLocked(mode, effectivePasses, vocabRows, embedRow)
		handled = h
		return err
	})
	if errors.Is(err, errLoopedGraphFallback) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	return handled, nil
}

type loopedAttentionInputs struct {
	h, q, k, v uint64
}

// The projections, adapter and trace only read their inputs. Keep the
// normalized and gated rows in place instead of copying them for each use.
func (ld *residentLoopedDevice) prepareLoopedAttention(l int, layer *loopedLayerDev, msgPtr uint64, hasMsg, boundary bool) (loopedAttentionInputs, error) {
	var inputs loopedAttentionInputs
	hidden := ld.hidden
	stride := uint64(hidden * 4)
	useQueries := l > 0 && layer.attnQueryCount > 0
	if boundary || useQueries {
		// A boundary commits this row at the end of the layer. The MLP
		// appends its temporary post-attention state in the next row.
		if err := ld.appendBlockState(ld.hCur, ld.blockCount); err != nil {
			return inputs, err
		}
	}
	raw := [3]uint64{ld.hCur, ld.hCur, ld.hCur}
	if useQueries {
		nq := min(layer.attnQueryCount, 3)
		if layer.sliding {
			nq = 1
		}
		if err := ld.launchBlockAttnRes(ld.blocks, ld.blockCount+1, layer.attnQueries, ld.rawBuf, nq); err != nil {
			return inputs, err
		}
		for i := range raw {
			raw[i] = ld.zeroBuf
			if i < nq {
				raw[i] = ld.rawBuf + uint64(i)*stride
			}
		}
	}
	inputs.h = raw[0]
	norms := [3]uint64{layer.qNorm, layer.kNorm, layer.vNorm}
	if layer.sliding {
		if !hasMsg {
			inputs.q, inputs.k, inputs.v = ld.qIn, ld.qIn, ld.qIn
			return inputs, ld.rmsWeighted(inputs.h, layer.attnNorm, ld.qIn, hidden)
		}
		raw[1], raw[2] = inputs.h, inputs.h
		norms = [3]uint64{layer.attnNorm, layer.attnNorm, layer.attnNorm}
	}
	if hasMsg {
		for i, src := range raw {
			offset := uint64(i) * stride
			raw[i] = ld.tmpBuf + offset
			if err := ld.msgGateFor(l, i, layer, src, msgPtr+offset, raw[i]); err != nil {
				return inputs, err
			}
		}
	}
	inputs.q, inputs.k, inputs.v = ld.qIn, ld.kIn, ld.vIn
	return inputs, ld.rmsAttentionInputs(raw, norms, [3]uint64{inputs.q, inputs.k, inputs.v})
}

// The vocabulary head runs last. Until then its output buffer can hold
// snapshots of small activations without allocating more device memory.
// Enqueue each copy on the compute stream before its source is overwritten.
// The model lock spans the entire trace, including the last readback.
type loopedTraceCopies struct {
	ld    *residentLoopedDevice
	words int
	parts []loopedTracePart
}

type loopedTracePart struct {
	dst *[]float32
	n   int
}

func (c *loopedTraceCopies) save(dst *[]float32, n int, src uint64) error {
	m := c.ld.model
	if n <= 0 || src == 0 || n > m.vocabRows || m.vocabRows < c.ld.hidden {
		v, err := c.ld.downloadF32(n, src)
		*dst = v
		return err
	}
	if n > m.vocabRows-c.words {
		if err := c.flush(); err != nil {
			return err
		}
	}
	if err := c.ld.copyFloats(m.vocabLogits+uint64(c.words)*4, src, n); err != nil {
		return err
	}
	c.parts = append(c.parts, loopedTracePart{dst, n})
	c.words += n
	return nil
}

func (c *loopedTraceCopies) flush() error {
	if c.words == 0 {
		return nil
	}
	values, err := c.ld.downloadF32(c.words, c.ld.model.vocabLogits)
	if err != nil {
		return err
	}
	for _, p := range c.parts {
		*p.dst = values[:p.n:p.n]
		values = values[p.n:]
	}
	c.parts = c.parts[:0]
	c.words = 0
	return nil
}

func (ld *residentLoopedDevice) forwardLayerGPU(l, pass int, msgPtr uint64, hasMsg bool) error {
	return ld.forwardLayerGPUTrace(l, pass, msgPtr, hasMsg, false, false, nil, nil)
}

func (ld *residentLoopedDevice) forwardLayerGPUTrace(l, pass int, msgPtr uint64, hasMsg, captureFull, captureAttn bool, out *backend.LoopedLayerTraceData, copies *loopedTraceCopies) error {
	m := ld.model
	r := ld.model.r
	layer := &ld.layers[l]
	slotIdx := loopedLogicalSlot(l, pass, ld.loopStart, ld.loopEnd, ld.passes)
	slot := &ld.slots[slotIdx]
	hidden := ld.hidden
	// Device-counter mode (direct or capturing): position and visit come
	// from device memory, so host ringPos/visit must not mutate here; a
	// captured graph replays with whatever the device counters hold and
	// the caller mirrors host state afterwards. Traced runs (out != nil)
	// keep the host-counter kernels and mutate host state as before.
	useDev := out == nil && !ld.inTrace && ld.devCountersActive() && slot.visitDev != 0
	numBlocks := ld.blockCount
	hIn := ld.hCur
	if out != nil {
		out.Layer = l
		out.Pass = pass
	}
	boundary := loopedIsBoundary(l, ld.blockSize, ld.numLayers)
	inputs, err := ld.prepareLoopedAttention(l, layer, msgPtr, hasMsg, boundary)
	if err != nil {
		return err
	}
	kvDim := layer.kvHeads * layer.headDim
	grouped, err := ld.kudaProjectAttention(layer, inputs)
	if err != nil {
		return err
	}
	controls, err := ld.kudaProjectControls(layer, inputs)
	if err != nil {
		return err
	}
	if !grouped.q {
		if err := ld.projMatVec(layer.wq, inputs.q, ld.qBuf); err != nil {
			return err
		}
	}
	if err := ld.applyLoRA(l, backend.MoETargetAttnQ, inputs.q, ld.qBuf, hidden, layer.heads*layer.headDim); err != nil {
		return err
	}
	if useDev {
		if err := ld.launchL2ClipDev(ld.qBuf, layer.heads, layer.headDim, layer.qkClip, layer.qL2Scale, layer.sliding, layer.logFloor, layer.logFloorAlpha); err != nil {
			return err
		}
	} else {
		globalScale := float32(1)
		if !layer.sliding {
			globalScale = loopedPositionLogScale(ld.pos, layer.logFloor, layer.logFloorAlpha)
		}
		if err := ld.launchL2Clip(ld.qBuf, layer.heads, layer.headDim, layer.qkClip, layer.qL2Scale, globalScale); err != nil {
			return err
		}
	}
	if !grouped.k {
		if err := ld.projMatVec(layer.wk, inputs.k, ld.kProj); err != nil {
			return err
		}
	}
	if err := ld.applyLoRA(l, backend.MoETargetAttnK, inputs.k, ld.kProj, hidden, kvDim); err != nil {
		return err
	}
	if out != nil && captureFull && captureAttn && slot.histS > 0 {
		if err := copies.save(&out.PreKConv, kvDim*slot.histS, slot.kConv); err != nil {
			return err
		}
	}
	if !grouped.v {
		if err := ld.projMatVec(layer.wv, inputs.v, ld.vProj); err != nil {
			return err
		}
	}
	if err := ld.applyLoRA(l, backend.MoETargetAttnV, inputs.v, ld.vProj, hidden, kvDim); err != nil {
		return err
	}
	if out != nil && captureFull && captureAttn && slot.histS > 0 {
		if err := copies.save(&out.PreVConv, kvDim*slot.histS, slot.vConv); err != nil {
			return err
		}
	}
	if err := ld.finishLoopedKV(layer, slot, inputs, controls); err != nil {
		return err
	}
	if useDev {
		if ld.kvFormat == 1 {
			if err := ld.launchKVStoreQ4Dev(slot, ld.kBuf, ld.vBuf); err != nil {
				return err
			}
		} else if err := ld.launchKVStoreF32Dev(slot, ld.kBuf, ld.vBuf); err != nil {
			return err
		}
		// Increment before attention (enqueued below) so this token's
		// entry is inside the attention limit.
		if err := ld.incrementLoopedCounter(slot.visitDev); err != nil {
			return err
		}
	} else {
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
	}
	if out != nil && captureFull && captureAttn {
		count := min(slot.visit, slot.maxLen)
		out.KVPos = append([]int32(nil), slot.ringPos[:count]...)
		out.KVVisit = slot.visit
		out.KVCapacity = slot.maxLen
		out.KVDim = slot.kvDim
		if ld.kvFormat == 1 {
			packed := count * (slot.kvDim / 2)
			downloadBytes := func(dst []byte, src uint64) error {
				if len(dst) == 0 {
					return nil
				}
				return routedCUDAError("download looped KV cache", ld.model.r.d.download(unsafe.Pointer(&dst[0]), src, uintptr(len(dst))))
			}
			kCodes := make([]byte, packed)
			if err := downloadBytes(kCodes, slot.kCache); err != nil {
				return err
			}
			vCodes := make([]byte, packed)
			if err := downloadBytes(vCodes, slot.vCache); err != nil {
				return err
			}
			kScales, cerr := ld.downloadF32(count*slot.kvHeads, slot.kScales)
			if cerr != nil {
				return cerr
			}
			vScales, cerr := ld.downloadF32(count*slot.kvHeads, slot.vScales)
			if cerr != nil {
				return cerr
			}
			out.KCache = dequantKVQ4(kCodes, kScales, count, slot.kvHeads, slot.headDim)
			out.VCache = dequantKVQ4(vCodes, vScales, count, slot.kvHeads, slot.headDim)
		} else {
			kCache, cerr := ld.downloadF32(count*slot.kvDim, slot.kCache)
			if cerr != nil {
				return cerr
			}
			vCache, cerr := ld.downloadF32(count*slot.kvDim, slot.vCache)
			if cerr != nil {
				return cerr
			}
			out.KCache = kCache
			out.VCache = vCache
		}
	}
	if !grouped.gate {
		if err := ld.projMatVec(layer.gateAttn, inputs.q, ld.gateBuf); err != nil {
			return err
		}
	}
	if err := ld.applyLoRA(l, backend.MoETargetAttnGate, inputs.q, ld.gateBuf, hidden, layer.heads*layer.headDim); err != nil {
		return err
	}
	if layer.dRel > 0 {
		if !grouped.rel {
			if err := ld.projMatVec(layer.wr, inputs.q, ld.relBuf); err != nil {
				return err
			}
		}
		if useDev {
			if err := ld.launchL2ClipDev(ld.relBuf, layer.heads, layer.dRel, layer.relClip, layer.relL2Scale, layer.sliding, layer.logFloor, layer.logFloorAlpha); err != nil {
				return err
			}
		} else {
			relGlobal := float32(1)
			if !layer.sliding {
				relGlobal = loopedPositionLogScale(ld.pos, layer.logFloor, layer.logFloorAlpha)
			}
			if err := ld.launchL2Clip(ld.relBuf, layer.heads, layer.dRel, layer.relClip, layer.relL2Scale, relGlobal); err != nil {
				return err
			}
		}
	}
	var sinkPtr uint64
	if layer.sink.valid {
		if !controls {
			if err := ld.launchF32Matvec(layer.sink.ptr, inputs.q, ld.sinksBuf, layer.sink.rows, layer.sink.cols, 0); err != nil {
				return err
			}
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
	if useDev {
		if err := ld.launchAttnForwardDev(layer, slot, ld.qBuf, ld.relBuf, sinkPtr, ld.gateBuf, windowEff); err != nil {
			return err
		}
	} else if err := ld.launchAttnForward(layer, slot, ld.qBuf, ld.relBuf, sinkPtr, ld.gateBuf, windowEff); err != nil {
		return err
	}
	if err := ld.projMatVec(layer.wo, ld.attnOut, ld.attnProj); err != nil {
		return err
	}
	if err := ld.applyLoRA(l, backend.MoETargetAttnOut, ld.attnOut, ld.attnProj, layer.heads*layer.headDim, hidden); err != nil {
		return err
	}
	// Write the MLP's last state directly into the block workspace. On a
	// boundary the preceding row already contains the layer input.
	postAttn := ld.postAttn
	mlpStates := numBlocks + 1
	if boundary {
		mlpStates++
		postAttn = ld.blocks + uint64((numBlocks+1)*hidden*4)
	}
	residualPtr := ld.blocks + uint64((mlpStates-1)*hidden*4)
	if boundary {
		if err := ld.launchStaticSConv(ld.attnProj, layer.attnSconv, slot.postAttnConv, postAttn, hidden, layer.convKernel); err != nil {
			return err
		}
	} else if err := ld.launchSConvAdd(ld.attnProj, layer.attnSconv, slot.postAttnConv, hIn, postAttn, residualPtr, hidden, layer.convKernel, out != nil && captureFull); err != nil {
		return err
	}
	queryPtr := layer.mlpQuery
	if queryPtr == 0 {
		queryPtr = ld.zeroBuf
	}
	if err := ld.launchBlockAttnRes(ld.blocks, mlpStates, queryPtr, ld.hMLP, 1); err != nil {
		return err
	}
	mlpInput := ld.hMLP
	if hasMsg {
		mlpInput = ld.tmpBuf
		if err := ld.msgGateFor(l, 3, layer, ld.hMLP, msgPtr+uint64(3*hidden*4), mlpInput); err != nil {
			return err
		}
	}
	if err := ld.rmsWeighted(mlpInput, layer.mlpNorm, ld.mlpNormed, hidden); err != nil {
		return err
	}
	if layer.router.valid {
		if err := ld.launchF32Matvec(layer.router.ptr, ld.mlpNormed, ld.routerBuf, layer.router.rows, layer.router.cols, 0); err != nil {
			return err
		}
	} else if err := ld.zeroWords(ld.routerBuf, ld.numExperts); err != nil {
		return err
	}
	if err := ld.applyLoRA(l, backend.MoETargetRouter, ld.mlpNormed, ld.routerBuf, hidden, ld.numExperts); err != nil {
		return err
	}
	if err := ld.launchBiasedTopK(ld.routerBuf, layer.routerBiasEff); err != nil {
		return err
	}
	if err := m.enqueueRouted(l, ld.mlpNormed, ld.topK); err != nil {
		return err
	}
	if err := r.reduceExperts(ld.topK); err != nil {
		return err
	}
	if err := ld.applyLoRA(l, backend.MoETargetMLPParallel, ld.mlpNormed, r.out, hidden, hidden); err != nil {
		return err
	}
	if err := ld.launchSConvAdd(r.out, layer.mlpSconv, slot.postMLPConv, residualPtr, ld.postMLP, ld.hNext, hidden, layer.convKernel, false); err != nil {
		return err
	}
	if boundary {
		ld.blockCount++
	}
	ld.hCur, ld.hNext = ld.hNext, ld.hCur
	if out != nil {
		qDim := layer.heads * layer.headDim
		for _, dl := range []struct {
			dst *[]float32
			n   int
			ptr uint64
		}{
			{&out.Input, hidden, hIn},
			{&out.Output, hidden, ld.hCur},
		} {
			if err := copies.save(dl.dst, dl.n, dl.ptr); err != nil {
				return err
			}
		}
		if captureFull {
			if layer.sliding {
				if err := copies.save(&out.HAttn, hidden, inputs.h); err != nil {
					return err
				}
			}
			for _, dl := range []struct {
				dst *[]float32
				n   int
				ptr uint64
				ok  bool
			}{
				{&out.QIn, hidden, inputs.q, true},
				{&out.KIn, hidden, inputs.k, true},
				{&out.VIn, hidden, inputs.v, true},
				{&out.Q, qDim, ld.qBuf, true},
				{&out.Gate, qDim, ld.gateBuf, true},
				{&out.Rel, layer.heads * layer.dRel, ld.relBuf, true},
				{&out.Sinks, layer.heads, ld.sinksBuf, layer.sink.valid},
				{&out.AttnOut, qDim, ld.attnOut, true},
				{&out.PostAttn, hidden, postAttn, true},
				{&out.HMLP, hidden, mlpInput, true},
				{&out.MLPNormed, hidden, ld.mlpNormed, true},
				{&out.RouterLogits, ld.numExperts, ld.routerBuf, true},
			} {
				if !dl.ok {
					*dl.dst = make([]float32, dl.n)
					continue
				}
				if err := copies.save(dl.dst, dl.n, dl.ptr); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

// Clears recurrent device state.
func (m *ResidentExperts) ResetLoopedStateGPU() error {
	if m == nil || m.r == nil || m.loopedDevice() == nil {
		return fmt.Errorf("looped CUDA device is not initialized")
	}
	r := m.r
	ld := m.loopedDevice()
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 {
		return fmt.Errorf("resident CUDA workspace is closed")
	}
	err := r.withContext(ld.resetLoopedBuffers)
	if err != nil {
		return err
	}
	for i := range ld.slots {
		ld.slots[i].visit = 0
		for j := range ld.slots[i].ringPos {
			ld.slots[i].ringPos[j] = -1
		}
	}
	ld.pos = 0
	ld.blockCount = 0
	ld.countersDirty = false
	ld.verify.epoch++
	return nil
}

// Advances one token on device.
func (m *ResidentExperts) ForwardLoopedTokenGPU(embedRow []float32, computeLogits bool, logitsOut []float32, maxPass int) (int32, error) {
	return m.forwardLoopedTokenInternal(embedRow, computeLogits, logitsOut, maxPass, false)
}

// Prefills one token on device.
func (m *ResidentExperts) PrefillLoopedTokenGPU(embedRow []float32, maxPass int) error {
	_, err := m.forwardLoopedTokenInternal(embedRow, false, nil, maxPass, true)
	return err
}

// Decodes one token greedily.
func (m *ResidentExperts) DecodeGreedyLoopedTokenGPU(embedRow []float32, maxPass int) (int32, error) {
	return m.forwardLoopedTokenInternalSkip(embedRow, false, nil, maxPass, false, 0)
}

// DecodeGreedyLoopedTokenSkipGPU decodes one greedy draft token while skipping
// the specified physical layer indices on pass 0 and post-loop layers (for
// lossless Theseus self-speculative drafting where rollback restores full state).
func (m *ResidentExperts) DecodeGreedyLoopedTokenSkipGPU(embedRow []float32, maxPass int, skipLayers []int) (int32, error) {
	var mask uint64
	for _, li := range skipLayers {
		if li >= 0 && li < 64 {
			mask |= 1 << uint(li)
		}
	}
	return m.forwardLoopedTokenInternalSkip(embedRow, false, nil, maxPass, false, mask)
}

// DecodeTopKLoopedTokenGPU advances one token and returns the compact
// GPU top-k readout (64 IDs/logits plus LogZ and MaxLogit). It uses the
// captured top-k graph when available, the direct GPU top-k kernels
// next, and finally a full-logits host top-k fallback.
func (m *ResidentExperts) DecodeTopKLoopedTokenGPU(embedRow []float32, maxPass int) (backend.LoopedTopKResult, error) {
	if m == nil || m.r == nil || m.loopedDevice() == nil {
		return backend.LoopedTopKResult{}, fmt.Errorf("looped CUDA device is not initialized")
	}
	r := m.r
	ld := m.loopedDevice()
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 {
		return backend.LoopedTopKResult{}, fmt.Errorf("resident CUDA workspace is closed")
	}
	if ld.layersLoaded != ld.numLayers {
		return backend.LoopedTopKResult{}, fmt.Errorf("looped device has %d of %d layers loaded", ld.layersLoaded, ld.numLayers)
	}
	if len(embedRow) != ld.hidden {
		return backend.LoopedTopKResult{}, fmt.Errorf("looped embed row has %d values, want %d", len(embedRow), ld.hidden)
	}
	if m.vocabWeights == 0 {
		return backend.LoopedTopKResult{}, fmt.Errorf("looped token forward requires a loaded Q4 vocabulary head")
	}
	vocabRows := m.vocabRows
	if ld.vocabRows > 0 && ld.vocabRows != vocabRows {
		return backend.LoopedTopKResult{}, fmt.Errorf("looped vocab rows %d do not match vocabulary head %d", ld.vocabRows, vocabRows)
	}
	if vocabRows <= 0 {
		return backend.LoopedTopKResult{}, fmt.Errorf("looped vocab rows %d is invalid", vocabRows)
	}
	effectivePasses := ld.passes
	if maxPass > 0 && maxPass < effectivePasses {
		effectivePasses = maxPass
	}
	if effectivePasses < 1 {
		effectivePasses = 1
	}
	syncEmbed := func() error {
		if ld.devCountersActive() {
			return ld.syncLoopedDevCountersLocked(embedRow)
		}
		return ld.uploadF32(ld.embedBuf, embedRow)
	}
	if ld.canLoopedTopK() {
		handled, err := ld.runLoopedGraphLocked(2, effectivePasses, vocabRows, embedRow)
		if err != nil {
			return backend.LoopedTopKResult{}, err
		}
		if handled {
			ld.advanceHostCountersLocked(effectivePasses, 0)
			res, err := ld.downloadLoopedTopKLocked(vocabRows)
			if err != nil {
				return backend.LoopedTopKResult{}, err
			}
			return *res, nil
		}
		if err := r.withContext(func() error {
			if err := ld.ensureScratchLocked(); err != nil {
				return err
			}
			if err := syncEmbed(); err != nil {
				return err
			}
			if err := ld.forwardLoopedBodyLocked(effectivePasses); err != nil {
				return err
			}
			return ld.forwardLoopedHeadLocked(vocabRows, false, true)
		}); err != nil {
			return backend.LoopedTopKResult{}, err
		}
		if ld.devCountersActive() {
			ld.advanceHostCountersLocked(effectivePasses, 0)
		} else {
			ld.pos++
		}
		res, err := ld.downloadLoopedTopKLocked(vocabRows)
		if err != nil {
			return backend.LoopedTopKResult{}, err
		}
		return *res, nil
	}
	logits := make([]float32, vocabRows)
	if err := r.withContext(func() error {
		if err := ld.ensureScratchLocked(); err != nil {
			return err
		}
		if err := syncEmbed(); err != nil {
			return err
		}
		if err := ld.forwardLoopedBodyLocked(effectivePasses); err != nil {
			return err
		}
		if err := ld.forwardLoopedHeadLocked(vocabRows, true, false); err != nil {
			return err
		}
		return routedCUDAError("download looped logits", r.d.download(unsafe.Pointer(&logits[0]), m.vocabLogits, uintptr(vocabRows*4)))
	}); err != nil {
		return backend.LoopedTopKResult{}, err
	}
	if ld.devCountersActive() {
		ld.advanceHostCountersLocked(effectivePasses, 0)
	} else {
		ld.pos++
	}
	return loopedHostTopK(logits), nil
}

// Optional sm_80+ Tensor Core Q4 batched GEMM hook registered by looped_moe_mma_linux.go.
var loopedQ4TCBatchHook func(r *RoutedQ4, weightQ4, xBatch, dstBatch, bias uint64, rows, cols, batch, accum int) (bool, error)

// launchQ4BatchLocked dispatches batched Q4 GEMM to sm_80+ Tensor Cores when
// batch >= 8 and aligned (unless EOS_LOOPED_NO_TC=1), falling back to
// eos_looped_q4_mmatvec_add otherwise.
func (ld *residentLoopedDevice) launchQ4BatchLocked(weightQ4, xBatch, dstBatch, bias uint64, rows, cols, batch, accum int) error {
	r := ld.model.r
	if loopedQ4TCBatchHook != nil && batch >= 8 {
		used, err := loopedQ4TCBatchHook(r, weightQ4, xBatch, dstBatch, bias, rows, cols, batch, accum)
		if err != nil {
			return err
		}
		if used {
			return nil
		}
	}
	rr, cc, aa := int32(rows), int32(cols), int32(accum)
	return r.gpuLaunch(ld.kQ4MMatvec, (rows+3)/4, batch, 128,
		unsafe.Pointer(&weightQ4), unsafe.Pointer(&xBatch), unsafe.Pointer(&dstBatch),
		unsafe.Pointer(&bias), unsafe.Pointer(&rr), unsafe.Pointer(&cc), unsafe.Pointer(&aa))
}

// PrefillLoopedTokensGPU advances the body once per embed row. When
// graphs are available every row replays the captured body graph inside
// a single context with no per-token downloads; otherwise it falls back
// to per-token direct prefill.
func (m *ResidentExperts) PrefillLoopedTokensGPU(embedRows [][]float32, maxPass int) error {
	_, err := m.loopedGraphRows(embedRows, maxPass, nil)
	if !errors.Is(err, errLoopedGraphFallback) {
		return err
	}
	for _, row := range embedRows {
		if err := m.PrefillLoopedTokenGPU(row, maxPass); err != nil {
			return err
		}
	}
	return nil
}

// The verifier shares the same causal graph loop as prefill. It also saves
// normalized hidden rows for one batched vocabulary projection.
func (m *ResidentExperts) loopedGraphRows(embedRows [][]float32, maxPass int, predictions []int32) (func() error, error) {
	if m == nil || m.r == nil || m.loopedDevice() == nil {
		return nil, fmt.Errorf("looped CUDA device is not initialized")
	}
	if len(embedRows) == 0 {
		return nil, nil
	}
	r := m.r
	ld := m.loopedDevice()
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 {
		return nil, fmt.Errorf("resident CUDA workspace is closed")
	}
	if ld.layersLoaded != ld.numLayers {
		return nil, fmt.Errorf("looped device has %d of %d layers loaded", ld.layersLoaded, ld.numLayers)
	}
	for _, row := range embedRows {
		if len(row) != ld.hidden {
			return nil, fmt.Errorf("looped embed row has %d values, want %d", len(row), ld.hidden)
		}
	}
	effectivePasses := ld.passes
	if maxPass > 0 && maxPass < effectivePasses {
		effectivePasses = maxPass
	}
	if effectivePasses < 1 {
		effectivePasses = 1
	}
	graphOK := ld.devCountersActive() && r.decodeGraphs != nil && ld.graphs != nil && !ld.captureFailed && os.Getenv("EOS_LOOPED_NO_GRAPH") != "1"
	if graphOK {
		mode := 0
		var rewind func() error
		if predictions != nil {
			if ld.kQ4MMatvec == 0 {
				return nil, errLoopedGraphFallback
			}
			if m.vocabWeights == 0 || m.vocabRows <= 0 || (ld.vocabRows > 0 && ld.vocabRows != m.vocabRows) {
				return nil, fmt.Errorf("looped verification requires a matching Q4 vocabulary head")
			}
			mode = 3
			var err error
			rewind, err = m.checkpointLoopedStateLocked(len(embedRows), true)
			if err != nil {
				return nil, err
			}
		}
		err := r.withContext(func() error {
			if err := ld.ensureScratchLocked(); err != nil {
				return err
			}
			// Capture the selected graph once for this
			// (effectivePasses, active adapter) pair and reuse it for
			// every prompt token below.
			key := loopedGraphKey{mode: mode, maxPass: effectivePasses, activeLoRA: ld.active}
			bodyExec, ok := ld.graphs[key]
			if !ok {
				ld.capturing = true
				var capErr error
				bodyExec, capErr = r.decodeGraphs.capture(r, func() error {
					if err := ld.forwardLoopedBodyLocked(effectivePasses); err != nil {
						return err
					}
					if predictions != nil {
						return ld.normalizeLoopedHeadLocked()
					}
					return nil
				})
				ld.capturing = false
				if capErr != nil || bodyExec == 0 {
					if os.Getenv("EOS_LOOPED_GRAPH_DEBUG") == "1" {
						fmt.Fprintf(os.Stderr, "looped graph capture failed (mode=%d passes=%d): err=%v exec=%d\n", mode, effectivePasses, capErr, bodyExec)
					}
					ld.captureFailed = true
					return errLoopedGraphFallback
				}
				ld.graphs[key] = bodyExec
			}
			// Grow the reusable staging buffer to hold every embed row.
			if ld.prefillCap < len(embedRows) || ld.prefillEmbeds == 0 {
				p, err := ld.allocFloats(len(embedRows) * ld.hidden)
				if err != nil {
					return err
				}
				ld.prefillEmbeds = p
				ld.prefillCap = len(embedRows)
			}
			flat := make([]float32, 0, len(embedRows)*ld.hidden)
			for _, row := range embedRows {
				flat = append(flat, row...)
			}
			// One contiguous H2D copy for the whole prompt.
			if err := ld.uploadF32(ld.prefillEmbeds, flat); err != nil {
				return err
			}
			// The same body graph also serves single-token prefill.
			if err := ld.beginLoopedCountersLocked(); err != nil {
				return err
			}
			// copyBytes uses copyAsync on r.launchStream and gpuLaunch
			// launches on r.launchStream, while the graph launches on
			// r.decodeGraphs.stream. Point launchStream at the graph
			// stream for the loop so every enqueue stays on one stream
			// with no sync between tokens.
			r.launchStream = r.decodeGraphs.stream
			defer func() { r.launchStream = 0 }()
			for t := range embedRows {
				if err := ld.copyBytes(ld.embedBuf, ld.prefillEmbeds+uint64(t*ld.hidden*4), ld.hidden*4); err != nil {
					return err
				}
				if err := routedCUDAError("launch looped decode graph", r.decodeGraphs.launch(bodyExec, r.decodeGraphs.stream)); err != nil {
					return err
				}
				if predictions != nil {
					if err := ld.copyFloats(ld.verify.inputs+uint64(t*ld.hidden*4), ld.normBuf, ld.hidden); err != nil {
						return err
					}
				}
				if !ld.kudaAdvancesPosition() {
					if err := ld.incrementLoopedCounter(ld.posDev); err != nil {
						return err
					}
				}
			}
			if predictions != nil {
				if err := ld.predictLoopedRowsLocked(predictions); err != nil {
					return err
				}
			}
			// Mirror the device-advanced counters into host state,
			// once per prefill token.
			for range embedRows {
				ld.advanceHostCountersLocked(effectivePasses, 0)
			}
			return nil
		})
		return rewind, err
	}
	return nil, errLoopedGraphFallback
}

// Advances one token internally.
func (m *ResidentExperts) forwardLoopedTokenInternal(embedRow []float32, computeLogits bool, logitsOut []float32, maxPass int, bodyOnly bool) (nextToken int32, err error) {
	return m.forwardLoopedTokenInternalSkip(embedRow, computeLogits, logitsOut, maxPass, bodyOnly, 0)
}

func (m *ResidentExperts) forwardLoopedTokenInternalSkip(embedRow []float32, computeLogits bool, logitsOut []float32, maxPass int, bodyOnly bool, skipMask uint64) (nextToken int32, err error) {
	if m == nil || m.r == nil || m.loopedDevice() == nil {
		return 0, fmt.Errorf("looped CUDA device is not initialized")
	}
	r := m.r
	ld := m.loopedDevice()
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 {
		return 0, fmt.Errorf("resident CUDA workspace is closed")
	}
	if ld.layersLoaded != ld.numLayers {
		return 0, fmt.Errorf("looped device has %d of %d layers loaded", ld.layersLoaded, ld.numLayers)
	}
	if len(embedRow) != ld.hidden {
		return 0, fmt.Errorf("looped embed row has %d values, want %d", len(embedRow), ld.hidden)
	}
	if m.vocabWeights == 0 {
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
	if skipMask == 0 && !computeLogits && ld.devCountersActive() && r.decodeGraphs != nil && os.Getenv("EOS_LOOPED_NO_GRAPH") != "1" {
		graphMode := 1
		if bodyOnly {
			graphMode = 0
		}
		handled, gerr := ld.runLoopedGraphLocked(graphMode, effectivePasses, vocabRows, embedRow)
		if gerr != nil {
			return 0, gerr
		}
		if handled {
			ld.advanceHostCountersLocked(effectivePasses, 0)
			if bodyOnly {
				return 0, nil
			}
			var tok int32
			if err := r.withContext(func() error {
				return routedCUDAError("download looped token", r.d.download(unsafe.Pointer(&tok), ld.argmaxOut, 4))
			}); err != nil {
				return 0, err
			}
			return tok, nil
		}
	}
	err = r.withContext(func() error {
		if err := ld.ensureScratchLocked(); err != nil {
			return err
		}
		if ld.devCountersActive() {
			if err := ld.syncLoopedDevCountersLocked(embedRow); err != nil {
				return err
			}
		} else if err := ld.uploadF32(ld.embedBuf, embedRow); err != nil {
			return err
		}
		if err := ld.forwardLoopedBodyLockedWithSkip(effectivePasses, skipMask); err != nil {
			return err
		}
		if bodyOnly {
			return nil
		}
		return ld.forwardLoopedHeadLocked(vocabRows, computeLogits, false)
	})
	if err != nil {
		return 0, err
	}
	if ld.devCountersActive() {
		ld.advanceHostCountersLocked(effectivePasses, skipMask)
	}
	if bodyOnly {
		if !ld.devCountersActive() {
			ld.pos++
		}
		return 0, nil
	}
	if computeLogits {
		if err = r.withContext(func() error {
			return routedCUDAError("download looped logits", r.d.download(unsafe.Pointer(&logitsOut[0]), m.vocabLogits, uintptr(vocabRows*4)))
		}); err != nil {
			return 0, err
		}
		nextToken = loopedHostArgmax(logitsOut)
	} else {
		err = r.withContext(func() error {
			if err := ld.launchArgmax(m.vocabLogits, vocabRows); err != nil {
				return err
			}
			return routedCUDAError("download looped token", r.d.download(unsafe.Pointer(&nextToken), ld.argmaxOut, 4))
		})
		if err != nil {
			return 0, err
		}
	}
	if !ld.devCountersActive() {
		ld.pos++
	}
	return nextToken, nil
}

// ForwardLoopedTokenTraceGPU advances one token like ForwardLoopedTokenGPU
// and, when computeLogits is set, returns traced activations. Layers before
// minTraceLogical carry only Input/Output; captureAttnState additionally
// captures pre-conv and KV-cache state. With computeLogits false the layers
// run untraced and the output head (output query, final norm, vocabulary
// projection, softcap) is skipped entirely.
func (m *ResidentExperts) ForwardLoopedTokenTraceGPU(embedRow []float32, computeLogits bool, logitsOut []float32, maxPass int, minTraceLogical int, captureAttnState bool) (*backend.LoopedTokenTraceData, error) {
	if m == nil || m.r == nil || m.loopedDevice() == nil {
		return nil, fmt.Errorf("looped CUDA device is not initialized")
	}
	r := m.r
	ld := m.loopedDevice()
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 {
		return nil, fmt.Errorf("resident CUDA workspace is closed")
	}
	if ld.layersLoaded != ld.numLayers {
		return nil, fmt.Errorf("looped device has %d of %d layers loaded", ld.layersLoaded, ld.numLayers)
	}
	if len(embedRow) != ld.hidden {
		return nil, fmt.Errorf("looped embed row has %d values, want %d", len(embedRow), ld.hidden)
	}
	vocabRows := m.vocabRows
	if computeLogits {
		if m.vocabWeights == 0 {
			return nil, fmt.Errorf("looped token forward requires a loaded Q4 vocabulary head")
		}
		if ld.vocabRows > 0 && ld.vocabRows != vocabRows {
			return nil, fmt.Errorf("looped vocab rows %d do not match vocabulary head %d", ld.vocabRows, vocabRows)
		}
		if len(logitsOut) != vocabRows {
			return nil, fmt.Errorf("looped logits have %d values, want %d", len(logitsOut), vocabRows)
		}
	}
	effectivePasses := ld.passes
	if maxPass > 0 && maxPass < effectivePasses {
		effectivePasses = maxPass
	}
	if effectivePasses < 1 {
		effectivePasses = 1
	}
	trace := &backend.LoopedTokenTraceData{Pos: ld.pos}
	copies := loopedTraceCopies{ld: ld}
	if computeLogits {
		// Pending readbacks retain pointers into the layer array.
		count := ld.numLayers + (effectivePasses-1)*(ld.loopEnd-ld.loopStart)
		trace.Layers = make([]backend.LoopedLayerTraceData, count)
	}
	logicalIdx := 0
	runLayer := func(l, pass int, msgPtr uint64, hasMsg bool) error {
		var out *backend.LoopedLayerTraceData
		captureFull := false
		if computeLogits {
			out = &trace.Layers[logicalIdx]
			captureFull = logicalIdx >= minTraceLogical
		}
		logicalIdx++
		return ld.forwardLayerGPUTrace(l, pass, msgPtr, hasMsg, captureFull, captureAttnState, out, &copies)
	}
	// Traced tokens always use host-counter kernels (their untraced
	// layers also pass out == nil); device counters are resynced from
	// host state at the next device-counter token via countersDirty.
	ld.inTrace = true
	defer func() { ld.inTrace = false }()
	var err error
	err = r.withContext(func() error {
		if err := ld.ensureScratchLocked(); err != nil {
			return err
		}
		if err := ld.uploadF32(ld.embedBuf, embedRow); err != nil {
			return err
		}
		ld.blockCount = 0
		if err := ld.rmsWeighted(ld.embedBuf, ld.embedNorm, ld.hCur, ld.hidden); err != nil {
			return err
		}
		if computeLogits {
			if err := copies.save(&trace.Hidden, ld.hidden, ld.hCur); err != nil {
				return err
			}
		}
		for l := 0; l < ld.loopStart; l++ {
			if err := runLayer(l, 0, 0, false); err != nil {
				return err
			}
		}
		if err := ld.copyFloats(ld.preLoopH, ld.hCur, ld.hidden); err != nil {
			return err
		}
		preLoopBlocks := ld.blockCount
		for l := ld.loopStart; l < ld.loopEnd; l++ {
			if err := runLayer(l, 0, 0, false); err != nil {
				return err
			}
		}
		for pass := 1; pass < effectivePasses; pass++ {
			if err := ld.launchLoopedMessages(preLoopBlocks); err != nil {
				return err
			}
			if err := ld.copyFloats(ld.hCur, ld.preLoopH, ld.hidden); err != nil {
				return err
			}
			ld.blockCount = preLoopBlocks
			for idx, l := 0, ld.loopStart; l < ld.loopEnd; idx, l = idx+1, l+1 {
				var mp uint64
				has := false
				if len(ld.hasMsg) > idx && ld.hasMsg[idx] {
					has = true
					mp = ld.msgsAll + uint64(idx*4*ld.hidden*4)
				}
				if err := runLayer(l, pass, mp, has); err != nil {
					return err
				}
			}
		}
		for l := ld.loopEnd; l < ld.numLayers; l++ {
			if err := runLayer(l, 0, 0, false); err != nil {
				return err
			}
		}
		if !computeLogits {
			return nil
		}
		if ld.hasOutputQuery {
			if err := ld.appendBlockState(ld.hCur, ld.blockCount); err != nil {
				return err
			}
			if err := ld.launchBlockAttnRes(ld.blocks, ld.blockCount+1, ld.outputQuery, ld.finalBuf, 1); err != nil {
				return err
			}
		} else if err := ld.copyFloats(ld.finalBuf, ld.hCur, ld.hidden); err != nil {
			return err
		}
		if err := copies.save(&trace.Final, ld.hidden, ld.finalBuf); err != nil {
			return err
		}
		if err := ld.rmsWeighted(ld.finalBuf, ld.finalNorm, ld.normBuf, ld.hidden); err != nil {
			return err
		}
		if err := copies.save(&trace.Normed, ld.hidden, ld.normBuf); err != nil {
			return err
		}
		if err := copies.flush(); err != nil {
			return err
		}
		if err := ld.launchQ4Matvec(m.vocabWeights, ld.normBuf, m.vocabLogits, vocabRows, ld.hidden, 0); err != nil {
			return err
		}
		if err := ld.applyLoRA(-1, backend.MoETargetVocabHead, ld.normBuf, m.vocabLogits, ld.hidden, vocabRows); err != nil {
			return err
		}
		if ld.finalSoftcap > 0 {
			if err := ld.launchSoftcap(m.vocabLogits, vocabRows, ld.finalSoftcap); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	if computeLogits && vocabRows > 0 {
		if err = r.withContext(func() error {
			return routedCUDAError("download looped logits", r.d.download(unsafe.Pointer(&logitsOut[0]), m.vocabLogits, uintptr(vocabRows*4)))
		}); err != nil {
			return nil, err
		}
	}
	ld.pos++
	ld.countersDirty = true
	return trace, nil
}

func loopedEntryBytes(ld *residentLoopedDevice, s *loopedSlotDev) int {
	if ld.kvFormat == 1 {
		return s.kvDim/2 + s.kvHeads*4 + s.kvDim/2 + s.kvHeads*4
	}
	return 2 * s.kvDim * 4
}

func loopedConvSectionBytes(ld *residentLoopedDevice) int {
	n := 0
	for i := range ld.slots {
		s := &ld.slots[i]
		n += 4 * loopedConvFloats(s.kvDim, s.histS, ld.hidden, s.histC)
	}
	return n
}

// Captures recurrent device state.
func (m *ResidentExperts) SnapshotLoopedStateGPU() (*backend.LoopedMoEStateSnapshot, error) {
	if m == nil || m.r == nil || m.loopedDevice() == nil {
		return nil, fmt.Errorf("looped CUDA device is not initialized")
	}
	r := m.r
	ld := m.loopedDevice()
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 {
		return nil, fmt.Errorf("resident CUDA workspace is closed")
	}
	tails := make([]int, len(ld.slots))
	perVisit := 0
	for i := range ld.slots {
		s := &ld.slots[i]
		tails[i] = min(s.visit, s.maxLen)
		perVisit += loopedEntryBytes(ld, s)
	}
	convBytes := loopedConvSectionBytes(ld)
	entryBytesFor := func() int {
		n := 0
		for i := range ld.slots {
			n += tails[i] * (loopedEntryBytes(ld, &ld.slots[i]) + 8)
		}
		return n
	}
	if est := convBytes + entryBytesFor(); est > loopedSnapshotMaxBytes && perVisit > 0 {
		tailCap := loopedSnapshotMaxBytes / perVisit
		if tailCap < 1 {
			tailCap = 1
		}
		for i := range tails {
			tails[i] = min(tails[i], tailCap)
		}
	}
	var buf bytes.Buffer
	buf.WriteString(loopedSnapshotMagic)
	put := func(v uint32) { _ = binary.Write(&buf, binary.LittleEndian, v) }
	put(loopedSnapshotVersion)
	put(uint32(ld.pos))
	put(uint32(len(ld.slots)))
	put(uint32(ld.kvFormat))
	put(uint32(ld.hidden))
	err := r.withContext(func() error {
		chunk := make([]byte, 0, 4096)
		download := func(dst []byte, src uint64) error {
			if len(dst) == 0 {
				return nil
			}
			return routedCUDAError("download looped snapshot", r.d.download(unsafe.Pointer(&dst[0]), src, uintptr(len(dst))))
		}
		for i := range ld.slots {
			s := &ld.slots[i]
			for _, part := range ld.convBuffers(s) {
				if part.floats <= 0 {
					continue
				}
				chunk = append(chunk[:0], make([]byte, part.floats*4)...)
				if err := download(chunk, part.ptr); err != nil {
					return err
				}
				buf.Write(chunk)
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
					chunk = append(chunk[:0], make([]byte, packed)...)
					if err := download(chunk, s.kCache+uint64(ring*packed)); err != nil {
						return err
					}
					buf.Write(chunk)
					chunk = append(chunk[:0], make([]byte, s.kvHeads*4)...)
					if err := download(chunk, s.kScales+uint64(ring*s.kvHeads*4)); err != nil {
						return err
					}
					buf.Write(chunk)
					chunk = append(chunk[:0], make([]byte, packed)...)
					if err := download(chunk, s.vCache+uint64(ring*packed)); err != nil {
						return err
					}
					buf.Write(chunk)
					chunk = append(chunk[:0], make([]byte, s.kvHeads*4)...)
					if err := download(chunk, s.vScales+uint64(ring*s.kvHeads*4)); err != nil {
						return err
					}
					buf.Write(chunk)
				} else {
					chunk = append(chunk[:0], make([]byte, s.kvDim*4)...)
					if err := download(chunk, s.kCache+uint64(ring*s.kvDim*4)); err != nil {
						return err
					}
					buf.Write(chunk)
					chunk = append(chunk[:0], make([]byte, s.kvDim*4)...)
					if err := download(chunk, s.vCache+uint64(ring*s.kvDim*4)); err != nil {
						return err
					}
					buf.Write(chunk)
				}
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return &backend.LoopedMoEStateSnapshot{Pos: ld.pos, Data: buf.Bytes()}, nil
}

// Restores recurrent device state.
func (m *ResidentExperts) RestoreLoopedStateGPU(snap *backend.LoopedMoEStateSnapshot) error {
	if m == nil || m.r == nil || m.loopedDevice() == nil {
		return fmt.Errorf("looped CUDA device is not initialized")
	}
	if snap == nil {
		return fmt.Errorf("looped snapshot is nil")
	}
	r := m.r
	ld := m.loopedDevice()
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 {
		return fmt.Errorf("resident CUDA workspace is closed")
	}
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
	if string(data[off:off+4]) != loopedSnapshotMagic {
		return fmt.Errorf("looped snapshot has invalid magic")
	}
	off += 4
	ver, err := u32()
	if err != nil {
		return err
	}
	if ver != loopedSnapshotVersion {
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
	if err := need(loopedConvSectionBytes(ld)); err != nil {
		return err
	}
	off += loopedConvSectionBytes(ld)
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
		if err := need(tails[i] * (loopedEntryBytes(ld, &ld.slots[i]) + 8)); err != nil {
			return err
		}
		off += tails[i] * (loopedEntryBytes(ld, &ld.slots[i]) + 8)
	}
	if off != len(data) {
		return fmt.Errorf("looped snapshot has %d trailing bytes", len(data)-off)
	}
	err = r.withContext(func() error {
		coff := convStart
		for i := range ld.slots {
			s := &ld.slots[i]
			for _, part := range ld.convBuffers(s) {
				if part.floats <= 0 {
					continue
				}
				if err := ld.uploadBytes(part.ptr, data[coff:coff+part.floats*4]); err != nil {
					return err
				}
				coff += part.floats * 4
			}
		}
		for i := range ld.slots {
			s := &ld.slots[i]
			if err := ld.zeroSlotKV(s); err != nil {
				return err
			}
			// A bounded snapshot may retain fewer rows than this ring.
			// Match the cleared device positions before replaying its tail.
			for j := range s.ringPos {
				s.ringPos[j] = -1
			}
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
					if err := ld.uploadBytes(s.kCache+uint64(ring*packed), data[eoff:eoff+packed]); err != nil {
						return err
					}
					eoff += packed
					if err := ld.uploadBytes(s.kScales+uint64(ring*s.kvHeads*4), data[eoff:eoff+s.kvHeads*4]); err != nil {
						return err
					}
					eoff += s.kvHeads * 4
					if err := ld.uploadBytes(s.vCache+uint64(ring*packed), data[eoff:eoff+packed]); err != nil {
						return err
					}
					eoff += packed
					if err := ld.uploadBytes(s.vScales+uint64(ring*s.kvHeads*4), data[eoff:eoff+s.kvHeads*4]); err != nil {
						return err
					}
					eoff += s.kvHeads * 4
				} else {
					if err := ld.uploadBytes(s.kCache+uint64(ring*s.kvDim*4), data[eoff:eoff+s.kvDim*4]); err != nil {
						return err
					}
					eoff += s.kvDim * 4
					if err := ld.uploadBytes(s.vCache+uint64(ring*s.kvDim*4), data[eoff:eoff+s.kvDim*4]); err != nil {
						return err
					}
					eoff += s.kvDim * 4
				}
				if err := ld.fillWords(s.posCache+uint64(ring*4), uint32(entryPos), 1); err != nil {
					return err
				}
				s.ringPos[ring] = entryPos
			}
			s.visit = visits[i]
		}
		return nil
	})
	if err != nil {
		return err
	}
	return ld.restoreLoopedCounters(snap.Pos)
}

// The caller holds the workspace lock. Keep graph and host counters in sync.
func (ld *residentLoopedDevice) restoreLoopedCounters(position int) error {
	r := ld.model.r
	ld.verify.epoch++
	ld.pos = position
	ld.blockCount = 0
	if ld.devCountersActive() {
		ld.countersDirty = true
		return r.withContext(ld.uploadLoopedCountersLocked)
	}
	return nil
}
