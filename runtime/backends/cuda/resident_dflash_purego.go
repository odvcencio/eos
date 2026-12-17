//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	_ "embed"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

//go:generate /usr/local/cuda-13.0/bin/nvcc -arch=compute_75 -ptx -O3 recurrent_moe_dflash.cu -o recurrent_moe_dflash.ptx
//go:generate /usr/local/cuda-13.0/bin/nvcc -arch=compute_80 -ptx -O3 recurrent_moe_dflash.cu -o recurrent_moe_dflash_sm80.ptx
//go:embed recurrent_moe_dflash.ptx.gz
var recurrentMoEDFlashPTX []byte

//go:embed recurrent_moe_dflash_sm80.ptx.gz
var recurrentMoEDFlashSM80PTX []byte

const dflashCtxChunk = 64

type residentDFlashMat struct {
	addr        uint64
	scaleAddr   uint64
	rows, cols  int
	globalScale float32
	isQ4        bool
	isNVFP4     bool
}

type residentDFlashLayer struct {
	inputNorm    uint64
	postAttnNorm uint64
	qNorm, kNorm uint64
	attnConvBase uint64
	attnConvProj residentDFlashMat
	mlpConvBase  uint64
	mlpConvProj  residentDFlashMat
	qProj, kProj residentDFlashMat
	vProj, oProj residentDFlashMat
	gateProj     residentDFlashMat
	upProj       residentDFlashMat
	downProj     residentDFlashMat
}

type residentDFlash struct {
	cfg     backend.RecurrentMoEDFlashConfig
	tapSlot []int // target layer index -> tap index [0..numTaps-1], or -1
	invFreq []float32

	tapCopy          uintptr
	tapCompact       uintptr
	fillBlock        uintptr
	bf16B1           uintptr
	bf16B4           uintptr
	bf16B8           uintptr
	bf16TC8          uintptr
	bf16QKVTC8       uintptr
	bf16GateUpSwiGLU uintptr
	q4B8             uintptr
	rmsNorm          uintptr
	groupedConv      uintptr
	convResRMSNorm   uintptr
	kvWriteCtx       uintptr
	qkPrep           uintptr
	attend           uintptr
	swiglu           uintptr
	vocabPackSubset  uintptr
	selectGreedy     uintptr
	hasNVFP4         bool

	fc           residentDFlashMat
	hiddenNorm   uint64
	finalNorm    uint64
	selectorProj residentDFlashMat
	invFreqBuf   uint64 // [headDim/2] f32
	maskEmbedBuf uint64 // [hidden] f32 cached on device
	layers       []residentDFlashLayer

	maskUploaded bool
	cachedMask   []float32

	// Model-level scratch buffers
	maxPrefill    int
	ctrlBuf       uint64 // [4] i32: [0]=blkStartPos, [1]=commitStartPos, [2]=commitTokens, [3]=pad
	anchorBuf     uint64 // [hidden] f32 (contiguous immediately after ctrlBuf!)
	tapBuf        uint64 // [maxPrefill * numTaps * hidden] f32
	ctxBuf        uint64 // [ctxChunk * hidden] f32
	ctxKBuf       uint64 // [ctxChunk * kvDim] f32
	ctxVBuf       uint64 // [ctxChunk * kvDim] f32
	xBuf          uint64 // [maxBlock * hidden] f32
	normBuf       uint64 // [maxBlock * hidden] f32
	convInBuf     uint64 // [maxBlock * hidden] f32
	subOutBuf     uint64 // [maxBlock * hidden] f32
	convDeltaBuf  uint64 // [maxBlock * 2 * taps * numGroups] f32
	qBuf          uint64 // [maxBlock * numHeads * headDim] f32
	kBuf          uint64 // [maxBlock * kvHeads * headDim] f32
	vBuf          uint64 // [maxBlock * kvHeads * headDim] f32
	attnOutBuf    uint64 // [maxBlock * numHeads * headDim] f32
	gateBuf       uint64 // [maxBlock * intermediateSize] f32
	upBuf         uint64 // [maxBlock * intermediateSize] f32
	predOut       uint64 // [maxBlock * hidden] f32
	vocabRounded  uint64 // [maxBlock * hidden] f32
	q4Quantized   uint64 // [maxBlock * maxQ4Cols / 4] u32
	q4InputScales uint64 // [maxBlock * maxQ4Cols / 64] f32
	nvfp4Codes    uint64 // [maxCommit * maxQ4Cols / 8] u32
	nvfp4Scales   uint64 // [maxCommit * maxQ4Cols / 64] u32
	nvfp4Global   uint64 // [maxCommit] f32

	// Optional short-vocab Q4 subset used exclusively for DFlash2 draft readout.
	shortVocabRows    int
	shortVocabWeights uint64
	shortVocabMap     uint64
	shortVocabHost    []int32

	// Optional Pinned UVA BF16 selector codebooks & GPU selector output.
	selVocabSize  int
	selRank       int
	selTopK       int
	selOutputMult float32
	selPredUVA    uint64
	selSuccUVA    uint64
	selOutBuf     uint64 // [16] i32: [0]=actualCount, [1..15]=chosen global token IDs

	// Lazily allocated VocabHead readout scratch (sized once m.vocabRows is known)
	readoutVocabRows int
	logits           uint64 // [maxDraft * vocabRows] f32
	topkPartial      uint64 // [maxDraft * residentVocabTopKBlocks * residentVocabTopKWords] u32
	topkOut          uint64 // [maxDraft * residentVocabTopKWords] u32
	choices          uint64 // [maxDraft * 2] i32

	topk16Partial uint64 // [maxDraft * residentVocabTopK16Blocks * residentVocabTopK16BlockWords] u32
	packedOut     uint64 // contiguous topk16Out + selProjOut for 1-DMA D2H
	topk16Out     uint64 // aliases packedOut[0..]
	selProjOut    uint64 // aliases packedOut[selOffWords..]
	selOffWords   int

	// Reusable host staging slices
	hostCtrlAnchor []uint32
	hostTopK       []uint32
	hostPackedOut  []uint32
	hostSelProj    []float32
	hostPredOut    []float32
}

type residentDFlashSession struct {
	kvBuf        uint64 // contiguous [numLayers * 2 * ringCap * kvDim] fp16
	ringCap      int    // window + residentVerifyLimit guard slots for overlapped commit
	layerKVBytes int    // 2 * ringCap * kvDim * 2
	totalBytes   int
	pos          int
	pendingStart int
	pendingCount int

	commitGraphs         [residentVerifyLimit + 1]uintptr
	draftGraphs          [residentVerifyLimit]uintptr
	draftGraphGPUProj    [residentVerifyLimit]bool
	draftGraphTop16      [residentVerifyLimit]bool
	draftGraphGreedy     [residentVerifyLimit]bool
	draftGraphShortVocab [residentVerifyLimit]int
}

func (r *RoutedQ4) loadDFlashKernels(d *residentDFlash) error {
	if r.dflashModule == 0 {
		if loadPTXGZ(r.d.load, &r.dflashModule, recurrentMoEDFlashSM80PTX) != 0 {
			if err := routedCUDAError("load RecurrentMoE DFlash2 module", loadPTXGZ(r.d.load, &r.dflashModule, recurrentMoEDFlashPTX)); err != nil {
				return err
			}
		}
	}
	for _, k := range []prefillKernel{
		{"eos_rmoe_dflash_tap_copy", &d.tapCopy},
		{"eos_rmoe_dflash_tap_compact_path", &d.tapCompact},
		{"eos_rmoe_dflash_fill_block", &d.fillBlock},
		{"eos_rmoe_dflash_bf16_mm_b1", &d.bf16B1},
		{"eos_rmoe_dflash_bf16_mm_b4", &d.bf16B4},
		{"eos_rmoe_dflash_bf16_mm_b8", &d.bf16B8},
		{"eos_rmoe_dflash_bf16_tc8", &d.bf16TC8},
		{"eos_rmoe_dflash_bf16_qkv_tc8", &d.bf16QKVTC8},
		{"eos_rmoe_dflash_bf16_gate_up_swiglu_tc8", &d.bf16GateUpSwiGLU},
		{"eos_rmoe_dflash_q4_mm_b8", &d.q4B8},
		{"eos_rmoe_dflash_rmsnorm", &d.rmsNorm},
		{"eos_rmoe_dflash_grouped_conv", &d.groupedConv},
		{"eos_rmoe_dflash_conv_res_rmsnorm", &d.convResRMSNorm},
		{"eos_rmoe_dflash_kv_write_ctx", &d.kvWriteCtx},
		{"eos_rmoe_dflash_qk_prep", &d.qkPrep},
		{"eos_rmoe_dflash_attend", &d.attend},
		{"eos_rmoe_dflash_swiglu", &d.swiglu},
		{"eos_rmoe_vocab_pack_subset", &d.vocabPackSubset},
		{"eos_rmoe_dflash_select_greedy", &d.selectGreedy},
	} {
		if err := routedCUDAError(k.name, r.d.function(k.ptr, r.dflashModule, k.name)); err != nil {
			return err
		}
	}
	return nil
}

// LoadRecurrentMoEDFlash uploads a DFlash2 block-diffusion drafter onto the CUDA device.
func (m *ResidentExperts) LoadRecurrentMoEDFlash(w backend.RecurrentMoEDFlashWeights) error {
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 {
		return fmt.Errorf("CUDA RecurrentMoE resident workspace is closed")
	}
	if m.dflash != nil {
		return fmt.Errorf("CUDA RecurrentMoE DFlash2 drafter is already loaded")
	}
	cfg := w.Config
	if cfg.HiddenSize != r.hidden {
		return fmt.Errorf("CUDA DFlash2 hidden_size %d != target %d", cfg.HiddenSize, r.hidden)
	}
	if cfg.NumLayers != len(w.Layers) || cfg.NumLayers < 1 {
		return fmt.Errorf("CUDA DFlash2 layer count mismatch: cfg=%d weights=%d", cfg.NumLayers, len(w.Layers))
	}
	if cfg.HeadDim <= 0 || cfg.HeadDim > 128 || cfg.HeadDim%4 != 0 {
		return fmt.Errorf("CUDA DFlash2 unsupported head_dim %d", cfg.HeadDim)
	}
	if cfg.BlockSize < 2 || cfg.BlockSize > backend.RecurrentMoEMaxDraftTokens+1 {
		return fmt.Errorf("CUDA DFlash2 unsupported block_size %d", cfg.BlockSize)
	}
	if cfg.SlidingWindow <= 0 {
		return fmt.Errorf("CUDA DFlash2 invalid sliding_window %d", cfg.SlidingWindow)
	}
	tapSlot := make([]int, len(m.banks))
	for i := range tapSlot {
		tapSlot[i] = -1
	}
	for idx, layerID := range cfg.TargetLayerIDs {
		// On RecurrentMoE MoE, DFlash2 target layer id L names the output of layer L,
		// captured as attn_hyper_connection.mix at layer L+1 (after optional PLE).
		tapLayer := layerID + 1
		if tapLayer < 0 || tapLayer >= len(m.banks) {
			return fmt.Errorf("CUDA DFlash2 target_layer_id %d (tap layer %d) out of range [0,%d)", layerID, tapLayer, len(m.banks))
		}
		tapSlot[tapLayer] = idx
	}

	d := &residentDFlash{
		cfg:        cfg,
		tapSlot:    tapSlot,
		invFreq:    make([]float32, cfg.HeadDim/2),
		layers:     make([]residentDFlashLayer, cfg.NumLayers),
		cachedMask: make([]float32, cfg.HiddenSize),
	}
	for i := range d.invFreq {
		d.invFreq[i] = float32(math.Pow(cfg.RoPETheta, -float64(2*i)/float64(cfg.HeadDim)))
	}

	type uploadPart struct {
		ptr   *uint64
		data  unsafe.Pointer
		bytes int
	}
	var parts []uploadPart
	totalWeightBytes := 0
	align16 := func(n int) int { return (n + 15) &^ 15 }

	addF32 := func(ptr *uint64, v []float32) error {
		if len(v) == 0 {
			return fmt.Errorf("CUDA DFlash2 empty f32 vector")
		}
		bytes := 4 * len(v)
		parts = append(parts, uploadPart{ptr: ptr, data: unsafe.Pointer(unsafe.SliceData(v)), bytes: bytes})
		totalWeightBytes += align16(bytes)
		return nil
	}
	addMat := func(dst *residentDFlashMat, mat backend.RecurrentMoEDFlashMatrix) error {
		if mat.Rows <= 0 || mat.Cols <= 0 || mat.Cols%8 != 0 {
			return fmt.Errorf("CUDA DFlash2 invalid matrix shape [%d,%d]", mat.Rows, mat.Cols)
		}
		dst.rows = mat.Rows
		dst.cols = mat.Cols
		if mat.IsNVFP4() {
			if !r.hasNVFP4() {
				return fmt.Errorf("CUDA DFlash2 NVFP4 requires Blackwell sm_120+ (device sm_%d%d)", r.smMajor, r.smMinor)
			}
			if mat.Cols%64 != 0 ||
				len(mat.NVFP4.Codes) != mat.Rows*(mat.Cols/2) ||
				len(mat.NVFP4.Scales) != mat.Rows*(mat.Cols/backend.NVFP4GroupSize) {
				return fmt.Errorf("CUDA DFlash2 invalid NVFP4 matrix [%d,%d]", mat.Rows, mat.Cols)
			}
			dst.isNVFP4 = true
			dst.globalScale = mat.NVFP4.GlobalScale
			d.hasNVFP4 = true
			codeBytes := len(mat.NVFP4.Codes)
			scaleBytes := len(mat.NVFP4.Scales)
			parts = append(parts,
				uploadPart{ptr: &dst.addr, data: unsafe.Pointer(unsafe.SliceData(mat.NVFP4.Codes)), bytes: codeBytes},
				uploadPart{ptr: &dst.scaleAddr, data: unsafe.Pointer(unsafe.SliceData(mat.NVFP4.Scales)), bytes: scaleBytes},
			)
			totalWeightBytes += align16(codeBytes) + align16(scaleBytes)
			return nil
		}
		if mat.IsQ4() {
			if mat.Cols%backend.RoutedQ4GroupSize != 0 ||
				len(mat.Q4.Codes) != mat.Rows*(mat.Cols/2) ||
				len(mat.Q4.Scales) != mat.Rows*(mat.Cols/backend.RoutedQ4GroupSize) {
				return fmt.Errorf("CUDA DFlash2 invalid Q4 matrix [%d,%d]", mat.Rows, mat.Cols)
			}
			dst.isQ4 = true
			// Codes immediately followed by scales (exact layout expected by eos_rmoe_dflash_q4_mm_b8 / TC8).
			codeBytes := len(mat.Q4.Codes)
			scaleBytes := 4 * len(mat.Q4.Scales)
			parts = append(parts,
				uploadPart{ptr: &dst.addr, data: unsafe.Pointer(unsafe.SliceData(mat.Q4.Codes)), bytes: codeBytes},
				uploadPart{ptr: nil, data: unsafe.Pointer(unsafe.SliceData(mat.Q4.Scales)), bytes: scaleBytes},
			)
			totalWeightBytes += align16(codeBytes + scaleBytes)
			return nil
		}
		if len(mat.BF16) != 2*mat.Rows*mat.Cols {
			return fmt.Errorf("CUDA DFlash2 invalid BF16 matrix [%d,%d]: got %d bytes", mat.Rows, mat.Cols, len(mat.BF16))
		}
		dst.isQ4 = false
		bytes := len(mat.BF16)
		parts = append(parts, uploadPart{ptr: &dst.addr, data: unsafe.Pointer(unsafe.SliceData(mat.BF16)), bytes: bytes})
		totalWeightBytes += align16(bytes)
		return nil
	}

	if err := addMat(&d.fc, w.FC); err != nil {
		return err
	}
	if err := addF32(&d.hiddenNorm, w.HiddenNorm); err != nil {
		return err
	}
	if err := addF32(&d.finalNorm, w.FinalNorm); err != nil {
		return err
	}
	if err := addF32(&d.invFreqBuf, d.invFreq); err != nil {
		return err
	}
	if w.SelectorHiddenProj.Rows > 0 && w.SelectorHiddenProj.Cols == cfg.HiddenSize &&
		(len(w.SelectorHiddenProj.BF16) > 0 || w.SelectorHiddenProj.IsQ4() || w.SelectorHiddenProj.IsNVFP4()) {
		if err := addMat(&d.selectorProj, w.SelectorHiddenProj); err != nil {
			return err
		}
	}
	for l, src := range w.Layers {
		dst := &d.layers[l]
		for _, fn := range []func() error{
			func() error { return addF32(&dst.inputNorm, src.InputNorm) },
			func() error { return addF32(&dst.postAttnNorm, src.PostAttnNorm) },
			func() error { return addF32(&dst.qNorm, src.QNorm) },
			func() error { return addF32(&dst.kNorm, src.KNorm) },
			func() error { return addMat(&dst.qProj, src.QProj) },
			func() error { return addMat(&dst.kProj, src.KProj) },
			func() error { return addMat(&dst.vProj, src.VProj) },
			func() error { return addMat(&dst.oProj, src.OProj) },
			func() error { return addMat(&dst.gateProj, src.GateProj) },
			func() error { return addMat(&dst.upProj, src.UpProj) },
			func() error { return addMat(&dst.downProj, src.DownProj) },
		} {
			if err := fn(); err != nil {
				return err
			}
		}
		if cfg.ConvKernelSize > 0 {
			for _, fn := range []func() error{
				func() error { return addF32(&dst.attnConvBase, src.AttnConvBase) },
				func() error { return addMat(&dst.attnConvProj, src.AttnConvProj) },
				func() error { return addF32(&dst.mlpConvBase, src.MLPConvBase) },
				func() error { return addMat(&dst.mlpConvProj, src.MLPConvProj) },
			} {
				if err := fn(); err != nil {
					return err
				}
			}
		}
	}

	maxP := dflashCtxChunk
	if m.prefill != nil && m.prefill.tokens > maxP {
		maxP = m.prefill.tokens
	}
	d.maxPrefill = maxP
	maxBlk := backend.RecurrentMoEMaxDraftTokens + 1
	numTaps := len(cfg.TargetLayerIDs)
	qDim := cfg.NumHeads * cfg.HeadDim
	kvDim := cfg.NumKVHeads * cfg.HeadDim
	convDeltaDim := 1
	if cfg.ConvKernelSize > 0 {
		convDeltaDim = 2 * cfg.ConvKernelSize * (cfg.HiddenSize / cfg.ConvGroupSize)
	}
	maxQ4Cols := max(cfg.HiddenSize, max(cfg.IntermediateSize, max(qDim, numTaps*cfg.HiddenSize)))
	top16OutWordsAligned := ((maxBlk * residentVocabTopK16OutWords) + 3) &^ 3
	d.selOffWords = top16OutWordsAligned

	return r.withContext(func() (err error) {
		startAlloc := len(r.allocations)
		defer func() {
			if err != nil {
				for _, addr := range r.allocations[startAlloc:] {
					err = errors.Join(err, routedCUDAError("free incomplete CUDA DFlash2 buffers", r.d.free(addr)))
				}
				r.allocations = r.allocations[:startAlloc]
			}
		}()

		if err = r.loadDFlashKernels(d); err != nil {
			return err
		}
		if d.hasNVFP4 {
			if err = r.ensureNVFP4Kernels(); err != nil {
				return err
			}
		}

		// Upload all DFlash2 weights into one contiguous 16-byte aligned slab.
		var weightSlab uint64
		if err = r.allocate(&weightSlab, totalWeightBytes, false); err != nil {
			return err
		}
		addr := weightSlab
		for i := 0; i < len(parts); i++ {
			p := parts[i]
			if p.ptr != nil {
				*p.ptr = addr
			}
			if err = routedCUDAError("upload CUDA DFlash2 weights", r.d.upload(addr, p.data, uintptr(p.bytes))); err != nil {
				return err
			}
			// Keep Q4 scales immediately contiguous after Q4 codes (no gap between ptr!=nil codes and ptr==nil scales).
			if i+1 < len(parts) && parts[i+1].ptr == nil {
				next := parts[i+1]
				if err = routedCUDAError("upload CUDA DFlash2 Q4 scales", r.d.upload(addr+uint64(p.bytes), next.data, uintptr(next.bytes))); err != nil {
					return err
				}
				addr += uint64(align16(p.bytes + next.bytes))
				i++
				continue
			}
			addr += uint64(align16(p.bytes))
		}

		// Allocate scratch workspace. Keep ctrlBuf[0..7] + anchorBuf contiguous for 1-DMA H2D,
		// and packedOut contiguous for 1-DMA D2H.
		scratch := []prefillBuffer{
			{&d.ctrlBuf, 8 + cfg.HiddenSize},
			{&d.maskEmbedBuf, cfg.HiddenSize},
			{&d.tapBuf, maxP * numTaps * cfg.HiddenSize},
			{&d.ctxBuf, dflashCtxChunk * cfg.HiddenSize},
			{&d.ctxKBuf, dflashCtxChunk * kvDim},
			{&d.ctxVBuf, dflashCtxChunk * kvDim},
			{&d.xBuf, maxBlk * cfg.HiddenSize},
			{&d.normBuf, maxBlk * cfg.HiddenSize},
			{&d.convInBuf, maxBlk * cfg.HiddenSize},
			{&d.subOutBuf, maxBlk * cfg.HiddenSize},
			{&d.convDeltaBuf, maxBlk * convDeltaDim},
			{&d.qBuf, maxBlk * qDim},
			{&d.kBuf, maxBlk * kvDim},
			{&d.vBuf, maxBlk * kvDim},
			{&d.attnOutBuf, maxBlk * qDim},
			{&d.gateBuf, maxBlk * cfg.IntermediateSize},
			{&d.upBuf, maxBlk * cfg.IntermediateSize},
			{&d.predOut, maxBlk * cfg.HiddenSize},
			{&d.vocabRounded, maxBlk * cfg.HiddenSize},
			{&d.q4Quantized, maxBlk * maxQ4Cols / 4},
			{&d.q4InputScales, maxBlk * maxQ4Cols / backend.RoutedQ4GroupSize},
			{&d.packedOut, top16OutWordsAligned + maxBlk*max(1, cfg.SelectorRank)},
			{&d.selOutBuf, 16},
		}
		if d.hasNVFP4 {
			maxNVBatch := max(maxBlk, dflashCtxChunk)
			scratch = append(scratch,
				prefillBuffer{&d.nvfp4Codes, (maxNVBatch*maxQ4Cols + 7) / 8},
				prefillBuffer{&d.nvfp4Scales, (maxNVBatch*maxQ4Cols + 63) / 64},
				prefillBuffer{&d.nvfp4Global, maxNVBatch},
			)
		}
		if err = r.allocatePrefillBuffers(scratch...); err != nil {
			return err
		}
		d.anchorBuf = d.ctrlBuf + 32
		d.topk16Out = d.packedOut
		d.selProjOut = d.packedOut + uint64(4*d.selOffWords)

		d.hostCtrlAnchor = make([]uint32, 8+cfg.HiddenSize)
		d.hostTopK = make([]uint32, maxBlk*residentVocabTopKWords)
		d.hostPackedOut = make([]uint32, top16OutWordsAligned+maxBlk*max(1, cfg.SelectorRank))
		d.hostSelProj = make([]float32, maxBlk*max(1, cfg.SelectorRank))
		d.hostPredOut = make([]float32, maxBlk*cfg.HiddenSize)

		r.stats.ResidentMTPBytes += uint64(totalWeightBytes)
		m.dflash = d
		return nil
	})
}

// EnableDFlashShortVocab packs a frequency-sorted Q4 subset of the target
// VocabHead onto GPU solely for DFlash2 draft token selection (keeping the
// target verification VocabHead 100% lossless over the full vocabulary).
func (m *ResidentExperts) EnableDFlashShortVocab(rowIDs []int32) error {
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	d := m.dflash
	if r.lib == 0 || d == nil || m.vocabWeights == 0 || m.vocabRows <= 0 {
		return fmt.Errorf("CUDA DFlash2 short vocab requires loaded DFlash2 and Q4 VocabHead")
	}
	subRows := len(rowIDs)
	if subRows < 1 || subRows > m.vocabRows || r.hidden%backend.RoutedQ4GroupSize != 0 {
		return fmt.Errorf("CUDA DFlash2 invalid short vocab count %d (vocab=%d)", subRows, m.vocabRows)
	}
	for i, id := range rowIDs {
		if id < 0 || int(id) >= m.vocabRows {
			return fmt.Errorf("CUDA DFlash2 short vocab rowID[%d]=%d out of [0,%d)", i, id, m.vocabRows)
		}
	}
	weightBytes := subRows * (r.hidden/2 + (r.hidden/backend.RoutedQ4GroupSize)*4)
	mapBytes := 4 * subRows
	return r.withContext(func() (err error) {
		var weightsDev, mapDev uint64
		if err = r.allocate(&weightsDev, weightBytes, true); err != nil {
			return err
		}
		if err = r.allocate(&mapDev, mapBytes, true); err != nil {
			return err
		}
		if err = routedCUDAError("upload DFlash2 short vocab map", r.d.upload(mapDev, unsafe.Pointer(&rowIDs[0]), uintptr(mapBytes))); err != nil {
			return err
		}
		sr, fr, cols := int32(subRows), int32(m.vocabRows), int32(r.hidden)
		if err = r.gpuLaunch(d.vocabPackSubset, subRows, 1, 256,
			unsafe.Pointer(&m.vocabWeights), unsafe.Pointer(&weightsDev), unsafe.Pointer(&mapDev),
			unsafe.Pointer(&sr), unsafe.Pointer(&fr), unsafe.Pointer(&cols)); err != nil {
			return err
		}
		d.shortVocabWeights = weightsDev
		d.shortVocabMap = mapDev
		d.shortVocabRows = subRows
		d.shortVocabHost = slices.Clone(rowIDs)
		return nil
	})
}

// LoadRecurrentMoEDFlashSelectorCodebooks pins the BF16 predecessor and successor
// codebooks in host UVA memory (0 VRAM cost) so DFlash2 candidate path
// selection runs completely inside the GPU draft graph.
func (m *ResidentExperts) LoadRecurrentMoEDFlashSelectorCodebooks(vocabSize, rank, topK int, outputMult float32, predBF16, succBF16 []byte) error {
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	d := m.dflash
	if r.lib == 0 || d == nil {
		return fmt.Errorf("CUDA DFlash2 GPU selector requires loaded DFlash2")
	}
	if vocabSize < 1 || rank < 1 || rank > 1024 || topK < 1 || topK > 64 {
		return fmt.Errorf("CUDA DFlash2 invalid selector geometry vocab=%d rank=%d topK=%d", vocabSize, rank, topK)
	}
	wantBytes := vocabSize * rank * 2
	if len(predBF16) != wantBytes || len(succBF16) != wantBytes {
		return fmt.Errorf("CUDA DFlash2 selector codebook bytes mismatch: got (%d,%d) want %d", len(predBF16), len(succBF16), wantBytes)
	}
	if outputMult == 0 {
		outputMult = 1.0
	}
	return r.withContext(func() error {
		var hPred, hSucc unsafe.Pointer
		var dPred, dSucc uint64
		if err := r.allocatePinnedUVA(&hPred, &dPred, wantBytes); err != nil {
			return err
		}
		if err := r.allocatePinnedUVA(&hSucc, &dSucc, wantBytes); err != nil {
			return err
		}
		copy(unsafe.Slice((*byte)(hPred), wantBytes), predBF16)
		copy(unsafe.Slice((*byte)(hSucc), wantBytes), succBF16)
		d.selVocabSize = vocabSize
		d.selRank = rank
		d.selTopK = topK
		d.selOutputMult = outputMult
		d.selPredUVA = dPred
		d.selSuccUVA = dSucc
		return nil
	})
}

func (m *ResidentExperts) ensureDFlashReadoutLocked() error {
	d := m.dflash
	r := m.r
	if m.vocabWeights == 0 || m.vocabRows <= 0 {
		return fmt.Errorf("CUDA DFlash2 requires resident Q4 VocabHead")
	}
	if m.vocabRound == 0 || m.vocabShort == 0 {
		if err := r.loadPrefillKernels(
			prefillKernel{"eos_rmoe_vocab_round_input", &m.vocabRound},
			prefillKernel{"eos_rmoe_vocab_matvec_short", &m.vocabShort},
			prefillKernel{"eos_rmoe_vocab_matvec_pair", &m.vocabPair},
			prefillKernel{"eos_rmoe_vocab_matvec_triple", &m.vocabTriple},
			prefillKernel{"eos_rmoe_vocab_matvec_quad", &m.vocabQuad},
		); err != nil {
			return err
		}
	}
	if d.readoutVocabRows == m.vocabRows && d.topk16Partial != 0 {
		return nil
	}
	readoutCap := max(max(1, d.cfg.BlockSize-1), backend.RecurrentMoEMaxDraftTokens+1)
	if err := r.allocatePrefillBuffers(
		prefillBuffer{&d.logits, readoutCap * m.vocabRows},
		prefillBuffer{&d.topkPartial, readoutCap * residentVocabTopKBlocks * residentVocabTopKWords},
		prefillBuffer{&d.topkOut, readoutCap * residentVocabTopKWords},
		prefillBuffer{&d.choices, readoutCap * 2},
		prefillBuffer{&d.topk16Partial, readoutCap * residentVocabTopK16Blocks * residentVocabTopK16BlockWords},
	); err != nil {
		return err
	}
	d.readoutVocabRows = m.vocabRows
	return nil
}

func (s *deltaNetDecodeSession) indexedPosition() int {
	if s.indexed != nil {
		for _, kv := range s.indexed.layers {
			if kv.keys != 0 {
				return kv.position
			}
		}
	}
	if s.dflash != nil {
		return s.dflash.pos + s.dflash.pendingCount
	}
	return 0
}

func (m *ResidentExperts) allocDFlashSessionLocked(pos int) (*residentDFlashSession, error) {
	d := m.dflash
	r := m.r
	if d == nil {
		return nil, nil
	}
	kvDim := d.cfg.NumKVHeads * d.cfg.HeadDim
	ringCap := d.cfg.SlidingWindow + residentVerifyLimit
	layerKVBytes := 2 * ringCap * kvDim * 2 // FP16 K+V planes (+ guard slots)
	totalBytes := d.cfg.NumLayers * layerKVBytes
	var kvBuf uint64
	if err := routedCUDAError("allocate CUDA DFlash2 ring KV", r.d.alloc(&kvBuf, uintptr(totalBytes))); err != nil {
		return nil, err
	}
	if err := routedCUDAError("zero CUDA DFlash2 ring KV", r.d.memset32(kvBuf, 0, uintptr(totalBytes/4))); err != nil {
		return nil, errors.Join(err, routedCUDAError("free incomplete CUDA DFlash2 ring KV", r.d.free(kvBuf)))
	}
	r.allocations = append(r.allocations, kvBuf)
	r.stats.TotalDeviceBufferBytes += uint64(totalBytes)
	return &residentDFlashSession{
		kvBuf:        kvBuf,
		ringCap:      ringCap,
		layerKVBytes: layerKVBytes,
		totalBytes:   totalBytes,
		pos:          pos,
	}, nil
}

// StartResidentDFlash initializes the session's sliding-window DFlash2 ring KV buffer.
func (s *deltaNetDecodeSession) StartResidentDFlash() (bool, error) {
	m := s.model
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 || s.failed || m.dflash == nil {
		return false, nil
	}
	if s.dflash != nil {
		return true, nil
	}
	err := r.withContext(func() error {
		df, err := m.allocDFlashSessionLocked(s.indexedPosition())
		if err != nil {
			return err
		}
		// If any decode/draft graphs were captured prior to StartResidentDFlash, release them
		// so they re-capture with eos_rmoe_dflash_tap_copy included.
		if r.decodeGraphs != nil {
			if s.draft != nil {
				for n := range s.draft.graphs {
					if s.draft.graphs[n] != 0 {
						if relErr := r.decodeGraphs.release(s.draft.graphs[n]); relErr != nil {
							return relErr
						}
						s.draft.graphs[n] = 0
					}
				}
				for n := range s.draft.shadowGraphs {
					if s.draft.shadowGraphs[n] != 0 {
						if relErr := r.decodeGraphs.release(s.draft.shadowGraphs[n]); relErr != nil {
							return relErr
						}
						s.draft.shadowGraphs[n] = 0
					}
				}
				if s.draft.pingPongGraph != 0 {
					if relErr := r.decodeGraphs.release(s.draft.pingPongGraph); relErr != nil {
						return relErr
					}
					s.draft.pingPongGraph = 0
				}
			}
			if s.routed != nil {
				for mode := range s.routed.graphExec {
					if s.routed.graphExec[mode] != 0 {
						if relErr := r.decodeGraphs.release(s.routed.graphExec[mode]); relErr != nil {
							return relErr
						}
						s.routed.graphExec[mode] = 0
					}
				}
			}
		}
		s.dflash = df
		return nil
	})
	if err != nil {
		return false, err
	}
	return true, nil
}

func (s *deltaNetDecodeSession) releaseDFlashGraphs() error {
	df := s.dflash
	r := s.model.r
	if df == nil || r.decodeGraphs == nil {
		return nil
	}
	var err error
	for i := range df.commitGraphs {
		if df.commitGraphs[i] != 0 {
			err = errors.Join(err, r.decodeGraphs.release(df.commitGraphs[i]))
			df.commitGraphs[i] = 0
		}
	}
	for i := range df.draftGraphs {
		if df.draftGraphs[i] != 0 {
			err = errors.Join(err, r.decodeGraphs.release(df.draftGraphs[i]))
			df.draftGraphs[i] = 0
		}
	}
	return err
}

func (s *deltaNetDecodeSession) closeResidentDFlash() error {
	if s.dflash == nil {
		return nil
	}
	m := s.model
	if m.pendingDFlash == s {
		m.pendingDFlash = nil
	}
	err := s.releaseDFlashGraphs()
	kvBuf := s.dflash.kvBuf
	totalBytes := s.dflash.totalBytes
	s.dflash = nil
	if kvBuf == 0 {
		return err
	}
	return errors.Join(err, m.r.freePrefillBuffer(kvBuf, totalBytes))
}

func (m *ResidentExperts) enqueueDFlashTapCopyLocked(layer, tokens int, mixed uint64) error {
	d := m.dflash
	if d == nil {
		return nil
	}
	tapIdx := d.tapSlot[layer]
	if tapIdx < 0 {
		return nil
	}
	r := m.r
	hidden := int32(d.cfg.HiddenSize)
	numTaps := int32(len(d.cfg.TargetLayerIDs))
	tIdx := int32(tapIdx)
	batch := int32(tokens)
	return r.gpuLaunch(d.tapCopy, (int(hidden)+255)/256, tokens, 256,
		unsafe.Pointer(&mixed), unsafe.Pointer(&d.tapBuf),
		unsafe.Pointer(&hidden), unsafe.Pointer(&numTaps), unsafe.Pointer(&tIdx), unsafe.Pointer(&batch))
}

func (m *ResidentExperts) enqueueDFlashTapCompactPathLocked(packedNodes uint64, committed int) error {
	d := m.dflash
	if d == nil || d.tapCompact == 0 || committed <= 1 {
		return nil
	}
	r := m.r
	tapFloats := int32(len(d.cfg.TargetLayerIDs) * d.cfg.HiddenSize)
	cnt := int32(committed)
	return r.gpuLaunch(d.tapCompact, (int(tapFloats)+255)/256, 1, 256,
		unsafe.Pointer(&d.tapBuf), unsafe.Pointer(&packedNodes), unsafe.Pointer(&tapFloats), unsafe.Pointer(&cnt))
}

func (m *ResidentExperts) canDFlashQ4TC8Locked(mat residentDFlashMat, tokens int) bool {
	return mat.isQ4 && m.delta != nil && m.delta.projectTC8 != 0 &&
		tokens >= 2 && tokens <= 8 && mat.cols%64 == 0 && mat.addr&7 == 0 && m.dflash.q4Quantized&15 == 0
}

func (m *ResidentExperts) quantizeDFlashQ4Locked(inAddr uint64, cols, tokens int) error {
	d := m.dflash
	r := m.r
	col32 := int32(cols)
	return r.gpuLaunch(m.delta.quantize, cols/backend.RoutedQ4GroupSize, tokens, 32,
		unsafe.Pointer(&inAddr), unsafe.Pointer(&d.q4Quantized), unsafe.Pointer(&d.q4InputScales), unsafe.Pointer(&col32))
}

func (m *ResidentExperts) enqueueDFlashQ4TC8PreQuantizedLocked(mat residentDFlashMat, outAddr uint64, tokens int) error {
	d := m.dflash
	r := m.r
	rows, cols, toks := int32(mat.rows), int32(mat.cols), int32(tokens)
	return r.gpuLaunch(m.delta.projectTC8, (mat.rows+15)/16, (tokens+7)/8, 128,
		unsafe.Pointer(&mat.addr), unsafe.Pointer(&d.q4Quantized), unsafe.Pointer(&d.q4InputScales),
		unsafe.Pointer(&outAddr), unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&toks))
}

func (m *ResidentExperts) quantizeDFlashNVFP4Locked(inAddr uint64, cols, tokens int) error {
	d := m.dflash
	r := m.r
	col32 := int32(cols)
	return r.gpuLaunch(r.nvfp4Quantize, 1, tokens, 256,
		unsafe.Pointer(&inAddr), unsafe.Pointer(&d.nvfp4Codes), unsafe.Pointer(&d.nvfp4Scales),
		unsafe.Pointer(&d.nvfp4Global), unsafe.Pointer(&col32))
}

func (m *ResidentExperts) enqueueDFlashNVFP4GEMMPreQuantizedLocked(mat residentDFlashMat, outAddr uint64, tokens int) error {
	d := m.dflash
	r := m.r
	rows, cols, toks, gs := int32(mat.rows), int32(mat.cols), int32(tokens), mat.globalScale
	return r.gpuLaunch(r.nvfp4GEMM, (mat.rows+15)/16, (tokens+7)/8, 128,
		unsafe.Pointer(&mat.addr), unsafe.Pointer(&mat.scaleAddr), unsafe.Pointer(&gs),
		unsafe.Pointer(&d.nvfp4Codes), unsafe.Pointer(&d.nvfp4Scales), unsafe.Pointer(&d.nvfp4Global),
		unsafe.Pointer(&outAddr), unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&toks))
}

func (m *ResidentExperts) enqueueDFlashMatMulLocked(mat residentDFlashMat, inAddr, outAddr uint64, tokens int) error {
	d := m.dflash
	r := m.r
	rows, cols, toks := int32(mat.rows), int32(mat.cols), int32(tokens)
	gx := (mat.rows + 3) / 4
	if mat.isNVFP4 {
		if mat.cols%64 != 0 || d.nvfp4Codes == 0 || r.nvfp4Quantize == 0 {
			return fmt.Errorf("CUDA DFlash2 NVFP4 matrix [%d,%d] cannot run (cols%%64=%d)", mat.rows, mat.cols, mat.cols%64)
		}
		if err := m.quantizeDFlashNVFP4Locked(inAddr, mat.cols, tokens); err != nil {
			return err
		}
		return m.enqueueDFlashNVFP4GEMMPreQuantizedLocked(mat, outAddr, tokens)
	}
	if mat.isQ4 {
		if m.canDFlashQ4TC8Locked(mat, tokens) {
			if err := m.quantizeDFlashQ4Locked(inAddr, mat.cols, tokens); err != nil {
				return err
			}
			return m.enqueueDFlashQ4TC8PreQuantizedLocked(mat, outAddr, tokens)
		}
		gy := (tokens + 7) / 8
		return r.gpuLaunch(d.q4B8, gx, gy, 128,
			unsafe.Pointer(&mat.addr), unsafe.Pointer(&inAddr), unsafe.Pointer(&outAddr),
			unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&toks))
	}
	if tokens >= 2 && tokens <= 8 && mat.cols%16 == 0 && d.bf16TC8 != 0 {
		return r.gpuLaunch(d.bf16TC8, (mat.rows+15)/16, (tokens+7)/8, 128,
			unsafe.Pointer(&mat.addr), unsafe.Pointer(&inAddr), unsafe.Pointer(&outAddr),
			unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&toks))
	}
	switch {
	case tokens == 1:
		return r.gpuLaunch(d.bf16B1, gx, 1, 128,
			unsafe.Pointer(&mat.addr), unsafe.Pointer(&inAddr), unsafe.Pointer(&outAddr),
			unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&toks))
	case tokens <= 4:
		return r.gpuLaunch(d.bf16B4, gx, 1, 128,
			unsafe.Pointer(&mat.addr), unsafe.Pointer(&inAddr), unsafe.Pointer(&outAddr),
			unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&toks))
	default:
		gy := (tokens + 7) / 8
		return r.gpuLaunch(d.bf16B8, gx, gy, 128,
			unsafe.Pointer(&mat.addr), unsafe.Pointer(&inAddr), unsafe.Pointer(&outAddr),
			unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&toks))
	}
}

// enqueueDFlashCommitContextLocked launches context-commit kernels using ctrlBuf[ctrlIdx] and ctrlBuf[2].
func (m *ResidentExperts) enqueueDFlashCommitContextLocked(s *deltaNetDecodeSession, tapOff, chunk, ctrlIdx int) error {
	d := m.dflash
	df := s.dflash
	r := m.r
	cfg := d.cfg
	numTaps := len(cfg.TargetLayerIDs)
	tapStrideBytes := uint64(4 * numTaps * cfg.HiddenSize)
	cols := int32(cfg.HiddenSize)
	hasAdd := int32(0)
	eps := cfg.RMSNormEps
	kvHeads := int32(cfg.NumKVHeads)
	headDim := int32(cfg.HeadDim)
	ringCap := int32(df.ringCap)
	if ringCap <= 0 {
		ringCap = int32(cfg.SlidingWindow)
	}
	cIdx := int32(ctrlIdx)

	// 1. ctx = hidden_norm(tapBuf[tapOff:tapOff+chunk] @ fc^T)
	tapAddr := d.tapBuf + uint64(tapOff)*tapStrideBytes
	if err := m.enqueueDFlashMatMulLocked(d.fc, tapAddr, d.ctxBuf, chunk); err != nil {
		return err
	}
	if err := r.gpuLaunch(d.rmsNorm, 1, chunk, 256,
		unsafe.Pointer(&d.ctxBuf), unsafe.Pointer(&d.ctxBuf), unsafe.Pointer(&d.hiddenNorm), unsafe.Pointer(&d.ctxBuf),
		unsafe.Pointer(&cols), unsafe.Pointer(&hasAdd), unsafe.Pointer(&eps)); err != nil {
		return err
	}

	// 2. For each draft layer, project K & V and write FP16 (K, V) into sliding ring KV.
	for l := range cfg.NumLayers {
		lw := &d.layers[l]
		if lw.kProj.isNVFP4 && lw.vProj.isNVFP4 && d.nvfp4Codes != 0 {
			if err := m.quantizeDFlashNVFP4Locked(d.ctxBuf, cfg.HiddenSize, chunk); err != nil {
				return err
			}
			if err := m.enqueueDFlashNVFP4GEMMPreQuantizedLocked(lw.kProj, d.ctxKBuf, chunk); err != nil {
				return err
			}
			if err := m.enqueueDFlashNVFP4GEMMPreQuantizedLocked(lw.vProj, d.ctxVBuf, chunk); err != nil {
				return err
			}
		} else if m.canDFlashQ4TC8Locked(lw.kProj, chunk) && m.canDFlashQ4TC8Locked(lw.vProj, chunk) {
			if err := m.quantizeDFlashQ4Locked(d.ctxBuf, cfg.HiddenSize, chunk); err != nil {
				return err
			}
			if err := m.enqueueDFlashQ4TC8PreQuantizedLocked(lw.kProj, d.ctxKBuf, chunk); err != nil {
				return err
			}
			if err := m.enqueueDFlashQ4TC8PreQuantizedLocked(lw.vProj, d.ctxVBuf, chunk); err != nil {
				return err
			}
		} else {
			if err := m.enqueueDFlashMatMulLocked(lw.kProj, d.ctxBuf, d.ctxKBuf, chunk); err != nil {
				return err
			}
			if err := m.enqueueDFlashMatMulLocked(lw.vProj, d.ctxBuf, d.ctxVBuf, chunk); err != nil {
				return err
			}
		}
		layerKV := df.kvBuf + uint64(l*df.layerKVBytes)
		if err := r.gpuLaunch(d.kvWriteCtx, cfg.NumKVHeads, chunk, 128,
			unsafe.Pointer(&d.ctxKBuf), unsafe.Pointer(&d.ctxVBuf), unsafe.Pointer(&lw.kNorm),
			unsafe.Pointer(&d.invFreqBuf), unsafe.Pointer(&d.ctrlBuf), unsafe.Pointer(&cIdx), unsafe.Pointer(&layerKV),
			unsafe.Pointer(&kvHeads), unsafe.Pointer(&headDim), unsafe.Pointer(&ringCap), unsafe.Pointer(&eps)); err != nil {
			return err
		}
	}
	return nil
}

// commitDFlashContextLocked projects m.dflash.tapBuf[0:tokens] through FC + hidden_norm
// and writes per-layer K/V into s.dflash.kvBuf at [startPos..startPos+tokens-1].
func (m *ResidentExperts) commitDFlashContextLocked(s *deltaNetDecodeSession, startPos, tokens int) error {
	d := m.dflash
	df := s.dflash
	if d == nil || df == nil || tokens <= 0 {
		return nil
	}
	r := m.r
	var ctrl [2]int32
	for off := 0; off < tokens; off += dflashCtxChunk {
		chunk := min(dflashCtxChunk, tokens-off)
		ctrl[0] = int32(startPos + off)
		ctrl[1] = int32(chunk)
		if err := routedCUDAError("upload DFlash2 context ctrl", r.d.upload(d.ctrlBuf+4, unsafe.Pointer(&ctrl[0]), 8)); err != nil {
			return err
		}
		if err := m.enqueueDFlashCommitContextLocked(s, off, chunk, 1); err != nil {
			return err
		}
	}
	df.pos = startPos + tokens
	return nil
}

func (m *ResidentExperts) flushPendingDFlashLocked() error {
	s := m.pendingDFlash
	if s == nil {
		return nil
	}
	m.pendingDFlash = nil
	if s.failed || s.dflash == nil || s.dflash.pendingCount <= 0 {
		return nil
	}
	startPos := s.dflash.pendingStart
	count := s.dflash.pendingCount
	s.dflash.pendingCount = 0
	return m.commitDFlashContextLocked(s, startPos, count)
}

// enqueueDFlashForwardBlockLocked launches the 5-layer DFlash2 forward kernels assuming ctrlBuf[0] holds startPos.
func (m *ResidentExperts) enqueueDFlashForwardBlockLocked(s *deltaNetDecodeSession, blockSize int) error {
	d := m.dflash
	df := s.dflash
	r := m.r
	cfg := d.cfg
	h := cfg.HiddenSize

	cols := int32(h)
	noAdd := int32(0)
	yesAdd := int32(1)
	eps := cfg.RMSNormEps
	numHeads := int32(cfg.NumHeads)
	kvHeads := int32(cfg.NumKVHeads)
	headDim := int32(cfg.HeadDim)
	window := int32(cfg.SlidingWindow)
	ringCap := int32(df.ringCap)
	if ringCap <= 0 {
		ringCap = window
	}
	blkSz := int32(blockSize)
	taps := int32(cfg.ConvKernelSize)
	groupSz := int32(cfg.ConvGroupSize)
	side0 := int32(0)
	isCausal := int32(0)
	if cfg.IsCausal {
		isCausal = 1
	}
	scale := float32(1.0 / math.Sqrt(float64(cfg.HeadDim)))
	swCount := int32(blockSize * cfg.IntermediateSize)
	convBlocks := (h + 255) / 256
	qRows := int32(cfg.NumHeads * cfg.HeadDim)
	kvRows := int32(cfg.NumKVHeads * cfg.HeadDim)
	qkvBlocks := (int(qRows)+15)/16 + 2*((int(kvRows)+15)/16)

	preNormed := false
	pendingAdd := false
	for l := range cfg.NumLayers {
		lw := &d.layers[l]

		// 1. Pre-attention RMSNorm (skipped when fused at the end of layer l-1!).
		if !preNormed {
			if pendingAdd {
				if err := r.gpuLaunch(d.rmsNorm, 1, blockSize, 256,
					unsafe.Pointer(&d.xBuf), unsafe.Pointer(&d.subOutBuf), unsafe.Pointer(&lw.inputNorm), unsafe.Pointer(&d.normBuf),
					unsafe.Pointer(&cols), unsafe.Pointer(&yesAdd), unsafe.Pointer(&eps)); err != nil {
					return err
				}
				pendingAdd = false
			} else {
				if err := r.gpuLaunch(d.rmsNorm, 1, blockSize, 256,
					unsafe.Pointer(&d.xBuf), unsafe.Pointer(&d.xBuf), unsafe.Pointer(&lw.inputNorm), unsafe.Pointer(&d.normBuf),
					unsafe.Pointer(&cols), unsafe.Pointer(&noAdd), unsafe.Pointer(&eps)); err != nil {
					return err
				}
			}
		}
		preNormed = false

		// 2. Attention input grouped dynamic conv
		attnIn := d.normBuf
		if cfg.ConvKernelSize > 0 {
			if err := m.enqueueDFlashMatMulLocked(lw.attnConvProj, d.normBuf, d.convDeltaBuf, blockSize); err != nil {
				return err
			}
			if err := r.gpuLaunch(d.groupedConv, convBlocks, blockSize, 256,
				unsafe.Pointer(&d.normBuf), unsafe.Pointer(&d.convDeltaBuf), unsafe.Pointer(&lw.attnConvBase), unsafe.Pointer(&d.convInBuf),
				unsafe.Pointer(&cols), unsafe.Pointer(&blkSz), unsafe.Pointer(&taps), unsafe.Pointer(&groupSz),
				unsafe.Pointer(&side0), unsafe.Pointer(&noAdd)); err != nil {
				return err
			}
			attnIn = d.convInBuf
		}

		// 3. Q, K, V projections (fused NVFP4, fused BF16 TC8 grid, or shared-quantize Q4 TC8)
		if lw.qProj.isNVFP4 && lw.kProj.isNVFP4 && lw.vProj.isNVFP4 && h%64 == 0 && d.nvfp4Codes != 0 && r.nvfp4QKV != 0 {
			if err := m.quantizeDFlashNVFP4Locked(attnIn, h, blockSize); err != nil {
				return err
			}
			qG, kG, vG := lw.qProj.globalScale, lw.kProj.globalScale, lw.vProj.globalScale
			toks := int32(blockSize)
			if err := r.gpuLaunch(r.nvfp4QKV, qkvBlocks, (blockSize+7)/8, 128,
				unsafe.Pointer(&lw.qProj.addr), unsafe.Pointer(&lw.qProj.scaleAddr), unsafe.Pointer(&qG),
				unsafe.Pointer(&lw.kProj.addr), unsafe.Pointer(&lw.kProj.scaleAddr), unsafe.Pointer(&kG),
				unsafe.Pointer(&lw.vProj.addr), unsafe.Pointer(&lw.vProj.scaleAddr), unsafe.Pointer(&vG),
				unsafe.Pointer(&d.nvfp4Codes), unsafe.Pointer(&d.nvfp4Scales), unsafe.Pointer(&d.nvfp4Global),
				unsafe.Pointer(&d.qBuf), unsafe.Pointer(&d.kBuf), unsafe.Pointer(&d.vBuf),
				unsafe.Pointer(&qRows), unsafe.Pointer(&kvRows), unsafe.Pointer(&cols), unsafe.Pointer(&toks)); err != nil {
				return err
			}
		} else if !lw.qProj.isQ4 && !lw.kProj.isQ4 && !lw.vProj.isQ4 &&
			!lw.qProj.isNVFP4 && !lw.kProj.isNVFP4 && !lw.vProj.isNVFP4 &&
			blockSize >= 2 && blockSize <= 8 && h%16 == 0 && d.bf16QKVTC8 != 0 {
			toks := int32(blockSize)
			if err := r.gpuLaunch(d.bf16QKVTC8, qkvBlocks, (blockSize+7)/8, 128,
				unsafe.Pointer(&lw.qProj.addr), unsafe.Pointer(&lw.kProj.addr), unsafe.Pointer(&lw.vProj.addr),
				unsafe.Pointer(&attnIn), unsafe.Pointer(&d.qBuf), unsafe.Pointer(&d.kBuf), unsafe.Pointer(&d.vBuf),
				unsafe.Pointer(&qRows), unsafe.Pointer(&kvRows), unsafe.Pointer(&cols), unsafe.Pointer(&toks)); err != nil {
				return err
			}
		} else if m.canDFlashQ4TC8Locked(lw.qProj, blockSize) && m.canDFlashQ4TC8Locked(lw.kProj, blockSize) && m.canDFlashQ4TC8Locked(lw.vProj, blockSize) {
			if err := m.quantizeDFlashQ4Locked(attnIn, h, blockSize); err != nil {
				return err
			}
			if err := m.enqueueDFlashQ4TC8PreQuantizedLocked(lw.qProj, d.qBuf, blockSize); err != nil {
				return err
			}
			if err := m.enqueueDFlashQ4TC8PreQuantizedLocked(lw.kProj, d.kBuf, blockSize); err != nil {
				return err
			}
			if err := m.enqueueDFlashQ4TC8PreQuantizedLocked(lw.vProj, d.vBuf, blockSize); err != nil {
				return err
			}
		} else {
			if err := m.enqueueDFlashMatMulLocked(lw.qProj, attnIn, d.qBuf, blockSize); err != nil {
				return err
			}
			if err := m.enqueueDFlashMatMulLocked(lw.kProj, attnIn, d.kBuf, blockSize); err != nil {
				return err
			}
			if err := m.enqueueDFlashMatMulLocked(lw.vProj, attnIn, d.vBuf, blockSize); err != nil {
				return err
			}
		}

		// 4. Per-head Q/K RMSNorm + on-GPU full NeoX RoPE
		if err := r.gpuLaunch(d.qkPrep, cfg.NumHeads+cfg.NumKVHeads, blockSize, 128,
			unsafe.Pointer(&d.qBuf), unsafe.Pointer(&d.kBuf), unsafe.Pointer(&lw.qNorm), unsafe.Pointer(&lw.kNorm),
			unsafe.Pointer(&d.invFreqBuf), unsafe.Pointer(&d.ctrlBuf),
			unsafe.Pointer(&numHeads), unsafe.Pointer(&kvHeads), unsafe.Pointer(&headDim),
			unsafe.Pointer(&blkSz), unsafe.Pointer(&eps)); err != nil {
			return err
		}

		// 5. 4-Warp Split-K Sliding-Window Causal GQA FlashAttention over [ringKV, blockKV]
		layerKV := df.kvBuf + uint64(l*df.layerKVBytes)
		if err := r.gpuLaunch(d.attend, cfg.NumHeads, blockSize, 128,
			unsafe.Pointer(&d.qBuf), unsafe.Pointer(&layerKV), unsafe.Pointer(&d.kBuf), unsafe.Pointer(&d.vBuf), unsafe.Pointer(&d.attnOutBuf),
			unsafe.Pointer(&d.ctrlBuf), unsafe.Pointer(&numHeads), unsafe.Pointer(&kvHeads), unsafe.Pointer(&headDim),
			unsafe.Pointer(&window), unsafe.Pointer(&ringCap), unsafe.Pointer(&blkSz), unsafe.Pointer(&isCausal), unsafe.Pointer(&scale)); err != nil {
			return err
		}

		// 6+7. O projection + fused output conv + residual add into xBuf + post-attention RMSNorm
		if err := m.enqueueDFlashMatMulLocked(lw.oProj, d.attnOutBuf, d.subOutBuf, blockSize); err != nil {
			return err
		}
		if cfg.ConvKernelSize > 0 {
			if err := r.gpuLaunch(d.convResRMSNorm, 1, blockSize, 256,
				unsafe.Pointer(&d.subOutBuf), unsafe.Pointer(&d.convDeltaBuf), unsafe.Pointer(&lw.attnConvBase),
				unsafe.Pointer(&d.xBuf), unsafe.Pointer(&lw.postAttnNorm), unsafe.Pointer(&d.normBuf),
				unsafe.Pointer(&cols), unsafe.Pointer(&blkSz), unsafe.Pointer(&taps), unsafe.Pointer(&groupSz),
				unsafe.Pointer(&eps)); err != nil {
				return err
			}
		} else {
			if err := r.gpuLaunch(d.rmsNorm, 1, blockSize, 256,
				unsafe.Pointer(&d.xBuf), unsafe.Pointer(&d.subOutBuf), unsafe.Pointer(&lw.postAttnNorm), unsafe.Pointer(&d.normBuf),
				unsafe.Pointer(&cols), unsafe.Pointer(&yesAdd), unsafe.Pointer(&eps)); err != nil {
				return err
			}
		}

		// 8. MLP input grouped dynamic conv
		mlpIn := d.normBuf
		if cfg.ConvKernelSize > 0 {
			if err := m.enqueueDFlashMatMulLocked(lw.mlpConvProj, d.normBuf, d.convDeltaBuf, blockSize); err != nil {
				return err
			}
			if err := r.gpuLaunch(d.groupedConv, convBlocks, blockSize, 256,
				unsafe.Pointer(&d.normBuf), unsafe.Pointer(&d.convDeltaBuf), unsafe.Pointer(&lw.mlpConvBase), unsafe.Pointer(&d.convInBuf),
				unsafe.Pointer(&cols), unsafe.Pointer(&blkSz), unsafe.Pointer(&taps), unsafe.Pointer(&groupSz),
				unsafe.Pointer(&side0), unsafe.Pointer(&noAdd)); err != nil {
				return err
			}
			mlpIn = d.convInBuf
		}

		// 9. SwiGLU MLP (fused NVFP4 Gate+Up+SwiGLU, fused BF16 TC8, or shared-quantize Q4 TC8)
		if lw.gateProj.isNVFP4 && lw.upProj.isNVFP4 && h%64 == 0 && d.nvfp4Codes != 0 && r.nvfp4GateUpSwiGLU != 0 {
			if err := m.quantizeDFlashNVFP4Locked(mlpIn, h, blockSize); err != nil {
				return err
			}
			gG, uG := lw.gateProj.globalScale, lw.upProj.globalScale
			inter, toks := int32(cfg.IntermediateSize), int32(blockSize)
			if err := r.gpuLaunch(r.nvfp4GateUpSwiGLU, (cfg.IntermediateSize+15)/16, (blockSize+7)/8, 128,
				unsafe.Pointer(&lw.gateProj.addr), unsafe.Pointer(&lw.gateProj.scaleAddr), unsafe.Pointer(&gG),
				unsafe.Pointer(&lw.upProj.addr), unsafe.Pointer(&lw.upProj.scaleAddr), unsafe.Pointer(&uG),
				unsafe.Pointer(&d.nvfp4Codes), unsafe.Pointer(&d.nvfp4Scales), unsafe.Pointer(&d.nvfp4Global),
				unsafe.Pointer(&d.gateBuf), unsafe.Pointer(&inter), unsafe.Pointer(&cols), unsafe.Pointer(&toks)); err != nil {
				return err
			}
		} else if !lw.gateProj.isQ4 && !lw.upProj.isQ4 &&
			!lw.gateProj.isNVFP4 && !lw.upProj.isNVFP4 &&
			blockSize >= 2 && blockSize <= 8 && h%16 == 0 && d.bf16GateUpSwiGLU != 0 {
			inter, toks := int32(cfg.IntermediateSize), int32(blockSize)
			if err := r.gpuLaunch(d.bf16GateUpSwiGLU, (cfg.IntermediateSize+15)/16, (blockSize+7)/8, 128,
				unsafe.Pointer(&lw.gateProj.addr), unsafe.Pointer(&lw.upProj.addr),
				unsafe.Pointer(&mlpIn), unsafe.Pointer(&d.gateBuf),
				unsafe.Pointer(&inter), unsafe.Pointer(&cols), unsafe.Pointer(&toks)); err != nil {
				return err
			}
		} else {
			if m.canDFlashQ4TC8Locked(lw.gateProj, blockSize) && m.canDFlashQ4TC8Locked(lw.upProj, blockSize) {
				if err := m.quantizeDFlashQ4Locked(mlpIn, h, blockSize); err != nil {
					return err
				}
				if err := m.enqueueDFlashQ4TC8PreQuantizedLocked(lw.gateProj, d.gateBuf, blockSize); err != nil {
					return err
				}
				if err := m.enqueueDFlashQ4TC8PreQuantizedLocked(lw.upProj, d.upBuf, blockSize); err != nil {
					return err
				}
			} else {
				if err := m.enqueueDFlashMatMulLocked(lw.gateProj, mlpIn, d.gateBuf, blockSize); err != nil {
					return err
				}
				if err := m.enqueueDFlashMatMulLocked(lw.upProj, mlpIn, d.upBuf, blockSize); err != nil {
					return err
				}
			}
			if err := r.gpuLaunch(d.swiglu, (int(swCount)+255)/256, 1, 256,
				unsafe.Pointer(&d.gateBuf), unsafe.Pointer(&d.upBuf), unsafe.Pointer(&d.gateBuf), unsafe.Pointer(&swCount)); err != nil {
				return err
			}
		}
		if err := m.enqueueDFlashMatMulLocked(lw.downProj, d.gateBuf, d.subOutBuf, blockSize); err != nil {
			return err
		}

		// 10. MLP output dynamic conv + residual add into xBuf, fused with next inputNorm or finalNorm!
		if cfg.ConvKernelSize > 0 {
			nextNorm := d.finalNorm
			nextDst := d.predOut
			if l+1 < cfg.NumLayers {
				nextNorm = d.layers[l+1].inputNorm
				nextDst = d.normBuf
				preNormed = true
			}
			if err := r.gpuLaunch(d.convResRMSNorm, 1, blockSize, 256,
				unsafe.Pointer(&d.subOutBuf), unsafe.Pointer(&d.convDeltaBuf), unsafe.Pointer(&lw.mlpConvBase),
				unsafe.Pointer(&d.xBuf), unsafe.Pointer(&nextNorm), unsafe.Pointer(&nextDst),
				unsafe.Pointer(&cols), unsafe.Pointer(&blkSz), unsafe.Pointer(&taps), unsafe.Pointer(&groupSz),
				unsafe.Pointer(&eps)); err != nil {
				return err
			}
		} else {
			pendingAdd = true
		}
	}

	if cfg.ConvKernelSize == 0 {
		if pendingAdd {
			return r.gpuLaunch(d.rmsNorm, 1, blockSize, 256,
				unsafe.Pointer(&d.xBuf), unsafe.Pointer(&d.subOutBuf), unsafe.Pointer(&d.finalNorm), unsafe.Pointer(&d.predOut),
				unsafe.Pointer(&cols), unsafe.Pointer(&yesAdd), unsafe.Pointer(&eps))
		}
		return r.gpuLaunch(d.rmsNorm, 1, blockSize, 256,
			unsafe.Pointer(&d.xBuf), unsafe.Pointer(&d.xBuf), unsafe.Pointer(&d.finalNorm), unsafe.Pointer(&d.predOut),
			unsafe.Pointer(&cols), unsafe.Pointer(&noAdd), unsafe.Pointer(&eps))
	}
	return nil
}

// forwardDFlashBlockLocked keeps standalone callers (unit tests) working by setting ctrlBuf[0] = startPos.
func (m *ResidentExperts) forwardDFlashBlockLocked(s *deltaNetDecodeSession, startPos, blockSize int) error {
	pos32 := int32(startPos)
	if err := routedCUDAError("upload DFlash2 block startPos", m.r.d.upload(m.dflash.ctrlBuf, unsafe.Pointer(&pos32), 4)); err != nil {
		return err
	}
	return m.enqueueDFlashForwardBlockLocked(s, blockSize)
}

func (m *ResidentExperts) enqueueDFlashDraftPipelineLocked(s *deltaNetDecodeSession, count int, useGPUProj, useTop16, useGreedySel bool) error {
	d := m.dflash
	r := m.r
	blockSize := count + 1
	cols := int32(r.hidden)
	blkSz := int32(blockSize)
	h4 := r.hidden >> 2
	fillGrid := (r.hidden + 255) / 256
	if (r.hidden & 3) == 0 {
		fillGrid = (h4 + 255) / 256
	}
	if err := r.gpuLaunch(d.fillBlock, fillGrid, blockSize, 256,
		unsafe.Pointer(&d.anchorBuf), unsafe.Pointer(&d.maskEmbedBuf), unsafe.Pointer(&d.xBuf),
		unsafe.Pointer(&cols), unsafe.Pointer(&blkSz)); err != nil {
		return err
	}

	if err := m.enqueueDFlashForwardBlockLocked(s, blockSize); err != nil {
		return err
	}

	predSlot1 := d.predOut + uint64(4*r.hidden)
	if useGPUProj {
		if err := m.enqueueDFlashMatMulLocked(d.selectorProj, predSlot1, d.selProjOut, count); err != nil {
			return err
		}
	}

	vocabWeights, vocabRows := m.vocabWeights, m.vocabRows
	var shortMap uint64
	if d.shortVocabRows > 0 && d.shortVocabWeights != 0 {
		vocabWeights = d.shortVocabWeights
		vocabRows = d.shortVocabRows
		shortMap = d.shortVocabMap
	}

	usedQuant := false
	if m.delta != nil && count >= 2 {
		if err := r.gpuLaunch(m.delta.quantize, r.hidden/backend.RoutedQ4GroupSize, count, 32,
			unsafe.Pointer(&predSlot1), unsafe.Pointer(&d.q4Quantized), unsafe.Pointer(&d.q4InputScales), unsafe.Pointer(&cols)); err != nil {
			return err
		}
		usedQuant = true
	}

	didTopK := false
	if useTop16 && usedQuant && m.vocabTopK16TC8 != 0 && vocabWeights&7 == 0 && d.q4Quantized&15 == 0 {
		if err := m.enqueueVocabTopK16TC8For(vocabWeights, vocabRows, d.q4Quantized, d.q4InputScales, d.topk16Partial, d.topk16Out, count); err != nil {
			return err
		}
		didTopK = true
	}

	if !didTopK {
		if usedQuant && m.delta.projectTC8 != 0 && vocabWeights&7 == 0 && d.q4Quantized&15 == 0 {
			rows, tok32 := int32(vocabRows), int32(count)
			if err := r.gpuLaunch(m.delta.projectTC8, (vocabRows+15)/16, (count+7)/8, 128,
				unsafe.Pointer(&vocabWeights), unsafe.Pointer(&d.q4Quantized), unsafe.Pointer(&d.q4InputScales),
				unsafe.Pointer(&d.logits), unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&tok32)); err != nil {
				return err
			}
		} else {
			const group = backend.RoutedQ4GroupSize
			if err := r.gpuLaunch(m.vocabRound, r.hidden/group, count, 32,
				unsafe.Pointer(&predSlot1), unsafe.Pointer(&d.vocabRounded)); err != nil {
				return err
			}
			rows, cnt := int32(vocabRows), int32(count)
			switch count {
			case 1:
				if err := r.matVec(vocabWeights, d.vocabRounded, d.logits, vocabRows, r.hidden, 0, 0, 1); err != nil {
					return err
				}
			case 2:
				if err := r.gpuLaunch(m.vocabPair, (int(rows)+3)/4, 1, 128,
					unsafe.Pointer(&vocabWeights), unsafe.Pointer(&d.vocabRounded), unsafe.Pointer(&d.logits),
					unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&cnt)); err != nil {
					return err
				}
			case 3:
				if err := r.gpuLaunch(m.vocabTriple, (int(rows)+3)/4, 1, 128,
					unsafe.Pointer(&vocabWeights), unsafe.Pointer(&d.vocabRounded), unsafe.Pointer(&d.logits),
					unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&cnt)); err != nil {
					return err
				}
			case 4:
				if err := r.gpuLaunch(m.vocabQuad, (int(rows)+3)/4, 1, 128,
					unsafe.Pointer(&vocabWeights), unsafe.Pointer(&d.vocabRounded), unsafe.Pointer(&d.logits),
					unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&cnt)); err != nil {
					return err
				}
			default:
				if err := r.gpuLaunch(m.vocabShort, (int(rows)+3)/4, 1, 128,
					unsafe.Pointer(&vocabWeights), unsafe.Pointer(&d.vocabRounded), unsafe.Pointer(&d.logits),
					unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&cnt)); err != nil {
					return err
				}
			}
		}
		if useTop16 && m.vocabTopK16Partial != 0 && m.vocabTopK16Final != 0 {
			if err := m.enqueueVocabTopK16For(vocabRows, d.logits, d.topk16Partial, d.topk16Out, count); err != nil {
				return err
			}
		} else {
			if err := m.enqueueVocabTopKFor(vocabRows, d.logits, d.topkPartial, d.topkOut, d.choices, count); err != nil {
				return err
			}
		}
	}

	if useGreedySel {
		topKAddr := d.topkOut
		topKStride := int32(residentVocabTopKWords)
		logitOff := int32(64)
		invOff := int32(-1)
		if useTop16 {
			topKAddr = d.topk16Out
			topKStride = int32(residentVocabTopK16OutWords)
			logitOff = 16
			invOff = 32
		}
		vocabSz, rank32, k32, cnt32 := int32(d.selVocabSize), int32(d.selRank), int32(d.selTopK), int32(count)
		mult := d.selOutputMult
		return r.gpuLaunch(d.selectGreedy, 1, 1, 256,
			unsafe.Pointer(&d.ctrlBuf), unsafe.Pointer(&topKAddr), unsafe.Pointer(&d.selProjOut),
			unsafe.Pointer(&d.selPredUVA), unsafe.Pointer(&d.selSuccUVA), unsafe.Pointer(&shortMap),
			unsafe.Pointer(&d.selOutBuf), unsafe.Pointer(&vocabSz), unsafe.Pointer(&rank32),
			unsafe.Pointer(&k32), unsafe.Pointer(&cnt32), unsafe.Pointer(&topKStride),
			unsafe.Pointer(&logitOff), unsafe.Pointer(&invOff), unsafe.Pointer(&mult))
	}
	return nil
}

func (m *ResidentExperts) runDFlashGraphLocked(s *deltaNetDecodeSession, anchorToken int32, anchorEmbed, maskEmbed []float32,
	count int, minCumProb float32, useGPUProj, useTop16, useGreedySel bool) error {
	d := m.dflash
	df := s.dflash
	r := m.r
	if err := m.ensureDFlashReadoutLocked(); err != nil {
		return err
	}
	// Flush any OTHER session's pending target taps before reusing m.dflash.tapBuf.
	if m.pendingDFlash != nil && m.pendingDFlash != s {
		if err := m.flushPendingDFlashLocked(); err != nil {
			return err
		}
	}
	pStart, pCount := 0, 0
	if m.pendingDFlash == s && df.pendingCount > 0 {
		pStart = df.pendingStart
		pCount = df.pendingCount
		df.pendingCount = 0
		m.pendingDFlash = nil
	}
	curPos := s.indexedPosition()
	if s.indexed == nil {
		curPos = df.pos + pCount
	}
	if pCount > 0 && df.pos != pStart {
		return fmt.Errorf("CUDA DFlash2 pending commit start %d != ring pos %d", pStart, df.pos)
	}
	if s.indexed != nil && df.pos+pCount != curPos {
		return fmt.Errorf("CUDA DFlash2 context position %d != target kvPos %d", df.pos+pCount, curPos)
	}

	// Upload immutable mask once (refresh automatically if caller passes a different mask vector).
	if !d.maskUploaded || !slices.Equal(d.cachedMask, maskEmbed) {
		if err := routedCUDAError("upload DFlash2 mask embedding", r.d.upload(d.maskEmbedBuf, unsafe.Pointer(&maskEmbed[0]), uintptr(4*r.hidden))); err != nil {
			return err
		}
		copy(d.cachedMask, maskEmbed)
		d.maskUploaded = true
	}

	// Pack [curPos, pStart, pCount, anchorToken, minCumProb, 0, 0, 0] + anchorEmbed for 1 single H2D DMA.
	d.hostCtrlAnchor[0] = uint32(curPos)
	d.hostCtrlAnchor[1] = uint32(pStart)
	d.hostCtrlAnchor[2] = uint32(pCount)
	d.hostCtrlAnchor[3] = uint32(anchorToken)
	d.hostCtrlAnchor[4] = math.Float32bits(minCumProb)
	d.hostCtrlAnchor[5] = 0
	d.hostCtrlAnchor[6] = 0
	d.hostCtrlAnchor[7] = 0
	for i, v := range anchorEmbed {
		d.hostCtrlAnchor[8+i] = math.Float32bits(v)
	}
	if err := routedCUDAError("upload DFlash2 ctrl+anchor", r.d.upload(d.ctrlBuf, unsafe.Pointer(&d.hostCtrlAnchor[0]), uintptr(4*(8+r.hidden)))); err != nil {
		return err
	}

	useGraph := r.decodeGraphs != nil && os.Getenv("EOS_RECURRENT_MOE_DFLASH_NO_GRAPH") != "1"
	if pCount > 0 {
		if useGraph && pCount <= dflashCtxChunk {
			if pCount < len(df.commitGraphs) {
				g := &df.commitGraphs[pCount]
				if *g == 0 {
					exec, err := r.decodeGraphs.capture(r, func() error {
						return m.enqueueDFlashCommitContextLocked(s, 0, pCount, 1)
					})
					if err != nil {
						return err
					}
					*g = exec
				}
				if err := routedCUDAError("replay DFlash2 commit graph", r.decodeGraphs.launch(*g, r.decodeGraphs.stream)); err != nil {
					return err
				}
			} else if err := m.enqueueDFlashCommitContextLocked(s, 0, pCount, 1); err != nil {
				return err
			}
		} else if pCount <= dflashCtxChunk {
			if err := m.enqueueDFlashCommitContextLocked(s, 0, pCount, 1); err != nil {
				return err
			}
		} else {
			if err := m.commitDFlashContextLocked(s, pStart, pCount); err != nil {
				return err
			}
			pCount = 0
		}
		df.pos += pCount
	}

	if useGraph && count < len(df.draftGraphs) {
		g := &df.draftGraphs[count]
		if *g != 0 && (df.draftGraphGPUProj[count] != useGPUProj || df.draftGraphTop16[count] != useTop16 ||
			df.draftGraphGreedy[count] != useGreedySel || df.draftGraphShortVocab[count] != d.shortVocabRows) {
			if relErr := r.decodeGraphs.release(*g); relErr != nil {
				return relErr
			}
			*g = 0
		}
		if *g == 0 {
			exec, err := r.decodeGraphs.capture(r, func() error {
				return m.enqueueDFlashDraftPipelineLocked(s, count, useGPUProj, useTop16, useGreedySel)
			})
			if err != nil {
				return err
			}
			*g = exec
			df.draftGraphGPUProj[count] = useGPUProj
			df.draftGraphTop16[count] = useTop16
			df.draftGraphGreedy[count] = useGreedySel
			df.draftGraphShortVocab[count] = d.shortVocabRows
		}
		return routedCUDAError("replay DFlash2 draft graph", r.decodeGraphs.launch(*g, r.decodeGraphs.stream))
	}
	return m.enqueueDFlashDraftPipelineLocked(s, count, useGPUProj, useTop16, useGreedySel)
}

// DraftResidentDFlashGreedy runs fused commit + DFlash2 block forward + VocabHead top-K +
// on-GPU pinned-UVA codebook greedy path selection inside one graph and downloads only <=32 bytes!
func (s *deltaNetDecodeSession) DraftResidentDFlashGreedy(anchorToken int32, anchorEmbed, maskEmbed []float32, count int, minCumProb float32) ([]int32, error) {
	m := s.model
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	d := m.dflash
	df := s.dflash
	if r.lib == 0 || s.failed || d == nil || df == nil {
		return nil, fmt.Errorf("CUDA DFlash2 session not initialized")
	}
	if d.selPredUVA == 0 || d.selSuccUVA == 0 || d.selectorProj.addr == 0 || d.selectorProj.rows != d.selRank {
		return nil, fmt.Errorf("CUDA DFlash2 GPU selector codebooks/projection not loaded")
	}
	if count < 1 || count+1 > d.cfg.BlockSize {
		return nil, fmt.Errorf("CUDA DFlash2 draft count %d out of range [1,%d]", count, d.cfg.BlockSize-1)
	}
	if len(anchorEmbed) != r.hidden || len(maskEmbed) != r.hidden {
		return nil, fmt.Errorf("CUDA DFlash2 invalid embedding length")
	}
	useTop16 := d.selTopK <= 16
	started := time.Now()
	var selOut [16]int32
	if err := r.withContext(func() error {
		if err := m.runDFlashGraphLocked(s, anchorToken, anchorEmbed, maskEmbed, count, minCumProb, true, useTop16, true); err != nil {
			return err
		}
		return routedCUDAError("download DFlash2 greedy selection", r.d.download(unsafe.Pointer(&selOut[0]), d.selOutBuf, uintptr(4*(1+count))))
	}); err != nil {
		s.failed = true
		return nil, err
	}
	if selOut[0] == -1 {
		return nil, fmt.Errorf("CUDA DFlash2 non-finite vocab logit in GPU selector")
	}
	if selOut[0] == -2 {
		return nil, fmt.Errorf("CUDA DFlash2 anchor token %d out of selector vocab [0,%d)", anchorToken, d.selVocabSize)
	}
	if selOut[0] < 0 || int(selOut[0]) > count {
		return nil, fmt.Errorf("CUDA DFlash2 invalid GPU selector count %d (max %d)", selOut[0], count)
	}
	draft := make([]int32, selOut[0])
	copy(draft, selOut[1:1+selOut[0]])
	r.stats.MTPDraftTokens += uint64(count)
	r.stats.MTPDraftNanos += uint64(time.Since(started))
	return draft, nil
}

// DraftResidentDFlash runs fused pending target-tap context commit + 5-layer DFlash2
// parallel block forward + shared target Q4 VocabHead top-K readout + GPU selector projection.
func (s *deltaNetDecodeSession) DraftResidentDFlash(anchorEmbed, maskEmbed []float32, count int) ([]int32, []float32, []float32, error) {
	m := s.model
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	d := m.dflash
	df := s.dflash
	if r.lib == 0 || s.failed || d == nil || df == nil {
		return nil, nil, nil, fmt.Errorf("CUDA DFlash2 session not initialized")
	}
	if count < 1 || count+1 > d.cfg.BlockSize {
		return nil, nil, nil, fmt.Errorf("CUDA DFlash2 draft count %d out of range [1,%d]", count, d.cfg.BlockSize-1)
	}
	if len(anchorEmbed) != r.hidden || len(maskEmbed) != r.hidden {
		return nil, nil, nil, fmt.Errorf("CUDA DFlash2 invalid embedding length")
	}

	topK := d.cfg.SelectorTopK
	if topK <= 0 {
		topK = 1
	}
	if topK > 64 {
		topK = 64
	}
	useTop16 := topK <= 16
	useGPUProj := d.selectorProj.addr != 0 && d.selectorProj.rows == d.cfg.SelectorRank && d.cfg.SelectorRank > 0
	started := time.Now()

	if err := r.withContext(func() error {
		if err := m.runDFlashGraphLocked(s, 0, anchorEmbed, maskEmbed, count, 0, useGPUProj, useTop16, false); err != nil {
			return err
		}

		predSlot1 := d.predOut + uint64(4*r.hidden)
		if useTop16 && useGPUProj {
			totalWords := d.selOffWords + count*d.cfg.SelectorRank
			return routedCUDAError("download DFlash2 packedOut", r.d.download(unsafe.Pointer(&d.hostPackedOut[0]), d.packedOut, uintptr(4*totalWords)))
		}
		if useTop16 {
			if err := routedCUDAError("download DFlash2 topK16", r.d.download(unsafe.Pointer(&d.hostPackedOut[0]), d.topk16Out, uintptr(4*count*residentVocabTopK16OutWords))); err != nil {
				return err
			}
			return routedCUDAError("download DFlash2 predOut", r.d.download(unsafe.Pointer(&d.hostPredOut[0]), predSlot1, uintptr(4*count*r.hidden)))
		}
		if err := routedCUDAError("download DFlash2 topK", r.d.download(unsafe.Pointer(&d.hostTopK[0]), d.topkOut, uintptr(4*count*residentVocabTopKWords))); err != nil {
			return err
		}
		if useGPUProj {
			return routedCUDAError("download DFlash2 selectorProj", r.d.download(unsafe.Pointer(&d.hostSelProj[0]), d.selProjOut, uintptr(4*count*d.cfg.SelectorRank)))
		}
		return routedCUDAError("download DFlash2 predOut", r.d.download(unsafe.Pointer(&d.hostPredOut[0]), predSlot1, uintptr(4*count*r.hidden)))
	}); err != nil {
		s.failed = true
		return nil, nil, nil, err
	}

	candIDs := make([]int32, count*topK)
	candLogits := make([]float32, count*topK)
	remapID := func(localID int32) int32 {
		if len(d.shortVocabHost) > 0 && localID >= 0 && int(localID) < len(d.shortVocabHost) {
			return d.shortVocabHost[localID]
		}
		return localID
	}
	if useTop16 {
		for slot := range count {
			base := slot * residentVocabTopK16OutWords
			if inv := int32(d.hostPackedOut[base+32]); inv != math.MaxInt32 {
				return nil, nil, nil, fmt.Errorf("CUDA DFlash2 slot %d non-finite vocab logit %d", slot, inv)
			}
			for j := range topK {
				candIDs[slot*topK+j] = remapID(int32(d.hostPackedOut[base+j]))
				candLogits[slot*topK+j] = math.Float32frombits(d.hostPackedOut[base+16+j])
			}
		}
	} else {
		for slot := range count {
			base := slot * residentVocabTopKWords
			for j := range topK {
				candIDs[slot*topK+j] = remapID(int32(d.hostTopK[base+j]))
				candLogits[slot*topK+j] = math.Float32frombits(d.hostTopK[base+64+j])
			}
		}
	}
	var predHidden []float32
	if useTop16 && useGPUProj {
		predHidden = make([]float32, count*d.cfg.SelectorRank)
		src := d.hostPackedOut[d.selOffWords : d.selOffWords+count*d.cfg.SelectorRank]
		for i, bits := range src {
			predHidden[i] = math.Float32frombits(bits)
		}
	} else if useGPUProj {
		predHidden = make([]float32, count*d.cfg.SelectorRank)
		copy(predHidden, d.hostSelProj[:count*d.cfg.SelectorRank])
	} else {
		predHidden = make([]float32, count*r.hidden)
		copy(predHidden, d.hostPredOut[:count*r.hidden])
	}

	r.stats.MTPDraftTokens += uint64(count)
	r.stats.MTPDraftNanos += uint64(time.Since(started))
	return candIDs, candLogits, predHidden, nil
}
