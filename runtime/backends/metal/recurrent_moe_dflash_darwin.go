//go:build darwin && cgo

package metal

import (
	"fmt"
	"math"
	"slices"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

type mtlDFlashMat struct {
	buf         *mtlBuf
	scalesBuf   *mtlBuf
	globalScale float32
	rows, cols  int
	isQ4        bool
	isNVFP4     bool
}

type mtlDFlashLayer struct {
	inputNorm    *mtlBuf
	postAttnNorm *mtlBuf
	qNorm, kNorm *mtlBuf
	attnConvBase *mtlBuf
	attnConvProj mtlDFlashMat
	mlpConvBase  *mtlBuf
	mlpConvProj  mtlDFlashMat
	qProj, kProj mtlDFlashMat
	vProj, oProj mtlDFlashMat
	gateProj     mtlDFlashMat
	upProj       mtlDFlashMat
	downProj     mtlDFlashMat
}

type mtlDFlash struct {
	cfg     backend.RecurrentMoEDFlashConfig
	tapSlot []int // target layer index -> tap index [0..numTaps-1], or -1

	fc           mtlDFlashMat
	hiddenNorm   *mtlBuf
	finalNorm    *mtlBuf
	selectorProj mtlDFlashMat // optional [SelectorRank, HiddenSize] BF16 for GPU-side projection
	invFreqBuf   *mtlBuf      // [headDim/2] f32 private
	maskBuf      *mtlBuf      // [hidden] f32 shared, uploaded once
	layers       []mtlDFlashLayer

	maskUploaded bool
	cachedMask   []float32

	// Model-level scratch buffers
	tapBuf       *mtlBuf // [maxPrefill * numTaps * hidden] f32
	ctxBuf       *mtlBuf // [maxPrefill * hidden] f32
	ctxKBuf      *mtlBuf // [maxPrefill * kvDim] f32
	ctxVBuf      *mtlBuf // [maxPrefill * kvDim] f32
	blkInStage   *mtlBuf // [hidden] f32 shared (anchor embedding only)
	predOutStage *mtlBuf // [maxBlock * hidden] f32 shared
	selProjStage *mtlBuf // [maxBlock * selectorRank] f32 shared

	xBuf         *mtlBuf // [maxBlock * hidden] f32
	normBuf      *mtlBuf // [maxBlock * hidden] f32
	convInBuf    *mtlBuf // [maxBlock * hidden] f32
	subOutBuf    *mtlBuf // [maxBlock * hidden] f32
	convDeltaBuf *mtlBuf // [maxBlock * 2 * taps * numGroups] f32
	qBuf         *mtlBuf // [maxBlock * numHeads * headDim] f32
	kBuf         *mtlBuf // [maxBlock * kvHeads * headDim] f32
	vBuf         *mtlBuf // [maxBlock * kvHeads * headDim] f32
	attnOutBuf   *mtlBuf // [maxBlock * numHeads * headDim] f32
	gateBuf      *mtlBuf // [maxBlock * intermediateSize] f32
	upBuf        *mtlBuf // [maxBlock * intermediateSize] f32

	shortVocabRows int
	shortVocabBuf  *mtlBuf
	shortVocabMap  *mtlBuf
	shortVocabHost []int32

	selVocabSize  int
	selRank       int
	selTopK       int
	selOutputMult float32
	selPredBuf    *mtlBuf
	selSuccBuf    *mtlBuf
	selOutStage   *mtlBuf // [16] i32 shared
}

type mtlDFlashSession struct {
	kvBuf        *mtlBuf // contiguous [numLayers * 2 * ringCap * kvDim] fp16
	ringCap      int     // window + 8 guard slots
	layerKVBytes int     // 2 * ringCap * kvDim * 2
	totalBytes   int
	pos          int
	pendingStart int
	pendingCount int
}

type mtlDFlashTapParams struct {
	hidden, numTaps, tapIdx, batch uint32
}

type mtlDFlashFillParams struct {
	hidden, blockSize uint32
}

type mtlDFlashNormParams struct {
	cols, hasAdd uint32
	eps          float32
}

type mtlDFlashConvParams struct {
	hidden, blockSize, taps, groupSize, side, addResidual uint32
}

type mtlDFlashConvNormParams struct {
	hidden, blockSize, taps, groupSize uint32
	eps                                float32
}

type mtlDFlashKVWriteParams struct {
	kvHeads, headDim, ringCap, startPos, tokens uint32
	eps                                         float32
}

type mtlDFlashQKPrepParams struct {
	numHeads, kvHeads, headDim, tokens, startPos uint32
	eps                                          float32
}

type mtlDFlashAttnParams struct {
	numHeads, kvHeads, headDim, window, ringCap, startPos, blockSize, isCausal uint32
	scale                                                                      float32
}

type mtlDFlashSwiGLUParams struct {
	count uint32
}

type mtlVocabPackSubsetParams struct {
	subRows, fullRows, cols uint32
}

type mtlNVFP4MMParams struct {
	rows, cols, tokens uint32
	scale2             float32
}

type mtlNVFP4GUParams struct {
	hidden, width, tokens uint32
	gateScale2, upScale2  float32
}

type mtlDFlashSelectGreedyParams struct {
	anchorToken     int32
	minCumProb      float32
	vocabSize       int32
	rank            int32
	topK            int32
	count           int32
	topKStrideWords int32
	logitOffWords   int32
	invalidWordOff  int32
	outputMult      float32
	hasShortMap     int32
}

func (m *RecurrentMoEResident) uploadDFlashMatLocked(mat backend.RecurrentMoEDFlashMatrix) (mtlDFlashMat, error) {
	if mat.IsNVFP4() {
		n := mat.NVFP4
		if mat.Rows <= 0 || mat.Cols <= 0 || mat.Cols%64 != 0 ||
			n.Rows != mat.Rows || n.Cols != mat.Cols ||
			len(n.Codes) != mat.Rows*(mat.Cols/2) ||
			len(n.Scales) != mat.Rows*(mat.Cols/16) {
			return mtlDFlashMat{}, fmt.Errorf("invalid Metal NVFP4 DFlash2 matrix shape (%dx%d)", mat.Rows, mat.Cols)
		}
		codesBuf, err := m.uploadBytesLocked(n.Codes)
		if err != nil {
			return mtlDFlashMat{}, err
		}
		scalesBuf, err := m.uploadBytesLocked(n.Scales)
		if err != nil {
			m.freeBufLocked(codesBuf)
			return mtlDFlashMat{}, err
		}
		return mtlDFlashMat{
			buf: codesBuf, scalesBuf: scalesBuf, globalScale: n.GlobalScale,
			rows: mat.Rows, cols: mat.Cols, isNVFP4: true,
		}, nil
	}
	if mat.IsQ4() {
		b, err := m.uploadQ4Locked(mat.Q4, mat.Rows, mat.Cols)
		if err != nil {
			return mtlDFlashMat{}, err
		}
		return mtlDFlashMat{buf: b, rows: mat.Rows, cols: mat.Cols, isQ4: true}, nil
	}
	b, err := m.uploadBytesLocked(mat.BF16)
	if err != nil {
		return mtlDFlashMat{}, err
	}
	return mtlDFlashMat{buf: b, rows: mat.Rows, cols: mat.Cols, isQ4: false}, nil
}

// LoadRecurrentMoEDFlash uploads a DFlash2 block-diffusion drafter onto the Metal device.
func (m *RecurrentMoEResident) LoadRecurrentMoEDFlash(w backend.RecurrentMoEDFlashWeights) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return fmt.Errorf("Metal RecurrentMoE resident workspace is closed")
	}
	cfg := w.Config
	if cfg.HiddenSize != m.hidden {
		return fmt.Errorf("Metal DFlash2 hidden_size %d != target %d", cfg.HiddenSize, m.hidden)
	}
	if cfg.NumLayers != len(w.Layers) || cfg.NumLayers < 1 {
		return fmt.Errorf("Metal DFlash2 layer count mismatch: cfg=%d weights=%d", cfg.NumLayers, len(w.Layers))
	}
	if cfg.HeadDim <= 0 || cfg.HeadDim > 128 || cfg.HeadDim%4 != 0 {
		return fmt.Errorf("Metal DFlash2 unsupported head_dim %d", cfg.HeadDim)
	}
	if cfg.BlockSize < 2 || cfg.BlockSize > backend.RecurrentMoEMaxDraftTokens+1 {
		return fmt.Errorf("Metal DFlash2 unsupported block_size %d", cfg.BlockSize)
	}
	tapSlot := make([]int, m.numLayers)
	for i := range tapSlot {
		tapSlot[i] = -1
	}
	for idx, layerID := range cfg.TargetLayerIDs {
		// On RecurrentMoE MoE, DFlash2 target layer id L names the output of layer L,
		// which is captured as attn_hyper_connection.mix at layer L+1 (after optional PLE).
		tapLayer := layerID + 1
		if tapLayer < 0 || tapLayer >= m.numLayers {
			return fmt.Errorf("Metal DFlash2 target_layer_id %d (tap layer %d) out of range [0,%d)", layerID, tapLayer, m.numLayers)
		}
		tapSlot[tapLayer] = idx
	}

	d := &mtlDFlash{
		cfg:        cfg,
		tapSlot:    tapSlot,
		layers:     make([]mtlDFlashLayer, cfg.NumLayers),
		cachedMask: make([]float32, cfg.HiddenSize),
	}
	invFreq := make([]float32, cfg.HeadDim/2)
	for i := range invFreq {
		invFreq[i] = float32(math.Pow(cfg.RoPETheta, -float64(2*i)/float64(cfg.HeadDim)))
	}
	var err error
	if d.fc, err = m.uploadDFlashMatLocked(w.FC); err != nil {
		return err
	}
	if d.hiddenNorm, err = m.uploadF32Locked(w.HiddenNorm); err != nil {
		return err
	}
	if d.finalNorm, err = m.uploadF32Locked(w.FinalNorm); err != nil {
		return err
	}
	if d.invFreqBuf, err = m.uploadF32Locked(invFreq); err != nil {
		return err
	}
	if w.SelectorHiddenProj.Rows > 0 && w.SelectorHiddenProj.Cols == cfg.HiddenSize && (len(w.SelectorHiddenProj.BF16) > 0 || w.SelectorHiddenProj.IsQ4() || w.SelectorHiddenProj.IsNVFP4()) {
		if d.selectorProj, err = m.uploadDFlashMatLocked(w.SelectorHiddenProj); err != nil {
			return err
		}
	}
	for l, src := range w.Layers {
		dst := &d.layers[l]
		if dst.inputNorm, err = m.uploadF32Locked(src.InputNorm); err != nil {
			return err
		}
		if dst.postAttnNorm, err = m.uploadF32Locked(src.PostAttnNorm); err != nil {
			return err
		}
		if dst.qNorm, err = m.uploadF32Locked(src.QNorm); err != nil {
			return err
		}
		if dst.kNorm, err = m.uploadF32Locked(src.KNorm); err != nil {
			return err
		}
		if dst.qProj, err = m.uploadDFlashMatLocked(src.QProj); err != nil {
			return err
		}
		if dst.kProj, err = m.uploadDFlashMatLocked(src.KProj); err != nil {
			return err
		}
		if dst.vProj, err = m.uploadDFlashMatLocked(src.VProj); err != nil {
			return err
		}
		if dst.oProj, err = m.uploadDFlashMatLocked(src.OProj); err != nil {
			return err
		}
		if dst.gateProj, err = m.uploadDFlashMatLocked(src.GateProj); err != nil {
			return err
		}
		if dst.upProj, err = m.uploadDFlashMatLocked(src.UpProj); err != nil {
			return err
		}
		if dst.downProj, err = m.uploadDFlashMatLocked(src.DownProj); err != nil {
			return err
		}
		if cfg.ConvKernelSize > 0 {
			if dst.attnConvBase, err = m.uploadF32Locked(src.AttnConvBase); err != nil {
				return err
			}
			if dst.attnConvProj, err = m.uploadDFlashMatLocked(src.AttnConvProj); err != nil {
				return err
			}
			if dst.mlpConvBase, err = m.uploadF32Locked(src.MLPConvBase); err != nil {
				return err
			}
			if dst.mlpConvProj, err = m.uploadDFlashMatLocked(src.MLPConvProj); err != nil {
				return err
			}
		}
	}

	const maxP = metalRecurrentMoEMaxPrefill
	maxBlk := backend.RecurrentMoEMaxDraftTokens + 1
	numTaps := len(cfg.TargetLayerIDs)
	qDim := cfg.NumHeads * cfg.HeadDim
	kvDim := cfg.NumKVHeads * cfg.HeadDim
	convDeltaDim := 1
	if cfg.ConvKernelSize > 0 {
		convDeltaDim = 2 * cfg.ConvKernelSize * (cfg.HiddenSize / cfg.ConvGroupSize)
	}
	allocP := func(dst **mtlBuf, floats int) error {
		b, e := m.allocPrivateLocked(4*max(1, floats), nil, false)
		*dst = b
		return e
	}
	allocS := func(dst **mtlBuf, floats int) error {
		b, e := m.allocSharedLocked(4*max(1, floats), nil)
		*dst = b
		return e
	}
	for _, fn := range []func() error{
		func() error { return allocP(&d.tapBuf, maxP*numTaps*cfg.HiddenSize) },
		func() error { return allocP(&d.ctxBuf, maxP*cfg.HiddenSize) },
		func() error { return allocP(&d.ctxKBuf, cfg.NumLayers*maxP*kvDim) },
		func() error { return allocP(&d.ctxVBuf, cfg.NumLayers*maxP*kvDim) },
		func() error { return allocS(&d.maskBuf, cfg.HiddenSize) },
		func() error { return allocS(&d.blkInStage, cfg.HiddenSize) },
		func() error { return allocS(&d.predOutStage, maxBlk*cfg.HiddenSize) },
		func() error { return allocS(&d.selProjStage, maxBlk*max(1, cfg.SelectorRank)) },
		func() error { return allocS(&d.selOutStage, 16) },
		func() error { return allocP(&d.xBuf, maxBlk*cfg.HiddenSize) },
		func() error { return allocP(&d.normBuf, maxBlk*cfg.HiddenSize) },
		func() error { return allocP(&d.convInBuf, maxBlk*cfg.HiddenSize) },
		func() error { return allocP(&d.subOutBuf, maxBlk*cfg.HiddenSize) },
		func() error { return allocP(&d.convDeltaBuf, maxBlk*convDeltaDim) },
		func() error { return allocP(&d.qBuf, maxBlk*qDim) },
		func() error { return allocP(&d.kBuf, maxBlk*kvDim) },
		func() error { return allocP(&d.vBuf, maxBlk*kvDim) },
		func() error { return allocP(&d.attnOutBuf, maxBlk*qDim) },
		func() error { return allocP(&d.gateBuf, maxBlk*cfg.IntermediateSize) },
		func() error { return allocP(&d.upBuf, maxBlk*cfg.IntermediateSize) },
	} {
		if err := fn(); err != nil {
			return err
		}
	}
	m.dflash = d
	return nil
}

// EnableDFlashShortVocab packs a frequency-sorted Q4 VocabHead subset into
// dedicated Metal storage for fast DFlash2 draft readout (target remains full 248K).
func (m *RecurrentMoEResident) EnableDFlashShortVocab(rowIDs []int32) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	d := m.dflash
	if m.closed || d == nil || m.vocabBuf == nil || m.vocabRows <= 0 {
		return fmt.Errorf("Metal DFlash2 short vocab requires loaded DFlash2 and Q4 VocabHead")
	}
	subRows := len(rowIDs)
	if subRows < 1 || subRows > m.vocabRows || m.hidden%64 != 0 {
		return fmt.Errorf("Metal DFlash2 invalid short vocab count %d", subRows)
	}
	for i, id := range rowIDs {
		if id < 0 || int(id) >= m.vocabRows {
			return fmt.Errorf("Metal DFlash2 short vocab rowID[%d]=%d out of [0,%d)", i, id, m.vocabRows)
		}
	}
	weightBytes := subRows * (m.hidden/2 + (m.hidden/64)*4)
	wBuf, err := m.allocPrivateLocked(weightBytes, nil, false)
	if err != nil {
		return err
	}
	mBuf, err := m.allocPrivateLocked(4*subRows, unsafe.Pointer(&rowIDs[0]), false)
	if err != nil {
		return err
	}
	m.ops = m.ops[:0]
	m.useRes = m.useRes[:0]
	m.useWritable = m.useWritable[:0]
	vp := mtlVocabPackSubsetParams{uint32(subRows), uint32(m.vocabRows), uint32(m.hidden)}
	m.appendOpLocked(mtlPipeVocabPackSubset, subRows, 1, 256,
		[]*mtlBuf{m.vocabBuf, wBuf, mBuf}, nil, unsafe.Pointer(&vp), unsafe.Sizeof(vp))
	if _, err := m.execOpsLocked(); err != nil {
		return err
	}
	d.shortVocabBuf = wBuf
	d.shortVocabMap = mBuf
	d.shortVocabRows = subRows
	d.shortVocabHost = slices.Clone(rowIDs)
	return nil
}

// LoadRecurrentMoEDFlashSelectorCodebooks places the BF16 predecessor and successor
// codebooks into shared zero-copy Metal unified buffers for on-GPU path selection.
func (m *RecurrentMoEResident) LoadRecurrentMoEDFlashSelectorCodebooks(vocabSize, rank, topK int, outputMult float32, predBF16, succBF16 []byte) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	d := m.dflash
	if m.closed || d == nil {
		return fmt.Errorf("Metal DFlash2 GPU selector requires loaded DFlash2")
	}
	if vocabSize < 1 || rank < 1 || rank > 1024 || topK < 1 || topK > 64 {
		return fmt.Errorf("Metal DFlash2 invalid selector geometry")
	}
	wantBytes := vocabSize * rank * 2
	if len(predBF16) != wantBytes || len(succBF16) != wantBytes {
		return fmt.Errorf("Metal DFlash2 selector codebook size mismatch")
	}
	if outputMult == 0 {
		outputMult = 1.0
	}
	pBuf, err := m.allocSharedLocked(wantBytes, unsafe.Pointer(&predBF16[0]))
	if err != nil {
		return err
	}
	sBuf, err := m.allocSharedLocked(wantBytes, unsafe.Pointer(&succBF16[0]))
	if err != nil {
		return err
	}
	d.selVocabSize = vocabSize
	d.selRank = rank
	d.selTopK = topK
	d.selOutputMult = outputMult
	d.selPredBuf = pBuf
	d.selSuccBuf = sBuf
	return nil
}

func (m *RecurrentMoEResident) allocDFlashSessionLocked(pos int, zeroInit bool) (*mtlDFlashSession, error) {
	d := m.dflash
	if d == nil {
		return nil, nil
	}
	kvDim := d.cfg.NumKVHeads * d.cfg.HeadDim
	ringCap := d.cfg.SlidingWindow + 8
	layerKVBytes := 2 * ringCap * kvDim * 2 // FP16 K+V planes
	totalBytes := d.cfg.NumLayers * layerKVBytes
	kvBuf, err := m.allocPrivateLocked(totalBytes, nil, zeroInit)
	if err != nil {
		return nil, err
	}
	return &mtlDFlashSession{
		kvBuf:        kvBuf,
		ringCap:      ringCap,
		layerKVBytes: layerKVBytes,
		totalBytes:   totalBytes,
		pos:          pos,
	}, nil
}

// StartResidentDFlash initializes the session's sliding-window DFlash2 ring KV buffer.
func (s *metalRecurrentMoESession) StartResidentDFlash() (bool, error) {
	m := s.model
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed || s.closed || m.dflash == nil {
		return false, nil
	}
	if s.dflash != nil {
		if s.dflash.pos != s.kvPos {
			s.closeDFlashLocked()
			return false, nil
		}
		return true, nil
	}
	if s.kvPos > 0 {
		return false, nil
	}
	df, err := m.allocDFlashSessionLocked(s.kvPos, true)
	if err != nil {
		return false, err
	}
	s.dflash = df
	return true, nil
}

func (s *metalRecurrentMoESession) closeDFlashLocked() {
	if s.dflash == nil {
		return
	}
	m := s.model
	if m.pendingDFlash == s {
		m.pendingDFlash = nil
	}
	m.freeBufLocked(s.dflash.kvBuf)
	s.dflash = nil
}

func (m *RecurrentMoEResident) appendDFlashMatMulLocked(mat mtlDFlashMat, inBuf, outBuf *mtlBuf, tokens int) {
	m.appendDFlashMatMulIOOffLocked(mat, inBuf, 0, outBuf, 0, tokens)
}

func (m *RecurrentMoEResident) appendDFlashMatMulOffLocked(mat mtlDFlashMat, inBuf *mtlBuf, inOffBytes int, outBuf *mtlBuf, tokens int) {
	m.appendDFlashMatMulIOOffLocked(mat, inBuf, inOffBytes, outBuf, 0, tokens)
}

func (m *RecurrentMoEResident) appendDFlashMatMulIOOffLocked(mat mtlDFlashMat, inBuf *mtlBuf, inOffBytes int, outBuf *mtlBuf, outOffBytes int, tokens int) {
	if mat.isNVFP4 {
		var offs []int
		if inOffBytes != 0 || outOffBytes != 0 {
			offs = []int{0, 0, inOffBytes, outOffBytes}
		}
		np := mtlNVFP4MMParams{
			rows:   uint32(mat.rows),
			cols:   uint32(mat.cols),
			tokens: uint32(tokens),
			scale2: mat.globalScale,
		}
		if tokens <= 8 {
			m.appendOpLocked(mtlPipeDFlashMMNVFP4B8, (mat.rows+31)/32, 1, 128,
				[]*mtlBuf{mat.buf, mat.scalesBuf, inBuf, outBuf}, offs, unsafe.Pointer(&np), unsafe.Sizeof(np))
		} else {
			m.appendOpLocked(mtlPipeDFlashMMNVFP4B16, (mat.rows+31)/32, (tokens+15)/16, 128,
				[]*mtlBuf{mat.buf, mat.scalesBuf, inBuf, outBuf}, offs, unsafe.Pointer(&np), unsafe.Sizeof(np))
		}
		return
	}
	if mat.isQ4 {
		m.appendQ4MatVecLocked(mat.buf, inBuf, outBuf, mat.rows, mat.cols, tokens, inOffBytes/4, outOffBytes/4, 0)
		return
	}
	var offs []int
	if inOffBytes != 0 || outOffBytes != 0 {
		offs = []int{0, inOffBytes, outOffBytes}
	}
	rp := mtlRouterParams{
		hidden:     uint32(mat.cols),
		numExperts: uint32(mat.rows),
		tokens:     uint32(tokens),
	}
	switch {
	case tokens == 1:
		m.appendOpLocked(mtlPipeRouterB1, (mat.rows+7)/8, 1, 128,
			[]*mtlBuf{mat.buf, inBuf, outBuf}, offs, unsafe.Pointer(&rp), unsafe.Sizeof(rp))
	case tokens <= 2 || mat.cols < 64:
		for off := 0; off < tokens; off += 4 {
			chunk := min(4, tokens-off)
			rpChunk := rp
			rpChunk.tokens = uint32(chunk)
			pipe := mtlPipeRouterB2B4
			gx := (mat.rows + 3) / 4
			if chunk == 1 {
				pipe = mtlPipeRouterB1
				gx = (mat.rows + 7) / 8
			}
			m.appendOpLocked(pipe, gx, 1, 128,
				[]*mtlBuf{mat.buf, inBuf, outBuf},
				[]int{0, inOffBytes + 4*off*mat.cols, outOffBytes + 4*off*mat.rows},
				unsafe.Pointer(&rpChunk), unsafe.Sizeof(rpChunk))
		}
	case mat.rows >= 512 && (mat.cols&63) == 0:
		// 32-row/TG, K_TILE=64, no-split-K simdgroup_half8x8 BF16 GEMM (4x fewer input reads!).
		if tokens <= 8 {
			m.appendOpLocked(mtlPipeBF16MMB8, (mat.rows+31)/32, 1, 128,
				[]*mtlBuf{mat.buf, inBuf, outBuf}, offs, unsafe.Pointer(&rp), unsafe.Sizeof(rp))
		} else {
			m.appendOpLocked(mtlPipeBF16MMB16, (mat.rows+31)/32, (tokens+15)/16, 128,
				[]*mtlBuf{mat.buf, inBuf, outBuf}, offs, unsafe.Pointer(&rp), unsafe.Sizeof(rp))
		}
	case tokens <= 8:
		m.appendOpLocked(mtlPipeRouterB4, (mat.rows+7)/8, 1, 128,
			[]*mtlBuf{mat.buf, inBuf, outBuf}, offs, unsafe.Pointer(&rp), unsafe.Sizeof(rp))
	default:
		m.appendOpLocked(mtlPipeRouterB8, (mat.rows+7)/8, (tokens+15)/16, 128,
			[]*mtlBuf{mat.buf, inBuf, outBuf}, offs, unsafe.Pointer(&rp), unsafe.Sizeof(rp))
	}
}

// appendDFlashCommitContextLocked appends ops to project m.dflash.tapBuf[0:tokens]
// through FC + hidden_norm and write per-layer K/V into s.dflash.kvBuf at [startPos..startPos+tokens-1].
func (m *RecurrentMoEResident) appendDFlashCommitContextLocked(s *metalRecurrentMoESession, startPos, tokens int) {
	m.appendDFlashCommitContextOffLocked(s, 0, startPos, tokens)
}

// appendDFlashCommitContextOffLocked appends ops to project m.dflash.tapBuf[tapTokOff:tapTokOff+tokens]
// through FC + hidden_norm and write per-layer K/V into s.dflash.kvBuf at [startPos..startPos+tokens-1].
func (m *RecurrentMoEResident) appendDFlashCommitContextOffLocked(s *metalRecurrentMoESession, tapTokOff, startPos, tokens int) {
	d := m.dflash
	df := s.dflash
	if d == nil || df == nil || tokens <= 0 {
		return
	}
	m.addUseResLocked(df.kvBuf, true)

	// 1. ctx = hidden_norm(tapBuf[tapTokOff:] @ fc^T)
	tapOffBytes := 4 * tapTokOff * len(d.cfg.TargetLayerIDs) * d.cfg.HiddenSize
	m.appendDFlashMatMulOffLocked(d.fc, d.tapBuf, tapOffBytes, d.ctxBuf, tokens)
	m.appendBarrierLocked()
	np := mtlDFlashNormParams{cols: uint32(d.cfg.HiddenSize), hasAdd: 0, eps: d.cfg.RMSNormEps}
	m.appendOpLocked(mtlPipeDFlashRMSNorm, 1, tokens, 256,
		[]*mtlBuf{d.ctxBuf, d.ctxBuf, d.hiddenNorm, d.ctxBuf}, nil, unsafe.Pointer(&np), unsafe.Sizeof(np))
	m.appendBarrierLocked()

	// 2. Dispatch ALL layers' K & V projections concurrently into disjoint slices (1 barrier instead of N),
	//    then ALL layers' k_norm + on-GPU NeoX RoPE -> FP16 ring KV concurrently (1 barrier instead of N).
	ringCap := uint32(df.ringCap)
	if ringCap == 0 {
		ringCap = uint32(d.cfg.SlidingWindow)
	}
	kwp := mtlDFlashKVWriteParams{
		kvHeads:  uint32(d.cfg.NumKVHeads),
		headDim:  uint32(d.cfg.HeadDim),
		ringCap:  ringCap,
		startPos: uint32(startPos),
		tokens:   uint32(tokens),
		eps:      d.cfg.RMSNormEps,
	}
	layerKVProjBytes := 4 * tokens * d.cfg.NumKVHeads * d.cfg.HeadDim
	for l := range d.cfg.NumLayers {
		lw := &d.layers[l]
		offBytes := l * layerKVProjBytes
		m.appendDFlashMatMulIOOffLocked(lw.kProj, d.ctxBuf, 0, d.ctxKBuf, offBytes, tokens)
		m.appendDFlashMatMulIOOffLocked(lw.vProj, d.ctxBuf, 0, d.ctxVBuf, offBytes, tokens)
	}
	m.appendBarrierLocked()
	for l := range d.cfg.NumLayers {
		lw := &d.layers[l]
		offBytes := l * layerKVProjBytes
		m.appendOpLocked(mtlPipeDFlashKVWriteCtx, d.cfg.NumKVHeads, tokens, 128,
			[]*mtlBuf{d.ctxKBuf, d.ctxVBuf, lw.kNorm, d.invFreqBuf, df.kvBuf},
			[]int{offBytes, offBytes, 0, 0, l * df.layerKVBytes},
			unsafe.Pointer(&kwp), unsafe.Sizeof(kwp))
	}
	m.appendBarrierLocked()
	df.pos = startPos + tokens
}

func (m *RecurrentMoEResident) flushPendingDFlashLocked() error {
	s := m.pendingDFlash
	if s == nil {
		return nil
	}
	m.pendingDFlash = nil
	if s.closed || s.dflash == nil || s.dflash.pendingCount <= 0 {
		return nil
	}
	startPos := s.dflash.pendingStart
	count := s.dflash.pendingCount
	s.dflash.pendingCount = 0
	m.ops = m.ops[:0]
	m.useRes = m.useRes[:0]
	m.useWritable = m.useWritable[:0]
	m.appendDFlashCommitContextLocked(s, startPos, count)
	_, err := m.execOpsLocked()
	return err
}

func (m *RecurrentMoEResident) appendDFlashForwardBlockLocked(s *metalRecurrentMoESession, startPos, blockSize int) {
	d := m.dflash
	df := s.dflash
	cfg := d.cfg
	h := cfg.HiddenSize

	m.addUseResLocked(df.kvBuf, false)

	// Fill [anchor, mask, ..., mask] directly into private xBuf on GPU.
	fp := mtlDFlashFillParams{hidden: uint32(h), blockSize: uint32(blockSize)}
	fillGX := (h + 255) / 256
	if (h & 3) == 0 {
		fillGX = ((h >> 2) + 255) / 256
	}
	m.appendOpLocked(mtlPipeDFlashFillBlock, fillGX, blockSize, 256,
		[]*mtlBuf{d.blkInStage, d.maskBuf, d.xBuf}, nil, unsafe.Pointer(&fp), unsafe.Sizeof(fp))
	m.appendBarrierLocked()

	np := mtlDFlashNormParams{cols: uint32(h), hasAdd: 0, eps: cfg.RMSNormEps}
	qkp := mtlDFlashQKPrepParams{
		numHeads: uint32(cfg.NumHeads),
		kvHeads:  uint32(cfg.NumKVHeads),
		headDim:  uint32(cfg.HeadDim),
		tokens:   uint32(blockSize),
		startPos: uint32(startPos),
		eps:      cfg.RMSNormEps,
	}
	isCausal := uint32(0)
	if cfg.IsCausal {
		isCausal = 1
	}
	ringCap := uint32(df.ringCap)
	if ringCap == 0 {
		ringCap = uint32(cfg.SlidingWindow)
	}
	ap := mtlDFlashAttnParams{
		numHeads:  uint32(cfg.NumHeads),
		kvHeads:   uint32(cfg.NumKVHeads),
		headDim:   uint32(cfg.HeadDim),
		window:    uint32(cfg.SlidingWindow),
		ringCap:   ringCap,
		startPos:  uint32(startPos),
		blockSize: uint32(blockSize),
		isCausal:  isCausal,
		scale:     float32(1.0 / math.Sqrt(float64(cfg.HeadDim))),
	}
	swp := mtlDFlashSwiGLUParams{count: uint32(blockSize * cfg.IntermediateSize)}

	preNormed := false
	pendingAdd := false
	for l := range cfg.NumLayers {
		lw := &d.layers[l]
		// 1. Pre-attention RMSNorm (skipped when fused at end of layer l-1!).
		if !preNormed {
			if pendingAdd {
				npAdd := mtlDFlashNormParams{cols: uint32(h), hasAdd: 1, eps: cfg.RMSNormEps}
				m.appendOpLocked(mtlPipeDFlashRMSNorm, 1, blockSize, 256,
					[]*mtlBuf{d.xBuf, d.subOutBuf, lw.inputNorm, d.normBuf}, nil, unsafe.Pointer(&npAdd), unsafe.Sizeof(npAdd))
				pendingAdd = false
			} else {
				m.appendOpLocked(mtlPipeDFlashRMSNorm, 1, blockSize, 256,
					[]*mtlBuf{d.xBuf, d.xBuf, lw.inputNorm, d.normBuf}, nil, unsafe.Pointer(&np), unsafe.Sizeof(np))
			}
			m.appendBarrierLocked()
		}
		preNormed = false

		// 2. Attention input grouped dynamic conv
		attnIn := d.normBuf
		if cfg.ConvKernelSize > 0 {
			m.appendDFlashMatMulLocked(lw.attnConvProj, d.normBuf, d.convDeltaBuf, blockSize)
			m.appendBarrierLocked()
			convP := mtlDFlashConvParams{
				hidden: uint32(h), blockSize: uint32(blockSize),
				taps: uint32(cfg.ConvKernelSize), groupSize: uint32(cfg.ConvGroupSize),
				side: 0, addResidual: 0,
			}
			m.appendOpLocked(mtlPipeDFlashGroupedConv, (h+255)/256, blockSize, 256,
				[]*mtlBuf{d.normBuf, d.convDeltaBuf, lw.attnConvBase, d.convInBuf}, nil, unsafe.Pointer(&convP), unsafe.Sizeof(convP))
			m.appendBarrierLocked()
			attnIn = d.convInBuf
		}

		// 3. Q, K, V projections (CONCURRENTLY!)
		m.appendDFlashMatMulLocked(lw.qProj, attnIn, d.qBuf, blockSize)
		m.appendDFlashMatMulLocked(lw.kProj, attnIn, d.kBuf, blockSize)
		m.appendDFlashMatMulLocked(lw.vProj, attnIn, d.vBuf, blockSize)
		m.appendBarrierLocked()

		// 4. Per-head Q/K RMSNorm + on-GPU full NeoX RoPE
		m.appendOpLocked(mtlPipeDFlashQKPrep, cfg.NumHeads+cfg.NumKVHeads, blockSize, 128,
			[]*mtlBuf{d.qBuf, d.kBuf, lw.qNorm, lw.kNorm, d.invFreqBuf}, nil, unsafe.Pointer(&qkp), unsafe.Sizeof(qkp))
		m.appendBarrierLocked()

		// 5. 4-Simdgroup Split-K Sliding-Window Causal GQA FlashAttention over [ringKV, blockKV]
		m.appendOpLocked(mtlPipeDFlashAttend, cfg.NumHeads, blockSize, 128,
			[]*mtlBuf{d.qBuf, df.kvBuf, d.kBuf, d.vBuf, d.attnOutBuf},
			[]int{0, l * df.layerKVBytes, 0, 0, 0},
			unsafe.Pointer(&ap), unsafe.Sizeof(ap))
		m.appendBarrierLocked()

		// 6+7. O projection + fused output conv + residual add into xBuf + post-attention RMSNorm
		m.appendDFlashMatMulLocked(lw.oProj, d.attnOutBuf, d.subOutBuf, blockSize)
		m.appendBarrierLocked()
		if cfg.ConvKernelSize > 0 {
			cnp := mtlDFlashConvNormParams{
				hidden: uint32(h), blockSize: uint32(blockSize),
				taps: uint32(cfg.ConvKernelSize), groupSize: uint32(cfg.ConvGroupSize),
				eps: cfg.RMSNormEps,
			}
			m.appendOpLocked(mtlPipeDFlashConvResRMSNorm, 1, blockSize, 256,
				[]*mtlBuf{d.subOutBuf, d.convDeltaBuf, lw.attnConvBase, d.xBuf, lw.postAttnNorm, d.normBuf},
				nil, unsafe.Pointer(&cnp), unsafe.Sizeof(cnp))
			m.appendBarrierLocked()
		} else {
			npAdd := mtlDFlashNormParams{cols: uint32(h), hasAdd: 1, eps: cfg.RMSNormEps}
			m.appendOpLocked(mtlPipeDFlashRMSNorm, 1, blockSize, 256,
				[]*mtlBuf{d.xBuf, d.subOutBuf, lw.postAttnNorm, d.normBuf}, nil, unsafe.Pointer(&npAdd), unsafe.Sizeof(npAdd))
			m.appendBarrierLocked()
		}

		// 8. MLP input grouped dynamic conv
		mlpIn := d.normBuf
		if cfg.ConvKernelSize > 0 {
			m.appendDFlashMatMulLocked(lw.mlpConvProj, d.normBuf, d.convDeltaBuf, blockSize)
			m.appendBarrierLocked()
			convP := mtlDFlashConvParams{
				hidden: uint32(h), blockSize: uint32(blockSize),
				taps: uint32(cfg.ConvKernelSize), groupSize: uint32(cfg.ConvGroupSize),
				side: 0, addResidual: 0,
			}
			m.appendOpLocked(mtlPipeDFlashGroupedConv, (h+255)/256, blockSize, 256,
				[]*mtlBuf{d.normBuf, d.convDeltaBuf, lw.mlpConvBase, d.convInBuf}, nil, unsafe.Pointer(&convP), unsafe.Sizeof(convP))
			m.appendBarrierLocked()
			mlpIn = d.convInBuf
		}

		// 9. SwiGLU MLP: fused 32-row/TG K_TILE=64 simdgroup_half8x8 Gate+Up+SwiGLU for NVFP4 (B<=8) or BF16 (B=3..8).
		// Q4 keeps concurrent gateProj + upProj (2x threadgroup occupancy, half accumulator regs) which measured faster on M4 Pro.
		if lw.gateProj.isNVFP4 && lw.upProj.isNVFP4 && blockSize <= 8 && (h&63) == 0 {
			gup := mtlNVFP4GUParams{
				hidden: uint32(h), width: uint32(cfg.IntermediateSize), tokens: uint32(blockSize),
				gateScale2: lw.gateProj.globalScale, upScale2: lw.upProj.globalScale,
			}
			m.appendOpLocked(mtlPipeDFlashGUNVFP4B8, (cfg.IntermediateSize+31)/32, 1, 128,
				[]*mtlBuf{lw.gateProj.buf, lw.gateProj.scalesBuf, lw.upProj.buf, lw.upProj.scalesBuf, mlpIn, d.gateBuf},
				nil, unsafe.Pointer(&gup), unsafe.Sizeof(gup))
			m.appendBarrierLocked()
		} else if !lw.gateProj.isQ4 && !lw.upProj.isQ4 && !lw.gateProj.isNVFP4 && !lw.upProj.isNVFP4 && blockSize >= 3 && blockSize <= 8 && (h&63) == 0 {
			shp := mtlSharedParams{hidden: uint32(h), width: uint32(cfg.IntermediateSize), tokens: uint32(blockSize)}
			m.appendOpLocked(mtlPipeDFlashGUBF16B8, (cfg.IntermediateSize+31)/32, 1, 128,
				[]*mtlBuf{lw.gateProj.buf, lw.upProj.buf, mlpIn, d.gateBuf},
				nil, unsafe.Pointer(&shp), unsafe.Sizeof(shp))
			m.appendBarrierLocked()
		} else {
			m.appendDFlashMatMulLocked(lw.gateProj, mlpIn, d.gateBuf, blockSize)
			m.appendDFlashMatMulLocked(lw.upProj, mlpIn, d.upBuf, blockSize)
			m.appendBarrierLocked()
			m.appendOpLocked(mtlPipeDFlashSwiGLU, (blockSize*cfg.IntermediateSize+255)/256, 1, 256,
				[]*mtlBuf{d.gateBuf, d.upBuf, d.gateBuf}, nil, unsafe.Pointer(&swp), unsafe.Sizeof(swp))
			m.appendBarrierLocked()
		}
		m.appendDFlashMatMulLocked(lw.downProj, d.gateBuf, d.subOutBuf, blockSize)
		m.appendBarrierLocked()

		// 10. MLP output dynamic conv + residual add into xBuf, fused with next inputNorm or finalNorm!
		if cfg.ConvKernelSize > 0 {
			nextNorm := d.finalNorm
			nextDst := d.predOutStage
			if l+1 < cfg.NumLayers {
				nextNorm = d.layers[l+1].inputNorm
				nextDst = d.normBuf
				preNormed = true
			}
			cnp := mtlDFlashConvNormParams{
				hidden: uint32(h), blockSize: uint32(blockSize),
				taps: uint32(cfg.ConvKernelSize), groupSize: uint32(cfg.ConvGroupSize),
				eps: cfg.RMSNormEps,
			}
			m.appendOpLocked(mtlPipeDFlashConvResRMSNorm, 1, blockSize, 256,
				[]*mtlBuf{d.subOutBuf, d.convDeltaBuf, lw.mlpConvBase, d.xBuf, nextNorm, nextDst},
				nil, unsafe.Pointer(&cnp), unsafe.Sizeof(cnp))
			m.appendBarrierLocked()
		} else {
			pendingAdd = true
		}
	}

	if cfg.ConvKernelSize == 0 {
		if pendingAdd {
			npAdd := mtlDFlashNormParams{cols: uint32(h), hasAdd: 1, eps: cfg.RMSNormEps}
			m.appendOpLocked(mtlPipeDFlashRMSNorm, 1, blockSize, 256,
				[]*mtlBuf{d.xBuf, d.subOutBuf, d.finalNorm, d.predOutStage}, nil, unsafe.Pointer(&npAdd), unsafe.Sizeof(npAdd))
		} else {
			m.appendOpLocked(mtlPipeDFlashRMSNorm, 1, blockSize, 256,
				[]*mtlBuf{d.xBuf, d.xBuf, d.finalNorm, d.predOutStage}, nil, unsafe.Pointer(&np), unsafe.Sizeof(np))
		}
		m.appendBarrierLocked()
	}
}

// DraftResidentDFlash runs fused pending target-tap context commit + 5-layer DFlash2
// parallel block forward + shared target VocabHead top-K readout in ONE Metal command buffer.
func (s *metalRecurrentMoESession) DraftResidentDFlash(anchorEmbed, maskEmbed []float32, count int) ([]int32, []float32, []float32, error) {
	m := s.model
	m.mu.Lock()
	defer m.mu.Unlock()
	d := m.dflash
	df := s.dflash
	if m.closed || s.closed || d == nil || df == nil {
		return nil, nil, nil, fmt.Errorf("Metal DFlash2 session not initialized")
	}
	if count < 1 || count+1 > d.cfg.BlockSize {
		return nil, nil, nil, fmt.Errorf("Metal DFlash2 draft count %d out of range [1,%d]", count, d.cfg.BlockSize-1)
	}
	if len(anchorEmbed) != m.hidden || len(maskEmbed) != m.hidden {
		return nil, nil, nil, fmt.Errorf("Metal DFlash2 invalid embedding length")
	}
	if err := m.ensureScratchLocked(); err != nil {
		return nil, nil, nil, err
	}
	// Flush any OTHER session's pending target taps before reusing m.dflash.tapBuf.
	if m.pendingDFlash != nil && m.pendingDFlash != s {
		if err := m.flushPendingDFlashLocked(); err != nil {
			return nil, nil, nil, err
		}
	}

	started := time.Now()
	m.ops = m.ops[:0]
	m.useRes = m.useRes[:0]
	m.useWritable = m.useWritable[:0]

	// Fuse pending committed target taps from previous VerifyResidentDraft into this SAME CB!
	if m.pendingDFlash == s && df.pendingCount > 0 {
		startPos := df.pendingStart
		pCount := df.pendingCount
		df.pendingCount = 0
		m.pendingDFlash = nil
		m.appendDFlashCommitContextLocked(s, startPos, pCount)
	}
	if df.pos != s.kvPos {
		return nil, nil, nil, fmt.Errorf("Metal DFlash2 context position %d != target kvPos %d", df.pos, s.kvPos)
	}

	if !d.maskUploaded || !slices.Equal(d.cachedMask, maskEmbed) {
		copy(d.maskBuf.f32Slice(m.hidden), maskEmbed)
		copy(d.cachedMask, maskEmbed)
		d.maskUploaded = true
	}
	copy(d.blkInStage.f32Slice(m.hidden), anchorEmbed)

	blockSize := count + 1
	// Run 5-layer DFlash2 block forward -> d.predOutStage [blockSize, hidden].
	m.appendDFlashForwardBlockLocked(s, s.kvPos, blockSize)

	// Run shared Q4 VocabHead on proposal slots 1..count -> top-K (ids, logits),
	// overlapping GPU SelectorHiddenProj (when loaded) concurrently with VocabHead!
	topK := d.cfg.SelectorTopK
	if topK <= 0 {
		topK = 1
	}
	if topK > 64 {
		topK = 64
	}
	useTop16 := topK <= 16
	vocabBuf, vocabRows := m.vocabBuf, m.vocabRows
	if d.shortVocabRows > 0 && d.shortVocabBuf != nil {
		vocabBuf = d.shortVocabBuf
		vocabRows = d.shortVocabRows
	}
	if vocabBuf == nil || vocabRows <= 0 {
		return nil, nil, nil, fmt.Errorf("Metal DFlash2 requires resident Q4 VocabHead")
	}
	useGPUProj := d.selectorProj.buf != nil && d.selectorProj.rows == d.cfg.SelectorRank && d.cfg.SelectorRank > 0
	if useGPUProj {
		// Overlap GPU SelectorHiddenProj [Rank, Hidden] @ predOut[1..count] concurrently with VocabHead!
		m.appendDFlashMatMulOffLocked(d.selectorProj, d.predOutStage, 4*m.hidden, d.selProjStage, count)
	}
	if useTop16 && count >= 3 && count <= 8 {
		blocks := min(metalRecurrentMoETopK16Blocks, max(1, (vocabRows+31)/32))
		vg8 := mtlVocabGreedyB8Params{uint32(vocabRows), uint32(m.hidden), uint32(m.hidden), uint32(blocks), uint32(count)}
		m.appendOpLocked(mtlPipeVocabTopK16B8, blocks, 1, 128,
			[]*mtlBuf{vocabBuf, d.predOutStage, m.topkPartBuf}, nil, unsafe.Pointer(&vg8), unsafe.Sizeof(vg8))
		m.appendBarrierLocked()
		vp := mtlVocabParams{uint32(vocabRows), uint32(blocks), 0, 0, 0}
		m.appendOpLocked(mtlPipeVocabTopK16Final, 1, count, 128,
			[]*mtlBuf{m.topkPartBuf, m.topkOutStage}, nil, unsafe.Pointer(&vp), unsafe.Sizeof(vp))
	} else if useTop16 {
		m.appendQ4MatVecLocked(vocabBuf, d.predOutStage, m.logitsBuf, vocabRows, m.hidden, count, m.hidden, 0, 0)
		m.appendBarrierLocked()
		blocks := min(metalRecurrentMoETopK16Blocks, max(1, (vocabRows+127)/128))
		vp := mtlVocabParams{uint32(vocabRows), uint32(blocks), 0, 0, 0}
		m.appendOpLocked(mtlPipeVocabTopK16Part, blocks, count, 128,
			[]*mtlBuf{m.logitsBuf, m.topkPartBuf}, nil, unsafe.Pointer(&vp), unsafe.Sizeof(vp))
		m.appendBarrierLocked()
		m.appendOpLocked(mtlPipeVocabTopK16Final, 1, count, 128,
			[]*mtlBuf{m.topkPartBuf, m.topkOutStage}, nil, unsafe.Pointer(&vp), unsafe.Sizeof(vp))
	} else {
		m.appendQ4MatVecLocked(vocabBuf, d.predOutStage, m.logitsBuf, vocabRows, m.hidden, count, m.hidden, 0, 0)
		m.appendBarrierLocked()
		blocks := min(metalRecurrentMoETopKBlocks, max(1, (vocabRows+255)/256))
		vp := mtlVocabParams{uint32(vocabRows), uint32(blocks), backend.RecurrentMoEBatchMaxSelectedLogits, 0, 0}
		m.appendOpLocked(mtlPipeVocabTopKPart, blocks, count, 256,
			[]*mtlBuf{m.logitsBuf, m.topkPartBuf}, nil, unsafe.Pointer(&vp), unsafe.Sizeof(vp))
		m.appendBarrierLocked()
		m.appendOpLocked(mtlPipeVocabTopKFinal, 1, count, 256,
			[]*mtlBuf{m.topkPartBuf, m.topkOutStage, m.choicesStage}, nil, unsafe.Pointer(&vp), unsafe.Sizeof(vp))
	}

	if _, err := m.execOpsLocked(); err != nil {
		return nil, nil, nil, err
	}

	remapID := func(localID int32) int32 {
		if len(d.shortVocabHost) > 0 && localID >= 0 && int(localID) < len(d.shortVocabHost) {
			return d.shortVocabHost[localID]
		}
		return localID
	}
	candIDs := make([]int32, count*topK)
	candLogits := make([]float32, count*topK)
	if useTop16 {
		topSrc := m.topkOutStage.u32Slice(count * metalRecurrentMoETopK16OutWords)
		for slot := range count {
			base := slot * metalRecurrentMoETopK16OutWords
			if inv := int32(topSrc[base+32]); inv != math.MaxInt32 {
				return nil, nil, nil, fmt.Errorf("Metal DFlash2 slot %d non-finite vocab logit %d", slot, inv)
			}
			for j := range topK {
				candIDs[slot*topK+j] = remapID(int32(topSrc[base+j]))
				candLogits[slot*topK+j] = math.Float32frombits(topSrc[base+16+j])
			}
		}
	} else {
		topSrc := m.topkOutStage.u32Slice(count * metalRecurrentMoETopKWords)
		for slot := range count {
			base := slot * metalRecurrentMoETopKWords
			for j := range topK {
				candIDs[slot*topK+j] = remapID(int32(topSrc[base+j]))
				candLogits[slot*topK+j] = math.Float32frombits(topSrc[base+64+j])
			}
		}
	}
	var predHidden []float32
	if useGPUProj {
		predHidden = make([]float32, count*d.cfg.SelectorRank)
		copy(predHidden, d.selProjStage.f32Slice(count*d.cfg.SelectorRank))
	} else {
		predHidden = make([]float32, count*m.hidden)
		copy(predHidden, d.predOutStage.f32Slice(blockSize*m.hidden)[m.hidden:])
	}

	m.stats.MTPDraftTokens += uint64(count)
	m.stats.MTPDraftNanos += uint64(time.Since(started).Nanoseconds())
	return candIDs, candLogits, predHidden, nil
}

// DraftResidentDFlashGreedy runs DFlash2 block forward + VocabHead top-K +
// unified-memory GPU codebook path selector inside one Metal command buffer.
func (s *metalRecurrentMoESession) DraftResidentDFlashGreedy(anchorToken int32, anchorEmbed, maskEmbed []float32, count int, minCumProb float32) ([]int32, error) {
	m := s.model
	m.mu.Lock()
	defer m.mu.Unlock()
	d := m.dflash
	df := s.dflash
	if m.closed || s.closed || d == nil || df == nil {
		return nil, fmt.Errorf("Metal DFlash2 session not initialized")
	}
	if d.selPredBuf == nil || d.selSuccBuf == nil || d.selectorProj.buf == nil || d.selectorProj.rows != d.selRank {
		return nil, fmt.Errorf("Metal DFlash2 GPU selector codebooks/projection not loaded")
	}
	if count < 1 || count+1 > d.cfg.BlockSize {
		return nil, fmt.Errorf("Metal DFlash2 draft count %d out of range [1,%d]", count, d.cfg.BlockSize-1)
	}
	if len(anchorEmbed) != m.hidden || len(maskEmbed) != m.hidden {
		return nil, fmt.Errorf("Metal DFlash2 invalid embedding length")
	}
	if err := m.ensureScratchLocked(); err != nil {
		return nil, err
	}
	if m.pendingDFlash != nil && m.pendingDFlash != s {
		if err := m.flushPendingDFlashLocked(); err != nil {
			return nil, err
		}
	}
	vocabBuf, vocabRows := m.vocabBuf, m.vocabRows
	mapBuf := d.selOutStage
	hasMap := int32(0)
	if d.shortVocabRows > 0 && d.shortVocabBuf != nil {
		vocabBuf = d.shortVocabBuf
		vocabRows = d.shortVocabRows
		mapBuf = d.shortVocabMap
		hasMap = 1
	}
	if vocabBuf == nil || vocabRows <= 0 {
		return nil, fmt.Errorf("Metal DFlash2 requires resident Q4 VocabHead")
	}
	started := time.Now()
	m.ops = m.ops[:0]
	m.useRes = m.useRes[:0]
	m.useWritable = m.useWritable[:0]
	if m.pendingDFlash == s && df.pendingCount > 0 {
		startPos := df.pendingStart
		pCount := df.pendingCount
		df.pendingCount = 0
		m.pendingDFlash = nil
		m.appendDFlashCommitContextLocked(s, startPos, pCount)
	}
	if df.pos != s.kvPos {
		return nil, fmt.Errorf("Metal DFlash2 context position %d != target kvPos %d", df.pos, s.kvPos)
	}
	if !d.maskUploaded || !slices.Equal(d.cachedMask, maskEmbed) {
		copy(d.maskBuf.f32Slice(m.hidden), maskEmbed)
		copy(d.cachedMask, maskEmbed)
		d.maskUploaded = true
	}
	copy(d.blkInStage.f32Slice(m.hidden), anchorEmbed)
	blockSize := count + 1
	m.appendDFlashForwardBlockLocked(s, s.kvPos, blockSize)
	m.appendDFlashMatMulOffLocked(d.selectorProj, d.predOutStage, 4*m.hidden, d.selProjStage, count)

	useTop16 := d.selTopK <= 16
	strideWords := int32(metalRecurrentMoETopKWords)
	logitOff := int32(64)
	invOff := int32(-1)
	if useTop16 {
		strideWords = int32(metalRecurrentMoETopK16OutWords)
		logitOff = 16
		invOff = 32
	}
	if useTop16 && count >= 3 && count <= 8 {
		blocks := min(metalRecurrentMoETopK16Blocks, max(1, (vocabRows+31)/32))
		vg8 := mtlVocabGreedyB8Params{uint32(vocabRows), uint32(m.hidden), uint32(m.hidden), uint32(blocks), uint32(count)}
		m.appendOpLocked(mtlPipeVocabTopK16B8, blocks, 1, 128,
			[]*mtlBuf{vocabBuf, d.predOutStage, m.topkPartBuf}, nil, unsafe.Pointer(&vg8), unsafe.Sizeof(vg8))
		m.appendBarrierLocked()
		vp := mtlVocabParams{uint32(vocabRows), uint32(blocks), 0, 0, 0}
		m.appendOpLocked(mtlPipeVocabTopK16Final, 1, count, 128,
			[]*mtlBuf{m.topkPartBuf, m.topkOutStage}, nil, unsafe.Pointer(&vp), unsafe.Sizeof(vp))
	} else if useTop16 {
		m.appendQ4MatVecLocked(vocabBuf, d.predOutStage, m.logitsBuf, vocabRows, m.hidden, count, m.hidden, 0, 0)
		m.appendBarrierLocked()
		blocks := min(metalRecurrentMoETopK16Blocks, max(1, (vocabRows+127)/128))
		vp := mtlVocabParams{uint32(vocabRows), uint32(blocks), 0, 0, 0}
		m.appendOpLocked(mtlPipeVocabTopK16Part, blocks, count, 128,
			[]*mtlBuf{m.logitsBuf, m.topkPartBuf}, nil, unsafe.Pointer(&vp), unsafe.Sizeof(vp))
		m.appendBarrierLocked()
		m.appendOpLocked(mtlPipeVocabTopK16Final, 1, count, 128,
			[]*mtlBuf{m.topkPartBuf, m.topkOutStage}, nil, unsafe.Pointer(&vp), unsafe.Sizeof(vp))
	} else {
		m.appendQ4MatVecLocked(vocabBuf, d.predOutStage, m.logitsBuf, vocabRows, m.hidden, count, m.hidden, 0, 0)
		m.appendBarrierLocked()
		blocks := min(metalRecurrentMoETopKBlocks, max(1, (vocabRows+255)/256))
		vp := mtlVocabParams{uint32(vocabRows), uint32(blocks), backend.RecurrentMoEBatchMaxSelectedLogits, 0, 0}
		m.appendOpLocked(mtlPipeVocabTopKPart, blocks, count, 256,
			[]*mtlBuf{m.logitsBuf, m.topkPartBuf}, nil, unsafe.Pointer(&vp), unsafe.Sizeof(vp))
		m.appendBarrierLocked()
		m.appendOpLocked(mtlPipeVocabTopKFinal, 1, count, 256,
			[]*mtlBuf{m.topkPartBuf, m.topkOutStage, m.choicesStage}, nil, unsafe.Pointer(&vp), unsafe.Sizeof(vp))
	}
	m.appendBarrierLocked()
	sp := mtlDFlashSelectGreedyParams{
		anchorToken: anchorToken, minCumProb: minCumProb, vocabSize: int32(d.selVocabSize),
		rank: int32(d.selRank), topK: int32(d.selTopK), count: int32(count),
		topKStrideWords: strideWords, logitOffWords: logitOff, invalidWordOff: invOff,
		outputMult: d.selOutputMult, hasShortMap: hasMap,
	}
	m.appendOpLocked(mtlPipeDFlashSelectGreedy, 1, 1, 256,
		[]*mtlBuf{m.topkOutStage, d.selProjStage, d.selPredBuf, d.selSuccBuf, mapBuf, d.selOutStage}, nil,
		unsafe.Pointer(&sp), unsafe.Sizeof(sp))
	if _, err := m.execOpsLocked(); err != nil {
		return nil, err
	}
	rawOut := d.selOutStage.u32Slice(1 + count)
	cnt := int32(rawOut[0])
	if cnt == -1 {
		return nil, fmt.Errorf("Metal DFlash2 non-finite vocab logit in GPU selector")
	}
	if cnt == -2 {
		return nil, fmt.Errorf("Metal DFlash2 anchor token %d out of selector vocab", anchorToken)
	}
	if cnt < 0 || int(cnt) > count {
		return nil, fmt.Errorf("Metal DFlash2 invalid GPU selector count %d", cnt)
	}
	draft := make([]int32, cnt)
	for i := range int(cnt) {
		draft[i] = int32(rawOut[1+i])
	}
	m.stats.MTPDraftTokens += uint64(count)
	m.stats.MTPDraftNanos += uint64(time.Since(started).Nanoseconds())
	return draft, nil
}
