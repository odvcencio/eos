//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"fmt"
	"math"
	"runtime"
	"unsafe"
)

type dfCUDAWeightNVFP4 struct {
	codes  uint64
	scales uint64
	scale2 float32
	rows   int
	cols   int
}

type dfCUDAWeightBF16 struct {
	ptr  uint64
	rows int
	cols int
}

type dfCUDAHostMatrix struct {
	kind   string // "NVFP4" or "BF16"
	offC   int
	offS   int
	lenC   int
	lenS   int
	scale2 float32
	rows   int
	cols   int
}

type dfCUDAHostLayer struct {
	pinned unsafe.Pointer
	heap   []byte
	bytes  int
	q, k, v, o, gate, up, down dfCUDAHostMatrix
	attnConvProj, mlpConvProj  dfCUDAHostMatrix
}

type dfCUDALayer struct {
	inputNorm, postNorm, qNorm, kNorm uint64
	attnConvBase, mlpConvBase         uint64
	attnConvProj, mlpConvProj         dfCUDAWeightBF16
	q, k, v, o, gate, up, down        dfCUDAWeightNVFP4
	staged                            dfCUDAHostLayer
}

// dflash2CUDAEngine runs the 5-layer DFlash-2 speculative drafter natively on CUDA
// in either resident ("gpu", ~1.66 GB VRAM) or pinned-staged ("staged", ~315 MiB
// staging VRAM) mode. The candidate selector codebooks stay in host RAM (0 VRAM)
// because only 1 predecessor + top-K successor rows are read per drafted token.
type dflash2CUDAEngine struct {
	ops    *dflash2CUDAOps
	d      nvfp4Driver
	stream uintptr
	mode   string
	ownsLM bool

	cfg       AssistantConfig
	targetIDs []int
	theta     float32
	eps       float32

	hidden, inter, qDim, kvDim int
	nQ, nKV, headDim, vocab    int
	convK, convG, convOutDim   int
	rank, topK, maxBlock       int
	lmBlocks                   int

	lmDev    devNVFP4
	predBook []float32
	succBook []float32

	fc         dfCUDAWeightNVFP4
	fcStaged   dfCUDAHostLayer
	hiddenNorm uint64
	normW      uint64
	hiddenProj dfCUDAWeightBF16
	layers     []dfCUDALayer

	stageBase uint64
	stageCap  int

	// Reusable device activation buffers sized for maxBlock.
	dConcat     uint64
	dContext    uint64
	dBlockX     uint64
	dNormY      uint64
	dDelta      uint64
	dConvOut    uint64
	dKVIn       uint64
	dQ, dK, dV  uint64
	dAttn, dO   uint64
	dGate, dUp  uint64
	dDown       uint64
	dZ          uint64
	dTopS1Vals  uint64
	dTopS1IDs   uint64
	dTopVals    uint64
	dTopIDs     uint64

	concatHost []float32
	blockHost  []float32
	zHost      []float32
	topVHost   []float32
	topIHost   []int32

	gpuBytes    uint64
	pinnedBytes uint64
}

func dfAlign256(n int) int { return (n + 255) &^ 255 }

func dfPackMatrix(cur int, m *draftLinear) (dfCUDAHostMatrix, int, error) {
	if m.rows <= 0 || m.cols <= 0 || len(m.data) == 0 {
		return dfCUDAHostMatrix{}, 0, fmt.Errorf("dflash2 cuda: missing raw matrix bytes (%s %dx%d) — attach GPU drafter before QuantizeINT8", m.kind, m.rows, m.cols)
	}
	hm := dfCUDAHostMatrix{kind: m.kind, rows: m.rows, cols: m.cols, scale2: m.scale2}
	switch m.kind {
	case "NVFP4":
		if len(m.scales) == 0 {
			return dfCUDAHostMatrix{}, 0, fmt.Errorf("dflash2 cuda: missing NVFP4 scales (%dx%d)", m.rows, m.cols)
		}
		hm.offC = cur
		hm.lenC = len(m.data)
		cur += dfAlign256(len(m.data))
		hm.offS = cur
		hm.lenS = len(m.scales)
		cur += dfAlign256(len(m.scales))
	case "BF16":
		hm.offC = cur
		hm.lenC = len(m.data)
		cur += dfAlign256(len(m.data))
	default:
		return dfCUDAHostMatrix{}, 0, fmt.Errorf("dflash2 cuda: unsupported matrix kind %q", m.kind)
	}
	return hm, cur, nil
}

func dfWriteMatrix(dst []byte, hm dfCUDAHostMatrix, m *draftLinear) {
	copy(dst[hm.offC:hm.offC+hm.lenC], m.data)
	if hm.kind == "NVFP4" {
		copy(dst[hm.offS:hm.offS+hm.lenS], m.scales)
	}
}

func (g *dflash2CUDAEngine) allocDev(dst *uint64, nBytes int) error {
	if nBytes <= 0 {
		return nil
	}
	if err := cudaErr("dflash2 alloc", g.d.alloc(dst, uintptr(nBytes))); err != nil {
		return err
	}
	g.gpuBytes += uint64(nBytes)
	return nil
}

func (g *dflash2CUDAEngine) uploadBytes(raw []byte) (uint64, error) {
	var p uint64
	if err := g.allocDev(&p, len(raw)); err != nil {
		return 0, err
	}
	if err := cudaErr("dflash2 htoD", g.d.htoD(p, unsafe.Pointer(&raw[0]), uintptr(len(raw)))); err != nil {
		_ = g.d.free(p)
		g.gpuBytes -= uint64(len(raw))
		return 0, err
	}
	return p, nil
}

func (g *dflash2CUDAEngine) uploadF32(x []float32) (uint64, error) {
	return g.uploadBytes(unsafe.Slice((*byte)(unsafe.Pointer(&x[0])), len(x)*4))
}

func (g *dflash2CUDAEngine) uploadNVFP4(m *draftLinear) (dfCUDAWeightNVFP4, error) {
	if m.kind != "NVFP4" || len(m.data) == 0 || len(m.scales) == 0 {
		return dfCUDAWeightNVFP4{}, fmt.Errorf("dflash2 cuda: expected raw NVFP4 matrix (%dx%d, kind=%s)", m.rows, m.cols, m.kind)
	}
	c, err := g.uploadBytes(m.data)
	if err != nil {
		return dfCUDAWeightNVFP4{}, err
	}
	s, err := g.uploadBytes(m.scales)
	if err != nil {
		_ = g.d.free(c)
		g.gpuBytes -= uint64(len(m.data))
		return dfCUDAWeightNVFP4{}, err
	}
	return dfCUDAWeightNVFP4{codes: c, scales: s, scale2: m.scale2, rows: m.rows, cols: m.cols}, nil
}

func (g *dflash2CUDAEngine) uploadBF16(m *draftLinear) (dfCUDAWeightBF16, error) {
	if m.kind != "BF16" || len(m.data) == 0 {
		return dfCUDAWeightBF16{}, fmt.Errorf("dflash2 cuda: expected raw BF16 matrix (%dx%d, kind=%s)", m.rows, m.cols, m.kind)
	}
	p, err := g.uploadBytes(m.data)
	if err != nil {
		return dfCUDAWeightBF16{}, err
	}
	return dfCUDAWeightBF16{ptr: p, rows: m.rows, cols: m.cols}, nil
}

func (g *dflash2CUDAEngine) allocPinnedSlab(n int) (unsafe.Pointer, []byte, error) {
	if g.d.hasPinned {
		var p unsafe.Pointer
		if g.d.hostAlloc(&p, uintptr(n), cuHostAllocPortable) == 0 && p != nil {
			g.pinnedBytes += uint64(n)
			return p, unsafe.Slice((*byte)(p), n), nil
		}
	}
	buf := make([]byte, n)
	return nil, buf, nil
}

func newDFlash2CUDAEngine(d nvfp4Driver, info CUDAHardwareInfo, drafter *RealDFlash2Drafter, lmDev devNVFP4, mode string, stream uintptr) (*dflash2CUDAEngine, error) {
	if drafter == nil || drafter.synthetic != nil {
		return nil, fmt.Errorf("dflash2 cuda: real DFlash-2 drafter required")
	}
	c := drafter.Config
	if len(drafter.layers) != c.NumHiddenLayers || len(drafter.layers) == 0 {
		return nil, fmt.Errorf("dflash2 cuda: incomplete drafter layers (%d/%d)", len(drafter.layers), c.NumHiddenLayers)
	}
	if drafter.fc.rows != c.HiddenSize || len(drafter.fc.data) == 0 {
		return nil, fmt.Errorf("dflash2 cuda: raw fc weights missing (attach GPU drafter before QuantizeINT8)")
	}
	if lmDev.codes == 0 || lmDev.scales == 0 || lmDev.rows <= 0 || lmDev.cols != c.HiddenSize {
		return nil, fmt.Errorf("dflash2 cuda: invalid target lm_head device matrix (%dx%d)", lmDev.rows, lmDev.cols)
	}
	if mode == "" || mode == "auto" {
		var freeB, totalB uintptr
		if d.memInfo != nil && d.memInfo(&freeB, &totalB) == 0 && freeB >= (2200<<20) {
			mode = "gpu"
		} else if info.FreeVRAMBytes >= (2200 << 20) {
			mode = "gpu"
		} else {
			mode = "staged"
		}
	}
	if mode != "gpu" && mode != "staged" {
		return nil, fmt.Errorf("dflash2 cuda: invalid mode %q (want auto, gpu, or staged)", mode)
	}

	ops, err := compileDFlash2CUDAOps(d, info)
	if err != nil {
		return nil, err
	}

	convK := c.DFlashConfig.ConvKernelSize
	convG := c.DFlashConfig.ConvGroupSize
	if convK <= 0 || convG <= 0 || c.HiddenSize%convG != 0 {
		ops.close(d)
		return nil, fmt.Errorf("dflash2 cuda: invalid conv geometry (K=%d G=%d H=%d)", convK, convG, c.HiddenSize)
	}
	maxBlock := max(2, c.DFlashConfig.BlockSize)
	if maxBlock > 16 {
		maxBlock = 16
	}
	lmBlocks := min(280, max(1, (lmDev.rows+3)/4))

	g := &dflash2CUDAEngine{
		ops:        ops,
		d:          d,
		stream:     stream,
		mode:       mode,
		cfg:        c,
		targetIDs:  append([]int(nil), drafter.targetIDs...),
		theta:      float32(drafter.theta),
		eps:        float32(c.RMSNormEps),
		hidden:     c.HiddenSize,
		inter:      c.IntermediateSize,
		nQ:         c.NumAttentionHeads,
		nKV:        c.NumKeyValueHeads,
		headDim:    c.HeadDim,
		qDim:       c.NumAttentionHeads * c.HeadDim,
		kvDim:      c.NumKeyValueHeads * c.HeadDim,
		vocab:      lmDev.rows,
		convK:      convK,
		convG:      convG,
		convOutDim: 2 * convK * (c.HiddenSize / convG),
		rank:       c.DFlashConfig.SelectorRank,
		topK:       min(16, max(1, c.DFlashConfig.SelectorTopK)),
		maxBlock:   maxBlock,
		lmBlocks:   lmBlocks,
		lmDev:      lmDev,
		predBook:   drafter.predBook,
		succBook:   drafter.succBook,
		layers:     make([]dfCUDALayer, len(drafter.layers)),
	}
	if g.theta <= 0 {
		g.theta = 500000
	}
	if g.eps <= 0 {
		g.eps = 1e-5
	}

	// Small shared norms + candidate selector hidden projection always stay on GPU (<4 MB).
	var werr error
	if drafter.hiddenNorm != nil {
		if g.hiddenNorm, werr = g.uploadF32(drafter.hiddenNorm); werr != nil {
			g.Close()
			return nil, werr
		}
	}
	if drafter.normW != nil {
		if g.normW, werr = g.uploadF32(drafter.normW); werr != nil {
			g.Close()
			return nil, werr
		}
	}
	if g.rank > 0 {
		if g.hiddenProj, werr = g.uploadBF16(&drafter.hiddenProj); werr != nil {
			g.Close()
			return nil, werr
		}
	}

	if mode == "gpu" {
		if g.fc, werr = g.uploadNVFP4(&drafter.fc); werr != nil {
			g.Close()
			return nil, werr
		}
		for i := range drafter.layers {
			src := &drafter.layers[i]
			dst := &g.layers[i]
			if dst.inputNorm, werr = g.uploadF32(src.inputNorm); werr != nil {
				g.Close()
				return nil, werr
			}
			if dst.postNorm, werr = g.uploadF32(src.postNorm); werr != nil {
				g.Close()
				return nil, werr
			}
			if dst.qNorm, werr = g.uploadF32(src.qNorm); werr != nil {
				g.Close()
				return nil, werr
			}
			if dst.kNorm, werr = g.uploadF32(src.kNorm); werr != nil {
				g.Close()
				return nil, werr
			}
			if src.attentionConv.base != nil {
				if dst.attnConvBase, werr = g.uploadF32(src.attentionConv.base); werr != nil {
					g.Close()
					return nil, werr
				}
				if dst.attnConvProj, werr = g.uploadBF16(&src.attentionConv.proj); werr != nil {
					g.Close()
					return nil, werr
				}
			}
			if src.mlpConv.base != nil {
				if dst.mlpConvBase, werr = g.uploadF32(src.mlpConv.base); werr != nil {
					g.Close()
					return nil, werr
				}
				if dst.mlpConvProj, werr = g.uploadBF16(&src.mlpConv.proj); werr != nil {
					g.Close()
					return nil, werr
				}
			}
			if dst.q, werr = g.uploadNVFP4(&src.q); werr != nil {
				g.Close()
				return nil, werr
			}
			if dst.k, werr = g.uploadNVFP4(&src.k); werr != nil {
				g.Close()
				return nil, werr
			}
			if dst.v, werr = g.uploadNVFP4(&src.v); werr != nil {
				g.Close()
				return nil, werr
			}
			if dst.o, werr = g.uploadNVFP4(&src.o); werr != nil {
				g.Close()
				return nil, werr
			}
			if dst.gate, werr = g.uploadNVFP4(&src.gate); werr != nil {
				g.Close()
				return nil, werr
			}
			if dst.up, werr = g.uploadNVFP4(&src.up); werr != nil {
				g.Close()
				return nil, werr
			}
			if dst.down, werr = g.uploadNVFP4(&src.down); werr != nil {
				g.Close()
				return nil, werr
			}
		}
	} else {
		// Staged mode: pack fc + each layer into portable pinned host slabs and
		// stream them through ONE reusable device staging buffer (~315 MiB).
		maxSlab := 0
		fcHm, fcSize, ferr := dfPackMatrix(0, &drafter.fc)
		if ferr != nil {
			g.Close()
			return nil, ferr
		}
		pin, slab, perr := g.allocPinnedSlab(fcSize)
		if perr != nil {
			g.Close()
			return nil, perr
		}
		dfWriteMatrix(slab, fcHm, &drafter.fc)
		g.fcStaged = dfCUDAHostLayer{pinned: pin, bytes: fcSize, q: fcHm}
		if pin == nil {
			g.fcStaged.heap = slab
		}
		maxSlab = max(maxSlab, fcSize)

		for i := range drafter.layers {
			src := &drafter.layers[i]
			dst := &g.layers[i]
			if dst.inputNorm, werr = g.uploadF32(src.inputNorm); werr != nil {
				g.Close()
				return nil, werr
			}
			if dst.postNorm, werr = g.uploadF32(src.postNorm); werr != nil {
				g.Close()
				return nil, werr
			}
			if dst.qNorm, werr = g.uploadF32(src.qNorm); werr != nil {
				g.Close()
				return nil, werr
			}
			if dst.kNorm, werr = g.uploadF32(src.kNorm); werr != nil {
				g.Close()
				return nil, werr
			}
			if src.attentionConv.base != nil {
				if dst.attnConvBase, werr = g.uploadF32(src.attentionConv.base); werr != nil {
					g.Close()
					return nil, werr
				}
			}
			if src.mlpConv.base != nil {
				if dst.mlpConvBase, werr = g.uploadF32(src.mlpConv.base); werr != nil {
					g.Close()
					return nil, werr
				}
			}
			cur := 0
			var st dfCUDAHostLayer
			for _, pair := range []struct {
				dst *dfCUDAHostMatrix
				src *draftLinear
				req bool
			}{
				{&st.q, &src.q, true},
				{&st.k, &src.k, true},
				{&st.v, &src.v, true},
				{&st.o, &src.o, true},
				{&st.gate, &src.gate, true},
				{&st.up, &src.up, true},
				{&st.down, &src.down, true},
				{&st.attnConvProj, &src.attentionConv.proj, src.attentionConv.base != nil},
				{&st.mlpConvProj, &src.mlpConv.proj, src.mlpConv.base != nil},
			} {
				if !pair.req {
					continue
				}
				hm, next, merr := dfPackMatrix(cur, pair.src)
				if merr != nil {
					g.Close()
					return nil, merr
				}
				*pair.dst = hm
				cur = next
			}
			lp, lbuf, lerr := g.allocPinnedSlab(cur)
			if lerr != nil {
				g.Close()
				return nil, lerr
			}
			for _, pair := range []struct {
				hm  dfCUDAHostMatrix
				src *draftLinear
			}{
				{st.q, &src.q},
				{st.k, &src.k},
				{st.v, &src.v},
				{st.o, &src.o},
				{st.gate, &src.gate},
				{st.up, &src.up},
				{st.down, &src.down},
				{st.attnConvProj, &src.attentionConv.proj},
				{st.mlpConvProj, &src.mlpConv.proj},
			} {
				if pair.hm.rows > 0 {
					dfWriteMatrix(lbuf, pair.hm, pair.src)
				}
			}
			st.bytes = cur
			st.pinned = lp
			if lp == nil {
				st.heap = lbuf
			}
			dst.staged = st
			maxSlab = max(maxSlab, cur)
		}
		g.stageCap = maxSlab
		if werr = g.allocDev(&g.stageBase, maxSlab); werr != nil {
			g.Close()
			return nil, werr
		}
	}

	// Allocate reusable activation scratch sized for maxBlock.
	h, inter, qd, kvd, B := g.hidden, g.inter, g.qDim, g.kvDim, g.maxBlock
	for _, spec := range []struct {
		dst *uint64
		n   int
	}{
		{&g.dConcat, len(g.targetIDs) * h * 4},
		{&g.dContext, h * 4},
		{&g.dBlockX, B * h * 4},
		{&g.dNormY, B * h * 4},
		{&g.dDelta, B * g.convOutDim * 4},
		{&g.dConvOut, B * h * 4},
		{&g.dKVIn, (B + 1) * h * 4},
		{&g.dQ, B * qd * 4},
		{&g.dK, (B + 1) * kvd * 4},
		{&g.dV, (B + 1) * kvd * 4},
		{&g.dAttn, B * qd * 4},
		{&g.dO, B * h * 4},
		{&g.dGate, B * inter * 4},
		{&g.dUp, B * inter * 4},
		{&g.dDown, B * h * 4},
		{&g.dZ, max(1, g.rank) * B * 4},
		{&g.dTopS1Vals, B * g.lmBlocks * g.topK * 4},
		{&g.dTopS1IDs, B * g.lmBlocks * g.topK * 4},
		{&g.dTopVals, B * g.topK * 4},
		{&g.dTopIDs, B * g.topK * 4},
	} {
		if werr = g.allocDev(spec.dst, spec.n); werr != nil {
			g.Close()
			return nil, werr
		}
	}

	g.concatHost = make([]float32, len(g.targetIDs)*h)
	g.blockHost = make([]float32, B*h)
	g.zHost = make([]float32, max(1, g.rank)*B)
	g.topVHost = make([]float32, B*g.topK)
	g.topIHost = make([]int32, B*g.topK)
	return g, nil
}

func (g *dflash2CUDAEngine) stageHostSlab(st *dfCUDAHostLayer) error {
	var src unsafe.Pointer
	if st.pinned != nil {
		src = st.pinned
	} else {
		src = unsafe.Pointer(&st.heap[0])
	}
	if g.stream != 0 && g.d.hasGraphs && st.pinned != nil {
		return cudaErr("dflash2 stage async", g.d.htoDAsync(g.stageBase, src, uintptr(st.bytes), g.stream))
	}
	return cudaErr("dflash2 stage", g.d.htoD(g.stageBase, src, uintptr(st.bytes)))
}

func (g *dflash2CUDAEngine) bindStagedNVFP4(hm dfCUDAHostMatrix) dfCUDAWeightNVFP4 {
	return dfCUDAWeightNVFP4{
		codes:  g.stageBase + uint64(hm.offC),
		scales: g.stageBase + uint64(hm.offS),
		scale2: hm.scale2,
		rows:   hm.rows,
		cols:   hm.cols,
	}
}

func (g *dflash2CUDAEngine) bindStagedBF16(hm dfCUDAHostMatrix) dfCUDAWeightBF16 {
	return dfCUDAWeightBF16{
		ptr:  g.stageBase + uint64(hm.offC),
		rows: hm.rows,
		cols: hm.cols,
	}
}

func (g *dflash2CUDAEngine) launch(k uintptr, gx, gy, gz, threads uint32, params ...unsafe.Pointer) error {
	err := cudaErr("dflash2 launch", g.d.launch(k, gx, gy, gz, threads, 1, 1, 0, g.stream, &params[0], 0))
	runtime.KeepAlive(params)
	return err
}

func (g *dflash2CUDAEngine) htoDF32(dst uint64, src []float32) error {
	n := uintptr(len(src) * 4)
	if g.stream != 0 && g.d.hasGraphs {
		return cudaErr("dflash2 htoDAsync", g.d.htoDAsync(dst, unsafe.Pointer(&src[0]), n, g.stream))
	}
	return cudaErr("dflash2 htoD", g.d.htoD(dst, unsafe.Pointer(&src[0]), n))
}

func (g *dflash2CUDAEngine) DraftBatch(anchor, mask []float32, taps [][]float32, prevTok, maxDraft int, outputMultiplier float32) ([]int, error) {
	if g == nil || g.ops == nil {
		return nil, fmt.Errorf("dflash2 cuda: engine closed")
	}
	if maxDraft <= 0 {
		return nil, nil
	}
	count := min(maxDraft, g.maxBlock-1)
	if count <= 0 || len(anchor) != g.hidden || len(mask) != g.hidden || len(taps) != len(g.targetIDs) {
		return nil, fmt.Errorf("dflash2 cuda: invalid draft geometry (count=%d anchor=%d mask=%d taps=%d/%d)",
			count, len(anchor), len(mask), len(taps), len(g.targetIDs))
	}
	if prevTok < 0 || prevTok >= g.vocab {
		return nil, fmt.Errorf("dflash2 cuda: prevTok %d out of range [0,%d)", prevTok, g.vocab)
	}

	B := count + 1
	for i, tap := range taps {
		if len(tap) != g.hidden {
			return nil, fmt.Errorf("dflash2 cuda: tap %d length %d != %d", i, len(tap), g.hidden)
		}
		copy(g.concatHost[i*g.hidden:(i+1)*g.hidden], tap)
	}
	copy(g.blockHost[:g.hidden], anchor)
	for pos := 1; pos < B; pos++ {
		copy(g.blockHost[pos*g.hidden:(pos+1)*g.hidden], mask)
	}
	if err := g.htoDF32(g.dConcat, g.concatHost); err != nil {
		return nil, err
	}
	if err := g.htoDF32(g.dBlockX, g.blockHost[:B*g.hidden]); err != nil {
		return nil, err
	}

	h32, i32, qd32, kvd32 := int32(g.hidden), int32(g.inter), int32(g.qDim), int32(g.kvDim)
	nq32, nkv32, hd32 := int32(g.nQ), int32(g.nKV), int32(g.headDim)
	b32, b132, c32, one32 := int32(B), int32(B+1), int32(count), int32(1)
	cg32, ck32, zero32 := int32(g.convG), int32(g.convK), int32(0)
	eps, theta := g.eps, g.theta
	concatCols := int32(len(g.targetIDs) * g.hidden)
	bh32 := int32(B * g.hidden)
	bi32 := int32(B * g.inter)
	convOutDim32 := int32(g.convOutDim)

	// 1. Project concatenated target taps -> dContext.
	fcW := g.fc
	if g.mode == "staged" {
		if err := g.stageHostSlab(&g.fcStaged); err != nil {
			return nil, err
		}
		fcW = g.bindStagedNVFP4(g.fcStaged.q)
	}
	fcS2 := fcW.scale2
	if err := g.launch(g.ops.nvfp4, uint32((g.hidden+3)/4), 1, 1, 128,
		unsafe.Pointer(&fcW.codes), unsafe.Pointer(&fcW.scales), unsafe.Pointer(&fcS2),
		unsafe.Pointer(&g.dConcat), unsafe.Pointer(&g.dContext),
		unsafe.Pointer(&h32), unsafe.Pointer(&concatCols), unsafe.Pointer(&one32)); err != nil {
		return nil, err
	}
	if g.hiddenNorm != 0 {
		if err := g.launch(g.ops.rmsnorm, 1, 1, 1, 256,
			unsafe.Pointer(&g.dContext), unsafe.Pointer(&g.hiddenNorm), unsafe.Pointer(&g.dContext),
			unsafe.Pointer(&h32), unsafe.Pointer(&eps), unsafe.Pointer(&one32)); err != nil {
			return nil, err
		}
	}

	// 2. Run all 5 DFlash-2 layers.
	for li := range g.layers {
		l := &g.layers[li]
		qW, kW, vW, oW := l.q, l.k, l.v, l.o
		gateW, upW, downW := l.gate, l.up, l.down
		acProj, mcProj := l.attnConvProj, l.mlpConvProj
		if g.mode == "staged" {
			if err := g.stageHostSlab(&l.staged); err != nil {
				return nil, err
			}
			qW = g.bindStagedNVFP4(l.staged.q)
			kW = g.bindStagedNVFP4(l.staged.k)
			vW = g.bindStagedNVFP4(l.staged.v)
			oW = g.bindStagedNVFP4(l.staged.o)
			gateW = g.bindStagedNVFP4(l.staged.gate)
			upW = g.bindStagedNVFP4(l.staged.up)
			downW = g.bindStagedNVFP4(l.staged.down)
			if l.attnConvBase != 0 {
				acProj = g.bindStagedBF16(l.staged.attnConvProj)
			}
			if l.mlpConvBase != 0 {
				mcProj = g.bindStagedBF16(l.staged.mlpConvProj)
			}
		}

		// Attention branch
		if err := g.launch(g.ops.rmsnorm, uint32(B), 1, 1, 256,
			unsafe.Pointer(&g.dBlockX), unsafe.Pointer(&l.inputNorm), unsafe.Pointer(&g.dNormY),
			unsafe.Pointer(&h32), unsafe.Pointer(&eps), unsafe.Pointer(&b32)); err != nil {
			return nil, err
		}
		attnIn := g.dNormY
		if l.attnConvBase != 0 {
			if err := g.launch(g.ops.bf16, uint32((g.convOutDim+3)/4), 1, 1, 128,
				unsafe.Pointer(&acProj.ptr), unsafe.Pointer(&g.dNormY), unsafe.Pointer(&g.dDelta),
				unsafe.Pointer(&convOutDim32), unsafe.Pointer(&h32), unsafe.Pointer(&b32)); err != nil {
				return nil, err
			}
			if err := g.launch(g.ops.conv, uint32((B*g.hidden+127)/128), 1, 1, 128,
				unsafe.Pointer(&g.dNormY), unsafe.Pointer(&l.attnConvBase), unsafe.Pointer(&g.dDelta),
				unsafe.Pointer(&g.dConvOut), unsafe.Pointer(&h32), unsafe.Pointer(&cg32), unsafe.Pointer(&ck32),
				unsafe.Pointer(&zero32), unsafe.Pointer(&b32)); err != nil {
				return nil, err
			}
			attnIn = g.dConvOut
		}

		// Build KV input: [dContext; attnIn] (B+1 rows).
		if err := g.launch(g.ops.copy, uint32((g.hidden+127)/128), 1, 1, 128,
			unsafe.Pointer(&g.dKVIn), unsafe.Pointer(&g.dContext), unsafe.Pointer(&h32)); err != nil {
			return nil, err
		}
		kvTail := g.dKVIn + uint64(g.hidden*4)
		if err := g.launch(g.ops.copy, uint32((B*g.hidden+127)/128), 1, 1, 128,
			unsafe.Pointer(&kvTail), unsafe.Pointer(&attnIn), unsafe.Pointer(&bh32)); err != nil {
			return nil, err
		}

		qs2, ks2, vs2, os2 := qW.scale2, kW.scale2, vW.scale2, oW.scale2
		if err := g.launch(g.ops.nvfp4, uint32((g.qDim+3)/4), 1, 1, 128,
			unsafe.Pointer(&qW.codes), unsafe.Pointer(&qW.scales), unsafe.Pointer(&qs2),
			unsafe.Pointer(&attnIn), unsafe.Pointer(&g.dQ),
			unsafe.Pointer(&qd32), unsafe.Pointer(&h32), unsafe.Pointer(&b32)); err != nil {
			return nil, err
		}
		if err := g.launch(g.ops.nvfp4, uint32((g.kvDim+3)/4), 1, 1, 128,
			unsafe.Pointer(&kW.codes), unsafe.Pointer(&kW.scales), unsafe.Pointer(&ks2),
			unsafe.Pointer(&g.dKVIn), unsafe.Pointer(&g.dK),
			unsafe.Pointer(&kvd32), unsafe.Pointer(&h32), unsafe.Pointer(&b132)); err != nil {
			return nil, err
		}
		if err := g.launch(g.ops.nvfp4, uint32((g.kvDim+3)/4), 1, 1, 128,
			unsafe.Pointer(&vW.codes), unsafe.Pointer(&vW.scales), unsafe.Pointer(&vs2),
			unsafe.Pointer(&g.dKVIn), unsafe.Pointer(&g.dV),
			unsafe.Pointer(&kvd32), unsafe.Pointer(&h32), unsafe.Pointer(&b132)); err != nil {
			return nil, err
		}
		if err := g.launch(g.ops.attention, uint32(g.nQ), uint32(B), 1, 128,
			unsafe.Pointer(&g.dQ), unsafe.Pointer(&g.dK), unsafe.Pointer(&g.dV),
			unsafe.Pointer(&l.qNorm), unsafe.Pointer(&l.kNorm), unsafe.Pointer(&g.dAttn),
			unsafe.Pointer(&nq32), unsafe.Pointer(&nkv32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&eps), unsafe.Pointer(&theta), unsafe.Pointer(&b32)); err != nil {
			return nil, err
		}
		if err := g.launch(g.ops.nvfp4, uint32((g.hidden+3)/4), 1, 1, 128,
			unsafe.Pointer(&oW.codes), unsafe.Pointer(&oW.scales), unsafe.Pointer(&os2),
			unsafe.Pointer(&g.dAttn), unsafe.Pointer(&g.dO),
			unsafe.Pointer(&h32), unsafe.Pointer(&qd32), unsafe.Pointer(&b32)); err != nil {
			return nil, err
		}
		attnOut := g.dO
		if l.attnConvBase != 0 {
			if err := g.launch(g.ops.conv, uint32((B*g.hidden+127)/128), 1, 1, 128,
				unsafe.Pointer(&g.dO), unsafe.Pointer(&l.attnConvBase), unsafe.Pointer(&g.dDelta),
				unsafe.Pointer(&g.dConvOut), unsafe.Pointer(&h32), unsafe.Pointer(&cg32), unsafe.Pointer(&ck32),
				unsafe.Pointer(&one32), unsafe.Pointer(&b32)); err != nil {
				return nil, err
			}
			attnOut = g.dConvOut
		}
		if err := g.launch(g.ops.residual, uint32((B*g.hidden+127)/128), 1, 1, 128,
			unsafe.Pointer(&g.dBlockX), unsafe.Pointer(&attnOut), unsafe.Pointer(&bh32)); err != nil {
			return nil, err
		}

		// MLP branch
		if err := g.launch(g.ops.rmsnorm, uint32(B), 1, 1, 256,
			unsafe.Pointer(&g.dBlockX), unsafe.Pointer(&l.postNorm), unsafe.Pointer(&g.dNormY),
			unsafe.Pointer(&h32), unsafe.Pointer(&eps), unsafe.Pointer(&b32)); err != nil {
			return nil, err
		}
		mlpIn := g.dNormY
		if l.mlpConvBase != 0 {
			if err := g.launch(g.ops.bf16, uint32((g.convOutDim+3)/4), 1, 1, 128,
				unsafe.Pointer(&mcProj.ptr), unsafe.Pointer(&g.dNormY), unsafe.Pointer(&g.dDelta),
				unsafe.Pointer(&convOutDim32), unsafe.Pointer(&h32), unsafe.Pointer(&b32)); err != nil {
				return nil, err
			}
			if err := g.launch(g.ops.conv, uint32((B*g.hidden+127)/128), 1, 1, 128,
				unsafe.Pointer(&g.dNormY), unsafe.Pointer(&l.mlpConvBase), unsafe.Pointer(&g.dDelta),
				unsafe.Pointer(&g.dConvOut), unsafe.Pointer(&h32), unsafe.Pointer(&cg32), unsafe.Pointer(&ck32),
				unsafe.Pointer(&zero32), unsafe.Pointer(&b32)); err != nil {
				return nil, err
			}
			mlpIn = g.dConvOut
		}
		gs2, us2, ds2 := gateW.scale2, upW.scale2, downW.scale2
		if err := g.launch(g.ops.nvfp4, uint32((g.inter+3)/4), 1, 1, 128,
			unsafe.Pointer(&gateW.codes), unsafe.Pointer(&gateW.scales), unsafe.Pointer(&gs2),
			unsafe.Pointer(&mlpIn), unsafe.Pointer(&g.dGate),
			unsafe.Pointer(&i32), unsafe.Pointer(&h32), unsafe.Pointer(&b32)); err != nil {
			return nil, err
		}
		if err := g.launch(g.ops.nvfp4, uint32((g.inter+3)/4), 1, 1, 128,
			unsafe.Pointer(&upW.codes), unsafe.Pointer(&upW.scales), unsafe.Pointer(&us2),
			unsafe.Pointer(&mlpIn), unsafe.Pointer(&g.dUp),
			unsafe.Pointer(&i32), unsafe.Pointer(&h32), unsafe.Pointer(&b32)); err != nil {
			return nil, err
		}
		if err := g.launch(g.ops.swiglu, uint32((B*g.inter+127)/128), 1, 1, 128,
			unsafe.Pointer(&g.dGate), unsafe.Pointer(&g.dUp), unsafe.Pointer(&bi32)); err != nil {
			return nil, err
		}
		if err := g.launch(g.ops.nvfp4, uint32((g.hidden+3)/4), 1, 1, 128,
			unsafe.Pointer(&downW.codes), unsafe.Pointer(&downW.scales), unsafe.Pointer(&ds2),
			unsafe.Pointer(&g.dGate), unsafe.Pointer(&g.dDown),
			unsafe.Pointer(&h32), unsafe.Pointer(&i32), unsafe.Pointer(&b32)); err != nil {
			return nil, err
		}
		mlpOut := g.dDown
		if l.mlpConvBase != 0 {
			if err := g.launch(g.ops.conv, uint32((B*g.hidden+127)/128), 1, 1, 128,
				unsafe.Pointer(&g.dDown), unsafe.Pointer(&l.mlpConvBase), unsafe.Pointer(&g.dDelta),
				unsafe.Pointer(&g.dConvOut), unsafe.Pointer(&h32), unsafe.Pointer(&cg32), unsafe.Pointer(&ck32),
				unsafe.Pointer(&one32), unsafe.Pointer(&b32)); err != nil {
				return nil, err
			}
			mlpOut = g.dConvOut
		}
		if err := g.launch(g.ops.residual, uint32((B*g.hidden+127)/128), 1, 1, 128,
			unsafe.Pointer(&g.dBlockX), unsafe.Pointer(&mlpOut), unsafe.Pointer(&bh32)); err != nil {
			return nil, err
		}
	}

	// 3. Final norm on rows 1..count -> dNormY.
	draftRowsPtr := g.dBlockX + uint64(g.hidden*4)
	if g.normW != 0 {
		if err := g.launch(g.ops.rmsnorm, uint32(count), 1, 1, 256,
			unsafe.Pointer(&draftRowsPtr), unsafe.Pointer(&g.normW), unsafe.Pointer(&g.dNormY),
			unsafe.Pointer(&h32), unsafe.Pointer(&eps), unsafe.Pointer(&c32)); err != nil {
			return nil, err
		}
	} else {
		ch32 := int32(count * g.hidden)
		if err := g.launch(g.ops.copy, uint32((count*g.hidden+127)/128), 1, 1, 128,
			unsafe.Pointer(&g.dNormY), unsafe.Pointer(&draftRowsPtr), unsafe.Pointer(&ch32)); err != nil {
			return nil, err
		}
	}

	// 4. Batched hidden_projection (BF16) -> dZ [count, rank].
	if g.rank > 0 {
		r32 := int32(g.rank)
		if err := g.launch(g.ops.bf16, uint32((g.rank+3)/4), 1, 1, 128,
			unsafe.Pointer(&g.hiddenProj.ptr), unsafe.Pointer(&g.dNormY), unsafe.Pointer(&g.dZ),
			unsafe.Pointer(&r32), unsafe.Pointer(&h32), unsafe.Pointer(&c32)); err != nil {
			return nil, err
		}
	}

	// 5. ONE batched NVFP4 LM-head top-K pass over all count rows!
	v32, k32, nb32 := int32(g.vocab), int32(g.topK), int32(g.lmBlocks)
	lmS2 := g.lmDev.scale2
	if err := g.launch(g.ops.topk1, uint32(g.lmBlocks), 1, 1, 128,
		unsafe.Pointer(&g.lmDev.codes), unsafe.Pointer(&g.lmDev.scales), unsafe.Pointer(&lmS2),
		unsafe.Pointer(&g.dNormY), unsafe.Pointer(&g.dTopS1Vals), unsafe.Pointer(&g.dTopS1IDs),
		unsafe.Pointer(&v32), unsafe.Pointer(&h32), unsafe.Pointer(&c32), unsafe.Pointer(&k32)); err != nil {
		return nil, err
	}
	if err := g.launch(g.ops.topk2, uint32(count), 1, 1, 128,
		unsafe.Pointer(&g.dTopS1Vals), unsafe.Pointer(&g.dTopS1IDs),
		unsafe.Pointer(&g.dTopVals), unsafe.Pointer(&g.dTopIDs),
		unsafe.Pointer(&nb32), unsafe.Pointer(&c32), unsafe.Pointer(&k32)); err != nil {
		return nil, err
	}

	// 6. Tiny DtoH of top-K shortlist + z vectors.
	if g.stream != 0 {
		if err := cudaErr("dflash2 sync", g.d.streamSync(g.stream)); err != nil {
			return nil, err
		}
	}
	if err := cudaErr("dflash2 read topV", g.d.dtoH(unsafe.Pointer(&g.topVHost[0]), g.dTopVals, uintptr(count*g.topK*4))); err != nil {
		return nil, err
	}
	if err := cudaErr("dflash2 read topI", g.d.dtoH(unsafe.Pointer(&g.topIHost[0]), g.dTopIDs, uintptr(count*g.topK*4))); err != nil {
		return nil, err
	}
	if g.rank > 0 {
		if err := cudaErr("dflash2 read z", g.d.dtoH(unsafe.Pointer(&g.zHost[0]), g.dZ, uintptr(count*g.rank*4))); err != nil {
			return nil, err
		}
	}

	// 7. Exact CPU rank-256 candidate selection (0 bytes VRAM for 207 MB codebooks).
	mult := outputMultiplier
	if mult == 0 {
		mult = 1
	}
	draft := make([]int, 0, count)
	prev := prevTok
	for pos := 0; pos < count; pos++ {
		bestID, bestScore := -1, float32(math.Inf(-1))
		var pred []float32
		var z []float32
		if g.rank > 0 && len(g.predBook) == g.vocab*g.rank && len(g.succBook) == g.vocab*g.rank {
			pred = g.predBook[prev*g.rank : (prev+1)*g.rank]
			z = g.zHost[pos*g.rank : (pos+1)*g.rank]
		}
		for j := 0; j < g.topK; j++ {
			id := int(g.topIHost[pos*g.topK+j])
			if id < 0 || id >= g.vocab {
				continue
			}
			s := g.topVHost[pos*g.topK+j] * mult
			if pred != nil {
				succ := g.succBook[id*g.rank : (id+1)*g.rank]
				for r := 0; r < g.rank; r++ {
					s += z[r] * pred[r] * succ[r]
				}
			}
			if math.IsNaN(float64(s)) || math.IsInf(float64(s), 0) {
				return draft, nil
			}
			if s > bestScore {
				bestID, bestScore = id, s
			}
		}
		if bestID < 0 {
			break
		}
		draft = append(draft, bestID)
		prev = bestID
	}
	return draft, nil
}

func (g *dflash2CUDAEngine) Mode() string {
	if g == nil {
		return ""
	}
	return g.mode
}

func (g *dflash2CUDAEngine) GPUBytes() uint64 {
	if g == nil {
		return 0
	}
	return g.gpuBytes
}

func (g *dflash2CUDAEngine) PinnedBytes() uint64 {
	if g == nil {
		return 0
	}
	return g.pinnedBytes
}

func (g *dflash2CUDAEngine) Close() {
	if g == nil {
		return
	}
	free := func(p *uint64) {
		if *p != 0 && g.d.free != nil {
			_ = g.d.free(*p)
			*p = 0
		}
	}
	freePin := func(st *dfCUDAHostLayer) {
		if st.pinned != nil && g.d.hostFree != nil {
			_ = g.d.hostFree(st.pinned)
			st.pinned = nil
		}
		st.heap = nil
	}
	free(&g.fc.codes)
	free(&g.fc.scales)
	freePin(&g.fcStaged)
	free(&g.hiddenNorm)
	free(&g.normW)
	free(&g.hiddenProj.ptr)
	free(&g.stageBase)
	for i := range g.layers {
		l := &g.layers[i]
		free(&l.inputNorm)
		free(&l.postNorm)
		free(&l.qNorm)
		free(&l.kNorm)
		free(&l.attnConvBase)
		free(&l.mlpConvBase)
		free(&l.attnConvProj.ptr)
		free(&l.mlpConvProj.ptr)
		for _, w := range []*dfCUDAWeightNVFP4{&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down} {
			free(&w.codes)
			free(&w.scales)
		}
		freePin(&l.staged)
	}
	for _, p := range []*uint64{
		&g.dConcat, &g.dContext, &g.dBlockX, &g.dNormY, &g.dDelta, &g.dConvOut, &g.dKVIn,
		&g.dQ, &g.dK, &g.dV, &g.dAttn, &g.dO, &g.dGate, &g.dUp, &g.dDown, &g.dZ,
		&g.dTopS1Vals, &g.dTopS1IDs, &g.dTopVals, &g.dTopIDs,
	} {
		free(p)
	}
	if g.ops != nil {
		g.ops.close(g.d)
		g.ops = nil
	}
	g.gpuBytes = 0
	g.pinnedBytes = 0
}
