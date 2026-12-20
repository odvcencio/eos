//go:build darwin && cgo

package museglimmer

import (
	"encoding/binary"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
	"time"
	"unsafe"
)

func gmdtPackNVFP4(rng *rand.Rand, rows, cols int) ([]byte, []byte, float32) {
	rowBytes := cols / 2
	nGroups := cols / 16
	codes := make([]byte, rows*rowBytes)
	scales := make([]byte, rows*nGroups)
	for i := range codes {
		// Valid E2M1 nibbles (avoid -0 clutter slightly, still test all 16 codes).
		codes[i] = byte(rng.Intn(256))
	}
	// Moderate positive UE4M3 scales (0x20..0x40 => ~0.25..2.0) to stay realistic and avoid overflow.
	for i := range scales {
		scales[i] = byte(0x20 + rng.Intn(0x21))
	}
	return codes, scales, 0.05
}

func gmdtF32ToBF16(src []float32) []byte {
	out := make([]byte, len(src)*2)
	for i, v := range src {
		bits := math.Float32bits(v)
		// Round to nearest even.
		rounding := uint32(0x7fff) + ((bits >> 16) & 1)
		bf := uint16((bits + rounding) >> 16)
		binary.LittleEndian.PutUint16(out[i*2:i*2+2], bf)
	}
	return out
}

func gmdtMakeSmallRealDFlash2(t *testing.T, rng *rand.Rand) (*RealDFlash2Drafter, []byte, []byte, float32) {
	t.Helper()
	const (
		h     = 128
		inter = 256
		nQ    = 4
		nKV   = 2
		hd    = 32
		vocab = 512
		rank  = 16
		topK  = 8
		block = 8
		convK = 2
		convG = 16
	)
	convOut := 2 * convK * (h / convG)
	cfg := AssistantConfig{
		HiddenSize:        h,
		IntermediateSize:  inter,
		NumHiddenLayers:   2,
		NumAttentionHeads: nQ,
		NumKeyValueHeads:  nKV,
		HeadDim:           hd,
		RMSNormEps:        1e-5,
		VocabSize:         vocab,
		SlidingWindow:     64,
		DFlashConfig: DFlash2Config{
			BlockSize:      block,
			TargetLayerIDs: []int{1, 3},
			ConvKernelSize: convK,
			ConvGroupSize:  convG,
			SelectorRank:   rank,
			SelectorTopK:   topK,
		},
	}
	randF32 := func(n int, scale float64) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = float32(rng.NormFloat64() * scale)
		}
		return s
	}
	mkNVFP4 := func(rows, cols int) draftLinear {
		c, s, s2 := gmdtPackNVFP4(rng, rows, cols)
		return draftLinear{realLinear: realLinear{kind: "NVFP4", rows: rows, cols: cols, data: c, scales: s, scale2: s2}}
	}
	mkBF16 := func(rows, cols int) draftLinear {
		b := gmdtF32ToBF16(randF32(rows*cols, 0.05))
		return draftLinear{realLinear: realLinear{kind: "BF16", rows: rows, cols: cols, data: b}}
	}
	d := &RealDFlash2Drafter{
		Config:     cfg,
		targetIDs:  []int{1, 3},
		theta:      500000,
		fc:         mkNVFP4(h, 2*h),
		hiddenNorm: randF32(h, 1.0),
		normW:      randF32(h, 1.0),
		hiddenProj: mkBF16(rank, h),
		predBook:   randF32(vocab*rank, 0.1),
		succBook:   randF32(vocab*rank, 0.1),
		layers:     make([]draftLayer, 2),
	}
	for i := range d.layers {
		d.layers[i] = draftLayer{
			inputNorm:     randF32(h, 1.0),
			postNorm:      randF32(h, 1.0),
			qNorm:         randF32(hd, 1.0),
			kNorm:         randF32(hd, 1.0),
			q:             mkNVFP4(nQ*hd, h),
			k:             mkNVFP4(nKV*hd, h),
			v:             mkNVFP4(nKV*hd, h),
			o:             mkNVFP4(h, nQ*hd),
			gate:          mkNVFP4(inter, h),
			up:            mkNVFP4(inter, h),
			down:          mkNVFP4(h, inter),
			attentionConv: draftConv{base: randF32(2*convK*h, 0.05), proj: mkBF16(convOut, h)},
			mlpConv:       draftConv{base: randF32(2*convK*h, 0.05), proj: mkBF16(convOut, h)},
		}
	}
	lmC, lmS, lmS2 := gmdtPackNVFP4(rng, vocab, h)
	d.lmHead = draftLinear{realLinear: realLinear{kind: "NVFP4", rows: vocab, cols: h, data: lmC, scales: lmS, scale2: lmS2}}
	return d, lmC, lmS, lmS2
}

func gmdtSelectFromCPU(t *testing.T, d *RealDFlash2Drafter, hs [][]float32, lmC, lmS []byte, lmS2 float32, prevTok int, mult, softcap float32) ([]int, [][]int, [][]float32) {
	t.Helper()
	vocab := d.Config.VocabSize
	h := d.Config.HiddenSize
	lmF32, err := DequantNVFP4(lmC, lmS, lmS2, vocab, h)
	if err != nil {
		t.Fatal(err)
	}
	topK := d.Config.DFlashConfig.SelectorTopK
	draft := make([]int, 0, len(hs)-1)
	topIDs := make([][]int, len(hs)-1)
	topVals := make([][]float32, len(hs)-1)
	prev := prevTok
	for pos := 1; pos < len(hs); pos++ {
		logits := make([]float32, vocab)
		for v := 0; v < vocab; v++ {
			var s float32
			row := lmF32[v*h : (v+1)*h]
			hv := hs[pos]
			for c := 0; c < h; c++ {
				s += row[c] * hv[c]
			}
			logits[v] = s
		}
		// Extract top-K raw logits.
		ids := make([]int, topK)
		vals := make([]float32, topK)
		for j := 0; j < topK; j++ {
			vals[j] = float32(math.Inf(-1))
			ids[j] = math.MaxInt32
		}
		for v, lv := range logits {
			if lv < vals[topK-1] || (lv == vals[topK-1] && v >= ids[topK-1]) {
				continue
			}
			p := topK - 1
			for p > 0 && (lv > vals[p-1] || (lv == vals[p-1] && v < ids[p-1])) {
				vals[p] = vals[p-1]
				ids[p] = ids[p-1]
				p--
			}
			vals[p] = lv
			ids[p] = v
		}
		topIDs[pos-1] = ids
		topVals[pos-1] = vals
		// Match dflash2_metal_darwin.go candidate selection.
		z := d.hiddenProj.apply(hs[pos])
		pred := d.predBook[prev*d.Config.DFlashConfig.SelectorRank : (prev+1)*d.Config.DFlashConfig.SelectorRank]
		bestID, bestScore := -1, float32(math.Inf(-1))
		for j := 0; j < topK; j++ {
			id := ids[j]
			s := vals[j] * mult
			if softcap > 0 {
				s = softcap * float32(math.Tanh(float64(s/softcap)))
			}
			succ := d.succBook[id*d.Config.DFlashConfig.SelectorRank : (id+1)*d.Config.DFlashConfig.SelectorRank]
			for r := 0; r < d.Config.DFlashConfig.SelectorRank; r++ {
				s += z[r] * pred[r] * succ[r]
			}
			if s > bestScore {
				bestID, bestScore = id, s
			}
		}
		draft = append(draft, bestID)
		prev = bestID
	}
	return draft, topIDs, topVals
}

func TestDFlash2MetalEngineParityAndDeviceTaps(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	rng := rand.New(rand.NewSource(42))
	df, lmC, lmS, lmS2 := gmdtMakeSmallRealDFlash2(t, rng)
	dev := gmdTestDefaultDevice()
	if dev == nil {
		t.Fatal("nil Metal device")
	}
	defer gmdTestRelease(dev)
	queue := gmdTestNewQueue(dev)
	if queue == nil {
		t.Fatal("nil Metal queue")
	}
	defer gmdTestRelease(queue)

	dLmC := gmdTestAllocShared(dev, lmC)
	dLmS := gmdTestAllocShared(dev, lmS)
	defer gmdTestRelease(dLmC)
	defer gmdTestRelease(dLmS)

	eng, err := newDFlash2MetalEngine(dev, queue, dLmC, dLmS, lmS2, df)
	if err != nil {
		t.Fatalf("newDFlash2MetalEngine: %v", err)
	}
	defer eng.Close()

	h := df.Config.HiddenSize
	nTaps := len(df.targetIDs)
	randVec := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64() * 0.3)
		}
		return v
	}
	mkRows := func(n int) [][][]float32 {
		rows := make([][][]float32, n)
		for r := range rows {
			rows[r] = make([][]float32, nTaps)
			for ti := range rows[r] {
				rows[r][ti] = randVec(h)
			}
		}
		return rows
	}

	prefixRows := mkRows(19)
	tailRows := mkRows(5)
	anchor := randVec(h)
	mask := randVec(h)
	const prevTok, maxDraft = 7, 7
	const mult, softcap = float32(1.0), float32(30.0)

	// Reference CPU path.
	df.ResetContext()
	if err := df.IngestContext(prefixRows); err != nil {
		t.Fatalf("CPU IngestContext: %v", err)
	}
	hs := df.draftRowsWithContext(anchor, mask, tailRows, maxDraft)
	if hs == nil {
		t.Fatal("CPU draftRowsWithContext returned nil")
	}
	wantDraft, wantIDs, wantVals := gmdtSelectFromCPU(t, df, hs, lmC, lmS, lmS2, prevTok, mult, softcap)

	// Metal host path.
	eng.ResetContext()
	if err := eng.IngestContext(prefixRows); err != nil {
		t.Fatalf("Metal IngestContext: %v", err)
	}
	gotDraft, err := eng.DraftBatchWithContext(anchor, mask, tailRows, prevTok, maxDraft, mult, softcap)
	if err != nil {
		t.Fatalf("Metal DraftBatchWithContext: %v", err)
	}

	var maxDiff float32
	idMatches, totalSlots := 0, 0
	for pos := 0; pos < maxDraft; pos++ {
		for j := 0; j < eng.topK; j++ {
			gv := eng.topVHost[pos*eng.topK+j]
			wv := wantVals[pos][j]
			if d := float32(math.Abs(float64(gv - wv))); d > maxDiff {
				maxDiff = d
			}
			gi := int(eng.topIHost[pos*eng.topK+j])
			if gi == wantIDs[pos][j] {
				idMatches++
			}
			totalSlots++
		}
	}
	draftMatches := 0
	for i := range wantDraft {
		if i < len(gotDraft) && gotDraft[i] == wantDraft[i] {
			draftMatches++
		}
	}
	t.Logf("HOST PARITY: maxTopKValDiff=%.5f topKExact=%d/%d draftMatch=%d/%d want=%v got=%v",
		maxDiff, idMatches, totalSlots, draftMatches, len(wantDraft), wantDraft, gotDraft)
	if maxDiff > 0.15 {
		t.Errorf("host maxTopKValDiff=%.5f > 0.15", maxDiff)
	}
	if draftMatches < len(wantDraft)-1 {
		t.Errorf("host draft match too low: %d/%d (want=%v got=%v)", draftMatches, len(wantDraft), wantDraft, gotDraft)
	}

	// Zero-copy device-tap path: pack prefixRows [nTaps, capRows, h] and tailRows [nTaps, capRows, h]
	// into shared Metal buffers matching target engine's dTaps layout, plus dAnchor.
	packDev := func(rows [][][]float32, capRows int) []byte {
		f := make([]float32, nTaps*capRows*h)
		for r, taps := range rows {
			for ti, tap := range taps {
				copy(f[(ti*capRows+r)*h:(ti*capRows+r+1)*h], tap)
			}
		}
		return unsafe.Slice((*byte)(unsafe.Pointer(&f[0])), len(f)*4)
	}
	const prefixCap, tailCap = 32, 16
	dPrefix := gmdTestAllocShared(dev, packDev(prefixRows, prefixCap))
	dTail := gmdTestAllocShared(dev, packDev(tailRows, tailCap))
	anchorBytes := unsafe.Slice((*byte)(unsafe.Pointer(&anchor[0])), len(anchor)*4)
	dAnchor := gmdTestAllocShared(dev, anchorBytes)
	defer gmdTestRelease(dPrefix)
	defer gmdTestRelease(dTail)
	defer gmdTestRelease(dAnchor)

	eng.ResetContext()
	eng.SetMask(mask)
	if err := eng.IngestContextDevice(dPrefix, prefixCap, 0, len(prefixRows)); err != nil {
		t.Fatalf("Metal IngestContextDevice: %v", err)
	}
	devDraft, err := eng.DraftBatchWithDeviceTaps(dAnchor, mask, dTail, tailCap, 0, len(tailRows), prevTok, maxDraft, mult, softcap)
	if err != nil {
		t.Fatalf("Metal DraftBatchWithDeviceTaps: %v", err)
	}
	var devMaxDiff float32
	devIDMatches, devDraftMatches := 0, 0
	for pos := 0; pos < maxDraft; pos++ {
		for j := 0; j < eng.topK; j++ {
			gv := eng.topVHost[pos*eng.topK+j]
			wv := wantVals[pos][j]
			if d := float32(math.Abs(float64(gv - wv))); d > devMaxDiff {
				devMaxDiff = d
			}
			if int(eng.topIHost[pos*eng.topK+j]) == wantIDs[pos][j] {
				devIDMatches++
			}
		}
	}
	for i := range wantDraft {
		if i < len(devDraft) && devDraft[i] == wantDraft[i] {
			devDraftMatches++
		}
	}
	t.Logf("DEV-TAP PARITY: maxTopKValDiff=%.5f topKExact=%d/%d draftMatch=%d/%d want=%v got=%v",
		devMaxDiff, devIDMatches, totalSlots, devDraftMatches, len(wantDraft), wantDraft, devDraft)
	if devMaxDiff > 0.15 {
		t.Errorf("dev-tap maxTopKValDiff=%.5f > 0.15", devMaxDiff)
	}
	if devDraftMatches < len(wantDraft)-1 {
		t.Errorf("dev-tap draft match too low: %d/%d (want=%v got=%v)", devDraftMatches, len(wantDraft), wantDraft, devDraft)
	}
	// Verify device-tap path matches host path EXACTLY bit-for-bit!
	if len(devDraft) != len(gotDraft) {
		t.Errorf("dev-tap draft len %d != host %d", len(devDraft), len(gotDraft))
	} else {
		for i := range gotDraft {
			if devDraft[i] != gotDraft[i] {
				t.Errorf("dev-tap vs host mismatch at %d: dev=%d host=%d", i, devDraft[i], gotDraft[i])
			}
		}
	}
}

func TestDFlash2MetalRealCheckpointBench(t *testing.T) {
	dir := os.Getenv("EOS_GLIMMER_DFLASH_DIR")
	if dir == "" {
		t.Skip("EOS_GLIMMER_DFLASH_DIR not set")
	}
	if _, err := os.Stat(filepath.Join(dir, "model.safetensors")); err != nil {
		t.Skipf("real DFlash-2 assistant not present at %s: %v", dir, err)
	}
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}

	tLoad := time.Now()
	df, err := LoadDFlash2Assistant(dir)
	if err != nil {
		t.Fatalf("LoadDFlash2Assistant: %v", err)
	}
	t.Logf("Loaded real DFlash-2 assistant in %.2fs: hidden=%d inter=%d layers=%d nQ=%d nKV=%d hd=%d vocab=%d nTaps=%d block=%d rank=%d topK=%d window=%d",
		time.Since(tLoad).Seconds(),
		df.Config.HiddenSize, df.Config.IntermediateSize, df.Config.NumHiddenLayers,
		df.Config.NumAttentionHeads, df.Config.NumKeyValueHeads, df.Config.HeadDim,
		df.Config.VocabSize, len(df.targetIDs), df.Config.DFlashConfig.BlockSize,
		df.Config.DFlashConfig.SelectorRank, df.Config.DFlashConfig.SelectorTopK,
		df.Config.EffectiveSlidingWindow())

	dev := gmdTestDefaultDevice()
	if dev == nil {
		t.Fatal("nil Metal device")
	}
	defer gmdTestRelease(dev)
	queue := gmdTestNewQueue(dev)
	if queue == nil {
		t.Fatal("nil Metal queue")
	}
	defer gmdTestRelease(queue)

	h := df.Config.HiddenSize
	vocab := df.Config.VocabSize
	rng := rand.New(rand.NewSource(7))
	lmC, lmS, lmS2 := gmdtPackNVFP4(rng, vocab, h)
	dLmC := gmdTestAllocShared(dev, lmC)
	dLmS := gmdTestAllocShared(dev, lmS)
	if dLmC == nil || dLmS == nil {
		t.Fatalf("failed to allocate synthetic target lm_head (%d + %d bytes)", len(lmC), len(lmS))
	}
	defer gmdTestRelease(dLmC)
	defer gmdTestRelease(dLmS)

	tInit := time.Now()
	eng, err := newDFlash2MetalEngine(dev, queue, dLmC, dLmS, lmS2, df)
	if err != nil {
		t.Fatalf("newDFlash2MetalEngine: %v", err)
	}
	defer eng.Close()
	t.Logf("Metal DFlash-2 init %.2fs | assistant=%.1f MiB lm_head=%.1f MiB",
		time.Since(tInit).Seconds(), float64(eng.MetalBytes())/(1024*1024), float64(len(lmC)+len(lmS))/(1024*1024))

	randVec := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64() * 0.25)
		}
		return v
	}
	mkRows := func(n int) [][][]float32 {
		rows := make([][][]float32, n)
		for r := range rows {
			rows[r] = make([][]float32, len(df.targetIDs))
			for ti := range rows[r] {
				rows[r][ti] = randVec(h)
			}
		}
		return rows
	}

	// Benchmark IngestContext(1, 8, 64) rows.
	for _, nRows := range []int{1, 8, 64} {
		rows := mkRows(nRows)
		eng.ResetContext()
		if err := eng.IngestContext(rows); err != nil {
			t.Fatalf("warmup IngestContext(%d): %v", nRows, err)
		}
		const iters = 10
		t0 := time.Now()
		for i := 0; i < iters; i++ {
			eng.ResetContext()
			if err := eng.IngestContext(rows); err != nil {
				t.Fatalf("IngestContext(%d): %v", nRows, err)
			}
		}
		ms := float64(time.Since(t0).Microseconds()) / 1000.0 / iters
		t.Logf("REAL DFlash-2 HOST IngestContext(%2d rows): %.3f ms (%.3f ms/row)", nRows, ms, ms/float64(nRows))
	}

	// Benchmark DraftBatchWithContext (B=8 => count=7 draft tokens) with ctxLen=64 and 1 new tap row.
	ctxRows := mkRows(64)
	oneTap := mkRows(1)
	anchor := randVec(h)
	mask := randVec(h)
	mult := df.Config.DFlashConfig.EffectiveOutputMultiplier()
	softcap := df.Config.DFlashConfig.EffectiveFinalLogitSoftcapping()

	for _, nNew := range []int{0, 1} {
		var newTaps [][][]float32
		if nNew > 0 {
			newTaps = oneTap
		}
		// Warmup
		eng.ResetContext()
		if err := eng.IngestContext(ctxRows); err != nil {
			t.Fatal(err)
		}
		if _, err := eng.DraftBatchWithContext(anchor, mask, newTaps, 100, 7, mult, softcap); err != nil {
			t.Fatal(err)
		}
		const iters = 10
		var totalUs int64
		var last []int
		for i := 0; i < iters; i++ {
			eng.ResetContext()
			if err := eng.IngestContext(ctxRows); err != nil {
				t.Fatal(err)
			}
			t0 := time.Now()
			last, err = eng.DraftBatchWithContext(anchor, mask, newTaps, 100, 7, mult, softcap)
			totalUs += time.Since(t0).Microseconds()
			if err != nil {
				t.Fatal(err)
			}
		}
		ms := float64(totalUs) / 1000.0 / iters
		t.Logf("REAL DFlash-2 HOST DraftBatchWithContext(B=8, 7 drafts, ctx=64, newTaps=%d, vocab=%d): %.3f ms/draft-round (%.3f ms/tok) draft=%v",
			nNew, vocab, ms, ms/7.0, last)
	}
	bd := eng.benchBreakdown(64, 7, 3, 10)
	layerSum := bd[0] + bd[1] + bd[2] + bd[3] + bd[4] + 2*bd[5]
	t.Logf("REAL DFlash-2 BREAKDOWN 1L (ctx=64, B=8): qkv=%.3f gqa=%.3f o=%.3f gu=%.3f down=%.3f normConv=%.3f (x2) | 1L=%.3f (5L=%.3f) | lmS1=%.3f lmS2=%.3f hiddenProj=%.3f f16=%.3f",
		bd[0], bd[1], bd[2], bd[3], bd[4], bd[5], layerSum, 5*layerSum, bd[6], bd[7], bd[9], bd[8])

	// Zero-copy device-tap benchmark on the REAL 1.87 GB checkpoint!
	nTaps := len(df.targetIDs)
	const devCap = 64
	devTapF32 := make([]float32, nTaps*devCap*h)
	for r, taps := range ctxRows {
		for ti, tap := range taps {
			copy(devTapF32[(ti*devCap+r)*h:(ti*devCap+r+1)*h], tap)
		}
	}
	dDevTaps := gmdTestAllocShared(dev, unsafe.Slice((*byte)(unsafe.Pointer(&devTapF32[0])), len(devTapF32)*4))
	oneTapF32 := make([]float32, nTaps*devCap*h)
	for ti, tap := range oneTap[0] {
		copy(oneTapF32[ti*devCap*h:(ti*devCap+1)*h], tap)
	}
	dOneTap := gmdTestAllocShared(dev, unsafe.Slice((*byte)(unsafe.Pointer(&oneTapF32[0])), len(oneTapF32)*4))
	dDevAnchor := gmdTestAllocShared(dev, unsafe.Slice((*byte)(unsafe.Pointer(&anchor[0])), len(anchor)*4))
	defer gmdTestRelease(dDevTaps)
	defer gmdTestRelease(dOneTap)
	defer gmdTestRelease(dDevAnchor)
	eng.SetMask(mask)

	for _, nRows := range []int{1, 8, 64} {
		eng.ResetContext()
		if err := eng.IngestContextDevice(dDevTaps, devCap, 0, nRows); err != nil {
			t.Fatalf("warmup IngestContextDevice(%d): %v", nRows, err)
		}
		const iters = 10
		t0 := time.Now()
		for i := 0; i < iters; i++ {
			eng.ResetContext()
			if err := eng.IngestContextDevice(dDevTaps, devCap, 0, nRows); err != nil {
				t.Fatalf("IngestContextDevice(%d): %v", nRows, err)
			}
		}
		ms := float64(time.Since(t0).Microseconds()) / 1000.0 / iters
		t.Logf("REAL DFlash-2 DEV-TAP IngestContextDevice(%2d rows): %.3f ms (%.3f ms/row)", nRows, ms, ms/float64(nRows))
	}
	for _, nNew := range []int{0, 1} {
		var dNew unsafe.Pointer
		if nNew > 0 {
			dNew = dOneTap
		}
		eng.ResetContext()
		if err := eng.IngestContextDevice(dDevTaps, devCap, 0, 64); err != nil {
			t.Fatal(err)
		}
		if _, err := eng.DraftBatchWithDeviceTaps(dDevAnchor, mask, dNew, devCap, 0, nNew, 100, 7, mult, softcap); err != nil {
			t.Fatal(err)
		}
		const iters = 10
		var totalUs int64
		var last []int
		for i := 0; i < iters; i++ {
			eng.ResetContext()
			if err := eng.IngestContextDevice(dDevTaps, devCap, 0, 64); err != nil {
				t.Fatal(err)
			}
			t0 := time.Now()
			last, err = eng.DraftBatchWithDeviceTaps(dDevAnchor, mask, dNew, devCap, 0, nNew, 100, 7, mult, softcap)
			totalUs += time.Since(t0).Microseconds()
			if err != nil {
				t.Fatal(err)
			}
		}
		ms := float64(totalUs) / 1000.0 / iters
		t.Logf("REAL DFlash-2 DEV-TAP DraftBatchWithDeviceTaps(B=8, 7 drafts, ctx=64, newTaps=%d, vocab=%d): %.3f ms/draft-round (%.3f ms/tok) draft=%v",
			nNew, vocab, ms, ms/7.0, last)
	}
}
