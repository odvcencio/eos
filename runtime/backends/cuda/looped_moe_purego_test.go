//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"bytes"
	"context"
	"math"
	"os"
	"reflect"
	"slices"
	"testing"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

func TestLoopedQ4PackLayout(t *testing.T) {
	p := backend.Q4Projection{Rows: 2, Cols: 128, Codes: make([]byte, 2*128/2), Scales: make([]float32, 2*128/64)}
	if err := validateLoopedQ4Projection(p); err != nil {
		t.Fatalf("validate: %v", err)
	}
	if got, want := loopedQ4ProjBytes(2, 128), len(p.Codes)+4*len(p.Scales); got != want {
		t.Fatalf("bytes = %d, want %d", got, want)
	}
	bad := p
	bad.Codes = p.Codes[:len(p.Codes)-1]
	if err := validateLoopedQ4Projection(bad); err == nil {
		t.Fatal("short codes accepted")
	}
	bad = backend.Q4Projection{Rows: 1, Cols: 96, Codes: make([]byte, 48), Scales: make([]float32, 1)}
	if err := validateLoopedQ4Projection(bad); err == nil {
		t.Fatal("non-group cols accepted")
	}
}

func TestLoopedKVMaxLen(t *testing.T) {
	cases := []struct {
		sliding           bool
		window, rel, maxP int
		want              int
	}{
		{false, 0, 0, 8192, loopedMaxPositions},
		{false, 0, 0, 2048, 2048},
		{true, 512, 1024, 8192, 512},
		{true, 0, 1024, 8192, 1024},
		{true, 0, 0, 2048, 2048},
	}
	for _, tc := range cases {
		if got := loopedKVMaxLen(tc.sliding, tc.window, tc.rel, tc.maxP); got != tc.want {
			t.Errorf("loopedKVMaxLen(%v,%d,%d,%d) = %d, want %d", tc.sliding, tc.window, tc.rel, tc.maxP, got, tc.want)
		}
	}
}

func TestLoopedLogicalSlotPhysical(t *testing.T) {
	const start, end, passes, layers = 2, 5, 3, 8
	for slot := 0; slot < loopedTotalLogicalLayers(layers, start, end, passes); slot++ {
		phys := loopedPhysicalLayer(slot, start, end, passes, layers)
		if phys < 0 || phys >= layers {
			t.Fatalf("slot %d physical %d out of range", slot, phys)
		}
	}
	for l := 0; l < layers; l++ {
		for pass := 0; pass < passes; pass++ {
			if l >= start && l < end || pass == 0 {
				slot := loopedLogicalSlot(l, pass, start, end, passes)
				if got := loopedPhysicalLayer(slot, start, end, passes, layers); got != l {
					t.Errorf("layer %d pass %d slot %d physical %d", l, pass, slot, got)
				}
			}
		}
	}
	if got := loopedTotalLogicalLayers(layers, start, end, passes); got != 14 {
		t.Fatalf("total logical = %d, want 14", got)
	}
	if !loopedIsBoundary(4, 2, layers) || loopedIsBoundary(5, 2, layers) {
		t.Fatal("boundary check failed")
	}
}

func TestLoopedPositionLogScale(t *testing.T) {
	if got := loopedPositionLogScale(0, 16, 0.5); got != 1 {
		t.Fatalf("below floor = %v, want 1", got)
	}
	want := float32(1 + 0.5*math.Log(33.0/16))
	if got := loopedPositionLogScale(32, 16, 0.5); math.Abs(float64(got-want)) > 1e-6 {
		t.Fatalf("scale = %v, want %v", got, want)
	}
	if got := loopedPositionLogScale(32, 0, 0.5); got != 1 {
		t.Fatalf("zero floor = %v, want 1", got)
	}
	if got := loopedConvFloats(32, 3, 64, 1); got != 2*32*3+2*64 {
		t.Fatalf("conv floats = %d", got)
	}
}

func loopedTestQ4(rows, cols int, seed int) backend.Q4Projection {
	p := backend.Q4Projection{Rows: rows, Cols: cols, Codes: make([]byte, rows*cols/2), Scales: make([]float32, rows*cols/64)}
	for i := range p.Scales {
		p.Scales[i] = 0.01
	}
	for i := range p.Codes {
		v := (i*13 + seed*7 + i/11) % 15
		if i%2 == 0 {
			p.Codes[i] = byte(v)
		} else {
			p.Codes[i] |= byte(v << 4)
		}
	}
	return p
}

func loopedHostQ4MatVec(p backend.Q4Projection, x []float32) []float32 {
	out := make([]float32, p.Rows)
	for r := 0; r < p.Rows; r++ {
		var sum float32
		for g := 0; g < p.Cols/64; g++ {
			var gs float32
			for j := 0; j < 64; j++ {
				col := g*64 + j
				b := p.Codes[r*p.Cols/2+col/2]
				nib := int(b & 15)
				if col&1 != 0 {
					nib = int(b >> 4)
				}
				gs += float32(nib-8) * x[col]
			}
			sum += gs * p.Scales[r*(p.Cols/64)+g]
		}
		out[r] = sum
	}
	return out
}

func newLoopedTestGPU(t *testing.T, format string, capacity, passes int) *ResidentExperts {
	t.Helper()
	return newLoopedTestVocab(t, format, capacity, passes, 8)
}

func newLoopedTestVocab(t testing.TB, format string, capacity, passes, vocabRows int) *ResidentExperts {
	t.Helper()
	return newLoopedTestBlock(t, format, capacity, passes, vocabRows, 1)
}

func newLoopedTestBlock(t testing.TB, format string, capacity, passes, vocabRows, blockSize int) *ResidentExperts {
	t.Helper()
	if os.Getenv("EOS_TEST_LOOPED_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_LOOPED_MOE_CUDA=1 on a CUDA device")
	}
	const hidden, width, topK, layers, experts = 64, 64, 1, 2, 1
	packing := backend.ExpertQ4
	m, err := NewResidentExperts(context.Background(), 0, hidden, width, topK, layers, experts, packing, turboquant.QuantizerSpec{},
		func(_ int, down bool) ([]byte, error) {
			if down {
				return make([]byte, packing.MatrixBytes(hidden, width)), nil
			}
			return make([]byte, packing.MatrixBytes(2*width, hidden)), nil
		}, 0)
	if err != nil {
		if mode := os.Getenv("EOS_KUDA"); mode == "1" || mode == "all" {
			t.Fatal(err)
		}
		t.Skipf("CUDA unavailable: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	head := loopedTestQ4(vocabRows, hidden, 3)
	if err := m.LoadQ4VocabHead(vocabRows, hidden, head.Codes, head.Scales); err != nil {
		t.Fatal(err)
	}
	ones := make([]float32, hidden)
	for i := range ones {
		ones[i] = 1
	}
	cfg := backend.LoopedModelDeviceConfig{
		Hidden: hidden, NumLayers: layers, LoopStart: 0, LoopEnd: 1, LoopPasses: passes, MaxContextLen: capacity,
		AttnResBlockSize: blockSize, NumExperts: experts, TopK: topK, VocabRows: vocabRows,
		RMSNormEps: 1e-6, RouteScale: 1, ScoringFunc: "sigmoid", KVFormat: format,
		EmbedNorm: ones, FinalNorm: ones, OutputQuery: ones,
	}
	if err := m.InitLoopedDevice(cfg); err != nil {
		if mode := os.Getenv("EOS_KUDA"); mode == "1" || mode == "all" {
			t.Fatal(err)
		}
		t.Skipf("looped PTX not ready (Stage 4): %v", err)
	}
	ld := m.loopedDevice()
	if ld == nil {
		t.Fatal("looped device missing")
	}
	layer := func(idx int) backend.LoopedLayerDenseWeightsQ4 {
		return backend.LoopedLayerDenseWeightsQ4{
			Layer: idx, Heads: 2, KVHeads: 1, HeadDim: 32, DRel: 16, RelExtent: 8,
			SConvKernel: 2, ConvKernel: 2, Sliding: idx == 1, SlidingWindow: 16,
			WQ: loopedTestQ4(64, 64, idx), WK: loopedTestQ4(32, 64, idx+1),
			WV: loopedTestQ4(32, 64, idx+2), WR: loopedTestQ4(32, 64, idx+3),
			GateAttn: loopedTestQ4(64, 64, idx+4), WO: loopedTestQ4(64, 64, idx+5),
			RouterF32: func() []float32 {
				v := make([]float32, hidden)
				v[0] = 0.1
				return v
			}(),
			AttnNorm: ones, QInputNorm: ones, KInputNorm: ones, VInputNorm: ones,
			KSConv: make([]float32, 32*2), VSConv: make([]float32, 32*2),
			KStaticW: make([]float32, 2*32), VStaticW: make([]float32, 2*32),
			QL2Scale: ones, RelL2Scale: make([]float32, 32), RelProj: make([]float32, 16*8),
			AttnSConv: make([]float32, hidden*2), MLPNorm: ones,
			RouterBias: []float32{0}, MLPSConv: make([]float32, hidden*2),
			MLPQuery: ones, AttnQueries: [][]float32{ones, ones, ones},
		}
	}
	for i := 0; i < layers; i++ {
		lw := layer(i)
		for j := range lw.RelL2Scale {
			lw.RelL2Scale[j] = 1
		}
		if err := m.LoadLoopedDenseLayer(lw); err != nil {
			t.Fatal(err)
		}
	}
	return m
}

func TestLoopedCUDAMatvecParity(t *testing.T) {
	const hidden, vocabRows = 64, 8
	m := newLoopedTestGPU(t, "fp32", 0, 1)
	ld := m.loopedDevice()
	// Direct Q4 matvec kernel parity against the host group-64 reference.
	r := m.r
	err := r.withContext(func() error {
		proj := loopedTestQ4(8, hidden, 9)
		blob := append(append([]byte{}, proj.Codes...), make([]byte, 4*len(proj.Scales))...)
		for i, s := range proj.Scales {
			copy(blob[len(proj.Codes)+i*4:], []byte{byte(math.Float32bits(s)), byte(math.Float32bits(s) >> 8), byte(math.Float32bits(s) >> 16), byte(math.Float32bits(s) >> 24)})
		}
		x := make([]float32, hidden)
		for i := range x {
			x[i] = float32(i%7-3) / 5
		}
		var wPtr, xPtr, outPtr uint64
		for _, a := range []struct {
			p *uint64
			n int
		}{{&wPtr, len(blob)}, {&xPtr, hidden * 4}, {&outPtr, 8 * 4}} {
			if err := routedCUDAError("alloc parity", r.d.alloc(a.p, uintptr(a.n))); err != nil {
				return err
			}
			defer func(p uint64) { _ = r.d.free(p) }(*a.p)
		}
		if err := routedCUDAError("upload parity w", r.d.upload(wPtr, unsafe.Pointer(&blob[0]), uintptr(len(blob)))); err != nil {
			return err
		}
		if err := routedCUDAError("upload parity x", r.d.upload(xPtr, unsafe.Pointer(&x[0]), uintptr(len(x)*4))); err != nil {
			return err
		}
		if err := ld.launchQ4Matvec(wPtr, xPtr, outPtr, 8, hidden, 0); err != nil {
			return err
		}
		got := make([]float32, 8)
		if err := routedCUDAError("download parity", r.d.download(unsafe.Pointer(&got[0]), outPtr, 32)); err != nil {
			return err
		}
		want := loopedHostQ4MatVec(proj, x)
		for i := range want {
			if math.Abs(float64(got[i]-want[i])) > 1e-3 {
				t.Fatalf("row %d got %v want %v", i, got[i], want[i])
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	// Full token parity is device-vs-device determinism plus snapshot rollback.
	embedRow := make([]float32, hidden)
	for i := range embedRow {
		embedRow[i] = float32(i%5-2) / 3
	}
	logits := make([]float32, vocabRows)
	if _, err := m.ForwardLoopedTokenGPU(embedRow, true, logits, 1); err != nil {
		t.Fatal(err)
	}
	snap, err := m.SnapshotLoopedStateGPU()
	if err != nil {
		t.Fatal(err)
	}
	tok1, err := m.ForwardLoopedTokenGPU(embedRow, false, nil, 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := m.RestoreLoopedStateGPU(snap); err != nil {
		t.Fatal(err)
	}
	tok2, err := m.ForwardLoopedTokenGPU(embedRow, false, nil, 1)
	if err != nil {
		t.Fatal(err)
	}
	if tok1 != tok2 {
		t.Fatalf("snapshot rollback token %d != %d", tok1, tok2)
	}
	if err := m.ResetLoopedStateGPU(); err != nil {
		t.Fatal(err)
	}
}

func TestLoopedCUDABoundedCheckpoint(t *testing.T) {
	for _, format := range []string{"fp32", "q4"} {
		t.Run(format, func(t *testing.T) {
			const capacity, passes = 19, 2
			m := newLoopedTestGPU(t, format, capacity, passes)
			ld := m.loopedDevice()
			if len(ld.slots) != 3 || ld.slots[0].maxLen != capacity || ld.slots[2].maxLen != 16 {
				t.Fatalf("wrong slot geometry for %s", format)
			}
			stats := m.Stats()
			want := 2*ld.slotKVBytes(&ld.slots[0]) + ld.slotKVBytes(&ld.slots[2])
			if stats.ResidentLoopedKVBytes != want || stats.TotalDeviceBufferBytes < want {
				t.Fatalf("KV bytes %d, want %d within %d device bytes", stats.ResidentLoopedKVBytes, want, stats.TotalDeviceBufferBytes)
			}
			step := func(token, loops int) []float32 {
				t.Helper()
				row := make([]float32, 64)
				for j := range row {
					row[j] = float32(math.Sin(float64(13*j+token) * 0.37))
				}
				logits := make([]float32, 8)
				if _, err := m.ForwardLoopedTokenGPU(row, true, logits, loops); err != nil {
					t.Fatal(err)
				}
				return logits
			}
			snapshot := func() *backend.LoopedMoEStateSnapshot {
				t.Helper()
				s, err := m.SnapshotLoopedStateGPU()
				if err != nil {
					t.Fatal(err)
				}
				return s
			}
			// Include unfilled rows, partial overwrites and a wrap through row zero.
			for _, n := range []int{3, 15, 18, 33, 37} {
				for ld.pos < n {
					step(ld.pos, passes)
				}
				saved := snapshot()
				restore, err := m.CheckpointLoopedStateGPU(6)
				if err != nil {
					t.Fatal(err)
				}
				want := step(98, passes)
				if err := restore(); err != nil {
					t.Fatal(err)
				}
				for _, loops := range []int{1, passes} {
					for i := range 6 {
						step(n+51+i, loops)
					}
					if err := restore(); err != nil {
						t.Fatal(err)
					}
					if got := snapshot(); got.Pos != saved.Pos || !bytes.Equal(got.Data, saved.Data) {
						t.Fatalf("state changed at %d tokens, %d passes", n, loops)
					}
					if got := step(98, passes); !slices.Equal(got, want) {
						t.Fatalf("logits changed at %d tokens, %d passes: got %v, want %v", n, loops, got, want)
					}
					if err := restore(); err != nil {
						t.Fatal(err)
					}
				}
			}
			restore, err := m.CheckpointLoopedStateGPU(1)
			if err != nil {
				t.Fatal(err)
			}
			step(55, passes)
			step(56, passes)
			if err := restore(); err == nil {
				t.Fatal("accepted a branch longer than its checkpoint")
			}
		})
	}
}

// The models have identical layers and the same first eight vocabulary rows.
// Vary the logits buffer to force direct copies, partial batches and one batch.
func TestLoopedCUDATraceCopies(t *testing.T) {
	for _, format := range []string{"fp32", "q4"} {
		t.Run(format, func(t *testing.T) {
			const passes = 3
			var want []*backend.LoopedTokenTraceData
			var wantLogits [][]float32
			for _, vocab := range []int{8, 257, 8192} {
				m := newLoopedTestVocab(t, format, 17, passes, vocab)
				for i, cfg := range []struct {
					min, passes int
					attn        bool
				}{{0, passes, true}, {2, passes, true}, {0, 1, false}, {4, passes, false}} {
					row := make([]float32, 64)
					for j := range row {
						row[j] = float32((i*3+j*13)%19-9) / 9
					}
					logits := make([]float32, vocab)
					trace, err := m.ForwardLoopedTokenTraceGPU(row, true, logits, cfg.passes, cfg.min, cfg.attn)
					if err != nil {
						t.Fatal(err)
					}
					if vocab == 8 {
						want = append(want, trace)
						wantLogits = append(wantLogits, logits)
						continue
					}
					if !slices.Equal(logits[:8], wantLogits[i]) || !reflect.DeepEqual(trace, want[i]) {
						t.Fatalf("vocab %d token %d changed the trace or logits", vocab, i)
					}
					for _, l := range trace.Layers {
						if len(l.Input) != cap(l.Input) || len(l.Output) != cap(l.Output) {
							t.Fatal("appending to a trace would overwrite a neighboring snapshot")
						}
					}
				}
			}
		})
	}
}

func BenchmarkLoopedCUDAActivationTrace(b *testing.B) {
	const vocab = 8192
	m := newLoopedTestVocab(b, "q4", 32, 3, vocab)
	row := make([]float32, 64)
	for i := range row {
		row[i] = float32(i%7-3) / 3
	}
	logits := make([]float32, vocab)
	step := func() {
		if _, err := m.ForwardLoopedTokenTraceGPU(row, true, logits, 3, 2, true); err != nil {
			b.Fatal(err)
		}
	}
	step()
	b.ReportAllocs()
	b.ResetTimer()
	for i := range b.N {
		if i%32 == 0 {
			if err := m.ResetLoopedStateGPU(); err != nil {
				b.Fatal(err)
			}
		}
		step()
	}
}

func TestLoopedDraftCounters(t *testing.T) {
	// Layers 1 and 2 form the three-pass loop. The draft stops after two
	// passes, skipping layers 0, 1 and 3 on pass zero.
	ld := &residentLoopedDevice{pos: 9, numLayers: 4, loopStart: 1, loopEnd: 3, passes: 3, slots: make([]loopedSlotDev, 8)}
	for i := range ld.slots {
		ld.slots[i] = loopedSlotDev{visit: 5, maxLen: 2, ringPos: []int32{7, 6}}
	}
	ld.advanceHostCountersLocked(2, 1<<0|1<<1|1<<3)
	if ld.pos != 10 {
		t.Fatalf("position=%d", ld.pos)
	}
	for i, s := range ld.slots {
		visit, tail := 5, int32(6)
		if i == 2 || i == 3 || i == 4 {
			visit, tail = 6, 9
		}
		if s.visit != visit || !slices.Equal(s.ringPos, []int32{7, tail}) {
			t.Fatalf("slot %d visit=%d ring=%v, want visit=%d ring=[7 %d]", i, s.visit, s.ringPos, visit, tail)
		}
	}
}

func TestLoopedCUDATheseusSkipLayersParity(t *testing.T) {
	m := newLoopedTestGPU(t, "q4", 32, 2)
	makeRow := func(tok int) []float32 {
		row := make([]float32, 64)
		for i := range row {
			row[i] = float32(math.Sin(float64(7*i+tok)*0.31)) * 0.5
		}
		return row
	}
	// Warm one token so KV is non-empty, snapshot, draft with skipped layer 0, restore, verify exactness.
	if _, err := m.DecodeGreedyLoopedTokenGPU(makeRow(1), 2); err != nil {
		t.Fatal(err)
	}
	snap, err := m.SnapshotLoopedStateGPU()
	if err != nil {
		t.Fatal(err)
	}
	wantFull, err := m.DecodeGreedyLoopedTokenGPU(makeRow(2), 2)
	if err != nil {
		t.Fatal(err)
	}
	if err := m.RestoreLoopedStateGPU(snap); err != nil {
		t.Fatal(err)
	}
	// Empty skip list must match unskipped DecodeGreedyLoopedTokenGPU exactly.
	gotNoSkip, err := m.DecodeGreedyLoopedTokenSkipGPU(makeRow(2), 2, nil)
	if err != nil {
		t.Fatal(err)
	}
	if gotNoSkip != wantFull {
		t.Fatalf("empty skip got %d want %d", gotNoSkip, wantFull)
	}
	if err := m.RestoreLoopedStateGPU(snap); err != nil {
		t.Fatal(err)
	}
	// Skipping layer 0 on a 1-pass draft must succeed, and after Restore full verify matches wantFull exactly.
	draftTok, err := m.DecodeGreedyLoopedTokenSkipGPU(makeRow(2), 1, []int{0})
	if err != nil {
		t.Fatal(err)
	}
	// A rewind would mask host increments on layers the draft never visited.
	checkLoopedDevicePositions(t, m)
	if err := m.RestoreLoopedStateGPU(snap); err != nil {
		t.Fatal(err)
	}
	gotAfterRestore, err := m.DecodeGreedyLoopedTokenGPU(makeRow(2), 2)
	if err != nil {
		t.Fatal(err)
	}
	if gotAfterRestore != wantFull {
		t.Fatalf("post-skip restore verify got %d want %d", gotAfterRestore, wantFull)
	}
	t.Logf("CUDA Theseus skip=[0] draft=%d full=%d postRestore=%d EXACT", draftTok, wantFull, gotAfterRestore)
}
