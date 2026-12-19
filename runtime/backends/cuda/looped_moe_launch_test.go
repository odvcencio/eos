//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"math"
	"slices"
	"strconv"
	"testing"
	"unsafe"
)

func TestLoopedLoRAReleaseEvictsGraphs(t *testing.T) {
	g := &routedDecodeGraphs{executables: make(map[uintptr]struct{})}
	r := &RoutedQ4{decodeGraphs: g}
	m := &ResidentExperts{r: r}
	h := &loopedLoRAHandleImpl{model: m, allocs: []uint64{99}}
	other := &loopedLoRAHandleImpl{model: m}
	ld := &residentLoopedDevice{
		model: m, active: other, handles: []*loopedLoRAHandleImpl{h, other},
		graphs: map[loopedGraphKey]uintptr{
			{mode: 0, maxPass: 3, activeLoRA: h}:     1,
			{mode: 1, maxPass: 1, activeLoRA: h}:     2,
			{mode: 2, maxPass: 3, activeLoRA: h}:     3,
			{mode: 3, maxPass: 3, activeLoRA: h}:     4,
			{mode: 1, maxPass: 3, activeLoRA: other}: 5,
			{mode: 1, maxPass: 3}:                    6,
		},
	}
	setLoopedDevice(m, ld)
	t.Cleanup(func() { setLoopedDevice(m, nil) })
	for _, exec := range ld.graphs {
		g.executables[exec] = struct{}{}
	}
	r.d.push = func(uintptr) int32 { return 0 }
	r.d.pop = func(*uintptr) int32 { return 0 }
	g.destroyExec = func(exec uintptr) int32 {
		if _, ok := g.executables[exec]; !ok || exec > 4 {
			t.Fatalf("unexpected graph destruction %d", exec)
		}
		return 0
	}
	freed := false
	r.d.free = func(ptr uint64) int32 {
		if ptr != 99 || freed || len(ld.graphs) != 2 || len(g.executables) != 2 {
			t.Fatalf("adapter freed out of order, graphs = %v, execs = %v", ld.graphs, g.executables)
		}
		freed = true
		return 0
	}
	for range 2 {
		if err := h.Release(); err != nil {
			t.Fatal(err)
		}
	}
	if !freed || ld.active != other || !slices.Equal(ld.handles, []*loopedLoRAHandleImpl{other}) ||
		ld.graphs[loopedGraphKey{mode: 1, maxPass: 3, activeLoRA: other}] != 5 ||
		ld.graphs[loopedGraphKey{mode: 1, maxPass: 3}] != 6 {
		t.Fatalf("unexpected state after release, freed = %t, graphs = %v", freed, ld.graphs)
	}
}

func TestLoopedMessageBatches(t *testing.T) {
	full := make([][]float32, 4)
	for _, tc := range []struct {
		name   string
		groups [][][]float32
		want   []loopedMessageBatch
	}{
		{"empty", [][][]float32{nil, nil}, nil},
		{"dense", [][][]float32{full, full, full}, []loopedMessageBatch{{0, 12}}},
		{"sparse", [][][]float32{nil, full, full[:1], full[:3], nil, full}, []loopedMessageBatch{{4, 5}, {12, 3}, {20, 4}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := loopedMessageBatches(tc.groups); !slices.Equal(got, tc.want) {
				t.Fatalf("batches = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestLoopedAttentionBufferReuse(t *testing.T) {
	const stride = 64 * 4
	r := &RoutedQ4{}
	ld := &residentLoopedDevice{
		model: &ResidentExperts{r: r}, hidden: 64,
		kRMS: 1, kBlockAttnRes: 2, kConcatRMS: 3, kMsgGate: 4,
		hCur: 100, qIn: 200, kIn: 300, vIn: 400,
		zeroBuf: 500, rawBuf: 1000, tmpBuf: 2000, blocks: 3000,
	}
	for _, tc := range []struct {
		name                   string
		sliding, msg, boundary bool
		queries                int
		normSources            []uint64
	}{
		{"input", false, false, false, 0, []uint64{ld.hCur, ld.hCur, ld.hCur}},
		{"partial", false, false, true, 2, []uint64{ld.rawBuf, ld.rawBuf + stride, ld.zeroBuf}},
		{"sliding", true, false, true, 3, []uint64{ld.rawBuf}},
		{"gated", false, true, false, 3, []uint64{ld.tmpBuf, ld.tmpBuf + stride, ld.tmpBuf + 2*stride}},
		{"sliding gated", true, true, false, 1, []uint64{ld.tmpBuf, ld.tmpBuf + stride, ld.tmpBuf + 2*stride}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var sources []uint64
			copies := 0
			r.d.copyAsync = func(dst, src uint64, n, stream uintptr) int32 {
				if dst != ld.blocks || src != ld.hCur || n != stride {
					t.Fatalf("unexpected copy %d <- %d (%d bytes)", dst, src, n)
				}
				copies++
				return 0
			}
			r.d.launch = func(kernel uintptr, gx, _, _, _, _, _, _ uint32, _ uintptr, args, _ unsafe.Pointer) int32 {
				switch kernel {
				case ld.kRMS:
					sources = append(sources, *(*uint64)(*(*unsafe.Pointer)(args)))
				case ld.kBlockAttnRes:
					if (tc.sliding && gx != 1) || (!tc.sliding && int(gx) != tc.queries) {
						t.Fatalf("unexpected query count %d", gx)
					}
				case ld.kConcatRMS, ld.kMsgGate:
					if !tc.msg {
						t.Fatal("unexpected message gate")
					}
				default:
					t.Fatalf("unexpected kernel %d", kernel)
				}
				return 0
			}
			layer := &loopedLayerDev{sliding: tc.sliding, attnQueryCount: tc.queries}
			got, err := ld.prepareLoopedAttention(1, layer, 4000, tc.msg, tc.boundary)
			if err != nil {
				t.Fatal(err)
			}
			want := loopedAttentionInputs{h: ld.rawBuf, q: ld.qIn, k: ld.kIn, v: ld.vIn}
			if tc.queries == 0 {
				want.h = ld.hCur
			}
			if tc.sliding && !tc.msg {
				want.k, want.v = ld.qIn, ld.qIn
			}
			if got != want || !slices.Equal(sources, tc.normSources) {
				t.Fatalf("inputs %+v from %v, want %+v from %v", got, sources, want, tc.normSources)
			}
			if copies > 1 || (copies == 1) != (tc.boundary || tc.queries > 0) {
				t.Fatalf("unexpected block copy count %d", copies)
			}
		})
	}
}

func TestLoopedCUDAMessageBatchParity(t *testing.T) {
	m := newLoopedTestGPU(t, "fp32", 16, 2)
	ld := m.loopedDevice()
	err := m.r.withContext(func() error {
		// Include a missing row, so a zero-query average would fail parity.
		const rows = 12
		stride := uint64(4 * ld.hidden)
		makeRows := func(n int) []float32 {
			v := make([]float32, n*ld.hidden)
			for i := range v {
				v[i] = float32(i%17-8) / 9
			}
			return v
		}
		full := make([][]float32, 4)
		ld.msgBatches = loopedMessageBatches([][][]float32{full, full[:3], full})
		var err error
		if ld.msgQueries, err = ld.uploadF32Slice(makeRows(rows)); err != nil {
			return err
		}
		zeros := make([]float32, rows*ld.hidden)
		if ld.msgsAll, err = ld.uploadF32Slice(zeros); err != nil {
			return err
		}
		reference, err := ld.uploadF32Slice(zeros)
		if err != nil {
			return err
		}
		ld.blockCount = 3
		states := makeRows(4)
		if err := ld.uploadF32(ld.blocks, states[:3*ld.hidden]); err != nil {
			return err
		}
		if err := ld.uploadF32(ld.hCur, states[3*ld.hidden:]); err != nil {
			return err
		}
		if err := ld.launchLoopedMessages(0); err != nil {
			return err
		}
		for row := 0; row < rows; row++ {
			if row == 7 {
				continue
			}
			offset := uint64(row) * stride
			if err := ld.launchBlockAttnRes(ld.blocks+stride, 3, ld.msgQueries+offset, reference+offset, 1); err != nil {
				return err
			}
		}
		got, err := ld.downloadF32(len(zeros), ld.msgsAll)
		if err != nil {
			return err
		}
		want, err := ld.downloadF32(len(zeros), reference)
		if err != nil {
			return err
		}
		for i, value := range got {
			if math.Float32bits(value) != math.Float32bits(want[i]) {
				t.Fatalf("message output %d = %v, want %v", i, value, want[i])
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}

func TestLoopedParallelAttentionDispatch(t *testing.T) {
	const heads, ring = 4, 313
	if loopedParallelScoreWords(256, 4096) != 1<<20 || loopedParallelScoreWords(257, 4096) != 0 ||
		loopedParallelScoreWords(1, loopedMaxPositions+1) != 0 || loopedParallelScoreWords(1, 0) != 0 {
		t.Fatal("invalid parallel attention scratch limits")
	}
	for _, tc := range []struct {
		name                       string
		enabled                    string
		missing, oom, insufficient bool
		want                       []uintptr
	}{
		{"parallel", "1", false, false, false, []uintptr{2, 3}},
		{"disabled", "0", false, false, false, []uintptr{1}},
		{"older PTX", "1", true, false, false, []uintptr{1}},
		{"no memory", "1", false, true, false, []uintptr{1}},
		{"undersized scratch", "1", false, false, true, []uintptr{1}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("EOS_LOOPED_PARALLEL_ATTN", tc.enabled)
			r := &RoutedQ4{}
			ld := &residentLoopedDevice{
				model: &ResidentExperts{r: r}, hidden: 64, hasDevCounters: true, posDev: 10,
				kAttnDev: 1, kAttnScoresDev: 2, kAttnValuesDev: 3, attnScoreWords: heads * ring,
			}
			if tc.missing {
				ld.kAttnValuesDev = 0
			}
			r.d.alloc = func(p *uint64, bytes uintptr) int32 {
				if tc.oom && bytes == heads*ring*4 {
					return 2
				}
				*p = uint64(len(r.allocations) + 1)
				return 0
			}
			r.d.memset32 = func(uint64, uint32, uintptr) int32 { return 0 }
			if err := ld.ensureScratchLocked(); err != nil {
				t.Fatal(err)
			}
			if tc.insufficient {
				ld.attnScoreWords--
			}
			var got []uintptr
			r.d.launch = func(kernel uintptr, gx, gy, _, threads, _, _, shared uint32, _ uintptr, _, _ unsafe.Pointer) int32 {
				if gx != heads || threads != 256 || kernel == 2 && gy != 32 || kernel == 3 && shared != ring*4 {
					t.Fatalf("kernel %d grid %dx%d, threads %d, shared %d", kernel, gx, gy, threads, shared)
				}
				got = append(got, kernel)
				return 0
			}
			layer := &loopedLayerDev{heads: heads, kvHeads: 2, headDim: 32}
			slot := &loopedSlotDev{maxLen: ring, visitDev: 11, kCache: 12, vCache: 13, posCache: 14}
			if err := ld.launchAttnForwardDev(layer, slot, 15, 0, 0, 0, 0); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(got, tc.want) {
				t.Fatalf("kernels = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestLoopedCUDAParallelAttentionParity(t *testing.T) {
	for _, ring := range []int{313, 824, loopedMaxPositions} {
		t.Run(strconv.Itoa(ring), func(t *testing.T) {
			checkLoopedCUDAParallelAttentionParity(t, ring)
		})
	}
}

func checkLoopedCUDAParallelAttentionParity(t *testing.T, ring int) {
	const heads, kvHeads, dim, dRel, extent = 6, 2, 128, 32, 97
	const current = loopedMaxPositions
	m := newLoopedTestGPU(t, "fp32", 16, 2)
	ld := m.loopedDevice()
	if ld.kAttnDev == 0 || ld.kAttnScoresDev == 0 || ld.kAttnValuesDev == 0 {
		t.Fatal("missing scalar or parallel attention kernels")
	}
	err := m.r.withContext(func() error {
		upload := func(xs []float32) uint64 {
			t.Helper()
			ptr, err := ld.uploadF32Slice(xs)
			if err != nil {
				t.Fatal(err)
			}
			return ptr
		}
		// Use a fixed nonuniform sequence with both signs. Rounding changes
		// in either reduction should be visible in the output bits.
		seed := uint32(113)
		vector := func(n int) uint64 {
			x := make([]float32, n)
			for i := range x {
				seed = seed*1664525 + 1013904223
				x[i] = float32(int(seed>>16)-32768) / 41003
			}
			return upload(x)
		}
		positions := make([]float32, ring)
		for i := range positions {
			// A wrapped ring, with holes and future entries.
			pos := current - (i+53)%ring
			if i%23 == 7 {
				pos = -1
			} else if i%19 == 11 {
				pos = current + 10
			}
			positions[i] = math.Float32frombits(uint32(pos))
		}
		layer := &loopedLayerDev{
			heads: heads, kvHeads: kvHeads, headDim: dim, dRel: dRel, relExtent: extent,
			relProj: vector(dRel * extent),
		}
		slot := &loopedSlotDev{maxLen: ring, posCache: upload(positions), visitDev: upload([]float32{0})}
		q, rel, sinks, gate := vector(heads*dim), vector(heads*dRel), vector(heads), vector(heads*dim)
		lowSinks := upload([]float32{-2e30, -1e30, -1e31, -10, 0, 10})
		ld.attnOut = vector(heads * dim)
		ld.attnScoreWords = loopedParallelScoreWords(heads, ring)
		scores := vector(ld.attnScoreWords)
		for _, format := range []int{0, 1} {
			ld.kvFormat = format
			cache := func() (uint64, uint64) {
				count := ring * kvHeads * dim
				if format == 0 {
					return vector(count), 0
				}
				codes := make([]byte, count/2)
				for i := range codes {
					seed = seed*1664525 + 1013904223
					codes[i] = byte(seed >> 24)
				}
				ptr, err := ld.allocBytes(len(codes))
				if err != nil {
					t.Fatal(err)
				}
				if err := ld.uploadBytes(ptr, codes); err != nil {
					t.Fatal(err)
				}
				scales := make([]float32, ring*kvHeads)
				for i := range scales {
					scales[i] = float32(i%11+1) / 91
				}
				return ptr, upload(scales)
			}
			slot.kCache, slot.kScales = cache()
			slot.vCache, slot.vScales = cache()
			for _, tc := range []struct {
				visit, window    int
				rel, sinks, gate uint64
			}{
				{0, 0, 0, 0, 0},
				{1, 0, rel, sinks, gate},
				{2, 0, rel, lowSinks, gate},
				{3, 0, rel, 0, gate},
				{31, 10, 0, 0, 0}, // all masked
				{31, 10, 0, lowSinks, gate},
				{33, 70, rel, 0, gate},
				{257, 0, 0, sinks, 0},
				{ring, 0, rel, sinks, gate},
				{ring + 97, 0, rel, 0, gate},
				{ring + 98, 65, rel, sinks, gate},
			} {
				layer.sliding = tc.window != 0
				if err := ld.fillWords(ld.posDev, current, 1); err != nil {
					return err
				}
				if err := ld.fillWords(slot.visitDev, uint32(tc.visit), 1); err != nil {
					return err
				}
				var want []float32
				for _, scratch := range []uint64{0, scores} {
					ld.attnScores = scratch
					if err := ld.fillWords(ld.attnOut, 0x7fc00000, heads*dim); err != nil {
						return err
					}
					if err := ld.launchAttnForwardDev(layer, slot, q, tc.rel, tc.sinks, tc.gate, tc.window); err != nil {
						return err
					}
					got, err := ld.downloadF32(heads*dim, ld.attnOut)
					if err != nil {
						return err
					}
					if scratch == 0 {
						want = got
						continue
					}
					for i, x := range got {
						if math.IsNaN(float64(x)) || math.Float32bits(x) != math.Float32bits(want[i]) {
							t.Fatalf("format %d visit %d window %d output %d = %v, scalar %v", format, tc.visit, tc.window, i, x, want[i])
						}
					}
				}
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}
