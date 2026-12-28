//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"testing"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

type fakeLoRAMemory struct {
	live                     map[uint64][]byte
	sizes                    []int
	copies                   int
	oom, failAlloc, failCopy int
}

func newLoRAMemory(t *testing.T, enabled bool) (*ResidentExperts, *fakeLoRAMemory) {
	t.Helper()
	r := &RoutedQ4{lib: 1}
	r.kuda.enabled = enabled
	m := &ResidentExperts{r: r}
	setLoopedDevice(m, &residentLoopedDevice{model: m})
	mem := &fakeLoRAMemory{live: map[uint64][]byte{}}
	t.Cleanup(func() {
		setLoopedDevice(m, nil)
		if len(mem.live) > 0 {
			t.Errorf("%d leaked device allocations", len(mem.live))
		}
	})
	r.d.push = func(uintptr) int32 { return 0 }
	r.d.pop = func(*uintptr) int32 { return 0 }
	r.d.alloc = func(p *uint64, n uintptr) int32 {
		mem.sizes = append(mem.sizes, int(n))
		switch len(mem.sizes) {
		case mem.oom:
			return 2
		case mem.failAlloc:
			return 1
		}
		*p = uint64(len(mem.sizes)) << 24
		mem.live[*p] = make([]byte, n)
		return 0
	}
	r.d.upload = func(p uint64, src unsafe.Pointer, n uintptr) int32 {
		if n == 0 || uintptr(len(mem.live[p])) != n {
			t.Fatalf("unexpected copy of %d bytes to %x", n, p)
		}
		mem.copies++
		if mem.copies == mem.failCopy {
			return 1
		}
		copy(mem.live[p], unsafe.Slice((*byte)(src), n))
		return 0
	}
	r.d.free = func(p uint64) int32 {
		if _, ok := mem.live[p]; !ok {
			t.Fatalf("invalid free %x", p)
		}
		delete(mem.live, p)
		return 0
	}
	return m, mem
}

func mixedLoRAWeights() backend.MoELoRAWeights {
	return backend.MoELoRAWeights{AdapterID: "mixed", Digest: "test", Projections: []backend.MoELoRAProjection{
		{Target: backend.MoETargetAttnQ, Layer: 0, DType: " q4 ", Rank: 1, InDim: 2, OutDim: 1, AF32: []float32{1, -2}, BF32: []float32{3}},
		{Target: backend.MoETargetAttnK, Layer: 0, DType: "BF16", Rank: 1, InDim: 3, OutDim: 2, ABF16: []uint16{4, 5, 6}, BBF16: []uint16{7, 8}},
		{Target: backend.MoETargetRouterBias, Layer: -1, DType: "bias", OutDim: 2, BiasDelta: []float32{9, 10}},
	}}
}

func TestKudaLoRAUploads(t *testing.T) {
	for _, tc := range []struct {
		name    string
		enabled bool
		oom     int
		sizes   []int
		packs   uint64
	}{
		{"disabled", false, 0, []int{8, 4, 6, 4, 8}, 0},
		{"packed", true, 0, []int{18, 12}, 2},
		{"fragmented", true, 2, []int{18, 12, 4, 8}, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m, mem := newLoRAMemory(t, tc.enabled)
			mem.oom = tc.oom
			w := mixedLoRAWeights()
			handle, err := m.LoadLoopedLoRA(w)
			if err != nil {
				t.Fatal(err)
			}
			h := handle.(*loopedLoRAHandleImpl)
			defer h.Release()
			if h.DeviceBytes() != 30 || !slices.Equal(mem.sizes, tc.sizes) || mem.copies != len(mem.live) || m.r.Stats().KudaLoRAPacks != tc.packs {
				t.Fatalf("bytes=%d sizes=%v copies=%d packs=%d", h.DeviceBytes(), mem.sizes, mem.copies, m.r.Stats().KudaLoRAPacks)
			}
			var got []byte
			for _, base := range h.allocs {
				got = append(got, mem.live[base]...)
			}
			var want []byte
			for _, data := range []any{[]float32{1, -2, 3}, []uint16{4, 5, 6, 7, 8}, []float32{9, 10}} {
				want, err = binary.Append(want, binary.LittleEndian, data)
				if err != nil {
					t.Fatal(err)
				}
			}
			if !slices.Equal(got, want) {
				t.Fatalf("payload %x want %x", got, want)
			}
			q, k, bias := &h.projs[0], &h.projs[1], &h.projs[2]
			if q.isBF16 || !k.isBF16 || h.byKey[loopedLoRAKey{layer: 0, target: backend.MoETargetAttnQ}] != q {
				t.Fatal("bad dtype or projection index")
			}
			if tc.enabled && (q.bPtr != q.aPtr+8 || k.aPtr != q.aPtr+12 || k.bPtr%4 != 0 || bias.biasPtr%4 != 0) {
				t.Fatal("bad offsets")
			}
			clear(w.Projections[2].BiasDelta)
			if !slices.Equal(bias.biasHost, []float32{9, 10}) {
				t.Fatal("borrowed host bias")
			}
			if err := h.Release(); err != nil || len(mem.live) != 0 || h.DeviceBytes() != 0 {
				t.Fatalf("release: %v", err)
			}
		})
	}
}

func TestKudaLoRAUploadFailures(t *testing.T) {
	for _, tc := range []string{"invalid", "overflow", "duplicate", "alloc", "copy", "oom"} {
		t.Run(tc, func(t *testing.T) {
			m, mem := newLoRAMemory(t, true)
			w := mixedLoRAWeights()
			switch tc {
			case "invalid":
				w.Projections[1].BBF16 = nil
			case "overflow":
				p := &w.Projections[0]
				p.Rank = 2
				p.InDim = math.MaxInt/2 + 2
				p.BF32 = []float32{3, 4}
			case "duplicate":
				w.Projections = append(w.Projections, w.Projections[0])
			case "alloc":
				mem.failAlloc = 2
			case "copy":
				mem.failCopy = 2
			case "oom":
				mem.oom = 1
				mem.failAlloc = 3
			}
			if h, err := m.LoadLoopedLoRA(w); err == nil || h != nil || len(m.loopedDevice().handles) != 0 {
				t.Fatalf("handle=%v err=%v", h, err)
			}
			if mem.failAlloc == 0 && mem.failCopy == 0 && len(mem.sizes) != 0 {
				t.Fatal("allocated before validation")
			}
		})
	}
}

func TestKudaLoRAUploadLimit(t *testing.T) {
	m, mem := newLoRAMemory(t, true)
	w := mixedLoRAWeights()
	p := &w.Projections[0]
	p.DType = "f32"
	p.InDim = kudaLoRAPackBytes/4 + 1
	p.AF32 = make([]float32, p.InDim)
	p.OutDim = kudaLoRAPackBytes/4 - 1
	p.BF32 = make([]float32, p.OutDim)
	w.Projections[1].InDim = 2
	w.Projections[1].ABF16 = []uint16{4, 5}
	h, err := m.LoadLoopedLoRA(w)
	if err != nil {
		t.Fatal(err)
	}
	defer h.Release()
	if !slices.Equal(mem.sizes, []int{kudaLoRAPackBytes + 4, kudaLoRAPackBytes, 12}) || cap(m.loopedDevice().loraUpload) != kudaLoRAPackBytes {
		t.Fatalf("allocations %v, scratch %d", mem.sizes, cap(m.loopedDevice().loraUpload))
	}
}

func TestKudaCUDAMixedLoRA(t *testing.T) {
	t.Setenv("EOS_KUDA", "1")
	m := newLoopedTestVocab(t, "q4", 8, 1, 8)
	ld := m.loopedDevice()
	w := mixedLoRAWeights()
	w.Projections[0].Scale = 1
	k := &w.Projections[1]
	k.Scale = 1
	k.ABF16 = []uint16{0x3f80, 0x4000, 0x4040} // 1, 2, 3
	k.BBF16 = []uint16{0x4080, 0xbf80}         // 4, -1
	h, err := m.LoadLoopedLoRA(w)
	if err != nil {
		t.Fatal(err)
	}
	defer h.Release()
	// Reuse the staging buffer for another adapter while the first is live.
	clear(w.Projections[0].AF32)
	clear(k.ABF16)
	other, err := m.LoadLoopedLoRA(w)
	if err != nil {
		t.Fatal(err)
	}
	if err := other.Release(); err != nil {
		t.Fatal(err)
	}
	if err := m.SetActiveLoopedLoRA(h); err != nil {
		t.Fatal(err)
	}
	if h.DeviceBytes() != 30 || m.r.Stats().KudaLoRAPacks != 4 {
		t.Fatal("mixed adapter did not use two packs per upload")
	}
	if err := m.r.withContext(func() error {
		x, err := ld.uploadF32Slice([]float32{1, 2, 3})
		if err != nil {
			return err
		}
		for i, want := range [][]float32{{-4}, {61, -8}} {
			p := w.Projections[i]
			dst, err := ld.uploadF32Slice([]float32{5, 6})
			if err != nil {
				return err
			}
			if err := ld.applyLoRA(0, p.Target, x, dst, p.InDim, p.OutDim); err != nil {
				return err
			}
			got, err := ld.downloadF32(p.OutDim, dst)
			if err != nil {
				return err
			}
			if !slices.Equal(got, want) {
				t.Fatalf("%s output %v want %v", p.Target, got, want)
			}
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}

func kudaTestPackedLoRA(rank, cols, rows int) backend.MoELoRAProjection {
	makeMatrix := func(r, c int) ([]byte, []float32, []float32) {
		stride, groups := (c+1)/2, (c+63)/64
		codes, scales, values := make([]byte, r*stride), make([]float32, r*groups), make([]float32, r*c)
		for i := range scales {
			scales[i] = float32(i%11+1) / 103
		}
		for i := range r {
			for j := range c {
				q := (i + 7*j + 3) % 16
				codes[i*stride+j/2] |= byte(q) << (4 * (j % 2))
				values[i*c+j] = float32(q-8) * scales[i*groups+j/64]
			}
		}
		return codes, scales, values
	}
	a, as, af := makeMatrix(rank, cols)
	b, bs, bf := makeMatrix(rows, rank)
	return backend.MoELoRAProjection{Target: backend.MoETargetAttnOut, DType: "q4", InDim: cols, OutDim: rows, Rank: rank, Scale: 0.25, AF32: af, BF32: bf,
		PackedQ4: &backend.MoELoRAQ4{A: a, B: b, AScales: as, BScales: bs}}
}

func TestKudaPackedLoRAUpload(t *testing.T) {
	for _, why := range []string{"packed", "disabled", "missing kernel", "edited", "truncated", "large"} {
		t.Run(why, func(t *testing.T) {
			m, mem := newLoRAMemory(t, why != "disabled")
			m.r.kuda.loraQ4 = kudaLoRAKernels{3, 4}
			p := kudaTestPackedLoRA(7, 65, 11)
			switch why {
			case "missing kernel":
				m.r.kuda.loraQ4.output = 0
			case "edited":
				p.BF32[len(p.BF32)-1]++
			case "truncated":
				p.PackedQ4.AScales = p.PackedQ4.AScales[:1]
			case "large":
				p = kudaTestPackedLoRA(257, 65, 11)
			}
			h, err := m.LoadLoopedLoRA(backend.MoELoRAWeights{Projections: []backend.MoELoRAProjection{p}})
			if err != nil {
				t.Fatal(err)
			}
			defer h.Release()
			dev := h.(*loopedLoRAHandleImpl).projs[0]
			if why != "packed" {
				if dev.isQ4 || dev.isBF16 || h.DeviceBytes() != 4*(len(p.AF32)+len(p.BF32)) {
					t.Fatal("expected dense fallback")
				}
				return
			}
			// Two 64-weight groups per A row, one word per B row and a padded input.
			if !dev.isQ4 || dev.isBF16 || dev.aScale != dev.aPtr+7*64 || dev.bPtr != dev.aScale+7*8 || dev.bScale != dev.bPtr+11*4 || dev.paddedInput != dev.bScale+11*4 || h.DeviceBytes() != 7*72+11*8+128*4 {
				t.Fatalf("wrong layout %+v (%d bytes)", dev, h.DeviceBytes())
			}
			for row := 0; row < 7; row++ {
				got := mem.live[dev.aPtr][row*64 : (row+1)*64]
				src := p.PackedQ4.A[row*33 : (row+1)*33]
				if !slices.Equal(got[:32], src[:32]) || got[32] != src[32]|0x80 || src[32] > 15 || !slices.Equal(got[33:], bytes.Repeat([]byte{0x88}, 31)) {
					t.Fatalf("row %d padded incorrectly", row)
				}
			}
			// A lost scale pointer must never send packed bytes to the dense kernel.
			ld := m.loopedDevice()
			ld.loraTmp = 16
			dev.aScale = 0
			if err := ld.launchLoRA(4, 8, &dev); err == nil {
				t.Fatal("accepted invalid packed descriptors")
			}
		})
	}
}

func checkKudaPackedProjections(t *testing.T, m *ResidentExperts, w backend.MoELoRAWeights) {
	t.Helper()
	packed, err := m.LoadLoopedLoRA(w)
	if err != nil {
		t.Fatal(err)
	}
	defer packed.Release()
	ref := w
	ref.Projections = slices.Clone(w.Projections)
	for i := range ref.Projections {
		ref.Projections[i].PackedQ4 = nil
	}
	dense, err := m.LoadLoopedLoRA(ref)
	if err != nil {
		t.Fatal(err)
	}
	defer dense.Release()
	t.Logf("dense bytes=%d packed bytes=%d projections=%d", dense.DeviceBytes(), packed.DeviceBytes(), len(w.Projections))
	ld := m.loopedDevice()
	if err := m.r.withContext(func() error {
		if err := ld.ensureScratchLocked(); err != nil {
			return err
		}
		for i, p := range w.Projections {
			if p.Rank == 0 {
				continue
			}
			a, b := &dense.(*loopedLoRAHandleImpl).projs[i], &packed.(*loopedLoRAHandleImpl).projs[i]
			if !b.isQ4 || a.isQ4 {
				return fmt.Errorf("projection %d did not select expected formats", i)
			}
			x, err := ld.uploadF32Slice(kudaValues(p.InDim, 13))
			if err != nil {
				return err
			}
			initial := kudaValues(p.OutDim+1, 9)
			var want []float32
			for _, proj := range []*loopedLoRAProjDev{a, b} {
				out, err := ld.uploadF32Slice(initial)
				if err != nil {
					return err
				}
				if err := ld.launchLoRA(x, out, proj); err != nil {
					return err
				}
				got, err := ld.downloadF32(len(initial), out)
				if err != nil {
					return err
				}
				if got[p.OutDim] != initial[p.OutDim] {
					return fmt.Errorf("overwrote guard")
				}
				if want == nil {
					want = got
					continue
				}
				for j, v := range got {
					if math.Float32bits(v) != math.Float32bits(want[j]) {
						return fmt.Errorf("projection %d row %d: %v != %v", i, j, v, want[j])
					}
				}
			}
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if !m.r.Stats().KudaQ4LoRA {
		t.Fatal("no Q4 kernels ran")
	}
}

func TestKudaPackedLoRAZeroTail(t *testing.T) {
	for _, cols := range []int{1, 7, 8, 63, 64} {
		for _, align := range []int{8, 64} {
			src := bytes.Repeat([]byte{0xff}, (cols+1)/2)
			if cols%2 != 0 {
				src[len(src)-1] = 15
			}
			original := slices.Clone(src)
			dense := make([]float32, cols)
			for i := range dense {
				dense[i] = 7 * 0x1p125
			}
			got := kudaQ4Words(src, []float32{0x1p125}, dense, 1, cols, align)
			if !slices.Equal(src, original) || len(got) != (cols+align-1)/align*align/2 {
				t.Fatalf("bad packed layout for %d/%d", cols, align)
			}
			for j := 0; j < 2*len(got); j++ {
				want := byte(15)
				if j >= cols {
					want = 8
				}
				if got[j/2]>>(4*(j%2))&15 != want {
					t.Fatalf("bad nibble %d in %x", j, got)
				}
			}
		}
	}
}

func TestKudaCUDAPackedLoRA(t *testing.T) {
	t.Setenv("EOS_KUDA", "1")
	m := newLoopedTestVocab(t, "q4", 8, 1, 8)
	var w backend.MoELoRAWeights
	for i, rank := range []int{1, 7, 16, 64, 65, 129, 256} {
		p := kudaTestPackedLoRA(rank, 257, 131)
		p.Layer = i
		w.Projections = append(w.Projections, p)
	}
	// Padded -8 codes would overflow the dequantized weight to
	// infinity. The real rank activation and update are both zero.
	p := kudaTestPackedLoRA(1, 1, 1)
	p.Layer = len(w.Projections)
	p.PackedQ4.A[0], p.PackedQ4.B[0] = 8, 15
	p.PackedQ4.AScales[0], p.PackedQ4.BScales[0] = 0x1p125, 0x1p125
	p.AF32[0], p.BF32[0] = 0, 7*0x1p125
	w.Projections = append(w.Projections, p)
	checkKudaPackedProjections(t, m, w)
}

func kudaAdapterWeights(layers, dim int) backend.MoELoRAWeights {
	const rank = 8
	w := backend.MoELoRAWeights{AdapterID: "trial", Digest: "test"}
	for layer := range layers {
		for j, tgt := range []backend.MoENeedleTarget{backend.MoETargetAttnQ, backend.MoETargetAttnK, backend.MoETargetAttnV, backend.MoETargetAttnOut, backend.MoETargetRouter} {
			n := dim
			if j == 1 || j == 2 {
				n = max(32, dim/4)
			}
			if j == 4 {
				n = 64
			}
			w.Projections = append(w.Projections, backend.MoELoRAProjection{Layer: layer, Target: tgt, InDim: dim, OutDim: n, Rank: rank, Scale: 0.25, DType: "f32", AF32: kudaValues(dim*rank, layer*7+j), BF32: kudaValues(n*rank, layer*5+j+31)})
		}
		w.Projections = append(w.Projections, backend.MoELoRAProjection{Layer: layer, Target: backend.MoETargetRouterBias, OutDim: 64, DType: "bias", BiasDelta: kudaValues(64, layer+31)})
	}
	return w
}

// Measure loading and releasing the adapter separately from activation,
// inference and optimizer updates. The hidden size only affects the adapter.
func BenchmarkKudaCUDAAdapterUpload(b *testing.B) {
	for _, shape := range [][2]int{{2, 128}, {16, 1024}, {32, 3584}} {
		for _, mode := range []string{"0", "1"} {
			b.Run(fmt.Sprintf("layers%d_dim%d/kuda%s", shape[0], shape[1], mode), func(b *testing.B) {
				b.Setenv("EOS_KUDA", mode)
				m := newLoopedTestVocab(b, "q4", 8, 1, 8)
				w := kudaAdapterWeights(shape[0], shape[1])
				h, err := m.LoadLoopedLoRA(w)
				if err != nil {
					b.Fatal(err)
				}
				b.SetBytes(int64(h.DeviceBytes()))
				allocations := len(h.(*loopedLoRAHandleImpl).allocs)
				if err := h.Release(); err != nil {
					b.Fatal(err)
				}
				for b.Loop() {
					h, err := m.LoadLoopedLoRA(w)
					if err != nil {
						b.Fatal(err)
					}
					if err := h.Release(); err != nil {
						b.Fatal(err)
					}
				}
				b.ReportMetric(float64(allocations), "device-allocs/op")
			})
		}
	}
}
