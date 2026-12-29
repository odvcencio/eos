package portable

import (
	"errors"
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

type batchTestDevice struct {
	fusedTestDevice
	maxBytes int
	used     int
	plans    [][]Dispatch
	fail     bool
}

func (*batchTestDevice) SupportsPackedPrefill() bool { return true }
func (d *batchTestDevice) Allocate(size int) (Buffer, error) {
	if d.maxBytes > 0 && d.used+size > d.maxBytes {
		return nil, errors.New("device budget")
	}
	d.used += size
	return d.testDevice.Allocate(size)
}
func (d *batchTestDevice) Execute(_ []Group, plan []Dispatch, _ uint32, _ []float32) error {
	if d.fail {
		return errors.New("submit failed")
	}
	d.plans = append(d.plans, append([]Dispatch(nil), plan...))
	return nil
}

func packedFixture() (backend.FastDecoderConfig, backend.FastDecoderLinearWeight, backend.FastDecoderLayerWeights, []float32) {
	const width = 64
	cfg := backend.FastDecoderConfig{HiddenSize: width, IntermediateSize: width, VocabSize: 8, NumAttentionHeads: 1, NumKeyValueHeads: 1, HeadDim: width, NumHiddenLayers: 1, MaxPositionEmbeddings: 24, RopeTheta: 10000, RMSNormEps: 1e-5, TieWordEmbeddings: true, SlidingWindowSize: 5}
	matrix := func(rows int) backend.FastDecoderLinearWeight {
		return backend.FastDecoderLinearWeight{Rows: rows, Cols: width, Format: "q8", GroupSize: 64, Q8: make([]int8, rows*width), Scales: make([]float32, rows)}
	}
	v := matrix(width)
	norm := make([]float32, width)
	layer := backend.FastDecoderLayerWeights{InputLayernorm: norm, PostAttentionLayernorm: norm, QProj: v, KProj: v, VProj: v, OProj: v, GateProj: v, UpProj: v, DownProj: v}
	return cfg, matrix(8), layer, norm
}

func TestPackedPrefillPlan(t *testing.T) {
	const width = 64
	cfg, embed, layer, norm := packedFixture()
	for _, tc := range []struct {
		name         string
		limit, chunk int
		packed       bool
	}{
		{"full", 0, 16, true},
		// 16 rows alone fit, but only eight fit alongside the 12,288-byte KV cache.
		{"limited", 30000, 8, true},
		{"one", 15000, 1, true},
		{"no-scratch", 13000, 0, true},
		{"unsupported", 0, 1, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			l := layer
			if !tc.packed {
				l.DownProj.GroupSize = 32
				l.DownProj.Scales = make([]float32, width*2)
			}
			device := &batchTestDevice{maxBytes: tc.limit}
			dec, err := New(device, cfg, embed, []backend.FastDecoderLayerWeights{l}, norm, backend.FastDecoderLinearWeight{})
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			before := len(device.buffers)
			cacheHandle, err := dec.NewCache(24)
			if tc.chunk == 0 {
				stats := dec.Stats()
				if err == nil || stats.KVBytes != 0 || stats.ScratchBytes != 0 ||
					len(device.buffers) != before+1 || !device.buffers[before].closed {
					t.Fatalf("failed allocation leaked a KV buffer or accounting: %v, %+v", err, stats)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			defer cacheHandle.Close()
			c := cacheHandle.(*cache)
			if c.batch != tc.chunk || c.owner.packedPrefill != tc.packed {
				t.Fatalf("batch %d packed %v", c.batch, c.owner.packedPrefill)
			}
			if _, err := dec.Forward([]int32{1, 2, 3}, c, false); err != nil {
				t.Fatal(err)
			}
			device.plans = nil
			if _, err := dec.Forward(make([]int32, 19), c, true); err != nil {
				t.Fatal(err)
			}
			if c.position != 22 {
				t.Fatalf("position %d", c.position)
			}
			if !tc.packed {
				if len(device.plans) != 2 || len(device.plans[0]) != 16*15 {
					t.Fatalf("scalar plan %+v", device.plans)
				}
				return
			}
			if c.scratchSize != uint64(4*(7*width*tc.chunk+8)) {
				t.Fatalf("scratch %d", c.scratchSize)
			}
			if len(device.plans) != (19+tc.chunk-1)/tc.chunk {
				t.Fatalf("plans %d", len(device.plans))
			}
			for i, plan := range device.plans {
				n := min(tc.chunk, 19-i*tc.chunk)
				last := i == len(device.plans)-1
				extra := 0
				if last {
					extra = 2
				}
				if len(plan) != n+11+extra {
					t.Fatalf("chunk %d length %d", i, len(plan))
				}
				for j := range n {
					if p := plan[j].Params; p.Op != opLookup || p.Dst != uint32(j*width) {
						t.Fatalf("lookup %+v", p)
					}
				}
				var modes [3]int
				for _, op := range plan[n : n+11] {
					p := op.Params
					switch p.Op {
					case opLinear:
						if p.C != uint32(n) {
							t.Fatalf("linear batch %+v", p)
						}
						modes[p.D]++
					case opNormKV:
						if op.Y != uint32(n) || p.A != uint32(3+i*tc.chunk) {
							t.Fatalf("append %+v", op)
						}
					case opFusedAttention:
						if op.Y != uint32(n) || p.G != 5 || p.C+p.E != uint32(4+i*tc.chunk) {
							t.Fatalf("mask %+v", op)
						}
					case opNorm:
						if op.X != uint32(n) {
							t.Fatalf("norm %+v", op)
						}
					default:
						t.Fatalf("unfused op %+v", op)
					}
				}
				if modes != [3]int{4, 2, 1} {
					t.Fatalf("stores %v", modes)
				}
				if last && plan[len(plan)-2].Params.Src != uint32((n-1)*width) {
					t.Fatal("wrong final token")
				}
			}
		})
	}
}

func TestPackedDecodeCommit(t *testing.T) {
	cfg, embed, layer, norm := packedFixture()
	dev := &batchTestDevice{}
	dec, err := New(dev, cfg, embed, []backend.FastDecoderLayerWeights{layer}, norm, backend.FastDecoderLinearWeight{})
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	batch := dec.(backend.PortableBatchDecoder)
	alloc := func(n int) *cache {
		c, err := dec.NewCache(n)
		if err != nil {
			t.Fatal(err)
		}
		return c.(*cache)
	}
	a, b := alloc(3), alloc(1)
	stores := []backend.PortableDecoderCache{a, b}
	step := func() error {
		_, err := batch.DecodeBatch([]int32{2, 3}, stores)
		return err
	}
	if _, err := batch.DecodeBatch([]int32{2, 3}, []backend.PortableDecoderCache{a, a}); err == nil {
		t.Fatal("duplicate cache")
	}
	if _, err := batch.DecodeBatch([]int32{2, -1}, stores); err == nil {
		t.Fatal("invalid token")
	}
	dev.maxBytes = dev.used
	if err := step(); !errors.Is(err, backend.ErrDecodeBatchUnavailable) {
		t.Fatal(err)
	}
	dev.maxBytes = 0
	dev.fail = true
	if err := step(); err == nil || errors.Is(err, backend.ErrDecodeBatchUnavailable) {
		t.Fatalf("submit error: %v", err)
	}
	if a.position != 0 || b.position != 0 || dec.Stats().DecodeRows != 0 {
		t.Fatal("advanced on failure")
	}
	dev.fail = false
	if err := step(); err != nil {
		t.Fatal(err)
	}
	if err := step(); err == nil {
		t.Fatal("full second cache accepted")
	}
	if a.position != 1 || b.position != 1 || dec.Stats().DecodeRows != 2 {
		t.Fatal("non-atomic position update")
	}
	b.Close()
	if err := step(); err == nil {
		t.Fatal("closed peer")
	}
	a.Close()
	if st := dec.Stats(); st.ScratchBytes != 0 || st.KVBytes != 0 {
		t.Fatalf("leaked buffers: %+v", st)
	}
}
