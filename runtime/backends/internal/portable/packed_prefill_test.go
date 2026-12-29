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
	d.plans = append(d.plans, append([]Dispatch(nil), plan...))
	return nil
}

func TestPackedPrefillPlan(t *testing.T) {
	const width = 64
	cfg := backend.FastDecoderConfig{HiddenSize: width, IntermediateSize: width, VocabSize: 8, NumAttentionHeads: 1, NumKeyValueHeads: 1, HeadDim: width, NumHiddenLayers: 1, MaxPositionEmbeddings: 24, RopeTheta: 10000, RMSNormEps: 1e-5, TieWordEmbeddings: true, SlidingWindowSize: 5}
	matrix := func(rows int) backend.FastDecoderLinearWeight {
		return backend.FastDecoderLinearWeight{Rows: rows, Cols: width, Format: "q8", GroupSize: 64, Q8: make([]int8, rows*width), Scales: make([]float32, rows)}
	}
	v := matrix(width)
	norm := make([]float32, width)
	layer := backend.FastDecoderLayerWeights{InputLayernorm: norm, PostAttentionLayernorm: norm, QProj: v, KProj: v, VProj: v, OProj: v, GateProj: v, UpProj: v, DownProj: v}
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
			dec, err := New(device, cfg, matrix(8), []backend.FastDecoderLayerWeights{l}, norm, backend.FastDecoderLinearWeight{})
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
