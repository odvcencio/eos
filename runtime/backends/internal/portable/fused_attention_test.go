package portable

import (
	"m31labs.dev/eos/runtime/backend"
	"testing"
)

type fusedTestDevice struct{ testDevice }

func (*fusedTestDevice) SupportsFusedAttention(width int) bool { return width == 64 }

func TestFusedAttentionPlan(t *testing.T) {
	const heads, kvHeads, width, capacity = 4, 2, 64, 1024
	cfg := backend.FastDecoderConfig{
		HiddenSize: 4, IntermediateSize: 4, VocabSize: 3, HeadDim: width, NumKeyValueHeads: kvHeads,
		NumAttentionHeads: heads, NumHiddenLayers: 2, MaxPositionEmbeddings: capacity,
		RopeTheta: 10000, RMSNormEps: 1e-5, TieWordEmbeddings: true, SlidingWindowSize: 7, GlobalLayerStride: 2,
	}
	linear := func(r, c int) backend.FastDecoderLinearWeight {
		return backend.FastDecoderLinearWeight{Rows: r, Cols: c, F32: make([]float32, r*c)}
	}
	norm := []float32{1, 1, 1, 1}
	layer := backend.FastDecoderLayerWeights{
		InputLayernorm: norm, PostAttentionLayernorm: norm,
		QProj: linear(heads*width, 4), KProj: linear(kvHeads*width, 4), VProj: linear(kvHeads*width, 4),
		OProj: linear(4, heads*width), GateProj: linear(4, 4), UpProj: linear(4, 4), DownProj: linear(4, 4),
	}
	makePlan := func(device Device) (*cache, []Dispatch) {
		d, err := New(device, cfg, linear(3, 4), []backend.FastDecoderLayerWeights{layer, layer}, norm, backend.FastDecoderLinearWeight{})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(d.Close)
		storage, err := d.NewCache(capacity)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(storage.Close)
		c := storage.(*cache)
		return c, c.owner.chunkCommands(nil, c, []int32{1}, capacity-1)
	}
	regular, old := makePlan(&testDevice{})
	fused, commands := makePlan(&fusedTestDevice{})
	if saved := regular.scratchSize - fused.scratchSize; saved != 4*heads*capacity || fused.scratch.logits != fused.scratch.scores || regular.kvBytes != fused.kvBytes {
		t.Fatalf("scratch savings=%d, KV sizes=%d/%d", saved, regular.kvBytes, fused.kvBytes)
	}
	if len(old)-len(commands) != 3*cfg.NumHiddenLayers {
		t.Fatalf("dispatch count %d -> %d", len(old), len(commands))
	}
	var appends, attention int
	for i, cmd := range commands {
		p := cmd.Params
		switch p.Op {
		case opNormKV:
			appends++
			if cmd.X != heads+kvHeads || p.A != capacity-1 || p.B == 0 || p.D != heads || p.E != kvHeads || p.F != capacity || p.G != fused.scratch.v || p.Src != fused.scratch.q || p.Dst != fused.scratch.k {
				t.Fatalf("bad KV command %+v", cmd)
			}
		case opFusedAttention:
			attention++
			count := uint32(capacity)
			if cmd.Set == 1 {
				count = 7
			}
			if i == 0 || commands[i-1].Params.Op != opNormKV || commands[i-1].Set != cmd.Set || cmd.X != heads || p.A != heads/kvHeads || p.B != width*kvHeads || p.C != count || p.E != capacity-count || p.F != capacity || p.Src != fused.scratch.q || p.Dst != fused.scratch.attn {
				t.Fatalf("bad attention command %+v", cmd)
			}
		case opScores, opStoreKV, opAttention:
			t.Fatalf("unexpected unfused command %+v", cmd)
		}
	}
	if appends != 2 || attention != 2 {
		t.Fatalf("KV=%d attention=%d", appends, attention)
	}
}
