package mistral

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"testing"
)

// decoderTestWeights uses the native Small 4 tensor names and a compressed
// expert in every routed and shared branch. Each packed 2x2 matrix has one
// scale per row and a quantization gain of two, so code 2 decodes to 0.5.
func decoderTestWeights(t testing.TB) *Weights {
	t.Helper()
	header := map[string]any{}
	var data []byte
	add := func(name, dtype string, shape []int, raw []byte) {
		header[name] = map[string]any{"dtype": dtype, "shape": shape, "data_offsets": [2]int{len(data), len(data) + len(raw)}}
		data = append(data, raw...)
	}
	f32 := func(name string, shape []int, v ...float32) {
		var raw []byte
		for _, x := range v {
			raw = binary.LittleEndian.AppendUint32(raw, math.Float32bits(x))
		}
		add(name, "F32", shape, raw)
	}
	packed := func(name string, x, y byte) {
		add(name+".weight_packed", "U8", []int{2, 1}, []byte{x, y})
		add(name+".weight_scale", "F8_E4M3", []int{2, 1}, []byte{0x38, 0x38})
		f32(name+".weight_global_scale", []int{1}, 2)
	}
	f32("tok_embeddings.weight", []int{3, 2}, 1, .25, .5, 1, -.75, 1)
	f32("norm.weight", []int{2}, 1, 1)
	f32("output.weight", []int{3, 2}, 1, 0, 0, 1, .25, -.5)
	for i := 0; i < 2; i++ {
		p := fmt.Sprintf("layers.%d.", i)
		f32(p+"attention_norm.weight", []int{2}, 1, 1)
		f32(p+"attention.wq_a.weight", []int{2, 2}, 1, 0, 0, 1)
		f32(p+"attention.q_a_norm.weight", []int{2}, .75, 1)
		f32(p+"attention.wq_b.weight", []int{6, 2}, 1, 0, 0, 1, 1, 0, 0, 1, -1, 0, 0, .5)
		f32(p+"attention.wkv_a_with_mqa.weight", []int{6, 2}, 1, 0, 0, 1, 0, 1, 1, 0, 0, -1, 1, 0)
		f32(p+"attention.kv_a_norm.weight", []int{2}, 1, .75)
		f32(p+"attention.wkv_b.weight", []int{4, 2}, 1, 0, 0, .5, 0, 1, -.5, 0)
		f32(p+"attention.wo.weight", []int{2, 2}, .5, 0, 0, .25)
		f32(p+"ffn_norm.weight", []int{2}, 1, 1)
		f32(p+"gate.weight", []int{2, 2}, 1, 0, 0, 1)
		for _, branch := range []string{"experts.0", "experts.1", "shared_experts"} {
			packed(p+branch+".w1", 0x02, 0x20)
			packed(p+branch+".w3", 0x20, 0x02)
		}
		packed(p+"experts.0.w2", 0x02, 0x20)
		packed(p+"experts.1.w2", 0x0a, 0xa0)
		packed(p+"shared_experts.w2", 0x20, 0x02)
	}
	raw, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	putWeightFile(t, dir, "consolidated.safetensors", string(raw), data)
	return openTestWeights(t, dir)
}

func smallDecoderConfig() Config {
	return Config{
		Dim: 2, Layers: 2, Heads: 1, KVHeads: 1, HeadDim: 6, MaxContext: 4,
		QRank: 2, KVRank: 2, NopeDim: 2, RopeDim: 4, ValueDim: 2,
		VocabSize: 3, RopeTheta: 10000, NormEps: 1e-6,
		YaRN:          &YaRNConfig{Factor: 128, Beta: 32, Alpha: 1, OriginalMax: 8192},
		Llama4Scaling: &Llama4Scaling{Beta: 0.1, OriginalMax: 2},
		MoE:           &MoEConfig{Experts: 2, ExpertsPerToken: 1, HiddenDim: 2, SharedExperts: 1, RoutedScale: 1.25},
	}
}

func TestDecoderSmall4AttentionScale(t *testing.T) {
	c := smallDecoderConfig()
	c.HeadDim = 128
	c.Llama4Scaling.OriginalMax = 8192
	// Small 4's published mscale and mscale_all_dim are both one.
	for _, tc := range []struct {
		pos  int
		want float64
	}{
		{0, .19496949473302966}, {8191, .19496949473302966},
		{8192, .20848375028996932}, {16383, .20848375028996932},
		{16384, .21638908301594154}, {1048575, .2895692836316073},
	} {
		if got := decoderAttentionScale(c, tc.pos); !(math.Abs(got-tc.want) < 1e-12) {
			t.Errorf("position %d: got %.14g, want %.14g", tc.pos, got, tc.want)
		}
	}
	c.YaRN, c.Llama4Scaling = nil, nil
	if got := decoderAttentionScale(c, 8192); got != 1/math.Sqrt(128) {
		t.Fatalf("base scale %g", got)
	}
}

func TestDecoderSmall4Incremental(t *testing.T) {
	w := decoderTestWeights(t)
	c := smallDecoderConfig()
	d, err := NewDecoder(c, w, 3)
	if err != nil {
		t.Fatal(err)
	}
	// Mutating the source configuration must not change an existing cache.
	c.Llama4Scaling.OriginalMax = 0
	c.YaRN.Factor = 1
	c.MoE.RoutedScale = 2
	// Independent float64 dense-attention reference for tokens [0,1,2].
	// The two complex RoPE frequencies are 1 and (1+1/128)/200.
	// The third token also crosses the shortened Llama 4 scaling interval.
	want := [][3]float64{
		{1.4096459491, -.1135580598, .4091905172},
		{1.1499504103, .8231720974, -.1240984461},
		{-.1781860787, 1.4029415352, -.7460172873},
	}
	checkLength := func(n int) {
		t.Helper()
		if d.Len() != n {
			t.Fatalf("decoder length %d, want %d", d.Len(), n)
		}
		for i, a := range d.attention {
			if a.Len() != n {
				t.Fatalf("layer %d length %d, want %d", i, a.Len(), n)
			}
		}
	}
	step := func(id int) {
		t.Helper()
		got, err := d.Step(id)
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != len(want[id]) {
			t.Fatalf("token %d: got %d logits", id, len(got))
		}
		for i, v := range got {
			if !(math.Abs(float64(v)-want[id][i]) < 2e-5) {
				t.Fatalf("token %d, logit %d: got %g, want %g", id, i, v, want[id][i])
			}
		}
		checkLength(id + 1)
	}
	step(0)
	// Fail after one layer and again after the last layer. Neither error
	// may change the next readout when retrying from the same prefix.
	for _, name := range []string{"layers.1.attention.wq_b.weight", "output.weight"} {
		saved := w.tensors[name]
		delete(w.tensors, name)
		if _, err := d.Step(1); err == nil {
			t.Fatalf("accepted missing %s", name)
		}
		w.tensors[name] = saved
		checkLength(1)
	}
	if _, err := d.Step(3); err == nil {
		t.Fatal("accepted invalid token")
	}
	checkLength(1)
	step(1)
	step(2)
	if _, err := d.Step(0); err == nil {
		t.Fatal("accepted token beyond cache limit")
	}
	for _, n := range []int{-1, 4} {
		if err := d.Truncate(n); err == nil {
			t.Fatalf("accepted prefix length %d", n)
		}
	}
	checkLength(3)
	if err := d.Truncate(1); err != nil {
		t.Fatal(err)
	}
	checkLength(1)
	step(1)
	step(2)
	d.Reset()
	checkLength(0)
	step(0)
}

func TestDecoderRejectsInvalidConfig(t *testing.T) {
	w := decoderTestWeights(t)
	for _, mutate := range []func(*Config){
		func(c *Config) { c.RopeTheta = math.NaN() },
		func(c *Config) { c.NormEps = math.Inf(1) },
		func(c *Config) { c.Llama4Scaling.OriginalMax = 0 },
		func(c *Config) { c.Llama4Scaling.Beta = math.NaN() },
		func(c *Config) { c.MoE.RoutedScale = -1 },
		func(c *Config) { c.MoE.RoutedScale = math.SmallestNonzeroFloat64 },
		func(c *Config) { c.MoE.RoutedScale = math.MaxFloat64 },
		func(c *Config) { c.MoE.SharedExperts = 2 },
		func(c *Config) { c.MoE.RenormStrategy = "sigmoid" },
		func(c *Config) { c.KVRank = math.MaxUint64 },
		func(c *Config) { c.QRank = math.MaxUint64 },
		func(c *Config) { c.Layers = math.MaxUint64 },
		func(c *Config) { c.MaxContext = 1 },
	} {
		c := smallDecoderConfig()
		mutate(&c)
		if _, err := NewDecoder(c, w, 2); err == nil {
			t.Fatalf("accepted invalid config %+v", c)
		}
	}
}
