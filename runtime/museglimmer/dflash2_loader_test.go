package museglimmer

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"
)

// Use a real safetensors header, including bare and model-prefixed keys,
// packed NVFP4 features, BF16 layers and a floating-point selector.
func tinyDFlashCheckpoint(t *testing.T, prefix, omit string, lm bool) string {
	t.Helper()
	dir := t.TempDir()
	cfg := DefaultGlimmer15AssistantConfig()
	cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize = 16, 23, 13
	cfg.NumHiddenLayers, cfg.NumAttentionHeads, cfg.NumKeyValueHeads, cfg.HeadDim = 2, 2, 1, 4
	cfg.DFlashConfig.TargetLayerIDs = []int{1, 3}
	cfg.DFlashConfig.ConvGroupSize = 4
	cfg.DFlashConfig.SelectorRank, cfg.DFlashConfig.SelectorTopK = 3, 2
	write := func(name string, b []byte) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(dir, name), b, 0600); err != nil {
			t.Fatal(err)
		}
	}
	conf, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	write("config.json", conf)
	header := map[string]any{}
	var data []byte
	put := func(name, kind string, shape []int, b []byte) {
		if name == omit {
			return
		}
		header[prefix+name] = map[string]any{"shape": shape, "dtype": kind, "data_offsets": []int{len(data), len(data) + len(b)}}
		data = append(data, b...)
	}
	rng := rand.New(rand.NewSource(42))
	floats := func(name string, shape []int, ones bool) {
		n := 1
		for _, d := range shape {
			n *= d
		}
		var raw []byte
		kind := "BF16"
		for range n {
			value := (rng.Float32() - .5) * .24
			if ones {
				value = 1
			}
			if name == "candidate_selector.hidden_projection.weight" || name == "fc.weight_scale_2" {
				kind = "F32"
				raw = binary.LittleEndian.AppendUint32(raw, math.Float32bits(value))
			} else {
				raw = binary.LittleEndian.AppendUint16(raw, uint16(math.Float32bits(value)>>16))
			}
		}
		put(name, kind, shape, raw)
	}
	packed := make([]byte, 16*16)
	for i := range packed {
		packed[i] = byte(rng.Intn(256))
	}
	put("fc.weight", "U8", []int{16, 16}, packed)
	put("fc.weight_scale", "F8_E4M3", []int{16, 2}, slices.Repeat([]byte{0x20}, 32))
	floats("fc.weight_scale_2", []int{}, true)
	floats("hidden_norm.weight", []int{16}, true)
	floats("norm.weight", []int{16}, true)
	for i := range 2 {
		p := fmt.Sprintf("layers.%d.", i)
		floats(p+"input_layernorm.weight", []int{16}, true)
		floats(p+"post_attention_layernorm.weight", []int{16}, true)
		for _, part := range []string{"q", "k"} {
			floats(p+"self_attn."+part+"_norm.weight", []int{4}, true)
		}
		for _, m := range []struct {
			key        string
			rows, cols int
		}{
			{"self_attn.q_proj", 8, 16}, {"self_attn.k_proj", 4, 16}, {"self_attn.v_proj", 4, 16}, {"self_attn.o_proj", 16, 8},
			{"mlp.gate_proj", 23, 16}, {"mlp.up_proj", 23, 16}, {"mlp.down_proj", 16, 23},
		} {
			floats(p+m.key+".weight", []int{m.rows, m.cols}, false)
		}
		if i == 0 {
			for _, kind := range []string{"attention_conv", "mlp_conv"} {
				floats(p+kind+".base_kernel", []int{2, 2, 16}, true)
				floats(p+kind+".kernel_projection.weight", []int{16, 16}, false)
			}
		}
	}
	floats("candidate_selector.hidden_projection.weight", []int{3, 16}, false)
	floats("candidate_selector.predecessor_codebook", []int{13, 3}, false)
	floats("candidate_selector.successor_codebook", []int{13, 3}, false)
	if lm {
		floats("lm_head.weight", []int{13, 16}, false)
	}
	meta, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	contents := binary.LittleEndian.AppendUint64(nil, uint64(len(meta)))
	contents = append(contents, meta...)
	write("model.safetensors", append(contents, data...))
	return dir
}

func draftInputs(h, n int) ([]float32, [][]float32) {
	rng := rand.New(rand.NewSource(117))
	row := func() []float32 {
		x := make([]float32, h)
		for i := range x {
			x[i] = rng.Float32() - .5
		}
		return x
	}
	taps := make([][]float32, n)
	for i := range taps {
		taps[i] = row()
	}
	return row(), taps
}

func TestRealDFlash2CPU(t *testing.T) {
	for _, prefix := range []string{"", "model."} {
		withHead := prefix != ""
		d, err := LoadDFlash2Assistant(tinyDFlashCheckpoint(t, prefix, "", withHead))
		if err != nil {
			t.Fatal(err)
		}
		if d.LayerCount() != 2 || d.layers[0].attentionConv.base == nil || d.layers[1].mlpConv.base != nil {
			t.Fatal("incomplete draft layer load")
		}
		x, taps := draftInputs(16, 2)
		before := d.draftHidden(x, taps)
		if len(before) != 16 {
			t.Fatalf("draft hidden %v", before)
		}
		original := slices.Clone(taps[0])
		clear(taps[0])
		if slices.Equal(d.draftHidden(x, taps), before) {
			t.Fatal("draft ignored tap context")
		}
		taps[0] = original
		for range 2 {
			if err := d.QuantizeINT8(); err != nil {
				t.Fatal(err)
			}
		}
		if d.fc.q8 == nil || d.hiddenProj.q8 == nil || (d.lmHead.q8 != nil) != withHead || d.fc.data != nil || d.fc.scales != nil || d.hiddenProj.f32 != nil {
			t.Fatal("incomplete head quantization")
		}
		for _, l := range d.layers {
			for _, m := range []draftLinear{l.q, l.k, l.v, l.o, l.gate, l.up, l.down} {
				if m.q8 == nil || m.data != nil {
					t.Fatal("incomplete layer quantization")
				}
			}
		}
		if similarity := cosine(before, d.draftHidden(x, taps)); !(similarity >= .999) {
			t.Fatalf("INT8 cosine %g", similarity)
		}
		history := []int{2, 6}
		got := d.Propose(x, taps, history, 4)
		if len(got) != 1 || got[0] < 0 || got[0] >= 13 || !slices.Equal(got, d.Propose(x, taps, history, 4)) {
			t.Fatalf("invalid or unstable proposal %v", got)
		}
		if d.Propose(x, taps, history, 0) != nil {
			t.Fatal("ignored draft limit")
		}
	}
}

func TestRealDFlash2PartialFallback(t *testing.T) {
	x, taps := draftInputs(16, 2)
	history := []int{2, 3, 1, 4, 2, 3}
	want := lookupDraft(history, 3)
	for _, omit := range []string{"layers.1.mlp.up_proj.weight", "candidate_selector.predecessor_codebook", "fc.weight_scale", "layers.0.attention_conv.base_kernel", ""} {
		d, err := LoadDFlash2Assistant(tinyDFlashCheckpoint(t, "", omit, false))
		if err != nil {
			t.Fatal(err)
		}
		input := taps
		if omit == "" {
			input = [][]float32{taps[0], taps[1][:15]}
		}
		if got := d.Propose(x, input, history, 3); len(want) == 0 || !slices.Equal(got, want) {
			t.Fatalf("omit %q got %v, want %v", omit, got, want)
		}
	}
}

func TestRealDFlash2Selector(t *testing.T) {
	d := &RealDFlash2Drafter{Config: AssistantConfig{VocabSize: 3},
		hiddenProj: draftLinear{realLinear: realLinear{rows: 2, cols: 2}, f32: []float32{1, 0, 0, 1}},
		predBook:   []float32{1, 0, 0, 1, 0, 0}, succBook: []float32{0, 1, 1, 0, 1, 0}}
	for prev, want := range []int{1, 0, 0} {
		if got := d.selectToken([]float32{1, 1}, prev); got != want {
			t.Fatalf("prev %d got %d, want %d", prev, got, want)
		}
	}
}

func TestRealDFlash2Checkpoint(t *testing.T) {
	dir := os.Getenv("EOS_GLIMMER_DFLASH_MODEL")
	if dir == "" {
		t.Skip("set EOS_GLIMMER_DFLASH_MODEL to the Glimmer 1.5 NVFP4 assistant directory")
	}
	d, err := LoadDFlash2Assistant(dir)
	if err != nil {
		t.Fatal(err)
	}
	if d.LayerCount() != 5 || d.TensorCount() != 153 {
		t.Fatalf("loaded %d layers, %d tensors", d.LayerCount(), d.TensorCount())
	}
	if err := d.QuantizeINT8(); err != nil {
		t.Fatal(err)
	}
	x, taps := draftInputs(d.Config.HiddenSize, len(d.TargetLayerIDs()))
	start := time.Now()
	got := d.Propose(x, taps, []int{1, 2}, 1)
	t.Logf("CPU draft, one synthetic query: %v", time.Since(start))
	if len(got) != 1 || got[0] < 0 || got[0] >= d.Config.VocabSize || !slices.Equal(got, d.Propose(x, taps, []int{1, 2}, 1)) {
		t.Fatalf("invalid or unstable draft %v", got)
	}
}

func TestStopColdDraft(t *testing.T) {
	d := &RealDFlash2Drafter{}
	if stopColdDraft(d, 1, 0) || !stopColdDraft(d, 2, 0) || stopColdDraft(d, 2, 1) || stopColdDraft(nil, 3, 0) {
		t.Fatal("unexpected checkpoint fallback decision")
	}
}
