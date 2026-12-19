//go:build darwin && cgo

package museglimmer

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// A one-hot embedding and shifted LM head give a known continuation. The
// attention values are nonzero, with uniform attention over a three-row
// sliding window in layer zero and the entire history in layer one.
func metalTestCheckpoint(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	const width = 128
	tc := TextConfig{
		HiddenSize: width, IntermediateSize: width, HeadDim: width, VocabSize: width,
		NumHiddenLayers: 2, NumAttentionHeads: 1, NumKeyValueHeads: 1,
		RMSNormEps: 1e-5, PostNormEps: 1e-8, SlidingWindow: 3,
		LayerTypes:     []string{"sliding_attention", "full_attention"},
		LayerRopeTheta: []float64{500000, 0},
	}
	data, err := json.Marshal(Config{TextConfig: tc})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), data, 0600); err != nil {
		t.Fatal(err)
	}
	type tensor = struct {
		dtype string
		shape []int
		data  []byte
	}
	tensors := map[string]tensor{}
	f32 := func(n int, v float32) tensor {
		var b [4]byte
		binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
		return tensor{"F32", []int{n}, bytes.Repeat(b[:], n)}
	}
	matrix := func(name string, shift int) {
		codes := make([]byte, width*width/2)
		if shift >= 0 {
			for col := range width {
				row := (col + shift) % width
				codes[(row*width+col)/2] = 2 << (4 * (col % 2))
			}
		}
		tensors[name+".weight"] = tensor{"U8", []int{width, width / 2}, codes}
		tensors[name+".weight_scale"] = tensor{"U8", []int{width, width / 16}, bytes.Repeat([]byte{0x38}, width*width/16)}
		tensors[name+".weight_scale_2"] = f32(1, 1)
	}
	matrix("model.language_model.embed_tokens", 0)
	matrix("lm_head", 1)
	tensors["model.language_model.norm.weight"] = f32(width, 1)
	for li := range tc.NumHiddenLayers {
		p := fmt.Sprintf("model.language_model.layers.%d.", li)
		for _, n := range []string{"input_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"} {
			tensors[p+n+".weight"] = f32(width, 0)
		}
		tensors[p+"post_attention_layernorm.weight"] = f32(width, -0.875)
		for _, n := range []string{"self_attn.q_proj", "self_attn.k_proj", "self_attn.gate_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"} {
			matrix(p+n, -1)
		}
		matrix(p+"self_attn.v_proj", 0)
		matrix(p+"self_attn.o_proj", 0)
	}
	makeSafeTensorFile(t, filepath.Join(dir, "model.safetensors"), tensors)
	return dir
}

type metalTestProposer struct {
	t                *testing.T
	calls, truncated int
}

func (d *metalTestProposer) TruncateDraft(accepted int) {
	if accepted != 1 {
		d.t.Fatalf("kept %d draft tokens", accepted)
	}
	d.truncated++
}

func (*metalTestProposer) TargetLayerIDs() []int { return []int{1, 0} }

func (d *metalTestProposer) Propose(anchor []float32, taps [][]float32, history []int, limit int) []int {
	d.calls++
	id := history[len(history)-1]
	if len(anchor) != 128 || anchor[id] != 1 || len(taps) != 2 || len(taps[0]) != 128 || len(taps[1]) != 128 {
		d.t.Fatal("missing anchor or draft taps")
	}
	// The last committed row has a one-hot residual and a contribution
	// from the preceding two tokens. A rejected suffix must not leak in.
	prev := history[len(history)-2]
	if !(taps[1][prev] > 10 && taps[1][prev-2] > 0.5 && taps[1][prev-3] == 0 &&
		taps[0][prev-3] > 0 && taps[0][prev] > taps[1][prev]) {
		d.t.Fatalf("anchor %d, layer 0 %v, layer 1 %v", id, taps[1][prev-3:prev+1], taps[0][prev-3:prev+1])
	}
	// One accepted token followed by a rejected suffix.
	return []int{id + 1, 1, 2, 3, 4, 5, 6}[:limit]
}

func TestMetalGlimmerPrefillAndDraft(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	dir := metalTestCheckpoint(t)
	for _, bits := range []int{4, 16} {
		t.Run(fmt.Sprintf("KV%d", bits), func(t *testing.T) {
			e, err := OpenMetalEngineWithOptions(dir, SM120Options{FullKVBits: bits, MaxFullSlots: 96})
			if err != nil {
				t.Fatal(err)
			}
			defer e.Close()
			st := e.Stats()
			if st.MaxFullSlots != 96 || st.PrefillBatch != 64 || st.FullKVBits != bits {
				t.Fatalf("unexpected options %+v", st)
			}
			prompt := make([]int, 79)
			for i := range prompt {
				prompt[i] = i + 1
			}
			for _, n := range []int{9, 66, 79} {
				want := make([]int, 9)
				for i := range want {
					want[i] = n + i + 1
				}
				opts := GenerateOptions{MaxTokens: len(want)}
				e.SetDrafter(nil)
				got, _, err := e.Generate(prompt[:n], opts)
				if err != nil || !slices.Equal(got, want) {
					t.Fatalf("prompt %d, normal decode %v, want %v, error %v", n, got, want, err)
				}
				d := &metalTestProposer{t: t}
				e.SetDrafter(d)
				got, st, err = e.Generate(prompt[:n], opts)
				if err != nil || !slices.Equal(got, want) || d.calls != 4 || d.truncated != 3 || st.SpecAccepted != 4 || st.SpecRounds != 4 {
					t.Fatalf("prompt %d, draft decode %v, want %v, calls %d, stats %+v, error %v", n, got, want, d.calls, st, err)
				}
			}
			if _, _, err = e.Generate(prompt, GenerateOptions{MaxTokens: 19}); err == nil {
				t.Error("accepted a prompt that would wrap full-attention KV")
			}
		})
	}
}
