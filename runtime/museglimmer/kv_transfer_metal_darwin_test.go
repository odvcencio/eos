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
	"reflect"
	"slices"
	"testing"
	"time"
)

func metalKVTransferTestCheckpoint(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	const width = 128
	tc := TextConfig{
		HiddenSize: width, IntermediateSize: width, HeadDim: width, VocabSize: width,
		NumHiddenLayers: 2, NumAttentionHeads: 1, NumKeyValueHeads: 1,
		RMSNormEps: 1e-5, PostNormEps: 1e-8, SlidingWindow: 4,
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

func TestMetalEOSKV1RoundTripParity(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skipf("Metal unavailable: %v", err)
	}
	dir := metalKVTransferTestCheckpoint(t)
	// Prompt len 12 > SlidingWindow (4) so sliding ring wraps multiple times!
	prompt := []int{20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31}

	for _, bits := range []int{4, 16} {
		t.Run(fmt.Sprintf("KV%d", bits), func(t *testing.T) {
			e, err := OpenMetalEngineWithOptions(dir, SM120Options{
				FullKVBits:    bits,
				MaxFullSlots:  256,
				MaxBatchSlots: 2,
			})
			if err != nil {
				t.Fatalf("OpenMetalEngineWithOptions(KV%d): %v", bits, err)
			}
			defer func() { _ = e.Close() }()

			firstTok, err := e.PrefillSlot(0, prompt, nil)
			if err != nil {
				t.Fatalf("PrefillSlot(0): %v", err)
			}

			t0 := time.Now()
			snap, err := e.ExportSlotKV(0, firstTok)
			if err != nil {
				t.Fatalf("ExportSlotKV: %v", err)
			}
			exportMS := float64(time.Since(t0).Microseconds()) / 1000.0

			t1 := time.Now()
			var wire bytes.Buffer
			if err := EncodeSlotKV(&wire, snap); err != nil {
				t.Fatalf("EncodeSlotKV: %v", err)
			}
			encodeMS := float64(time.Since(t1).Microseconds()) / 1000.0

			t2 := time.Now()
			decSnap, err := DecodeSlotKV(bytes.NewReader(wire.Bytes()))
			if err != nil {
				t.Fatalf("DecodeSlotKV: %v", err)
			}
			decodeMS := float64(time.Since(t2).Microseconds()) / 1000.0

			t3 := time.Now()
			if err := e.ImportSlotKV(1, decSnap); err != nil {
				t.Fatalf("ImportSlotKV(1): %v", err)
			}
			importMS := float64(time.Since(t3).Microseconds()) / 1000.0

			if decSnap.FirstToken != firstTok || decSnap.SeqLen != len(prompt) {
				t.Fatalf("metadata mismatch: firstTok=%d/%d seqLen=%d/%d",
					decSnap.FirstToken, firstTok, decSnap.SeqLen, len(prompt))
			}

			// Verify firstTok=-1 round-trip preserves slotSeqLens cleanly too.
			snapNeg, err := e.ExportSlotKV(0, -1)
			if err != nil {
				t.Fatalf("ExportSlotKV(-1): %v", err)
			}
			if snapNeg.FirstToken != -1 || snapNeg.SeqLen != len(prompt) {
				t.Fatalf("ExportSlotKV(-1) mismatch: %d, %d", snapNeg.FirstToken, snapNeg.SeqLen)
			}

			tok0, tok1 := firstTok, decSnap.FirstToken
			var seq0, seq1 []int
			for step := 0; step < 8; step++ {
				next, err := e.StepBatchSlots([]int{0, 1}, []int{tok0, tok1})
				if err != nil {
					t.Fatalf("StepBatchSlots step %d: %v", step, err)
				}
				tok0, tok1 = next[0], next[1]
				seq0 = append(seq0, tok0)
				seq1 = append(seq1, tok1)
				if tok0 != tok1 {
					t.Fatalf("token mismatch at step %d: slot0=%d slot1=%d (seq0=%v seq1=%v)", step, tok0, tok1, seq0, seq1)
				}
			}
			t.Logf("Metal EOSKV1 KV%d (seqLen=%d sw=%d) wire=%d bytes export=%.3fms encode=%.3fms decode=%.3fms import=%.3fms tokens=%v",
				bits, len(prompt), snap.SlidingWindow, wire.Len(), exportMS, encodeMS, decodeMS, importMS, seq0)
		})
	}
}

func TestMetalSlotKVTransferPagedRoundTrip(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skipf("Metal unavailable: %v", err)
	}
	dir := metalKVTransferTestCheckpoint(t)
	// Prompt len 37 spans 3 PagedKV blocks (bs=16) and wraps SlidingWindow (4).
	prompt := make([]int, 37)
	for i := range prompt {
		prompt[i] = 10 + i
	}
	for _, bits := range []int{4, 16} {
		t.Run(fmt.Sprintf("PagedKV%d", bits), func(t *testing.T) {
			e, err := OpenMetalEngineWithOptions(dir, SM120Options{
				FullKVBits:    bits,
				MaxFullSlots:  256,
				MaxBatchSlots: 2,
			})
			if err != nil {
				t.Fatalf("OpenMetalEngineWithOptions(KV%d): %v", bits, err)
			}
			defer func() { _ = e.Close() }()
			if !e.PagedKVEnabled() {
				t.Fatalf("expected PagedKVEnabled=true for MaxBatchSlots=2")
			}
			firstTok, err := e.PrefillSlot(0, prompt, nil)
			if err != nil {
				t.Fatalf("PrefillSlot(0): %v", err)
			}
			snap, err := e.ExportSlotKV(0, firstTok)
			if err != nil {
				t.Fatalf("ExportSlotKV: %v", err)
			}
			var wire bytes.Buffer
			if err := EncodeSlotKV(&wire, snap); err != nil {
				t.Fatalf("EncodeSlotKV: %v", err)
			}
			dec, err := DecodeSlotKV(bytes.NewReader(wire.Bytes()))
			if err != nil {
				t.Fatalf("DecodeSlotKV: %v", err)
			}
			if err := e.ImportSlotKV(1, dec); err != nil {
				t.Fatalf("ImportSlotKV(1): %v", err)
			}
			tok0, tok1 := firstTok, dec.FirstToken
			for step := 0; step < 8; step++ {
				next, err := e.StepBatchSlots([]int{0, 1}, []int{tok0, tok1})
				if err != nil {
					t.Fatalf("StepBatchSlots step %d: %v", step, err)
				}
				if next[0] != next[1] {
					t.Fatalf("paged EOSKV1 mismatch at step %d: slot0=%d slot1=%d", step, next[0], next[1])
				}
				tok0, tok1 = next[0], next[1]
			}
			t.Logf("Metal Paged EOSKV1 KV%d (seqLen=%d, 3 blocks) PASS wire=%dB", bits, len(prompt), wire.Len())
		})
	}
}

func TestMetalRejectOversizeKVBeforeReleasingPages(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	for _, bits := range []int{4, 16} {
		t.Run(fmt.Sprintf("KV%d", bits), func(t *testing.T) {
			// A valid linear snapshot can still exceed the paged limit by one.
			src := openMetalPagedTestEngine(t, bits, 3, 1364, false)
			defer src.Close()
			src.SetSlotSeqLen(1, 1361)
			oversize, err := src.ExportSlotKV(1, 13)
			if err != nil {
				t.Fatal(err)
			}
			if err := oversize.Validate(); err != nil {
				t.Fatal(err)
			}
			dst := openMetalPagedTestEngine(t, bits, 3, 1364, true)
			defer dst.Close()
			prompt := make([]int, 35)
			for i := range prompt {
				prompt[i] = i + 1
			}
			first, err := dst.PrefillSlot(1, prompt, nil)
			if err != nil {
				t.Fatal(err)
			}
			before, err := dst.ExportSlotKV(1, first)
			if err != nil {
				t.Fatal(err)
			}
			table := slices.Clone(dst.radixKV.BlockTableFlat())
			if err := dst.ImportSlotKV(1, oversize); err == nil {
				t.Fatal("accepted 1361 tokens in 85 pages")
			}
			if dst.slotSeqLens[1] != len(prompt) || !slices.Equal(table, dst.radixKV.BlockTableFlat()) {
				t.Fatal("rejected import changed sequence length or page mapping")
			}
			after, err := dst.ExportSlotKV(1, first)
			if err != nil || !reflect.DeepEqual(before, after) {
				t.Fatalf("rejected import changed cached data: %v", err)
			}
		})
	}
}
