//go:build linux && (amd64 || arm64)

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
	"time"
)

func TestPrefixCopySegments(t *testing.T) {
	// Non-sliding always copies [0, prefixLen).
	st, ln, n := prefixCopySegments(false, 128, 42, 42)
	if n != 1 || st[0] != 0 || ln[0] != 42 {
		t.Fatalf("full: got n=%d st=%v ln=%v", n, st, ln)
	}
	// Sliding unwrapped.
	st, ln, n = prefixCopySegments(true, 6, 4, 4)
	if n != 1 || st[0] != 0 || ln[0] != 4 {
		t.Fatalf("slide unwrapped: got n=%d st=%v ln=%v", n, st, ln)
	}
	// Sliding wrapped exact: srcSeqLen=8, prefixLen=8, cap=6 -> keep [2..7] => [2,6) (4 rows) and [0,2) (2 rows).
	st, ln, n = prefixCopySegments(true, 6, 8, 8)
	if n != 2 || st[0] != 2 || ln[0] != 4 || st[1] != 0 || ln[1] != 2 {
		t.Fatalf("slide wrapped exact: got n=%d st=%v ln=%v", n, st, ln)
	}
	// Sliding wrapped with rollback 1: srcSeqLen=9, prefixLen=8, cap=6 -> keep [3..7] => [3,6) (3 rows) and [0,2) (2 rows).
	st, ln, n = prefixCopySegments(true, 6, 8, 9)
	if n != 2 || st[0] != 3 || ln[0] != 3 || st[1] != 0 || ln[1] != 2 {
		t.Fatalf("slide wrapped rollback 1: got n=%d st=%v ln=%v", n, st, ln)
	}
}

func cudaMixedTestCheckpoint(t *testing.T) string {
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

func TestSM120MixedBatchSlotsAndCopyPrefixParity(t *testing.T) {
	if _, err := os.Stat("/usr/lib/x86_64-linux-gnu/libcuda.so.1"); err != nil {
		if _, err2 := os.Stat("/usr/local/cuda/lib64/libcuda.so.1"); err2 != nil {
			t.Skipf("CUDA driver library unavailable")
		}
	}
	dir := cudaMixedTestCheckpoint(t)
	prompts := [][]int{
		{1, 2, 3, 4, 5, 6},
		{10, 11, 12, 13, 14, 15, 16, 17},
		{20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31},
	}

	for _, bits := range []int{4, 16} {
		t.Run(fmt.Sprintf("KV%d", bits), func(t *testing.T) {
			e, err := OpenSM120EngineWithOptions(dir, SM120Options{
				VRAMCapGiB:    4,
				SlotPrefill:   true,
				FullKVBits:    bits,
				MaxFullSlots:  256,
				PrefillBatch:  64,
				MaxBatchSlots: 4,
			})
			if err != nil {
				t.Skipf("OpenSM120EngineWithOptions: %v", err)
			}
			defer e.Close()

			if got := e.MaxMixedBatchTokens(); got < 16 {
				t.Fatalf("MaxMixedBatchTokens=%d, want >= 16", got)
			}

			// Ground truth via serial PrefillSlot + StepBatchSlots.
			wantFirst := make([]int, len(prompts))
			wantNext := make([]int, len(prompts))
			for s, p := range prompts {
				tok, err := e.PrefillSlot(s, p, nil)
				if err != nil {
					t.Fatalf("PrefillSlot(%d): %v", s, err)
				}
				wantFirst[s] = tok
				nx, err := e.StepBatchSlots([]int{s}, []int{tok})
				if err != nil {
					t.Fatalf("StepBatchSlots(%d): %v", s, err)
				}
				wantNext[s] = nx[0]
			}

			// 1. Mixed prefill + decode in one pass (slot 0 decoding, slot 1 prefilling in 2 chunks).
			// Re-prefill slot 0 so it sits at len(prompts[0]) ready to decode.
			e.ResetSlot(0)
			e.ResetSlot(1)
			e.ResetSlot(2)
			ft0, err := e.PrefillSlot(0, prompts[0], nil)
			if err != nil {
				t.Fatalf("re-PrefillSlot(0): %v", err)
			}
			if ft0 != wantFirst[0] {
				t.Fatalf("ft0=%d want=%d", ft0, wantFirst[0])
			}

			// Step A: slot 0 decodes 1 token (logitRow=0) + slot 1 prefills first 4 tokens (no logit).
			sA := []int{0, 1, 1, 1, 1}
			pA := []int{len(prompts[0]), 0, 1, 2, 3}
			tA := append([]int{ft0}, prompts[1][:4]...)
			predsA, err := e.StepMixedBatchSlots(sA, pA, tA, []int{0})
			if err != nil {
				t.Fatalf("StepMixedBatchSlots A: %v", err)
			}
			if len(predsA) != 1 || predsA[0] != wantNext[0] {
				t.Fatalf("KV%d mixed A got=%v want=[%d]", bits, predsA, wantNext[0])
			}
			e.SetSlotSeqLen(0, len(prompts[0])+1)
			e.SetSlotSeqLen(1, 4)

			// Step B: slot 1 finishes remaining 4 tokens with logitRow at last token (wrapped sliding!).
			sB := []int{1, 1, 1, 1}
			pB := []int{4, 5, 6, 7}
			tB := prompts[1][4:]
			predsB, err := e.StepMixedBatchSlots(sB, pB, tB, []int{3})
			if err != nil {
				t.Fatalf("StepMixedBatchSlots B: %v", err)
			}
			if len(predsB) != 1 || predsB[0] != wantFirst[1] {
				t.Fatalf("KV%d mixed B got=%v want=[%d]", bits, predsB, wantFirst[1])
			}
			e.SetSlotSeqLen(1, len(prompts[1]))

			// Step C: empty logitRows returns nil, nil and advances KV.
			sC := []int{2, 2, 2, 2}
			pC := []int{0, 1, 2, 3}
			tC := prompts[2][:4]
			predsC, err := e.StepMixedBatchSlots(sC, pC, tC, nil)
			if err != nil || len(predsC) != 0 {
				t.Fatalf("KV%d empty logitRows: preds=%v err=%v", bits, predsC, err)
			}
			e.SetSlotSeqLen(2, 4)

			// 2. B >= 16 path (uses prefill buffers + TC GEMM path if promoted).
			// Test with a long prompt chunk of 20 tokens on slot 3 (pos 0..19 -> unwrapped for slot 3? wait slideWin=4, use 4 slots x 4 tokens? Wait slotCapSlide >= 64 because tiledSlidingRows = max(sw, min(sw+prefillMaxB-1, slotCapFull))!).
			e.ResetSlot(3)
			longToks := make([]int, 20)
			longSlots := make([]int, 20)
			longPos := make([]int, 20)
			for i := 0; i < 20; i++ {
				longSlots[i] = 3
				longPos[i] = i
				longToks[i] = (i*3 + 5) % 100
			}
			wantLong, err := e.PrefillSlot(2, longToks, nil)
			if err != nil {
				t.Fatalf("PrefillSlot(long): %v", err)
			}
			e.ResetSlot(3)
			predsLong, err := e.StepMixedBatchSlots(longSlots, longPos, longToks, []int{19})
			if err != nil {
				t.Fatalf("StepMixedBatchSlots(B=20): %v", err)
			}
			if len(predsLong) != 1 || predsLong[0] != wantLong {
				t.Fatalf("KV%d B=20 got=%v want=[%d]", bits, predsLong, wantLong)
			}

			// 3. CopySlotPrefix parity (unwrapped prefix + wrapped long prefix).
			// Unwrapped: copy [0..6) from slot 0 (seqLen=len(prompts[0])+1) to slot 3.
			e.ResetSlot(3)
			tCopy := time.Now()
			if err := e.CopySlotPrefix(3, 0, len(prompts[0])); err != nil {
				t.Fatalf("CopySlotPrefix unwrapped: %v", err)
			}
			copyUnwrapUs := float64(time.Since(tCopy).Nanoseconds()) / 1000.0
			got3, err := e.StepBatchSlots([]int{3}, []int{ft0})
			if err != nil {
				t.Fatalf("StepBatchSlots(3 after copy): %v", err)
			}
			if got3[0] != wantNext[0] {
				t.Fatalf("KV%d CopySlotPrefix unwrapped mismatch: got=%d want=%d", bits, got3[0], wantNext[0])
			}

			// Wrapped: copy [0..len(prompts[2])) from slot 2 after prefilling prompts[2] (> slidingWindow=4).
			e.ResetSlot(2)
			want2, err := e.PrefillSlot(2, prompts[2], nil)
			if err != nil {
				t.Fatalf("PrefillSlot(2): %v", err)
			}
			e.ResetSlot(3)
			tCopyW := time.Now()
			if err := e.CopySlotPrefix(3, 2, len(prompts[2])); err != nil {
				t.Fatalf("CopySlotPrefix wrapped: %v", err)
			}
			copyWrapUs := float64(time.Since(tCopyW).Nanoseconds()) / 1000.0
			want2Next, err := e.StepBatchSlots([]int{2}, []int{want2})
			if err != nil {
				t.Fatalf("StepBatchSlots(2): %v", err)
			}
			got3Next, err := e.StepBatchSlots([]int{3}, []int{want2})
			if err != nil {
				t.Fatalf("StepBatchSlots(3 wrapped): %v", err)
			}
			if !slices.Equal(got3Next, want2Next) {
				t.Fatalf("KV%d CopySlotPrefix wrapped mismatch: got=%v want=%v", bits, got3Next, want2Next)
			}
			t.Logf("CUDA_MIXED_PARITY KV%d OK | copyUnwrap=%.1fus copyWrap=%.1fus slideCap=%d win=%d",
				bits, copyUnwrapUs, copyWrapUs, e.SlotSlidingCap(), e.SlotSlidingWindow())
		})
	}
}

func TestSM120MixedBatch30BBench(t *testing.T) {
	const modelDir = "/home/draco/work/eos/datasets/muse-glimmer-1.5-30b-nvfp4"
	if _, err := os.Stat(filepath.Join(modelDir, "config.json")); err != nil {
		t.Skipf("30B model unavailable: %v", err)
	}
	e, err := OpenSM120EngineWithOptions(modelDir, SM120Options{
		VRAMCapGiB:    12.0,
		SlotPrefill:   true,
		FullKVBits:    4,
		MaxFullSlots:  4096,
		PrefillBatch:  64,
		MaxBatchSlots: 4,
	})
	if err != nil {
		t.Skipf("OpenSM120EngineWithOptions(30B): %v", err)
	}
	defer e.Close()

	// Build 4 concurrent 16-tok prompts (64 total rows in 1 mixed batch call).
	const nSlots = 4
	const pLen = 16
	prompts := make([][]int, nSlots)
	for s := 0; s < nSlots; s++ {
		p := make([]int, pLen)
		for i := 0; i < pLen; i++ {
			p[i] = 100 + s*37 + i*3
		}
		prompts[s] = p
	}

	// Warmup serial + mixed.
	for s := 0; s < nSlots; s++ {
		e.ResetSlot(s)
		_, _ = e.PrefillSlot(s, prompts[s], nil)
	}
	serToks := make([]int, nSlots)
	tSer := time.Now()
	for s := 0; s < nSlots; s++ {
		e.ResetSlot(s)
		tok, err := e.PrefillSlot(s, prompts[s], nil)
		if err != nil {
			t.Fatalf("serial PrefillSlot(%d): %v", s, err)
		}
		serToks[s] = tok
	}
	serMs := float64(time.Since(tSer).Microseconds()) / 1000.0

	// Mixed 4x16 = 64 rows in ONE call with sparse logitRows at end of each prompt.
	slots := make([]int, nSlots*pLen)
	pos := make([]int, nSlots*pLen)
	toks := make([]int, nSlots*pLen)
	logitRows := make([]int, nSlots)
	for s := 0; s < nSlots; s++ {
		e.ResetSlot(s)
		for i := 0; i < pLen; i++ {
			idx := s*pLen + i
			slots[idx] = s
			pos[idx] = i
			toks[idx] = prompts[s][i]
		}
		logitRows[s] = (s+1)*pLen - 1
	}
	tMix := time.Now()
	mixToks, err := e.StepMixedBatchSlots(slots, pos, toks, logitRows)
	if err != nil {
		t.Fatalf("StepMixedBatchSlots(4x16): %v", err)
	}
	mixMs := float64(time.Since(tMix).Microseconds()) / 1000.0
	for s := 0; s < nSlots; s++ {
		e.SetSlotSeqLen(s, pLen)
	}

	// CopySlotPrefix timing on 30B (64-tok prefix from slot 0 -> slot 1).
	e.ResetSlot(0)
	long64 := make([]int, 64)
	for i := range long64 {
		long64[i] = 200 + i
	}
	if _, err := e.PrefillSlot(0, long64, nil); err != nil {
		t.Fatalf("PrefillSlot(64): %v", err)
	}
	e.ResetSlot(1)
	tBlit := time.Now()
	if err := e.CopySlotPrefix(1, 0, 64); err != nil {
		t.Fatalf("CopySlotPrefix(64): %v", err)
	}
	blitUs := float64(time.Since(tBlit).Nanoseconds()) / 1000.0

	matches := 0
	for s := 0; s < nSlots; s++ {
		if mixToks[s] == serToks[s] {
			matches++
		}
	}
	t.Logf("CUDA_30B_MIXED_BENCH 4x16=64 | serial=%.2f ms | mixed=%.2f ms (%.2fx) | tokenMatch=%d/%d | copyPrefix64=%.1f us",
		serMs, mixMs, serMs/mixMs, matches, nSlots, blitUs)
}
