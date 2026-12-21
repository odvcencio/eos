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

func TestMetalGlimmerPrefixReuse(t *testing.T) {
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

			// 1) Partial prefix <= sliding window (sw=3): cold vs warm bit-identical.
			e.Reset()
			p1 := []int{10, 11, 12}
			if _, st, err := e.Generate(p1, GenerateOptions{MaxTokens: 1}); err != nil {
				t.Fatal(err)
			} else if st.PrefixCachedTokens != 0 {
				t.Fatalf("cold p1 cached=%d, want 0", st.PrefixCachedTokens)
			}
			p2 := []int{10, 11, 30}
			warm2, st2, err := e.Generate(p2, GenerateOptions{MaxTokens: 5})
			if err != nil {
				t.Fatal(err)
			}
			if st2.PrefixCachedTokens != 2 {
				t.Fatalf("warm p2 cached=%d, want 2", st2.PrefixCachedTokens)
			}
			e.Reset()
			cold2, stc2, err := e.Generate(p2, GenerateOptions{MaxTokens: 5})
			if err != nil {
				t.Fatal(err)
			}
			if stc2.PrefixCachedTokens != 0 || !slices.Equal(warm2, cold2) {
				t.Fatalf("<=sw partial mismatch: warm=%v cold=%v cached=%d/%d", warm2, cold2, st2.PrefixCachedTokens, stc2.PrefixCachedTokens)
			}

			// 2) Exact append-only continuation > sliding window (sw=3).
			pLong := []int{1, 2, 3, 4, 5, 6, 7, 8, 9}
			e.Reset()
			gLong, _, err := e.Generate(pLong, GenerateOptions{MaxTokens: 4})
			if err != nil {
				t.Fatal(err)
			}
			// lastKVTokens holds pLong + gLong[:3] (seqLen == 12).
			pAppend := append(append([]int(nil), pLong...), gLong[:3]...)
			pAppend = append(pAppend, gLong[3], 25)
			warmApp, stApp, err := e.Generate(pAppend, GenerateOptions{MaxTokens: 5})
			if err != nil {
				t.Fatal(err)
			}
			if stApp.PrefixCachedTokens != 12 {
				t.Fatalf(">sw exact append cached=%d, want 12", stApp.PrefixCachedTokens)
			}
			e.Reset()
			coldApp, _, err := e.Generate(pAppend, GenerateOptions{MaxTokens: 5})
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(warmApp, coldApp) {
				t.Fatalf(">sw append mismatch: warm=%v cold=%v", warmApp, coldApp)
			}

			// 3) Partial mismatch > sliding window (sw=3, ring=66) inside ringSlack stays bit-exact & reuses KV!
			pDiverge := append([]int(nil), pLong...)
			pDiverge[4] = 44
			warmDiv, stDiv, err := e.Generate(pDiverge, GenerateOptions{MaxTokens: 4})
			if err != nil {
				t.Fatal(err)
			}
			if stDiv.PrefixCachedTokens != 4 {
				t.Fatalf("inside-ring >sw partial prefix cached=%d, want 4", stDiv.PrefixCachedTokens)
			}
			e.Reset()
			coldDiv, _, err := e.Generate(pDiverge, GenerateOptions{MaxTokens: 4})
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(warmDiv, coldDiv) {
				t.Fatalf("inside-ring >sw diverge mismatch: warm=%v cold=%v", warmDiv, coldDiv)
			}

			// 4) Unsafe rollback past sliding ring (prevLen=80, ring=66, needStart=max(0,4-3)=1 -> 80-66=14 > 1) MUST NOT reuse.
			pVeryLong := make([]int, 80)
			for i := range pVeryLong {
				pVeryLong[i] = 1 + (i % 120)
			}
			e.Reset()
			if _, _, err := e.Generate(pVeryLong, GenerateOptions{MaxTokens: 1}); err != nil {
				t.Fatal(err)
			}
			pUnsafe := append([]int(nil), pVeryLong[:10]...)
			pUnsafe[4] = 99
			warmU, stU, err := e.Generate(pUnsafe, GenerateOptions{MaxTokens: 4})
			if err != nil {
				t.Fatal(err)
			}
			if stU.PrefixCachedTokens != 0 {
				t.Fatalf("unsafe past-ring partial prefix must not reuse KV: cached=%d", stU.PrefixCachedTokens)
			}
			e.Reset()
			coldU, _, err := e.Generate(pUnsafe, GenerateOptions{MaxTokens: 4})
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(warmU, coldU) {
				t.Fatalf("unsafe diverge mismatch: warm=%v cold=%v", warmU, coldU)
			}

			// 5) Reset clears prefix cache.
			e.Reset()
			if _, stR, err := e.Generate(pLong, GenerateOptions{MaxTokens: 2}); err != nil {
				t.Fatal(err)
			} else if stR.PrefixCachedTokens != 0 {
				t.Fatalf("after Reset cached=%d, want 0", stR.PrefixCachedTokens)
			}
		})
	}
}

func TestMetalGlimmer30BRealShapeBenchAndParity(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	// Real Muse Glimmer 1.5 30B single-layer shape:
	// H=4096, Q=4096 (32x128), KV=512 (4x128), I=16384, V_slice=65536 (scaled x4 for V=262144).
	const (
		H       = 4096
		nQ      = 32
		nKV     = 4
		headDim = 128
		I       = 16384
		VSlice  = 65536
		vScale  = 4.0
		nLayers = 52
	)
	e, err := newSyntheticMetalEngine(1, H, I, nQ, nKV, headDim, VSlice, 1337)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	t.Logf("Device=%s GPUUsedMiB=%.1f", e.info.DeviceName, e.stats.GPUUsedMiB)

	// 1) Parity: B=1 tuned vs scalar FP32 reference (decode step + greedy argmax).
	e.setUseTuned(false)
	_, _, bestRef, logitsRef, err := e.benchDecodeTimed(16, 42, 0)
	if err != nil {
		t.Fatal(err)
	}
	_, _, bestGreedyRef, _, err := e.benchDecodeTimed(16, 42, 1)
	if err != nil {
		t.Fatal(err)
	}
	e.setUseTuned(true)
	_, _, bestTuned, logitsTuned, err := e.benchDecodeTimed(16, 42, 0)
	if err != nil {
		t.Fatal(err)
	}
	_, _, bestGreedyTuned, _, err := e.benchDecodeTimed(16, 42, 1)
	if err != nil {
		t.Fatal(err)
	}
	_ = bestRef
	_ = bestTuned
	var maxLogitErr float32
	argRef, argTuned := 0, 0
	for i := range logitsRef {
		d := float32(math.Abs(float64(logitsRef[i] - logitsTuned[i])))
		if d > maxLogitErr {
			maxLogitErr = d
		}
		if logitsRef[i] > logitsRef[argRef] {
			argRef = i
		}
		if logitsTuned[i] > logitsTuned[argTuned] {
			argTuned = i
		}
	}
	t.Logf("PARITY B=1: maxLogitErr=%.5f argRef=%d argTuned=%d greedyRef=%d greedyTuned=%d",
		maxLogitErr, argRef, argTuned, bestGreedyRef, bestGreedyTuned)
	if bestGreedyRef != bestGreedyTuned || bestGreedyRef != argRef {
		t.Errorf("B=1 greedy argmax mismatch: ref=%d tuned=%d fullArg=%d", bestGreedyRef, bestGreedyTuned, argRef)
	}
	if maxLogitErr > 0.15 {
		t.Errorf("B=1 maxLogitErr=%.5f too large", maxLogitErr)
	}

	// 2) Parity: B=8, 16, 19, 37, 64 GEMM/QKVGate/GateUpSwiGLU MMA vs scalar b8 reference.
	names := []string{"Q", "K", "V", "Gate", "O", "GateUpSwiGLU", "MLPDown"}
	for _, B := range []int{8, 16, 19, 37, 64} {
		errs, err := e.checkBatchParity(B, int64(2000+B))
		if err != nil {
			t.Fatalf("parity B=%d: %v", B, err)
		}
		var worst float32
		for i, v := range errs {
			if v > worst {
				worst = v
			}
			if v > 0.25 {
				t.Errorf("PARITY B=%d %s maxAbsErr=%.5f > 0.25", B, names[i], v)
			}
		}
		t.Logf("PARITY B=%d: Q=%.4f K=%.4f V=%.4f Gate=%.4f O=%.4f GU=%.4f Down=%.4f (worst=%.4f)",
			B, errs[0], errs[1], errs[2], errs[3], errs[4], errs[5], errs[6], worst)
	}

	// 2b) Parity: B=16 verify greedy argmax vs sequential B=1.
	{
		toks16 := make([]int, 16)
		want16 := make([]int, 16)
		for i := range toks16 {
			toks16[i] = 10 + i
			_, _, bID, _, err := e.benchDecodeTimed(16+i, toks16[i], 1)
			if err != nil {
				t.Fatalf("B=1 seq step %d: %v", i, err)
			}
			want16[i] = bID
		}
		_, _, got16, err := e.benchVerifyTimed(16, toks16, true)
		if err != nil {
			t.Fatalf("B=16 verify: %v", err)
		}
		matches := 0
		for i := range want16 {
			if got16[i] == want16[i] {
				matches++
			}
		}
		t.Logf("PARITY B=16 vs B=1 greedy: %d/16 matches want=%v got=%v", matches, want16, got16)
		if matches != 16 {
			t.Errorf("B=16 vs B=1 greedy mismatch: %d/16", matches)
		}
	}

	// 3) Full-shape benchmarks (B=1 decode 4-warp vs 8-warp A/B, B=8/16 verify, B=64 prefill).
	e.setUseTuned(true)
	const warmup, iters = 5, 20
	for _, w := range []int{4, 8} {
		e.setGemvWarps(w)
		kb, err := e.benchKernels(1, warmup, iters)
		if err != nil {
			t.Fatalf("benchKernels B=1 warps=%d: %v", w, err)
		}
		layerSum := kb.qkvMs + kb.oMs + kb.mlpGateUpMs + kb.mlpDownMs + 2*kb.normMs
		proj52 := float64(nLayers)*layerSum + kb.lmHeadMs*vScale
		t.Logf("AB_GEMV warps=%d (%2d rows/TG): qkv=%.4f o=%.4f gu=%.4f down=%.4f norm=%.4f lmHead(65k)=%.4f | layer=%.4f proj52+lm(262k)=%.2f ms (%.1f tok/s)",
			w, w*2, kb.qkvMs, kb.oMs, kb.mlpGateUpMs, kb.mlpDownMs, kb.normMs, kb.lmHeadMs,
			layerSum, proj52, 1000.0/proj52)
	}
	e.setGemvWarps(8)
	for _, B := range []int{1, 8, 16, 64} {
		kb, err := e.benchKernels(B, warmup, iters)
		if err != nil {
			t.Fatalf("benchKernels B=%d: %v", B, err)
		}
		layerSum := kb.qkvMs + kb.oMs + kb.mlpGateUpMs + kb.mlpDownMs + 2*kb.normMs
		proj52 := float64(nLayers)*layerSum + kb.lmHeadMs*vScale
		t.Logf("KERNELS B=%2d (ms): qkv=%.4f o=%.4f gu=%.4f down=%.4f f16=%.4f norm=%.4f lmHead(65k)=%.4f | layer=%.4f proj52+lm(262k)=%.2f ms (%.1f tok/s)",
			B, kb.qkvMs, kb.oMs, kb.mlpGateUpMs, kb.mlpDownMs, kb.f16Ms, kb.normMs, kb.lmHeadMs,
			layerSum, proj52, float64(B)*1000.0/proj52)
	}

	// End-to-end 1-layer timed command buffer (includes barriers + attention + embed + norm + lmHead).
	var b1GpuNoLM, b1WallNoLM, b1GpuLM, b1WallLM float64
	for i := 0; i < warmup+iters; i++ {
		g, w, _, _, err := e.benchDecodeTimed(128, 7, 2)
		if err != nil {
			t.Fatal(err)
		}
		if i >= warmup {
			b1GpuNoLM += g
			b1WallNoLM += w
		}
		g2, w2, _, _, err := e.benchDecodeTimed(128, 7, 1)
		if err != nil {
			t.Fatal(err)
		}
		if i >= warmup {
			b1GpuLM += g2
			b1WallLM += w2
		}
	}
	b1GpuNoLM /= iters
	b1WallNoLM /= iters
	b1GpuLM /= iters
	b1WallLM /= iters
	b1LMOnly := b1GpuLM - b1GpuNoLM
	b1Proj52 := float64(nLayers)*b1GpuNoLM + b1LMOnly*vScale
	t.Logf("E2E B=1 1L: noLM gpu=%.4f wall=%.4f | withLM65k gpu=%.4f wall=%.4f | lm65k=%.4f | proj52+lm262k=%.2f ms (%.1f tok/s)",
		b1GpuNoLM, b1WallNoLM, b1GpuLM, b1WallLM, b1LMOnly, b1Proj52, 1000.0/b1Proj52)

	for _, B := range []int{8, 16, 64} {
		toks := make([]int, B)
		for i := range toks {
			toks[i] = i + 1
		}
		var gpuNoLM, wallNoLM float64
		for i := 0; i < warmup+iters; i++ {
			g, w, _, err := e.benchVerifyTimed(128, toks, false)
			if err != nil {
				t.Fatal(err)
			}
			if i >= warmup {
				gpuNoLM += g
				wallNoLM += w
			}
		}
		gpuNoLM /= iters
		wallNoLM /= iters
		proj52 := float64(nLayers) * gpuNoLM
		t.Logf("E2E B=%2d 1L (noLM): gpu=%.4f wall=%.4f | proj52=%.2f ms (%.1f tok/s)",
			B, gpuNoLM, wallNoLM, proj52, float64(B)*1000.0/proj52)
	}
}

func TestMetalGlimmerMultiSlotBatchParity(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	dir := metalTestCheckpoint(t)
	prompts := [][]int{
		{1, 2, 3, 4, 5},
		{10, 11, 12, 13, 14, 15, 16, 17, 18},
		{20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32},
		{40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57},
	}
	genLens := []int{4, 7, 5, 6}
	for _, bits := range []int{4, 16} {
		t.Run(fmt.Sprintf("KV%d", bits), func(t *testing.T) {
			e, err := OpenMetalEngineWithOptions(dir, SM120Options{
				FullKVBits:    bits,
				MaxFullSlots:  128,
				MaxBatchSlots: 4,
			})
			if err != nil {
				t.Fatal(err)
			}
			defer e.Close()
			if e.MaxBatchSlots() != 4 || e.SlotContextCap() != 32 {
				t.Fatalf("got maxBatch=%d slotCap=%d, want 4/32", e.MaxBatchSlots(), e.SlotContextCap())
			}

			want := make([][]int, 4)
			for i, p := range prompts {
				e.Reset()
				toks, _, err := e.Generate(p, GenerateOptions{MaxTokens: genLens[i]})
				if err != nil {
					t.Fatalf("serial Generate[%d]: %v", i, err)
				}
				want[i] = toks
			}

			got := make([][]int, 4)
			lastTok := make([]int, 4)
			active := []int{0, 1, 2, 3}
			for _, s := range active {
				ft, err := e.PrefillSlot(s, prompts[s], nil)
				if err != nil {
					t.Fatalf("PrefillSlot(%d): %v", s, err)
				}
				got[s] = append(got[s], ft)
				lastTok[s] = ft
			}
			for len(active) > 0 {
				var stepSlots, stepToks []int
				for _, s := range active {
					if len(got[s]) < genLens[s] {
						stepSlots = append(stepSlots, s)
						stepToks = append(stepToks, lastTok[s])
					}
				}
				if len(stepSlots) == 0 {
					break
				}
				preds, err := e.StepBatchSlots(stepSlots, stepToks)
				if err != nil {
					t.Fatalf("StepBatchSlots(%v): %v", stepSlots, err)
				}
				var nextActive []int
				for i, s := range stepSlots {
					got[s] = append(got[s], preds[i])
					lastTok[s] = preds[i]
					if len(got[s]) < genLens[s] {
						nextActive = append(nextActive, s)
					}
				}
				active = nextActive
			}
			for s := range 4 {
				if !slices.Equal(got[s], want[s]) {
					t.Fatalf("KV%d slot %d mismatch: got=%v want=%v", bits, s, got[s], want[s])
				}
			}

			// Warm PrefillSlotReuse on slot 2 with shared prefix (reuse=8).
			pReuse := append([]int(nil), prompts[2]...)
			pReuse[10] = 66
			e.Reset()
			wantReuse, _, err := e.Generate(pReuse, GenerateOptions{MaxTokens: 4})
			if err != nil {
				t.Fatalf("serial Generate reuse: %v", err)
			}
			if _, err := e.PrefillSlot(2, prompts[2], nil); err != nil {
				t.Fatalf("warm PrefillSlot(2): %v", err)
			}
			ftReuse, err := e.PrefillSlotReuse(2, pReuse, 8, nil)
			if err != nil {
				t.Fatalf("PrefillSlotReuse(2): %v", err)
			}
			gotReuse := []int{ftReuse}
			cur := ftReuse
			for len(gotReuse) < 4 {
				preds, err := e.StepBatchSlots([]int{2}, []int{cur})
				if err != nil {
					t.Fatalf("StepBatchSlots reuse: %v", err)
				}
				cur = preds[0]
				gotReuse = append(gotReuse, cur)
			}
			if !slices.Equal(gotReuse, wantReuse) {
				t.Fatalf("KV%d reuse slot 2 mismatch: got=%v want=%v", bits, gotReuse, wantReuse)
			}
		})
	}
}
