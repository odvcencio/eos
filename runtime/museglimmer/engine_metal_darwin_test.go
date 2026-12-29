//go:build darwin && cgo

package museglimmer

import (
	"bytes"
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
	"unsafe"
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
			if st.MaxFullSlots != 96 || st.PrefillBatch != 128 || st.FullKVBits != bits {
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
			e, err := OpenMetalEngineWithOptions(dir, SM120Options{FullKVBits: bits, MaxFullSlots: 192})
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

			// 4) Unsafe rollback past sliding ring (prevLen=160, ring=130, needStart=max(0,4-3)=1 -> 160-130=30 > 1) MUST NOT reuse.
			pVeryLong := make([]int, 160)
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
	// H=6656, Q=4096 (32x128), KV=256 (2x128), I=19968, V_slice=50512 (scaled x4 for V=202048).
	const (
		H       = 6656
		nQ      = 32
		nKV     = 2
		headDim = 128
		I       = 19968
		VSlice  = 50512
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

	// 2) Parity: B=2, 3, 4, 6, 7, 8, 16, 19, 37, 64, 128 GEMM/QKVGate/GateUpSwiGLU vs scalar b8 reference.
	names := []string{"Q", "K", "V", "Gate", "O", "GateUpSwiGLU", "MLPDown"}
	for _, B := range []int{2, 3, 4, 6, 7, 8, 16, 19, 37, 64, 128} {
		errs, err := e.checkBatchParity(B, int64(2000+B))
		if err != nil {
			t.Fatalf("parity B=%d: %v", B, err)
		}
		var worst float32
		for i, v := range errs {
			if v > worst {
				worst = v
			}
			limit := float32(0.25)
			if B <= 8 {
				limit = 0.15
			}
			if v > limit {
				t.Errorf("PARITY B=%d %s maxAbsErr=%.5f > %.2f", B, names[i], v, limit)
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
		t.Logf("AB_GEMV warps=%d (%2d rows/TG): qkv=%.4f o=%.4f gu=%.4f down=%.4f norm=%.4f lmHead(50.5k)=%.4f | layer=%.4f proj52+lm(202k)=%.2f ms (%.1f tok/s)",
			w, w*2, kb.qkvMs, kb.oMs, kb.mlpGateUpMs, kb.mlpDownMs, kb.normMs, kb.lmHeadMs,
			layerSum, proj52, 1000.0/proj52)
	}
	e.setGemvWarps(8)
	for _, B := range []int{1, 8, 16, 64, 128} {
		kb, err := e.benchKernels(B, warmup, iters)
		if err != nil {
			t.Fatalf("benchKernels B=%d: %v", B, err)
		}
		layerSum := kb.qkvMs + kb.oMs + kb.mlpGateUpMs + kb.mlpDownMs + 2*kb.normMs
		proj52 := float64(nLayers)*layerSum + kb.lmHeadMs*vScale
		t.Logf("KERNELS B=%3d (ms): qkv=%.4f o=%.4f gu=%.4f down=%.4f f16=%.4f norm=%.4f lmHead(50.5k)=%.4f | layer=%.4f proj52+lm(202k)=%.2f ms (%.1f tok/s)",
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
	t.Logf("E2E B=1 1L: noLM gpu=%.4f wall=%.4f | withLM50.5k gpu=%.4f wall=%.4f | lm50.5k=%.4f | proj52+lm202k=%.2f ms (%.1f tok/s)",
		b1GpuNoLM, b1WallNoLM, b1GpuLM, b1WallLM, b1LMOnly, b1Proj52, 1000.0/b1Proj52)

	for _, B := range []int{8, 16, 64, 128} {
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

func TestMetalGlimmerPrefillModeABAndParity(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	const (
		H       = 6656
		nQ      = 32
		nKV     = 2
		headDim = 128
		I       = 19968
		VSlice  = 50512
		nLayers = 52
	)
	e, err := newSyntheticMetalEngine(1, H, I, nQ, nKV, headDim, VSlice, 2025)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	e.setUseTuned(true)
	names := []string{"Q", "K", "V", "Gate", "O", "GateUpSwiGLU", "MLPDown"}
	modes := []struct {
		id   int
		name string
	}{
		{1, "legacy_64x32"},
		{3, "k64_u4_64x32"},
		{2, "new_64x64_k64"},
	}
	for _, m := range modes {
		e.setPrefillMode(m.id)
		for _, B := range []int{37, 64, 128} {
			errs, err := e.checkBatchParity(B, int64(5000+m.id*100+B))
			if err != nil {
				t.Fatalf("mode=%s B=%d: %v", m.name, B, err)
			}
			var worst float32
			for i, v := range errs {
				if v > worst {
					worst = v
				}
				if v > 0.25 {
					t.Errorf("PARITY mode=%s B=%d %s maxAbsErr=%.5f > 0.25", m.name, B, names[i], v)
				}
			}
			t.Logf("PARITY mode=%-13s B=%3d: Q=%.4f K=%.4f V=%.4f Gate=%.4f O=%.4f GU=%.4f Down=%.4f (worst=%.4f)",
				m.name, B, errs[0], errs[1], errs[2], errs[3], errs[4], errs[5], errs[6], worst)
		}
	}
	const warmup, iters = 5, 20
	for _, B := range []int{64, 128} {
		for _, m := range modes {
			e.setPrefillMode(m.id)
			kb, err := e.benchKernels(B, warmup, iters)
			if err != nil {
				t.Fatalf("benchKernels mode=%s B=%d: %v", m.name, B, err)
			}
			layerSum := kb.qkvMs + kb.oMs + kb.mlpGateUpMs + kb.mlpDownMs + 2*kb.normMs
			proj52 := float64(nLayers) * layerSum
			t.Logf("PREFILL_AB B=%3d mode=%-13s: qkv=%.4f o=%.4f gu=%.4f down=%.4f | layer=%.4f proj52=%.2f ms (%.1f tok/s)",
				B, m.name, kb.qkvMs, kb.oMs, kb.mlpGateUpMs, kb.mlpDownMs, layerSum, proj52, float64(B)*1000.0/proj52)
		}
	}
	e.setPrefillMode(0)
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

func TestMetalGlimmerFA2PrefillParity(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	// Real GQA geometry: nQ=32, nKV=4 (G=8), headDim=128.
	const (
		H       = 256
		I       = 256
		nQ      = 32
		nKV     = 4
		headDim = 128
		vocab   = 128
		sw      = 64
	)
	for _, tc := range []struct {
		name      string
		kvBits    int
		isSliding int
		maxSlots  int
		slotIdx   int
		basePos   int
		B         int
	}{
		{"FP16_Full_B8_P0", 16, 0, 2, -1, 0, 8},
		{"FP16_Full_B16_P27", 16, 0, 2, -1, 27, 16},
		{"FP16_Full_B64_P45", 16, 0, 2, -1, 45, 64},
		{"FP16_Slide_B9_P80", 16, 1, 2, -1, 80, 9},
		{"FP16_Slide_B64_P96", 16, 1, 2, -1, 96, 64},
		{"FP16_Slide_Slot1_B37_P70", 16, 1, 4, 1, 70, 37},
		{"Q4_Full_B8_P0", 4, 0, 2, -1, 0, 8},
		{"Q4_Full_B19_P33", 4, 0, 2, -1, 33, 19},
		{"Q4_Full_B64_P64", 4, 0, 2, -1, 64, 64},
		{"Q4_Full_Slot1_B37_P40", 4, 0, 4, 1, 40, 37},
	} {
		t.Run(tc.name, func(t *testing.T) {
			maxFull := 256 * tc.maxSlots
			e, err := newSyntheticMetalEngineOpts(1, H, I, nQ, nKV, headDim, vocab, sw, maxFull, tc.kvBits, tc.maxSlots, 4242)
			if err != nil {
				t.Fatal(err)
			}
			defer e.Close()
			maxErr, err := e.checkFA2Parity(tc.basePos, tc.B, tc.isSliding, tc.slotIdx, 777+int64(tc.B+tc.basePos))
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("%s: max_abs=%.6f", tc.name, maxErr)
			if maxErr >= 1e-2 {
				t.Fatalf("%s: FA2 max_abs=%.6f >= 1e-2", tc.name, maxErr)
			}
		})
	}
}

func TestMetalGlimmerLMHeadArgmaxB8Parity(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	e, err := newSyntheticMetalEngine(1, 4096, 16384, 32, 4, 128, 65536, 9001)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	for _, mode := range []int{0, 1, 2} {
		modeName := []string{"auto", "gemv", "mma"}[mode]
		e.setB8Mode(mode)
		for _, B := range []int{1, 2, 3, 4, 5, 6, 7, 8} {
			matches, err := e.checkLMHeadArgmaxB8Parity(B, 100+int64(mode*10+B))
			if err != nil {
				t.Fatalf("mode=%s B=%d: %v", modeName, B, err)
			}
			t.Logf("LMHEAD_ARGMAX_B8 mode=%s B=%d: %d/%d exact matches", modeName, B, matches, B)
			if matches != B {
				t.Fatalf("LMHEAD_ARGMAX_B8 mode=%s B=%d mismatch: %d/%d", modeName, B, matches, B)
			}
		}
	}
	e.setB8Mode(0)
}

func TestMetalGlimmerB64WeightReuseParity(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	e, err := newSyntheticMetalEngine(1, 4096, 16384, 32, 4, 128, 65536, 5150)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	names := []string{"Q", "K", "V", "Gate", "O", "GateUpSwiGLU", "MLPDown"}
	for _, B := range []int{8, 16, 32, 33, 37, 48, 56, 64} {
		errs, err := e.checkBatchParity(B, int64(3000+B))
		if err != nil {
			t.Fatalf("B=%d: %v", B, err)
		}
		var worst float32
		for i, v := range errs {
			if v > worst {
				worst = v
			}
			if v > 0.25 {
				t.Errorf("B=%d %s maxAbsErr=%.5f > 0.25", B, names[i], v)
			}
		}
		t.Logf("B64_REUSE_PARITY B=%2d: Q=%.4f K=%.4f V=%.4f Gate=%.4f O=%.4f GU=%.4f Down=%.4f (worst=%.4f)",
			B, errs[0], errs[1], errs[2], errs[3], errs[4], errs[5], errs[6], worst)
	}
}

func TestMetalGlimmerStepSpecBatchSlotsParity(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	dir := metalTestCheckpoint(t)
	prompts := [][]int{
		{1, 2, 3, 4, 5},
		{10, 11, 12, 13, 14, 15, 16},
		{20, 21, 22, 23, 24, 25, 26, 27, 28},
	}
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

			// Ground truth via serial Generate for each prompt.
			want := make([][]int, 3)
			for s, p := range prompts {
				e.Reset()
				toks, _, err := e.Generate(p, GenerateOptions{MaxTokens: 9})
				if err != nil {
					t.Fatalf("serial Generate[%d]: %v", s, err)
				}
				want[s] = toks
			}

			// Prefill all 3 slots, then verify speculative drafts across slots in ONE call:
			// Test both B=6 (b8_mma + fused lm_head argmax) and B=16 (b64_mma + dBLMOut argmax).
			ft := make([]int, 3)
			for s, p := range prompts {
				tok, err := e.PrefillSlot(s, p, nil)
				if err != nil {
					t.Fatalf("PrefillSlot(%d): %v", s, err)
				}
				ft[s] = tok
			}

			// B=4: exercises b4_gemv_h + lmhead_argmax_b8_gemv_h.
			slots4 := []int{0, 0, 1, 1}
			pos4 := []int{len(prompts[0]), len(prompts[0]) + 1, len(prompts[1]), len(prompts[1]) + 1}
			toks4 := []int{ft[0], want[0][1], ft[1], want[1][1]}
			preds4, err := e.StepSpecBatchSlots(slots4, pos4, toks4)
			if err != nil {
				t.Fatalf("StepSpecBatchSlots(4): %v", err)
			}
			for s := 0; s < 2; s++ {
				if preds4[s*2] != want[s][1] || preds4[s*2+1] != want[s][2] {
					t.Fatalf("KV%d B=4 slot %d got=[%d %d] want=[%d %d]", bits, s, preds4[s*2], preds4[s*2+1], want[s][1], want[s][2])
				}
			}
			// Re-prefill slot 0 and 1 cleanly before B=6/8/16 checks.
			for s := 0; s < 2; s++ {
				if _, err := e.PrefillSlot(s, prompts[s], nil); err != nil {
					t.Fatalf("re-PrefillSlot(%d): %v", s, err)
				}
			}

			// B=6: exercises b8_gemv_h (4-row/sg) + lmhead_argmax_b8_gemv_h.
			slots6 := []int{0, 0, 1, 1, 2, 2}
			pos6 := []int{len(prompts[0]), len(prompts[0]) + 1, len(prompts[1]), len(prompts[1]) + 1, len(prompts[2]), len(prompts[2]) + 1}
			toks6 := []int{ft[0], want[0][1], ft[1], want[1][1], ft[2], want[2][1]}
			preds6, err := e.StepSpecBatchSlots(slots6, pos6, toks6)
			if err != nil {
				t.Fatalf("StepSpecBatchSlots(6): %v", err)
			}
			for s := 0; s < 3; s++ {
				if preds6[s*2] != want[s][1] || preds6[s*2+1] != want[s][2] {
					t.Fatalf("KV%d B=6 slot %d got=[%d %d] want=[%d %d]", bits, s, preds6[s*2], preds6[s*2+1], want[s][1], want[s][2])
				}
				e.SetSlotSeqLen(s, len(prompts[s])+2)
			}

			// B=8: verify both auto (b8_mma) and forced gemv (b8_gemv_h).
			for _, m := range []int{0, 1} {
				e.setB8Mode(m)
				slots8 := []int{0, 0, 0, 1, 1, 1, 2, 2}
				pos8 := []int{len(prompts[0]) + 2, len(prompts[0]) + 3, len(prompts[0]) + 4,
					len(prompts[1]) + 2, len(prompts[1]) + 3, len(prompts[1]) + 4,
					len(prompts[2]) + 2, len(prompts[2]) + 3}
				toks8 := []int{want[0][2], want[0][3], want[0][4],
					want[1][2], want[1][3], want[1][4],
					want[2][2], want[2][3]}
				want8 := []int{want[0][3], want[0][4], want[0][5],
					want[1][3], want[1][4], want[1][5],
					want[2][3], want[2][4]}
				preds8, err := e.StepSpecBatchSlots(slots8, pos8, toks8)
				if err != nil {
					t.Fatalf("StepSpecBatchSlots(8, mode=%d): %v", m, err)
				}
				if !slices.Equal(preds8, want8) {
					t.Fatalf("KV%d B=8 mode=%d mismatch: got=%v want=%v", bits, m, preds8, want8)
				}
			}
			e.setB8Mode(0)

			// B=16: slot 0 gets 6 tokens, slot 1 gets 5 tokens, slot 2 gets 5 tokens (total 16 -> exercises b64_mma!).
			var slots16, pos16, toks16, want16 []int
			counts := []int{6, 5, 5}
			for s := 0; s < 3; s++ {
				base := len(prompts[s]) + 2
				for k := 0; k < counts[s]; k++ {
					slots16 = append(slots16, s)
					pos16 = append(pos16, base+k)
					toks16 = append(toks16, want[s][2+k])
					want16 = append(want16, want[s][3+k])
				}
			}
			preds16, err := e.StepSpecBatchSlots(slots16, pos16, toks16)
			if err != nil {
				t.Fatalf("StepSpecBatchSlots(16): %v", err)
			}
			if !slices.Equal(preds16, want16) {
				t.Fatalf("KV%d B=16 mismatch: got=%v want=%v", bits, preds16, want16)
			}
		})
	}
}

func TestMetalGlimmerPrefill32x64AB(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	const (
		H       = 6656
		nQ      = 32
		nKV     = 2
		headDim = 128
		I       = 19968
		VSlice  = 50512
		nLayers = 52
	)
	e, err := newSyntheticMetalEngine(1, H, I, nQ, nKV, headDim, VSlice, 1337)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	names := []string{"Q", "K", "V", "Gate", "O", "GateUpSwiGLU", "MLPDown"}
	modeNames := []string{"hybrid_32x64GU", "all_64x32"}
	const warmup, iters = 5, 20
	for _, mode := range []int{1, 0} {
		e.setPrefillMode(mode)
		// Parity check on odd tail B=37, 64, 83, 128.
		for _, B := range []int{37, 64, 83, 128} {
			errs, err := e.checkBatchParity(B, int64(4000+mode*100+B))
			if err != nil {
				t.Fatalf("mode=%s B=%d: %v", modeNames[mode], B, err)
			}
			var worst float32
			for i, v := range errs {
				if v > worst {
					worst = v
				}
				if v > 0.25 {
					t.Errorf("PARITY mode=%s B=%d %s maxAbsErr=%.5f > 0.25", modeNames[mode], B, names[i], v)
				}
			}
			t.Logf("PREFILL_PARITY %-10s B=%3d: Q=%.4f K=%.4f V=%.4f Gate=%.4f O=%.4f GU=%.4f Down=%.4f (worst=%.4f)",
				modeNames[mode], B, errs[0], errs[1], errs[2], errs[3], errs[4], errs[5], errs[6], worst)
		}
		for _, B := range []int{64, 128} {
			kb, err := e.benchKernels(B, warmup, iters)
			if err != nil {
				t.Fatalf("benchKernels mode=%s B=%d: %v", modeNames[mode], B, err)
			}
			layerSum := kb.qkvMs + kb.oMs + kb.mlpGateUpMs + kb.mlpDownMs + 2*kb.normMs
			proj52 := float64(nLayers) * layerSum
			t.Logf("PREFILL_AB %-10s B=%3d (ms): qkv=%.4f o=%.4f gu=%.4f down=%.4f | layer=%.4f proj52=%.2f ms (%.1f tok/s)",
				modeNames[mode], B, kb.qkvMs, kb.oMs, kb.mlpGateUpMs, kb.mlpDownMs, layerSum, proj52, float64(B)*1000.0/proj52)
			toks := make([]int, B)
			for i := range toks {
				toks[i] = 1 + (i % 512)
			}
			var gpuSum, wallSum float64
			for i := 0; i < warmup+iters; i++ {
				g, w, _, err := e.benchVerifyTimed(128, toks, false)
				if err != nil {
					t.Fatalf("benchVerifyTimed mode=%s B=%d: %v", modeNames[mode], B, err)
				}
				if i >= warmup {
					gpuSum += g
					wallSum += w
				}
			}
			gpuAvg := gpuSum / iters
			wallAvg := wallSum / iters
			t.Logf("PREFILL_E2E %-10s B=%3d 1L: gpu=%.4f wall=%.4f | proj52=%.2f ms (%.1f tok/s)",
				modeNames[mode], B, gpuAvg, wallAvg, float64(nLayers)*gpuAvg, float64(B)*1000.0/(float64(nLayers)*gpuAvg))
		}
	}
}

func TestMetalGlimmerMultiSlotSplitKParityAndBench(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	const (
		H       = 256
		I       = 256
		nQ      = 32
		nKV     = 2
		headDim = 128
		vocab   = 128
		slotCap = 16384
	)
	for _, kvBits := range []int{16, 4} {
		t.Run(fmt.Sprintf("KV%d", kvBits), func(t *testing.T) {
			const maxSlots = 4
			sw := slotCap // ensure FP16 tests attend full 4K/16K context
			e, err := newSyntheticMetalEngineOpts(1, H, I, nQ, nKV, headDim, vocab, sw, slotCap*maxSlots, kvBits, maxSlots, 6161)
			if err != nil {
				t.Fatal(err)
			}
			defer e.Close()
			for _, seqLen := range []int{4096, 16384} {
				for _, B := range []int{1, 4} {
					slots := make([]int, B)
					positions := make([]int, B)
					for b := range B {
						slots[b] = b
						positions[b] = seqLen - 1
					}
					for _, splits := range []int{16, 32} {
						oneMs, splitMs, maxErr, err := e.checkAndBenchSlotAttnSplit(slots, positions, splits, 5, 20, int64(9000+kvBits*100+seqLen+B+splits))
						if err != nil {
							t.Fatalf("KV%d seq=%d B=%d splits=%d: %v", kvBits, seqLen, B, splits, err)
						}
						t.Logf("SPLITK_SLOTS KV%2d seq=%5d B=%d splits=%2d: 1pass=%.4f ms split=%.4f ms (%.2fx) maxErr=%.7f",
							kvBits, seqLen, B, splits, oneMs, splitMs, oneMs/splitMs, maxErr)
						if maxErr > 1e-4 {
							t.Errorf("SPLITK_SLOTS KV%2d seq=%5d B=%d splits=%2d maxErr=%.7f > 1e-4", kvBits, seqLen, B, splits, maxErr)
						}
					}
				}
			}
			// Also test B=8 with mixed lengths (short <512 and long >=4096) in one call via synthetic slots=0..3 reused.
			slots8 := []int{0, 1, 2, 3, 0, 1, 2, 3}
			pos8 := []int{100, 4095, 16383, 511, 200, 4095, 16383, 1024}
			for _, splits := range []int{16, 32} {
				oneMs, splitMs, maxErr, err := e.checkAndBenchSlotAttnSplit(slots8, pos8, splits, 5, 20, int64(9900+kvBits+splits))
				if err != nil {
					t.Fatalf("KV%d mixed B=8 splits=%d: %v", kvBits, splits, err)
				}
				t.Logf("SPLITK_SLOTS KV%2d mixed B=8 splits=%2d: 1pass=%.4f ms split=%.4f ms (%.2fx) maxErr=%.7f",
					kvBits, splits, oneMs, splitMs, oneMs/splitMs, maxErr)
				if maxErr > 1e-4 {
					t.Errorf("SPLITK_SLOTS KV%2d mixed B=8 splits=%2d maxErr=%.7f > 1e-4", kvBits, splits, maxErr)
				}
			}
		})
	}
}

func TestMetalGlimmerBarrierABAudit(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	const (
		H       = 6656
		nQ      = 32
		nKV     = 2
		headDim = 128
		I       = 19968
		VSlice  = 50512
		nLayers = 52
	)
	e, err := newSyntheticMetalEngine(1, H, I, nQ, nKV, headDim, VSlice, 2026)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	const warmup, iters = 5, 30

	// B=1 decode barrier A/B (multi-iteration stress + exact logit diff).
	var logitsBar1, logitsBar0 []float32
	var g1, w1, g0, w0 float64
	e.setExplicitBarriers(1)
	for i := 0; i < warmup+iters; i++ {
		g, w, _, lg, err := e.benchDecodeTimed(128, 7+(i%64), 0)
		if err != nil {
			t.Fatal(err)
		}
		if i == warmup {
			logitsBar1 = lg
		}
		if i >= warmup {
			g1 += g
			w1 += w
		}
	}
	e.setExplicitBarriers(0)
	maxErr := float32(0)
	mismatches := 0
	for i := 0; i < warmup+iters; i++ {
		g, w, _, lg, err := e.benchDecodeTimed(128, 7+(i%64), 0)
		if err != nil {
			t.Fatal(err)
		}
		if i == warmup {
			logitsBar0 = lg
			for k := range logitsBar1 {
				d := float32(math.Abs(float64(logitsBar1[k] - logitsBar0[k])))
				if d > maxErr {
					maxErr = d
				}
				if logitsBar1[k] != logitsBar0[k] {
					mismatches++
				}
			}
		}
		if i >= warmup {
			g0 += g
			w0 += w
		}
	}
	t.Logf("BARRIER_AB B= 1: bar1 gpu=%.4f wall=%.4f | bar0 gpu=%.4f wall=%.4f | delta_wall=%+.4f ms | maxLogitErr=%.7f diffElems=%d",
		g1/iters, w1/iters, g0/iters, w0/iters, (w0-w1)/iters, maxErr, mismatches)

	// B=4, 8, 16, 64 stress + timing.
	for _, B := range []int{4, 8, 16, 64} {
		toks := make([]int, B)
		for i := range toks {
			toks[i] = 10 + (i % 100)
		}
		runLM := B <= 16
		var refPreds []int
		var sg1, sw1, sg0, sw0 float64
		predDiffs := 0
		e.setExplicitBarriers(1)
		for i := 0; i < warmup+iters; i++ {
			g, w, p, err := e.benchVerifyTimed(128, toks, runLM)
			if err != nil {
				t.Fatal(err)
			}
			if i == warmup && runLM {
				refPreds = p
			}
			if i >= warmup {
				sg1 += g
				sw1 += w
			}
		}
		e.setExplicitBarriers(0)
		for i := 0; i < warmup+iters; i++ {
			g, w, p, err := e.benchVerifyTimed(128, toks, runLM)
			if err != nil {
				t.Fatal(err)
			}
			if i >= warmup && runLM {
				for k := range p {
					if p[k] != refPreds[k] {
						predDiffs++
					}
				}
			}
			if i >= warmup {
				sg0 += g
				sw0 += w
			}
		}
		t.Logf("BARRIER_AB B=%2d: bar1 gpu=%.4f wall=%.4f | bar0 gpu=%.4f wall=%.4f | delta_wall=%+.4f ms | proj52_delta=%+.2f ms | predDiffs=%d",
			B, sg1/iters, sw1/iters, sg0/iters, sw0/iters, (sw0-sw1)/iters, float64(nLayers)*(sg0-sg1)/iters, predDiffs)
	}
	e.setExplicitBarriers(1)
}

func TestMetalGlimmerDFlash2AsyncIngestParityAndBench(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	rng := rand.New(rand.NewSource(7070))
	df, lmCodes, lmScales, lmScale2 := gmdtMakeSmallRealDFlash2(t, rng)
	dev := gmdTestDefaultDevice()
	if dev == nil {
		t.Skip("no Metal device")
	}
	defer gmdTestRelease(dev)
	queue := gmdTestNewQueue(dev)
	defer gmdTestRelease(queue)
	dLmC := gmdTestAllocShared(dev, lmCodes)
	defer gmdTestRelease(dLmC)
	dLmS := gmdTestAllocShared(dev, lmScales)
	defer gmdTestRelease(dLmS)
	eng, err := newDFlash2MetalEngine(dev, queue, dLmC, dLmS, lmScale2, df)
	if err != nil {
		t.Fatal(err)
	}
	defer eng.Close()
	// Exercise async path on shared queue (mirrors AttachDFlash2GPU where ownsQueue=0).
	eng.eng.ownsQueue = 0

	h := df.Config.HiddenSize
	nTaps := len(df.targetIDs)
	const tileRows = 128
	const totalRows = 2048
	tapData := make([]float32, nTaps*tileRows*h)
	for i := range tapData {
		tapData[i] = float32(rng.NormFloat64() * 0.25)
	}
	tapBytes := unsafe.Slice((*byte)(unsafe.Pointer(&tapData[0])), len(tapData)*4)
	dTaps := gmdTestAllocShared(dev, tapBytes)
	defer gmdTestRelease(dTaps)
	anchor := make([]float32, h)
	mask := make([]float32, h)
	for i := range h {
		anchor[i] = float32(rng.NormFloat64() * 0.25)
		mask[i] = float32(rng.NormFloat64() * 0.25)
	}
	eng.SetMask(mask)
	dAnchor := gmdTestAllocShared(dev, unsafe.Slice((*byte)(unsafe.Pointer(&anchor[0])), len(anchor)*4))
	defer gmdTestRelease(dAnchor)

	// 1) Sync 64-row ingest (old path) over 2048 tokens.
	eng.ResetContext()
	tSync := time.Now()
	for off := 0; off < totalRows; off += 64 {
		if err := eng.IngestContextDevice(dTaps, tileRows, off%tileRows, 64); err != nil {
			t.Fatalf("sync IngestContextDevice: %v", err)
		}
	}
	syncMs := float64(time.Since(tSync)) / float64(time.Millisecond)
	draftSync, err := eng.DraftBatchWithDeviceTaps(dAnchor, mask, dTaps, tileRows, 0, 0, 1, 7, 1.0, 0)
	if err != nil {
		t.Fatalf("sync draft: %v", err)
	}

	// 2) Batched async 256-row staged ingest (new path) over 2048 tokens.
	eng.ResetContext()
	tAsync := time.Now()
	for off := 0; off < totalRows; off += tileRows {
		if err := eng.StageContextDeviceAsync(dTaps, tileRows, 0, tileRows); err != nil {
			t.Fatalf("StageContextDeviceAsync: %v", err)
		}
	}
	if err := eng.FlushPendingIngest(); err != nil {
		t.Fatalf("FlushPendingIngest: %v", err)
	}
	asyncMs := float64(time.Since(tAsync)) / float64(time.Millisecond)
	draftAsync, err := eng.DraftBatchWithDeviceTaps(dAnchor, mask, dTaps, tileRows, 0, 0, 1, 7, 1.0, 0)
	if err != nil {
		t.Fatalf("async draft: %v", err)
	}

	t.Logf("DFLASH2_INGEST 2048 rows: sync64=%.3f ms | asyncStage256=%.3f ms (%.2fx) | draftSync=%v draftAsync=%v",
		syncMs, asyncMs, syncMs/asyncMs, draftSync, draftAsync)
	if !slices.Equal(draftSync, draftAsync) {
		t.Fatalf("DFlash-2 async ingest draft mismatch: sync=%v async=%v", draftSync, draftAsync)
	}
}

func TestMetalGlimmerB4B8GemvAB(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	const (
		H       = 6656
		nQ      = 32
		nKV     = 2
		headDim = 128
		I       = 19968
		VSlice  = 50512
		vScale  = 4.0
		nLayers = 52
		warmup  = 5
		iters   = 20
	)
	e, err := newSyntheticMetalEngine(1, H, I, nQ, nKV, headDim, VSlice, 1337)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	e.setUseTuned(true)
	t.Logf("Device=%s GPUUsedMiB=%.1f", e.info.DeviceName, e.stats.GPUUsedMiB)

	type cfgSpec struct {
		name string
		mode int
	}
	cfgs := []cfgSpec{
		{"mma", 2},
		{"auto", 0},
		{"gemv", 1},
	}

	const layerBytes = 272.203776 // MB (decimal) = (8704*3744 + 6656*2304 + 2*19968*3744 + 6656*11232) / 1e6
	for _, B := range []int{2, 3, 4, 5, 6, 7, 8} {
		toks := make([]int, B)
		for i := range toks {
			toks[i] = 10 + i
		}
		for _, c := range cfgs {
			e.setB8Mode(c.mode)
			kb, err := e.benchKernels(B, warmup, iters)
			if err != nil {
				t.Fatalf("benchKernels B=%d %s: %v", B, c.name, err)
			}
			var gpuNoLM, wallNoLM float64
			for i := 0; i < warmup+iters; i++ {
				g, w, _, err := e.benchVerifyTimed(128, toks, false)
				if err != nil {
					t.Fatalf("benchVerifyTimed B=%d %s: %v", B, c.name, err)
				}
				if i >= warmup {
					gpuNoLM += g
					wallNoLM += w
				}
			}
			gpuNoLM /= iters
			wallNoLM /= iters
			proj52 := float64(nLayers) * gpuNoLM
			gbps := layerBytes / gpuNoLM
			t.Logf("AB B=%d %-4s | qkv=%.4f o=%.4f gu=%.4f down=%.4f lm50=%.4f norm=%.4f | e2e1L=%.4f wall=%.4f proj52=%.2f ms (%.1f tok/s) %.1f GB/s",
				B, c.name, kb.qkvMs, kb.oMs, kb.mlpGateUpMs, kb.mlpDownMs, kb.lmHeadMs, kb.normMs,
				gpuNoLM, wallNoLM, proj52, float64(B)*1000.0/proj52, gbps)
		}
	}
	e.setB8Mode(0)

	// Parity check with gemv forced across B=2, 3, 4, 6, 7, 8 (maxAbsErr <= 0.15 vs scalar ref).
	names := []string{"Q", "K", "V", "Gate", "O", "GateUpSwiGLU", "MLPDown"}
	e.setB8Mode(1)
	for _, B := range []int{2, 3, 4, 6, 7, 8} {
		errs, err := e.checkBatchParity(B, int64(5000+B))
		if err != nil {
			t.Fatalf("gemv parity B=%d: %v", B, err)
		}
		var worst float32
		for i, v := range errs {
			if v > worst {
				worst = v
			}
			if v > 0.15 {
				t.Errorf("GEMV_PARITY B=%d %s maxAbsErr=%.5f > 0.15", B, names[i], v)
			}
		}
		t.Logf("GEMV_PARITY B=%d: Q=%.4f K=%.4f V=%.4f Gate=%.4f O=%.4f GU=%.4f Down=%.4f (worst=%.4f)",
			B, errs[0], errs[1], errs[2], errs[3], errs[4], errs[5], errs[6], worst)
	}
	e.setB8Mode(0)
}

func TestMetalGlimmerMixedBatchAndPrefixBlitParity(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	dir := metalTestCheckpoint(t)
	prompts := [][]int{
		{1, 2, 3, 4, 5, 6},
		{10, 11, 12, 13, 14, 15, 16, 17},
		{20, 21, 22, 23, 24, 25, 26, 27, 28, 29},
	}

	for _, bits := range []int{4, 16} {
		t.Run(fmt.Sprintf("KV%d", bits), func(t *testing.T) {
			e, err := OpenMetalEngineWithOptions(dir, SM120Options{
				FullKVBits:    bits,
				MaxFullSlots:  256,
				MaxBatchSlots: 4,
			})
			if err != nil {
				t.Fatal(err)
			}
			defer e.Close()

			if got := e.MaxMixedBatchTokens(); got != metalMaxPrefill {
				t.Fatalf("MaxMixedBatchTokens=%d, want %d", got, metalMaxPrefill)
			}

			// Ground truth via serial PrefillSlotReuse + StepBatchSlots.
			wantFirst := make([]int, len(prompts))
			wantNext := make([]int, len(prompts))
			for s, p := range prompts {
				tok, err := e.PrefillSlotReuse(s, p, 0, nil)
				if err != nil {
					t.Fatalf("PrefillSlotReuse(%d): %v", s, err)
				}
				wantFirst[s] = tok
				nx, err := e.StepBatchSlots([]int{s}, []int{tok})
				if err != nil {
					t.Fatalf("StepBatchSlots(%d): %v", s, err)
				}
				wantNext[s] = nx[0]
			}

			// Mixed prefill + decode: slot 0 decodes 1 token (logitRow=0), slot 1 prefills 4 tokens (no logit).
			e.ResetSlot(0)
			e.ResetSlot(1)
			e.ResetSlot(2)
			ft0, err := e.PrefillSlotReuse(0, prompts[0], 0, nil)
			if err != nil {
				t.Fatalf("re-PrefillSlotReuse(0): %v", err)
			}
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

			// Intermediate L=0 call on slot 2.
			predsEmpty, err := e.StepMixedBatchSlots([]int{2, 2, 2, 2}, []int{0, 1, 2, 3}, prompts[2][:4], nil)
			if err != nil || len(predsEmpty) != 0 {
				t.Fatalf("KV%d L=0 got=%v err=%v", bits, predsEmpty, err)
			}
			e.SetSlotSeqLen(2, 4)

			// Final chunk for slot 1 (wrapped sliding) + slot 2 (wrapped sliding) in one mixed pass!
			sB := []int{1, 1, 1, 1, 2, 2, 2, 2, 2, 2}
			pB := []int{4, 5, 6, 7, 4, 5, 6, 7, 8, 9}
			tB := append(append([]int(nil), prompts[1][4:]...), prompts[2][4:]...)
			predsB, err := e.StepMixedBatchSlots(sB, pB, tB, []int{3, 9})
			if err != nil {
				t.Fatalf("StepMixedBatchSlots B: %v", err)
			}
			if len(predsB) != 2 || predsB[0] != wantFirst[1] || predsB[1] != wantFirst[2] {
				t.Fatalf("KV%d mixed B got=%v want=[%d %d]", bits, predsB, wantFirst[1], wantFirst[2])
			}
			e.SetSlotSeqLen(1, len(prompts[1]))
			e.SetSlotSeqLen(2, len(prompts[2]))

			// CopySlotPrefix unwrapped parity + timing.
			e.ResetSlot(3)
			tU := time.Now()
			if err := e.CopySlotPrefix(3, 0, len(prompts[0])); err != nil {
				t.Fatalf("CopySlotPrefix unwrapped: %v", err)
			}
			unwrapUs := float64(time.Since(tU).Nanoseconds()) / 1000.0
			got3, err := e.StepBatchSlots([]int{3}, []int{ft0})
			if err != nil {
				t.Fatalf("StepBatchSlots(3 unwrapped): %v", err)
			}
			if got3[0] != wantNext[0] {
				t.Fatalf("KV%d CopySlotPrefix unwrapped got=%d want=%d", bits, got3[0], wantNext[0])
			}

			// CopySlotPrefix wrapped parity + timing (slot 2 has len 10 > slidingWindow=3).
			e.ResetSlot(3)
			tW := time.Now()
			if err := e.CopySlotPrefix(3, 2, len(prompts[2])); err != nil {
				t.Fatalf("CopySlotPrefix wrapped: %v", err)
			}
			wrapUs := float64(time.Since(tW).Nanoseconds()) / 1000.0
			want2Next, err := e.StepBatchSlots([]int{2}, []int{wantFirst[2]})
			if err != nil {
				t.Fatalf("StepBatchSlots(2): %v", err)
			}
			got3Next, err := e.StepBatchSlots([]int{3}, []int{wantFirst[2]})
			if err != nil {
				t.Fatalf("StepBatchSlots(3 wrapped): %v", err)
			}
			if !slices.Equal(got3Next, want2Next) {
				t.Fatalf("KV%d CopySlotPrefix wrapped got=%v want=%v", bits, got3Next, want2Next)
			}

			// Reject invalid wrapped span on StepMixedBatchSlots.
			if int(e.eng.slotCapSlide) > 0 && int(e.eng.slidingWindow) > 0 {
				tooWide := int(e.eng.slotCapSlide) + 1
				badS := make([]int, tooWide)
				badP := make([]int, tooWide)
				badT := make([]int, tooWide)
				for i := range badS {
					badS[i] = 3
					badP[i] = i
					badT[i] = 1
				}
				if _, err := e.StepMixedBatchSlots(badS, badP, badT, nil); err == nil {
					t.Fatalf("expected error for oversized sliding span")
				}
			}

			t.Logf("METAL_MIXED_PARITY KV%d OK | copyUnwrap=%.1fus copyWrap=%.1fus slideCap=%d win=%d",
				bits, unwrapUs, wrapUs, e.eng.slotCapSlide, e.eng.slidingWindow)
		})
	}
}

func TestMetalGlimmer30BMixedBatchBench(t *testing.T) {
	if _, err := QueryMetalHardware(); err != nil {
		t.Skip(err)
	}
	const (
		H       = 6656
		nQ      = 32
		nKV     = 2
		headDim = 128
		I       = 19968
		VSlice  = 50512
		nLayers = 4 // Keep synthetic VRAM bounded; project linearly to 52 layers.
		nSlots  = 4
		pLen    = 32 // 4 * 32 = 128 rows fits gmMaxPrefill=128 in ONE command buffer!
	)
	e, err := newSyntheticMetalEngine(nLayers, H, I, nQ, nKV, headDim, VSlice, 2026)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	e.setUseTuned(true)
	// Configure 4 slots with sufficient ring cap for 64-tok prompts.
	// Note: newSyntheticMetalEngine allocates KV for maxFullSlots; query actual caps.
	slotCapFull := int(e.eng.slotCapFull)
	slotCapSlide := int(e.eng.slotCapSlide)
	if slotCapFull < 64 {
		t.Skipf("synthetic slotCapFull=%d < 64", slotCapFull)
	}
	t.Logf("Device=%s nLayers=%d slotCapFull=%d slotCapSlide=%d maxBatchSlots=%d",
		e.info.DeviceName, nLayers, slotCapFull, slotCapSlide, e.eng.maxBatchSlots)

	// Reconfigure synthetic engine to 4 slots? Only if supported.
	// Use gm_step_slots_mixed directly on 1 layer? Actually test via 4-slot synthetic if maxBatchSlots>=4, else single-slot B=4x32!
	rows := nSlots * pLen
	slots := make([]int, rows)
	pos := make([]int, rows)
	toks := make([]int, rows)
	logitRows := make([]int, nSlots)
	for s := 0; s < nSlots; s++ {
		slotID := s % int(e.eng.maxBatchSlots)
		for i := 0; i < pLen; i++ {
			idx := s*pLen + i
			slots[idx] = slotID
			pos[idx] = (s*pLen + i) % slotCapFull
			toks[idx] = (10 + s*17 + i*3) % 2048
		}
		logitRows[s] = (s+1)*pLen - 1
	}

	// Measure 4x32 serial vs 1x128 mixed (same total token/KV work, sparse logitRows).
	const warmup = 2
	const iters = 5

	var serGpu, serWall float64
	for it := 0; it < warmup+iters; it++ {
		var gSum, wSum float64
		for s := 0; s < nSlots; s++ {
			off := s * pLen
			g, w, _, err := e.benchStepSlotsMixedTimed(slots[off:off+pLen], pos[off:off+pLen], toks[off:off+pLen], []int{pLen - 1})
			if err != nil {
				t.Fatalf("serial 32-tok: %v", err)
			}
			gSum += g
			wSum += w
		}
		if it >= warmup {
			serGpu += gSum
			serWall += wSum
		}
	}
	serGpu /= iters
	serWall /= iters

	var mixGpu, mixWall float64
	for it := 0; it < warmup+iters; it++ {
		g, w, _, err := e.benchStepSlotsMixedTimed(slots, pos, toks, logitRows)
		if err != nil {
			t.Fatalf("mixed 128-tok: %v", err)
		}
		if it >= warmup {
			mixGpu += g
			mixWall += w
		}
	}
	mixGpu /= iters
	mixWall /= iters

	// Also measure 4x32 with B=128 vs 4x16=64 (serial 4x16 vs mixed 64).
	const pLen64 = 16
	rows64 := nSlots * pLen64
	slots64 := make([]int, rows64)
	pos64 := make([]int, rows64)
	toks64 := make([]int, rows64)
	lr64 := make([]int, nSlots)
	for s := 0; s < nSlots; s++ {
		slotID := s % int(e.eng.maxBatchSlots)
		for i := 0; i < pLen64; i++ {
			idx := s*pLen64 + i
			slots64[idx] = slotID
			pos64[idx] = (s*pLen64 + i) % slotCapFull
			toks64[idx] = (10 + s*17 + i*3) % 2048
		}
		lr64[s] = (s+1)*pLen64 - 1
	}
	var ser64Gpu, mix64Gpu float64
	for it := 0; it < warmup+iters; it++ {
		var gSum float64
		for s := 0; s < nSlots; s++ {
			off := s * pLen64
			g, _, _, err := e.benchStepSlotsMixedTimed(slots64[off:off+pLen64], pos64[off:off+pLen64], toks64[off:off+pLen64], []int{pLen64 - 1})
			if err != nil {
				t.Fatalf("serial 16-tok: %v", err)
			}
			gSum += g
		}
		gMix, _, _, err := e.benchStepSlotsMixedTimed(slots64, pos64, toks64, lr64)
		if err != nil {
			t.Fatalf("mixed 64-tok: %v", err)
		}
		if it >= warmup {
			ser64Gpu += gSum
			mix64Gpu += gMix
		}
	}
	ser64Gpu /= iters
	mix64Gpu /= iters

	scale52 := 52.0 / float64(nLayers)
	t.Logf("METAL_30B_MIXED_BENCH 4x32=128 (%dL, proj52L) | serialGPU=%.2f ms (proj52=%.1f ms) | mixedGPU=%.2f ms (proj52=%.1f ms) | speedup=%.2fx | wall %.2f->%.2f ms",
		nLayers, serGpu, serGpu*scale52, mixGpu, mixGpu*scale52, serGpu/mixGpu, serWall, mixWall)
	t.Logf("METAL_30B_MIXED_BENCH 4x16=64  (%dL, proj52L) | serialGPU=%.2f ms (proj52=%.1f ms) | mixedGPU=%.2f ms (proj52=%.1f ms) | speedup=%.2fx",
		nLayers, ser64Gpu, ser64Gpu*scale52, mix64Gpu, mix64Gpu*scale52, ser64Gpu/mix64Gpu)
}

func openMetalPagedTestEngine(t *testing.T, fullKVBits, maxSlots, slotCapFull int, paged bool) *MetalEngine {
	t.Helper()
	if paged {
		t.Setenv("EOS_PAGED_KV", "1")
	} else {
		t.Setenv("EOS_PAGED_KV", "0")
	}
	e, err := newSyntheticMetalEngineOpts(2, 128, 256, 4, 2, 128, 256, 128, maxSlots*slotCapFull, fullKVBits, maxSlots, 1234)
	if err != nil {
		t.Fatalf("newSyntheticMetalEngineOpts(bits=%d paged=%v): %v", fullKVBits, paged, err)
	}
	e.stats.PrefillBatch = 64
	// Make both layers full-attention (FP16 or Q4) so RadixMatchAndPin covers all layers cleanly.
	if fullKVBits == 16 {
		l0 := unsafe.Slice(e.eng.layers, 2)
		l0[0].isSliding = 0
		l0[0].isQ4KV = 0
		l0[1].isSliding = 0
		l0[1].isQ4KV = 0
	}
	if paged && !e.PagedKVEnabled() {
		t.Fatalf("expected PagedKVEnabled() == true")
	}
	if !paged && e.PagedKVEnabled() {
		t.Fatalf("expected PagedKVEnabled() == false with EOS_PAGED_KV=0")
	}
	return e
}

func TestMetalPagedAttentionParity(t *testing.T) {
	for _, kvBits := range []int{16, 4} {
		name := fmt.Sprintf("KV%d", kvBits)
		t.Run(name, func(t *testing.T) {
			ref := openMetalPagedTestEngine(t, kvBits, 4, 1024, false)
			defer ref.Close()
			got := openMetalPagedTestEngine(t, kvBits, 4, 1024, true)
			defer got.Close()

			// 1) Multi-slot mixed prefill + decode parity.
			p0 := make([]int, 35)
			p1 := make([]int, 19)
			for i := range p0 {
				p0[i] = (i*7 + 3) % 256
			}
			for i := range p1 {
				p1[i] = (i*11 + 5) % 256
			}
			r0, err := ref.PrefillSlot(0, p0, nil)
			if err != nil {
				t.Fatalf("ref PrefillSlot(0): %v", err)
			}
			g0, err := got.PrefillSlot(0, p0, nil)
			if err != nil {
				t.Fatalf("got PrefillSlot(0): %v", err)
			}
			if r0 != g0 {
				t.Fatalf("PrefillSlot(0) token mismatch: ref=%d got=%d", r0, g0)
			}
			got.RadixCommitSlot(0, p0)

			// CoW fork at non-aligned prefixLen = 23!
			if err := ref.CopySlotPrefix(1, 0, 23); err != nil {
				t.Fatalf("ref CopySlotPrefix(1,0,23): %v", err)
			}
			if err := got.CopySlotPrefix(1, 0, 23); err != nil {
				t.Fatalf("got CopySlotPrefix(1,0,23): %v", err)
			}
			stFork := got.PagedKVStats()
			// Slot 0 has 3 blocks (0,1,2) for 35 tokens; slot 1 shares block 0 and allocates 1 private tail block -> 4 total used blocks!
			if stFork.UsedBlocks != 4 {
				t.Fatalf("after fork at 23: UsedBlocks=%d want 4 (stats=%+v)", stFork.UsedBlocks, stFork)
			}

			// Mixed batch advancing slot 0 (pos=35), slot 1 (pos=23..26 diverging), slot 2 (prefill 19).
			slots := []int{0, 1, 1, 1, 1}
			pos := []int{35, 23, 24, 25, 26}
			toks := []int{17, 29, 31, 37, 41}
			lRows := []int{0, 4}
			rOut, err := ref.StepMixedBatchSlots(slots, pos, toks, lRows)
			if err != nil {
				t.Fatalf("ref StepMixedBatchSlots: %v", err)
			}
			gOut, err := got.StepMixedBatchSlots(slots, pos, toks, lRows)
			if err != nil {
				t.Fatalf("got StepMixedBatchSlots: %v", err)
			}
			if !slices.Equal(rOut, gOut) {
				t.Fatalf("mixed post-fork mismatch: ref=%v got=%v", rOut, gOut)
			}
			ref.SetSlotSeqLen(0, 36)
			got.SetSlotSeqLen(0, 36)
			ref.SetSlotSeqLen(1, 27)
			got.SetSlotSeqLen(1, 27)

			// StepBatchSlots parity after CoW fork.
			rStep, err := ref.StepBatchSlots([]int{0, 1}, []int{rOut[0], rOut[1]})
			if err != nil {
				t.Fatalf("ref StepBatchSlots: %v", err)
			}
			gStep, err := got.StepBatchSlots([]int{0, 1}, []int{gOut[0], gOut[1]})
			if err != nil {
				t.Fatalf("got StepBatchSlots: %v", err)
			}
			if !slices.Equal(rStep, gStep) {
				t.Fatalf("StepBatchSlots mismatch: ref=%v got=%v", rStep, gStep)
			}

			// 2) Radix cache hit after ResetSlot.
			got.ResetSlot(0)
			got.ResetSlot(1)
			hit := got.RadixMatchAndPin(2, p0)
			if hit != 32 {
				t.Fatalf("RadixMatchAndPin(2, p0) = %d want 32", hit)
			}
			gHit, err := got.PrefillSlotReuse(2, p0, hit, nil)
			if err != nil {
				t.Fatalf("got PrefillSlotReuse(2): %v", err)
			}
			if gHit != r0 {
				t.Fatalf("radix-reused PrefillSlotReuse(2) = %d want %d", gHit, r0)
			}

			// 3) Split-K parity at len >= 512 (pos = 520).
			longP := make([]int, 520)
			for i := range longP {
				longP[i] = (i*13 + 9) % 256
			}
			rLong, err := ref.PrefillSlot(3, longP, nil)
			if err != nil {
				t.Fatalf("ref long prefill: %v", err)
			}
			gLong, err := got.PrefillSlot(3, longP, nil)
			if err != nil {
				t.Fatalf("got long prefill: %v", err)
			}
			if rLong != gLong {
				t.Fatalf("long prefill mismatch: ref=%d got=%d", rLong, gLong)
			}
			rLS, err := ref.StepBatchSlots([]int{3}, []int{rLong})
			if err != nil {
				t.Fatalf("ref long split-K decode: %v", err)
			}
			gLS, err := got.StepBatchSlots([]int{3}, []int{gLong})
			if err != nil {
				t.Fatalf("got long split-K decode: %v", err)
			}
			if !slices.Equal(rLS, gLS) {
				t.Fatalf("long split-K decode mismatch: ref=%v got=%v", rLS, gLS)
			}
			t.Logf("METAL_PAGED_PARITY %s PASS | forkUsedBlocks=%d radixHit=%d longSplitTok=%d", name, stFork.UsedBlocks, hit, gLS[0])
		})
	}
}

func TestMetalPagedKV8SlotSharedPrefix(t *testing.T) {
	e := openMetalPagedTestEngine(t, 4, 8, 512, true)
	defer e.Close()
	prefix := make([]int, 128) // 8 full 16-token blocks
	for i := range prefix {
		prefix[i] = (i*5 + 1) % 256
	}
	if _, err := e.PrefillSlot(0, prefix, nil); err != nil {
		t.Fatalf("PrefillSlot(0): %v", err)
	}
	for s := 1; s < 8; s++ {
		if err := e.CopySlotPrefix(s, 0, len(prefix)); err != nil {
			t.Fatalf("CopySlotPrefix(%d, 0, 128): %v", s, err)
		}
	}
	st := e.PagedKVStats()
	if st.UsedBlocks != 8 {
		t.Fatalf("expected UsedBlocks=8 (1x full-KV across 8 slots), got %+v", st)
	}
	t.Logf("METAL_PAGED_8SLOT_SHARE PASS | total=%d used=%d cached=%d zeroCopyHits=%d cow=%d",
		st.TotalBlocks, st.UsedBlocks, st.CachedRadixBlocks, st.ZeroCopyHits, st.CoWCopies)
}

func TestMetalPagedVsContiguousBenchCtx4096(t *testing.T) {
	for _, kvBits := range []int{16, 4} {
		t.Setenv("EOS_PAGED_KV", "1")
		e, err := newSyntheticMetalEngineOpts(1, 128, 256, 32, 2, 128, 256, 2048, 4*4096, kvBits, 4, 99)
		if err != nil {
			t.Fatalf("newSyntheticMetalEngineOpts(bits=%d): %v", kvBits, err)
		}
		if kvBits == 16 {
			l0 := unsafe.Slice(e.eng.layers, 1)
			l0[0].isSliding = 0
			l0[0].isQ4KV = 0
		}
		slots := []int{0, 1, 2, 3}
		positions := []int{4095, 4095, 4095, 4095}
		cMs, pMs, maxErr, err := e.benchPagedVsContigSplitAttn(slots, positions, 32, 5, 25, 42, false)
		_ = e.Close()
		if err != nil {
			t.Fatalf("benchPagedVsContigSplitAttn(bits=%d): %v", kvBits, err)
		}
		deltaPct := (pMs - cMs) / cMs * 100.0
		t.Logf("METAL_PAGED_BENCH ctx=4096 B=4 KV%d | contig=%.4f ms | paged=%.4f ms | delta=%+.2f%% | maxErr=%.6g",
			kvBits, cMs, pMs, deltaPct, maxErr)
		if maxErr > 1e-5 {
			t.Fatalf("KV%d paged vs contig maxErr=%.6g > 1e-5", kvBits, maxErr)
		}
	}
}
