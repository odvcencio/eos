package nedo_test

import (
	"bytes"
	"math"
	"os"
	"path/filepath"
	"testing"

	eosruntime "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/nedo"
)

func buildClothGridCSR(rows, cols int) (rowPtr, colIdx []uint32) {
	n := rows * cols
	rowPtr = make([]uint32, n+1)
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			i := r*cols + c
			if r > 0 {
				colIdx = append(colIdx, uint32((r-1)*cols+c))
			}
			if r+1 < rows {
				colIdx = append(colIdx, uint32((r+1)*cols+c))
			}
			if c > 0 {
				colIdx = append(colIdx, uint32(r*cols+(c-1)))
			}
			if c+1 < cols {
				colIdx = append(colIdx, uint32(r*cols+(c+1)))
			}
			rowPtr[i+1] = uint32(len(colIdx))
		}
	}
	return rowPtr, colIdx
}

func syntheticGrad(n int, iter int) []float32 {
	out := make([]float32, 3*n)
	for i := 0; i < n; i++ {
		fi := float64(i+1) * 0.13
		ft := float64(iter+1) * 0.37
		out[3*i+0] = float32(math.Sin(fi+ft) * 0.5)
		out[3*i+1] = float32(-9.81*0.01 + math.Cos(fi*1.7-ft)*0.25)
		out[3*i+2] = float32(math.Sin(fi*0.7+ft*1.3) * 0.35)
	}
	return out
}

func TestConfigParamCountAndShapes(t *testing.T) {
	cases := []struct {
		latentDim  int
		wantParams int
	}{
		{latentDim: 96, wantParams: 105220},
		{latentDim: 32, wantParams: 12548},
	}
	for _, tc := range cases {
		cfg := nedo.DefaultConfig(tc.latentDim)
		if err := cfg.Validate(); err != nil {
			t.Fatalf("DefaultConfig(%d).Validate() error: %v", tc.latentDim, err)
		}
		if cfg.Arch != "nedo_v1" || cfg.KHis != 3 || cfg.InputDim != 21 || cfg.Activation != "gelu_tanh" {
			t.Fatalf("unexpected defaults for H=%d: %+v", tc.latentDim, cfg)
		}
		specs := cfg.TensorSpecs()
		if len(specs) != 22 {
			t.Fatalf("H=%d tensor count = %d, want 22", tc.latentDim, len(specs))
		}
		if got := cfg.ParamCount(); got != tc.wantParams {
			t.Fatalf("H=%d ParamCount() = %d, want %d", tc.latentDim, got, tc.wantParams)
		}
		// Formula check: 11*H^2 + 40*H + 4 for InputDim=21.
		h := tc.latentDim
		formula := 11*h*h + 40*h + 4
		if tc.wantParams != formula {
			t.Fatalf("formula mismatch: %d != %d", tc.wantParams, formula)
		}
		w, err := nedo.NewDeterministicWeights(cfg, 42)
		if err != nil {
			t.Fatalf("NewDeterministicWeights(H=%d): %v", tc.latentDim, err)
		}
		flat, offs, err := w.PackFlatWeights()
		if err != nil {
			t.Fatalf("PackFlatWeights(H=%d): %v", tc.latentDim, err)
		}
		if len(flat) != tc.wantParams || int(offs.TotalElements) != tc.wantParams {
			t.Fatalf("H=%d flat len=%d total=%d want %d", tc.latentDim, len(flat), offs.TotalElements, tc.wantParams)
		}
		if offs.ScaleB2 != uint32(tc.wantParams-1) {
			t.Fatalf("H=%d ScaleB2 offset = %d, want %d", tc.latentDim, offs.ScaleB2, tc.wantParams-1)
		}
	}

	// Config JSON parsing with partial fields fills canonical defaults.
	parsed, err := nedo.ParseConfigJSON([]byte(`{"latent_dim": 32}`))
	if err != nil {
		t.Fatalf("ParseConfigJSON partial: %v", err)
	}
	if parsed.LatentDim != 32 || parsed.InputDim != 21 || parsed.Arch != "nedo_v1" {
		t.Fatalf("unexpected parsed config: %+v", parsed)
	}

	// Invalid config checks.
	bad := nedo.DefaultConfig(96)
	bad.InputDim = 99
	if err := bad.Validate(); err == nil {
		t.Fatal("expected error for mismatched input_dim")
	}
}

func TestSafetensorsAndMLLRoundTripParity(t *testing.T) {
	dir := t.TempDir()
	rowPtr, colIdx := buildClothGridCSR(8, 8)
	const n = 64

	for _, latentDim := range []int{32, 96} {
		cfg := nedo.DefaultConfig(latentDim)
		orig, err := nedo.NewDeterministicWeights(cfg, uint64(100+latentDim))
		if err != nil {
			t.Fatalf("NewDeterministicWeights(H=%d): %v", latentDim, err)
		}

		// Prepare realistic non-zero history state via 2 steps.
		st, err := nedo.NewHistoryState(n, cfg)
		if err != nil {
			t.Fatal(err)
		}
		for iter := 0; iter < 2; iter++ {
			g := syntheticGrad(n, iter)
			dx, err := orig.StepCPU(st, g, rowPtr, colIdx)
			if err != nil {
				t.Fatal(err)
			}
			if err := st.UpdateAfterTruncation(g, dx, dx); err != nil {
				t.Fatal(err)
			}
		}
		probeGrad := syntheticGrad(n, 2)
		golden, err := orig.BuildGoldenVector(probeGrad, st.GradHist, st.DXHist, st.Scale, rowPtr, colIdx)
		if err != nil {
			t.Fatal(err)
		}

		// 1. Safetensors F32 / F16 / BF16 round-trip (with nil cfg auto-inference!).
		stCases := []struct {
			dtype string
			tol   float32
		}{
			{"F32", 1e-7},
			{"F16", 5e-4},
			{"BF16", 2e-3},
		}
		var stF32Path string
		for _, tc := range stCases {
			stPath := filepath.Join(dir, "nedo_"+tc.dtype+".safetensors")
			if err := orig.SaveSafetensors(stPath, tc.dtype); err != nil {
				t.Fatalf("SaveSafetensors(%s, H=%d): %v", tc.dtype, latentDim, err)
			}
			if tc.dtype == "F32" {
				stF32Path = stPath
			}
			loaded, err := nedo.LoadSafetensors(stPath, nil)
			if err != nil {
				t.Fatalf("LoadSafetensors(%s, H=%d): %v", tc.dtype, latentDim, err)
			}
			if loaded.Config.LatentDim != latentDim || loaded.Config.KHis != 3 {
				t.Fatalf("inferred config mismatch: %+v", loaded.Config)
			}
			if tc.dtype == "F32" {
				// Bit-exact check on F32 safetensors.
				origFlat, _, _ := orig.PackFlatWeights()
				gotFlat, _, _ := loaded.PackFlatWeights()
				for i := range origFlat {
					if math.Float32bits(origFlat[i]) != math.Float32bits(gotFlat[i]) {
						t.Fatalf("H=%d F32 safetensors bit mismatch at %d", latentDim, i)
					}
				}
			}
			if rep, err := loaded.VerifyGoldenVector(golden, tc.tol); err != nil {
				t.Fatalf("H=%d safetensors(%s) golden parity failed: %v (report=%+v)", latentDim, tc.dtype, err, rep)
			}
		}

		// 2. Safetensors -> Weights -> Sealed .mll (fp32, fp16, q8) -> Reload -> Parity + eosruntime.ReadWeightFile interop!
		fromST, err := nedo.LoadSafetensors(stF32Path, &cfg)
		if err != nil {
			t.Fatal(err)
		}

		mllSizes := map[string]int{}
		mllCases := []struct {
			dtype string
			tol   float32
		}{
			{"fp32", 1e-7},
			{"fp16", 5e-4},
			{"q8", 2e-3},
		}
		for _, tc := range mllCases {
			mllPath := filepath.Join(dir, "nedo_"+tc.dtype+".mll")
			if err := fromST.SaveMLL(mllPath, tc.dtype); err != nil {
				t.Fatalf("SaveMLL(%s, H=%d): %v", tc.dtype, latentDim, err)
			}
			raw, err := os.ReadFile(mllPath)
			if err != nil {
				t.Fatal(err)
			}
			mllSizes[tc.dtype] = len(raw)

			// Reload via nedo.LoadMLL.
			reloaded, err := nedo.LoadMLL(mllPath)
			if err != nil {
				t.Fatalf("LoadMLL(%s, H=%d): %v", tc.dtype, latentDim, err)
			}
			if rep, err := reloaded.VerifyGoldenVector(golden, tc.tol); err != nil {
				t.Fatalf("H=%d mll(%s) golden parity failed: %v (report=%+v)", latentDim, tc.dtype, err, rep)
			}

			// Verify sealed MLL opens natively via Eos's eosruntime.ReadWeightFile!
			wf, err := eosruntime.ReadWeightFile(mllPath)
			if err != nil {
				t.Fatalf("eosruntime.ReadWeightFile(%s, H=%d): %v", tc.dtype, latentDim, err)
			}
			if len(wf.Weights) != 22 {
				t.Fatalf("eosruntime WeightFile count = %d, want 22", len(wf.Weights))
			}
			fromWF, err := nedo.FromBackendTensors(&cfg, wf.Weights)
			if err != nil {
				t.Fatalf("FromBackendTensors(%s, H=%d): %v", tc.dtype, latentDim, err)
			}
			// Compare reloaded vs eosruntime.ReadWeightFile bit-for-bit!
			rFlat, _, _ := reloaded.PackFlatWeights()
			wfFlat, _, _ := fromWF.PackFlatWeights()
			for i := range rFlat {
				if math.Float32bits(rFlat[i]) != math.Float32bits(wfFlat[i]) {
					t.Fatalf("H=%d mll(%s) nedo.LoadMLL vs eosruntime.ReadWeightFile bit mismatch at %d", latentDim, tc.dtype, i)
				}
			}

			// Verify tamper detection via BLAKE3 digest verification.
			tampered := bytes.Clone(raw)
			tampered[len(tampered)-1] ^= 0xff
			if _, err := nedo.LoadMLLBytes(tampered); err == nil {
				t.Fatalf("H=%d mll(%s) failed to reject tampered bytes", latentDim, tc.dtype)
			}
		}

		// Verify real storage compression for fp16 (~2x) and q8 (~3.5-4x for H=96).
		if mllSizes["fp16"] >= mllSizes["fp32"] {
			t.Fatalf("H=%d expected fp16 (%d B) < fp32 (%d B)", latentDim, mllSizes["fp16"], mllSizes["fp32"])
		}
		if mllSizes["q8"] >= mllSizes["fp16"] {
			t.Fatalf("H=%d expected q8 (%d B) < fp16 (%d B)", latentDim, mllSizes["q8"], mllSizes["fp16"])
		}
		if latentDim == 96 {
			ratio := float64(mllSizes["fp32"]) / float64(mllSizes["q8"])
			if ratio < 3.0 {
				t.Fatalf("H=96 q8 compression ratio = %.2fx (fp32=%d, q8=%d), want >= 3.0x", ratio, mllSizes["fp32"], mllSizes["q8"])
			}
		}
	}
}

func TestEndToEndCloth16x16MultiIterationAndGoldenJSON(t *testing.T) {
	const rows, cols = 16, 16
	const n = rows * cols // 256 vertices
	rowPtr, colIdx := buildClothGridCSR(rows, cols)

	cfg := nedo.DefaultConfig(96)
	w, err := nedo.NewDeterministicWeights(cfg, 2026)
	if err != nil {
		t.Fatal(err)
	}

	runTrajectory := func() ([]float32, float32, nedo.GoldenVector) {
		state, err := nedo.NewHistoryState(n, cfg)
		if err != nil {
			t.Fatal(err)
		}
		var lastDX []float32
		var golden nedo.GoldenVector
		for iter := 0; iter < 6; iter++ {
			g := syntheticGrad(n, iter)
			if iter == 5 {
				golden, err = w.BuildGoldenVector(g, state.GradHist, state.DXHist, state.Scale, rowPtr, colIdx)
				if err != nil {
					t.Fatal(err)
				}
			}
			dxPred, err := w.StepCPU(state, g, rowPtr, colIdx)
			if err != nil {
				t.Fatalf("iter %d StepCPU: %v", iter, err)
			}
			if len(dxPred) != 3*n {
				t.Fatalf("iter %d dxPred len = %d, want %d", iter, len(dxPred), 3*n)
			}
			for k, v := range dxPred {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					t.Fatalf("iter %d dxPred[%d] non-finite: %v", iter, k, v)
				}
			}

			// Simulate DAT truncation on odd iterations (truncate to 50% step).
			dxActual := append([]float32(nil), dxPred...)
			scaleBeforeDAT := state.Scale
			if iter%2 == 1 {
				for k := range dxActual {
					dxActual[k] *= 0.5
				}
			}
			if err := state.UpdateAfterTruncation(g, dxPred, dxActual); err != nil {
				t.Fatalf("iter %d UpdateAfterTruncation: %v", iter, err)
			}
			if iter%2 == 1 {
				// DAT must shrink scale by ~0.5x.
				wantScale := scaleBeforeDAT * 0.5
				if diff := math.Abs(float64(state.Scale-wantScale)) / math.Max(float64(wantScale), 1e-12); diff > 1e-3 {
					t.Fatalf("iter %d DAT scale = %g, want ~%g (rel diff %g)", iter, state.Scale, wantScale, diff)
				}
			}
			if math.IsNaN(float64(state.Scale)) || state.Scale < nedo.DefaultScaleMin || state.Scale > nedo.DefaultScaleMax {
				t.Fatalf("iter %d invalid scale %v", iter, state.Scale)
			}
			lastDX = dxPred
		}
		return lastDX, state.Scale, golden
	}

	dx1, s1, golden := runTrajectory()
	dx2, s2, _ := runTrajectory()

	// Exact bit-for-bit determinism across runs.
	if math.Float32bits(s1) != math.Float32bits(s2) {
		t.Fatalf("scale nondeterminism: %v vs %v", s1, s2)
	}
	for i := range dx1 {
		if math.Float32bits(dx1[i]) != math.Float32bits(dx2[i]) {
			t.Fatalf("dx nondeterminism at %d: %v vs %v", i, dx1[i], dx2[i])
		}
	}

	// Golden JSON serialization round-trip.
	goldenPath := filepath.Join(t.TempDir(), "golden_cloth16x16.json")
	if err := nedo.SaveGoldenVector(goldenPath, golden); err != nil {
		t.Fatalf("SaveGoldenVector: %v", err)
	}
	loadedGolden, err := nedo.LoadGoldenVector(goldenPath)
	if err != nil {
		t.Fatalf("LoadGoldenVector: %v", err)
	}
	rep, err := w.VerifyGoldenVector(loadedGolden, 1e-6)
	if err != nil {
		t.Fatalf("VerifyGoldenVector failed: %v (report=%+v)", err, rep)
	}
}

func TestDegreeZeroVertexAndDATClipBounds(t *testing.T) {
	cfg := nedo.DefaultConfig(32)
	w, err := nedo.NewDeterministicWeights(cfg, 7)
	if err != nil {
		t.Fatal(err)
	}
	// Graph with 3 vertices: vertex 0 isolated (deg=0), vertices 1<->2 connected.
	rowPtr := []uint32{0, 0, 1, 2}
	colIdx := []uint32{2, 1}
	state, err := nedo.NewHistoryState(3, cfg)
	if err != nil {
		t.Fatal(err)
	}
	grad := []float32{0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8, 0.9}
	dx, err := w.StepCPU(state, grad, rowPtr, colIdx)
	if err != nil {
		t.Fatalf("StepCPU with degree-0 vertex failed: %v", err)
	}
	for i, v := range dx {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("dx[%d] non-finite: %v", i, v)
		}
	}

	// Verify DAT lower clip (0.1x) on extreme truncation.
	sBefore := state.Scale
	zeroActual := make([]float32, len(dx))
	if err := state.UpdateAfterTruncation(grad, dx, zeroActual); err != nil {
		t.Fatal(err)
	}
	wantLower := sBefore * 0.1
	if math.Abs(float64(state.Scale-wantLower)) > 1e-9 {
		t.Fatalf("DAT lower clip: got %g, want %g", state.Scale, wantLower)
	}

	// Verify DAT upper clip (1.0x) when actual exceeds pred.
	sBefore = state.Scale
	bigActual := make([]float32, len(dx))
	for i, v := range dx {
		bigActual[i] = v * 5.0
	}
	if err := state.UpdateAfterTruncation(grad, dx, bigActual); err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(state.Scale-sBefore)) > 1e-9 {
		t.Fatalf("DAT upper clip: got %g, want %g", state.Scale, sBefore)
	}
}

func TestNeDOV2RoundTripAndCPUForward(t *testing.T) {
	parsedV2, err := nedo.ParseConfigJSON([]byte(`{"arch":"nedo_v2","latent_dim":32}`))
	if err != nil {
		t.Fatalf("ParseConfigJSON nedo_v2: %v", err)
	}
	if parsedV2.Arch != nedo.ArchV2 || parsedV2.KHis != 4 || parsedV2.InputDim != 27 ||
		parsedV2.NumAggLayers != 2 || !parsedV2.LaplacianAgg || !parsedV2.LocalScale {
		t.Fatalf("unexpected parsed nedo_v2 defaults: %+v", parsedV2)
	}

	dir := t.TempDir()
	rowPtr, colIdx := buildClothGridCSR(8, 8)
	const n = 64

	for _, latentDim := range []int{32, 96} {
		suffix := "32"
		if latentDim == 96 {
			suffix = "96"
		}
		cfg := nedo.DefaultConfigV2(latentDim)
		if err := cfg.Validate(); err != nil {
			t.Fatalf("DefaultConfigV2(%d).Validate(): %v", latentDim, err)
		}
		if !cfg.IsV2() || cfg.EffectiveAggLayers() != 2 || cfg.AggInputDim() != 2*latentDim || cfg.DirOutDim() != 4 {
			t.Fatalf("unexpected nedo_v2 helpers for H=%d: %+v", latentDim, cfg)
		}
		specs := cfg.TensorSpecs()
		if len(specs) != 28 {
			t.Fatalf("H=%d nedo_v2 tensor count = %d, want 28", latentDim, len(specs))
		}
		wantByName := map[string][]int{
			"agg.w1":          {4 * latentDim, 2 * latentDim},
			"agg.1.w1":        {4 * latentDim, 2 * latentDim},
			"agg.1.ln.weight": {2 * latentDim},
			"dir.w2":          {4, latentDim},
			"dir.b2":          {4},
		}
		for _, spec := range specs {
			want, ok := wantByName[spec.Name]
			if !ok {
				continue
			}
			if len(spec.Shape) != len(want) {
				t.Fatalf("H=%d tensor %q shape %v, want %v", latentDim, spec.Name, spec.Shape, want)
			}
			for i := range want {
				if spec.Shape[i] != want[i] {
					t.Fatalf("H=%d tensor %q shape %v, want %v", latentDim, spec.Name, spec.Shape, want)
				}
			}
		}

		orig, err := nedo.NewDeterministicWeights(cfg, uint64(700+latentDim))
		if err != nil {
			t.Fatalf("NewDeterministicWeights nedo_v2(H=%d): %v", latentDim, err)
		}
		flat, offs, err := orig.PackFlatWeights()
		if err != nil {
			t.Fatalf("PackFlatWeights nedo_v2(H=%d): %v", latentDim, err)
		}
		if len(flat) != cfg.ParamCount() || int(offs.TotalElements) != cfg.ParamCount() {
			t.Fatalf("H=%d flat len=%d total=%d want %d", latentDim, len(flat), offs.TotalElements, cfg.ParamCount())
		}
		if len(offs.ExtraAgg) != 1 {
			t.Fatalf("H=%d ExtraAgg offsets = %d, want 1", latentDim, len(offs.ExtraAgg))
		}
		if offs.ExtraAgg[0].LNWeight != offs.AggB2+uint32(latentDim) {
			t.Fatalf("H=%d extra agg offset = %d, want after agg.b2 (%d)", latentDim, offs.ExtraAgg[0].LNWeight, offs.AggB2)
		}
		if offs.DirLNWeight != offs.ExtraAgg[0].B2+uint32(latentDim) {
			t.Fatalf("H=%d dir offset = %d, want after extra agg (%d)", latentDim, offs.DirLNWeight, offs.ExtraAgg[0].B2)
		}
		if int(offs.ScaleB2) != cfg.ParamCount()-1 {
			t.Fatalf("H=%d ScaleB2 offset = %d, want %d", latentDim, offs.ScaleB2, cfg.ParamCount()-1)
		}

		clone := orig.Clone()
		if len(clone.ExtraAgg) != 1 || len(clone.ExtraAgg[0].W1) != len(orig.ExtraAgg[0].W1) {
			t.Fatalf("H=%d clone ExtraAgg mismatch", latentDim)
		}
		wantW1 := orig.ExtraAgg[0].W1[0]
		clone.ExtraAgg[0].W1[0] += 1
		if orig.ExtraAgg[0].W1[0] != wantW1 {
			t.Fatalf("H=%d clone shares ExtraAgg storage with original", latentDim)
		}

		if allocs := testing.AllocsPerRun(50, func() { _ = orig.Validate() }); allocs != 0 {
			t.Fatalf("H=%d Validate() allocations = %v, want 0", latentDim, allocs)
		}

		st, err := nedo.NewHistoryState(n, cfg)
		if err != nil {
			t.Fatal(err)
		}
		for iter := 0; iter < 2; iter++ {
			g := syntheticGrad(n, iter)
			dx, err := orig.StepCPU(st, g, rowPtr, colIdx)
			if err != nil {
				t.Fatalf("H=%d StepCPU iter %d: %v", latentDim, iter, err)
			}
			for i, v := range dx {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					t.Fatalf("H=%d StepCPU dx[%d] non-finite: %v", latentDim, i, v)
				}
			}
			if err := st.UpdateAfterTruncation(g, dx, dx); err != nil {
				t.Fatal(err)
			}
		}
		probe := syntheticGrad(n, 2)
		res1, err := orig.ForwardCPU(probe, st.GradHist, st.DXHist, st.Scale, rowPtr, colIdx)
		if err != nil {
			t.Fatalf("H=%d ForwardCPU: %v", latentDim, err)
		}
		res2, err := orig.ForwardCPU(probe, st.GradHist, st.DXHist, st.Scale, rowPtr, colIdx)
		if err != nil {
			t.Fatalf("H=%d ForwardCPU repeat: %v", latentDim, err)
		}
		if len(res1.DXPred) != 3*n || math.Float32bits(res1.ScaleNew) != math.Float32bits(res2.ScaleNew) {
			t.Fatalf("H=%d ForwardCPU nondeterministic scale", latentDim)
		}
		for i := range res1.DXPred {
			if math.Float32bits(res1.DXPred[i]) != math.Float32bits(res2.DXPred[i]) {
				t.Fatalf("H=%d ForwardCPU nondeterministic dx at %d", latentDim, i)
			}
		}
		golden, err := orig.BuildGoldenVector(probe, st.GradHist, st.DXHist, st.Scale, rowPtr, colIdx)
		if err != nil {
			t.Fatal(err)
		}

		for _, tc := range []struct {
			dtype string
			tol   float32
		}{{"F32", 1e-7}, {"F16", 5e-4}} {
			stPath := filepath.Join(dir, "nedo_v2_"+suffix+"_"+tc.dtype+".safetensors")
			if err := orig.SaveSafetensors(stPath, tc.dtype); err != nil {
				t.Fatalf("H=%d SaveSafetensors(%s): %v", latentDim, tc.dtype, err)
			}
			loaded, err := nedo.LoadSafetensors(stPath, nil)
			if err != nil {
				t.Fatalf("H=%d LoadSafetensors(%s): %v", latentDim, tc.dtype, err)
			}
			lc := loaded.Config
			if lc.Arch != nedo.ArchV2 || lc.LatentDim != latentDim || lc.KHis != 4 || lc.InputDim != 27 ||
				lc.NumAggLayers != 2 || !lc.LaplacianAgg || !lc.LocalScale {
				t.Fatalf("H=%d inferred nedo_v2 config mismatch: %+v", latentDim, lc)
			}
			if tc.dtype == "F32" {
				gotFlat, _, err := loaded.PackFlatWeights()
				if err != nil {
					t.Fatal(err)
				}
				for i := range flat {
					if math.Float32bits(flat[i]) != math.Float32bits(gotFlat[i]) {
						t.Fatalf("H=%d F32 safetensors bit mismatch at %d", latentDim, i)
					}
				}
			}
			if rep, err := loaded.VerifyGoldenVector(golden, tc.tol); err != nil {
				t.Fatalf("H=%d safetensors(%s) golden parity failed: %v (report=%+v)", latentDim, tc.dtype, err, rep)
			}
		}

		for _, tc := range []struct {
			dtype string
			tol   float32
		}{{"fp16", 5e-4}, {"q8", 2e-3}} {
			mllPath := filepath.Join(dir, "nedo_v2_"+suffix+"_"+tc.dtype+".mll")
			if err := orig.SaveMLL(mllPath, tc.dtype); err != nil {
				t.Fatalf("H=%d SaveMLL(%s): %v", latentDim, tc.dtype, err)
			}
			raw, err := os.ReadFile(mllPath)
			if err != nil {
				t.Fatal(err)
			}
			info, err := nedo.InspectMLLBytes(raw)
			if err != nil {
				t.Fatalf("H=%d InspectMLLBytes(%s): %v", latentDim, tc.dtype, err)
			}
			if info.Config.Arch != nedo.ArchV2 || info.Config.NumAggLayers != 2 || !info.Config.LaplacianAgg || !info.Config.LocalScale ||
				info.ParamCount != cfg.ParamCount() || info.TensorCount != len(specs) || info.ByteSize != len(raw) {
				t.Fatalf("H=%d MLL info mismatch (%s): %+v", latentDim, tc.dtype, info)
			}
			reloaded, err := nedo.LoadMLL(mllPath)
			if err != nil {
				t.Fatalf("H=%d LoadMLL(%s): %v", latentDim, tc.dtype, err)
			}
			if rep, err := reloaded.VerifyGoldenVector(golden, tc.tol); err != nil {
				t.Fatalf("H=%d mll(%s) golden parity failed: %v (report=%+v)", latentDim, tc.dtype, err, rep)
			}
		}
	}

	// Variant with false nedo_v2 options and three aggregation layers must
	// also round-trip through MLL (false booleans are omitted in XNDO JSON).
	vcfg := nedo.DefaultConfigV2(32)
	vcfg.NumAggLayers = 3
	vcfg.LaplacianAgg = false
	vcfg.LocalScale = false
	vw, err := nedo.NewDeterministicWeights(vcfg, 99)
	if err != nil {
		t.Fatalf("variant NewDeterministicWeights: %v", err)
	}
	vraw, err := vw.EncodeMLL("fp16")
	if err != nil {
		t.Fatalf("variant EncodeMLL: %v", err)
	}
	vinfo, err := nedo.InspectMLLBytes(vraw)
	if err != nil {
		t.Fatalf("variant InspectMLLBytes: %v", err)
	}
	if vinfo.Config.NumAggLayers != 3 || vinfo.Config.LaplacianAgg || vinfo.Config.LocalScale || vinfo.TensorCount != 34 {
		t.Fatalf("variant MLL info mismatch: %+v", vinfo)
	}
	vloaded, err := nedo.LoadMLLBytes(vraw)
	if err != nil {
		t.Fatalf("variant LoadMLLBytes: %v", err)
	}
	vst, err := nedo.NewHistoryState(n, vcfg)
	if err != nil {
		t.Fatal(err)
	}
	vgolden, err := vw.BuildGoldenVector(syntheticGrad(n, 0), vst.GradHist, vst.DXHist, vst.Scale, rowPtr, colIdx)
	if err != nil {
		t.Fatal(err)
	}
	if rep, err := vloaded.VerifyGoldenVector(vgolden, 5e-4); err != nil {
		t.Fatalf("variant mll golden parity failed: %v (report=%+v)", err, rep)
	}
}

func TestNeDOV3RoundTripAndCPUForward(t *testing.T) {
	parsedV3, err := nedo.ParseConfigJSON([]byte(`{"arch":"nedo_v3","latent_dim":32}`))
	if err != nil {
		t.Fatalf("ParseConfigJSON nedo_v3: %v", err)
	}
	if parsedV3.Arch != nedo.ArchV3 || !parsedV3.IsV3() || parsedV3.KHis != 4 || parsedV3.InputDim != 27 ||
		parsedV3.NumAggLayers != 3 || !parsedV3.LaplacianAgg || !parsedV3.GlobalContext || !parsedV3.LocalScale ||
		parsedV3.LocalScaleMax != nedo.DefaultLocalScaleMaxV3 || parsedV3.EffectiveLocalScaleMax() != 4.0 {
		t.Fatalf("unexpected parsed nedo_v3 defaults: %+v", parsedV3)
	}
	if nedo.DefaultConfigV2(32).EffectiveLocalScaleMax() != nedo.DefaultLocalScaleMax {
		t.Fatalf("nedo_v2 EffectiveLocalScaleMax = %v, want %v", nedo.DefaultConfigV2(32).EffectiveLocalScaleMax(), nedo.DefaultLocalScaleMax)
	}
	custom := nedo.DefaultConfigV3(32)
	custom.LocalScaleMax = 2.5
	if custom.EffectiveLocalScaleMax() != 2.5 {
		t.Fatalf("custom EffectiveLocalScaleMax = %v, want 2.5", custom.EffectiveLocalScaleMax())
	}
	zeroMax := nedo.DefaultConfigV3(32)
	zeroMax.LocalScaleMax = 0
	if zeroMax.EffectiveLocalScaleMax() != nedo.DefaultLocalScaleMaxV3 {
		t.Fatalf("zero LocalScaleMax EffectiveLocalScaleMax = %v, want %v", zeroMax.EffectiveLocalScaleMax(), nedo.DefaultLocalScaleMaxV3)
	}
	badV1 := nedo.DefaultConfig(32)
	badV1.GlobalContext = true
	if err := badV1.Validate(); err == nil {
		t.Fatalf("nedo_v1 with global_context must fail validation: %+v", badV1)
	}
	badMax := nedo.DefaultConfigV3(32)
	badMax.LocalScaleMax = 9
	if err := badMax.Validate(); err == nil {
		t.Fatalf("local_scale_max 9 must fail validation")
	}
	badNaN := nedo.DefaultConfigV3(32)
	badNaN.LocalScaleMax = float32(math.NaN())
	if err := badNaN.Validate(); err == nil {
		t.Fatalf("local_scale_max NaN must fail validation")
	}
	badNeg := nedo.DefaultConfigV3(32)
	badNeg.LocalScaleMax = -0.5
	if err := badNeg.Validate(); err == nil {
		t.Fatalf("local_scale_max -0.5 must fail validation")
	}

	dir := t.TempDir()
	rowPtr, colIdx := buildClothGridCSR(8, 8)
	const n = 64

	cfg := nedo.DefaultConfigV3(32)
	if err := cfg.Validate(); err != nil {
		t.Fatalf("DefaultConfigV3(32).Validate(): %v", err)
	}
	if cfg.AggInputDim() != 3*32 || cfg.DirOutDim() != 4 || cfg.EffectiveAggLayers() != 3 {
		t.Fatalf("unexpected nedo_v3 helpers: %+v aggIn=%d dirOut=%d layers=%d", cfg, cfg.AggInputDim(), cfg.DirOutDim(), cfg.EffectiveAggLayers())
	}
	specs := cfg.TensorSpecs()
	if len(specs) != 34 {
		t.Fatalf("nedo_v3 tensor count = %d, want 34", len(specs))
	}
	wantByName := map[string][]int{
		"agg.w1":          {4 * 32, 3 * 32},
		"agg.1.w1":        {4 * 32, 3 * 32},
		"agg.2.w1":        {4 * 32, 3 * 32},
		"agg.2.ln.weight": {3 * 32},
		"dir.w2":          {4, 32},
		"dir.b2":          {4},
	}
	for _, spec := range specs {
		want, ok := wantByName[spec.Name]
		if !ok {
			continue
		}
		if len(spec.Shape) != len(want) {
			t.Fatalf("tensor %q shape %v, want %v", spec.Name, spec.Shape, want)
		}
		for i := range want {
			if spec.Shape[i] != want[i] {
				t.Fatalf("tensor %q shape %v, want %v", spec.Name, spec.Shape, want)
			}
		}
	}

	orig, err := nedo.NewDeterministicWeights(cfg, 9032)
	if err != nil {
		t.Fatalf("NewDeterministicWeights nedo_v3: %v", err)
	}
	flat, offs, err := orig.PackFlatWeights()
	if err != nil {
		t.Fatalf("PackFlatWeights nedo_v3: %v", err)
	}
	if len(flat) != cfg.ParamCount() || int(offs.TotalElements) != cfg.ParamCount() {
		t.Fatalf("flat len=%d total=%d want %d", len(flat), offs.TotalElements, cfg.ParamCount())
	}
	if len(offs.ExtraAgg) != 2 || int(offs.ScaleB2) != cfg.ParamCount()-1 {
		t.Fatalf("nedo_v3 offsets ExtraAgg=%d ScaleB2=%d want 2/%d", len(offs.ExtraAgg), offs.ScaleB2, cfg.ParamCount()-1)
	}
	clone := orig.Clone()
	if len(clone.ExtraAgg) != 2 {
		t.Fatalf("clone ExtraAgg = %d, want 2", len(clone.ExtraAgg))
	}
	wantW1 := orig.ExtraAgg[1].W1[0]
	clone.ExtraAgg[1].W1[0] += 1
	if orig.ExtraAgg[1].W1[0] != wantW1 {
		t.Fatalf("clone shares ExtraAgg storage with original")
	}
	// StepCPUInto (unexported, sim-owned workspace) calls Validate on every
	// step and reuses ws.vBar for the global mean; Validate is its
	// allocation-checked hot-path proxy here.
	if allocs := testing.AllocsPerRun(50, func() { _ = orig.Validate() }); allocs != 0 {
		t.Fatalf("Validate() allocations = %v, want 0 (StepCPUInto hot path)", allocs)
	}

	st, err := nedo.NewHistoryState(n, cfg)
	if err != nil {
		t.Fatal(err)
	}
	for iter := 0; iter < 2; iter++ {
		g := syntheticGrad(n, iter)
		dx, err := orig.StepCPU(st, g, rowPtr, colIdx)
		if err != nil {
			t.Fatalf("StepCPU iter %d: %v", iter, err)
		}
		for i, v := range dx {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("StepCPU dx[%d] non-finite: %v", i, v)
			}
		}
		if err := st.UpdateAfterTruncation(g, dx, dx); err != nil {
			t.Fatal(err)
		}
	}
	probe := syntheticGrad(n, 2)
	res1, err := orig.ForwardCPU(probe, st.GradHist, st.DXHist, st.Scale, rowPtr, colIdx)
	if err != nil {
		t.Fatalf("ForwardCPU: %v", err)
	}
	res2, err := orig.ForwardCPU(probe, st.GradHist, st.DXHist, st.Scale, rowPtr, colIdx)
	if err != nil {
		t.Fatalf("ForwardCPU repeat: %v", err)
	}
	for i := range res1.DXPred {
		if math.Float32bits(res1.DXPred[i]) != math.Float32bits(res2.DXPred[i]) {
			t.Fatalf("ForwardCPU nondeterministic dx at %d", i)
		}
	}
	golden, err := orig.BuildGoldenVector(probe, st.GradHist, st.DXHist, st.Scale, rowPtr, colIdx)
	if err != nil {
		t.Fatal(err)
	}

	assertV3 := func(stage string, lc nedo.Config) {
		t.Helper()
		if lc.Arch != nedo.ArchV3 || lc.LatentDim != 32 || lc.KHis != 4 || lc.InputDim != 27 ||
			lc.NumAggLayers != 3 || !lc.LaplacianAgg || !lc.GlobalContext || !lc.LocalScale ||
			lc.LocalScaleMax != nedo.DefaultLocalScaleMaxV3 {
			t.Fatalf("%s inferred nedo_v3 config mismatch: %+v", stage, lc)
		}
	}

	for _, tc := range []struct {
		dtype string
		tol   float32
	}{{"F32", 1e-7}, {"F16", 1e-3}} {
		stPath := filepath.Join(dir, "nedo_v3_"+tc.dtype+".safetensors")
		if err := orig.SaveSafetensors(stPath, tc.dtype); err != nil {
			t.Fatalf("SaveSafetensors(%s): %v", tc.dtype, err)
		}
		loaded, err := nedo.LoadSafetensors(stPath, nil)
		if err != nil {
			t.Fatalf("LoadSafetensors(%s): %v", tc.dtype, err)
		}
		assertV3("safetensors "+tc.dtype, loaded.Config)
		if tc.dtype == "F32" {
			gotFlat, _, err := loaded.PackFlatWeights()
			if err != nil {
				t.Fatal(err)
			}
			for i := range flat {
				if math.Float32bits(flat[i]) != math.Float32bits(gotFlat[i]) {
					t.Fatalf("F32 safetensors bit mismatch at %d", i)
				}
			}
		}
		if rep, err := loaded.VerifyGoldenVector(golden, tc.tol); err != nil {
			t.Fatalf("safetensors(%s) golden parity failed: %v (report=%+v)", tc.dtype, err, rep)
		}
	}

	for _, tc := range []struct {
		dtype string
		tol   float32
	}{{"fp16", 1e-3}, {"q8", 5e-3}} {
		mllPath := filepath.Join(dir, "nedo_v3_"+tc.dtype+".mll")
		if err := orig.SaveMLL(mllPath, tc.dtype); err != nil {
			t.Fatalf("SaveMLL(%s): %v", tc.dtype, err)
		}
		raw, err := os.ReadFile(mllPath)
		if err != nil {
			t.Fatal(err)
		}
		info, err := nedo.InspectMLLBytes(raw)
		if err != nil {
			t.Fatalf("InspectMLLBytes(%s): %v", tc.dtype, err)
		}
		assertV3("mll "+tc.dtype, info.Config)
		if info.ParamCount != cfg.ParamCount() || info.TensorCount != len(specs) || info.ByteSize != len(raw) {
			t.Fatalf("MLL info mismatch (%s): %+v", tc.dtype, info)
		}
		reloaded, err := nedo.LoadMLL(mllPath)
		if err != nil {
			t.Fatalf("LoadMLL(%s): %v", tc.dtype, err)
		}
		assertV3("mll loaded "+tc.dtype, reloaded.Config)
		if rep, err := reloaded.VerifyGoldenVector(golden, tc.tol); err != nil {
			t.Fatalf("mll(%s) golden parity failed: %v (report=%+v)", tc.dtype, err, rep)
		}
	}

	// Variant: global-only (no laplacian) is 2*H wide; safetensors
	// metadata must disambiguate it from laplacian-only.
	gcfg := nedo.DefaultConfigV3(32)
	gcfg.LaplacianAgg = false
	if gcfg.AggInputDim() != 2*32 {
		t.Fatalf("global-only AggInputDim = %d, want %d", gcfg.AggInputDim(), 2*32)
	}
	gw, err := nedo.NewDeterministicWeights(gcfg, 77)
	if err != nil {
		t.Fatalf("global-only NewDeterministicWeights: %v", err)
	}
	gstPath := filepath.Join(dir, "nedo_v3_global_only.safetensors")
	if err := gw.SaveSafetensors(gstPath, "F32"); err != nil {
		t.Fatalf("global-only SaveSafetensors: %v", err)
	}
	gloaded, err := nedo.LoadSafetensors(gstPath, nil)
	if err != nil {
		t.Fatalf("global-only LoadSafetensors: %v", err)
	}
	if gloaded.Config.Arch != nedo.ArchV3 || gloaded.Config.LaplacianAgg || !gloaded.Config.GlobalContext {
		t.Fatalf("global-only safetensors config mismatch: %+v", gloaded.Config)
	}
	graw, err := gw.EncodeMLL("fp16")
	if err != nil {
		t.Fatalf("global-only EncodeMLL: %v", err)
	}
	ginfo, err := nedo.InspectMLLBytes(graw)
	if err != nil {
		t.Fatalf("global-only InspectMLLBytes: %v", err)
	}
	if ginfo.Config.LaplacianAgg || !ginfo.Config.GlobalContext || ginfo.Config.LocalScaleMax != nedo.DefaultLocalScaleMaxV3 {
		t.Fatalf("global-only MLL info mismatch: %+v", ginfo.Config)
	}
	gmll, err := nedo.LoadMLLBytes(graw)
	if err != nil {
		t.Fatalf("global-only LoadMLLBytes: %v", err)
	}
	gmst, err := nedo.NewHistoryState(n, gcfg)
	if err != nil {
		t.Fatal(err)
	}
	ggolden, err := gw.BuildGoldenVector(probe, gmst.GradHist, gmst.DXHist, gmst.Scale, rowPtr, colIdx)
	if err != nil {
		t.Fatal(err)
	}
	if rep, err := gmll.VerifyGoldenVector(ggolden, 1e-3); err != nil {
		t.Fatalf("global-only mll golden parity failed: %v (report=%+v)", err, rep)
	}

	// Variant: laplacian-only (no global context), 2*H wide via MLL.
	lcfg := nedo.DefaultConfigV3(32)
	lcfg.GlobalContext = false
	lw, err := nedo.NewDeterministicWeights(lcfg, 78)
	if err != nil {
		t.Fatalf("laplacian-only NewDeterministicWeights: %v", err)
	}
	lraw, err := lw.EncodeMLL("fp16")
	if err != nil {
		t.Fatalf("laplacian-only EncodeMLL: %v", err)
	}
	linfo, err := nedo.InspectMLLBytes(lraw)
	if err != nil {
		t.Fatalf("laplacian-only InspectMLLBytes: %v", err)
	}
	if !linfo.Config.LaplacianAgg || linfo.Config.GlobalContext {
		t.Fatalf("laplacian-only MLL info mismatch: %+v", linfo.Config)
	}
	lmll, err := nedo.LoadMLLBytes(lraw)
	if err != nil {
		t.Fatalf("laplacian-only LoadMLLBytes: %v", err)
	}
	lst, err := nedo.NewHistoryState(n, lcfg)
	if err != nil {
		t.Fatal(err)
	}
	lgolden, err := lw.BuildGoldenVector(probe, lst.GradHist, lst.DXHist, lst.Scale, rowPtr, colIdx)
	if err != nil {
		t.Fatal(err)
	}
	if rep, err := lmll.VerifyGoldenVector(lgolden, 1e-3); err != nil {
		t.Fatalf("laplacian-only mll golden parity failed: %v (report=%+v)", err, rep)
	}

	// GlobalContext couples disconnected components: component B's
	// vertices have no edges to A and zero gradient/history in both
	// runs, so only the mesh-wide mean in the aggregation blocks
	// (isolated here by normalizing out the global scale head) can
	// move B.
	{
		const n2 = 8
		rp := []uint32{0, 1, 3, 5, 6, 7, 9, 11, 12}
		ci := []uint32{1, 0, 2, 1, 3, 2, 5, 4, 6, 5, 7, 6}
		hist := make([]float32, cfg.KHis*3*n2)
		gradZero := make([]float32, 3*n2)
		gradA := make([]float32, 3*n2)
		for i := 0; i < 4; i++ {
			gradA[3*i+0] = 0.4 * float32(i+1)
			gradA[3*i+1] = -0.3 * float32(i+1)
			gradA[3*i+2] = 0.25 * float32(i+1)
		}
		resZero, err := orig.ForwardCPU(gradZero, hist, hist, cfg.ScaleInit, rp, ci)
		if err != nil {
			t.Fatalf("coupling ForwardCPU zero: %v", err)
		}
		resA, err := orig.ForwardCPU(gradA, hist, hist, cfg.ScaleInit, rp, ci)
		if err != nil {
			t.Fatalf("coupling ForwardCPU A: %v", err)
		}
		maxDiff := float32(0)
		for v := 4; v < n2; v++ {
			for c := 0; c < 3; c++ {
				idx := 3*v + c
				a := resA.DXPred[idx] / resA.ScaleNew
				b := resZero.DXPred[idx] / resZero.ScaleNew
				d := float32(math.Abs(float64(a - b)))
				if d > maxDiff {
					maxDiff = d
				}
			}
		}
		if maxDiff < 1e-6 {
			t.Fatalf("GlobalContext did not couple disconnected component B: normalized max diff = %v (resZero.ScaleNew=%v resA.ScaleNew=%v)", maxDiff, resZero.ScaleNew, resA.ScaleNew)
		}
	}
}

func TestNeDOV4RoundTripScaleInvarianceAndCPUForward(t *testing.T) {
	parsedV4, err := nedo.ParseConfigJSON([]byte(`{"arch":"nedo_v4","latent_dim":32}`))
	if err != nil {
		t.Fatalf("ParseConfigJSON nedo_v4: %v", err)
	}
	if parsedV4.Arch != nedo.ArchV4 || !parsedV4.IsV4() || parsedV4.KHis != 4 || parsedV4.InputDim != 31 ||
		parsedV4.NumAggLayers != 4 || !parsedV4.LaplacianAgg || !parsedV4.GlobalContext || !parsedV4.LocalScale ||
		!parsedV4.CurvaturePrecond || !parsedV4.EdgeWeightAgg || !parsedV4.ResidualSkip ||
		parsedV4.LocalScaleMax != 4.0 || parsedV4.EffectiveLocalScaleMax() != 4.0 ||
		parsedV4.ScaleInit != 0.25 || parsedV4.ScaleMin != 1e-4 || parsedV4.ScaleMax != 2.0 || parsedV4.MaxLogScaleDelta != 0.5 {
		t.Fatalf("unexpected parsed nedo_v4 defaults: %+v", parsedV4)
	}
	if nedo.DefaultConfigV4(0).LatentDim != nedo.DefaultLatentDim {
		t.Fatalf("DefaultConfigV4(0) latent = %d, want %d", nedo.DefaultConfigV4(0).LatentDim, nedo.DefaultLatentDim)
	}
	badResidual := nedo.DefaultConfigV4(32)
	badResidual.LocalScale = false
	if err := badResidual.Validate(); err == nil {
		t.Fatalf("nedo_v4 residual_skip without local_scale must fail validation")
	}
	badV1 := nedo.DefaultConfig(32)
	badV1.CurvaturePrecond = true
	if err := badV1.Validate(); err == nil {
		t.Fatalf("nedo_v1 with curvature_precond must fail validation")
	}
	badInput := nedo.DefaultConfigV4(32)
	badInput.InputDim = 27
	if err := badInput.Validate(); err == nil {
		t.Fatalf("nedo_v4 curvature config with input_dim 27 must fail validation")
	}

	dir := t.TempDir()
	rowPtr, colIdx := buildClothGridCSR(8, 8)
	const n = 64

	cfg := nedo.DefaultConfigV4(32)
	if err := cfg.Validate(); err != nil {
		t.Fatalf("DefaultConfigV4(32).Validate(): %v", err)
	}
	if cfg.AggInputDim() != 3*32 || cfg.DirOutDim() != 5 || cfg.EffectiveAggLayers() != 4 {
		t.Fatalf("unexpected nedo_v4 helpers: %+v aggIn=%d dirOut=%d layers=%d", cfg, cfg.AggInputDim(), cfg.DirOutDim(), cfg.EffectiveAggLayers())
	}
	specs := cfg.TensorSpecs()
	if len(specs) != 40 {
		t.Fatalf("nedo_v4 tensor count = %d, want 40", len(specs))
	}
	wantByName := map[string][]int{
		"enc.w1": {32, 31},
		"agg.w1": {4 * 32, 3 * 32},
		"agg.3.w1": {4 * 32, 3 * 32},
		"dir.w2": {5, 32},
		"dir.b2": {5},
	}
	for _, spec := range specs {
		want, ok := wantByName[spec.Name]
		if !ok {
			continue
		}
		if len(spec.Shape) != len(want) {
			t.Fatalf("tensor %q shape %v, want %v", spec.Name, spec.Shape, want)
		}
		for i := range want {
			if spec.Shape[i] != want[i] {
				t.Fatalf("tensor %q shape %v, want %v", spec.Name, spec.Shape, want)
			}
		}
	}

	orig, err := nedo.NewDeterministicWeights(cfg, 9044)
	if err != nil {
		t.Fatalf("NewDeterministicWeights nedo_v4: %v", err)
	}
	flat, offs, err := orig.PackFlatWeights()
	if err != nil {
		t.Fatalf("PackFlatWeights nedo_v4: %v", err)
	}
	if len(flat) != cfg.ParamCount() || int(offs.TotalElements) != cfg.ParamCount() {
		t.Fatalf("flat len=%d total=%d want %d", len(flat), offs.TotalElements, cfg.ParamCount())
	}
	if len(offs.ExtraAgg) != 3 || int(offs.ScaleB2) != cfg.ParamCount()-1 {
		t.Fatalf("nedo_v4 offsets ExtraAgg=%d ScaleB2=%d want 3/%d", len(offs.ExtraAgg), offs.ScaleB2, cfg.ParamCount()-1)
	}
	// StepCPUInto (unexported, sim-owned workspace) calls Validate on every
	// step; Validate is its allocation-checked hot-path proxy here. The
	// v4 scratch buffers (pCurr/logDiag/sqrtDiag) live in CPUWorkspace
	// and are reused by ensure once sized, keeping StepCPUInto zero-alloc.
	if allocs := testing.AllocsPerRun(50, func() { _ = orig.Validate() }); allocs != 0 {
		t.Fatalf("Validate() allocations = %v, want 0 (StepCPUInto hot path)", allocs)
	}

	diag := make([]float32, n)
	for i := range diag {
		diag[i] = 0.6 + 0.19*float32(i%9) + 0.01*float32(i%3)
	}
	st, err := nedo.NewHistoryState(n, cfg)
	if err != nil {
		t.Fatal(err)
	}
	st.DiagH = diag
	for iter := 0; iter < 2; iter++ {
		g := syntheticGrad(n, iter)
		dx, err := orig.StepCPU(st, g, rowPtr, colIdx)
		if err != nil {
			t.Fatalf("StepCPU iter %d: %v", iter, err)
		}
		for i, v := range dx {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("StepCPU dx[%d] non-finite: %v", i, v)
			}
		}
		if err := st.UpdateAfterTruncation(g, dx, dx); err != nil {
			t.Fatal(err)
		}
	}
	probe := syntheticGrad(n, 2)
	res1, err := orig.ForwardCPUWithDiagH(probe, st.GradHist, st.DXHist, st.Scale, rowPtr, colIdx, diag)
	if err != nil {
		t.Fatalf("ForwardCPUWithDiagH: %v", err)
	}
	res2, err := orig.ForwardCPUWithDiagH(probe, st.GradHist, st.DXHist, st.Scale, rowPtr, colIdx, diag)
	if err != nil {
		t.Fatalf("ForwardCPUWithDiagH repeat: %v", err)
	}
	for i := range res1.DXPred {
		if math.Float32bits(res1.DXPred[i]) != math.Float32bits(res2.DXPred[i]) {
			t.Fatalf("ForwardCPUWithDiagH nondeterministic dx at %d", i)
		}
	}
	if _, err := orig.ForwardCPUWithDiagH(probe, st.GradHist, st.DXHist, st.Scale, rowPtr, colIdx, diag[:n-1]); err == nil {
		t.Fatalf("ForwardCPUWithDiagH with short diagH must fail")
	}
	zeroRowPtr := make([]uint32, n+1)
	resZero, err := orig.ForwardCPUWithDiagH(probe, st.GradHist, st.DXHist, st.Scale, zeroRowPtr, nil, diag)
	if err != nil {
		t.Fatalf("ForwardCPUWithDiagH degree-zero: %v", err)
	}
	for i, v := range resZero.DXPred {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("degree-zero dx[%d] non-finite: %v", i, v)
		}
	}
	golden, err := orig.BuildGoldenVectorWithDiagH(probe, st.GradHist, st.DXHist, st.Scale, rowPtr, colIdx, diag)
	if err != nil {
		t.Fatal(err)
	}
	if len(golden.DiagH) != n {
		t.Fatalf("golden DiagH len = %d, want %d", len(golden.DiagH), n)
	}
	for i := range diag {
		if golden.DiagH[i] != diag[i] {
			t.Fatalf("golden DiagH[%d] = %v, want %v", i, golden.DiagH[i], diag[i])
		}
	}
	if rep, err := orig.VerifyGoldenVector(golden, 1e-7); err != nil {
		t.Fatalf("orig golden parity failed: %v (report=%+v)", err, rep)
	}
	// Exact 1e6x scale invariance: scaling gradients and diagH together
	// (dxHist and scalePrev unchanged) must reproduce dx within 1e-6
	// combined relative/abs tolerance.
	{
		const factor float32 = 1e6
		scaledGrad := make([]float32, len(probe))
		for i, v := range probe {
			scaledGrad[i] = v * factor
		}
		scaledHist := make([]float32, len(st.GradHist))
		for i, v := range st.GradHist {
			scaledHist[i] = v * factor
		}
		scaledDiag := make([]float32, n)
		for i, v := range diag {
			scaledDiag[i] = v * factor
		}
		scaled, err := orig.ForwardCPUWithDiagH(scaledGrad, scaledHist, st.DXHist, st.Scale, rowPtr, colIdx, scaledDiag)
		if err != nil {
			t.Fatalf("scaled ForwardCPUWithDiagH: %v", err)
		}
		var maxAbs float32
		for i, want := range res1.DXPred {
			diff := float32(math.Abs(float64(scaled.DXPred[i] - want)))
			tol := 1e-6 + 1e-6*float32(math.Abs(float64(want)))
			if diff > maxAbs {
				maxAbs = diff
			}
			if diff > tol {
				t.Fatalf("1e6x scale invariance dx[%d]: diff=%v want=%v got=%v tol=%v (maxAbs=%v)", i, diff, want, scaled.DXPred[i], tol, maxAbs)
			}
		}
		scaleDiff := float32(math.Abs(float64(scaled.ScaleNew - res1.ScaleNew)))
		if scaleDiff > 1e-6+1e-6*float32(math.Abs(float64(res1.ScaleNew))) {
			t.Fatalf("1e6x scale invariance ScaleNew: diff=%v want=%v got=%v", scaleDiff, res1.ScaleNew, scaled.ScaleNew)
		}
	}

	assertV4 := func(stage string, lc nedo.Config) {
		t.Helper()
		if lc.Arch != nedo.ArchV4 || !lc.IsV4() || lc.LatentDim != 32 || lc.KHis != 4 || lc.InputDim != 31 ||
			lc.NumAggLayers != 4 || !lc.LaplacianAgg || !lc.GlobalContext || !lc.LocalScale ||
			!lc.CurvaturePrecond || !lc.EdgeWeightAgg || !lc.ResidualSkip ||
			lc.LocalScaleMax != nedo.DefaultLocalScaleMaxV3 {
			t.Fatalf("%s inferred nedo_v4 config mismatch: %+v", stage, lc)
		}
	}

	for _, tc := range []struct {
		dtype string
		tol   float32
	}{{"F32", 1e-7}, {"F16", 1e-3}} {
		stPath := filepath.Join(dir, "nedo_v4_"+tc.dtype+".safetensors")
		if err := orig.SaveSafetensors(stPath, tc.dtype); err != nil {
			t.Fatalf("SaveSafetensors(%s): %v", tc.dtype, err)
		}
		loaded, err := nedo.LoadSafetensors(stPath, nil)
		if err != nil {
			t.Fatalf("LoadSafetensors(%s): %v", tc.dtype, err)
		}
		assertV4("safetensors "+tc.dtype, loaded.Config)
		if tc.dtype == "F32" {
			gotFlat, _, err := loaded.PackFlatWeights()
			if err != nil {
				t.Fatal(err)
			}
			for i := range flat {
				if math.Float32bits(flat[i]) != math.Float32bits(gotFlat[i]) {
					t.Fatalf("F32 safetensors bit mismatch at %d", i)
				}
			}
		}
		if rep, err := loaded.VerifyGoldenVector(golden, tc.tol); err != nil {
			t.Fatalf("safetensors(%s) golden parity failed: %v (report=%+v)", tc.dtype, err, rep)
		}
	}

	for _, tc := range []struct {
		dtype string
		tol   float32
	}{{"fp16", 1e-3}, {"q8", 5e-3}} {
		mllPath := filepath.Join(dir, "nedo_v4_"+tc.dtype+".mll")
		if err := orig.SaveMLL(mllPath, tc.dtype); err != nil {
			t.Fatalf("SaveMLL(%s): %v", tc.dtype, err)
		}
		raw, err := os.ReadFile(mllPath)
		if err != nil {
			t.Fatal(err)
		}
		info, err := nedo.InspectMLLBytes(raw)
		if err != nil {
			t.Fatalf("InspectMLLBytes(%s): %v", tc.dtype, err)
		}
		assertV4("mll "+tc.dtype, info.Config)
		if info.ParamCount != cfg.ParamCount() || info.TensorCount != len(specs) || info.ByteSize != len(raw) {
			t.Fatalf("MLL info mismatch (%s): %+v", tc.dtype, info)
		}
		reloaded, err := nedo.LoadMLL(mllPath)
		if err != nil {
			t.Fatalf("LoadMLL(%s): %v", tc.dtype, err)
		}
		assertV4("mll loaded "+tc.dtype, reloaded.Config)
		if rep, err := reloaded.VerifyGoldenVector(golden, tc.tol); err != nil {
			t.Fatalf("mll(%s) golden parity failed: %v (report=%+v)", tc.dtype, err, rep)
		}
	}
}
