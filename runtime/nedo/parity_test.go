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
