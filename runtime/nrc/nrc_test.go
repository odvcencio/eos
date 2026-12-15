package nrc

import (
	"math"
	"path/filepath"
	"testing"
)

func BenchmarkNRCQueryCPU(b *testing.B) {
	w, err := NewDeterministicWeights(DefaultConfig(), 42)
	if err != nil {
		b.Fatal(err)
	}
	in := make([][48]float32, 256)
	for i := range in {
		for j := range in[i] {
			in[i][j] = float32(math.Sin(float64(i + j)))
		}
	}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		QueryCPU(w, in)
	}
}

func TestNRCQueryBatchMatchesSingles(t *testing.T) {
	for _, gelu := range []bool{true, false} {
		cfg := DefaultConfig()
		if gelu {
			cfg.Activation = ActivationGELU
			cfg.OutputAct = OutputActReLU
		}
		w, err := NewDeterministicWeights(cfg, 42)
		if err != nil {
			t.Fatal(err)
		}
		in := make([][48]float32, 19)
		for i := range in {
			for j := range in[i] {
				in[i][j] = float32(math.Cos(float64(11*i + j)))
			}
		}
		for i, got := range QueryCPU(w, in) {
			if want := QueryCPU(w, in[i:i+1])[0]; want != got {
				t.Fatalf("sample %d GELU=%v: got %v want %v", i, gelu, got, want)
			}
		}
	}
}

func TestNRCConfigAndParamCount(t *testing.T) {
	cfg := DefaultConfig()
	if err := cfg.Validate(); err != nil {
		t.Fatalf("DefaultConfig().Validate(): %v", err)
	}
	if cfg.Arch != ArchV1 || cfg.HiddenDim != 64 || cfg.NumLayers != 4 || cfg.FreqBands != 6 || cfg.InputDim != 48 || cfg.OutputDim != 3 {
		t.Fatalf("unexpected default config: %+v", cfg)
	}
	// 48*64 + 64 + 3*(64*64 + 64) + 3*64 + 3 = 15,811 params (~31.6 KB FP16).
	wantParams := 48*64 + 64 + 3*(64*64+64) + 3*64 + 3
	if got := cfg.ParamCount(); got != wantParams {
		t.Fatalf("ParamCount() = %d, want %d", got, wantParams)
	}
	if gotBytes := cfg.FP16Bytes(); gotBytes != wantParams*2 {
		t.Fatalf("FP16Bytes() = %d, want %d", gotBytes, wantParams*2)
	}

	parsed, err := ParseConfigJSON([]byte(`{"arch":"eos_nrc_v1","hidden_dim":64,"num_layers":4,"freq_bands":6}`))
	if err != nil {
		t.Fatalf("ParseConfigJSON: %v", err)
	}
	if parsed.InputDim != 48 || parsed.LearningRate != DefaultLearningRate {
		t.Fatalf("ParseConfigJSON defaults mismatch: %+v", parsed)
	}
}

func TestNRCMLLRoundTripAndIntegrity(t *testing.T) {
	cfg := DefaultConfig()
	w, err := NewDeterministicWeights(cfg, 42)
	if err != nil {
		t.Fatalf("NewDeterministicWeights: %v", err)
	}

	// Verify flat pack/unpack round-trip.
	flat, offs, err := w.PackFlatWeights()
	if err != nil {
		t.Fatalf("PackFlatWeights: %v", err)
	}
	if int(offs.TotalElements) != cfg.ParamCount() || len(flat) != cfg.ParamCount() {
		t.Fatalf("flat weights len = %d (offs %d), want %d", len(flat), offs.TotalElements, cfg.ParamCount())
	}
	w2 := w.Clone()
	for i := range w2.Out.W {
		w2.Out.W[i] = 0
	}
	if err := w2.UnpackFlatWeights(flat); err != nil {
		t.Fatalf("UnpackFlatWeights: %v", err)
	}
	for i, v := range w.Out.W {
		if w2.Out.W[i] != v {
			t.Fatalf("UnpackFlatWeights mismatch at Out.W[%d]: %v != %v", i, w2.Out.W[i], v)
		}
	}

	// Verify sealed .mll round-trip across fp32, fp16, q8 with BLAKE3 digest & XNRC section.
	testIn := [][48]float32{
		EncodeInput([3]float32{0.2, -0.3, 0.5}, [3]float32{0, 0.2, 1}, [3]float32{0, 1, 0}, 0.35, [3]float32{0.7, 0.2, 0.1}),
		EncodeInput([3]float32{-0.6, 0.4, -0.2}, [3]float32{0.5, 0.5, 0.7}, [3]float32{1, 0, 0}, 0.8, [3]float32{0.2, 0.8, 0.3}),
	}
	refOut := QueryCPU(w, testIn)

	cases := []struct {
		dtype   string
		maxDiff float64
	}{
		{"fp32", 0},
		{"fp16", 2e-3},
		{"q8", 5e-2},
	}

	tmpDir := t.TempDir()
	for _, tc := range cases {
		path := filepath.Join(tmpDir, "nrc_"+tc.dtype+".mll")
		if err := w.SaveMLL(path, tc.dtype); err != nil {
			t.Fatalf("SaveMLL(%s): %v", tc.dtype, err)
		}
		loaded, err := LoadMLL(path)
		if err != nil {
			t.Fatalf("LoadMLL(%s): %v", tc.dtype, err)
		}
		if loaded.Config != cfg {
			t.Fatalf("LoadMLL(%s) config mismatch: %+v != %+v", tc.dtype, loaded.Config, cfg)
		}

		raw, err := w.EncodeMLL(tc.dtype)
		if err != nil {
			t.Fatalf("EncodeMLL(%s): %v", tc.dtype, err)
		}
		info, err := InspectMLLBytes(raw)
		if err != nil {
			t.Fatalf("InspectMLLBytes(%s): %v", tc.dtype, err)
		}
		if info.ParamCount != cfg.ParamCount() || info.TensorCount != 2*(cfg.NumLayers+1) {
			t.Fatalf("InspectMLLBytes(%s) mismatch: %+v", tc.dtype, info)
		}
		t.Logf("NRC MLL (%s): %d bytes, %d params, %d tensors", tc.dtype, info.ByteSize, info.ParamCount, info.TensorCount)

		gotOut := QueryCPU(loaded, testIn)
		for s := range refOut {
			for c := 0; c < 3; c++ {
				diff := math.Abs(float64(gotOut[s][c] - refOut[s][c]))
				if diff > tc.maxDiff {
					t.Fatalf("MLL %s inference diff[%d][%d] = %g > %g (ref=%g got=%g)",
						tc.dtype, s, c, diff, tc.maxDiff, refOut[s][c], gotOut[s][c])
				}
			}
		}

		// Flipping a payload byte must fail BLAKE3 integrity verification.
		corrupt := append([]byte(nil), raw...)
		corrupt[len(corrupt)-17] ^= 0x5a
		if _, err := LoadMLLBytes(corrupt); err == nil {
			t.Fatalf("LoadMLLBytes(%s) accepted corrupted payload without digest failure", tc.dtype)
		}
	}
}

// cornellRadiance synthesizes a physically plausible multi-bounce Cornell-box
// indirect HDR radiance field: warm overhead area emitter, red left wall color
// bleed, green right wall color bleed, albedo modulation, and glossy specular lobe.
func cornellRadiance(pos, viewDir, normal [3]float32, roughness float32, albedo [3]float32) [3]float32 {
	// Direct + first-bounce warm ceiling light at (0, 0.95, 0).
	lx, ly, lz := -pos[0], 0.95-pos[1], -pos[2]
	dist2 := lx*lx + ly*ly + lz*lz + 0.15
	invDist := float32(1.0 / math.Sqrt(float64(dist2)))
	ldx, ldy, ldz := lx*invDist, ly*invDist, lz*invDist
	nDotL := maxF32(normal[0]*ldx+normal[1]*ldy+normal[2]*ldz, 0)
	lightAtten := 2.4 / dist2

	// Multi-bounce color bleed from red left wall (x = -1) and green right wall (x = +1).
	redBleed := 0.55 / ((pos[0]+1.15)*(pos[0]+1.15) + 0.35) * maxF32(0.4+0.6*(-normal[0]), 0.1)
	greenBleed := 0.50 / ((1.15-pos[0])*(1.15-pos[0]) + 0.35) * maxF32(0.4+0.6*(normal[0]), 0.1)
	ambient := float32(0.08)

	// Blinn-Phong glossy bounce component modulated by roughness.
	hx, hy, hz := ldx+viewDir[0], ldy+viewDir[1], ldz+viewDir[2]
	hNorm := float32(math.Sqrt(float64(hx*hx + hy*hy + hz*hz)))
	var spec float32
	if hNorm > 1e-5 {
		nDotH := maxF32((normal[0]*hx+normal[1]*hy+normal[2]*hz)/hNorm, 0)
		shininess := 4.0 + 28.0*(1.0-roughness)*(1.0-roughness)
		spec = 0.65 * (1.0 - 0.7*roughness) * float32(math.Pow(float64(nDotH), float64(shininess))) * lightAtten
	}

	irradR := lightAtten*nDotL*1.10 + redBleed*1.2 + ambient
	irradG := lightAtten*nDotL*0.95 + greenBleed*1.1 + ambient
	irradB := lightAtten*nDotL*0.75 + ambient

	return [3]float32{
		albedo[0]*irradR + spec*1.05,
		albedo[1]*irradG + spec*0.95,
		albedo[2]*irradB + spec*0.80,
	}
}

func TestNRCOnlineConvergenceCornellBox(t *testing.T) {
	cfg := DefaultConfig()
	w, err := NewDeterministicWeights(cfg, 1337)
	if err != nil {
		t.Fatalf("NewDeterministicWeights: %v", err)
	}

	// Build a deterministic dataset of 256 surface hits across the Cornell box walls, floor, and interior blocks.
	const numSamples = 256
	inputs := make([][48]float32, numSamples)
	targets := make([][3]float32, numSamples)

	var rng uint64 = 0xfeedfacecafebeef
	nextF := func() float32 {
		rng += 0x9e3779b97f4a7c15
		z := rng
		z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
		z = (z ^ (z >> 27)) * 0x94d049bb133111eb
		z = z ^ (z >> 31)
		return float32(z>>40) / float32(1<<24)
	}

	for i := 0; i < numSamples; i++ {
		u := nextF()*2 - 1
		v := nextF()*2 - 1
		var pos, normal, albedo [3]float32
		switch i % 5 {
		case 0: // floor
			pos = [3]float32{u * 0.9, -0.95, v * 0.9}
			normal = [3]float32{0, 1, 0}
			albedo = [3]float32{0.72, 0.72, 0.68}
		case 1: // left red wall
			pos = [3]float32{-0.95, u * 0.9, v * 0.9}
			normal = [3]float32{1, 0, 0}
			albedo = [3]float32{0.82, 0.14, 0.12}
		case 2: // right green wall
			pos = [3]float32{0.95, u * 0.9, v * 0.9}
			normal = [3]float32{-1, 0, 0}
			albedo = [3]float32{0.15, 0.78, 0.18}
		case 3: // back white wall
			pos = [3]float32{u * 0.9, v * 0.9, -0.95}
			normal = [3]float32{0, 0, 1}
			albedo = [3]float32{0.76, 0.76, 0.74}
		case 4: // center glossy cube
			pos = [3]float32{u * 0.35, -0.35 + v*0.35, 0.1 + nextF()*0.25}
			normal = normalize3([3]float32{u, 0.6, 0.8})
			albedo = [3]float32{0.65, 0.60, 0.55}
		}
		viewDir := normalize3([3]float32{-pos[0] * 0.5, 0.2 - pos[1]*0.4, 2.2 - pos[2]})
		roughness := 0.15 + 0.75*nextF()

		inputs[i] = EncodeInput(pos, viewDir, normal, roughness, albedo)
		targets[i] = cornellRadiance(pos, viewDir, normal, roughness, albedo)
	}

	const totalSteps = 60
	var firstLoss, finalLoss float32
	for step := 0; step < totalSteps; step++ {
		loss := OnlineTrainStepCPU(w, inputs, targets, cfg.LearningRate)
		if math.IsNaN(float64(loss)) || math.IsInf(float64(loss), 0) {
			t.Fatalf("step %d produced non-finite loss %v", step, loss)
		}
		if step == 0 {
			firstLoss = loss
		}
		finalLoss = loss
	}

	// Measure post-training MSE directly via QueryCPU.
	preds := QueryCPU(w, inputs)
	var postMSE float64
	for i := range preds {
		for c := 0; c < 3; c++ {
			if preds[i][c] < 0 || math.IsNaN(float64(preds[i][c])) || math.IsInf(float64(preds[i][c]), 0) {
				t.Fatalf("QueryCPU[%d][%d] invalid HDR output %v", i, c, preds[i][c])
			}
			d := float64(preds[i][c] - targets[i][c])
			postMSE += d * d
		}
	}
	postMSE /= float64(numSamples * 3)

	dropRatio := float64(firstLoss) / postMSE
	t.Logf("NRC online convergence (60 steps, 256 Cornell-box bounce samples): initial MSE=%.6f -> final MSE=%.6f (step59=%.6f), drop=%.1fx",
		firstLoss, postMSE, finalLoss, dropRatio)
	if dropRatio <= 10.0 {
		t.Fatalf("expected online convergence loss drop > 10x in 60 steps, got %.2fx (init=%g final=%g)", dropRatio, firstLoss, postMSE)
	}
	if w.AdamStep() != totalSteps {
		t.Fatalf("AdamStep() = %d, want %d", w.AdamStep(), totalSteps)
	}
}

func TestNRCOnlineTrainingGELUAndReLUOutput(t *testing.T) {
	cfg := DefaultConfig()
	cfg.Activation = ActivationGELU
	cfg.OutputAct = OutputActReLU
	w, err := NewDeterministicWeights(cfg, 77)
	if err != nil {
		t.Fatalf("NewDeterministicWeights: %v", err)
	}

	inputs := make([][48]float32, 32)
	targets := make([][3]float32, 32)
	for i := range inputs {
		f := float32(i) / 32.0
		pos := [3]float32{f*1.6 - 0.8, -0.5, 0.2}
		n := [3]float32{0, 1, 0}
		v := normalize3([3]float32{0.1, 0.5, 0.8})
		alb := [3]float32{0.6, 0.5, 0.4}
		inputs[i] = EncodeInput(pos, v, n, 0.4, alb)
		targets[i] = cornellRadiance(pos, v, n, 0.4, alb)
	}

	initLoss := OnlineTrainStepCPU(w, inputs, targets, 1e-2)
	var lastLoss float32
	for s := 1; s < 40; s++ {
		lastLoss = OnlineTrainStepCPU(w, inputs, targets, 1e-2)
	}
	if lastLoss >= initLoss*0.25 {
		t.Fatalf("GELU+ReLU NRC failed to converge: init=%g last=%g", initLoss, lastLoss)
	}
}
