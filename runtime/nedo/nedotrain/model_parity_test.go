package nedotrain

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"m31labs.dev/eos/runtime/nedo"
)

func loadFixture(t *testing.T, name string, v any) {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("testdata", name))
	if err != nil {
		t.Fatalf("read fixture %s: %v (regenerate with scripts/colab/nedo_parity_oracle.py)", name, err)
	}
	if err := json.Unmarshal(raw, v); err != nil {
		t.Fatalf("parse fixture %s: %v", name, err)
	}
}

// weightsFromFixture builds H=latent weights from a tensor-name -> flat list map.
func weightsFromFixture(t *testing.T, latent int, tensors map[string][]float64) *nedo.Weights {
	t.Helper()
	w := NewZeroWeights(nedo.DefaultConfig(latent))
	for _, ref := range tensorRefs(w) {
		src, ok := tensors[ref.Name]
		if !ok {
			t.Fatalf("fixture has no tensor %q", ref.Name)
		}
		if len(src) != ref.elements() {
			t.Fatalf("tensor %q: fixture has %d values, want %d", ref.Name, len(src), ref.elements())
		}
		for i, v := range src {
			(*ref.Data)[i] = float32(v)
		}
	}
	if err := w.Validate(); err != nil {
		t.Fatalf("fixture weights invalid: %v", err)
	}
	return w
}

func toF32(a []float64) []float32 {
	out := make([]float32, len(a))
	for i, v := range a {
		out[i] = float32(v)
	}
	return out
}

func toU32(a []int) []uint32 {
	out := make([]uint32, len(a))
	for i, v := range a {
		out[i] = uint32(v)
	}
	return out
}

type modelGradFixture struct {
	Config  nedo.Config          `json:"config"`
	Weights map[string][]float64 `json:"weights"`
	RowPtr  []int                `json:"row_ptr"`
	ColIdx  []int                `json:"col_idx"`
	Cases   []struct {
		Label           string               `json:"label"`
		GCurr           []float64            `json:"g_curr"`
		GHist           []float64            `json:"g_hist"`
		DXHist          []float64            `json:"dx_hist"`
		SPrev           float64              `json:"s_prev"`
		FreeMask        []float64            `json:"free_mask"`
		Upstream        []float64            `json:"upstream"`
		ScaleB2Override *float64             `json:"scale_b2_override"`
		DX              []float64            `json:"dx"`
		SNew            float64              `json:"s_new"`
		L               float64              `json:"l"`
		RMS             float64              `json:"rms"`
		Grads           map[string][]float64 `json:"grads"`
	} `json:"cases"`
}

// TestModelForwardBackwardParity checks the Go forward pass and the
// hand-written backward pass against PyTorch autograd (float64 reference).
func TestModelForwardBackwardParity(t *testing.T) {
	var fx modelGradFixture
	loadFixture(t, "model_grad.json", &fx)
	if len(fx.Cases) < 5 {
		t.Fatalf("fixture has %d cases, want at least 5", len(fx.Cases))
	}
	rowPtr, colIdx := toU32(fx.RowPtr), toU32(fx.ColIdx)
	sawLClamp, sawSClamp, sawMask := false, false, false
	var worstDX, worstGrad float64
	for _, c := range fx.Cases {
		w := weightsFromFixture(t, fx.Config.LatentDim, fx.Weights)
		if c.ScaleB2Override != nil {
			w.ScaleB2[0] = float32(*c.ScaleB2Override)
		}
		model, err := NewModel(w)
		if err != nil {
			t.Fatal(err)
		}
		in := StepInput{
			GradCurr: toF32(c.GCurr), GradHist: toF32(c.GHist), DXHist: toF32(c.DXHist),
			ScalePrev: float32(c.SPrev), RowPtr: rowPtr, ColIdx: colIdx,
		}
		var ws Workspace
		dx, sNew, err := model.Forward(&ws, in)
		if err != nil {
			t.Fatalf("%s: forward: %v", c.Label, err)
		}

		// Forward parity (float32 Go against the float64 reference).
		if rel := math.Abs(float64(sNew)-c.SNew) / c.SNew; rel > 2e-5 {
			t.Errorf("%s: s_new = %g, want %g (rel %.2e)", c.Label, sNew, c.SNew, rel)
		}
		if d := math.Abs(float64(ws.LogScaleDelta(w.Config)) - c.L); d > 2e-5 {
			t.Errorf("%s: l = %g, want %g", c.Label, ws.LogScaleDelta(w.Config), c.L)
		}
		if rel := math.Abs(float64(ws.rms)-c.RMS) / c.RMS; rel > 1e-5 {
			t.Errorf("%s: rms = %g, want %g", c.Label, ws.rms, c.RMS)
		}
		var dxRef, dxErr float64
		for i, want := range c.DX {
			got := float64(dx[i]) * c.FreeMask[i/3]
			dxRef = math.Max(dxRef, math.Abs(want))
			dxErr = math.Max(dxErr, math.Abs(got-want))
		}
		if dxErr > 5e-5*dxRef {
			t.Errorf("%s: dx max abs err %.3e against max|dx| %.3e", c.Label, dxErr, dxRef)
		}

		// The Go forward must also agree with the inference runtime.
		res, err := w.ForwardCPU(in.GradCurr, in.GradHist, in.DXHist, in.ScalePrev, rowPtr, colIdx)
		if err != nil {
			t.Fatalf("%s: ForwardCPU: %v", c.Label, err)
		}
		for i := range dx {
			if d := math.Abs(float64(dx[i] - res.DXPred[i])); d > 2e-5*dxRef {
				t.Fatalf("%s: training forward differs from nedo.ForwardCPU at %d: %g vs %g", c.Label, i, dx[i], res.DXPred[i])
			}
		}

		// Backward parity. The upstream gradient is masked the way the trainer masks it.
		up := make([]float32, len(c.Upstream))
		for i, v := range c.Upstream {
			up[i] = float32(v * c.FreeMask[i/3])
			if c.FreeMask[i/3] == 0 {
				sawMask = true
			}
		}
		grads := NewZeroWeights(w.Config)
		if err := model.Backward(&ws, in, up, grads); err != nil {
			t.Fatalf("%s: backward: %v", c.Label, err)
		}
		var globalRef float64
		for _, ref := range tensorRefs(grads) {
			for _, v := range c.Grads[ref.Name] {
				globalRef = math.Max(globalRef, math.Abs(v))
			}
		}
		for _, ref := range tensorRefs(grads) {
			want := c.Grads[ref.Name]
			if len(want) != ref.elements() {
				t.Fatalf("%s: fixture grad %q has %d values, want %d", c.Label, ref.Name, len(want), ref.elements())
			}
			var tensorRef, maxErr float64
			for i, wv := range want {
				tensorRef = math.Max(tensorRef, math.Abs(wv))
				maxErr = math.Max(maxErr, math.Abs(float64((*ref.Data)[i])-wv))
			}
			// Tolerance: 2e-4 of the tensor's largest gradient, with a floor
			// at 1e-6 of the largest gradient of the whole model.
			if tol := 2e-4*tensorRef + 1e-6*globalRef; maxErr > tol {
				t.Errorf("%s: grad %-16s max abs err %.3e > tol %.3e (max|grad| %.3e)", c.Label, ref.Name, maxErr, tol, tensorRef)
			}
			worstGrad = math.Max(worstGrad, maxErr/globalRef)
		}
		worstDX = math.Max(worstDX, dxErr/dxRef)
		scaleGradZero := true
		for _, v := range c.Grads["scale.w1"] {
			if v != 0 {
				scaleGradZero = false
			}
		}
		if scaleGradZero && math.Abs(math.Abs(c.L)-2) < 1e-9 {
			sawLClamp = true
		}
		if scaleGradZero && math.Abs(c.SNew-100) < 1e-9 {
			sawSClamp = true
		}
	}
	t.Logf("largest error over %d cases: dx %.2e of max|dx|, gradient %.2e of the model's largest gradient", len(fx.Cases), worstDX, worstGrad)
	if !sawLClamp || !sawSClamp || !sawMask {
		t.Errorf("fixture coverage: l clamp %v, s clamp %v, fixed-vertex mask %v; want all true", sawLClamp, sawSClamp, sawMask)
	}
}

// TestModelBackwardFiniteDifference checks the backward pass against central
// finite differences of the surrogate loss, without any fixture. It uses
// float64-accurate differences of the float32 forward pass, so the tolerance
// is loose; the parity test above is the tight one.
func TestModelBackwardFiniteDifference(t *testing.T) {
	rng := NewRNG(11)
	cfg := nedo.DefaultConfig(16)
	w, err := NewInitWeights(cfg, rng)
	if err != nil {
		t.Fatal(err)
	}
	// Make biases and LayerNorm parameters non-trivial.
	for _, ref := range tensorRefs(w) {
		if ref.Cols == 0 {
			for i := range *ref.Data {
				(*ref.Data)[i] += float32(0.1 * rng.Normal())
			}
		}
	}
	mesh, err := GenerateCape(NewRNG(3), 80, 120)
	if err != nil {
		t.Fatal(err)
	}
	n := mesh.N
	randVec := func(scale float64, m int) []float32 {
		out := make([]float32, m)
		for i := range out {
			out[i] = float32(scale * rng.Normal())
		}
		return out
	}
	in := StepInput{
		GradCurr: randVec(0.5, 3*n), GradHist: randVec(0.4, 9*n), DXHist: randVec(0.01, 9*n),
		ScalePrev: 0.02, RowPtr: mesh.RowPtr, ColIdx: mesh.ColIdx,
	}
	up := randVec(1, 3*n)
	loss := func() float64 {
		model, err := NewModel(w)
		if err != nil {
			t.Fatal(err)
		}
		var ws Workspace
		dx, _, err := model.Forward(&ws, in)
		if err != nil {
			t.Fatal(err)
		}
		var sum float64
		for i, v := range dx {
			sum += float64(up[i]) * float64(v)
		}
		return sum
	}
	model, err := NewModel(w)
	if err != nil {
		t.Fatal(err)
	}
	var ws Workspace
	if _, _, err := model.Forward(&ws, in); err != nil {
		t.Fatal(err)
	}
	grads := NewZeroWeights(cfg)
	if err := model.Backward(&ws, in, up, grads); err != nil {
		t.Fatal(err)
	}
	gRefs := tensorRefs(grads)
	for ti, ref := range tensorRefs(w) {
		var scale float64
		for _, v := range *gRefs[ti].Data {
			scale = math.Max(scale, math.Abs(float64(v)))
		}
		for trial := 0; trial < 6; trial++ {
			i := rng.Intn(ref.elements())
			orig := (*ref.Data)[i]
			const step = 2e-3
			(*ref.Data)[i] = orig + step
			up1 := loss()
			(*ref.Data)[i] = orig - step
			dn1 := loss()
			(*ref.Data)[i] = orig
			fd := (up1 - dn1) / (2 * step)
			got := float64((*gRefs[ti].Data)[i])
			if diff := math.Abs(fd - got); diff > 2e-2*scale+1e-4 {
				t.Errorf("%s[%d]: backward %.6g, finite difference %.6g (max|grad| %.3g)", ref.Name, i, got, fd, scale)
			}
		}
	}
}

type optimizerRun struct {
	WeightDecay float64 `json:"weight_decay"`
	Steps       []struct {
		LR      float64              `json:"lr"`
		Grads   map[string][]float64 `json:"grads"`
		Weights map[string][]float64 `json:"weights"`
	} `json:"steps"`
}

// TestOptimizerParity replays recorded PyTorch MuonAdamW steps, without and
// with weight decay.
func TestOptimizerParity(t *testing.T) {
	for _, file := range []string{"optimizer.json", "optimizer_wd.json"} {
		var fx struct {
			Weights0 map[string][]float64 `json:"weights0"`
			Run      *optimizerRun        `json:"run"`
		}
		loadFixture(t, file, &fx)
		if fx.Run == nil || len(fx.Run.Steps) < 3 {
			t.Fatalf("%s: want a run with at least 3 steps", file)
		}
		if wantWD := file == "optimizer_wd.json"; (fx.Run.WeightDecay != 0) != wantWD {
			t.Fatalf("%s: weight_decay = %g", file, fx.Run.WeightDecay)
		}
		w := weightsFromFixture(t, 16, fx.Weights0)
		opt := NewOptimizer(w.Config, fx.Run.WeightDecay)
		var worst float64
		defer func() { t.Logf("%s: largest weight error %.2e of one learning-rate step", file, worst) }()
		for si, step := range fx.Run.Steps {
			g := weightsFromFixture(t, 16, step.Grads)
			opt.Step(w, g, step.LR)
			for _, ref := range tensorRefs(w) {
				want := step.Weights[ref.Name]
				var maxErr, ref0 float64
				for i, wv := range want {
					ref0 = math.Max(ref0, math.Abs(wv))
					maxErr = math.Max(maxErr, math.Abs(float64((*ref.Data)[i])-wv))
				}
				// One update moves a weight by about lr. Demand agreement to
				// 0.5% of lr (float32 Newton-Schulz on both sides).
				if tol := 5e-3 * step.LR; maxErr > tol {
					t.Errorf("%s step %d: %-16s max abs err %.3e > %.3e (max|w| %.3g)", file, si, ref.Name, maxErr, tol, ref0)
				}
				worst = math.Max(worst, maxErr/step.LR)
			}
		}
	}
}

func TestNewInitWeights(t *testing.T) {
	for _, h := range []int{32, 96} {
		w, err := NewInitWeights(nedo.DefaultConfig(h), NewRNG(1))
		if err != nil {
			t.Fatal(err)
		}
		if got := w.Config.ParamCount(); got != map[int]int{32: 12548, 96: 105220}[h] {
			t.Errorf("H=%d param count %d", h, got)
		}
		gains := map[string]float64{"agg.w2": 0.5, "dir.w2": 0.2, "scale.w2": 0.05}
		for _, ref := range tensorRefs(w) {
			var maxAbs float64
			for _, v := range *ref.Data {
				maxAbs = math.Max(maxAbs, math.Abs(float64(v)))
			}
			switch {
			case ref.Cols > 0:
				g := 1.0
				if v, ok := gains[ref.Name]; ok {
					g = v
				}
				bound := g * math.Sqrt(6/float64(ref.Rows+ref.Cols))
				if maxAbs > bound || maxAbs < 0.5*bound {
					t.Errorf("H=%d %s: max |w| %.4g outside (%.4g, %.4g]", h, ref.Name, maxAbs, 0.5*bound, bound)
				}
			case ref.Name == "agg.ln.weight" || ref.Name == "dir.ln.weight" || ref.Name == "scale.ln.weight":
				for _, v := range *ref.Data {
					if v != 1 {
						t.Fatalf("H=%d %s: LayerNorm weight %g, want 1", h, ref.Name, v)
					}
				}
			default:
				if maxAbs != 0 {
					t.Errorf("H=%d %s: bias not zero", h, ref.Name)
				}
			}
		}
	}
}
