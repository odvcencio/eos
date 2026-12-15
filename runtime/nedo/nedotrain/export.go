package nedotrain

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"m31labs.dev/eos/runtime/nedo"
)

// Artifact is one exported file.
type Artifact struct {
	Name   string `json:"-"`
	Bytes  int64  `json:"bytes"`
	SHA256 string `json:"sha256"`
}

// FP16Parity is the drift of the FP16 weights against FP32 on the golden input.
type FP16Parity struct {
	MaxAbsDXDiff float64 `json:"max_abs_dx_diff"`
	AbsSNewDiff  float64 `json:"abs_s_new_diff"`
}

// GoldenStep is one iteration of the golden rollout (history shift and scale
// chaining).
type GoldenStep struct {
	Iter   int          `json:"iter"`
	SPrev  float32      `json:"s_prev"`
	GCurr  [][3]float32 `json:"g_curr"` // [N][3]
	RMS    float32      `json:"rms"`
	L      float32      `json:"l"`
	SNew   float32      `json:"s_new"`
	DXPred [][3]float32 `json:"dx"` // [N][3]
}

// GoldenFixture is the golden.json contract: the nedo.GoldenVector fields
// that `eos-nedo verify` reads, plus the trainer's extra sections.
type GoldenFixture struct {
	nedo.GoldenVector
	ExpectedLogScaleDelta float32      `json:"expected_log_scale_delta"`
	FP16Parity            FP16Parity   `json:"fp16_parity"`
	MultiStep             []GoldenStep `json:"multi_step"`
}

// Report is the report.json contract read by the Colab notebook.
type Report struct {
	Arch       string              `json:"arch"`
	Config     nedo.Config         `json:"config"`
	Trainer    string              `json:"trainer"`
	Train      *TrainStats         `json:"train"`
	Benchmarks *Benchmarks         `json:"benchmarks"`
	FP16Parity FP16Parity          `json:"fp16_parity"`
	Artifacts  map[string]Artifact `json:"artifacts"`
}

// goldenTris is the 12-vertex golden graph: vertices 0..10 form an irregular
// patch with mixed degrees and vertex 11 has degree 0.
var goldenTris = []int32{
	0, 1, 4, 1, 2, 5, 1, 5, 4, 2, 3, 5,
	4, 5, 8, 4, 8, 7, 5, 6, 9, 5, 9, 8,
	3, 6, 5, 7, 8, 10, 8, 9, 10,
}

// roundTripFP16 returns a copy of w with every value rounded to FP16.
func roundTripFP16(w *nedo.Weights) (*nedo.Weights, error) {
	raw, err := w.EncodeSafetensors("F16")
	if err != nil {
		return nil, err
	}
	cfg := w.Config
	return nedo.LoadSafetensorsBytes(raw, &cfg)
}

// BuildGoldenFixture makes the deterministic parity fixture for the Eos CPU
// and WebGPU runtimes. The expected outputs come from the training forward
// pass (Model.Forward, checked against PyTorch by the parity tests), not from
// nedo.ForwardCPU, so `eos-nedo verify` compares two separate code paths.
func BuildGoldenFixture(w *nedo.Weights) (*GoldenFixture, error) {
	const n = 12
	kHis := w.Config.KHis
	model, err := NewModel(w)
	if err != nil {
		return nil, err
	}
	rowPtr, colIdx := BuildCSR(n, goldenTris, 3)
	rng := NewRNG(20260410)
	randVec := func(m int, scale float64) []float32 {
		out := make([]float32, m)
		for i := range out {
			out[i] = float32(scale * rng.Normal())
		}
		return out
	}
	var diagH []float32
	if w.Config.CurvaturePrecond || w.Config.EdgeWeightAgg {
		diagH = make([]float32, n)
		for i := range diagH {
			if n == 1 {
				diagH[i] = 1
			} else {
				diagH[i] = float32(1 + 99*float64(i)/float64(n-1))
			}
		}
	}
	in := StepInput{
		GradCurr: randVec(3*n, 0.5), GradHist: randVec(kHis*3*n, 0.4), DXHist: randVec(kHis*3*n, 1e-4),
		ScalePrev: w.Config.ScaleInit, DiagH: diagH, RowPtr: rowPtr, ColIdx: colIdx,
	}
	var ws Workspace
	dx, sNew, err := model.Forward(&ws, in)
	if err != nil {
		return nil, err
	}
	cfg := w.Config
	rms := ws.rms
	fx := &GoldenFixture{
		GoldenVector: nedo.GoldenVector{
			Config: &cfg, NumVerts: n,
			GradCurr: in.GradCurr, GradHist: in.GradHist, DXHist: in.DXHist, ScalePrev: in.ScalePrev,
			CSRRowPtr: rowPtr, CSRColIdx: colIdx,
			ExpectedDXPred: append([]float32(nil), dx...), ExpectedScale: sNew, ExpectedRMS: &rms,
		},
		ExpectedLogScaleDelta: ws.LogScaleDelta(cfg),
	}
	if diagH != nil {
		gv, gerr := w.BuildGoldenVectorWithDiagH(in.GradCurr, in.GradHist, in.DXHist, in.ScalePrev, rowPtr, colIdx, diagH)
		if gerr != nil {
			return nil, gerr
		}
		gv.ExpectedDXPred = append([]float32(nil), dx...)
		gv.ExpectedScale = sNew
		gv.ExpectedRMS = &rms
		fx.GoldenVector = gv
	}

	// FP16 round-trip drift on the same input.
	w16, err := roundTripFP16(w)
	if err != nil {
		return nil, err
	}
	model16, err := NewModel(w16)
	if err != nil {
		return nil, err
	}
	var ws16 Workspace
	dx16, sNew16, err := model16.Forward(&ws16, in)
	if err != nil {
		return nil, err
	}
	for i := range dx16 {
		fx.FP16Parity.MaxAbsDXDiff = math.Max(fx.FP16Parity.MaxAbsDXDiff, math.Abs(float64(dx16[i])-float64(fx.ExpectedDXPred[i])))
	}
	fx.FP16Parity.AbsSNewDiff = math.Abs(float64(sNew16) - float64(sNew))

	// Three-step rollout: history shifting and scale chaining.
	roll := StepInput{
		GradHist: make([]float32, kHis*3*n), DXHist: make([]float32, kHis*3*n),
		ScalePrev: w.Config.ScaleInit, DiagH: diagH, RowPtr: rowPtr, ColIdx: colIdx,
	}
	for k := 0; k < 3; k++ {
		roll.GradCurr = randVec(3*n, 0.6/float64(k+1))
		dxK, sK, err := model.Forward(&ws, roll)
		if err != nil {
			return nil, err
		}
		fx.MultiStep = append(fx.MultiStep, GoldenStep{
			Iter: k, SPrev: roll.ScalePrev, GCurr: rowsOf3(roll.GradCurr), RMS: ws.rms,
			L: ws.LogScaleDelta(cfg), SNew: sK, DXPred: rowsOf3(dxK),
		})
		if kHis > 0 {
			copy(roll.GradHist[3*n:], roll.GradHist[:(kHis-1)*3*n])
			copy(roll.GradHist[:3*n], roll.GradCurr)
			copy(roll.DXHist[3*n:], roll.DXHist[:(kHis-1)*3*n])
			copy(roll.DXHist[:3*n], dxK)
		}
		roll.ScalePrev = sK
	}
	return fx, nil
}

// rowsOf3 copies a flat [3N] vector into N rows of 3.
func rowsOf3(v []float32) [][3]float32 {
	out := make([][3]float32, len(v)/3)
	for i := range out {
		out[i] = [3]float32{v[3*i], v[3*i+1], v[3*i+2]}
	}
	return out
}

func writeJSONFile(path string, v any) error {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(data, '\n'), 0o644)
}

func statArtifact(path string) (Artifact, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Artifact{}, err
	}
	sum := sha256.Sum256(data)
	return Artifact{Name: filepath.Base(path), Bytes: int64(len(data)), SHA256: hex.EncodeToString(sum[:])}, nil
}

// ExportArtifacts writes the Eos bundle of a trained model to outDir:
// nedo-H-fp32.safetensors, nedo-H-fp16.safetensors, nedo-H.config.json,
// nedo-H-golden.json and nedo-H-report.json (nedo_v2-H-* for nedo_v2). It
// returns the files in that order. The names and JSON layouts match the
// Python reference trainer, so `eos-nedo verify|import` and the Colab
// notebook read either bundle.
func ExportArtifacts(w *nedo.Weights, outDir string, stats *TrainStats, bench *Benchmarks) ([]Artifact, error) {
	if err := w.Validate(); err != nil {
		return nil, err
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return nil, err
	}
	prefixName := fmt.Sprintf("nedo-%d", w.Config.LatentDim)
	if w.Config.Arch == nedo.ArchV2 || w.Config.Arch == nedo.ArchV3 || w.Config.Arch == nedo.ArchV4 {
		prefixName = fmt.Sprintf("%s-%d", w.Config.Arch, w.Config.LatentDim)
	}
	prefix := filepath.Join(outDir, prefixName)
	fp32Path, fp16Path := prefix+"-fp32.safetensors", prefix+"-fp16.safetensors"
	cfgPath, goldenPath, reportPath := prefix+".config.json", prefix+"-golden.json", prefix+"-report.json"

	if err := w.SaveSafetensors(fp32Path, "F32"); err != nil {
		return nil, err
	}
	if err := w.SaveSafetensors(fp16Path, "F16"); err != nil {
		return nil, err
	}
	if err := writeJSONFile(cfgPath, w.Config); err != nil {
		return nil, err
	}
	golden, err := BuildGoldenFixture(w)
	if err != nil {
		return nil, err
	}
	if err := writeJSONFile(goldenPath, golden); err != nil {
		return nil, err
	}

	var out []Artifact
	meta := map[string]Artifact{}
	for _, p := range []string{fp32Path, fp16Path, cfgPath, goldenPath} {
		a, err := statArtifact(p)
		if err != nil {
			return nil, err
		}
		out = append(out, a)
		meta[a.Name] = a
	}
	report := Report{
		Arch: w.Config.Arch, Config: w.Config, Trainer: "eos-nedo train",
		Train: stats, Benchmarks: bench, FP16Parity: golden.FP16Parity, Artifacts: meta,
	}
	if err := writeJSONFile(reportPath, report); err != nil {
		return nil, err
	}
	a, err := statArtifact(reportPath)
	if err != nil {
		return nil, err
	}
	return append(out, a), nil
}
