package nedo

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
)

const (
	// ArchV1 identifies the canonical NeDO v1 neural deformable optimizer.
	ArchV1 = "nedo_v1"

	// Identifies nedo_v2 architecture.
	ArchV2 = "nedo_v2"

	// Identifies nedo_v3 architecture.
	ArchV3 = "nedo_v3"

	// Identifies nedo_v4 architecture.
	ArchV4 = "nedo_v4"

	// Upper bound for aggregation layers.
	MaxAggLayers = 4

	// DefaultLatentDim is the standard NeDO v1 latent width (H = 96).
	DefaultLatentDim = 96
	// CompactLatentDim is the compact/mobile NeDO v1 latent width (H = 32).
	CompactLatentDim = 32
	// MaxLatentDim is the upper latent width supported by the shared WGSL kernels.
	MaxLatentDim = 128

	// DefaultKHis is the canonical number of history steps (K_his = 3, InputDim = 21).
	DefaultKHis = 3
	// MaxKHis is the upper history length supported by the shared WGSL kernels (InputDim <= 27 <= 32).
	MaxKHis = 4

	// ActivationGELUTanh is the exact tanh-approximated GELU activation used by NeDO v1.
	ActivationGELUTanh = "gelu_tanh"

	// DefaultLayerNormEps matches PyTorch nn.LayerNorm default eps.
	DefaultLayerNormEps float32 = 1e-5
	// DefaultScaleInit is the initial step scale s_0.
	DefaultScaleInit float32 = 1e-4
	// DefaultRMSEps is added outside sqrt() when computing global gradient RMS.
	DefaultRMSEps float32 = 1e-8
	// DefaultMaxLogScaleDelta clamps the predicted log-scale increment l.
	DefaultMaxLogScaleDelta float32 = 2.0
	// DefaultScaleMin clamps s_new from below.
	DefaultScaleMin float32 = 1e-8
	// DefaultScaleMax clamps s_new from above.
	DefaultScaleMax float32 = 1e2
	// Bounds per-vertex local scale exponent.
	DefaultLocalScaleMax float32 = 2.0
	// Bounds per-vertex v3 local scale.
	DefaultLocalScaleMaxV3 float32 = 4.0

	// DATClipMin and DATClipMax bound the Displacement Adaptive Truncation scale correction ratio.
	DATClipMin float32 = 0.1
	DATClipMax float32 = 1.0
)

// Config defines the canonical NeDO v1 architecture and numerical hyperparameters.
// JSON field names match the Colab trainer config.json contract.
type Config struct {
	Arch             string  `json:"arch"`
	LatentDim        int     `json:"latent_dim"`
	KHis             int     `json:"k_his"`
	InputDim         int     `json:"input_dim"`
	Activation       string  `json:"activation"`
	LayerNormEps     float32 `json:"layer_norm_eps"`
	ScaleInit        float32 `json:"scale_init"`
	RMSEps           float32 `json:"rms_eps"`
	MaxLogScaleDelta float32 `json:"max_log_scale_delta"`
	ScaleMin         float32 `json:"scale_min,omitempty"`
	ScaleMax         float32 `json:"scale_max,omitempty"`
	NumAggLayers     int     `json:"num_agg_layers,omitempty"`
	LaplacianAgg     bool    `json:"laplacian_agg,omitempty"`
	LocalScale       bool    `json:"local_scale,omitempty"`
	GlobalContext    bool    `json:"global_context,omitempty"`
	LocalScaleMax    float32 `json:"local_scale_max,omitempty"`
	CurvaturePrecond bool    `json:"curvature_precond,omitempty"`
	EdgeWeightAgg    bool    `json:"edge_weight_agg,omitempty"`
	ResidualSkip     bool    `json:"residual_skip,omitempty"`
}

// TensorSpec describes one canonical named NeDO parameter tensor.
type TensorSpec struct {
	Name  string
	Shape []int
}

// Elements returns the product of dimensions in Spec.Shape.
func (s TensorSpec) Elements() int {
	n := 1
	for _, d := range s.Shape {
		n *= d
	}
	return n
}

// DefaultConfig returns the canonical NeDO v1 configuration for the given latent width.
// If latentDim is 0, DefaultLatentDim (96) is used.
func DefaultConfig(latentDim int) Config {
	if latentDim == 0 {
		latentDim = DefaultLatentDim
	}
	return Config{
		Arch:             ArchV1,
		LatentDim:        latentDim,
		KHis:             DefaultKHis,
		InputDim:         3 + 6*DefaultKHis,
		Activation:       ActivationGELUTanh,
		LayerNormEps:     DefaultLayerNormEps,
		ScaleInit:        DefaultScaleInit,
		RMSEps:           DefaultRMSEps,
		MaxLogScaleDelta: DefaultMaxLogScaleDelta,
		ScaleMin:         DefaultScaleMin,
		ScaleMax:         DefaultScaleMax,
	}
}

// Reports whether arch is nedo_v2.
func (c Config) IsV2() bool { return c.Arch == ArchV2 }

// Reports whether arch is nedo_v3.
func (c Config) IsV3() bool { return c.Arch == ArchV3 }

// Reports whether arch is nedo_v4.
func (c Config) IsV4() bool { return c.Arch == ArchV4 }

// Returns effective per-vertex local scale bound.
func (c Config) EffectiveLocalScaleMax() float32 {
	if c.LocalScaleMax > 0 {
		return c.LocalScaleMax
	}
	if c.IsV3() || c.IsV4() {
		return DefaultLocalScaleMaxV3
	}
	return DefaultLocalScaleMax
}

// Returns configured aggregation layer count, minimum one.
func (c Config) EffectiveAggLayers() int {
	if c.NumAggLayers <= 0 {
		return 1
	}
	return c.NumAggLayers
}

// Returns aggregation input width.
func (c Config) AggInputDim() int {
	if c.LaplacianAgg && c.GlobalContext {
		return 3 * c.LatentDim
	}
	if c.LaplacianAgg || c.GlobalContext {
		return 2 * c.LatentDim
	}
	return c.LatentDim
}

// Returns direction head output width.
func (c Config) DirOutDim() int {
	if c.LocalScale && c.ResidualSkip {
		return 5
	}
	if c.LocalScale {
		return 4
	}
	return 3
}

// Builds canonical nedo_v2 configuration.
func DefaultConfigV2(latentDim int) Config {
	if latentDim == 0 {
		latentDim = DefaultLatentDim
	}
	return Config{
		Arch:             ArchV2,
		LatentDim:        latentDim,
		KHis:             MaxKHis,
		InputDim:         3 + 6*MaxKHis,
		Activation:       ActivationGELUTanh,
		LayerNormEps:     DefaultLayerNormEps,
		ScaleInit:        DefaultScaleInit,
		RMSEps:           DefaultRMSEps,
		MaxLogScaleDelta: DefaultMaxLogScaleDelta,
		ScaleMin:         DefaultScaleMin,
		ScaleMax:         DefaultScaleMax,
		NumAggLayers:     2,
		LaplacianAgg:     true,
		LocalScale:       true,
	}
}

// Builds canonical nedo_v3 configuration.
func DefaultConfigV3(latentDim int) Config {
	if latentDim == 0 {
		latentDim = DefaultLatentDim
	}
	return Config{
		Arch:             ArchV3,
		LatentDim:        latentDim,
		KHis:             MaxKHis,
		InputDim:         27,
		Activation:       ActivationGELUTanh,
		LayerNormEps:     DefaultLayerNormEps,
		ScaleInit:        DefaultScaleInit,
		RMSEps:           DefaultRMSEps,
		MaxLogScaleDelta: DefaultMaxLogScaleDelta,
		ScaleMin:         DefaultScaleMin,
		ScaleMax:         DefaultScaleMax,
		NumAggLayers:     3,
		LaplacianAgg:     true,
		GlobalContext:    true,
		LocalScale:       true,
		LocalScaleMax:    DefaultLocalScaleMaxV3,
	}
}

// Builds canonical nedo_v4 configuration.
func DefaultConfigV4(latentDim int) Config {
	if latentDim == 0 {
		latentDim = DefaultLatentDim
	}
	return Config{
		Arch:             ArchV4,
		LatentDim:        latentDim,
		KHis:             4,
		InputDim:         31,
		Activation:       ActivationGELUTanh,
		LayerNormEps:     1e-5,
		ScaleInit:        0.25,
		RMSEps:           1e-8,
		MaxLogScaleDelta: 0.5,
		ScaleMin:         1e-4,
		ScaleMax:         2.0,
		NumAggLayers:     4,
		LaplacianAgg:     true,
		GlobalContext:    true,
		EdgeWeightAgg:    true,
		CurvaturePrecond: true,
		LocalScale:       true,
		LocalScaleMax:    4.0,
		ResidualSkip:     true,
	}
}

// LoadConfigJSON reads and validates a NeDO config.json file, applying canonical
// defaults for omitted fields.
func LoadConfigJSON(path string) (Config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Config{}, fmt.Errorf("read nedo config %s: %w", path, err)
	}
	cfg, err := ParseConfigJSON(data)
	if err != nil {
		return Config{}, fmt.Errorf("parse nedo config %s: %w", path, err)
	}
	return cfg, nil
}

// Decodes JSON config, filling omitted canonical defaults.
func ParseConfigJSON(data []byte) (Config, error) {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return Config{}, err
	}
	cfg := DefaultConfig(DefaultLatentDim)
	if archRaw, ok := raw["arch"]; ok {
		var arch string
		if err := json.Unmarshal(archRaw, &arch); err != nil {
			return Config{}, err
		}
		if arch == ArchV2 {
			cfg = DefaultConfigV2(DefaultLatentDim)
		} else if arch == ArchV3 {
			cfg = DefaultConfigV3(DefaultLatentDim)
		} else if arch == ArchV4 {
			cfg = DefaultConfigV4(DefaultLatentDim)
		} else if arch != "" {
			cfg.Arch = arch
		}
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return Config{}, err
	}
	// If k_his was provided without input_dim, derive input_dim consistently.
	if _, hasInputDim := raw["input_dim"]; !hasInputDim {
		cfg.InputDim = 3 + 6*cfg.KHis
		if cfg.CurvaturePrecond {
			cfg.InputDim += 4
		}
	} else if cfg.IsV4() {
		if _, hasCurv := raw["curvature_precond"]; !hasCurv {
			cfg.CurvaturePrecond = cfg.InputDim == 3+6*cfg.KHis+4
		}
	}
	if _, hasScaleMin := raw["scale_min"]; !hasScaleMin && !cfg.IsV4() {
		cfg.ScaleMin = DefaultScaleMin
	}
	if _, hasScaleMax := raw["scale_max"]; !hasScaleMax && !cfg.IsV4() {
		cfg.ScaleMax = DefaultScaleMax
	}
	if err := cfg.Validate(); err != nil {
		return Config{}, err
	}
	return cfg, nil
}

// EffectiveScaleBounds returns [scaleMin, scaleMax] with canonical defaults if zero.
func (c Config) EffectiveScaleBounds() (float32, float32) {
	minVal := c.ScaleMin
	if minVal == 0 {
		minVal = DefaultScaleMin
	}
	maxVal := c.ScaleMax
	if maxVal == 0 {
		maxVal = DefaultScaleMax
	}
	return minVal, maxVal
}

// Checks configuration validity and consistency.
func (c Config) Validate() error {
	if c.Arch != ArchV1 && c.Arch != ArchV2 && c.Arch != ArchV3 && c.Arch != ArchV4 {
		return fmt.Errorf("nedo: unsupported arch %q, want %q, %q, %q, or %q", c.Arch, ArchV1, ArchV2, ArchV3, ArchV4)
	}
	if c.Arch == ArchV1 {
		if c.EffectiveAggLayers() != 1 || c.LaplacianAgg || c.LocalScale || c.GlobalContext || c.LocalScaleMax != 0 || c.CurvaturePrecond || c.EdgeWeightAgg || c.ResidualSkip {
			return fmt.Errorf("nedo: arch %q requires one aggregation layer without laplacian_agg/local_scale/global_context/local_scale_max/curvature_precond/edge_weight_agg/residual_skip", c.Arch)
		}
	} else if c.EffectiveAggLayers() < 1 || c.EffectiveAggLayers() > MaxAggLayers {
		return fmt.Errorf("nedo: num_agg_layers %d must be in [1, %d]", c.EffectiveAggLayers(), MaxAggLayers)
	}
	if c.LatentDim <= 0 || c.LatentDim > MaxLatentDim {
		return fmt.Errorf("nedo: latent_dim %d must be in [1, %d]", c.LatentDim, MaxLatentDim)
	}
	if c.KHis < 0 || c.KHis > MaxKHis {
		return fmt.Errorf("nedo: k_his %d must be in [0, %d]", c.KHis, MaxKHis)
	}
	wantInput := 3 + 6*c.KHis
	if c.CurvaturePrecond {
		wantInput += 4
	}
	if c.InputDim != wantInput {
		return fmt.Errorf("nedo: input_dim %d does not match 3 + 6*k_his (+4 with curvature_precond) (%d)", c.InputDim, wantInput)
	}
	if c.ResidualSkip && !c.LocalScale {
		return fmt.Errorf("nedo: residual_skip requires local_scale")
	}
	if c.Activation != ActivationGELUTanh {
		return fmt.Errorf("nedo: unsupported activation %q, want %q", c.Activation, ActivationGELUTanh)
	}
	if !isFinitePositive(c.LayerNormEps) {
		return fmt.Errorf("nedo: layer_norm_eps %v must be finite and > 0", c.LayerNormEps)
	}
	if !isFinitePositive(c.ScaleInit) {
		return fmt.Errorf("nedo: scale_init %v must be finite and > 0", c.ScaleInit)
	}
	if !isFinitePositive(c.RMSEps) {
		return fmt.Errorf("nedo: rms_eps %v must be finite and > 0", c.RMSEps)
	}
	if !isFinitePositive(c.MaxLogScaleDelta) {
		return fmt.Errorf("nedo: max_log_scale_delta %v must be finite and > 0", c.MaxLogScaleDelta)
	}
	sMin, sMax := c.EffectiveScaleBounds()
	if !isFinitePositive(sMin) || !isFinitePositive(sMax) || sMin >= sMax {
		return fmt.Errorf("nedo: invalid scale bounds [%v, %v]", sMin, sMax)
	}
	if c.LocalScaleMax < 0 || c.LocalScaleMax > 8.0 || math.IsNaN(float64(c.LocalScaleMax)) {
		return fmt.Errorf("nedo: local_scale_max %v must be in [0, 8]", c.LocalScaleMax)
	}
	return nil
}

// Returns ordered canonical parameter tensor list.
func (c Config) TensorSpecs() []TensorSpec {
	h := c.LatentDim
	f := c.InputDim
	h4 := 4 * h
	aggIn := c.AggInputDim()
	layers := c.EffectiveAggLayers()
	dirOut := c.DirOutDim()
	specs := []TensorSpec{
		{Name: "enc.w1", Shape: []int{h, f}},
		{Name: "enc.b1", Shape: []int{h}},
		{Name: "enc.w2", Shape: []int{h, h}},
		{Name: "enc.b2", Shape: []int{h}},
	}
	for l := 0; l < layers; l++ {
		prefix := "agg."
		if l > 0 {
			prefix = fmt.Sprintf("agg.%d.", l)
		}
		specs = append(specs,
			TensorSpec{Name: prefix + "ln.weight", Shape: []int{aggIn}},
			TensorSpec{Name: prefix + "ln.bias", Shape: []int{aggIn}},
			TensorSpec{Name: prefix + "w1", Shape: []int{h4, aggIn}},
			TensorSpec{Name: prefix + "b1", Shape: []int{h4}},
			TensorSpec{Name: prefix + "w2", Shape: []int{h, h4}},
			TensorSpec{Name: prefix + "b2", Shape: []int{h}},
		)
	}
	specs = append(specs,
		TensorSpec{Name: "dir.ln.weight", Shape: []int{h}},
		TensorSpec{Name: "dir.ln.bias", Shape: []int{h}},
		TensorSpec{Name: "dir.w1", Shape: []int{h, h}},
		TensorSpec{Name: "dir.b1", Shape: []int{h}},
		TensorSpec{Name: "dir.w2", Shape: []int{dirOut, h}},
		TensorSpec{Name: "dir.b2", Shape: []int{dirOut}},
		TensorSpec{Name: "scale.ln.weight", Shape: []int{h}},
		TensorSpec{Name: "scale.ln.bias", Shape: []int{h}},
		TensorSpec{Name: "scale.w1", Shape: []int{h, h}},
		TensorSpec{Name: "scale.b1", Shape: []int{h}},
		TensorSpec{Name: "scale.w2", Shape: []int{1, h}},
		TensorSpec{Name: "scale.b2", Shape: []int{1}},
	)
	return specs
}

// Returns total scalar parameter count.
func (c Config) ParamCount() int {
	total := 0
	for _, spec := range c.TensorSpecs() {
		total += spec.Elements()
	}
	return total
}

func isFinitePositive(v float32) bool {
	f := float64(v)
	return !math.IsNaN(f) && !math.IsInf(f, 0) && v > 0
}
