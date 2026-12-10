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

// ParseConfigJSON decodes JSON config bytes, filling omitted fields with canonical
// NeDO v1 defaults before validation.
func ParseConfigJSON(data []byte) (Config, error) {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return Config{}, err
	}
	cfg := DefaultConfig(DefaultLatentDim)
	if err := json.Unmarshal(data, &cfg); err != nil {
		return Config{}, err
	}
	// If k_his was provided without input_dim, derive input_dim consistently.
	if _, hasInputDim := raw["input_dim"]; !hasInputDim {
		cfg.InputDim = 3 + 6*cfg.KHis
	}
	if _, hasScaleMin := raw["scale_min"]; !hasScaleMin {
		cfg.ScaleMin = DefaultScaleMin
	}
	if _, hasScaleMax := raw["scale_max"]; !hasScaleMax {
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

// Validate checks that every NeDO v1 configuration field is valid and consistent.
func (c Config) Validate() error {
	if c.Arch != ArchV1 {
		return fmt.Errorf("nedo: unsupported arch %q, want %q", c.Arch, ArchV1)
	}
	if c.LatentDim <= 0 || c.LatentDim > MaxLatentDim {
		return fmt.Errorf("nedo: latent_dim %d must be in [1, %d]", c.LatentDim, MaxLatentDim)
	}
	if c.KHis < 0 || c.KHis > MaxKHis {
		return fmt.Errorf("nedo: k_his %d must be in [0, %d]", c.KHis, MaxKHis)
	}
	wantInput := 3 + 6*c.KHis
	if c.InputDim != wantInput {
		return fmt.Errorf("nedo: input_dim %d does not match 3 + 6*k_his (%d)", c.InputDim, wantInput)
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
	return nil
}

// TensorSpecs returns the ordered canonical list of all 22 parameter tensors for c.
func (c Config) TensorSpecs() []TensorSpec {
	h := c.LatentDim
	f := c.InputDim
	h4 := 4 * h
	return []TensorSpec{
		{Name: "enc.w1", Shape: []int{h, f}},
		{Name: "enc.b1", Shape: []int{h}},
		{Name: "enc.w2", Shape: []int{h, h}},
		{Name: "enc.b2", Shape: []int{h}},

		{Name: "agg.ln.weight", Shape: []int{h}},
		{Name: "agg.ln.bias", Shape: []int{h}},
		{Name: "agg.w1", Shape: []int{h4, h}},
		{Name: "agg.b1", Shape: []int{h4}},
		{Name: "agg.w2", Shape: []int{h, h4}},
		{Name: "agg.b2", Shape: []int{h}},

		{Name: "dir.ln.weight", Shape: []int{h}},
		{Name: "dir.ln.bias", Shape: []int{h}},
		{Name: "dir.w1", Shape: []int{h, h}},
		{Name: "dir.b1", Shape: []int{h}},
		{Name: "dir.w2", Shape: []int{3, h}},
		{Name: "dir.b2", Shape: []int{3}},

		{Name: "scale.ln.weight", Shape: []int{h}},
		{Name: "scale.ln.bias", Shape: []int{h}},
		{Name: "scale.w1", Shape: []int{h, h}},
		{Name: "scale.b1", Shape: []int{h}},
		{Name: "scale.w2", Shape: []int{1, h}},
		{Name: "scale.b2", Shape: []int{1}},
	}
}

// ParamCount returns the exact total number of scalar parameters across all 22 tensors:
// 11*H^2 + (InputDim + 19)*H + 4.
// For H=96, InputDim=21: 105,220 parameters.
// For H=32, InputDim=21: 12,548 parameters.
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
