// Package nrc implements Eos's Tiny Neural Radiance Cache (NRC), a compact
// online-trained MLP mapping 3D surface hit attributes and frequency-encoded
// positions to linear HDR indirect radiance.
package nrc

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
)

const (
	// ArchV1 identifies Eos's canonical tiny Neural Radiance Cache architecture.
	ArchV1 = "eos_nrc_v1"

	// DefaultHiddenDim is the canonical MLP hidden width (64 neurons).
	DefaultHiddenDim = 64
	// MaxHiddenDim is the upper hidden width supported by the WebGPU NRC kernels.
	MaxHiddenDim = 64

	// DefaultNumLayers is the canonical number of hidden layers (4 hidden layers
	// followed by a 3-channel linear HDR output projection).
	DefaultNumLayers = 4
	// MaxNumLayers is the upper hidden layer count supported by the WebGPU NRC kernels.
	MaxNumLayers = 4

	// DefaultFreqBands is the canonical number of sinusoidal frequency bands for 3D position.
	// 6 bands * 3 axes * 2 (sin, cos) = 36 position features + 12 surface/view features = 48.
	DefaultFreqBands = 6
	// SurfaceFeatureDim is the number of non-positional surface & view features:
	// viewDir(3) + normal(3) + roughness(1) + roughness^2(1) + dot(n,v)(1) + albedo(3) = 12.
	SurfaceFeatureDim = 12
	// DefaultInputDim is the canonical encoded input width (36 + 12 = 48).
	DefaultInputDim = DefaultFreqBands*6 + SurfaceFeatureDim
	// DefaultOutputDim is the linear HDR RGB radiance output width.
	DefaultOutputDim = 3

	// ActivationReLU selects ReLU hidden activations (matching Müller et al. NRC).
	ActivationReLU = "relu"
	// ActivationGELU selects tanh-approximated GELU hidden activations.
	ActivationGELU = "gelu"

	// OutputActSoftplus maps output logits to strictly non-negative HDR radiance smoothly.
	OutputActSoftplus = "softplus"
	// OutputActReLU clamps output logits to max(0, x).
	OutputActReLU = "relu"

	// DefaultLearningRate matches Müller et al. online NRC Adam learning rate.
	DefaultLearningRate float32 = 1e-2
	// DefaultGradClip bounds per-element parameter gradients during online updates.
	DefaultGradClip float32 = 1.0
	// DefaultAdamBeta1 is the Adam first-moment decay rate.
	DefaultAdamBeta1 float32 = 0.9
	// DefaultAdamBeta2 is the Adam second-moment decay rate (fast adaptation for online NRC).
	DefaultAdamBeta2 float32 = 0.99
	// DefaultAdamEps is the Adam numerical stability epsilon.
	DefaultAdamEps float32 = 1e-6
)

// Config defines the architecture and online-learning hyperparameters of an Eos NRC network.
type Config struct {
	Arch         string  `json:"arch"`
	HiddenDim    int     `json:"hidden_dim"`
	NumLayers    int     `json:"num_layers"`
	FreqBands    int     `json:"freq_bands"`
	InputDim     int     `json:"input_dim"`
	OutputDim    int     `json:"output_dim"`
	Activation   string  `json:"activation"`
	OutputAct    string  `json:"output_act"`
	LearningRate float32 `json:"learning_rate"`
	GradClip     float32 `json:"grad_clip,omitempty"`
}

// TensorSpec describes one canonical named NRC parameter tensor.
type TensorSpec struct {
	Name  string
	Shape []int
}

// Elements returns the total scalar element count of s.Shape.
func (s TensorSpec) Elements() int {
	n := 1
	for _, d := range s.Shape {
		n *= d
	}
	return n
}

// DefaultConfig returns the canonical Eos NRC v1 configuration:
// 48-dim encoded input -> 4x64 ReLU hidden layers -> 3-channel softplus HDR RGB.
// Total parameters: 15,811 (15,552 weights + 259 biases ≈ 31.6 KB in FP16).
func DefaultConfig() Config {
	return Config{
		Arch:         ArchV1,
		HiddenDim:    DefaultHiddenDim,
		NumLayers:    DefaultNumLayers,
		FreqBands:    DefaultFreqBands,
		InputDim:     DefaultInputDim,
		OutputDim:    DefaultOutputDim,
		Activation:   ActivationReLU,
		OutputAct:    OutputActSoftplus,
		LearningRate: DefaultLearningRate,
		GradClip:     DefaultGradClip,
	}
}

// LoadConfigJSON reads and validates an NRC JSON config file.
func LoadConfigJSON(path string) (Config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Config{}, fmt.Errorf("read nrc config %s: %w", path, err)
	}
	cfg, err := ParseConfigJSON(data)
	if err != nil {
		return Config{}, fmt.Errorf("parse nrc config %s: %w", path, err)
	}
	return cfg, nil
}

// ParseConfigJSON decodes JSON config bytes, filling omitted fields with defaults.
func ParseConfigJSON(data []byte) (Config, error) {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return Config{}, err
	}
	cfg := DefaultConfig()
	if err := json.Unmarshal(data, &cfg); err != nil {
		return Config{}, err
	}
	if _, hasInput := raw["input_dim"]; !hasInput {
		cfg.InputDim = cfg.FreqBands*6 + SurfaceFeatureDim
	}
	if _, hasGradClip := raw["grad_clip"]; !hasGradClip {
		cfg.GradClip = DefaultGradClip
	}
	if err := cfg.Validate(); err != nil {
		return Config{}, err
	}
	return cfg, nil
}

// EffectiveGradClip returns the gradient clipping magnitude, falling back to DefaultGradClip.
func (c Config) EffectiveGradClip() float32 {
	if c.GradClip <= 0 {
		return DefaultGradClip
	}
	return c.GradClip
}

// Validate checks that every NRC configuration field is valid and consistent.
func (c Config) Validate() error {
	if c.Arch != ArchV1 {
		return fmt.Errorf("nrc: unsupported arch %q, want %q", c.Arch, ArchV1)
	}
	if c.HiddenDim <= 0 || c.HiddenDim > MaxHiddenDim {
		return fmt.Errorf("nrc: hidden_dim %d must be in [1, %d]", c.HiddenDim, MaxHiddenDim)
	}
	if c.NumLayers <= 0 || c.NumLayers > MaxNumLayers {
		return fmt.Errorf("nrc: num_layers %d must be in [1, %d]", c.NumLayers, MaxNumLayers)
	}
	if c.FreqBands <= 0 || c.FreqBands > 8 {
		return fmt.Errorf("nrc: freq_bands %d must be in [1, 8]", c.FreqBands)
	}
	wantInput := c.FreqBands*6 + SurfaceFeatureDim
	if c.InputDim != wantInput {
		return fmt.Errorf("nrc: input_dim %d does not match 6*freq_bands + %d (%d)", c.InputDim, SurfaceFeatureDim, wantInput)
	}
	if c.OutputDim != DefaultOutputDim {
		return fmt.Errorf("nrc: output_dim %d must be %d", c.OutputDim, DefaultOutputDim)
	}
	if c.Activation != ActivationReLU && c.Activation != ActivationGELU {
		return fmt.Errorf("nrc: unsupported activation %q (want %q or %q)", c.Activation, ActivationReLU, ActivationGELU)
	}
	if c.OutputAct != OutputActSoftplus && c.OutputAct != OutputActReLU {
		return fmt.Errorf("nrc: unsupported output_act %q (want %q or %q)", c.OutputAct, OutputActSoftplus, OutputActReLU)
	}
	if !isFinitePositive(c.LearningRate) {
		return fmt.Errorf("nrc: learning_rate %v must be finite and > 0", c.LearningRate)
	}
	if c.GradClip != 0 && !isFinitePositive(c.GradClip) {
		return fmt.Errorf("nrc: grad_clip %v must be finite and > 0", c.GradClip)
	}
	return nil
}

// TensorSpecs returns the ordered canonical list of parameter tensors for c.
func (c Config) TensorSpecs() []TensorSpec {
	specs := make([]TensorSpec, 0, 2*(c.NumLayers+1))
	inDim := c.InputDim
	for i := 0; i < c.NumLayers; i++ {
		specs = append(specs,
			TensorSpec{Name: fmt.Sprintf("layer%d.w", i), Shape: []int{c.HiddenDim, inDim}},
			TensorSpec{Name: fmt.Sprintf("layer%d.b", i), Shape: []int{c.HiddenDim}},
		)
		inDim = c.HiddenDim
	}
	specs = append(specs,
		TensorSpec{Name: "out.w", Shape: []int{c.OutputDim, c.HiddenDim}},
		TensorSpec{Name: "out.b", Shape: []int{c.OutputDim}},
	)
	return specs
}

// ParamCount returns the exact total number of scalar parameters across all layers.
// For default config (InputDim=48, HiddenDim=64, NumLayers=4, OutputDim=3):
// 48*64 + 64 + 3*(64*64 + 64) + 3*64 + 3 = 15,811 parameters (~31.6 KB FP16).
func (c Config) ParamCount() int {
	total := 0
	for _, spec := range c.TensorSpecs() {
		total += spec.Elements()
	}
	return total
}

// FP16Bytes returns the raw FP16 parameter storage footprint in bytes.
func (c Config) FP16Bytes() int {
	return c.ParamCount() * 2
}

func isFinitePositive(v float32) bool {
	f := float64(v)
	return !math.IsNaN(f) && !math.IsInf(f, 0) && v > 0
}
