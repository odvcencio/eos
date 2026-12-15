package imagerestore

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"slices"
)

const (
	StrengthTileSize          = 16
	FineStrengthTileSize      = 8
	StrengthParameters        = 121
	ContextStrengthFeatures   = 16
	ContextStrengthParameters = 421
	strengthFormat            = "eos-denoiser-strength-v1"
	contextStrengthFormat     = "eos-denoiser-strength-v2"
	fineStrengthFormat        = "eos-denoiser-strength-v3"
)

// StrengthController selects an RGB residual strength per tile using a frozen
// network over local features and, optionally, its neighboring tiles.
type StrengthController struct {
	digest        [sha256.Size]byte
	scalar        float32
	interpolation float32
	context       bool
	tileSize      int
	parameters    []float32
}

func ReadStrengthController(path string) (*StrengthController, error) {
	data, err := readBounded(path, 16<<10)
	if err != nil {
		return nil, err
	}
	var profile struct {
		Format        string    `json:"format"`
		ModelSHA      string    `json:"model_sha256"`
		Scalar        *float32  `json:"scalar"`
		Interpolation *float32  `json:"interpolation"`
		Parameters    []float32 `json:"parameters"`
	}
	if err := json.Unmarshal(data, &profile); err != nil {
		return nil, fmt.Errorf("read denoiser strength controller: %w", err)
	}
	digest, err := hex.DecodeString(profile.ModelSHA)
	context := profile.Format == contextStrengthFormat || profile.Format == fineStrengthFormat
	tileSize := StrengthTileSize
	if profile.Format == fineStrengthFormat {
		tileSize = FineStrengthTileSize
	}
	params, interpolation := StrengthParameters, float32(1)
	if context {
		if profile.Interpolation == nil || !ValidStrength(*profile.Interpolation) {
			return nil, fmt.Errorf("invalid contextual strength interpolation")
		}
		params, interpolation = ContextStrengthParameters, *profile.Interpolation
	}
	if (!context && profile.Format != strengthFormat) || err != nil || len(digest) != sha256.Size || profile.Scalar == nil ||
		!ValidStrength(*profile.Scalar) || len(profile.Parameters) != params {
		return nil, fmt.Errorf("invalid denoiser strength controller")
	}
	for _, value := range profile.Parameters {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			return nil, fmt.Errorf("non-finite denoiser strength coefficient")
		}
	}
	return &StrengthController{digest: [sha256.Size]byte(digest), scalar: *profile.Scalar,
		interpolation: interpolation, context: context, tileSize: tileSize, parameters: profile.Parameters}, nil
}

func ValidStrength(value float32) bool { return value >= 0 && value <= 1 }

func (c *StrengthController) ValidateFor(model *Model) error {
	if model == nil || c.digest != model.digest || len(c.parameters) == 0 {
		return fmt.Errorf("denoiser strength controller targets a different model")
	}
	return nil
}

func (c *StrengthController) Parameters() []float32 { return slices.Clone(c.parameters) }

func (c *StrengthController) Scalar() float32 { return c.scalar }

func (c *StrengthController) Interpolation() float32 { return c.interpolation }

func (c *StrengthController) UsesContext() bool { return c.context }

func (c *StrengthController) TileSize() int { return c.tileSize }
