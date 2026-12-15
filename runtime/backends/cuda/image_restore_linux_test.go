//go:build linux && cgo

package cuda

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"

	"m31labs.dev/eos/runtime/imagerestore"
)

func TestTinyDenoiserCUDAOddShape(t *testing.T) {
	var payload []byte
	for layer := range imagerestore.LayerCount {
		if layer == 0 || layer == imagerestore.LayerCount-1 {
			inChannels, outChannels := 3, 16
			diagonal := uint16(0x3c00) // FP16 1.0
			if layer != 0 {
				inChannels, outChannels = 16, 3
				diagonal = 0xb800 // FP16 -0.5
			}
			weight := make([]byte, inChannels*outChannels*9*2)
			for c := range 3 {
				binary.LittleEndian.PutUint16(weight[2*((c*inChannels+c)*9+4):], diagonal)
			}
			payload = append(payload, weight...)
			payload = append(payload, make([]byte, outChannels*2)...)
			continue
		}
		weight := make([]byte, 16*16*9/2)
		for i := range weight {
			weight[i] = 0x88 // both codes encode zero
		}
		for c := range 3 {
			idx := (c*16+c)*9 + 4
			sign := byte(1)
			if layer == 2 {
				sign = 9 // code 1 encodes -7
			}
			weight[idx/2] ^= sign << (4 * (idx % 2))
		}
		payload = append(payload, weight...)
		payload = append(payload, make([]byte, 16*2)...)
		for range 16 {
			payload = binary.LittleEndian.AppendUint32(payload, math.Float32bits(1))
		}
	}
	artifact, err := imagerestore.Seal(payload)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "test.mll")
	if err := os.WriteFile(path, artifact, 0o600); err != nil {
		t.Fatal(err)
	}
	model, err := imagerestore.Read(path)
	if err != nil {
		t.Fatal(err)
	}
	// Distinguish an unavailable device from a kernel compilation failure.
	probe, err := newDeviceRuntime()
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	probe.close()
	const w, h = 37, 31
	runner, err := NewTinyDenoiser(model, w, h)
	if err != nil {
		t.Fatal(err)
	}
	defer runner.Close()
	input := make([]byte, w*h*3)
	for i := range input {
		input[i] = byte((i*149 + 23) % 256)
	}
	got := make([]float32, len(input))
	if err := runner.RunRGB(input, got); err != nil {
		t.Fatal(err)
	}
	hw, hh := (w+1)/2, (h+1)/2
	qw, qh := (hw+1)/2, (hh+1)/2
	rgb := func(x, y, c int) float64 { return float64(input[(y*w+x)*3+c]) / 255 }
	silu := func(x float64) float64 { return x / (1 + math.Exp(-x)) }
	for y := range h {
		for x := range w {
			for c := range 3 {
				hx, hy := x*hw/w, y*hh/h
				half := silu(silu(rgb(2*hx, 2*hy, c)))
				qx, qy := hx*qw/hw, hy*qh/hh
				body := silu(silu(-7 * silu(silu(rgb(4*qx, 4*qy, c)))))
				input := rgb(x, y, c)
				want := math.Max(0, input-0.5*(silu(input)+half+silu(body)))
				if diff := math.Abs(float64(got[(y*w+x)*3+c]) - want); diff > 0.0007 {
					t.Fatalf("pixel (%d,%d,%d) differs from reference by %g", x, y, c, diff)
				}
			}
		}
	}
	const strength = .25
	type strengthConfig struct {
		strength float32
		profile  *imagerestore.StrengthController
	}
	configs := []strengthConfig{{strength, nil}}
	for _, spec := range []struct {
		format             string
		parameters, hidden int
	}{{"eos-denoiser-strength-v1", imagerestore.StrengthParameters, 8},
		{"eos-denoiser-strength-v2", imagerestore.ContextStrengthParameters, 12},
		{"eos-denoiser-strength-v3", imagerestore.ContextStrengthParameters, 12}} {
		parameters := make([]float32, spec.parameters)
		parameters[len(parameters)-spec.hidden-1] = -.25 // Output bias reduces 0.5 to 0.25.
		profile, err := json.Marshal(map[string]any{"format": spec.format, "scalar": .5, "interpolation": .75,
			"model_sha256": fmt.Sprintf("%x", sha256.Sum256(artifact)), "parameters": parameters})
		if err != nil {
			t.Fatal(err)
		}
		profilePath := filepath.Join(t.TempDir(), "controller.json")
		if err := os.WriteFile(profilePath, profile, 0o600); err != nil {
			t.Fatal(err)
		}
		controller, err := imagerestore.ReadStrengthController(profilePath)
		if err != nil {
			t.Fatal(err)
		}
		configs = append(configs, strengthConfig{1, controller})
	}
	for _, cfg := range configs {
		adjusted, err := NewTinyDenoiserWithStrength(model, w, h, cfg.strength, cfg.profile)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(adjusted.Close)
		result := make([]float32, len(input))
		if err := adjusted.RunRGB(input, result); err != nil {
			t.Fatal(err)
		}
		for i, value := range result {
			noisy := float32(input[i]) / 255
			want := noisy + strength*(got[i]-noisy)
			if diff := math.Abs(float64(value - want)); math.IsNaN(diff) || diff > 2e-6 {
				t.Fatalf("strength at element %d yields %g, want %g", i, value, want)
			}
		}
	}
}
