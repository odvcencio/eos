package imagerestore

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
)

const (
	updateMagic       = "EOSW4UP1"
	maxUpdateBytes    = 2048
	updateHeaderBytes = len(updateMagic) + sha256.Size + 1
	halfChannelBytes  = HiddenChannels * 2
)

// ApplyUpdateFiles reconstructs a sealed model with calibrated input/output
// layers and, optionally, calibrated scales and biases. It binds the update to
// the exact base artifact and preserves the original packed Q4 coordinate codes.
func ApplyUpdateFiles(basePath, updatePath string) ([]byte, error) {
	base, err := readBounded(basePath, maxModelBytes)
	if err != nil {
		return nil, err
	}
	update, err := readBounded(updatePath, maxUpdateBytes)
	if err != nil {
		return nil, err
	}
	return applyUpdate(base, update)
}

func applyUpdate(base, update []byte) ([]byte, error) {
	if len(update) < updateHeaderBytes+sha256.Size || len(update) > maxUpdateBytes || string(update[:len(updateMagic)]) != updateMagic {
		return nil, fmt.Errorf("invalid denoiser update header or length")
	}
	content, want := update[:len(update)-sha256.Size], update[len(update)-sha256.Size:]
	actual := sha256.Sum256(content)
	if !bytes.Equal(actual[:], want) {
		return nil, fmt.Errorf("denoiser update checksum does not match")
	}
	baseDigest := sha256.Sum256(base)
	if !bytes.Equal(baseDigest[:], content[len(updateMagic):updateHeaderBytes-1]) {
		return nil, fmt.Errorf("denoiser update targets a different base model")
	}
	mode := content[updateHeaderBytes-1]
	if mode > 1 {
		return nil, fmt.Errorf("unknown denoiser update mode %d", mode)
	}
	model, err := decode(base)
	if err != nil {
		return nil, err
	}
	body := content[updateHeaderBytes:]
	endpointsSize := 0
	for _, i := range []int{0, LayerCount - 1} {
		endpointsSize += len(model.layers[i].Weight) + len(model.layers[i].Bias)
	}
	expected := endpointsSize
	if mode == 1 {
		expected += (LayerCount - 2 + 2) * halfChannelBytes
	}
	if len(body) != expected {
		return nil, fmt.Errorf("denoiser update has %d payload bytes, want %d", len(body), expected)
	}
	for _, i := range []int{0, LayerCount - 1} {
		layer := &model.layers[i]
		w, b := len(layer.Weight), len(layer.Bias)
		layer.Weight, layer.Bias = body[:w], body[w:w+b]
		body = body[w+b:]
	}
	if mode == 1 {
		for i := 1; i < LayerCount-1; i++ {
			layer := &model.layers[i]
			scales := make([]byte, len(layer.Scale))
			for channel := range HiddenChannels {
				gain, err := positiveHalf(binary.LittleEndian.Uint16(body[channel*2:]))
				if err != nil {
					return nil, err
				}
				scale := math.Float32frombits(binary.LittleEndian.Uint32(layer.Scale[channel*4:]))
				binary.LittleEndian.PutUint32(scales[channel*4:], math.Float32bits(scale*gain))
			}
			layer.Scale = scales
			body = body[halfChannelBytes:]
		}
		// Bias replacement is limited to the two last body layers.
		model.layers[LayerCount-3].Bias = body[:halfChannelBytes]
		model.layers[LayerCount-2].Bias = body[halfChannelBytes:]
	}
	payload := make([]byte, 0, PayloadBytes)
	for _, layer := range model.layers {
		payload = append(payload, layer.Weight...)
		payload = append(payload, layer.Bias...)
		payload = append(payload, layer.Scale...)
	}
	return Seal(payload)
}

func positiveHalf(bits uint16) (float32, error) {
	if bits == 0 || bits >= 0x7c00 {
		return 0, fmt.Errorf("denoiser gain must be positive and finite")
	}
	exponent, fraction := int(bits>>10), int(bits&0x3ff)
	if exponent == 0 {
		return float32(math.Ldexp(float64(fraction), -24)), nil
	}
	return float32(math.Ldexp(float64(1024+fraction), exponent-25)), nil
}
