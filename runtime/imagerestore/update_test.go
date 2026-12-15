package imagerestore

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"math"
	"testing"

	"m31labs.dev/mll"
)

func TestApplyDenoiserUpdate(t *testing.T) {
	var payload []byte
	for _, spec := range tensorSpecs() {
		data := make([]byte, spec.size)
		switch spec.dtype {
		case mll.DTypeQ4:
			for i := range data {
				data[i] = byte(i)
			}
		case mll.DTypeF32:
			for i := 0; i < len(data); i += 4 {
				binary.LittleEndian.PutUint32(data[i:], math.Float32bits(0.05))
			}
		}
		payload = append(payload, data...)
	}
	base, err := Seal(payload)
	if err != nil {
		t.Fatal(err)
	}
	original, err := decode(base)
	if err != nil {
		t.Fatal(err)
	}
	digest := sha256.Sum256(base)
	for _, tc := range []struct {
		name string
		mode byte
		size int
	}{
		{"input-output", 0, 1839},
		{"affine", 1, 2031},
	} {
		t.Run(tc.name, func(t *testing.T) {
			update := append([]byte(updateMagic), digest[:]...)
			update = append(update, tc.mode)
			for _, i := range []int{0, LayerCount - 1} {
				layer := original.layers[i]
				weights := bytes.Clone(layer.Weight)
				binary.LittleEndian.PutUint16(weights, 0x3c00)
				update = append(update, weights...)
				update = append(update, layer.Bias...)
			}
			if tc.mode == 1 {
				for range (LayerCount - 2) * HiddenChannels {
					update = binary.LittleEndian.AppendUint16(update, 0x4000) // FP16 2.0
				}
				for range 2 * HiddenChannels {
					update = binary.LittleEndian.AppendUint16(update, 0x3400) // FP16 0.25
				}
			}
			sum := sha256.Sum256(update)
			update = append(update, sum[:]...)
			if len(update) != tc.size || len(update) > maxUpdateBytes {
				t.Fatalf("unexpected update size %d", len(update))
			}
			updated, err := applyUpdate(base, update)
			if err != nil {
				t.Fatal(err)
			}
			model, err := decode(updated)
			if err != nil {
				t.Fatal(err)
			}
			for i, layer := range model.layers {
				if i == 0 || i == LayerCount-1 {
					if binary.LittleEndian.Uint16(layer.Weight) != 0x3c00 {
						t.Fatal("endpoint weight update was lost")
					}
					continue
				}
				if !bytes.Equal(layer.Weight, original.layers[i].Weight) {
					t.Fatalf("updated layer %d changed packed Q4 coordinates", i)
				}
				wantScale := float32(0.05)
				var wantBias uint16
				if tc.mode == 1 {
					wantScale = 0.1
					if i >= LayerCount-3 {
						wantBias = 0x3400
					}
				}
				if math.Float32frombits(binary.LittleEndian.Uint32(layer.Scale)) != wantScale || binary.LittleEndian.Uint16(layer.Bias) != wantBias {
					t.Fatalf("unexpected folded scale or bias on body layer %d", i)
				}
			}
			if _, err := applyUpdate(updated, update); err == nil {
				t.Fatal("accepted an update with the wrong base digest")
			}
			update[len(update)-1] ^= 1
			if _, err := applyUpdate(base, update); err == nil {
				t.Fatal("accepted a corrupted update")
			}
		})
	}
}
