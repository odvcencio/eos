package imagerestore

import (
	"bytes"
	"encoding/binary"
	"math"
	"testing"

	"m31labs.dev/mll"
)

func TestSealedDenoiserRoundTrip(t *testing.T) {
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
	sealed, err := Seal(payload)
	if err != nil {
		t.Fatal(err)
	}
	model, err := decode(sealed)
	if err != nil {
		t.Fatal(err)
	}
	var roundTrip []byte
	for i := range LayerCount {
		layer := model.Layer(i)
		roundTrip = append(roundTrip, layer.Weight...)
		roundTrip = append(roundTrip, layer.Bias...)
		roundTrip = append(roundTrip, layer.Scale...)
	}
	if !bytes.Equal(roundTrip, payload) {
		t.Fatal("sealed denoiser changed its packed weight bytes")
	}
	sealed[len(sealed)-1] ^= 1
	if _, err := decode(sealed); err == nil {
		t.Fatal("denoiser accepted an MLL with a corrupted digest")
	}
}
