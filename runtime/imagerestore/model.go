// Package imagerestore defines the sealed weights and pixel contract for Eos's
// fixed, six-convolution sRGB restoration model.
package imagerestore

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"slices"

	"m31labs.dev/mll"
)

const ModelName = "eos-tiny-denoiser-w4-v1"
const HiddenChannels = 16
const LayerCount = 6
const PayloadBytes = 6758
const maxModelBytes = 64 << 10

var layerNames = [LayerCount]string{"stem", "down1", "down2", "body", "up", "head"}

type Layer struct {
	Weight []byte // OIHW, FP16 ends or packed offset-binary Q4 body
	Bias   []byte // little-endian FP16
	Scale  []byte // little-endian FP32 scale per output channel for Q4
}

type Model struct {
	layers [LayerCount]Layer
	digest [sha256.Size]byte
}

func (m *Model) Layer(index int) Layer { return m.layers[index] }

func RGBBytes(width, height int) (int, error) {
	if width < 1 || height < 1 || width > 8192 || height > 8192 {
		return 0, fmt.Errorf("denoiser dimensions %dx%d must be in [1, 8192]", width, height)
	}
	return width * height * 3, nil
}

type tensorSpec struct {
	name  string
	dtype mll.DType
	shape []uint64
	size  int
}

// Payload order is stem, down1, down2, body, up, head. Each layer has weight,
// bias, and, for the four Q4 layers, FP32 per-output-channel scales.
func tensorSpecs() []tensorSpec {
	var specs []tensorSpec
	for i, name := range layerNames {
		in, out := HiddenChannels, HiddenChannels
		if i == 0 {
			in = 3
		}
		if i == LayerCount-1 {
			out = 3
		}
		shape := []uint64{uint64(out), uint64(in), 3, 3}
		weightCount := in * out * 9
		dtype, size := mll.DTypeQ4, weightCount/2
		if i == 0 || i == LayerCount-1 {
			dtype, size = mll.DTypeF16, weightCount*2
		}
		vector := []uint64{uint64(out)}
		specs = append(specs, tensorSpec{name + ".weight", dtype, shape, size},
			tensorSpec{name + ".bias", mll.DTypeF16, vector, out * 2})
		if dtype == mll.DTypeQ4 {
			specs = append(specs, tensorSpec{name + ".scale", mll.DTypeF32, vector, out * 4})
		}
	}
	return specs
}

func validateValues(spec tensorSpec, data []byte) error {
	acceptable := true
	switch spec.dtype {
	case mll.DTypeF16:
		for i := 0; i < len(data); i += 2 {
			acceptable = acceptable && binary.LittleEndian.Uint16(data[i:])&0x7c00 != 0x7c00
		}
	case mll.DTypeF32:
		for i := 0; i < len(data); i += 4 {
			v := math.Float32frombits(binary.LittleEndian.Uint32(data[i:]))
			acceptable = acceptable && v > 0 && !math.IsInf(float64(v), 1)
		}
	}
	if !acceptable {
		return fmt.Errorf("denoiser tensor %q has invalid values", spec.name)
	}
	return nil
}

func Seal(payload []byte) ([]byte, error) {
	if len(payload) != PayloadBytes {
		return nil, fmt.Errorf("denoiser weight payload has %d bytes, want %d", len(payload), PayloadBytes)
	}
	artifact := mll.NewSealedArtifact(ModelName)
	cursor := 0
	for _, spec := range tensorSpecs() {
		data := payload[cursor : cursor+spec.size]
		if err := validateValues(spec, data); err != nil {
			return nil, err
		}
		if err := artifact.AddTensor(spec.name, spec.dtype, spec.shape, data); err != nil {
			return nil, err
		}
		cursor += spec.size
	}
	data, _, err := artifact.Marshal()
	return data, err
}

func Read(path string) (*Model, error) {
	data, err := readBounded(path, maxModelBytes)
	if err != nil {
		return nil, err
	}
	return decode(data)
}

func readBounded(path string, limit int) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	data, err := io.ReadAll(io.LimitReader(f, int64(limit)+1))
	if err != nil {
		return nil, err
	}
	if len(data) > limit {
		return nil, fmt.Errorf("denoiser file exceeds %d bytes", limit)
	}
	return data, nil
}

// The shared MLL tensor parser expects bounded directory entries. Check the
// fixed tensor count and each record before constructing any tensor views.
func validateTensorBounds(data []byte, count int) error {
	if len(data) < 4 || int(binary.LittleEndian.Uint32(data)) != count {
		return fmt.Errorf("denoiser MLL has the wrong tensor count")
	}
	cursor := 4
	for range count {
		if len(data)-cursor < 9 {
			return fmt.Errorf("truncated denoiser tensor header")
		}
		rank := binary.LittleEndian.Uint32(data[cursor+5:])
		if rank != 1 && rank != 4 {
			return fmt.Errorf("invalid denoiser tensor rank %d", rank)
		}
		meta := cursor + 9 + int(rank)*8
		if len(data)-meta < 20 {
			return fmt.Errorf("truncated denoiser tensor metadata")
		}
		offset := binary.LittleEndian.Uint64(data[meta:])
		size := binary.LittleEndian.Uint64(data[meta+8:])
		end := uint64(len(data))
		if offset > end || size > end-offset {
			return fmt.Errorf("denoiser tensor body extends beyond its section")
		}
		cursor = meta + 20
	}
	return nil
}

func decode(data []byte) (*Model, error) {
	r, err := mll.ReadBytes(data, mll.WithDigestVerification())
	if err != nil {
		return nil, err
	}
	if r.Profile() != mll.ProfileSealed {
		return nil, fmt.Errorf("denoiser requires a sealed MLL")
	}
	strg, _ := r.Section(mll.TagSTRG)
	headBody, _ := r.Section(mll.TagHEAD)
	tnsr, _ := r.Section(mll.TagTNSR)
	specs := tensorSpecs()
	if err := validateTensorBounds(tnsr, len(specs)); err != nil {
		return nil, err
	}
	// This schema uses a small, bounded string table. Check declared lengths
	// before handing the section to the shared MLL decoder.
	if len(strg) < 4 {
		return nil, fmt.Errorf("denoiser MLL is missing the string table")
	}
	count := int(binary.LittleEndian.Uint32(strg))
	strings := strg[4:]
	for i := 0; i < count; i++ {
		if len(strings) < 4 || uint64(binary.LittleEndian.Uint32(strings)) > uint64(len(strings)-4) {
			return nil, fmt.Errorf("denoiser MLL has an invalid string table")
		}
		strings = strings[4+int(binary.LittleEndian.Uint32(strings)):]
	}
	names, err := mll.ReadStringTable(strg)
	if err != nil {
		return nil, err
	}
	head, err := mll.ReadHeadSection(headBody)
	if err != nil {
		return nil, err
	}
	if names.At(head.Name) != ModelName {
		return nil, fmt.Errorf("expected %s model, got %q", ModelName, names.At(head.Name))
	}
	tensors, err := mll.ReadTnsrSection(tnsr)
	if err != nil {
		return nil, err
	}
	// Verify bindings by name and shape rather than tensor section order.
	byName := make(map[string]mll.TensorEntry, len(specs))
	for _, entry := range tensors.Tensors {
		name := names.At(entry.NameIdx)
		if _, found := byName[name]; found {
			return nil, fmt.Errorf("duplicate denoiser tensor %q", name)
		}
		byName[name] = entry
	}
	for _, spec := range specs {
		entry, found := byName[spec.name]
		if !found || entry.DType != spec.dtype || !slices.Equal(entry.Shape, spec.shape) || len(entry.Data) != spec.size {
			return nil, fmt.Errorf("invalid denoiser tensor %q", spec.name)
		}
		if err := validateValues(spec, entry.Data); err != nil {
			return nil, err
		}
	}
	model := &Model{digest: sha256.Sum256(data)}
	for i, name := range layerNames {
		model.layers[i] = Layer{byName[name+".weight"].Data, byName[name+".bias"].Data, byName[name+".scale"].Data}
	}
	return model, nil
}
