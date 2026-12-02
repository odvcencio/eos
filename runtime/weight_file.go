package eosruntime

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
	mll "m31labs.dev/mll"
)

// WeightFileVersion identifies the serialized Eos weight file schema.
const WeightFileVersion = "manta/weights/v0alpha1"

var tagXWGT = [4]byte{'X', 'W', 'G', 'T'}

// WeightFile stores named runtime tensors for package loading.
type WeightFile struct {
	Version string                     `json:"version"`
	Weights map[string]*backend.Tensor `json:"weights"`
}

type weightFileMLLMetadata struct {
	Version            string               `json:"version"`
	LogicalTensorDType map[string]string    `json:"logical_tensor_dtypes,omitempty"`
	TensorScales       map[string]float32   `json:"tensor_scales,omitempty"`
	TensorRowScales    map[string][]float32 `json:"tensor_row_scales,omitempty"`
}

// WeightFileWriteOptions configures how WeightFile MLL containers are encoded.
type WeightFileWriteOptions struct {
	// PackQuantizedWeights encodes q8/q4 tensors as packed 1-byte/4-bit MLL
	// storage payloads paired with per-tensor (or per-row) dequantization
	// scales in XWGT.
	PackQuantizedWeights bool
	// PerRowScales encodes 2D q8/q4 tensors with independent per-row absmax
	// scales in XWGT when PackQuantizedWeights is enabled.
	PerRowScales bool
}

// DefaultWeightFilePath returns the conventional sibling weight path for an artifact.
func DefaultWeightFilePath(artifactPath string) string {
	return defaultManifestPath(artifactPath, ".weights.mll")
}

// NewWeightFile clones the provided named tensors into a serializable weight file.
func NewWeightFile(weights map[string]*backend.Tensor) WeightFile {
	out := WeightFile{
		Version: WeightFileVersion,
		Weights: make(map[string]*backend.Tensor, len(weights)),
	}
	for name, tensor := range weights {
		if tensor == nil {
			continue
		}
		out.Weights[name] = tensor.Clone()
	}
	return out
}

// Validate checks the serialized weight file contract.
func (w WeightFile) Validate() error {
	if w.Version == "" {
		return fmt.Errorf("weight file version is required")
	}
	if w.Version != WeightFileVersion {
		return fmt.Errorf("weight file version %q is not supported, want %q", w.Version, WeightFileVersion)
	}
	if len(w.Weights) == 0 {
		return fmt.Errorf("weight file has no weights")
	}
	for name, tensor := range w.Weights {
		if name == "" {
			return fmt.Errorf("weight name is required")
		}
		if tensor == nil {
			return fmt.Errorf("weight %q is nil", name)
		}
		if tensor.DType == "" {
			return fmt.Errorf("weight %q dtype is required", name)
		}
		if len(tensor.Shape) == 0 {
			return fmt.Errorf("weight %q shape is required", name)
		}
	}
	return nil
}

// WriteFile writes the weight file as an MLL weights-only container.
func (w WeightFile) WriteFile(path string) error {
	return w.WriteFileWithOptions(path, WeightFileWriteOptions{})
}

// WriteFileWithOptions writes the weight file as an MLL weights-only container
// using the supplied encoding options.
func (w WeightFile) WriteFileWithOptions(path string, opts WeightFileWriteOptions) error {
	if err := w.Validate(); err != nil {
		return err
	}
	data, err := encodeWeightFileMLLWithOptions(w, opts)
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}

// ReadWeightFile reads a serialized MLL weight file.
func ReadWeightFile(path string) (WeightFile, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return WeightFile{}, err
	}
	if !eosartifact.IsMLLBytes(data) {
		return WeightFile{}, fmt.Errorf("weight file %q is not an MLL file", path)
	}
	return decodeWeightFileMLL(data)
}

// LoadOptions converts a weight file into runtime load options.
func (w WeightFile) LoadOptions() []LoadOption {
	if len(w.Weights) == 0 {
		return nil
	}
	names := make([]string, 0, len(w.Weights))
	for name := range w.Weights {
		names = append(names, name)
	}
	sort.Strings(names)
	opts := make([]LoadOption, 0, len(names))
	for _, name := range names {
		opts = append(opts, WithWeight(name, w.Weights[name].Clone()))
	}
	return opts
}

func encodeWeightFileMLL(weights WeightFile) ([]byte, error) {
	return encodeWeightFileMLLWithOptions(weights, WeightFileWriteOptions{})
}

func encodeWeightFileMLLWithOptions(weights WeightFile, opts WeightFileWriteOptions) ([]byte, error) {
	strg := mll.NewStringTableBuilder()
	strg.Intern("")
	typeBuilder := mll.NewTypeBuilder()
	parmBuilder := mll.NewParmBuilder()
	tnsrBuilder := mll.NewTnsrBuilder()
	logicalDTypes := map[string]string{}
	tensorScales := map[string]float32{}
	var tensorRowScales map[string][]float32

	names := make([]string, 0, len(weights.Weights))
	for name := range weights.Weights {
		names = append(names, name)
	}
	sort.Strings(names)

	for _, name := range names {
		tensor := weights.Weights[name]
		if tensor == nil {
			continue
		}
		shape, err := intShapeToMLLShape(strg, tensor.Shape)
		if err != nil {
			return nil, fmt.Errorf("weight %q shape: %w", name, err)
		}
		var storageDType mll.DType
		var raw []byte
		if opts.PackQuantizedWeights && (tensor.DType == "q8" || tensor.DType == "q4") {
			if opts.PerRowScales && len(tensor.Shape) == 2 && tensor.Shape[0] > 1 && tensor.Shape[1] > 0 {
				var rowScales []float32
				storageDType, raw, rowScales, err = packQuantizedTensorStoragePerRow(tensor)
				if err != nil {
					return nil, fmt.Errorf("weight %q pack per-row: %w", name, err)
				}
				if tensorRowScales == nil {
					tensorRowScales = map[string][]float32{}
				}
				logicalDTypes[name] = tensor.DType
				tensorRowScales[name] = rowScales
			} else {
				var scale float32
				storageDType, raw, scale, err = packQuantizedTensorStorage(tensor)
				if err != nil {
					return nil, fmt.Errorf("weight %q pack: %w", name, err)
				}
				logicalDTypes[name] = tensor.DType
				tensorScales[name] = scale
			}
		} else {
			var widened bool
			storageDType, raw, widened, err = encodeTensorStorage(tensor)
			if err != nil {
				return nil, fmt.Errorf("weight %q encode: %w", name, err)
			}
			if widened {
				logicalDTypes[name] = tensor.DType
			}
		}
		nameIdx := strg.Intern(name)
		typeIndex := typeBuilder.AddTensorType(nameIdx, storageDType, shape)
		parmBuilder.Add(mll.ParmDecl{
			NameIdx: nameIdx,
			TypeRef: mll.Ref{Tag: mll.TagTYPE, Index: typeIndex},
		})
		shape64 := make([]uint64, len(tensor.Shape))
		for i, dim := range tensor.Shape {
			if dim < 0 {
				return nil, fmt.Errorf("weight %q dim %d is negative", name, dim)
			}
			shape64[i] = uint64(dim)
		}
		tnsrBuilder.Add(mll.TensorEntry{
			NameIdx: nameIdx,
			DType:   storageDType,
			Shape:   shape64,
			Data:    raw,
		})
	}

	head := mll.HeadSection{
		Name:        strg.Intern("manta-weights"),
		Description: strg.Intern("Eos weight container"),
		Metadata: []mll.HeadMetadataEntry{
			headStringMeta(strg, "weight_file_version", weights.Version),
			headIntMeta(strg, "weight_count", int64(len(names))),
		},
	}
	metaBody, err := json.Marshal(weightFileMLLMetadata{
		Version:            weights.Version,
		LogicalTensorDType: logicalDTypes,
		TensorScales:       tensorScales,
		TensorRowScales:    tensorRowScales,
	})
	if err != nil {
		return nil, err
	}

	sections := make([]mll.SectionInput, 0, 6)
	if body, digestBody, err := encodeHeadSection(head, mll.ProfileWeightsOnly); err != nil {
		return nil, err
	} else {
		sections = append(sections, mll.SectionInput{
			Tag:           mll.TagHEAD,
			Body:          body,
			DigestBody:    digestBody,
			Flags:         mll.SectionFlagRequired,
			SchemaVersion: 1,
		})
	}
	if body, err := encodeSection(strg.Write); err != nil {
		return nil, err
	} else {
		sections = append(sections, mll.SectionInput{Tag: mll.TagSTRG, Body: body, Flags: mll.SectionFlagRequired, SchemaVersion: 1})
	}
	if body, err := encodeSection(typeBuilder.Write); err != nil {
		return nil, err
	} else {
		sections = append(sections, mll.SectionInput{Tag: mll.TagTYPE, Body: body, SchemaVersion: 1})
	}
	if body, err := encodeSection(parmBuilder.Write); err != nil {
		return nil, err
	} else {
		sections = append(sections, mll.SectionInput{Tag: mll.TagPARM, Body: body, Flags: mll.SectionFlagRequired, SchemaVersion: 1})
	}
	if body, err := encodeSection(tnsrBuilder.Write); err != nil {
		return nil, err
	} else {
		sections = append(sections, mll.SectionInput{Tag: mll.TagTNSR, Body: body, Flags: mll.SectionFlagRequired | mll.SectionFlagAligned, SchemaVersion: 1})
	}
	sections = append(sections, mll.SectionInput{
		Tag:           tagXWGT,
		Body:          metaBody,
		Flags:         mll.SectionFlagSkippable | mll.SectionFlagSchemaless,
		SchemaVersion: 1,
	})

	return mll.WriteToBytes(mll.ProfileWeightsOnly, mll.V1_0, sections)
}

func decodeWeightFileMLL(data []byte) (WeightFile, error) {
	reader, err := mll.ReadBytes(data, mll.WithDigestVerification())
	if err != nil {
		return WeightFile{}, err
	}
	if reader.Profile() != mll.ProfileWeightsOnly {
		return WeightFile{}, fmt.Errorf("weight file profile = %d, want %d", reader.Profile(), mll.ProfileWeightsOnly)
	}
	meta := weightFileMLLMetadata{Version: WeightFileVersion}
	if body, ok := reader.Section(tagXWGT); ok {
		if err := json.Unmarshal(body, &meta); err != nil {
			return WeightFile{}, err
		}
	}
	return decodeWeightFileFromMLLReader(reader, meta.Version, meta.LogicalTensorDType, meta.TensorScales, meta.TensorRowScales)
}

func decodeWeightFileFromMLLReader(reader *mll.Reader, version string, logicalTensorDTypes map[string]string, tensorScales map[string]float32, tensorRowScales ...map[string][]float32) (WeightFile, error) {
	if reader == nil {
		return WeightFile{}, fmt.Errorf("nil MLL reader")
	}
	var rowScalesMap map[string][]float32
	if len(tensorRowScales) > 0 {
		rowScalesMap = tensorRowScales[0]
	}
	strgBody, ok := reader.Section(mll.TagSTRG)
	if !ok {
		return WeightFile{}, fmt.Errorf("weight file missing STRG section")
	}
	strg, err := mll.ReadStringTable(strgBody)
	if err != nil {
		return WeightFile{}, err
	}
	tnsrBody, ok := reader.Section(mll.TagTNSR)
	if !ok {
		return WeightFile{}, fmt.Errorf("weight file missing TNSR section")
	}
	tnsr, err := mll.ReadTnsrSection(tnsrBody)
	if err != nil {
		return WeightFile{}, err
	}
	if version == "" {
		version = WeightFileVersion
	}
	weights := WeightFile{
		Version: version,
		Weights: make(map[string]*backend.Tensor, len(tnsr.Tensors)),
	}
	for _, entry := range tnsr.Tensors {
		name := strg.At(entry.NameIdx)
		if name == "" {
			return WeightFile{}, fmt.Errorf("weight tensor missing name for index %d", entry.NameIdx)
		}
		logical := logicalTensorDTypes[name]
		tensor, err := decodeTensorEntry(entry, logical, tensorScales[name], rowScalesMap[name])
		if err != nil {
			return WeightFile{}, fmt.Errorf("decode weight %q: %w", name, err)
		}
		weights.Weights[name] = tensor
	}
	if err := weights.Validate(); err != nil {
		return WeightFile{}, err
	}
	return weights, nil
}

func intShapeToMLLShape(strg *mll.StringTable, shape []int) ([]mll.Dimension, error) {
	out := make([]mll.Dimension, len(shape))
	for i, dim := range shape {
		if dim <= 0 {
			return nil, fmt.Errorf("shape dim %d must be positive", dim)
		}
		out[i] = mll.DimLiteral(int64(dim))
		_ = strg
	}
	return out, nil
}

func decodeTensorEntry(entry mll.TensorEntry, logicalDType string, scale float32, rowScalesOpt ...[]float32) (*backend.Tensor, error) {
	shape := make([]int, len(entry.Shape))
	for i, dim := range entry.Shape {
		if dim > math.MaxInt {
			return nil, fmt.Errorf("shape dim %d overflows int", dim)
		}
		shape[i] = int(dim)
	}
	var rowScales []float32
	if len(rowScalesOpt) > 0 && len(rowScalesOpt[0]) > 0 {
		rowScales = rowScalesOpt[0]
	}
	// Packed quantized payloads are identified by their storage dtype and
	// dequantized to float32 on the fake-quant grid they were packed from.
	if entry.DType == mll.DTypeQ8 || entry.DType == mll.DTypeQ4 {
		return decodePackedQuantizedTensorEntry(entry.DType, shape, entry.Data, scale, rowScales)
	}
	dtype := logicalDType
	if dtype == "" {
		var err error
		dtype, err = mllDTypeToEos(entry.DType)
		if err != nil {
			return nil, err
		}
	}
	switch dtype {
	case "i32":
		if len(entry.Data)%4 != 0 {
			return nil, fmt.Errorf("i32 tensor data length %d is not aligned", len(entry.Data))
		}
		data := make([]int32, len(entry.Data)/4)
		for i := range data {
			data[i] = int32(binary.LittleEndian.Uint32(entry.Data[i*4:]))
		}
		return backend.NewTensorI32(shape, data), nil
	case "i64":
		if len(entry.Data)%8 != 0 {
			return nil, fmt.Errorf("i64 tensor data length %d is not aligned", len(entry.Data))
		}
		data := make([]int64, len(entry.Data)/8)
		for i := range data {
			data[i] = int64(binary.LittleEndian.Uint64(entry.Data[i*8:]))
		}
		return backend.NewTensorI64(shape, data), nil
	case "f16":
		if len(entry.Data)%2 != 0 {
			return nil, fmt.Errorf("f16 tensor data length %d is not aligned", len(entry.Data))
		}
		data := make([]float32, len(entry.Data)/2)
		for i := range data {
			data[i] = halfToFloat32(binary.LittleEndian.Uint16(entry.Data[i*2:]))
		}
		return backend.NewTensorF16(shape, data), nil
	case "f32", "q4", "q8":
		if len(entry.Data)%4 != 0 {
			return nil, fmt.Errorf("%s tensor data length %d is not aligned", dtype, len(entry.Data))
		}
		data := make([]float32, len(entry.Data)/4)
		for i := range data {
			data[i] = math.Float32frombits(binary.LittleEndian.Uint32(entry.Data[i*4:]))
		}
		switch dtype {
		case "q4":
			return backend.NewTensorQ4(shape, data), nil
		case "q8":
			return backend.NewTensorQ8(shape, data), nil
		default:
			return backend.NewTensorF32(shape, data), nil
		}
	default:
		return nil, fmt.Errorf("unsupported tensor dtype %q", dtype)
	}
}

// requireAllZeroPackedPayload rejects packed payloads that carry non-zero
// codes without a dequantization scale: that means the tensor-scales metadata
// is missing or corrupt, and decoding would silently zero real weights.
func requireAllZeroPackedPayload(data []byte) error {
	for _, b := range data {
		if b != 0 {
			return fmt.Errorf("packed payload has non-zero codes but no dequantization scale (missing tensor_scales metadata)")
		}
	}
	return nil
}

func requireAllZeroPackedPayloadQ4(data []byte, elements int) error {
	return requireAllZeroPackedPayloadQ4Range(data, 0, elements)
}

func requireAllZeroPackedPayloadQ4Range(data []byte, startElem, count int) error {
	for offset := 0; offset < count; offset++ {
		i := startElem + offset
		nibble := unpackQ4Nibble(data, i)
		// Offset-binary zero is 8.
		if nibble != 8 {
			return fmt.Errorf("packed payload has non-zero codes but no dequantization scale (missing tensor_scales metadata)")
		}
	}
	return nil
}

func unpackQ4Nibble(data []byte, elemIdx int) byte {
	nibble := data[elemIdx/2]
	if elemIdx%2 == 0 {
		return nibble & 0x0f
	}
	return nibble >> 4
}

func decodePackedQuantizedTensorEntry(storage mll.DType, shape []int, raw []byte, scale float32, rowScales []float32) (*backend.Tensor, error) {
	elements := 1
	for _, dim := range shape {
		elements *= dim
	}
	label := "q8"
	wantLen := elements
	if storage == mll.DTypeQ4 {
		label = "q4"
		wantLen = (elements + 1) / 2
	}
	if len(raw) != wantLen {
		return nil, fmt.Errorf("%s tensor data length %d does not match %d elements", label, len(raw), elements)
	}
	data := make([]float32, elements)
	if len(rowScales) > 0 {
		if len(shape) != 2 || shape[0] <= 0 || shape[1] <= 0 {
			return nil, fmt.Errorf("%s tensor row_scales requires 2D shape, got %v", label, shape)
		}
		rows, cols := shape[0], shape[1]
		if len(rowScales) != rows {
			return nil, fmt.Errorf("%s tensor row_scales length %d does not match rows %d", label, len(rowScales), rows)
		}
		for r, rowScale := range rowScales {
			if math.IsNaN(float64(rowScale)) || math.IsInf(float64(rowScale), 0) || rowScale < 0 {
				return nil, fmt.Errorf("%s tensor row %d has invalid scale %v", label, r, rowScale)
			}
			rowStart := r * cols
			if rowScale > 0 {
				for c := 0; c < cols; c++ {
					idx := rowStart + c
					if storage == mll.DTypeQ8 {
						data[idx] = float32(int8(raw[idx])) * rowScale
					} else {
						data[idx] = float32(int(unpackQ4Nibble(raw, idx))-8) * rowScale
					}
				}
				continue
			}
			if storage == mll.DTypeQ8 {
				if err := requireAllZeroPackedPayload(raw[rowStart : rowStart+cols]); err != nil {
					return nil, fmt.Errorf("%s tensor row %d: %w", label, r, err)
				}
			} else if err := requireAllZeroPackedPayloadQ4Range(raw, rowStart, cols); err != nil {
				return nil, fmt.Errorf("%s tensor row %d: %w", label, r, err)
			}
		}
	} else if scale > 0 {
		for i := range data {
			if storage == mll.DTypeQ8 {
				data[i] = float32(int8(raw[i])) * scale
			} else {
				data[i] = float32(int(unpackQ4Nibble(raw, i))-8) * scale
			}
		}
	} else {
		if storage == mll.DTypeQ8 {
			if err := requireAllZeroPackedPayload(raw); err != nil {
				return nil, fmt.Errorf("q8 tensor: %w", err)
			}
		} else if err := requireAllZeroPackedPayloadQ4(raw, elements); err != nil {
			return nil, fmt.Errorf("q4 tensor: %w", err)
		}
	}
	if storage == mll.DTypeQ8 {
		return backend.NewTensorQ8(shape, data), nil
	}
	return backend.NewTensorQ4(shape, data), nil
}

// packQuantizedTensorStoragePerRow encodes a 2D q8/q4 tensor as a packed
// payload with an independent symmetric absmax scale per row.
func packQuantizedTensorStoragePerRow(t *backend.Tensor) (mll.DType, []byte, []float32, error) {
	if t == nil {
		return mll.DTypeInvalid, nil, nil, fmt.Errorf("nil tensor")
	}
	if len(t.Shape) != 2 || t.Shape[0] <= 0 || t.Shape[1] <= 0 {
		return mll.DTypeInvalid, nil, nil, fmt.Errorf("per-row quantization requires positive 2D shape, got %v", t.Shape)
	}
	rows, cols := t.Shape[0], t.Shape[1]
	if len(t.F32) != rows*cols {
		return mll.DTypeInvalid, nil, nil, fmt.Errorf("tensor element count %d does not match shape %v", len(t.F32), t.Shape)
	}
	var bits int
	var storage mll.DType
	switch t.DType {
	case "q8":
		bits = 8
		storage = mll.DTypeQ8
	case "q4":
		bits = 4
		storage = mll.DTypeQ4
	default:
		return mll.DTypeInvalid, nil, nil, fmt.Errorf("tensor dtype %q is not packable", t.DType)
	}
	levels := float32(int(1)<<uint(bits-1) - 1)
	rowScales := make([]float32, rows)
	outLen := rows * cols
	if storage == mll.DTypeQ4 {
		outLen = (outLen + 1) / 2
	}
	data := make([]byte, outLen)
	for r := 0; r < rows; r++ {
		rowStart := r * cols
		row := t.F32[rowStart : rowStart+cols]
		maxAbs := float32(0)
		for _, value := range row {
			abs := float32(math.Abs(float64(value)))
			if abs > maxAbs {
				maxAbs = abs
			}
		}
		scale := float32(0)
		if maxAbs > 0 {
			scale = maxAbs / levels
		}
		rowScales[r] = scale
		for c, value := range row {
			idx := rowStart + c
			var code int8
			if scale > 0 {
				q := float32(math.Round(float64(value / scale)))
				if q > levels {
					q = levels
				}
				if q < -levels {
					q = -levels
				}
				code = int8(q)
			}
			if storage == mll.DTypeQ8 {
				data[idx] = byte(code)
			} else {
				nibble := byte(code+8) & 0x0f
				if idx%2 == 0 {
					data[idx/2] = nibble
				} else {
					data[idx/2] |= nibble << 4
				}
			}
		}
	}
	return storage, data, rowScales, nil
}

func mllDTypeToEos(dtype mll.DType) (string, error) {
	switch dtype {
	case mll.DTypeI32:
		return "i32", nil
	case mll.DTypeI64:
		return "i64", nil
	case mll.DTypeF16:
		return "f16", nil
	case mll.DTypeF32:
		return "f32", nil
	case mll.DTypeQ4:
		return "q4", nil
	case mll.DTypeQ8:
		return "q8", nil
	default:
		return "", fmt.Errorf("unsupported MLL dtype %d", dtype)
	}
}

func halfToFloat32(bits uint16) float32 {
	sign := uint32(bits&0x8000) << 16
	exp := (bits >> 10) & 0x1f
	mant := uint32(bits & 0x03ff)
	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		exp32 := uint32(127 - 15 + 1)
		for mant&0x0400 == 0 {
			mant <<= 1
			exp32--
		}
		mant &= 0x03ff
		return math.Float32frombits(sign | (exp32 << 23) | (mant << 13))
	case 0x1f:
		return math.Float32frombits(sign | 0x7f800000 | (mant << 13))
	default:
		exp32 := uint32(exp) + (127 - 15)
		return math.Float32frombits(sign | (exp32 << 23) | (mant << 13))
	}
}
