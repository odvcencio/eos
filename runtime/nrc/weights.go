package nrc

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"sort"
	"strings"

	eosartifact "m31labs.dev/eos/artifact/eos"
	mll "m31labs.dev/mll"
)

const mllWeightFileVersion = "manta/weights/v0alpha1"

var (
	tagXWGT = [4]byte{'X', 'W', 'G', 'T'}
	tagXNRC = [4]byte{'X', 'N', 'R', 'C'}
)

// LayerWeights holds row-major weights [outDim, inDim] and bias [outDim] for one affine layer.
type LayerWeights struct {
	W []float32
	B []float32
}

// Weights holds all FP32 parameters for an Eos Tiny Neural Radiance Cache MLP
// along with lazily initialized Adam moment state for online training.
type Weights struct {
	Config Config
	Hidden []LayerWeights
	Out    LayerWeights

	adamStep int
	adamM    []float32
	adamV    []float32
}

// WeightOffsets records float32 element offsets of each layer inside the single
// flat GPU weight buffer produced by PackFlatWeights.
type WeightOffsets struct {
	HiddenW       [MaxNumLayers]uint32
	HiddenB       [MaxNumLayers]uint32
	OutW          uint32
	OutB          uint32
	TotalElements uint32
}

// MLLInfo summarizes the header and storage metadata of a sealed NRC .mll container.
type MLLInfo struct {
	Config       Config            `json:"config"`
	ParamCount   int               `json:"param_count"`
	TensorCount  int               `json:"tensor_count"`
	StorageDType map[string]string `json:"storage_dtypes"`
	ByteSize     int               `json:"byte_size"`
}

func (w *Weights) tensorPtrs() map[string]*[]float32 {
	m := make(map[string]*[]float32, 2*(len(w.Hidden)+1))
	for i := range w.Hidden {
		m[fmt.Sprintf("layer%d.w", i)] = &w.Hidden[i].W
		m[fmt.Sprintf("layer%d.b", i)] = &w.Hidden[i].B
	}
	m["out.w"] = &w.Out.W
	m["out.b"] = &w.Out.B
	return m
}

// Validate verifies config validity, exact tensor sizes, and finiteness of all parameters.
func (w *Weights) Validate() error {
	if w == nil {
		return fmt.Errorf("nrc: nil weights")
	}
	if err := w.Config.Validate(); err != nil {
		return err
	}
	if len(w.Hidden) != w.Config.NumLayers {
		return fmt.Errorf("nrc: hidden layer count = %d, want %d", len(w.Hidden), w.Config.NumLayers)
	}
	ptrs := w.tensorPtrs()
	for _, spec := range w.Config.TensorSpecs() {
		ptr, ok := ptrs[spec.Name]
		if !ok {
			return fmt.Errorf("nrc: missing internal slot for tensor %q", spec.Name)
		}
		vals := *ptr
		want := spec.Elements()
		if len(vals) != want {
			return fmt.Errorf("nrc: tensor %q has %d elements, want %d for shape %v", spec.Name, len(vals), want, spec.Shape)
		}
		for i, v := range vals {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return fmt.Errorf("nrc: tensor %q[%d] is non-finite (%v)", spec.Name, i, v)
			}
		}
	}
	return nil
}

// Clone returns a deep copy of w (resetting online optimizer moments).
func (w *Weights) Clone() *Weights {
	if w == nil {
		return nil
	}
	out := &Weights{
		Config: w.Config,
		Hidden: make([]LayerWeights, len(w.Hidden)),
		Out: LayerWeights{
			W: append([]float32(nil), w.Out.W...),
			B: append([]float32(nil), w.Out.B...),
		},
	}
	for i := range w.Hidden {
		out.Hidden[i] = LayerWeights{
			W: append([]float32(nil), w.Hidden[i].W...),
			B: append([]float32(nil), w.Hidden[i].B...),
		}
	}
	return out
}

// ResetOptimizer clears online Adam moment accumulators and step count.
func (w *Weights) ResetOptimizer() {
	if w == nil {
		return
	}
	w.adamStep = 0
	w.adamM = nil
	w.adamV = nil
}

// AdamStep returns the number of online optimization steps applied to w.
func (w *Weights) AdamStep() int {
	if w == nil {
		return 0
	}
	return w.adamStep
}

// NewDeterministicWeights creates deterministic, Kaiming-scaled initial NRC
// weights using a reproducible SplitMix64 generator.
func NewDeterministicWeights(cfg Config, seed uint64) (*Weights, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	rng := seed
	if rng == 0 {
		rng = 0x9e3779b97f4a7c15
	}
	nextSigned := func() float32 {
		rng += 0x9e3779b97f4a7c15
		z := rng
		z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
		z = (z ^ (z >> 27)) * 0x94d049bb133111eb
		z = z ^ (z >> 31)
		u := float32(z>>40) / float32(1<<24)
		return 2.0*u - 1.0
	}
	fill := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = scale * nextSigned()
		}
		return out
	}

	w := &Weights{
		Config: cfg,
		Hidden: make([]LayerWeights, cfg.NumLayers),
	}
	inDim := cfg.InputDim
	for i := 0; i < cfg.NumLayers; i++ {
		// Kaiming uniform bound for ReLU: sqrt(6 / fan_in) * 0.5 for calm initial HDR outputs.
		scale := float32(math.Sqrt(2.0 / float64(inDim)))
		w.Hidden[i] = LayerWeights{
			W: fill(cfg.HiddenDim*inDim, scale),
			B: make([]float32, cfg.HiddenDim),
		}
		inDim = cfg.HiddenDim
	}
	outScale := float32(math.Sqrt(1.0 / float64(cfg.HiddenDim)))
	w.Out = LayerWeights{
		W: fill(cfg.OutputDim*cfg.HiddenDim, outScale),
		B: make([]float32, cfg.OutputDim),
	}
	if err := w.Validate(); err != nil {
		return nil, err
	}
	return w, nil
}

// PackFlatWeights concatenates all NRC parameter tensors into a single flat
// float32 slice for upload to a resident WebGPU storage buffer.
func (w *Weights) PackFlatWeights() ([]float32, WeightOffsets, error) {
	if err := w.Validate(); err != nil {
		return nil, WeightOffsets{}, err
	}
	flat := make([]float32, 0, w.Config.ParamCount())
	appendSlice := func(src []float32) uint32 {
		off := uint32(len(flat))
		flat = append(flat, src...)
		return off
	}
	var offs WeightOffsets
	for i := 0; i < w.Config.NumLayers; i++ {
		offs.HiddenW[i] = appendSlice(w.Hidden[i].W)
		offs.HiddenB[i] = appendSlice(w.Hidden[i].B)
	}
	offs.OutW = appendSlice(w.Out.W)
	offs.OutB = appendSlice(w.Out.B)
	offs.TotalElements = uint32(len(flat))
	return flat, offs, nil
}

// UnpackFlatWeights copies a flat GPU weight slice back into w's structured layers.
func (w *Weights) UnpackFlatWeights(flat []float32) error {
	if err := w.Validate(); err != nil {
		return err
	}
	want := w.Config.ParamCount()
	if len(flat) != want {
		return fmt.Errorf("nrc: flat weights len %d != %d", len(flat), want)
	}
	cursor := 0
	copyInto := func(dst []float32) {
		copy(dst, flat[cursor:cursor+len(dst)])
		cursor += len(dst)
	}
	for i := 0; i < w.Config.NumLayers; i++ {
		copyInto(w.Hidden[i].W)
		copyInto(w.Hidden[i].B)
	}
	copyInto(w.Out.W)
	copyInto(w.Out.B)
	return w.Validate()
}

// CanonicalDType normalizes weight storage dtype names ("fp32", "fp16", "q8").
func CanonicalDType(dtype string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(dtype)) {
	case "", "fp32", "f32", "float32":
		return "fp32", nil
	case "fp16", "f16", "float16":
		return "fp16", nil
	case "q8", "int8":
		return "q8", nil
	default:
		return "", fmt.Errorf("nrc: unsupported weight dtype %q (want fp32, fp16, or q8)", dtype)
	}
}

// --- Sealed Eos MLL container save & load (FP32, FP16, packed Q8 + XNRC config) ---

type weightFileMLLMetadata struct {
	Version            string               `json:"version"`
	LogicalTensorDType map[string]string    `json:"logical_tensor_dtypes,omitempty"`
	TensorScales       map[string]float32   `json:"tensor_scales,omitempty"`
	TensorRowScales    map[string][]float32 `json:"tensor_row_scales,omitempty"`
}

// SaveMLL writes Weights as a sealed Eos MLL container with BLAKE3 section digest
// verification, XWGT scale metadata, and XNRC Config section.
func (w *Weights) SaveMLL(path string, dtype string) error {
	raw, err := w.EncodeMLL(dtype)
	if err != nil {
		return err
	}
	return os.WriteFile(path, raw, 0o644)
}

// EncodeMLL serializes Weights to sealed Eos MLL container bytes ("fp32", "fp16", or "q8").
func (w *Weights) EncodeMLL(dtype string) ([]byte, error) {
	if err := w.Validate(); err != nil {
		return nil, err
	}
	canon, err := CanonicalDType(dtype)
	if err != nil {
		return nil, err
	}

	strg := mll.NewStringTableBuilder()
	strg.Intern("")
	typeBuilder := mll.NewTypeBuilder()
	parmBuilder := mll.NewParmBuilder()
	tnsrBuilder := mll.NewTnsrBuilder()

	logicalDTypes := map[string]string{}
	tensorScales := map[string]float32{}
	var tensorRowScales map[string][]float32

	ptrs := w.tensorPtrs()
	sortedSpecs := append([]TensorSpec(nil), w.Config.TensorSpecs()...)
	sort.Slice(sortedSpecs, func(i, j int) bool { return sortedSpecs[i].Name < sortedSpecs[j].Name })

	for _, spec := range sortedSpecs {
		vals := *ptrs[spec.Name]
		var storageDType mll.DType
		var raw []byte

		switch canon {
		case "fp32":
			storageDType = mll.DTypeF32
			raw = encodeF32Bytes(vals)
		case "fp16":
			storageDType = mll.DTypeF16
			raw = encodeF16Bytes(vals)
		case "q8":
			if len(spec.Shape) == 2 && spec.Shape[0] > 1 && spec.Shape[1] > 0 {
				var rowScales []float32
				raw, rowScales = packQ8PerRow(vals, spec.Shape[0], spec.Shape[1])
				storageDType = mll.DTypeQ8
				logicalDTypes[spec.Name] = "q8"
				if tensorRowScales == nil {
					tensorRowScales = map[string][]float32{}
				}
				tensorRowScales[spec.Name] = rowScales
			} else if len(spec.Shape) == 2 {
				var scale float32
				raw, scale = packQ8PerTensor(vals)
				storageDType = mll.DTypeQ8
				logicalDTypes[spec.Name] = "q8"
				tensorScales[spec.Name] = scale
			} else {
				// 1D biases remain FP32 for numerical fidelity.
				storageDType = mll.DTypeF32
				raw = encodeF32Bytes(vals)
			}
		}

		dims := make([]mll.Dimension, len(spec.Shape))
		shape64 := make([]uint64, len(spec.Shape))
		for i, d := range spec.Shape {
			dims[i] = mll.DimLiteral(int64(d))
			shape64[i] = uint64(d)
		}
		nameIdx := strg.Intern(spec.Name)
		typeIdx := typeBuilder.AddTensorType(nameIdx, storageDType, dims)
		parmBuilder.Add(mll.ParmDecl{
			NameIdx: nameIdx,
			TypeRef: mll.Ref{Tag: mll.TagTYPE, Index: typeIdx},
		})
		tnsrBuilder.Add(mll.TensorEntry{
			NameIdx: nameIdx,
			DType:   storageDType,
			Shape:   shape64,
			Data:    raw,
		})
	}

	head := mll.HeadSection{
		Name:        strg.Intern("eos-nrc-weights"),
		Description: strg.Intern("Eos Tiny Neural Radiance Cache weight container"),
		Metadata: []mll.HeadMetadataEntry{
			headStringMeta(strg, "weight_file_version", mllWeightFileVersion),
			headIntMeta(strg, "weight_count", int64(len(sortedSpecs))),
			headStringMeta(strg, "nrc_arch", w.Config.Arch),
			headIntMeta(strg, "nrc_hidden_dim", int64(w.Config.HiddenDim)),
			headIntMeta(strg, "nrc_num_layers", int64(w.Config.NumLayers)),
			headIntMeta(strg, "nrc_freq_bands", int64(w.Config.FreqBands)),
			headStringMeta(strg, "nrc_dtype", canon),
		},
	}

	xwgtBody, err := json.Marshal(weightFileMLLMetadata{
		Version:            mllWeightFileVersion,
		LogicalTensorDType: logicalDTypes,
		TensorScales:       tensorScales,
		TensorRowScales:    tensorRowScales,
	})
	if err != nil {
		return nil, err
	}
	xnrcBody, err := json.Marshal(w.Config)
	if err != nil {
		return nil, err
	}

	headBody, headDigest, err := encodeMLLHeadSection(head, mll.ProfileWeightsOnly)
	if err != nil {
		return nil, err
	}
	strgBody, err := encodeMLLSection(strg.Write)
	if err != nil {
		return nil, err
	}
	typeBody, err := encodeMLLSection(typeBuilder.Write)
	if err != nil {
		return nil, err
	}
	parmBody, err := encodeMLLSection(parmBuilder.Write)
	if err != nil {
		return nil, err
	}
	tnsrBody, err := encodeMLLSection(tnsrBuilder.Write)
	if err != nil {
		return nil, err
	}

	sections := []mll.SectionInput{
		{Tag: mll.TagHEAD, Body: headBody, DigestBody: headDigest, Flags: mll.SectionFlagRequired, SchemaVersion: 1},
		{Tag: mll.TagSTRG, Body: strgBody, Flags: mll.SectionFlagRequired, SchemaVersion: 1},
		{Tag: mll.TagTYPE, Body: typeBody, SchemaVersion: 1},
		{Tag: mll.TagPARM, Body: parmBody, Flags: mll.SectionFlagRequired, SchemaVersion: 1},
		{Tag: mll.TagTNSR, Body: tnsrBody, Flags: mll.SectionFlagRequired | mll.SectionFlagAligned, SchemaVersion: 1},
		{Tag: tagXWGT, Body: xwgtBody, Flags: mll.SectionFlagSkippable | mll.SectionFlagSchemaless, SchemaVersion: 1},
		{Tag: tagXNRC, Body: xnrcBody, Flags: mll.SectionFlagSkippable | mll.SectionFlagSchemaless, SchemaVersion: 1},
	}
	return mll.WriteToBytes(mll.ProfileWeightsOnly, mll.V1_0, sections)
}

// LoadMLL reads and BLAKE3-verifies a sealed Eos NRC .mll weight file.
func LoadMLL(path string) (*Weights, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read nrc mll %s: %w", path, err)
	}
	w, err := LoadMLLBytes(data)
	if err != nil {
		return nil, fmt.Errorf("load nrc mll %s: %w", path, err)
	}
	return w, nil
}

// LoadMLLBytes parses and BLAKE3-verifies sealed Eos NRC .mll container bytes.
func LoadMLLBytes(data []byte) (*Weights, error) {
	w, _, err := decodeMLLBytes(data)
	return w, err
}

// InspectMLLBytes validates and returns structural metadata for a sealed NRC .mll file.
func InspectMLLBytes(data []byte) (MLLInfo, error) {
	_, info, err := decodeMLLBytes(data)
	return info, err
}

func decodeMLLBytes(data []byte) (*Weights, MLLInfo, error) {
	if !eosartifact.IsMLLBytes(data) {
		return nil, MLLInfo{}, fmt.Errorf("nrc: input is not a valid MLL container")
	}
	reader, err := mll.ReadBytes(data, mll.WithDigestVerification())
	if err != nil {
		return nil, MLLInfo{}, fmt.Errorf("nrc: verify MLL container: %w", err)
	}
	if reader.Profile() != mll.ProfileWeightsOnly {
		return nil, MLLInfo{}, fmt.Errorf("nrc: MLL profile = %d, want %d", reader.Profile(), mll.ProfileWeightsOnly)
	}

	meta := weightFileMLLMetadata{Version: mllWeightFileVersion}
	if body, ok := reader.Section(tagXWGT); ok {
		if err := json.Unmarshal(body, &meta); err != nil {
			return nil, MLLInfo{}, fmt.Errorf("nrc: parse XWGT metadata: %w", err)
		}
	}
	cfg := DefaultConfig()
	if body, ok := reader.Section(tagXNRC); ok {
		parsed, err := ParseConfigJSON(body)
		if err != nil {
			return nil, MLLInfo{}, fmt.Errorf("nrc: parse XNRC config: %w", err)
		}
		cfg = parsed
	}

	strgBody, ok := reader.Section(mll.TagSTRG)
	if !ok {
		return nil, MLLInfo{}, fmt.Errorf("nrc: MLL container missing STRG section")
	}
	strg, err := mll.ReadStringTable(strgBody)
	if err != nil {
		return nil, MLLInfo{}, err
	}
	tnsrBody, ok := reader.Section(mll.TagTNSR)
	if !ok {
		return nil, MLLInfo{}, fmt.Errorf("nrc: MLL container missing TNSR section")
	}
	tnsr, err := mll.ReadTnsrSection(tnsrBody)
	if err != nil {
		return nil, MLLInfo{}, err
	}

	entries := make(map[string]mll.TensorEntry, len(tnsr.Tensors))
	shapes := make(map[string][]int, len(tnsr.Tensors))
	storageDTypes := make(map[string]string, len(tnsr.Tensors))
	for _, entry := range tnsr.Tensors {
		name := strg.At(entry.NameIdx)
		if name == "" {
			return nil, MLLInfo{}, fmt.Errorf("nrc: MLL tensor missing name for string index %d", entry.NameIdx)
		}
		shape := make([]int, len(entry.Shape))
		for i, dim := range entry.Shape {
			if dim > math.MaxInt {
				return nil, MLLInfo{}, fmt.Errorf("nrc: tensor %q dim %d overflows int", name, dim)
			}
			shape[i] = int(dim)
		}
		entries[name] = entry
		shapes[name] = shape
		storageDTypes[name] = mllDTypeLabel(entry.DType)
	}

	w := &Weights{
		Config: cfg,
		Hidden: make([]LayerWeights, cfg.NumLayers),
	}
	ptrs := w.tensorPtrs()
	for _, spec := range cfg.TensorSpecs() {
		entry, ok := entries[spec.Name]
		if !ok {
			return nil, MLLInfo{}, fmt.Errorf("nrc: MLL container missing tensor %q", spec.Name)
		}
		if !slices.Equal(shapes[spec.Name], spec.Shape) {
			return nil, MLLInfo{}, fmt.Errorf("nrc: MLL tensor %q has shape %v, want %v", spec.Name, shapes[spec.Name], spec.Shape)
		}
		vals, err := decodeMLLTensorFloats(spec.Name, entry, spec.Shape, meta.TensorScales[spec.Name], meta.TensorRowScales[spec.Name])
		if err != nil {
			return nil, MLLInfo{}, err
		}
		*ptrs[spec.Name] = vals
	}
	if err := w.Validate(); err != nil {
		return nil, MLLInfo{}, err
	}
	info := MLLInfo{
		Config:       cfg,
		ParamCount:   cfg.ParamCount(),
		TensorCount:  len(entries),
		StorageDType: storageDTypes,
		ByteSize:     len(data),
	}
	return w, info, nil
}

func decodeMLLTensorFloats(name string, entry mll.TensorEntry, shape []int, scale float32, rowScales []float32) ([]float32, error) {
	elements := 1
	for _, d := range shape {
		elements *= d
	}
	switch entry.DType {
	case mll.DTypeF32:
		if len(entry.Data) != elements*4 {
			return nil, fmt.Errorf("nrc: f32 tensor %q byte length %d != %d", name, len(entry.Data), elements*4)
		}
		out := make([]float32, elements)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(entry.Data[i*4:]))
		}
		return out, nil
	case mll.DTypeF16:
		if len(entry.Data) != elements*2 {
			return nil, fmt.Errorf("nrc: f16 tensor %q byte length %d != %d", name, len(entry.Data), elements*2)
		}
		out := make([]float32, elements)
		for i := range out {
			out[i] = halfToFloat32(binary.LittleEndian.Uint16(entry.Data[i*2:]))
		}
		return out, nil
	case mll.DTypeQ8:
		if len(entry.Data) != elements {
			return nil, fmt.Errorf("nrc: q8 tensor %q byte length %d != %d", name, len(entry.Data), elements)
		}
		out := make([]float32, elements)
		if len(rowScales) > 0 {
			if len(shape) != 2 || len(rowScales) != shape[0] {
				return nil, fmt.Errorf("nrc: q8 tensor %q row_scales len %d incompatible with shape %v", name, len(rowScales), shape)
			}
			rows, cols := shape[0], shape[1]
			for r := 0; r < rows; r++ {
				rs := rowScales[r]
				if math.IsNaN(float64(rs)) || math.IsInf(float64(rs), 0) || rs < 0 {
					return nil, fmt.Errorf("nrc: q8 tensor %q row %d invalid scale %v", name, r, rs)
				}
				base := r * cols
				if rs == 0 {
					continue
				}
				for c := 0; c < cols; c++ {
					out[base+c] = float32(int8(entry.Data[base+c])) * rs
				}
			}
			return out, nil
		}
		if math.IsNaN(float64(scale)) || math.IsInf(float64(scale), 0) || scale < 0 {
			return nil, fmt.Errorf("nrc: q8 tensor %q invalid scale %v", name, scale)
		}
		if scale == 0 {
			return out, nil
		}
		for i, b := range entry.Data {
			out[i] = float32(int8(b)) * scale
		}
		return out, nil
	default:
		return nil, fmt.Errorf("nrc: unsupported MLL dtype %d for tensor %q", entry.DType, name)
	}
}

func headStringMeta(strg *mll.StringTable, key, value string) mll.HeadMetadataEntry {
	return mll.HeadMetadataEntry{
		Key:       strg.Intern(key),
		Kind:      mll.HeadValueString,
		StringIdx: strg.Intern(value),
	}
}

func headIntMeta(strg *mll.StringTable, key string, value int64) mll.HeadMetadataEntry {
	return mll.HeadMetadataEntry{
		Key:  strg.Intern(key),
		Kind: mll.HeadValueI64,
		I64:  value,
	}
}

func encodeMLLHeadSection(head mll.HeadSection, profile mll.Profile) ([]byte, []byte, error) {
	var body bytes.Buffer
	if err := head.Write(&body); err != nil {
		return nil, nil, err
	}
	return body.Bytes(), head.DigestBody(profile), nil
}

func encodeMLLSection(write func(io.Writer) error) ([]byte, error) {
	var body bytes.Buffer
	if err := write(&body); err != nil {
		return nil, err
	}
	return body.Bytes(), nil
}

func mllDTypeLabel(d mll.DType) string {
	switch d {
	case mll.DTypeF32:
		return "f32"
	case mll.DTypeF16:
		return "f16"
	case mll.DTypeQ8:
		return "q8"
	case mll.DTypeQ4:
		return "q4"
	default:
		return fmt.Sprintf("dtype(%d)", d)
	}
}

func encodeF32Bytes(values []float32) []byte {
	out := make([]byte, 4*len(values))
	for i, v := range values {
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
	}
	return out
}

func encodeF16Bytes(values []float32) []byte {
	out := make([]byte, 2*len(values))
	for i, v := range values {
		binary.LittleEndian.PutUint16(out[i*2:], float32ToHalf(v))
	}
	return out
}

func packQ8PerTensor(values []float32) ([]byte, float32) {
	const levels float32 = 127.0
	var maxAbs float32
	for _, v := range values {
		if a := float32(math.Abs(float64(v))); a > maxAbs {
			maxAbs = a
		}
	}
	out := make([]byte, len(values))
	if maxAbs == 0 {
		return out, 0
	}
	scale := maxAbs / levels
	for i, v := range values {
		q := float32(math.Round(float64(v / scale)))
		if q > levels {
			q = levels
		} else if q < -levels {
			q = -levels
		}
		out[i] = byte(int8(q))
	}
	return out, scale
}

func packQ8PerRow(values []float32, rows, cols int) ([]byte, []float32) {
	const levels float32 = 127.0
	out := make([]byte, rows*cols)
	scales := make([]float32, rows)
	for r := 0; r < rows; r++ {
		base := r * cols
		row := values[base : base+cols]
		var maxAbs float32
		for _, v := range row {
			if a := float32(math.Abs(float64(v))); a > maxAbs {
				maxAbs = a
			}
		}
		if maxAbs == 0 {
			scales[r] = 0
			continue
		}
		scale := maxAbs / levels
		scales[r] = scale
		for c, v := range row {
			q := float32(math.Round(float64(v / scale)))
			if q > levels {
				q = levels
			} else if q < -levels {
				q = -levels
			}
			out[base+c] = byte(int8(q))
		}
	}
	return out, scales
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

func float32ToHalf(value float32) uint16 {
	bits := math.Float32bits(value)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xff) - 127 + 15
	mant := bits & 0x7fffff
	switch {
	case exp <= 0:
		if exp < -10 {
			return sign
		}
		mant |= 0x800000
		shift := uint32(14 - exp)
		half := uint16(mant >> shift)
		if (mant>>(shift-1))&1 != 0 {
			half++
		}
		return sign | half
	case exp >= 0x1f:
		if mant == 0 {
			return sign | 0x7c00
		}
		return sign | 0x7c00 | uint16(mant>>13)
	default:
		halfExp := uint16(exp) << 10
		halfMant := uint16(mant >> 13)
		if mant&0x00001000 != 0 {
			halfMant++
			if halfMant&0x0400 != 0 {
				halfMant = 0
				halfExp += 0x0400
				if halfExp >= 0x7c00 {
					halfExp = 0x7c00
				}
			}
		}
		return sign | halfExp | halfMant
	}
}
