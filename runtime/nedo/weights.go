package nedo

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
	"strconv"
	"strings"

	"m31labs.dev/eos/runtime/backend"
	mll "m31labs.dev/mll"
)

const (
	// mllWeightFileVersion matches eosruntime.WeightFileVersion so NeDO .mll files
	// round-trip identically through both nedo.LoadMLL and eosruntime.ReadWeightFile.
	mllWeightFileVersion = "manta/weights/v0alpha1"

	safeTensorsHeaderLenBytes = 8
)

var (
	tagXWGT = [4]byte{'X', 'W', 'G', 'T'}
	tagXNDO = [4]byte{'X', 'N', 'D', 'O'}
)

// Holds one aggregation layer tensors.
type AggLayerWeights struct {
	LNWeight []float32
	LNBias   []float32
	W1       []float32
	B1       []float32
	W2       []float32
	B2       []float32
}

// Holds one aggregation layer offsets.
type AggLayerOffsets struct {
	LNWeight uint32
	LNBias   uint32
	W1       uint32
	B1       uint32
	W2       uint32
	B2       uint32
}

// Weights holds all parameter tensors for a NeDO network in FP32.
type Weights struct {
	Config Config

	EncW1 []float32 // [H, InputDim]
	EncB1 []float32 // [H]
	EncW2 []float32 // [H, H]
	EncB2 []float32 // [H]

	AggLNWeight []float32 // [H]
	AggLNBias   []float32 // [H]
	AggW1       []float32 // [4*H, H]
	AggB1       []float32 // [4*H]
	AggW2       []float32 // [H, 4*H]
	AggB2       []float32 // [H]

	// Extra aggregation layers beyond first, for nedo_v2.
	ExtraAgg []AggLayerWeights

	DirLNWeight []float32 // [H]
	DirLNBias   []float32 // [H]
	DirW1       []float32 // [H, H]
	DirB1       []float32 // [H]
	DirW2       []float32 // [3, H]
	DirB2       []float32 // [3]

	ScaleLNWeight []float32 // [H]
	ScaleLNBias   []float32 // [H]
	ScaleW1       []float32 // [H, H]
	ScaleB1       []float32 // [H]
	ScaleW2       []float32 // [1, H]
	ScaleB2       []float32 // [1]
}

// WeightOffsets records the float32 element offset of each tensor inside a single
// packed GPU weight storage buffer produced by PackFlatWeights.
type WeightOffsets struct {
	EncW1 uint32
	EncB1 uint32
	EncW2 uint32
	EncB2 uint32

	AggLNWeight uint32
	AggLNBias   uint32
	AggW1       uint32
	AggB1       uint32
	AggW2       uint32
	AggB2       uint32

	// Extra aggregation offsets in TensorSpecs order.
	ExtraAgg []AggLayerOffsets

	DirLNWeight uint32
	DirLNBias   uint32
	DirW1       uint32
	DirB1       uint32
	DirW2       uint32
	DirB2       uint32

	ScaleLNWeight uint32
	ScaleLNBias   uint32
	ScaleW1       uint32
	ScaleB1       uint32
	ScaleW2       uint32
	ScaleB2       uint32

	TotalElements uint32
}

// MLLInfo summarizes the header and storage metadata of a NeDO .mll container.
type MLLInfo struct {
	Config       Config            `json:"config"`
	ParamCount   int               `json:"param_count"`
	TensorCount  int               `json:"tensor_count"`
	StorageDType map[string]string `json:"storage_dtypes"`
	ByteSize     int               `json:"byte_size"`
}

// Allocates missing extra aggregation layers.
func (w *Weights) EnsureAggStorage() {
	if w == nil {
		return
	}
	want := w.Config.EffectiveAggLayers() - 1
	if want < 0 {
		want = 0
	}
	if len(w.ExtraAgg) == want {
		return
	}
	next := make([]AggLayerWeights, want)
	copy(next, w.ExtraAgg)
	w.ExtraAgg = next
}

// Returns pointers for aggregation layer l.
func (w *Weights) AggLayerPtrs(l int) (lnW, lnB, w1, b1, w2, b2 *[]float32) {
	if l == 0 {
		return &w.AggLNWeight, &w.AggLNBias, &w.AggW1, &w.AggB1, &w.AggW2, &w.AggB2
	}
	w.EnsureAggStorage()
	layer := &w.ExtraAgg[l-1]
	return &layer.LNWeight, &layer.LNBias, &layer.W1, &layer.B1, &layer.W2, &layer.B2
}

func (w *Weights) tensorPtrs() map[string]*[]float32 {
	w.EnsureAggStorage()
	m := map[string]*[]float32{
		"enc.w1":          &w.EncW1,
		"enc.b1":          &w.EncB1,
		"enc.w2":          &w.EncW2,
		"enc.b2":          &w.EncB2,
		"agg.ln.weight":   &w.AggLNWeight,
		"agg.ln.bias":     &w.AggLNBias,
		"agg.w1":          &w.AggW1,
		"agg.b1":          &w.AggB1,
		"agg.w2":          &w.AggW2,
		"agg.b2":          &w.AggB2,
		"dir.ln.weight":   &w.DirLNWeight,
		"dir.ln.bias":     &w.DirLNBias,
		"dir.w1":          &w.DirW1,
		"dir.b1":          &w.DirB1,
		"dir.w2":          &w.DirW2,
		"dir.b2":          &w.DirB2,
		"scale.ln.weight": &w.ScaleLNWeight,
		"scale.ln.bias":   &w.ScaleLNBias,
		"scale.w1":        &w.ScaleW1,
		"scale.b1":        &w.ScaleB1,
		"scale.w2":        &w.ScaleW2,
		"scale.b2":        &w.ScaleB2,
	}
	for i := range w.ExtraAgg {
		layer := &w.ExtraAgg[i]
		prefix := fmt.Sprintf("agg.%d.", i+1)
		m[prefix+"ln.weight"] = &layer.LNWeight
		m[prefix+"ln.bias"] = &layer.LNBias
		m[prefix+"w1"] = &layer.W1
		m[prefix+"b1"] = &layer.B1
		m[prefix+"w2"] = &layer.W2
		m[prefix+"b2"] = &layer.B2
	}
	return m
}

// Checks tensor shapes, lengths, and finiteness.
func (w *Weights) Validate() error {
	if w == nil {
		return fmt.Errorf("nedo: nil weights")
	}
	if err := w.Config.Validate(); err != nil {
		return err
	}
	// Allocation-free ordered checks over explicit fields: same tensor
	// order, shapes, lengths, and non-finite detection as TensorSpecs,
	// without building tensorPtrs/TensorSpec slices (or maps) per call.
	// Hot path: w is called every inference iteration.
	h := w.Config.LatentDim
	f := w.Config.InputDim
	h4 := 4 * h
	aggIn := w.Config.AggInputDim()
	dirOut := w.Config.DirOutDim()
	check := func(name string, dst []float32, want, d0, d1 int) error {
		if len(dst) != want {
			if d1 < 0 {
				return fmt.Errorf("nedo: tensor %q has %d elements, want %d for shape [%d]", name, len(dst), want, d0)
			}
			return fmt.Errorf("nedo: tensor %q has %d elements, want %d for shape [%d %d]", name, len(dst), want, d0, d1)
		}
		for i, v := range dst {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return fmt.Errorf("nedo: tensor %q[%d] is non-finite (%v)", name, i, v)
			}
		}
		return nil
	}
	checks := [...]struct {
		name string
		dst  []float32
		want int
		d0   int
		d1   int
	}{
		{"enc.w1", w.EncW1, h * f, h, f},
		{"enc.b1", w.EncB1, h, h, -1},
		{"enc.w2", w.EncW2, h * h, h, h},
		{"enc.b2", w.EncB2, h, h, -1},
		{"agg.ln.weight", w.AggLNWeight, aggIn, aggIn, -1},
		{"agg.ln.bias", w.AggLNBias, aggIn, aggIn, -1},
		{"agg.w1", w.AggW1, h4 * aggIn, h4, aggIn},
		{"agg.b1", w.AggB1, h4, h4, -1},
		{"agg.w2", w.AggW2, h * h4, h, h4},
		{"agg.b2", w.AggB2, h, h, -1},
		{"dir.ln.weight", w.DirLNWeight, h, h, -1},
		{"dir.ln.bias", w.DirLNBias, h, h, -1},
		{"dir.w1", w.DirW1, h * h, h, h},
		{"dir.b1", w.DirB1, h, h, -1},
		{"dir.w2", w.DirW2, dirOut * h, dirOut, h},
		{"dir.b2", w.DirB2, dirOut, dirOut, -1},
		{"scale.ln.weight", w.ScaleLNWeight, h, h, -1},
		{"scale.ln.bias", w.ScaleLNBias, h, h, -1},
		{"scale.w1", w.ScaleW1, h * h, h, h},
		{"scale.b1", w.ScaleB1, h, h, -1},
		{"scale.w2", w.ScaleW2, h, 1, h},
		{"scale.b2", w.ScaleB2, 1, 1, -1},
	}
	for _, c := range checks {
		if err := check(c.name, c.dst, c.want, c.d0, c.d1); err != nil {
			return err
		}
	}
	if wantExtra := w.Config.EffectiveAggLayers() - 1; len(w.ExtraAgg) != wantExtra {
		return fmt.Errorf("nedo: ExtraAgg has %d layers, want %d", len(w.ExtraAgg), wantExtra)
	}
	for i := range w.ExtraAgg {
		layer := &w.ExtraAgg[i]
		n := i + 1
		if err := checkAggExtraTensor(layer.LNWeight, aggIn, aggIn, -1, n, "ln.weight"); err != nil {
			return err
		}
		if err := checkAggExtraTensor(layer.LNBias, aggIn, aggIn, -1, n, "ln.bias"); err != nil {
			return err
		}
		if err := checkAggExtraTensor(layer.W1, h4*aggIn, h4, aggIn, n, "w1"); err != nil {
			return err
		}
		if err := checkAggExtraTensor(layer.B1, h4, h4, -1, n, "b1"); err != nil {
			return err
		}
		if err := checkAggExtraTensor(layer.W2, h*h4, h, h4, n, "w2"); err != nil {
			return err
		}
		if err := checkAggExtraTensor(layer.B2, h, h, -1, n, "b2"); err != nil {
			return err
		}
	}
	return nil
}

func checkAggExtraTensor(dst []float32, want, d0, d1, layer int, suffix string) error {
	name := ""
	if len(dst) != want {
		name = fmt.Sprintf("agg.%d.%s", layer, suffix)
		if d1 < 0 {
			return fmt.Errorf("nedo: tensor %q has %d elements, want %d for shape [%d]", name, len(dst), want, d0)
		}
		return fmt.Errorf("nedo: tensor %q has %d elements, want %d for shape [%d %d]", name, len(dst), want, d0, d1)
	}
	for i, v := range dst {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			name = fmt.Sprintf("agg.%d.%s", layer, suffix)
			return fmt.Errorf("nedo: tensor %q[%d] is non-finite (%v)", name, i, v)
		}
	}
	return nil
}

// Clone returns a deep copy of w.
func (w *Weights) Clone() *Weights {
	if w == nil {
		return nil
	}
	out := &Weights{Config: w.Config}
	out.EnsureAggStorage()
	srcPtrs := w.tensorPtrs()
	dstPtrs := out.tensorPtrs()
	for name, src := range srcPtrs {
		if *src != nil {
			*dstPtrs[name] = append([]float32(nil), (*src)...)
		}
	}
	return out
}

// Creates deterministic test weights using SplitMix64.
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
		// Map top 24 bits to [-1, 1].
		u := float32(z>>40) / float32(1<<24)
		return 2.0*u - 1.0
	}
	fill := func(n int, scale, offset float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = offset + scale*nextSigned()
		}
		return out
	}

	h := cfg.LatentDim
	f := cfg.InputDim
	h4 := 4 * h
	aggIn := cfg.AggInputDim()
	dirOut := cfg.DirOutDim()
	invSqrt := func(fanIn int) float32 {
		return float32(0.5 / math.Sqrt(float64(fanIn)))
	}

	w := &Weights{
		Config: cfg,

		EncW1: fill(h*f, invSqrt(f), 0),
		EncB1: fill(h, 0.02, 0),
		EncW2: fill(h*h, invSqrt(h), 0),
		EncB2: fill(h, 0.02, 0),

		AggLNWeight: fill(aggIn, 0.05, 1.0),
		AggLNBias:   fill(aggIn, 0.02, 0),
		AggW1:       fill(h4*aggIn, invSqrt(aggIn), 0),
		AggB1:       fill(h4, 0.02, 0),
		AggW2:       fill(h*h4, invSqrt(h4), 0),
		AggB2:       fill(h, 0.02, 0),

		DirLNWeight: fill(h, 0.05, 1.0),
		DirLNBias:   fill(h, 0.02, 0),
		DirW1:       fill(h*h, invSqrt(h), 0),
		DirB1:       fill(h, 0.02, 0),
		DirW2:       fill(dirOut*h, invSqrt(h), 0),
		DirB2:       fill(dirOut, 0.02, 0),

		ScaleLNWeight: fill(h, 0.05, 1.0),
		ScaleLNBias:   fill(h, 0.02, 0),
		ScaleW1:       fill(h*h, invSqrt(h), 0),
		ScaleB1:       fill(h, 0.02, 0),
		ScaleW2:       fill(h, invSqrt(h)*0.5, 0),
		ScaleB2:       fill(1, 0.05, 0),
	}
	w.EnsureAggStorage()
	for l := 1; l < cfg.EffectiveAggLayers(); l++ {
		lnW, lnB, w1, b1, w2, b2 := w.AggLayerPtrs(l)
		*lnW = fill(aggIn, 0.05, 1.0)
		*lnB = fill(aggIn, 0.02, 0)
		*w1 = fill(h4*aggIn, invSqrt(aggIn), 0)
		*b1 = fill(h4, 0.02, 0)
		*w2 = fill(h*h4, invSqrt(h4), 0)
		*b2 = fill(h, 0.02, 0)
	}
	if err := w.Validate(); err != nil {
		return nil, err
	}
	return w, nil
}

// Packs tensors into one contiguous slice.
func (w *Weights) PackFlatWeights() ([]float32, WeightOffsets, error) {
	if err := w.Validate(); err != nil {
		return nil, WeightOffsets{}, err
	}
	total := w.Config.ParamCount()
	flat := make([]float32, 0, total)
	appendSlice := func(src []float32) uint32 {
		off := uint32(len(flat))
		flat = append(flat, src...)
		return off
	}
	var offs WeightOffsets
	offs.EncW1 = appendSlice(w.EncW1)
	offs.EncB1 = appendSlice(w.EncB1)
	offs.EncW2 = appendSlice(w.EncW2)
	offs.EncB2 = appendSlice(w.EncB2)
	offs.AggLNWeight = appendSlice(w.AggLNWeight)
	offs.AggLNBias = appendSlice(w.AggLNBias)
	offs.AggW1 = appendSlice(w.AggW1)
	offs.AggB1 = appendSlice(w.AggB1)
	offs.AggW2 = appendSlice(w.AggW2)
	offs.AggB2 = appendSlice(w.AggB2)
	if len(w.ExtraAgg) > 0 {
		offs.ExtraAgg = make([]AggLayerOffsets, len(w.ExtraAgg))
		for i := range w.ExtraAgg {
			layer := &w.ExtraAgg[i]
			var eo AggLayerOffsets
			eo.LNWeight = appendSlice(layer.LNWeight)
			eo.LNBias = appendSlice(layer.LNBias)
			eo.W1 = appendSlice(layer.W1)
			eo.B1 = appendSlice(layer.B1)
			eo.W2 = appendSlice(layer.W2)
			eo.B2 = appendSlice(layer.B2)
			offs.ExtraAgg[i] = eo
		}
	}
	offs.DirLNWeight = appendSlice(w.DirLNWeight)
	offs.DirLNBias = appendSlice(w.DirLNBias)
	offs.DirW1 = appendSlice(w.DirW1)
	offs.DirB1 = appendSlice(w.DirB1)
	offs.DirW2 = appendSlice(w.DirW2)
	offs.DirB2 = appendSlice(w.DirB2)
	offs.ScaleLNWeight = appendSlice(w.ScaleLNWeight)
	offs.ScaleLNBias = appendSlice(w.ScaleLNBias)
	offs.ScaleW1 = appendSlice(w.ScaleW1)
	offs.ScaleB1 = appendSlice(w.ScaleB1)
	offs.ScaleW2 = appendSlice(w.ScaleW2)
	offs.ScaleB2 = appendSlice(w.ScaleB2)
	offs.TotalElements = uint32(len(flat))
	return flat, offs, nil
}

// Converts tensors into backend tensor map.
func (w *Weights) ToBackendTensors(dtype string) (map[string]*backend.Tensor, error) {
	if err := w.Validate(); err != nil {
		return nil, err
	}
	canon, err := CanonicalDType(dtype)
	if err != nil {
		return nil, err
	}
	w.EnsureAggStorage()
	ptrs := w.tensorPtrs()
	specs := w.Config.TensorSpecs()
	out := make(map[string]*backend.Tensor, len(specs))
	for _, spec := range specs {
		vals := *ptrs[spec.Name]
		switch canon {
		case "fp32":
			out[spec.Name] = backend.NewTensorF32(spec.Shape, vals)
		case "fp16":
			out[spec.Name] = backend.NewTensorF16(spec.Shape, vals)
		case "q8":
			if len(spec.Shape) == 2 {
				out[spec.Name] = backend.NewTensorQ8(spec.Shape, vals)
			} else {
				out[spec.Name] = backend.NewTensorF32(spec.Shape, vals)
			}
		}
	}
	return out, nil
}

// Builds validated Weights from backend tensors.
func FromBackendTensors(cfg *Config, tensors map[string]*backend.Tensor) (*Weights, error) {
	if len(tensors) == 0 {
		return nil, fmt.Errorf("nedo: empty tensor map")
	}
	resolved, err := resolveConfigFromShapes(cfg, func(name string) ([]int, bool) {
		t, ok := tensors[name]
		if !ok || t == nil {
			return nil, false
		}
		return t.Shape, true
	}, nil)
	if err != nil {
		return nil, err
	}
	w := &Weights{Config: resolved}
	w.EnsureAggStorage()
	ptrs := w.tensorPtrs()
	for _, spec := range resolved.TensorSpecs() {
		t, ok := tensors[spec.Name]
		if !ok || t == nil {
			return nil, fmt.Errorf("nedo: missing required tensor %q", spec.Name)
		}
		if !slices.Equal(t.Shape, spec.Shape) {
			return nil, fmt.Errorf("nedo: tensor %q has shape %v, want %v", spec.Name, t.Shape, spec.Shape)
		}
		if len(t.F32) != spec.Elements() {
			return nil, fmt.Errorf("nedo: tensor %q F32 payload has %d elements, want %d", spec.Name, len(t.F32), spec.Elements())
		}
		*ptrs[spec.Name] = append([]float32(nil), t.F32...)
	}
	if err := w.Validate(); err != nil {
		return nil, err
	}
	return w, nil
}

// CanonicalDType normalizes user-facing weight storage dtype strings.
func CanonicalDType(dtype string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(dtype)) {
	case "", "fp32", "f32", "float32":
		return "fp32", nil
	case "fp16", "f16", "float16":
		return "fp16", nil
	case "q8", "int8":
		return "q8", nil
	default:
		return "", fmt.Errorf("nedo: unsupported weight dtype %q (want fp32, fp16, or q8)", dtype)
	}
}

// --- Safetensors loader & writer (zero-dep, supports F32, F16, BF16) ---

type safeTensorHeaderEntry struct {
	DType       string  `json:"dtype"`
	Shape       []int64 `json:"shape"`
	DataOffsets []int64 `json:"data_offsets"`
}

// LoadSafetensors reads a NeDO v1 .safetensors file (F32, F16, or BF16).
// If cfg is nil, Config is inferred from enc.w1 shape and optional __metadata__.
func LoadSafetensors(path string, cfg *Config) (*Weights, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read safetensors %s: %w", path, err)
	}
	w, err := LoadSafetensorsBytes(data, cfg)
	if err != nil {
		return nil, fmt.Errorf("load safetensors %s: %w", path, err)
	}
	return w, nil
}

// LoadSafetensorsBytes parses raw .safetensors bytes into validated FP32 Weights.
// Supports F32, F16, and BF16 source tensors.
func LoadSafetensorsBytes(data []byte, cfg *Config) (*Weights, error) {
	if len(data) < safeTensorsHeaderLenBytes {
		return nil, fmt.Errorf("safetensors payload too small (%d bytes)", len(data))
	}
	headerLen := binary.LittleEndian.Uint64(data[:safeTensorsHeaderLenBytes])
	if headerLen == 0 {
		return nil, fmt.Errorf("safetensors header length is zero")
	}
	payloadStart := uint64(safeTensorsHeaderLenBytes) + headerLen
	if headerLen > uint64(len(data)-safeTensorsHeaderLenBytes) {
		return nil, fmt.Errorf("safetensors header length %d exceeds payload (%d bytes)", headerLen, len(data)-safeTensorsHeaderLenBytes)
	}
	headerBytes := data[safeTensorsHeaderLenBytes:payloadStart]
	payload := data[payloadStart:]

	var rawHeader map[string]json.RawMessage
	if err := json.Unmarshal(headerBytes, &rawHeader); err != nil {
		return nil, fmt.Errorf("parse safetensors header JSON: %w", err)
	}
	var metadata map[string]string
	entries := make(map[string]safeTensorHeaderEntry, len(rawHeader))
	shapes := make(map[string][]int, len(rawHeader))
	for key, val := range rawHeader {
		if key == "__metadata__" {
			if err := json.Unmarshal(val, &metadata); err != nil {
				return nil, fmt.Errorf("parse safetensors __metadata__: %w", err)
			}
			continue
		}
		var entry safeTensorHeaderEntry
		if err := json.Unmarshal(val, &entry); err != nil {
			return nil, fmt.Errorf("parse safetensors entry %q: %w", key, err)
		}
		if len(entry.DataOffsets) != 2 {
			return nil, fmt.Errorf("safetensors tensor %q must have 2 data_offsets, got %d", key, len(entry.DataOffsets))
		}
		if entry.DataOffsets[0] < 0 || entry.DataOffsets[1] < entry.DataOffsets[0] || entry.DataOffsets[1] > int64(len(payload)) {
			return nil, fmt.Errorf("safetensors tensor %q has out-of-bounds data_offsets %v (payload %d bytes)", key, entry.DataOffsets, len(payload))
		}
		shape := make([]int, len(entry.Shape))
		for i, d := range entry.Shape {
			if d < 0 || d > math.MaxInt {
				return nil, fmt.Errorf("safetensors tensor %q has invalid dim %d", key, d)
			}
			shape[i] = int(d)
		}
		entries[key] = entry
		shapes[key] = shape
	}

	resolved, err := resolveConfigFromShapes(cfg, func(name string) ([]int, bool) {
		s, ok := shapes[name]
		return s, ok
	}, metadata)
	if err != nil {
		return nil, err
	}

	w := &Weights{Config: resolved}
	w.EnsureAggStorage()
	ptrs := w.tensorPtrs()
	for _, spec := range resolved.TensorSpecs() {
		entry, ok := entries[spec.Name]
		if !ok {
			return nil, fmt.Errorf("safetensors missing required tensor %q", spec.Name)
		}
		gotShape := shapes[spec.Name]
		if !slices.Equal(gotShape, spec.Shape) {
			return nil, fmt.Errorf("safetensors tensor %q has shape %v, want %v", spec.Name, gotShape, spec.Shape)
		}
		rawSlice := payload[entry.DataOffsets[0]:entry.DataOffsets[1]]
		vals, err := decodeSafeTensorFloats(spec.Name, entry.DType, spec.Elements(), rawSlice)
		if err != nil {
			return nil, err
		}
		*ptrs[spec.Name] = vals
	}
	if err := w.Validate(); err != nil {
		return nil, err
	}
	return w, nil
}

// SaveSafetensors writes Weights to a .safetensors file using dtype "F32", "F16", or "BF16".
func (w *Weights) SaveSafetensors(path, dtype string) error {
	raw, err := w.EncodeSafetensors(dtype)
	if err != nil {
		return err
	}
	return os.WriteFile(path, raw, 0o644)
}

// EncodeSafetensors serializes Weights to standard .safetensors bytes ("F32", "F16", or "BF16").
func (w *Weights) EncodeSafetensors(dtype string) ([]byte, error) {
	if err := w.Validate(); err != nil {
		return nil, err
	}
	stDType := strings.ToUpper(strings.TrimSpace(dtype))
	if stDType == "" || stDType == "FP32" {
		stDType = "F32"
	} else if stDType == "FP16" {
		stDType = "F16"
	}
	if stDType != "F32" && stDType != "F16" && stDType != "BF16" {
		return nil, fmt.Errorf("nedo: unsupported safetensors dtype %q (want F32, F16, or BF16)", dtype)
	}

	ptrs := w.tensorPtrs()
	scaleMin, scaleMax := w.Config.EffectiveScaleBounds()
	dtypeLabel := map[string]string{"F32": "fp32", "F16": "fp16", "BF16": "bf16"}[stDType]
	headerObj := map[string]any{
		"__metadata__": map[string]string{
			"arch":                w.Config.Arch,
			"latent_dim":          strconv.Itoa(w.Config.LatentDim),
			"k_his":               strconv.Itoa(w.Config.KHis),
			"input_dim":           strconv.Itoa(w.Config.InputDim),
			"activation":          w.Config.Activation,
			"layer_norm_eps":      strconv.FormatFloat(float64(w.Config.LayerNormEps), 'g', -1, 32),
			"scale_init":          strconv.FormatFloat(float64(w.Config.ScaleInit), 'g', -1, 32),
			"rms_eps":             strconv.FormatFloat(float64(w.Config.RMSEps), 'g', -1, 32),
			"max_log_scale_delta": strconv.FormatFloat(float64(w.Config.MaxLogScaleDelta), 'g', -1, 32),
			"scale_min":           strconv.FormatFloat(float64(scaleMin), 'g', -1, 32),
			"scale_max":           strconv.FormatFloat(float64(scaleMax), 'g', -1, 32),
			"dtype":               dtypeLabel,
		},
	}
	if w.Config.IsV2() || w.Config.IsV3() || w.Config.IsV4() {
		meta := headerObj["__metadata__"].(map[string]string)
		meta["num_agg_layers"] = strconv.Itoa(w.Config.EffectiveAggLayers())
		meta["laplacian_agg"] = strconv.FormatBool(w.Config.LaplacianAgg)
		meta["local_scale"] = strconv.FormatBool(w.Config.LocalScale)
		meta["global_context"] = strconv.FormatBool(w.Config.GlobalContext)
		meta["local_scale_max"] = strconv.FormatFloat(float64(w.Config.LocalScaleMax), 'g', -1, 32)
		meta["curvature_precond"] = strconv.FormatBool(w.Config.CurvaturePrecond)
		meta["edge_weight_agg"] = strconv.FormatBool(w.Config.EdgeWeightAgg)
		meta["residual_skip"] = strconv.FormatBool(w.Config.ResidualSkip)
	}
	var payload bytes.Buffer
	for _, spec := range w.Config.TensorSpecs() {
		vals := *ptrs[spec.Name]
		start := int64(payload.Len())
		switch stDType {
		case "F32":
			buf := make([]byte, 4*len(vals))
			for i, v := range vals {
				binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
			}
			payload.Write(buf)
		case "F16":
			buf := make([]byte, 2*len(vals))
			for i, v := range vals {
				binary.LittleEndian.PutUint16(buf[i*2:], float32ToHalf(v))
			}
			payload.Write(buf)
		case "BF16":
			buf := make([]byte, 2*len(vals))
			for i, v := range vals {
				binary.LittleEndian.PutUint16(buf[i*2:], float32ToBFloat16(v))
			}
			payload.Write(buf)
		}
		end := int64(payload.Len())
		shape64 := make([]int64, len(spec.Shape))
		for i, d := range spec.Shape {
			shape64[i] = int64(d)
		}
		headerObj[spec.Name] = safeTensorHeaderEntry{
			DType:       stDType,
			Shape:       shape64,
			DataOffsets: []int64{start, end},
		}
	}

	headerBytes, err := json.Marshal(headerObj)
	if err != nil {
		return nil, err
	}
	// Pad header with spaces to 8-byte alignment per safetensors convention.
	if rem := len(headerBytes) % 8; rem != 0 {
		headerBytes = append(headerBytes, bytes.Repeat([]byte{' '}, 8-rem)...)
	}
	out := make([]byte, 0, safeTensorsHeaderLenBytes+len(headerBytes)+payload.Len())
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(headerBytes)))
	out = append(out, lenBuf[:]...)
	out = append(out, headerBytes...)
	out = append(out, payload.Bytes()...)
	return out, nil
}

func decodeSafeTensorFloats(name, dtype string, elements int, raw []byte) ([]float32, error) {
	var elemBytes int
	switch dtype {
	case "F32":
		elemBytes = 4
	case "F16", "BF16":
		elemBytes = 2
	default:
		return nil, fmt.Errorf("safetensors tensor %q has unsupported dtype %q (want F32, F16, or BF16)", name, dtype)
	}
	wantBytes := elements * elemBytes
	if len(raw) != wantBytes {
		return nil, fmt.Errorf("safetensors tensor %q has %d bytes, want %d (%d elements * %d bytes)", name, len(raw), wantBytes, elements, elemBytes)
	}
	out := make([]float32, elements)
	switch dtype {
	case "F32":
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
		}
	case "F16":
		for i := range out {
			out[i] = halfToFloat32(binary.LittleEndian.Uint16(raw[i*2:]))
		}
	case "BF16":
		for i := range out {
			out[i] = bfloat16ToFloat32(binary.LittleEndian.Uint16(raw[i*2:]))
		}
	}
	return out, nil
}

// --- Sealed Eos MLL container save & load (FP32, FP16, packed Q8) ---

type weightFileMLLMetadata struct {
	Version            string               `json:"version"`
	LogicalTensorDType map[string]string    `json:"logical_tensor_dtypes,omitempty"`
	TensorScales       map[string]float32   `json:"tensor_scales,omitempty"`
	TensorRowScales    map[string][]float32 `json:"tensor_row_scales,omitempty"`
}

// SaveMLL writes Weights as a sealed Eos MLL weights container (with BLAKE3
// section digest verification, XWGT WeightFile metadata, and XNDO Config section).
// Supported dtype values: "fp32", "fp16", "q8".
func (w *Weights) SaveMLL(path string, dtype string) error {
	raw, err := w.EncodeMLL(dtype)
	if err != nil {
		return err
	}
	return os.WriteFile(path, raw, 0o644)
}

// EncodeMLL encodes Weights into sealed Eos MLL container bytes.
// Supported dtype values: "fp32", "fp16", "q8".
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

	w.EnsureAggStorage()
	ptrs := w.tensorPtrs()
	specs := w.Config.TensorSpecs()
	// Sort tensor names lexicographically to match eosruntime.WeightFile canonical order.
	sortedSpecs := append([]TensorSpec(nil), specs...)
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
				// 1D biases and LayerNorm weights remain FP32 for numerical fidelity.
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
		Name:        strg.Intern("manta-weights"),
		Description: strg.Intern("Eos NeDO v1 weight container"),
		Metadata: []mll.HeadMetadataEntry{
			headStringMeta(strg, "weight_file_version", mllWeightFileVersion),
			headIntMeta(strg, "weight_count", int64(len(sortedSpecs))),
			headStringMeta(strg, "nedo_arch", w.Config.Arch),
			headIntMeta(strg, "nedo_latent_dim", int64(w.Config.LatentDim)),
			headIntMeta(strg, "nedo_k_his", int64(w.Config.KHis)),
			headStringMeta(strg, "nedo_dtype", canon),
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
	xndoBody, err := json.Marshal(w.Config)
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
		{Tag: tagXNDO, Body: xndoBody, Flags: mll.SectionFlagSkippable | mll.SectionFlagSchemaless, SchemaVersion: 1},
	}
	return mll.WriteToBytes(mll.ProfileWeightsOnly, mll.V1_0, sections)
}

// LoadMLL reads and verifies a sealed Eos NeDO .mll weight file.
func LoadMLL(path string) (*Weights, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read nedo mll %s: %w", path, err)
	}
	w, err := LoadMLLBytes(data)
	if err != nil {
		return nil, fmt.Errorf("load nedo mll %s: %w", path, err)
	}
	return w, nil
}

// LoadMLLBytes parses and digest-verifies raw sealed Eos NeDO .mll container bytes.
func LoadMLLBytes(data []byte) (*Weights, error) {
	w, _, err := decodeMLLBytes(data)
	return w, err
}

// InspectMLLBytes validates and returns structural metadata for a sealed NeDO .mll file.
func InspectMLLBytes(data []byte) (MLLInfo, error) {
	_, info, err := decodeMLLBytes(data)
	return info, err
}

func decodeMLLBytes(data []byte) (*Weights, MLLInfo, error) {
	if len(data) < 4 || data[0] != 'M' || data[1] != 'L' || data[2] != 'L' || (data[3] != 0 && data[3] != 1) {
		return nil, MLLInfo{}, fmt.Errorf("nedo: input is not a valid MLL container")
	}
	reader, err := mll.ReadBytes(data, mll.WithDigestVerification())
	if err != nil {
		return nil, MLLInfo{}, fmt.Errorf("nedo: verify MLL container: %w", err)
	}
	if reader.Profile() != mll.ProfileWeightsOnly {
		return nil, MLLInfo{}, fmt.Errorf("nedo: MLL profile = %d, want %d", reader.Profile(), mll.ProfileWeightsOnly)
	}

	meta := weightFileMLLMetadata{Version: mllWeightFileVersion}
	if body, ok := reader.Section(tagXWGT); ok {
		if err := json.Unmarshal(body, &meta); err != nil {
			return nil, MLLInfo{}, fmt.Errorf("nedo: parse XWGT metadata: %w", err)
		}
	}
	var cfgPtr *Config
	var xndoRaw *Config
	if body, ok := reader.Section(tagXNDO); ok {
		parsed, err := ParseConfigJSON(body)
		if err != nil {
			return nil, MLLInfo{}, fmt.Errorf("nedo: parse XNDO config: %w", err)
		}
		cfgPtr = &parsed
		var raw Config
		if err := json.Unmarshal(body, &raw); err == nil {
			xndoRaw = &raw
		}
	}

	strgBody, ok := reader.Section(mll.TagSTRG)
	if !ok {
		return nil, MLLInfo{}, fmt.Errorf("nedo: MLL container missing STRG section")
	}
	strg, err := mll.ReadStringTable(strgBody)
	if err != nil {
		return nil, MLLInfo{}, err
	}
	tnsrBody, ok := reader.Section(mll.TagTNSR)
	if !ok {
		return nil, MLLInfo{}, fmt.Errorf("nedo: MLL container missing TNSR section")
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
			return nil, MLLInfo{}, fmt.Errorf("nedo: MLL tensor missing name for string index %d", entry.NameIdx)
		}
		shape := make([]int, len(entry.Shape))
		for i, dim := range entry.Shape {
			if dim > math.MaxInt {
				return nil, MLLInfo{}, fmt.Errorf("nedo: tensor %q dim %d overflows int", name, dim)
			}
			shape[i] = int(dim)
		}
		entries[name] = entry
		shapes[name] = shape
		storageDTypes[name] = mllDTypeLabel(entry.DType)
	}

	resolved, err := resolveConfigFromShapes(cfgPtr, func(name string) ([]int, bool) {
		s, ok := shapes[name]
		return s, ok
	}, nil)
	if err != nil {
		return nil, MLLInfo{}, err
	}
	// XNDO config JSON omits false nedo_v2/v3 booleans, which ParseConfigJSON
	// would refill from defaults; tensor shapes (plus the raw XNDO values,
	// where a 2*H width is ambiguous) are authoritative.
	if resolved.Arch == ArchV2 || resolved.Arch == ArchV3 || resolved.Arch == ArchV4 {
		h := resolved.LatentDim
		if s, ok := shapes["agg.w1"]; ok && len(s) == 2 {
			switch s[1] {
			case 3 * h:
				resolved.LaplacianAgg = true
				resolved.GlobalContext = true
			case 2 * h:
				keepResolved := xndoRaw == nil && resolved.GlobalContext && !resolved.LaplacianAgg
				if xndoRaw != nil && xndoRaw.LaplacianAgg != xndoRaw.GlobalContext {
					resolved.LaplacianAgg = xndoRaw.LaplacianAgg
					resolved.GlobalContext = xndoRaw.GlobalContext
				} else if !keepResolved {
					resolved.LaplacianAgg = true
					resolved.GlobalContext = false
				}
			case h:
				resolved.LaplacianAgg = false
				resolved.GlobalContext = false
			}
		}
		if s, ok := shapes["dir.w2"]; ok && len(s) >= 1 {
			switch s[0] {
			case 5:
				resolved.LocalScale = true
				resolved.ResidualSkip = true
			case 4:
				resolved.LocalScale = true
				if resolved.Arch == ArchV4 {
					resolved.ResidualSkip = false
				}
			case 3:
				resolved.LocalScale = false
				if resolved.Arch == ArchV4 {
					resolved.ResidualSkip = false
				}
			}
		}
		if resolved.Arch == ArchV4 {
			if s, ok := shapes["enc.w1"]; ok && len(s) == 2 && s[1] >= 7 {
				resolved.CurvaturePrecond = (s[1]-7)%6 == 0 && s[1] == 3+6*resolved.KHis+4
			}
			if xndoRaw != nil {
				resolved.EdgeWeightAgg = xndoRaw.EdgeWeightAgg
			}
		}
		numAgg := 1
		for {
			if _, ok := shapes[fmt.Sprintf("agg.%d.w1", numAgg)]; !ok {
				break
			}
			numAgg++
		}
		resolved.NumAggLayers = numAgg
	}

	w := &Weights{Config: resolved}
	w.EnsureAggStorage()
	ptrs := w.tensorPtrs()
	for _, spec := range resolved.TensorSpecs() {
		entry, ok := entries[spec.Name]
		if !ok {
			return nil, MLLInfo{}, fmt.Errorf("nedo: MLL container missing tensor %q", spec.Name)
		}
		if !slices.Equal(shapes[spec.Name], spec.Shape) {
			return nil, MLLInfo{}, fmt.Errorf("nedo: MLL tensor %q has shape %v, want %v", spec.Name, shapes[spec.Name], spec.Shape)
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
		Config:       resolved,
		ParamCount:   resolved.ParamCount(),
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
			return nil, fmt.Errorf("nedo: f32 tensor %q byte length %d != %d", name, len(entry.Data), elements*4)
		}
		out := make([]float32, elements)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(entry.Data[i*4:]))
		}
		return out, nil
	case mll.DTypeF16:
		if len(entry.Data) != elements*2 {
			return nil, fmt.Errorf("nedo: f16 tensor %q byte length %d != %d", name, len(entry.Data), elements*2)
		}
		out := make([]float32, elements)
		for i := range out {
			out[i] = halfToFloat32(binary.LittleEndian.Uint16(entry.Data[i*2:]))
		}
		return out, nil
	case mll.DTypeQ8:
		if len(entry.Data) != elements {
			return nil, fmt.Errorf("nedo: q8 tensor %q byte length %d != %d", name, len(entry.Data), elements)
		}
		out := make([]float32, elements)
		if len(rowScales) > 0 {
			if len(shape) != 2 || len(rowScales) != shape[0] {
				return nil, fmt.Errorf("nedo: q8 tensor %q row_scales len %d incompatible with shape %v", name, len(rowScales), shape)
			}
			rows, cols := shape[0], shape[1]
			for r := 0; r < rows; r++ {
				rs := rowScales[r]
				if math.IsNaN(float64(rs)) || math.IsInf(float64(rs), 0) || rs < 0 {
					return nil, fmt.Errorf("nedo: q8 tensor %q row %d invalid scale %v", name, r, rs)
				}
				base := r * cols
				if rs == 0 {
					for c := 0; c < cols; c++ {
						if entry.Data[base+c] != 0 {
							return nil, fmt.Errorf("nedo: q8 tensor %q row %d has non-zero codes with zero scale", name, r)
						}
					}
					continue
				}
				for c := 0; c < cols; c++ {
					out[base+c] = float32(int8(entry.Data[base+c])) * rs
				}
			}
			return out, nil
		}
		if math.IsNaN(float64(scale)) || math.IsInf(float64(scale), 0) || scale < 0 {
			return nil, fmt.Errorf("nedo: q8 tensor %q invalid scale %v", name, scale)
		}
		if scale == 0 {
			for _, b := range entry.Data {
				if b != 0 {
					return nil, fmt.Errorf("nedo: q8 tensor %q has non-zero codes with zero scale", name)
				}
			}
			return out, nil
		}
		for i, b := range entry.Data {
			out[i] = float32(int8(b)) * scale
		}
		return out, nil
	default:
		return nil, fmt.Errorf("nedo: unsupported MLL dtype %d for tensor %q", entry.DType, name)
	}
}

func resolveConfigFromShapes(cfg *Config, shapeOf func(name string) ([]int, bool), meta map[string]string) (Config, error) {
	if cfg != nil {
		resolved := *cfg
		if resolved.ScaleMin == 0 {
			resolved.ScaleMin = DefaultScaleMin
		}
		if resolved.ScaleMax == 0 {
			resolved.ScaleMax = DefaultScaleMax
		}
		if err := resolved.Validate(); err != nil {
			return Config{}, err
		}
		return resolved, nil
	}
	encW1Shape, ok := shapeOf("enc.w1")
	if !ok || len(encW1Shape) != 2 {
		return Config{}, fmt.Errorf("nedo: cannot infer config without 2D enc.w1 tensor")
	}
	h := encW1Shape[0]
	inputDim := encW1Shape[1]
	curvatureShape := false
	kHis := 0
	if inputDim >= 3 && (inputDim-3)%6 == 0 {
		kHis = (inputDim - 3) / 6
	} else if inputDim >= 7 && (inputDim-7)%6 == 0 {
		kHis = (inputDim - 7) / 6
		curvatureShape = true
	} else {
		return Config{}, fmt.Errorf("nedo: enc.w1 input dim %d is not 3 + 6*KHis (+4 with curvature)", inputDim)
	}
	resolved := DefaultConfig(h)
	resolved.KHis = kHis
	resolved.InputDim = inputDim
	resolved.CurvaturePrecond = curvatureShape

	if meta != nil {
		if v := meta["arch"]; v != "" {
			resolved.Arch = v
		}
		if v := meta["activation"]; v != "" {
			resolved.Activation = v
		}
		if v, err := parseMetaF32(meta, "layer_norm_eps"); err == nil && v > 0 {
			resolved.LayerNormEps = v
		}
		if v, err := parseMetaF32(meta, "scale_init"); err == nil && v > 0 {
			resolved.ScaleInit = v
		}
		if v, err := parseMetaF32(meta, "rms_eps"); err == nil && v > 0 {
			resolved.RMSEps = v
		}
		if v, err := parseMetaF32(meta, "max_log_scale_delta"); err == nil && v > 0 {
			resolved.MaxLogScaleDelta = v
		}
		if v, err := parseMetaF32(meta, "scale_min"); err == nil && v > 0 {
			resolved.ScaleMin = v
		}
		if v, err := parseMetaF32(meta, "scale_max"); err == nil && v > 0 {
			resolved.ScaleMax = v
		}
	}
	globalContext := false
	hasGlobalMeta := false
	hasLapMeta := false
	var edgeWeightAgg bool
	hasEdgeMeta := false
	var residualMeta bool
	hasResidMeta := false
	var curvatureMeta bool
	hasCurvatureMeta := false
	var localScaleMax float32
	hasLocalScaleMax := false
	if meta != nil {
		if v, err := strconv.ParseBool(meta["global_context"]); err == nil {
			globalContext = v
			hasGlobalMeta = true
		}
		if v, err := strconv.ParseBool(meta["edge_weight_agg"]); err == nil {
			if _, ok := meta["edge_weight_agg"]; ok && meta["edge_weight_agg"] != "" {
				edgeWeightAgg = v
				hasEdgeMeta = true
			}
		}
		if v, err := strconv.ParseBool(meta["residual_skip"]); err == nil {
			if _, ok := meta["residual_skip"]; ok && meta["residual_skip"] != "" {
				residualMeta = v
				hasResidMeta = true
			}
		}
		if v, err := strconv.ParseBool(meta["curvature_precond"]); err == nil {
			if _, ok := meta["curvature_precond"]; ok && meta["curvature_precond"] != "" {
				curvatureMeta = v
				hasCurvatureMeta = true
			}
		}
		if v, err := parseMetaF32(meta, "local_scale_max"); err == nil {
			localScaleMax = v
			hasLocalScaleMax = true
		}
	}
	laplacian := false
	aggWidth := 0
	hasAggWidth := false
	if s, ok := shapeOf("agg.w1"); ok && len(s) == 2 {
		aggWidth = s[1]
		hasAggWidth = true
		if s[1] == 2*h {
			laplacian = true
		}
	}
	localScale := false
	dirOutShape := 0
	hasDirShape := false
	if s, ok := shapeOf("dir.w2"); ok && len(s) >= 1 {
		dirOutShape = s[0]
		hasDirShape = true
		if s[0] == 4 || s[0] == 5 {
			localScale = true
		}
	}
	residualShape := hasDirShape && dirOutShape == 5

	numAgg := 1
	for {
		if _, ok := shapeOf(fmt.Sprintf("agg.%d.w1", numAgg)); !ok {
			break
		}
		numAgg++
	}
	if meta != nil {
		if v, err := strconv.Atoi(meta["num_agg_layers"]); err == nil && v > 0 {
			numAgg = v
		}
		if v, err := strconv.ParseBool(meta["laplacian_agg"]); err == nil {
			laplacian = v
			hasLapMeta = true
		}
		if v, err := strconv.ParseBool(meta["local_scale"]); err == nil {
			localScale = v
		}
	}
	if hasAggWidth {
		switch aggWidth {
		case 3 * h:
			laplacian = true
			globalContext = true
		case 2 * h:
			// Keep a meta-specified global-only or laplacian-only
			// config; otherwise default the extra block to laplacian.
			if !((hasGlobalMeta || hasLapMeta) && globalContext != laplacian) {
				laplacian = true
				globalContext = false
			}
		case h:
			laplacian = false
			globalContext = false
		}
	}
	isV2 := laplacian || globalContext || localScale || numAgg > 1
	if meta != nil && meta["arch"] == ArchV2 {
		isV2 = true
	}
	isV3 := meta != nil && meta["arch"] == ArchV3
	isV4 := resolved.Arch == ArchV4 || (meta != nil && meta["arch"] == ArchV4)
	if !isV4 && !isV3 && resolved.Arch != ArchV3 && (residualShape || curvatureShape) {
		isV4 = true
	}
	aggIsV3 := hasAggWidth && aggWidth == 3*h
	switch {
	case isV4:
		v4 := DefaultConfigV4(h)
		v4.KHis = kHis
		v4.InputDim = inputDim
		v4.CurvaturePrecond = curvatureShape
		if hasDirShape {
			v4.ResidualSkip = residualShape
		} else if hasResidMeta {
			v4.ResidualSkip = residualMeta
		}
		if hasEdgeMeta {
			v4.EdgeWeightAgg = edgeWeightAgg
		}
		v4.NumAggLayers = numAgg
		v4.LaplacianAgg = laplacian
		v4.GlobalContext = globalContext
		v4.LocalScale = localScale
		if hasLocalScaleMax {
			v4.LocalScaleMax = localScaleMax
		}
		if meta != nil {
			v4.Activation = resolved.Activation
			v4.LayerNormEps = resolved.LayerNormEps
			v4.RMSEps = resolved.RMSEps
			v4.MaxLogScaleDelta = resolved.MaxLogScaleDelta
			if _, ok := meta["scale_init"]; ok {
				v4.ScaleInit = resolved.ScaleInit
			}
			if _, ok := meta["scale_min"]; ok {
				v4.ScaleMin = resolved.ScaleMin
			}
			if _, ok := meta["scale_max"]; ok {
				v4.ScaleMax = resolved.ScaleMax
			}
			if hasCurvatureMeta && curvatureMeta && !curvatureShape {
				v4.CurvaturePrecond = curvatureShape
			}
		}
		resolved = v4
	case resolved.Arch == ArchV3 || isV3:
		resolved.Arch = ArchV3
		resolved.NumAggLayers = numAgg
		resolved.LaplacianAgg = laplacian
		resolved.GlobalContext = globalContext
		resolved.LocalScale = localScale
		if hasLocalScaleMax {
			resolved.LocalScaleMax = localScaleMax
		} else {
			resolved.LocalScaleMax = DefaultLocalScaleMaxV3
		}
	case resolved.Arch == ArchV2:
		resolved.NumAggLayers = numAgg
		resolved.LaplacianAgg = laplacian
		resolved.GlobalContext = globalContext
		resolved.LocalScale = localScale
		if hasLocalScaleMax {
			resolved.LocalScaleMax = localScaleMax
		}
	case aggIsV3 && (resolved.Arch == "" || resolved.Arch == ArchV1):
		resolved.Arch = ArchV3
		resolved.NumAggLayers = numAgg
		resolved.LaplacianAgg = laplacian
		resolved.GlobalContext = globalContext
		resolved.LocalScale = localScale
		if hasLocalScaleMax {
			resolved.LocalScaleMax = localScaleMax
		} else {
			resolved.LocalScaleMax = DefaultLocalScaleMaxV3
		}
	case isV2 && (resolved.Arch == "" || resolved.Arch == ArchV1 || resolved.Arch == ArchV2):
		resolved.Arch = ArchV2
		resolved.NumAggLayers = numAgg
		resolved.LaplacianAgg = laplacian
		resolved.GlobalContext = globalContext
		resolved.LocalScale = localScale
		if hasLocalScaleMax {
			resolved.LocalScaleMax = localScaleMax
		}
	}
	if err := resolved.Validate(); err != nil {
		return Config{}, err
	}
	return resolved, nil
}

func parseMetaF32(meta map[string]string, key string) (float32, error) {
	raw, ok := meta[key]
	if !ok || raw == "" {
		return 0, fmt.Errorf("missing")
	}
	v, err := strconv.ParseFloat(raw, 32)
	if err != nil {
		return 0, err
	}
	return float32(v), nil
}

// --- Low-level encoding & quantization helpers ---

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

// IEEE-754 binary16 conversion matching runtime/weight_file.go and runtime/mll_export.go.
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

func bfloat16ToFloat32(bits uint16) float32 {
	return math.Float32frombits(uint32(bits) << 16)
}

func float32ToBFloat16(value float32) uint16 {
	bits := math.Float32bits(value)
	if (bits & 0x7fffffff) > 0x7f800000 {
		// NaN: quieten and preserve payload bits.
		return uint16((bits >> 16) | 0x0040)
	}
	// Round-to-nearest-even to BF16.
	roundingBias := uint32(0x7fff) + ((bits >> 16) & 1)
	return uint16((bits + roundingBias) >> 16)
}
