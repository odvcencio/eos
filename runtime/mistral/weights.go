package mistral

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
)

const (
	maxWeightHeader = 32 << 20
	maxWeightShards = 256
	maxWeightFloats = 64 << 20 // bound a single materialized result to 256 MiB
	projectionBytes = 2 << 20
)

// Weights keeps shard descriptors and tensor locations, not decoded weights.
type Weights struct {
	files   []*os.File
	tensors map[string]weightTensor
}

type weightTensor struct {
	file   *os.File
	offset int64
	dtype  string
	shape  []int
	width  int
}

// OpenWeights accepts a native consolidated checkpoint, or the conventional
// model.safetensors layout. A present index must describe the shards exactly.
func OpenWeights(dir string) (*Weights, error) {
	root, err := os.OpenRoot(dir)
	if err != nil {
		return nil, err
	}
	defer root.Close()
	w := &Weights{tensors: make(map[string]weightTensor)}
	if err := w.open(root); err != nil {
		w.Close()
		return nil, fmt.Errorf("mistral: open weights: %w", err)
	}
	return w, nil
}

func (w *Weights) Close() error {
	if w == nil {
		return nil
	}
	var err error
	for _, f := range w.files {
		err = errors.Join(err, f.Close())
	}
	w.files, w.tensors = nil, nil
	return err
}

// Iterate object members instead of unmarshalling into a map that silently
// overwrites duplicate tensor names.
func weightObject(r io.Reader, visit func(string, *json.Decoder) error) error {
	d := json.NewDecoder(r)
	if tok, err := d.Token(); err != nil || tok != json.Delim('{') {
		return fmt.Errorf("expected JSON object")
	}
	for d.More() {
		key, err := d.Token()
		if err != nil {
			return err
		}
		name, ok := key.(string)
		if !ok || name == "" {
			return fmt.Errorf("invalid tensor name")
		}
		if err := visit(name, d); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
	}
	if _, err := d.Token(); err != nil {
		return err
	}
	if _, err := d.Token(); err != io.EOF {
		return fmt.Errorf("unexpected data after JSON object")
	}
	return nil
}

type shardIndex map[string]string

func (m *shardIndex) UnmarshalJSON(b []byte) error {
	if *m != nil {
		return fmt.Errorf("duplicate weight_map")
	}
	*m = make(shardIndex)
	return weightObject(bytes.NewReader(b), func(name string, d *json.Decoder) error {
		if _, ok := (*m)[name]; ok {
			return fmt.Errorf("duplicate tensor in index")
		}
		var path string
		if err := d.Decode(&path); err != nil {
			return err
		}
		if !filepath.IsLocal(path) || strings.ContainsAny(path, `\:`) || !strings.HasSuffix(path, ".safetensors") || filepath.Clean(path) != path {
			return fmt.Errorf("invalid shard path %q", path)
		}
		(*m)[name] = path
		return nil
	})
}

func (w *Weights) open(root *os.Root) error {
	for _, base := range []string{"consolidated.safetensors", "model.safetensors"} {
		idx, err := root.Open(base + ".index.json")
		if errors.Is(err, os.ErrNotExist) {
			if _, err := root.Stat(base); errors.Is(err, os.ErrNotExist) {
				continue
			}
			return w.openShard(root, base, nil)
		}
		if err != nil {
			return err
		}
		var index struct {
			Map shardIndex `json:"weight_map"`
		}
		err = readJSON(idx, &index)
		idx.Close()
		if err != nil {
			return err
		}
		if len(index.Map) == 0 {
			return fmt.Errorf("empty weight_map")
		}
		shards := make(map[string]bool)
		for _, path := range index.Map {
			shards[path] = true
			if len(shards) > maxWeightShards {
				return fmt.Errorf("too many weight shards")
			}
		}
		for path := range shards {
			if err := w.openShard(root, path, index.Map); err != nil {
				return fmt.Errorf("%s: %w", path, err)
			}
		}
		if len(w.tensors) != len(index.Map) {
			return fmt.Errorf("index references missing tensors")
		}
		return nil
	}
	return fmt.Errorf("no consolidated or model safetensors checkpoint")
}

func (w *Weights) openShard(root *os.Root, path string, index shardIndex) error {
	st, err := root.Stat(path)
	if err != nil {
		return err
	}
	if !st.Mode().IsRegular() {
		return fmt.Errorf("expected a regular shard file")
	}
	f, err := root.Open(path)
	if err != nil {
		return err
	}
	w.files = append(w.files, f)
	st, err = f.Stat()
	if err != nil {
		return err
	}
	var size uint64
	if err := binary.Read(f, binary.LittleEndian, &size); err != nil {
		return err
	}
	if size == 0 || size > maxWeightHeader || int64(size) > st.Size()-8 {
		return fmt.Errorf("invalid safetensors header length %d", size)
	}
	base := 8 + int64(size)
	type span struct{ start, end int64 }
	var spans []span
	err = weightObject(io.LimitReader(f, int64(size)), func(name string, d *json.Decoder) error {
		if name == "__metadata__" {
			var metadata json.RawMessage
			return d.Decode(&metadata)
		}
		if _, ok := w.tensors[name]; ok {
			return fmt.Errorf("duplicate tensor")
		}
		if index != nil && index[name] != path {
			return fmt.Errorf("tensor does not match index")
		}
		var meta struct {
			DType   string  `json:"dtype"`
			Shape   []int   `json:"shape"`
			Offsets []int64 `json:"data_offsets"`
		}
		if err := d.Decode(&meta); err != nil {
			return err
		}
		if meta.Shape == nil || len(meta.Shape) > 8 || len(meta.Offsets) != 2 {
			return fmt.Errorf("invalid tensor metadata")
		}
		n, err := checkedCount(meta.Shape...)
		if err != nil {
			return err
		}
		var width int
		switch meta.DType {
		case "F32":
			width = 4
		case "BF16", "F16":
			width = 2
		case "U8", "F8_E4M3":
			width = 1
		default:
			return fmt.Errorf("unsupported weight dtype %q", meta.DType)
		}
		start, end := meta.Offsets[0], meta.Offsets[1]
		if start < 0 || end < start || end > st.Size()-base || n > math.MaxInt/width || end-start != int64(n*width) {
			return fmt.Errorf("invalid data offsets or byte count for %s %v", meta.DType, meta.Shape)
		}
		spans = append(spans, span{start, end})
		w.tensors[name] = weightTensor{file: f, offset: base + start, dtype: meta.DType, shape: meta.Shape, width: width}
		return nil
	})
	if err != nil {
		return err
	}
	sort.Slice(spans, func(i, j int) bool { return spans[i].start < spans[j].start })
	end := int64(0)
	for _, s := range spans {
		if s.start != end {
			return fmt.Errorf("overlapping or noncontiguous tensor data")
		}
		end = s.end
	}
	if len(spans) == 0 || end != st.Size()-base {
		return fmt.Errorf("incomplete safetensors payload")
	}
	return nil
}

func checkedCount(dims ...int) (int, error) {
	n := 1
	for _, d := range dims {
		if d <= 0 || n > math.MaxInt/d {
			return 0, fmt.Errorf("mistral: invalid tensor dimensions")
		}
		n *= d
	}
	return n, nil
}

func (w *Weights) tensor(name string, shape ...int) (weightTensor, error) {
	if w == nil || w.tensors == nil {
		return weightTensor{}, fmt.Errorf("mistral: weights are closed")
	}
	t, ok := w.tensors[name]
	if !ok {
		return t, fmt.Errorf("mistral: missing tensor %q", name)
	}
	if !slices.Equal(t.shape, shape) {
		return t, fmt.Errorf("mistral: %s expected shape %v, got %v", name, shape, t.shape)
	}
	return t, nil
}

func halfToFloat(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := (h >> 10) & 31
	frac := uint32(h & 1023)
	switch exp {
	case 0:
		if frac == 0 {
			return math.Float32frombits(sign)
		}
		e := -14
		for frac&0x400 == 0 {
			frac <<= 1
			e--
		}
		return math.Float32frombits(sign | uint32(e+127)<<23 | (frac&0x3ff)<<13)
	case 31:
		return math.Float32frombits(sign | 0x7f800000 | frac<<13)
	default:
		return math.Float32frombits(sign | uint32(exp+112)<<23 | frac<<13)
	}
}

func (t weightTensor) decode(dst []float32, raw []byte) {
	switch t.dtype {
	case "F32":
		for i := range dst {
			dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
		}
	case "BF16":
		for i := range dst {
			dst[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(raw[2*i:])) << 16)
		}
	case "F16":
		for i := range dst {
			dst[i] = halfToFloat(binary.LittleEndian.Uint16(raw[2*i:]))
		}
	}
}

// The caller has already checked the full shape and requested range.
func (t weightTensor) floats(first, n int) ([]float32, error) {
	if t.width < 2 || n > maxWeightFloats {
		return nil, fmt.Errorf("mistral: cannot materialize %d values of type %s", n, t.dtype)
	}
	result := make([]float32, n)
	raw := make([]byte, min(projectionBytes, n*t.width))
	for i := 0; i < n; {
		count := min(n-i, len(raw)/t.width)
		if _, err := t.file.ReadAt(raw[:count*t.width], t.offset+int64((first+i)*t.width)); err != nil {
			return nil, err
		}
		t.decode(result[i:i+count], raw)
		i += count
	}
	return result, nil
}

func (w *Weights) Vector(name string, size int) ([]float32, error) {
	t, err := w.tensor(name+".weight", size)
	if err != nil {
		return nil, err
	}
	return t.floats(0, size)
}

func (w *Weights) Matrix(name string, rows, cols int) ([]float32, error) {
	t, err := w.tensor(name+".weight", rows, cols)
	if err != nil {
		return nil, err
	}
	return t.floats(0, rows*cols)
}

func (w *Weights) Embedding(name string, id, rows, cols int) ([]float32, error) {
	if id < 0 || id >= rows {
		return nil, fmt.Errorf("mistral: embedding id %d out of range", id)
	}
	t, err := w.tensor(name+".weight", rows, cols)
	if err != nil {
		return nil, err
	}
	return t.floats(id*cols, cols)
}

// Project streams row blocks, including the vocabulary projection. It never
// expands an entire dense or packed matrix into a float32 temporary.
func (w *Weights) Project(name string, x []float32, rows int) ([]float32, error) {
	cols := len(x)
	if _, err := checkedCount(rows, cols); err != nil || rows > maxWeightFloats || cols > projectionBytes/4 {
		return nil, fmt.Errorf("mistral: invalid projection dimensions %d x %d", rows, cols)
	}
	if w == nil || w.tensors == nil {
		return nil, fmt.Errorf("mistral: weights are closed")
	}
	if _, ok := w.tensors[name+".weight"]; !ok {
		return w.projectNVFP4(name, x, rows)
	}
	if t := w.tensors[name+".weight"]; t.dtype == "U8" {
		src, err := w.mxSource(name, rows, cols)
		if err != nil {
			return nil, err
		}
		codes := make([]byte, rows*src.codes.shape[1])
		scales := make([]byte, rows*src.scales.shape[1])
		if err := src.readRows(0, codes, scales); err != nil {
			return nil, err
		}
		return MXFP4MatVec(codes, scales, x, rows, cols)
	}
	t, err := w.tensor(name+".weight", rows, cols)
	if err != nil {
		return nil, err
	}
	if t.width < 2 {
		return nil, fmt.Errorf("mistral: invalid dense dtype %q", t.dtype)
	}
	stride := cols * t.width
	chunk := min(rows, projectionBytes/stride)
	raw := make([]byte, chunk*stride)
	row := make([]float32, cols)
	out := make([]float32, rows)
	for start := 0; start < rows; start += chunk {
		count := min(chunk, rows-start)
		if _, err := t.file.ReadAt(raw[:count*stride], t.offset+int64(start*stride)); err != nil {
			return nil, err
		}
		for i := range count {
			t.decode(row, raw[i*stride:])
			var sum float32
			for j, v := range x {
				sum += v * row[j]
			}
			out[start+i] = sum
		}
	}
	return out, nil
}

// packedMatrix borrows a cache slot. Its slices remain valid until the caller
// reuses that slot. The payload is packed codes, block scales, then an F32 gain.
type packedMatrix struct {
	codes, scales []byte
	multiplier    float32
	rows, cols    int
}

func (m packedMatrix) project(x []float32) ([]float32, error) {
	return NVFP4MatVec(m.codes, m.scales, m.multiplier, x, m.rows, m.cols)
}

func packedBytes(rows, cols int) (int, error) {
	if _, err := checkedCount(rows, cols); err != nil || rows > maxWeightFloats || cols > projectionBytes/4 {
		return 0, errFP4Shape
	}
	perRow := (cols+1)/2 + (cols+15)/16
	if rows > (math.MaxInt-4)/perRow {
		return 0, errFP4Shape
	}
	return rows*perRow + 4, nil
}

type packedSource struct {
	codes, scales weightTensor
	multiplier    float32
}

// Both streamed and cached projections use the same tensor layout and scale.
func (w *Weights) packedSource(name string, rows, cols int, gain []byte) (packedSource, error) {
	var src packedSource
	packed, err := w.tensor(name+".weight_packed", rows, (cols+1)/2)
	if err != nil {
		return src, err
	}
	scales, err := w.tensor(name+".weight_scale", rows, (cols+15)/16)
	if err != nil {
		return src, err
	}
	global, ok := w.tensors[name+".weight_global_scale"]
	if !ok || global.dtype != "F32" || !(len(global.shape) == 0 || slices.Equal(global.shape, []int{1})) || packed.dtype != "U8" || scales.dtype != "F8_E4M3" {
		return src, fmt.Errorf("mistral: %s invalid NVFP4 tensor types or global scale shape", name)
	}
	if _, err := global.file.ReadAt(gain, global.offset); err != nil {
		return src, err
	}
	// Compressed-tensors stores the quantization gain. Dequantization divides
	// the E4M3 block scales by that gain. The input remains full precision.
	multiplier := 1 / math.Float32frombits(binary.LittleEndian.Uint32(gain))
	if !(multiplier > 0) || math.IsInf(float64(multiplier), 0) {
		return src, fmt.Errorf("mistral: %s invalid global scale", name)
	}
	return packedSource{codes: packed, scales: scales, multiplier: multiplier}, nil
}

func (s packedSource) readRows(start int, codes, scales []byte) error {
	if _, err := s.codes.file.ReadAt(codes, s.codes.offset+int64(start*s.codes.shape[1])); err != nil {
		return err
	}
	_, err := s.scales.file.ReadAt(scales, s.scales.offset+int64(start*s.scales.shape[1]))
	return err
}

// loadPacked reads directly into buf. A failed load may have overwritten part
// of the slot, so callers must evict its previous entry before loading.
func (w *Weights) loadPacked(name string, rows, cols int, buf []byte) (packedMatrix, error) {
	n, err := packedBytes(rows, cols)
	if err != nil {
		return packedMatrix{}, err
	}
	if len(buf) < n {
		return packedMatrix{}, fmt.Errorf("mistral: %s cache slot has %d bytes, need %d", name, len(buf), n)
	}
	src, err := w.packedSource(name, rows, cols, buf[n-4:n])
	if err != nil {
		return packedMatrix{}, err
	}
	split := rows * src.codes.shape[1]
	codes, scales := buf[:split:split], buf[split:n-4:n-4]
	if err := src.readRows(0, codes, scales); err != nil {
		return packedMatrix{}, err
	}
	for i, s := range scales {
		if int(s) >= len(nvfp4Blocks) {
			return packedMatrix{}, fmt.Errorf("mistral: %s invalid NVFP4 scale 0x%02x at block %d", name, s, i)
		}
	}
	return packedMatrix{codes: codes, scales: scales, multiplier: src.multiplier, rows: rows, cols: cols}, nil
}

func (w *Weights) projectNVFP4(name string, x []float32, rows int) ([]float32, error) {
	cols := len(x)
	var gain [4]byte
	src, err := w.packedSource(name, rows, cols, gain[:])
	if err != nil {
		return nil, err
	}
	stride, blocks := src.codes.shape[1], src.scales.shape[1]
	chunk := min(rows, projectionBytes/(stride+blocks))
	codes := make([]byte, chunk*stride)
	factors := make([]byte, chunk*blocks)
	out := make([]float32, rows)
	for start := 0; start < rows; start += chunk {
		count := min(chunk, rows-start)
		if err := src.readRows(start, codes[:count*stride], factors[:count*blocks]); err != nil {
			return nil, err
		}
		part, err := NVFP4MatVec(codes[:count*stride], factors[:count*blocks], src.multiplier, x, count, cols)
		if err != nil {
			return nil, fmt.Errorf("mistral: %s: %w", name, err)
		}
		copy(out[start:], part)
	}
	return out, nil
}

// Native Nano stores E2M1 codes and UE8M0 scales as unsigned bytes. Dense
// parameters are already BF16 in model units despite optional FP8 cast scales.
func (w *Weights) mxSource(name string, rows, cols int) (packedSource, error) {
	var src packedSource
	codes, err := w.tensor(name+".weight", rows, (cols+1)/2)
	if err != nil {
		return src, err
	}
	scales, err := w.tensor(name+".weight_scale", rows, (cols+31)/32)
	if err != nil {
		return src, err
	}
	if codes.dtype != "U8" || scales.dtype != "U8" || rows > deviceTileBytes/(codes.shape[1]+scales.shape[1]) {
		return src, fmt.Errorf("mistral: invalid MXFP4 payload %s", name)
	}
	return packedSource{codes, scales, 1}, nil
}
