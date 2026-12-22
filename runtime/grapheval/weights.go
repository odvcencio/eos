package grapheval

import (
	"fmt"
	"slices"
	"strings"

	"m31labs.dev/eos/runtime/nemotronh"
)

// Safetensors is a WeightSource over the safetensors files of a checkpoint
// directory. Names are full tensor names, such as "lm_head.weight".
type Safetensors struct {
	r *nemotronh.SafetensorsReader
}

// OpenSafetensors opens the checkpoint in dir.
func OpenSafetensors(dir string) (*Safetensors, error) {
	r, err := nemotronh.OpenSafetensors(dir)
	if err != nil {
		return nil, fmt.Errorf("grapheval: %w", err)
	}
	return &Safetensors{r: r}, nil
}

// Close closes the checkpoint files.
func (s *Safetensors) Close() error { return s.r.Close() }

// Load reads an F32, BF16 or F16 tensor of the given shape. A "p.weight" with a
// "p.scales" companion is an MLX affine 4-bit matrix, or a stack of them, and
// shape is its dequantized shape.
func (s *Safetensors) Load(name string, shape []int) ([]float32, error) {
	if prefix, ok := strings.CutSuffix(name, ".weight"); ok {
		if scales, quantized := s.r.Info(prefix + ".scales"); quantized {
			return s.loadMLX4(prefix, scales.Shape, shape)
		}
	}
	tm, ok := s.r.Info(name)
	if !ok {
		return nil, fmt.Errorf("grapheval: tensor %q not found", name)
	}
	if err := check(tm, shape, map[string]int{"F32": 4, "BF16": 2, "F16": 2}); err != nil {
		return nil, err
	}
	data, _, err := s.r.ReadFloat32(name)
	return data, err
}

// check compares a tensor's header with the wanted shape and element types,
// and its byte length with both, before anything is allocated for it.
func check(tm nemotronh.TensorMeta, shape []int, width map[string]int) error {
	if !slices.Equal(tm.Shape, shape) {
		return fmt.Errorf("grapheval: tensor %q has shape %v, want %v", tm.Name, tm.Shape, shape)
	}
	w, ok := width[tm.DType]
	if !ok {
		return fmt.Errorf("grapheval: tensor %q has unsupported dtype %s", tm.Name, tm.DType)
	}
	if want := int64(count(shape)) * int64(w); tm.ByteLen != want {
		return fmt.Errorf("grapheval: tensor %q has %d bytes, want %d", tm.Name, tm.ByteLen, want)
	}
	return nil
}

func (s *Safetensors) loadMLX4(prefix string, scaleShape, shape []int) ([]float32, error) {
	if len(shape) < 2 {
		return nil, fmt.Errorf("grapheval: %s is quantized and needs a matrix shape, got %v", prefix, shape)
	}
	lead := shape[:len(shape)-2]
	rows, cols := shape[len(shape)-2], shape[len(shape)-1]
	group := 0
	if n := len(scaleShape); n > 0 && scaleShape[n-1] > 0 {
		group = cols / scaleShape[n-1]
	}
	if group <= 0 || group%8 != 0 || cols%group != 0 {
		return nil, fmt.Errorf("grapheval: %s: scales of shape %v do not fit %d columns", prefix, scaleShape, cols)
	}

	var raw [3][]byte
	for i, part := range []struct {
		suffix, dtype string
		width, last   int
	}{{".weight", "U32", 4, cols / 8}, {".scales", "BF16", 2, cols / group}, {".biases", "BF16", 2, cols / group}} {
		name := prefix + part.suffix
		tm, ok := s.r.Info(name)
		if !ok {
			return nil, fmt.Errorf("grapheval: tensor %q not found", name)
		}
		want := append(slices.Clone(lead), rows, part.last)
		if err := check(tm, want, map[string]int{part.dtype: part.width}); err != nil {
			return nil, err
		}
		err := s.r.StreamTensor(name, 0, func(chunk []byte, _ int64) error {
			raw[i] = append(raw[i], chunk...)
			return nil
		})
		if err != nil {
			return nil, fmt.Errorf("grapheval: %w", err)
		}
	}

	matrices := count(lead)
	out := make([]float32, count(shape))
	for m := range matrices {
		part := func(b []byte) []byte {
			size := len(b) / matrices
			return b[m*size : (m+1)*size]
		}
		q := nemotronh.MLX4Matrix{Rows: rows, Cols: cols, GroupSize: group,
			Weights: part(raw[0]), Scales: part(raw[1]), Biases: part(raw[2])}
		if err := q.Validate(); err != nil {
			return nil, fmt.Errorf("grapheval: %s: %w", prefix, err)
		}
		for row := range rows {
			at := (m*rows + row) * cols
			if err := nemotronh.MLX4AffineDequantRow(q, row, out[at:at+cols]); err != nil {
				return nil, fmt.Errorf("grapheval: %s: %w", prefix, err)
			}
		}
	}
	return out, nil
}
