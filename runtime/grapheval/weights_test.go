package grapheval

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"m31labs.dev/eos/runtime/nemotronh"
)

type stored struct {
	dtype string
	shape []int
	data  []byte
}

func writeCheckpoint(t *testing.T, tensors map[string]stored) string {
	t.Helper()
	header := map[string]any{}
	var payload []byte
	for name, x := range tensors {
		start := len(payload)
		payload = append(payload, x.data...)
		header[name] = map[string]any{"dtype": x.dtype, "shape": x.shape, "data_offsets": []int{start, len(payload)}}
	}
	h, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	file := binary.LittleEndian.AppendUint64(nil, uint64(len(h)))
	file = append(append(file, h...), payload...)
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), file, 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

func TestSafetensors(t *testing.T) {
	values := []float32{1, -2.5, 0, 4}
	var f32, bf16, f16 []byte
	for _, v := range values {
		f32 = binary.LittleEndian.AppendUint32(f32, math.Float32bits(v))
		bf16 = binary.LittleEndian.AppendUint16(bf16, nemotronh.MLX4F32ToBF16(v))
		f16 = binary.LittleEndian.AppendUint16(f16, nemotronh.Float32ToHalf(v))
	}
	tensors := map[string]stored{
		"f32":  {"F32", []int{2, 2}, f32},
		"bf16": {"BF16", []int{4}, bf16},
		"f16":  {"F16", []int{4}, f16},
		"i64":  {"I64", []int{1}, make([]byte, 8)},
		"cut":  {"F32", []int{8}, f32},
	}
	// Group k holds bias + scale*q for every q in 0..15, so 4 bits are exact. Each
	// group of each row of each matrix has its own scale and bias.
	const rows, cols, group = 2, 32, 16
	matrix := func(n int) []float32 {
		m := make([]float32, rows*cols)
		for i := range m {
			k := n*rows*cols/group + i/group
			m[i] = float32(k-3) + 0.5*float32(k+1)*float32((i*7+n)%16)
		}
		return m
	}
	quantize := func(prefix string, lead []int, matrices int) []float32 {
		var all []float32
		var w, s, b []byte
		for n := range matrices {
			m := matrix(n)
			q, err := nemotronh.PackMLX4Affine(m, rows, cols, group)
			if err != nil {
				t.Fatal(err)
			}
			all = append(all, m...)
			w, s, b = append(w, q.Weights...), append(s, q.Scales...), append(b, q.Biases...)
		}
		full := func(last int) []int { return append(slices.Clone(lead), rows, last) }
		tensors[prefix+".weight"] = stored{"U32", full(cols / 8), w}
		tensors[prefix+".scales"] = stored{"BF16", full(cols / group), s}
		tensors[prefix+".biases"] = stored{"BF16", full(cols / group), b}
		return all
	}
	flat := quantize("q", nil, 1)
	stack := quantize("stack", []int{3}, 3)
	quantize("nobias", nil, 1)
	delete(tensors, "nobias.biases")

	src, err := OpenSafetensors(writeCheckpoint(t, tensors))
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()

	for _, c := range []struct {
		name  string
		shape []int
		want  []float32
	}{
		{"f32", []int{2, 2}, values},
		{"bf16", []int{4}, values},
		{"f16", []int{4}, values},
		{"q.weight", []int{rows, cols}, flat},
		{"stack.weight", []int{3, rows, cols}, stack},
	} {
		got, err := src.Load(c.name, c.shape)
		if err != nil || !slices.Equal(got, c.want) {
			t.Errorf("%s: %v, %v; want %v", c.name, got, err, c.want)
		}
	}
	for _, c := range []struct {
		name  string
		shape []int
		err   string
	}{
		{"absent", []int{1}, "not found"},
		{"f32", []int{4}, "shape [2 2], want [4]"},
		{"i64", []int{1}, "dtype I64"},
		{"cut", []int{8}, "bytes"},
		{"q.weight", []int{rows, 64}, "shape"},
		{"q.weight", []int{cols}, "matrix shape"},
		{"stack.weight", []int{rows, cols}, "shape"},
		{"nobias.weight", []int{rows, cols}, `"nobias.biases" not found`},
	} {
		if _, err := src.Load(c.name, c.shape); err == nil || !strings.Contains(err.Error(), c.err) {
			t.Errorf("%s %v: error %v, want %q", c.name, c.shape, err, c.err)
		}
	}
	if _, err := OpenSafetensors(t.TempDir()); err == nil {
		t.Error("empty directory: want an error")
	}
}
