package mistral

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func putWeightFile(t *testing.T, dir, name, header string, data []byte) {
	t.Helper()
	f, err := os.Create(filepath.Join(dir, name))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := binary.Write(f, binary.LittleEndian, uint64(len(header))); err != nil {
		t.Fatal(err)
	}
	if _, err := f.WriteString(header); err != nil {
		t.Fatal(err)
	}
	if _, err := f.Write(data); err != nil {
		t.Fatal(err)
	}
}

func openTestWeights(t *testing.T, dir string) *Weights {
	t.Helper()
	w, err := OpenWeights(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := w.Close(); err != nil {
			t.Error(err)
		}
	})
	return w
}

func TestWeightsDenseAndEmbedding(t *testing.T) {
	dir := t.TempDir()
	const header = `{
		"__metadata__":{"format":"pt"},
		"norm.weight":{"dtype":"F16","shape":[4],"data_offsets":[0,8]},
		"output.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[8,24]},
		"tok_embeddings.weight":{"dtype":"BF16","shape":[3,2],"data_offsets":[24,36]}}`
	var data bytes.Buffer
	for _, v := range []any{
		[]uint16{0x3c00, 0xc000, 0x0001, 0x8000},
		[]float32{1, 2, 3, -4},
		[]uint16{0, 0, 0x3fc0, 0xbf80, 0x4000, 0x4040},
	} {
		if err := binary.Write(&data, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
	}
	putWeightFile(t, dir, "consolidated.safetensors", header, data.Bytes())
	w := openTestWeights(t, dir)
	if got, err := w.Vector("norm", 4); err != nil || !slices.Equal(got, []float32{1, -2, 1.0 / (1 << 24), 0}) || math.Float32bits(got[3]) != 1<<31 {
		t.Fatalf("F16 = %v, %v", got, err)
	}
	if got, err := w.Matrix("output", 2, 2); err != nil || !slices.Equal(got, []float32{1, 2, 3, -4}) {
		t.Fatalf("F32 matrix = %v, %v", got, err)
	}
	if got, err := w.Project("output", []float32{2, 3}, 2); err != nil || !slices.Equal(got, []float32{8, -6}) {
		t.Fatalf("dense projection = %v, %v", got, err)
	}
	// Remove the last row after metadata validation. Reading the middle row
	// still succeeds only if the reader does not fetch the whole embedding.
	if err := os.Truncate(filepath.Join(dir, "consolidated.safetensors"), int64(8+len(header)+32)); err != nil {
		t.Fatal(err)
	}
	if got, err := w.Embedding("tok_embeddings", 1, 3, 2); err != nil || !slices.Equal(got, []float32{1.5, -1}) {
		t.Fatalf("BF16 row = %v, %v", got, err)
	}
	for _, id := range []int{-1, 2, 3} {
		if _, err := w.Embedding("tok_embeddings", id, 3, 2); err == nil {
			t.Fatalf("accepted missing/out-of-range row %d", id)
		}
	}
	if _, err := w.Matrix("output", 4, 1); err == nil {
		t.Fatal("accepted wrong matrix shape")
	}
	if _, err := w.Project("output", []float32{1}, math.MaxInt); err == nil {
		t.Fatal("accepted invalid projection")
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := w.Vector("norm", 4); err == nil {
		t.Fatal("read after Close")
	}
}

func TestWeightsChunkedVocabulary(t *testing.T) {
	dir := t.TempDir()
	const cols = 1024
	const rows = projectionBytes/(4*cols) + 1
	payload := make([]byte, 4*rows*cols)
	binary.LittleEndian.PutUint32(payload, math.Float32bits(3))
	binary.LittleEndian.PutUint32(payload[len(payload)-4:], math.Float32bits(-2))
	header := fmt.Sprintf(`{"output.weight":{"dtype":"F32","shape":[%d,%d],"data_offsets":[0,%d]}}`, rows, cols, len(payload))
	putWeightFile(t, dir, "model.safetensors", header, payload)
	w := openTestWeights(t, dir)
	x := make([]float32, cols)
	x[0], x[cols-1] = 2, 3
	got, err := w.Project("output", x, rows)
	if err != nil {
		t.Fatal(err)
	}
	if got[0] != 6 || got[rows-1] != -6 {
		t.Fatalf("chunk endpoints: %v, %v", got[0], got[rows-1])
	}
}

func TestWeightsSmall4NVFP4(t *testing.T) {
	// Published Small 4 layout, with synthetic codes and scales. The packed
	// tensor spans multiple projection chunks and the last row is active.
	const rows, cols = 2048, 4096
	const prefix = "layers.0.experts.0.w1"
	const part1 = "consolidated-00001-of-00002.safetensors"
	const part2 = "consolidated-00002-of-00002.safetensors"
	dir := t.TempDir()
	names := map[string]string{prefix + ".weight_packed": part1, prefix + ".weight_global_scale": part2, prefix + ".weight_scale": part2, prefix + ".input_global_scale": part2}
	index, err := json.Marshal(map[string]any{"weight_map": names})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "consolidated.safetensors.index.json"), index, 0600); err != nil {
		t.Fatal(err)
	}
	codes := make([]byte, rows*cols/2)
	codes[0] = 0xb2            // 1, -1.5
	codes[len(codes)-1] = 0x70 // last column = 6
	putWeightFile(t, dir, part1, `{"layers.0.experts.0.w1.weight_packed":{"dtype":"U8","shape":[2048,2048],"data_offsets":[0,4194304]}}`, codes)
	scales := bytes.Repeat([]byte{0x38}, rows*cols/16+8)
	binary.LittleEndian.PutUint32(scales, math.Float32bits(8096))
	binary.LittleEndian.PutUint32(scales[4:], math.Float32bits(3))
	scales[len(scales)-1] = 0x40 // final block = 2
	putWeightFile(t, dir, part2, `{
		"layers.0.experts.0.w1.weight_scale":{"dtype":"F8_E4M3","shape":[2048,256],"data_offsets":[8,524296]},
		"layers.0.experts.0.w1.weight_global_scale":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},
		"layers.0.experts.0.w1.input_global_scale":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}`, scales)
	w := openTestWeights(t, dir)
	x := make([]float32, cols)
	x[0], x[1], x[cols-1] = 8096, 8096, 8096
	got, err := w.Project(prefix, x, rows)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(got[0]+0.5)) > 1e-6 || got[rows/2] != 0 || math.Abs(float64(got[rows-1]-12)) > 1e-5 {
		t.Fatalf("NVFP4 values = %v, %v, %v", got[0], got[rows/2], got[rows-1])
	}
	if _, err := w.Project(prefix, x[:cols-2], rows); err == nil {
		t.Fatal("accepted incorrect packed width")
	}
}

func TestWeightsRejectMalformedNVFP4(t *testing.T) {
	const header = `{
		"x.weight_packed":{"dtype":"U8","shape":[1,2],"data_offsets":[0,2]},
		"x.weight_scale":{"dtype":"F8_E4M3","shape":[1,1],"data_offsets":[2,3]},
		"x.weight_global_scale":{"dtype":"F32","shape":[],"data_offsets":[3,7]}}`
	for _, tc := range []struct {
		name, header string
		scale        byte
		gain         float32
	}{
		{"packed type", strings.Replace(header, "U8", "F8_E4M3", 1), 0x38, 1},
		{"scale type", strings.Replace(header, "F8_E4M3", "U8", 1), 0x38, 1},
		{"scale rank", strings.Replace(header, "[1,1]", "[1]", 1), 0x38, 1},
		{"global shape", strings.Replace(header, "[]", "[1,1]", 1), 0x38, 1},
		{"reserved scale", header, 0x7f, 1},
		{"zero gain", header, 0x38, 0},
		{"negative gain", header, 0x38, -1},
		{"infinite gain", header, 0x38, float32(math.Inf(1))},
		{"NaN gain", header, 0x38, float32(math.NaN())},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			payload := []byte{0x12, 0x34, tc.scale, 0, 0, 0, 0}
			binary.LittleEndian.PutUint32(payload[3:], math.Float32bits(tc.gain))
			putWeightFile(t, dir, "consolidated.safetensors", tc.header, payload)
			w := openTestWeights(t, dir)
			if _, err := w.Project("x", []float32{1, 2, 3, 4}, 1); err == nil {
				t.Fatal("accepted invalid NVFP4")
			}
			if _, err := w.loadPacked("x", 1, 4, make([]byte, len(payload))); err == nil {
				t.Fatal("cached invalid NVFP4")
			}
		})
	}
}

func TestPackedBytes(t *testing.T) {
	for _, tc := range []struct{ rows, cols, want int }{
		{1, 1, 6}, {3, 17, 37}, {2048, 4096, 4718596}, {4096, 2048, 4718596},
	} {
		got, err := packedBytes(tc.rows, tc.cols)
		if err != nil || got != tc.want {
			t.Fatalf("%dx%d bytes = %d, %v, want %d", tc.rows, tc.cols, got, err, tc.want)
		}
	}
	for _, shape := range [][2]int{{0, 1}, {1, -1}, {math.MaxInt, 1}, {1, math.MaxInt}, {math.MaxInt, 2}} {
		if _, err := packedBytes(shape[0], shape[1]); err == nil {
			t.Fatalf("accepted shape %v", shape)
		}
	}
}

func TestWeightsPackedCache(t *testing.T) {
	const rows, cols, size = 3, 17, 37
	const header = `{
		"x.weight_packed":{"dtype":"U8","shape":[3,9],"data_offsets":[0,27]},
		"x.weight_scale":{"dtype":"F8_E4M3","shape":[3,2],"data_offsets":[27,33]},
		"x.weight_global_scale":{"dtype":"F32","shape":[1],"data_offsets":[33,37]}}`
	data := make([]byte, size)
	for i := range 27 {
		data[i] = byte(i*43 + 3)
	}
	copy(data[27:], []byte{0x38, 0x40, 0, 0x39, 1, 0x7e})
	binary.LittleEndian.PutUint32(data[33:], math.Float32bits(8096))
	dir := t.TempDir()
	putWeightFile(t, dir, "consolidated.safetensors", header, data)
	w := openTestWeights(t, dir)
	buf := bytes.Repeat([]byte{0xcc}, size+1)
	if _, err := w.loadPacked("x", rows, cols, buf[:size-1]); err == nil {
		t.Fatal("accepted short cache slot")
	}
	m, err := w.loadPacked("x", rows, cols, buf)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(buf[:size], data) || buf[size] != 0xcc || &m.codes[0] != &buf[0] || &m.scales[0] != &buf[27] {
		t.Fatal("matrix must borrow exactly the supplied slot")
	}
	x := make([]float32, cols)
	for i := range x {
		x[i] = float32(i-7) / 11
	}
	want, err := w.Project("x", x, rows)
	if err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := m.project(x[:cols-1]); err == nil {
		t.Fatal("accepted wrong activation width")
	}
	for range 2 {
		got, err := m.project(x)
		if err != nil {
			t.Fatal(err)
		}
		for i := range want {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("cached row %d = %v, streamed %v", i, got[i], want[i])
			}
		}
	}
}

func TestWeightsRejectMalformedShard(t *testing.T) {
	const tensor = `{"dtype":"F32","shape":[1],"data_offsets":[0,4]}`
	const valid = `{"x":` + tensor + `}`
	for name, header := range map[string]string{
		"duplicate":     `{"x":` + tensor + `,"x":` + tensor + `}`,
		"overlap":       `{"x":` + tensor + `,"y":` + tensor + `}`,
		"trailing":      valid + `{}`,
		"negative":      strings.Replace(valid, "[0,4]", "[-1,3]", 1),
		"past EOF":      strings.Replace(valid, "[0,4]", "[1,5]", 1),
		"wrong bytes":   strings.Replace(valid, "[1]", "[2]", 1),
		"overflow":      strings.Replace(valid, "[1]", fmt.Sprintf("[%d,2]", math.MaxInt), 1),
		"zero":          strings.Replace(valid, "[1]", "[0]", 1),
		"missing shape": strings.Replace(valid, `"shape":[1],`, "", 1),
		"unknown type":  strings.Replace(valid, "F32", "X32", 1),
	} {
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			putWeightFile(t, dir, "consolidated.safetensors", header, make([]byte, 4))
			if w, err := OpenWeights(dir); err == nil {
				w.Close()
				t.Fatal("accepted malformed shard")
			}
		})
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "consolidated.safetensors"), bytes.Repeat([]byte{0xff}, 8), 0600); err != nil {
		t.Fatal(err)
	}
	if w, err := OpenWeights(dir); err == nil {
		w.Close()
		t.Fatal("accepted unbounded header")
	}
}

func TestWeightsRejectUnsafeIndex(t *testing.T) {
	const shard = `{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`
	parent := t.TempDir()
	putWeightFile(t, parent, "outside.safetensors", shard, make([]byte, 4))
	for name, entries := range map[string]string{
		"outside":   `"x":"../outside.safetensors"`,
		"absolute":  fmt.Sprintf(`"x":%q`, filepath.Join(parent, "outside.safetensors")),
		"windows":   `"x":"..\\outside.safetensors"`,
		"symlink":   `"x":"link.safetensors"`,
		"mismatch":  `"y":"inside.safetensors"`,
		"missing":   `"x":"inside.safetensors","y":"inside.safetensors"`,
		"duplicate": `"x":"inside.safetensors","x":"inside.safetensors"`,
		"empty":     "",
	} {
		t.Run(name, func(t *testing.T) {
			dir, err := os.MkdirTemp(parent, "child")
			if err != nil {
				t.Fatal(err)
			}
			putWeightFile(t, dir, "inside.safetensors", shard, make([]byte, 4))
			if name == "symlink" {
				if err := os.Symlink(filepath.Join(parent, "outside.safetensors"), filepath.Join(dir, "link.safetensors")); err != nil {
					t.Skip(err)
				}
			}
			if err := os.WriteFile(filepath.Join(dir, "consolidated.safetensors.index.json"), []byte(`{"weight_map":{`+entries+`}}`), 0600); err != nil {
				t.Fatal(err)
			}
			if w, err := OpenWeights(dir); err == nil {
				w.Close()
				t.Fatal("accepted malformed index")
			}
		})
	}
}
