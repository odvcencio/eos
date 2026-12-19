package museglimmer

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"sort"
	"testing"
)

func sortedTensorKeys(m map[string]struct {
	dtype string
	shape []int
	data  []byte
}) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

func makeSafeTensorFile(t *testing.T, path string, tensors map[string]struct {
	dtype string
	shape []int
	data  []byte
}) {
	t.Helper()
	header := map[string]any{}
	offset := 0
	for _, name := range sortedTensorKeys(tensors) {
		x := tensors[name]
		header[name] = map[string]any{"dtype": x.dtype, "shape": x.shape, "data_offsets": []int{offset, offset + len(x.data)}}
		offset += len(x.data)
	}
	h, e := json.Marshal(header)
	if e != nil {
		t.Fatal(e)
	}
	pad := (8 - len(h)%8) % 8
	h = append(h, make([]byte, pad)...)
	for i := len(h) - pad; i < len(h); i++ {
		h[i] = ' '
	}
	f, e := os.Create(path)
	if e != nil {
		t.Fatal(e)
	}
	defer f.Close()
	var l [8]byte
	binary.LittleEndian.PutUint64(l[:], uint64(len(h)))
	f.Write(l[:])
	f.Write(h)
	for _, name := range sortedTensorKeys(tensors) {
		f.Write(tensors[name].data)
	}
}
func TestSafetensorsStreaming(t *testing.T) {
	dir := t.TempDir()
	f32 := make([]byte, 4)
	binary.LittleEndian.PutUint32(f32, math.Float32bits(1.5))
	bf := make([]byte, 2)
	binary.LittleEndian.PutUint16(bf, 0x3f80)
	codes := make([]byte, 16)
	scales := make([]byte, 2)
	sc2 := make([]byte, 4)
	binary.LittleEndian.PutUint32(sc2, math.Float32bits(2))
	makeSafeTensorFile(t, filepath.Join(dir, "model.safetensors"), map[string]struct {
		dtype string
		shape []int
		data  []byte
	}{"a": {"F32", []int{1}, f32}, "b": {"BF16", []int{1}, bf}, "x.weight": {"U8", []int{2, 16}, codes}, "x.weight_scale": {"U8", []int{2}, scales}, "x.weight_scale_2": {"F32", []int{}, sc2}})
	s, e := OpenSafetensorsDir(dir)
	if e != nil {
		t.Fatal(e)
	}
	defer s.Close()
	v, _, e := s.ReadFloat32("a")
	if e != nil || v[0] != 1.5 {
		t.Fatalf("F32: %v %v", v, e)
	}
	v, _, e = s.ReadFloat32("b")
	if e != nil || v[0] != 1 {
		t.Fatalf("BF16: %v %v", v, e)
	}
	c, sc, factor, r, col, e := s.ReadNVFP4("x")
	if e != nil || len(c) != 16 || len(sc) != 2 || factor != 2 || r != 2 || col != 16 {
		t.Fatalf("NVFP4: %v %v %v %d %d %v", c, sc, factor, r, col, e)
	}
}
func TestPlanVRAMSplit(t *testing.T) {
	cfg := DefaultGlimmer15Config()
	for _, avail := range []float64{13, 15.5, 24} {
		p := PlanVRAMSplit(cfg, avail, 4096, 16)
		if p.GPUUsedGiB > avail {
			t.Fatalf("GPU use %.2f > %.2f", p.GPUUsedGiB, avail)
		}
		if p.GPULayers+p.CPULayers != 52 {
			t.Fatalf("layer count: %+v", p)
		}
	}
}
