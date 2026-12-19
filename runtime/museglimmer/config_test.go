package museglimmer

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestConfigAndBudget(t *testing.T) {
	c := DefaultGlimmer15Config()
	b, e := json.Marshal(c)
	if e != nil {
		t.Fatal(e)
	}
	var d Config
	if e = json.Unmarshal(b, &d); e != nil {
		t.Fatal(e)
	}
	if d.TextConfig.HiddenSize != 6656 || len(d.TextConfig.LayerTypes) != 52 {
		t.Fatalf("bad roundtrip")
	}
	budget := EstimateMemoryBudget(c, 4096, 16, false, true)
	if !budget.Fits16GB {
		t.Fatalf("expected fit: %+v", budget)
	}
}
func TestInspectCheckpointDir(t *testing.T) {
	dir := t.TempDir()
	c, _ := json.Marshal(DefaultGlimmer15Config())
	if e := os.WriteFile(filepath.Join(dir, "config.json"), c, 0600); e != nil {
		t.Fatal(e)
	}
	idx := `{"metadata":{"total_size":123},"weight_map":{"model.layers.0.weight":"a.safetensors","vision.encoder.weight":"b.safetensors"}}`
	if e := os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), []byte(idx), 0600); e != nil {
		t.Fatal(e)
	}
	s, e := InspectCheckpointDir(dir)
	if e != nil {
		t.Fatal(e)
	}
	if s.ShardCount != 2 || s.TotalBytes != 123 || s.VisionTensors != 1 {
		t.Fatalf("%+v", s)
	}
}
func TestDequant(t *testing.T) {
	codes := make([]byte, 8)
	codes[0] = 0x21
	v, e := DequantNVFP4(codes, []byte{0x38}, 1, 1, 16)
	if e != nil {
		t.Fatal(e)
	}
	if v[0] != .5 || v[1] != 1 || v[2] != 0 {
		t.Fatalf("%v", v[:3])
	}
	f, e := DequantFP8E4M3([]byte{0x38, 0x7f, 0xb8}, 1, 3)
	if e != nil {
		t.Fatal(e)
	}
	if f[0] != 1 || f[1] != 0 || f[2] != -1 {
		t.Fatalf("%v", f)
	}
}
