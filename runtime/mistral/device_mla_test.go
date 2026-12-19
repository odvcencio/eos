package mistral

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

// Only one live allocation is permitted with a zero dense budget.
type mlaScratchDevice struct {
	Device
	payload []byte
}

func (s *mlaScratchDevice) Upload(data []byte) (uint64, error) {
	if s.payload != nil {
		panic("overlapping MLA scratch allocations")
	}
	s.payload = bytes.Clone(data)
	return 1, nil
}

func (s *mlaScratchDevice) Free(id uint64) error {
	s.payload = nil
	return nil
}

func (s *mlaScratchDevice) MatVec(id uint64, format, rows, cols, groups int, gain float32, x []float32) ([]float32, error) {
	return make([]float32, rows*groups), nil
}

func TestMLAColdPairSingleRead(t *testing.T) {
	dir := t.TempDir()
	const header = `{"kv.weight":{"dtype":"BF16","shape":[6,3],"data_offsets":[0,36]}}`
	pack := func(words ...uint16) []byte {
		var out []byte
		for _, v := range words {
			out = binary.LittleEndian.AppendUint16(out, v)
		}
		return out
	}
	putWeightFile(t, dir, "consolidated.safetensors", header,
		pack(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17))
	dev := &mlaScratchDevice{}
	d := &Decoder{w: openTestWeights(t, dir), gpu: &accelerator{Device: dev, weights: make(map[weightKey]*gpuWeight)}}
	a := &MLA{heads: 2, nope: 2, value: 1, rank: 3}
	if _, err := d.mlaProjection("kv", a, true, make([]float32, 4)); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(dev.payload, pack(0, 3, 1, 4, 2, 5, 9, 12, 10, 13, 11, 14)) {
		t.Fatalf("transposed keys %x", dev.payload)
	}
	// Both parts must already have been read, even when neither stays on the GPU.
	if err := os.Truncate(filepath.Join(dir, "consolidated.safetensors"), 0); err != nil {
		t.Fatal(err)
	}
	if _, err := d.mlaProjection("kv", a, false, make([]float32, 6)); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(dev.payload, pack(6, 7, 8, 15, 16, 17)) {
		t.Fatalf("values %x", dev.payload)
	}
	if st := d.DeviceStats(); st.DenseBytes != 0 || st.ScratchBytes != 12 || st.Uploaded != 36 {
		t.Fatalf("MLA storage %+v", st)
	}
	if _, err := d.mlaProjection("kv", a, true, make([]float32, 4)); err == nil {
		t.Fatal("accepted truncated key/value matrix")
	}
	if _, err := d.mlaProjection("kv", a, false, make([]float32, 6)); err == nil {
		t.Fatal("reused stale values after read failure")
	}
}
