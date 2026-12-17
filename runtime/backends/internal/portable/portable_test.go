package portable

import (
	"encoding/binary"
	"math"
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

type testBuffer struct{ closed bool }

func (b *testBuffer) Close() { b.closed = true }

type testDevice struct {
	buffers    []*testBuffer
	executions int
	uploaded   int
	closed     bool
}

func (d *testDevice) Upload(data []byte) (Buffer, error) {
	d.uploaded += len(data)
	b := &testBuffer{}
	d.buffers = append(d.buffers, b)
	return b, nil
}
func (d *testDevice) Allocate(size int) (Buffer, error) {
	b := &testBuffer{}
	d.buffers = append(d.buffers, b)
	return b, nil
}
func (d *testDevice) Execute(_ []Group, dispatches []Dispatch, _ uint32, output []float32) error {
	d.executions++
	if len(dispatches) == 0 {
		return errEmptyDispatch
	}
	for i := range output {
		output[i] = float32(i + 1)
	}
	return nil
}
func (d *testDevice) Close() { d.closed = true }

var errEmptyDispatch = errTest("empty dispatch")

type errTest string

func (e errTest) Error() string { return string(e) }

func TestArenaEncoding(t *testing.T) {
	a := newArena()
	off := a.floats([]float32{1.5, -2})
	if off != 1 {
		t.Fatalf("offset=%d", off)
	}
	if got := math.Float32frombits(binary.LittleEndian.Uint32(a[4:8])); got != 1.5 {
		t.Fatalf("first value=%v", got)
	}
	w := backend.FastDecoderLinearWeight{Rows: 1, Cols: 2, F32: []float32{3, 4}}
	m, err := a.matrix(w, 1, 2, nil)
	if err != nil {
		t.Fatal(err)
	}
	if m.weights == 0 || m.format != formatF32 {
		t.Fatalf("matrix=%+v", m)
	}
}

func TestNewRejectsInvalidGeometryAndClosesDevice(t *testing.T) {
	d := &testDevice{}
	_, err := New(d, backend.FastDecoderConfig{}, backend.FastDecoderLinearWeight{}, nil, nil, backend.FastDecoderLinearWeight{})
	if err == nil {
		t.Fatal("expected invalid geometry error")
	}
	if !d.closed {
		t.Fatal("device ownership was not released")
	}
}

func TestNewCacheForwardStatsAndClose(t *testing.T) {
	cfg := backend.FastDecoderConfig{HiddenSize: 2, IntermediateSize: 2, VocabSize: 3, HeadDim: 2, NumKeyValueHeads: 1, NumAttentionHeads: 1, NumHiddenLayers: 1, MaxPositionEmbeddings: 8, RopeTheta: 10000, RMSNormEps: 1e-5, TieWordEmbeddings: true}
	linear := func(rows, cols int) backend.FastDecoderLinearWeight {
		return backend.FastDecoderLinearWeight{Rows: rows, Cols: cols, F32: make([]float32, rows*cols)}
	}
	layer := backend.FastDecoderLayerWeights{InputLayernorm: []float32{1, 1}, PostAttentionLayernorm: []float32{1, 1}, QProj: linear(2, 2), KProj: linear(2, 2), VProj: linear(2, 2), OProj: linear(2, 2), GateProj: linear(2, 2), UpProj: linear(2, 2), DownProj: linear(2, 2)}
	dvc := &testDevice{}
	dec, err := New(dvc, cfg, linear(3, 2), []backend.FastDecoderLayerWeights{layer}, []float32{1, 1}, backend.FastDecoderLinearWeight{})
	if err != nil {
		t.Fatal(err)
	}
	c, err := dec.NewCache(4)
	if err != nil {
		t.Fatal(err)
	}
	if c.StorageBytes() == 0 {
		t.Fatal("expected KV storage")
	}
	if _, err = dec.Forward([]int32{1}, c, true); err != nil {
		t.Fatal(err)
	}
	if _, err = dec.Forward([]int32{0, 2}, c, false); err != nil {
		t.Fatal(err)
	}
	s := dec.Stats()
	if s.Submissions != 2 || s.Dispatches == 0 || s.DownloadBytes != 20 {
		t.Fatalf("stats=%+v", s)
	}
	c.Reset()
	c.Close()
	if c.StorageBytes() != 0 {
		t.Fatal("closed cache retained KV bytes")
	}
	dec.Close()
	if !dvc.closed {
		t.Fatal("device not closed")
	}
}

func TestMatrixRejectsBadArenaPayload(t *testing.T) {
	a := newArena()
	_, err := a.matrix(backend.FastDecoderLinearWeight{Rows: 1, Cols: 2, F32: []float32{1}}, 1, 2, nil)
	if err == nil {
		t.Fatal("expected malformed payload error")
	}
}
