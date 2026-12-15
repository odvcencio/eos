package eosruntime

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

func TestRecurrentMoEMoENormalizedTopKPrefersLowerIDsOnTies(t *testing.T) {
	m := &RecurrentMoEMoE{topK: 3, normalize: true}
	logits := []float32{-3, 7, 4, 7, 8, 7, -1, 4}
	routes, err := m.selectRoutes(logits)
	if err != nil {
		t.Fatal(err)
	}
	for rank, id := range []int{4, 1, 3} {
		want := float32(math.Exp(float64(logits[id]-8)) / (1 + math.Exp(-1) + math.Exp(-1)))
		if routes[rank] != (RecurrentMoERoute{Expert: id, Weight: want}) {
			t.Fatalf("route %d = %+v, want expert %d with weight %g", rank, routes[rank], id, want)
		}
	}
	logits[len(logits)-1] = float32(math.Inf(-1))
	if _, err := m.selectRoutes(logits); err == nil {
		t.Fatal("ignored a non-finite score outside the selected experts")
	}
}

func TestRecurrentMoEMoEReadsAndCachesOnlySelectedExperts(t *testing.T) {
	tensor := func(shape []int64, values ...float32) SafeTensorData {
		raw := make([]byte, 4*len(values))
		for i, value := range values {
			binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(value))
		}
		return SafeTensorData{DType: "F32", Shape: shape, ByteLength: int64(len(raw)), Bytes: raw}
	}
	var slicesRead []int64
	read := func(name string, index *int64) (SafeTensorData, error) {
		name = strings.TrimPrefix(name, "model.language_model.layers.0.mlp.")
		switch name {
		case "gate.weight":
			return tensor([]int64{3, 1}, 2, -2, 0), nil
		case "shared_expert_gate.weight", "shared_expert.gate_proj.weight", "shared_expert.up_proj.weight", "shared_expert.down_proj.weight":
			return tensor([]int64{1, 1}, 0), nil
		case "experts.gate_up_proj", "experts.down_proj":
			if index == nil {
				return SafeTensorData{}, fmt.Errorf("attempted to load the full expert bank %s", name)
			}
			slicesRead = append(slicesRead, *index)
			if name == "experts.gate_up_proj" {
				return tensor([]int64{2, 1}, 1, 2), nil
			}
			return tensor([]int64{1, 1}, 3), nil
		default:
			return SafeTensorData{}, fmt.Errorf("unexpected tensor %s", name)
		}
	}
	cfg := RecurrentMoETextConfig{
		NumLayers: 1, NumExperts: 3, ExpertsPerToken: 1, HiddenSize: 1,
		ExpertWidth: 1, SharedExpertWidth: 1, Activation: "silu",
	}
	m, err := NewRecurrentMoEMoE(cfg, 0, read, RecurrentMoEMoEOptions{ExpertFormat: WeightFormatF32, CacheBytes: 3 * 4})
	if err != nil {
		t.Fatal(err)
	}
	var dst [1]float32
	for _, input := range []float32{1, 1, -1, 1} {
		routes, err := m.Forward(dst[:], []float32{input})
		if err != nil {
			t.Fatal(err)
		}
		expert := 0
		if input < 0 {
			expert = 1
		}
		if len(routes) != 1 || routes[0] != (RecurrentMoERoute{Expert: expert, Weight: 1}) {
			t.Fatalf("unexpected routes for input %g: %+v", input, routes)
		}
		want := float32(6 / (1 + math.Exp(-float64(input))))
		if math.Abs(float64(dst[0]-want)) > 1e-6 {
			t.Fatalf("output for input %g = %g, want %g", input, dst[0], want)
		}
	}
	if want := []int64{0, 0, 1, 1, 0, 0}; !slices.Equal(slicesRead, want) {
		t.Fatalf("slices read = %v, want %v", slicesRead, want)
	}
}

type recurrentMoETestExecutor func(dst, input, weights []float32, pages []backend.Q4ExpertPage) error

func (f recurrentMoETestExecutor) Forward(dst, input, weights []float32, pages []backend.Q4ExpertPage) error {
	return f(dst, input, weights, pages)
}

func TestRecurrentMoEMoEDispatchesLayerAndExpert(t *testing.T) {
	const hidden = 64
	cfg := RecurrentMoETextConfig{NumLayers: 4, NumExperts: 3, ExpertsPerToken: 2, HiddenSize: hidden,
		ExpertWidth: hidden, SharedExpertWidth: 1, Activation: "silu"}
	read := func(name string, _ *int64) (SafeTensorData, error) {
		rows, cols := 1, hidden
		switch {
		case strings.HasSuffix(name, ".mlp.gate.weight"):
			rows = cfg.NumExperts
		case strings.HasSuffix(name, ".down_proj.weight"):
			rows, cols = hidden, 1
		}
		raw := make([]byte, rows*cols*4)
		if rows == cfg.NumExperts {
			binary.LittleEndian.PutUint32(raw[2*hidden*4:], math.Float32bits(1))
		}
		return SafeTensorData{DType: "F32", Shape: []int64{int64(rows), int64(cols)}, Bytes: raw}, nil
	}
	packed := func(layer, expert int) (backend.Q4ExpertPage, error) {
		return backend.Q4ExpertPage{GateUp: []byte{byte(layer)}, Down: []byte{byte(expert)}}, nil
	}
	x := make([]float32, hidden)
	x[0] = 1
	for _, layer := range []int{0, 3} {
		called := false
		check := recurrentMoETestExecutor(func(_, _, weights []float32, pages []backend.Q4ExpertPage) error {
			called = true
			if len(pages) != 2 || len(weights) != 2 || weights[0] >= weights[1] {
				t.Fatalf("unexpected dispatch: %d pages, weights %v", len(pages), weights)
			}
			for i, expert := range []int{0, 2} {
				p := pages[i]
				if p.Layer != layer || p.Expert != expert || !slices.Equal(p.GateUp, []byte{byte(layer)}) || !slices.Equal(p.Down, []byte{byte(expert)}) {
					t.Fatalf("page for (%d, %d) = %+v", layer, expert, p)
				}
			}
			return nil
		})
		m, err := NewRecurrentMoEMoE(cfg, layer, read, RecurrentMoEMoEOptions{ExpertFormat: WeightFormatQ4, Packed: packed, Accelerator: check})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := m.Forward(make([]float32, hidden), x); err != nil || !called {
			t.Fatalf("layer %d dispatched = %t, error = %v", layer, called, err)
		}
	}
}
