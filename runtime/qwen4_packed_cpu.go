package eosruntime

import (
	"encoding/binary"
	"fmt"
	"math"
	"sync"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

// The four-bit IP quantizer has the same three-bit MSE stage as the expert
// format. A zero residual norm lets the CPU reuse its prepared dot tables.
var qwen4TQ3Dot = turboquant.NewIPHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 4, 3, 42)

type qwen4HostTQ3 struct {
	cfg        Qwen4TextConfig
	read       Qwen4PackedExpertReader
	compact    bool
	logNorms   [256]float32
	workspaces sync.Pool
}

type qwen4HostTQ3Workspace struct {
	input   []turboquant.PreparedQuery
	experts []qwen4HostTQ3Expert
}

type qwen4HostTQ3Expert struct {
	gateUp, output []float32
	activated      []turboquant.PreparedQuery
	err            error
}

// NewQwen4HostTQ3 evaluates selected prepared expert pages on the CPU.
// Norm storage of one byte matches the quantization used for compact CUDA banks.
func NewQwen4HostTQ3(cfg Qwen4TextConfig, read Qwen4PackedExpertReader, normBytes int) (backend.ResidentExpertExecutor, error) {
	const group = backend.RoutedTQ3GroupSize
	if read == nil || cfg.NumLayers < 1 || cfg.ExpertsPerToken < 1 || cfg.ExpertsPerToken > cfg.NumExperts ||
		cfg.HiddenSize < group || cfg.ExpertWidth < group || cfg.HiddenSize%group != 0 || cfg.ExpertWidth%group != 0 {
		return nil, fmt.Errorf("invalid CPU TQ3 expert bank geometry")
	}
	if normBytes != 0 && normBytes != 1 && normBytes != 4 {
		return nil, fmt.Errorf("TQ3 norms must be auto, one byte, or four bytes")
	}
	h := &qwen4HostTQ3{cfg: cfg, read: read, compact: normBytes == 1}
	for i := 1; i < len(h.logNorms); i++ {
		h.logNorms[i] = float32(math.Exp2(float64(i-129) / 8))
	}
	h.workspaces.New = func() any {
		w := &qwen4HostTQ3Workspace{input: allocQwen4TQ3Queries(cfg.HiddenSize / group),
			experts: make([]qwen4HostTQ3Expert, cfg.ExpertsPerToken)}
		for i := range w.experts {
			w.experts[i] = qwen4HostTQ3Expert{
				gateUp: make([]float32, 2*cfg.ExpertWidth), output: make([]float32, cfg.HiddenSize),
				activated: allocQwen4TQ3Queries(cfg.ExpertWidth / group),
			}
		}
		return w
	}
	return h, nil
}

func allocQwen4TQ3Queries(groups int) []turboquant.PreparedQuery {
	queries := make([]turboquant.PreparedQuery, groups)
	for i := range queries {
		queries[i] = qwen4TQ3Dot.AllocPreparedQuery()
	}
	return queries
}

func prepareQwen4TQ3Queries(queries []turboquant.PreparedQuery, input []float32) {
	const group = backend.RoutedTQ3GroupSize
	for i := range queries {
		qwen4TQ3Dot.PrepareQueryToTrusted(&queries[i], input[i*group:(i+1)*group])
	}
}

func (h *qwen4HostTQ3) ForwardResident(layer int, dst, input []float32, routes []backend.ExpertRoute) error {
	cfg := h.cfg
	if layer < 0 || layer >= cfg.NumLayers || len(dst) != cfg.HiddenSize || len(input) != cfg.HiddenSize ||
		len(routes) < 1 || len(routes) > cfg.ExpertsPerToken {
		return fmt.Errorf("invalid CPU TQ3 forward geometry")
	}
	for _, route := range routes {
		if route.Expert < 0 || route.Expert >= cfg.NumExperts {
			return fmt.Errorf("invalid CPU TQ3 expert %d", route.Expert)
		}
	}
	workspace := h.workspaces.Get().(*qwen4HostTQ3Workspace)
	defer h.workspaces.Put(workspace)
	prepareQwen4TQ3Queries(workspace.input, input)
	var workers sync.WaitGroup
	for i, route := range routes {
		expert := &workspace.experts[i]
		workers.Go(func() { expert.err = h.forwardExpert(expert, layer, route.Expert, workspace.input) })
	}
	workers.Wait()
	for i := range routes {
		if err := workspace.experts[i].err; err != nil {
			return fmt.Errorf("layer %d expert %d: %w", layer, routes[i].Expert, err)
		}
	}
	clear(dst)
	for i, route := range routes {
		for j, value := range workspace.experts[i].output {
			dst[j] += value * route.Weight
		}
	}
	return nil
}

func (h *qwen4HostTQ3) forwardExpert(w *qwen4HostTQ3Expert, layer, id int, input []turboquant.PreparedQuery) error {
	page, err := h.read(layer, id)
	if err != nil {
		return err
	}
	hidden, width := h.cfg.HiddenSize, h.cfg.ExpertWidth
	if len(page.GateUp) != backend.ExpertTQ3.MatrixBytes(2*width, hidden) ||
		len(page.Down) != backend.ExpertTQ3.MatrixBytes(hidden, width) {
		return fmt.Errorf("invalid CPU TQ3 expert page size")
	}
	h.matVec(w.gateUp, page.GateUp, input)
	gate := w.gateUp[:width]
	for j, value := range gate {
		gate[j] = value * qwen4Sigmoid(value) * w.gateUp[width+j]
	}
	prepareQwen4TQ3Queries(w.activated, gate)
	h.matVec(w.output, page.Down, w.activated)
	return nil
}

func (h *qwen4HostTQ3) matVec(dst []float32, matrix []byte, input []turboquant.PreparedQuery) {
	const groupBytes = backend.RoutedTQ3GroupSize * 3 / 8
	rowBytes := len(input) * groupBytes
	packed, norms := matrix[:len(dst)*rowBytes], matrix[len(dst)*rowBytes:]
	for row := range dst {
		codes := packed[row*rowBytes : (row+1)*rowBytes]
		var sum float32
		for group, query := range input {
			norm := math.Float32frombits(binary.LittleEndian.Uint32(norms[(row*len(input)+group)*4:]))
			if norm == 0 {
				continue
			}
			if h.compact {
				index := int(math.Round(math.Log2(float64(norm))*8)) + 129
				if index < 1 || index >= len(h.logNorms) {
					norm = float32(math.NaN())
				} else {
					norm = h.logNorms[index]
				}
			}
			value := turboquant.IPQuantized{MSE: codes[group*groupBytes : (group+1)*groupBytes], Norm: norm}
			sum += qwen4TQ3Dot.InnerProductPreparedTrusted(value, query)
		}
		dst[row] = sum
	}
}
