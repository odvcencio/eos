package eosruntime

import (
	"container/list"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"m31labs.dev/eos/runtime/backend"
)

// Qwen4TextConfig contains the geometry used by the native Qwen4 text operators.
type Qwen4TextConfig struct {
	ModelType         string   `json:"model_type"`
	HiddenSize        int      `json:"hidden_size"`
	NumLayers         int      `json:"num_hidden_layers"`
	NumExperts        int      `json:"num_experts"`
	ExpertsPerToken   int      `json:"num_experts_per_tok"`
	ExpertWidth       int      `json:"moe_intermediate_size"`
	SharedExpertWidth int      `json:"shared_expert_intermediate_size"`
	Activation        string   `json:"hidden_act"`
	NormalizeTopK     *bool    `json:"norm_topk_prob"`
	RMSNormEpsilon    float32  `json:"rms_norm_eps"`
	ResidualStreams   int      `json:"hc_count"`
	ResidualRank      int      `json:"hc_lowrank"`
	LayerTypes        []string `json:"layer_types"`
	PLELayers         []int    `json:"ple_layer_ids"`
	LinearKeyHeads    int      `json:"linear_num_key_heads"`
	LinearValueHeads  int      `json:"linear_num_value_heads"`
	LinearKeyWidth    int      `json:"linear_key_head_dim"`
	LinearValueWidth  int      `json:"linear_value_head_dim"`
	LinearConvWidth   int      `json:"linear_conv_kernel_dim"`
	LinearOutputGate  string   `json:"output_gate_type"`
	VocabSize         int      `json:"vocab_size"`
	EndToken          int      `json:"eos_token_id"`
	MaxPositions      int      `json:"max_position_embeddings"`
	AttentionHeads    int      `json:"num_attention_heads"`
	KVHeads           int      `json:"num_key_value_heads"`
	HeadWidth         int      `json:"head_dim"`
	AttentionBias     bool     `json:"attention_bias"`
	IndexerHeads      int      `json:"indexer_n_heads"`
	IndexerKVHeads    int      `json:"indexer_kv_heads"`
	IndexerWidth      int      `json:"indexer_head_dim"`
	IndexerBudget     int      `json:"indexer_budget"`
	IndexerBlock      int      `json:"indexer_compress_ratio"`
	NGramSize         int      `json:"ngram_size"`
	NGramHeads        int      `json:"heads_per_ngram"`
	NGramShards       int      `json:"split_ngram_parts"`
	NGramDivisor      int      `json:"make_ngram_vocab_size_divisible_by"`
	PLEWidth          int      `json:"ple_embed_dim"`
	PLEConvWidth      int      `json:"ple_conv_kernel_size"`
	TieEmbeddings     bool     `json:"tie_word_embeddings"`
	Rope              struct {
		Fraction float64 `json:"partial_rotary_factor"`
		Theta    float64 `json:"rope_theta"`
		Type     string  `json:"rope_type"`
	} `json:"rope_parameters"`
}

func ReadQwen4TextConfig(path string) (Qwen4TextConfig, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Qwen4TextConfig{}, err
	}
	var outer struct {
		Text *Qwen4TextConfig `json:"text_config"`
	}
	if err := json.Unmarshal(data, &outer); err != nil {
		return Qwen4TextConfig{}, fmt.Errorf("read Qwen4 text config: %w", err)
	}
	if outer.Text == nil {
		outer.Text = &Qwen4TextConfig{}
		if err := json.Unmarshal(data, outer.Text); err != nil {
			return Qwen4TextConfig{}, fmt.Errorf("read Qwen4 text config: %w", err)
		}
	}
	if outer.Text.ModelType != "qwen4_moe_text" && outer.Text.ModelType != "qwen4_exp_text" {
		return Qwen4TextConfig{}, fmt.Errorf("unsupported Qwen4 text model type %q", outer.Text.ModelType)
	}
	return *outer.Text, nil
}

// Qwen4TensorReader reads a tensor or one leading-axis slice when index is set.
// Slice results omit that axis. Concurrent inference requires a concurrent reader.
type Qwen4TensorReader func(name string, index *int64) (SafeTensorData, error)

// OpenQwen4TensorReader opens the safetensors directory metadata. Weight payloads
// are read on demand, including individual experts in fused rank-three tensors.
func OpenQwen4TensorReader(dir string) (Qwen4TensorReader, error) {
	collection, err := readLMSafeTensorsCollectionFromDir(dir)
	if err != nil {
		return nil, err
	}
	return func(name string, index *int64) (SafeTensorData, error) {
		return loadSafeTensorRange(collection, filepath.Dir(collection.Path), name, index)
	}, nil
}

type Qwen4MoEOptions struct {
	ExpertFormat      WeightQuantFormat
	CacheBytes        int64 // Maximum packed routed-expert payload retained by this layer.
	Packed            Qwen4PackedExpertReader
	Accelerator       backend.RoutedQ4Executor
	Resident          backend.ResidentExpertExecutor
	SharedBF16        bool   // Keep shared experts in source BF16 on the resident backend.
	SharedFormat      string // Optional resident shared expert format: "", "bf16", "q4", or "nvfp4".
	RouterPrefillBF16 bool
	routerDecodeBF16  bool
}

type Qwen4Route = backend.ExpertRoute

type qwen4Expert struct {
	gate, up, down *LinearWeight
}

func (e qwen4Expert) bytes() int64 {
	return e.gate.MemoryBytes() + e.up.MemoryBytes() + e.down.MemoryBytes()
}

type qwen4CachedExpert struct {
	id int
	qwen4Expert
}

// Qwen4MoE is the routed and shared expert block of one Qwen4 decoder layer.
// Routing stays in FP32. Routed experts are loaded individually as they are used.
type Qwen4MoE struct {
	read          Qwen4TensorReader
	prefix        string
	hidden        int
	width         int
	topK          int
	normalize     bool
	format        WeightQuantFormat
	router        *LinearWeight
	shared        qwen4Expert
	sharedGate    *LinearWeight
	deviceShared  bool
	layer         int
	packed        Qwen4PackedExpertReader
	accelerator   backend.RoutedQ4Executor
	resident      backend.ResidentExpertExecutor
	routerPrefill backend.ResidentRouterPrefillExecutor

	mu         sync.Mutex
	cacheLimit int64
	cacheBytes int64
	cached     map[int]*list.Element
	lru        list.List
}

func NewQwen4MoE(cfg Qwen4TextConfig, layer int, read Qwen4TensorReader, opts Qwen4MoEOptions) (*Qwen4MoE, error) {
	if read == nil || layer < 0 || layer >= cfg.NumLayers || cfg.HiddenSize <= 0 || cfg.ExpertWidth <= 0 || cfg.SharedExpertWidth <= 0 ||
		cfg.ExpertsPerToken <= 0 || cfg.ExpertsPerToken > cfg.NumExperts || opts.CacheBytes < 0 {
		return nil, fmt.Errorf("invalid Qwen4 MoE dimensions or cache budget")
	}
	if cfg.Activation != "silu" {
		return nil, fmt.Errorf("unsupported Qwen4 MoE activation %q", cfg.Activation)
	}
	format, err := ParseWeightQuantFormat(string(opts.ExpertFormat))
	if err != nil {
		return nil, err
	}
	if opts.Accelerator != nil && opts.Packed == nil {
		return nil, fmt.Errorf("Qwen4 GPU expert execution requires packed host weights")
	}
	if opts.Resident != nil && opts.Packed != nil {
		return nil, fmt.Errorf("Qwen4 resident expert execution cannot use a host page reader")
	}
	if opts.Packed != nil && (format != WeightFormatQ4 || cfg.HiddenSize%Qwen4Q4GroupSize != 0 || cfg.ExpertWidth%Qwen4Q4GroupSize != 0) {
		return nil, fmt.Errorf("Qwen4 expert pages require group-aligned Q4 matrices")
	}
	packed := opts.Packed
	if opts.Accelerator != nil {
		readPage := packed
		packed = func(layer, expert int) (backend.Q4ExpertPage, error) {
			page, err := readPage(layer, expert)
			page.Layer, page.Expert = layer, expert
			return page, err
		}
	}
	prefix := fmt.Sprintf("model.language_model.layers.%d.mlp.", layer)
	m := &Qwen4MoE{read: read, prefix: prefix, hidden: cfg.HiddenSize, width: cfg.ExpertWidth, topK: cfg.ExpertsPerToken,
		layer: layer, packed: packed, accelerator: opts.Accelerator, resident: opts.Resident,
		normalize: cfg.NormalizeTopK == nil || *cfg.NormalizeTopK, format: format, cacheLimit: opts.CacheBytes, cached: make(map[int]*list.Element)}
	if err := m.loadRouter(cfg.NumExperts, opts.RouterPrefillBF16, opts.routerDecodeBF16); err != nil {
		return nil, err
	}
	sharedFmt := strings.ToLower(strings.TrimSpace(opts.SharedFormat))
	if opts.SharedBF16 || sharedFmt != "" {
		switch sharedFmt {
		case "", "bf16":
			device, ok := opts.Resident.(backend.ResidentSharedExpertExecutor)
			if !ok {
				return nil, fmt.Errorf("Qwen4 BF16 shared experts require a resident shared expert backend")
			}
			if err := m.loadSharedExpertBF16(device, cfg.SharedExpertWidth); err != nil {
				return nil, err
			}
		case "q4":
			device, ok := opts.Resident.(backend.ResidentSharedExpertQ4Executor)
			if !ok {
				return nil, fmt.Errorf("Qwen4 Q4 shared experts require a CUDA/Q4 resident shared expert backend")
			}
			if err := m.loadSharedExpertQ4(device, cfg.SharedExpertWidth); err != nil {
				return nil, err
			}
		case "nvfp4":
			device, ok := opts.Resident.(backend.ResidentSharedExpertNVFP4Executor)
			if !ok {
				return nil, fmt.Errorf("Qwen4 NVFP4 shared experts require a Blackwell NVFP4 resident shared expert backend")
			}
			if err := m.loadSharedExpertNVFP4(device, cfg.SharedExpertWidth); err != nil {
				return nil, err
			}
		default:
			return nil, fmt.Errorf("unsupported Qwen4 shared expert format %q (want bf16, q4, or nvfp4)", opts.SharedFormat)
		}
		m.deviceShared = true
		return m, nil
	}
	m.sharedGate, err = qwen4Matrix(read, prefix+"shared_expert_gate.weight", nil, 1, m.hidden)
	if err != nil {
		return nil, err
	}
	shared := prefix + "shared_expert."
	m.shared.gate, err = qwen4Matrix(read, shared+"gate_proj.weight", nil, cfg.SharedExpertWidth, m.hidden)
	if err != nil {
		return nil, err
	}
	m.shared.up, err = qwen4Matrix(read, shared+"up_proj.weight", nil, cfg.SharedExpertWidth, m.hidden)
	if err != nil {
		return nil, err
	}
	m.shared.down, err = qwen4Matrix(read, shared+"down_proj.weight", nil, m.hidden, cfg.SharedExpertWidth)
	if err != nil {
		return nil, err
	}
	return m, nil
}

func (m *Qwen4MoE) loadRouter(experts int, devicePrefill, deviceDecode bool) error {
	var err error
	name := m.prefix + "gate.weight"
	if !devicePrefill && !deviceDecode {
		m.router, err = qwen4Matrix(m.read, name, nil, experts, m.hidden)
		return err
	}
	device, ok := m.resident.(backend.ResidentRouterPrefillExecutor)
	if !ok {
		return fmt.Errorf("Qwen4 BF16 router prefill requires a resident block router backend")
	}
	data, err := qwen4BF16Matrix(m.read, name, experts, m.hidden)
	if err != nil {
		return err
	}
	values, err := decodeSafeTensorFloat32Values(data)
	if err != nil {
		return err
	}
	if err := device.LoadPrefillRouterBF16(m.layer, data.Bytes); err != nil {
		return err
	}
	m.router = &LinearWeight{Rows: experts, Cols: m.hidden, Format: WeightFormatF32, F32: values}
	if devicePrefill {
		m.routerPrefill = device
	}
	return nil
}

func (m *Qwen4MoE) loadSharedExpertBF16(device backend.ResidentSharedExpertExecutor, width int) error {
	weights, err := qwen4SharedExpertBF16(m.read, m.prefix, m.hidden, width)
	if err != nil {
		return err
	}
	return device.LoadSharedExpertBF16(m.layer, weights)
}

func (m *Qwen4MoE) loadSharedExpertQ4(device backend.ResidentSharedExpertQ4Executor, width int) error {
	bf16, err := qwen4SharedExpertBF16(m.read, m.prefix, m.hidden, width)
	if err != nil {
		return err
	}
	toQ4 := func(raw []byte, rows, cols int) (backend.Q4Projection, error) {
		f32 := make([]float32, rows*cols)
		for i := range f32 {
			f32[i] = dflashBF16ToF32(raw[2*i:])
		}
		lw, err := QuantizeLinearWeight(rows, cols, f32, WeightFormatQ4, Qwen4Q4GroupSize)
		if err != nil {
			return backend.Q4Projection{}, err
		}
		return qwen4Q4Projection(lw)
	}
	gate, err := toQ4(bf16.Gate, width, m.hidden)
	if err != nil {
		return err
	}
	up, err := toQ4(bf16.Up, width, m.hidden)
	if err != nil {
		return err
	}
	down, err := toQ4(bf16.Down, m.hidden, width)
	if err != nil {
		return err
	}
	return device.LoadSharedExpertQ4(m.layer, backend.SharedExpertQ4Weights{
		Gate: gate, Up: up, Down: down, Score: bf16.Score, Width: width,
	})
}

func (m *Qwen4MoE) loadSharedExpertNVFP4(device backend.ResidentSharedExpertNVFP4Executor, width int) error {
	bf16, err := qwen4SharedExpertBF16(m.read, m.prefix, m.hidden, width)
	if err != nil {
		return err
	}
	gate, err := QuantizeBF16ToNVFP4(width, m.hidden, bf16.Gate)
	if err != nil {
		return err
	}
	up, err := QuantizeBF16ToNVFP4(width, m.hidden, bf16.Up)
	if err != nil {
		return err
	}
	down, err := QuantizeBF16ToNVFP4(m.hidden, width, bf16.Down)
	if err != nil {
		return err
	}
	return device.LoadSharedExpertNVFP4(m.layer, backend.SharedExpertNVFP4Weights{
		Gate: gate, Up: up, Down: down, Score: bf16.Score, Width: width,
	})
}

func qwen4SharedExpertBF16(read Qwen4TensorReader, prefix string, hidden, width int) (backend.SharedExpertBF16Weights, error) {
	weights := backend.SharedExpertBF16Weights{Width: width}
	for _, part := range []struct {
		name       string
		rows, cols int
		out        *[]byte
	}{
		{"shared_expert.gate_proj.weight", width, hidden, &weights.Gate},
		{"shared_expert.up_proj.weight", width, hidden, &weights.Up},
		{"shared_expert.down_proj.weight", hidden, width, &weights.Down},
		{"shared_expert_gate.weight", 1, hidden, &weights.Score},
	} {
		data, err := qwen4BF16Matrix(read, prefix+part.name, part.rows, part.cols)
		if err != nil {
			return backend.SharedExpertBF16Weights{}, err
		}
		*part.out = data.Bytes
	}
	return weights, nil
}

func qwen4BF16Matrix(read Qwen4TensorReader, name string, rows, cols int) (SafeTensorData, error) {
	data, err := readQwen4Tensor(read, name, nil, int64(rows), int64(cols))
	if err != nil {
		return SafeTensorData{}, err
	}
	if data.DType != "BF16" || len(data.Bytes) != 2*rows*cols {
		return SafeTensorData{}, fmt.Errorf("Qwen4 device tensor %q requires its source BF16 payload", name)
	}
	return data, nil
}

// Route selects experts in descending score order with expert ID as the tie break.
func (m *Qwen4MoE) Route(x []float32) ([]Qwen4Route, error) {
	if len(x) != m.hidden {
		return nil, fmt.Errorf("Qwen4 MoE input length %d, want %d", len(x), m.hidden)
	}
	logits := make([]float32, m.router.Rows)
	m.router.MatVec(logits, x, nil)
	return m.selectRoutes(logits)
}

func (m *Qwen4MoE) selectRoutes(logits []float32) ([]Qwen4Route, error) {
	selectTop := m.normalize && m.topK <= 16 && m.topK < len(logits)
	capacity := len(logits)
	if selectTop {
		capacity = m.topK
	}
	ranks := make([]int, 0, capacity)
	for i, score := range logits {
		if math.IsNaN(float64(score)) || math.IsInf(float64(score), 0) {
			return nil, fmt.Errorf("Qwen4 router produced a non-finite score for expert %d", i)
		}
		if !selectTop || len(ranks) < m.topK {
			ranks = append(ranks, i)
		} else if score <= logits[ranks[len(ranks)-1]] {
			continue
		}
		if selectTop {
			// Earlier IDs win ties, so shift only strictly smaller scores.
			pos := len(ranks) - 1
			for pos > 0 && score > logits[ranks[pos-1]] {
				ranks[pos] = ranks[pos-1]
				pos--
			}
			ranks[pos] = i
		}
	}
	if !selectTop {
		// Full normalization accumulates every score in rank order.
		slices.SortFunc(ranks, func(a, b int) int {
			if logits[a] > logits[b] {
				return -1
			}
			if logits[a] < logits[b] {
				return 1
			}
			return a - b
		})
	}
	count := len(ranks)
	if m.normalize {
		count = m.topK
	}
	var total float64
	shift := float64(logits[ranks[0]])
	for _, id := range ranks[:count] {
		total += math.Exp(float64(logits[id]) - shift)
	}
	routes := make([]Qwen4Route, m.topK)
	for i, id := range ranks[:m.topK] {
		routes[i] = Qwen4Route{Expert: id, Weight: float32(math.Exp(float64(logits[id])-shift) / total)}
	}
	return routes, nil
}

// Forward applies the shared expert and the selected routed experts to x.
// The returned routes are ordered by score, and dst may alias x.
func (m *Qwen4MoE) Forward(dst, x []float32) ([]Qwen4Route, error) {
	if len(dst) != m.hidden {
		return nil, fmt.Errorf("Qwen4 MoE output length %d, want %d", len(dst), m.hidden)
	}
	routes, err := m.Route(x)
	if err != nil {
		return nil, err
	}
	ordered := slices.Clone(routes)
	slices.SortFunc(ordered, func(a, b Qwen4Route) int { return a.Expert - b.Expert })
	if m.deviceShared {
		if err := m.resident.ForwardResident(m.layer, dst, x, ordered); err != nil {
			return nil, err
		}
		return routes, nil
	}
	gate := make([]float32, max(m.width, m.shared.gate.Rows))
	up := make([]float32, len(gate))
	partial, output := make([]float32, m.hidden), make([]float32, m.hidden)
	var routedDone chan error
	switch {
	case m.resident != nil:
		// The routed and shared experts read the same activation and write
		// separate results. Join before writing dst, which may alias x.
		routedDone = make(chan error, 1)
		go func() { routedDone <- m.resident.ForwardResident(m.layer, output, x, ordered) }()
	case m.packed != nil:
		if err := m.forwardPacked(output, x, ordered); err != nil {
			return nil, err
		}
	default:
		for _, route := range ordered {
			expert, err := m.expert(route.Expert)
			if err != nil {
				return nil, err
			}
			expert.forward(partial, x, gate[:m.width], up[:m.width])
			for i := range output {
				output[i] += partial[i] * route.Weight
			}
		}
	}
	m.shared.forward(partial, x, gate[:m.shared.gate.Rows], up[:m.shared.gate.Rows])
	var sharedScore [1]float32
	m.sharedGate.MatVec(sharedScore[:], x, nil)
	weight := qwen4Sigmoid(sharedScore[0])
	if routedDone != nil {
		if err := <-routedDone; err != nil {
			return nil, err
		}
	}
	for i := range dst {
		dst[i] = output[i] + partial[i]*weight
	}
	return routes, nil
}

func (m *Qwen4MoE) expert(id int) (qwen4Expert, error) {
	m.mu.Lock()
	if entry := m.cached[id]; entry != nil {
		m.lru.MoveToFront(entry)
		expert := entry.Value.(qwen4CachedExpert).qwen4Expert
		m.mu.Unlock()
		return expert, nil
	}
	m.mu.Unlock()
	index := int64(id)
	gateUp, err := qwen4Tensor(m.read, m.prefix+"experts.gate_up_proj", &index, int64(2*m.width), int64(m.hidden))
	if err != nil {
		return qwen4Expert{}, err
	}
	down, err := qwen4Tensor(m.read, m.prefix+"experts.down_proj", &index, int64(m.hidden), int64(m.width))
	if err != nil {
		return qwen4Expert{}, err
	}
	split := m.width * m.hidden
	gate, err := QuantizeLinearWeight(m.width, m.hidden, gateUp[:split], m.format, defaultLinearWeightGroupSize)
	if err != nil {
		return qwen4Expert{}, err
	}
	up, err := QuantizeLinearWeight(m.width, m.hidden, gateUp[split:], m.format, defaultLinearWeightGroupSize)
	if err != nil {
		return qwen4Expert{}, err
	}
	downMatrix, err := QuantizeLinearWeight(m.hidden, m.width, down, m.format, defaultLinearWeightGroupSize)
	if err != nil {
		return qwen4Expert{}, err
	}
	expert := qwen4Expert{gate: gate, up: up, down: downMatrix}
	m.retain(id, expert)
	return expert, nil
}

func (m *Qwen4MoE) retain(id int, expert qwen4Expert) {
	size := expert.bytes()
	if size > m.cacheLimit {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.cached[id] != nil {
		return
	}
	for m.cacheBytes > m.cacheLimit-size {
		old := m.lru.Back()
		entry := old.Value.(qwen4CachedExpert)
		delete(m.cached, entry.id)
		m.lru.Remove(old)
		m.cacheBytes -= entry.bytes()
	}
	m.cached[id] = m.lru.PushFront(qwen4CachedExpert{id: id, qwen4Expert: expert})
	m.cacheBytes += size
}

func (e qwen4Expert) forward(dst, x, gate, up []float32) {
	e.gate.MatVec(gate, x, nil)
	e.up.MatVec(up, x, nil)
	for i, v := range gate {
		gate[i] = v * qwen4Sigmoid(v) * up[i]
	}
	e.down.MatVec(dst, gate, nil)
}

func qwen4Sigmoid(x float32) float32 { return float32(1 / (1 + math.Exp(-float64(x)))) }

func qwen4Matrix(read Qwen4TensorReader, name string, index *int64, rows, cols int) (*LinearWeight, error) {
	return qwen4MatrixFormat(read, name, index, rows, cols, WeightFormatF32)
}

func qwen4MatrixFormat(read Qwen4TensorReader, name string, index *int64, rows, cols int, format WeightQuantFormat) (*LinearWeight, error) {
	values, err := qwen4Tensor(read, name, index, int64(rows), int64(cols))
	if err != nil {
		return nil, err
	}
	if format == "" || format == WeightFormatF32 {
		return &LinearWeight{Rows: rows, Cols: cols, Format: WeightFormatF32, F32: values}, nil
	}
	return QuantizeLinearWeight(rows, cols, values, format, Qwen4Q4GroupSize)
}

func qwen4Tensor(read Qwen4TensorReader, name string, index *int64, shape ...int64) ([]float32, error) {
	data, err := readQwen4Tensor(read, name, index, shape...)
	if err != nil {
		return nil, err
	}
	return decodeSafeTensorFloat32Values(data)
}

func qwen4TensorInto(dst []float32, read Qwen4TensorReader, name string, index *int64, shape ...int64) error {
	data, err := readQwen4Tensor(read, name, index, shape...)
	if err != nil {
		return err
	}
	return decodeSafeTensorFloat32Into(dst, data)
}

func readQwen4Tensor(read Qwen4TensorReader, name string, index *int64, shape ...int64) (SafeTensorData, error) {
	data, err := read(name, index)
	if err != nil {
		return SafeTensorData{}, fmt.Errorf("read %s: %w", name, err)
	}
	if !slices.Equal(data.Shape, shape) {
		return SafeTensorData{}, fmt.Errorf("Qwen4 tensor %q shape %v, want %v", name, data.Shape, shape)
	}
	return data, nil
}
