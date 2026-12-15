package backend

// Holds gated controller projection weights.
type LoopedGateControllerWeights struct {
	Down, Forget, Gain          Q4Projection
	DownF32, ForgetF32, GainF32 []float32
	GateRank                    int
}

// Holds device weights for one looped layer.
type LoopedLayerDenseWeightsQ4 struct {
	Layer         int
	Heads         int
	KVHeads       int
	HeadDim       int
	DRel          int
	RelExtent     int
	SConvKernel   int
	ConvKernel    int
	SlidingWindow int
	Sliding       bool
	QKClip        float32
	RelClip       float32
	LogFloorAlpha float32
	LogFloor      int

	WQ, WK, WV, WR, GateAttn, WO Q4Projection
	WRF32                        []float32
	RouterF32                    []float32
	SinkProjF32                  []float32
	KWeightProjF32               []float32
	VWeightProjF32               []float32

	AttnNorm, QInputNorm, KInputNorm, VInputNorm []float32
	KSConv, VSConv                               []float32
	KStaticW, VStaticW                           []float32
	QL2Scale, RelL2Scale, RelProj                []float32
	AttnSConv                                    []float32
	MLPNorm                                      []float32
	RouterBias                                   []float32
	MLPSConv                                     []float32
	MLPQuery                                     []float32
	AttnQueries                                  [][]float32

	CtrlAttn LoopedGateControllerWeights
	CtrlK    LoopedGateControllerWeights
	CtrlV    LoopedGateControllerWeights
	CtrlMLP  LoopedGateControllerWeights
}

// Holds looped model device configuration.
type LoopedModelDeviceConfig struct {
	Hidden           int
	NumLayers        int
	LoopStart        int
	LoopEnd          int
	LoopPasses       int
	GateRank         int
	AttnResBlockSize int
	NumExperts       int
	TopK             int
	VocabRows        int
	RMSNormEps       float32
	RouteScale       float32
	FinalSoftcap     float32
	ScoringFunc      string
	KVFormat         string
	MaxContextLen    int
	EmbedNorm        []float32
	FinalNorm        []float32
	OutputQuery      []float32
	MsgQueries       [][][]float32
}

// KVCapacity limits a layer's ring to the declared session budget without
// enlarging a sliding window or changing the default for unbounded sessions.
func (c *LoopedModelDeviceConfig) KVCapacity(rows int) int {
	if c.MaxContextLen > 0 {
		return min(rows, c.MaxContextLen)
	}
	return rows
}

// Captures looped generation device state.
type LoopedMoEStateSnapshot struct {
	Pos  int
	Data []byte
}

// Executes looped MoE models on device.
type LoopedMoEDeviceExecutor interface {
	// Initializes device model state.
	InitLoopedDevice(cfg LoopedModelDeviceConfig) error
	// Loads one dense looped layer.
	LoadLoopedDenseLayer(weights LoopedLayerDenseWeightsQ4) error
	// Uploads a generalized needle adapter.
	LoadLoopedLoRA(weights MoELoRAWeights) (MoELoRAHandle, error)
	// Activates a previously loaded adapter.
	SetActiveLoopedLoRA(handle MoELoRAHandle) error
	// Clears recurrent device state.
	ResetLoopedStateGPU() error
	// Advances one token on device.
	ForwardLoopedTokenGPU(embedRow []float32, computeLogits bool, logitsOut []float32, maxPass int) (nextToken int32, err error)
	// Captures recurrent device state.
	SnapshotLoopedStateGPU() (*LoopedMoEStateSnapshot, error)
	// Restores recurrent device state.
	RestoreLoopedStateGPU(snap *LoopedMoEStateSnapshot) error
}

// LoopedMoECheckpointExecutor saves an in-place branch of at most steps
// tokens. The caller owns the decoder exclusively and may restore repeatedly
// while comparing candidates starting at the same position.
type LoopedMoECheckpointExecutor interface {
	CheckpointLoopedStateGPU(steps int) (restore func() error, err error)
}

// Fast prefill and greedy decode hooks.
type LoopedMoEFastExecutor interface {
	PrefillLoopedTokenGPU(embedRow []float32, maxPass int) error
	DecodeGreedyLoopedTokenGPU(embedRow []float32, maxPass int) (int32, error)
}

// Holds traced layer activations from device.
type LoopedLayerTraceData struct {
	Layer, Pass          int
	Input, Output        []float32
	HAttn, QIn, KIn, VIn []float32
	Q, Rel, Sinks, Gate  []float32
	AttnOut, PostAttn    []float32
	HMLP, MLPNormed      []float32
	RouterLogits         []float32
	PreKConv, PreVConv   []float32
	KCache, VCache       []float32
	KVPos                []int32
	KVVisit, KVCapacity  int
	KVDim                int
}

// Holds traced token activations from device.
type LoopedTokenTraceData struct {
	Pos    int
	Hidden []float32
	Final  []float32
	Normed []float32
	Layers []LoopedLayerTraceData
}

// Executes looped tokens with optional trace.
type LoopedMoEDeviceTraceExecutor interface {
	ForwardLoopedTokenTraceGPU(embedRow []float32, computeLogits bool, logitsOut []float32, maxPass int, minTraceLogical int, captureAttnState bool) (*LoopedTokenTraceData, error)
	BackwardLoopedProjGPU(layer int, proj string, dy, dx []float32) (bool, error)
}

// Holds compact GPU top-k logits readout.
type LoopedTopKResult struct {
	IDs      []int32
	Logits   []float32
	LogZ     float32
	MaxLogit float32
}

// Compact top-k looped decode hook.
type LoopedMoETopKExecutor interface {
	DecodeTopKLoopedTokenGPU(embedRow []float32, maxPass int) (LoopedTopKResult, error)
}

// Batched prefill hook for looped models.
type LoopedMoEBatchPrefillExecutor interface {
	PrefillLoopedTokensGPU(embedRows [][]float32, maxPass int) error
}

// Bound the extra device storage for the vocabulary rows and the KV write set.
const MaxLoopedVerifyTokens = 8

// LoopedMoEDraftExecutor advances all supplied inputs through the full model,
// placing the greedy next-token ID for each position in predictions. A nil
// rewind with no error means the device declined before advancing any token.
// Callers exclusively own the decoder. A rewind is valid only immediately
// after this block, before any subsequent decode or verification.
type LoopedMoEDraftExecutor interface {
	VerifyLoopedDraftGPU(embedRows [][]float32, predictions []int32) (rewind func() error, err error)
}
