package backend

// Current format version for generalized needles.
const MoENeedleFormatVersion = 3

// Identifies a LoRA target projection.
type MoENeedleTarget string

const (
	MoETargetAttnQ       MoENeedleTarget = "attn_q"
	MoETargetAttnK       MoENeedleTarget = "attn_k"
	MoETargetAttnV       MoENeedleTarget = "attn_v"
	MoETargetAttnGate    MoENeedleTarget = "attn_gate"
	MoETargetAttnOut     MoENeedleTarget = "attn_out"
	MoETargetMLPParallel MoENeedleTarget = "mlp_parallel"
	MoETargetRouter      MoENeedleTarget = "router"
	MoETargetRouterBias  MoENeedleTarget = "router_bias"
	MoETargetCtrlAttn    MoENeedleTarget = "ctrl_attn"
	MoETargetCtrlK       MoENeedleTarget = "ctrl_k"
	MoETargetCtrlV       MoENeedleTarget = "ctrl_v"
	MoETargetCtrlMLP     MoENeedleTarget = "ctrl_mlp"
	MoETargetVocabHead   MoENeedleTarget = "vocab_head"
)

// Reports whether a target is recognized.
func ValidMoENeedleTarget(t MoENeedleTarget) bool {
	switch t {
	case MoETargetAttnQ, MoETargetAttnK, MoETargetAttnV, MoETargetAttnGate,
		MoETargetAttnOut, MoETargetMLPParallel, MoETargetRouter,
		MoETargetRouterBias, MoETargetCtrlAttn, MoETargetCtrlK,
		MoETargetCtrlV, MoETargetCtrlMLP, MoETargetVocabHead:
		return true
	default:
		return false
	}
}

// MoELoRAQ4 contains the original v3 matrices. Each row starts on a byte
// boundary, low nibble first, with one scale per 64 values or part thereof.
// AF32 and BF32 remain authoritative when a caller edits the projection.
type MoELoRAQ4 struct {
	A, B             []byte
	AScales, BScales []float32
}

// Holds one low-rank projection update.
type MoELoRAProjection struct {
	Layer     int
	Target    MoENeedleTarget
	InDim     int
	OutDim    int
	Rank      int
	Scale     float32
	DType     string // "f32", "bf16", or "q4"
	ABF16     []uint16
	BBF16     []uint16
	AF32      []float32
	BF32      []float32
	PackedQ4  *MoELoRAQ4 `json:"-"`
	BiasDelta []float32
}

// Holds a complete generalized needle adapter.
type MoELoRAWeights struct {
	AdapterID      string
	Digest         string
	InferenceClass string
	Projections    []MoELoRAProjection
}

// Represents a resident adapter on device.
type MoELoRAHandle interface {
	AdapterID() string
	Digest() string
	DeviceBytes() int
	Release() error
}
