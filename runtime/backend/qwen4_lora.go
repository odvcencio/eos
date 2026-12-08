package backend

const (
	// Qwen4LoRAMaxRank is the fixed upper rank bound supported by the zero-recapture
	// multi-LoRA CUDA graph path.
	Qwen4LoRAMaxRank = 16

	// Qwen4LoRATargetAttnOut attaches to linear_attn.out_proj on DeltaNet layers
	// and self_attn.o_proj on IndexedAttention layers (4096 -> 2048 on 35B-A3B).
	Qwen4LoRATargetAttnOut = 0

	// Qwen4LoRATargetSharedDown attaches to mlp.shared_expert.down_proj on every
	// layer (512 -> 2048 on 35B-A3B), scaled by the shared-expert gate coefficient
	// before residual injection.
	Qwen4LoRATargetSharedDown = 1

	// Qwen4LoRATargetCount is the number of supported LoRA target slots per layer.
	Qwen4LoRATargetCount = 2
)

// Qwen4AdapterIdentity records immutable adapter provenance bound to a resident
// decode session after Activated LoRA turns an adapter on. Clone and CopyFrom
// must carry this identity so recurrent DeltaNet, KV, and PLE histories never
// silently mismatch the active adapter weights.
type Qwen4AdapterIdentity struct {
	AdapterID      string `json:"adapter_id,omitempty"`
	Digest         string `json:"digest,omitempty"`
	ActivatedAtPos int    `json:"activated_at_pos,omitempty"` // -1 when pure base
	Active         bool   `json:"active,omitempty"`
}

// Qwen4LoRAProjection describes one canonical BF16 low-rank update
// delta = Scale * B @ (A @ x) with FP32 accumulation.
// Canonical layout: A is row-major [Rank, InDim], B is row-major [OutDim, Rank].
type Qwen4LoRAProjection struct {
	Layer  int
	Target int      // Qwen4LoRATargetAttnOut or Qwen4LoRATargetSharedDown
	InDim  int
	OutDim int
	Rank   int
	Scale  float32  // typically alpha / rank (default 1.0)
	A      []uint16 // [Rank * InDim] BF16
	B      []uint16 // [OutDim * Rank] BF16
}

// Qwen4LoRAWeights holds all canonical projections of one Qwen4 Needle adapter.
type Qwen4LoRAWeights struct {
	AdapterID   string
	Digest      string
	Projections []Qwen4LoRAProjection
}

// Qwen4LoRAHandle represents an immutable, reference-counted resident adapter
// uploaded to the backend. Active sessions retain internal leases until closed
// or overwritten via CopyFrom.
type Qwen4LoRAHandle interface {
	AdapterID() string
	Digest() string
	DeviceBytes() int
	Release() error
}

// Qwen4LoRAManager uploads immutable multi-LoRA adapters into device memory.
type Qwen4LoRAManager interface {
	LoadQwen4LoRA(weights Qwen4LoRAWeights) (Qwen4LoRAHandle, error)
}

// Qwen4AdapterSession binds Activated LoRA provenance and device adapter handles
// to an individual resident decode session.
type Qwen4AdapterSession interface {
	AdapterIdentity() Qwen4AdapterIdentity
	ActivateAdapter(handle Qwen4LoRAHandle, atPos int) error
}
