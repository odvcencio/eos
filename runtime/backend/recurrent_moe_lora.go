package backend

const (
	// RecurrentMoELoRAMaxRank is the fixed upper rank bound supported by the zero-recapture
	// multi-LoRA CUDA graph path.
	RecurrentMoELoRAMaxRank = 16

	// RecurrentMoELoRATargetAttnOut attaches to linear_attn.out_proj on DeltaNet layers
	// and self_attn.o_proj on IndexedAttention layers (4096 -> 2048 on 35B-A3B).
	RecurrentMoELoRATargetAttnOut = 0

	// RecurrentMoELoRATargetSharedDown attaches to mlp.shared_expert.down_proj on every
	// layer (512 -> 2048 on 35B-A3B), scaled by the shared-expert gate coefficient
	// before residual injection.
	RecurrentMoELoRATargetSharedDown = 1

	// RecurrentMoELoRATargetCount is the number of supported LoRA target slots per layer.
	RecurrentMoELoRATargetCount = 2
)

// RecurrentMoEAdapterIdentity records immutable adapter provenance bound to a resident
// decode session after Activated LoRA turns an adapter on. Clone and CopyFrom
// must carry this identity so recurrent DeltaNet, KV, and PLE histories never
// silently mismatch the active adapter weights.
type RecurrentMoEAdapterIdentity struct {
	AdapterID      string `json:"adapter_id,omitempty"`
	Digest         string `json:"digest,omitempty"`
	ActivatedAtPos int    `json:"activated_at_pos,omitempty"` // -1 when pure base
	Active         bool   `json:"active,omitempty"`
}

// RecurrentMoELoRAProjection describes one canonical BF16 low-rank update
// delta = Scale * B @ (A @ x) with FP32 accumulation.
// Canonical layout: A is row-major [Rank, InDim], B is row-major [OutDim, Rank].
type RecurrentMoELoRAProjection struct {
	Layer  int
	Target int      // RecurrentMoELoRATargetAttnOut or RecurrentMoELoRATargetSharedDown
	InDim  int
	OutDim int
	Rank   int
	Scale  float32  // typically alpha / rank (default 1.0)
	A      []uint16 // [Rank * InDim] BF16
	B      []uint16 // [OutDim * Rank] BF16
}

// RecurrentMoELoRAWeights holds all canonical projections of one RecurrentMoE Needle adapter.
type RecurrentMoELoRAWeights struct {
	AdapterID   string
	Digest      string
	Projections []RecurrentMoELoRAProjection
}

// RecurrentMoELoRAHandle represents an immutable, reference-counted resident adapter
// uploaded to the backend. Active sessions retain internal leases until closed
// or overwritten via CopyFrom.
type RecurrentMoELoRAHandle interface {
	AdapterID() string
	Digest() string
	DeviceBytes() int
	Release() error
}

// RecurrentMoELoRAManager uploads immutable multi-LoRA adapters into device memory.
type RecurrentMoELoRAManager interface {
	LoadRecurrentMoELoRA(weights RecurrentMoELoRAWeights) (RecurrentMoELoRAHandle, error)
}

// RecurrentMoEAdapterSession binds Activated LoRA provenance and device adapter handles
// to an individual resident decode session.
type RecurrentMoEAdapterSession interface {
	AdapterIdentity() RecurrentMoEAdapterIdentity
	ActivateAdapter(handle RecurrentMoELoRAHandle, atPos int) error
}
