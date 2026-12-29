package portable

// Buffer is storage owned by the device that allocated it.
type Buffer interface{ Close() }

// Group binds one layer's weights and KV storage to the shared scratch arena.
type Group struct {
	Weights, Scratch, KV Buffer
}

// Params and Dispatch share an ABI with dispatch.h and the GPU kernels. All
// offsets are in 32-bit words. A through G are operation-specific arguments.
type Params struct {
	Op, Src, Dst, Width              uint32
	Weights, Scales, Bias, GroupSize uint32
	Format, A, B, C, D, E, F, G      uint32
}

type Dispatch struct {
	X, Y, Set uint32
	Params    Params
}

// Device records all dispatches in a single submission. Only the optional
// result range is copied to the CPU. Buffers can outlive individual submissions.
type Device interface {
	Upload(data []byte) (Buffer, error)
	Allocate(size int) (Buffer, error)
	Execute(groups []Group, dispatches []Dispatch, outputOffset uint32, output []float32) error
	Close()
}

// FusedAttentionDevice can execute opNormKV and opFusedAttention together.
// This is selected once before allocating caches. The fused path does not
// allocate score scratch, so both operations must work at every position.
type FusedAttentionDevice interface {
	SupportsFusedAttention(headDim int) bool
}

// PackedPrefillDevice can project multiple token-major rows in one dispatch
// and write residual sums and SwiGLU directly from the projection kernel.
// The scheduler also requires fused attention and group-64 Q4/Q8 layers.
type PackedPrefillDevice interface {
	SupportsPackedPrefill() bool
}
