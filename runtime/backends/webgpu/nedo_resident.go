package webgpu

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"

	"m31labs.dev/eos/runtime/nedo"
)

// ErrWebGPUDeviceUnavailable is returned when GPU execution is requested on a
// host build without an active browser WebGPU device.
var ErrWebGPUDeviceUnavailable = errors.New("webgpu: no live WebGPU device runtime available")

// NeDOMaxVerts is the maximum vertex count supported by a single 1D dispatch of
// nedo_apply_scale (ceil(3*N/256) <= 65535).
const NeDOMaxVerts uint32 = 5592320

// NeDOResidentBuffers holds the 7 caller-owned WebGPU GPUBuffer handles
// (syscall/js.Value on js/wasm) bound directly by NeDOResidentSession with
// zero copies and zero CPU readback.
//
// Required buffer element layouts:
//   - GradCurr:   array<f32>, len >= 3 * numVerts
//   - GradHist:   array<f32>, len >= KHis * 3 * numVerts, layout [h][v][c]
//   - DXHist:     array<f32>, len >= KHis * 3 * numVerts, layout [h][v][c]
//   - CSRRowPtr:  array<u32>, len >= numVerts + 1
//   - CSRColIdx:  array<u32>, len >= max(csrRowPtr[numVerts], 1)
//   - ScaleState: array<f32>, len >= 4 ([0]=s, [1]=rms, [2]=log_delta, [3]=s_prev)
//   - DXPred:     array<f32>, len >= 3 * numVerts
type NeDOResidentBuffers struct {
	GradCurr   any
	GradHist   any
	DXHist     any
	CSRRowPtr  any
	CSRColIdx  any
	ScaleState any
	DXPred     any
}

// Validate checks that all 7 caller-owned buffer handles are non-nil.
func (b NeDOResidentBuffers) Validate() error {
	switch {
	case b.GradCurr == nil:
		return fmt.Errorf("webgpu nedo: GradCurr buffer is nil")
	case b.GradHist == nil:
		return fmt.Errorf("webgpu nedo: GradHist buffer is nil")
	case b.DXHist == nil:
		return fmt.Errorf("webgpu nedo: DXHist buffer is nil")
	case b.CSRRowPtr == nil:
		return fmt.Errorf("webgpu nedo: CSRRowPtr buffer is nil")
	case b.CSRColIdx == nil:
		return fmt.Errorf("webgpu nedo: CSRColIdx buffer is nil")
	case b.ScaleState == nil:
		return fmt.Errorf("webgpu nedo: ScaleState buffer is nil")
	case b.DXPred == nil:
		return fmt.Errorf("webgpu nedo: DXPred buffer is nil")
	default:
		return nil
	}
}

// NeDOUniforms mirrors the WGSL struct NeDOUniforms (144 bytes, 16-byte aligned).
type NeDOUniforms struct {
	NumVerts         uint32
	LatentDim        uint32
	KHis             uint32
	InputDim         uint32
	RMSNumGroups     uint32
	PoolNumGroups    uint32
	RMSEps           float32
	LNEps            float32
	MaxLogScaleDelta float32
	ScaleMin         float32
	ScaleMax         float32
	Pad0             uint32

	Offsets nedo.WeightOffsets
}

// NeDODispatchEntry describes one compute dispatch in a NeDO forward pass.
type NeDODispatchEntry struct {
	Entry      string
	Workgroups [3]uint32
}

// NeDODispatchPlan captures the exact 8 ordered WebGPU dispatches for numVerts.
type NeDODispatchPlan struct {
	NumVerts      uint32
	RMSNumGroups  uint32
	PoolNumGroups uint32
	Dispatches    [8]NeDODispatchEntry
}

// NeDOScratchLayout reports the persistent GPU buffer sizes owned by a session.
type NeDOScratchLayout struct {
	WeightsBytes      uint64
	UniformBytes      uint64
	RMSPartialsBytes  uint64
	V0Bytes           uint64
	V1Bytes           uint64
	DirOutBytes       uint64
	PoolPartialsBytes uint64
}

// TotalBytes returns the combined GPU memory allocated by NeDOResidentSession.
func (l NeDOScratchLayout) TotalBytes() uint64 {
	return l.WeightsBytes + l.UniformBytes + l.RMSPartialsBytes +
		l.V0Bytes + l.V1Bytes + l.DirOutBytes + l.PoolPartialsBytes
}

// ComputeNeDODispatchPlan computes exact workgroup counts for all 8 NeDO dispatches.
func ComputeNeDODispatchPlan(cfg nedo.Config, numVerts uint32) (NeDODispatchPlan, error) {
	if err := cfg.Validate(); err != nil {
		return NeDODispatchPlan{}, err
	}
	if numVerts == 0 || numVerts > NeDOMaxVerts {
		return NeDODispatchPlan{}, fmt.Errorf("webgpu nedo: numVerts %d must be in [1, %d]", numVerts, NeDOMaxVerts)
	}
	rmsGroups := ceilDivU32(3*numVerts, 256)
	if rmsGroups > NeDORMSMaxWorkgroups {
		rmsGroups = NeDORMSMaxWorkgroups
	}
	poolGroups := ceilDivU32(numVerts, 256)
	if poolGroups > NeDOPoolMaxWorkgroups {
		poolGroups = NeDOPoolMaxWorkgroups
	}
	vertGroups64 := ceilDivU32(numVerts, 64)
	elemGroups256 := ceilDivU32(3*numVerts, 256)
	h := uint32(cfg.LatentDim)

	return NeDODispatchPlan{
		NumVerts:      numVerts,
		RMSNumGroups:  rmsGroups,
		PoolNumGroups: poolGroups,
		Dispatches: [8]NeDODispatchEntry{
			{Entry: "nedo_rms_reduce_part", Workgroups: [3]uint32{rmsGroups, 1, 1}},
			{Entry: "nedo_rms_finalize", Workgroups: [3]uint32{1, 1, 1}},
			{Entry: "nedo_encode_mlp", Workgroups: [3]uint32{vertGroups64, 1, 1}},
			{Entry: "nedo_csr_agg_ffn", Workgroups: [3]uint32{vertGroups64, 1, 1}},
			{Entry: "nedo_dir_head", Workgroups: [3]uint32{vertGroups64, 1, 1}},
			{Entry: "nedo_scale_pool_part", Workgroups: [3]uint32{poolGroups, h, 1}},
			{Entry: "nedo_scale_finalize", Workgroups: [3]uint32{1, 1, 1}},
			{Entry: "nedo_apply_scale", Workgroups: [3]uint32{elemGroups256, 1, 1}},
		},
	}, nil
}

// ComputeNeDOScratchLayout computes byte sizes of all GPU buffers owned by a session.
func ComputeNeDOScratchLayout(cfg nedo.Config, maxVerts uint32) (NeDOScratchLayout, error) {
	if err := cfg.Validate(); err != nil {
		return NeDOScratchLayout{}, err
	}
	if maxVerts == 0 || maxVerts > NeDOMaxVerts {
		return NeDOScratchLayout{}, fmt.Errorf("webgpu nedo: maxVerts %d must be in [1, %d]", maxVerts, NeDOMaxVerts)
	}
	h := uint64(cfg.LatentDim)
	mv := uint64(maxVerts)
	return NeDOScratchLayout{
		WeightsBytes:      uint64(cfg.ParamCount()) * 4,
		UniformBytes:      NeDOUniformBytes,
		RMSPartialsBytes:  uint64(NeDORMSMaxWorkgroups) * 4,
		V0Bytes:           mv * h * 4,
		V1Bytes:           mv * h * 4,
		DirOutBytes:       mv * 3 * 4,
		PoolPartialsBytes: h * uint64(NeDOPoolMaxWorkgroups) * 4,
	}, nil
}

// BuildNeDOUniforms constructs the host-side uniform structure for numVerts.
func BuildNeDOUniforms(cfg nedo.Config, offs nedo.WeightOffsets, numVerts uint32) (NeDOUniforms, error) {
	plan, err := ComputeNeDODispatchPlan(cfg, numVerts)
	if err != nil {
		return NeDOUniforms{}, err
	}
	sMin, sMax := cfg.EffectiveScaleBounds()
	return NeDOUniforms{
		NumVerts:         numVerts,
		LatentDim:        uint32(cfg.LatentDim),
		KHis:             uint32(cfg.KHis),
		InputDim:         uint32(cfg.InputDim),
		RMSNumGroups:     plan.RMSNumGroups,
		PoolNumGroups:    plan.PoolNumGroups,
		RMSEps:           cfg.RMSEps,
		LNEps:            cfg.LayerNormEps,
		MaxLogScaleDelta: cfg.MaxLogScaleDelta,
		ScaleMin:         sMin,
		ScaleMax:         sMax,
		Pad0:             0,
		Offsets:          offs,
	}, nil
}

// PackBytes encodes u into the exact 144-byte little-endian WGSL uniform layout.
func (u NeDOUniforms) PackBytes() [NeDOUniformBytes]byte {
	var out [NeDOUniformBytes]byte
	u.WriteBytes(out[:])
	return out
}

// WriteBytes writes u into dst (len >= NeDOUniformBytes) with zero allocations.
func (u NeDOUniforms) WriteBytes(dst []byte) {
	putU32 := func(slot int, v uint32) {
		binary.LittleEndian.PutUint32(dst[slot*4:], v)
	}
	putF32 := func(slot int, v float32) {
		binary.LittleEndian.PutUint32(dst[slot*4:], math.Float32bits(v))
	}
	putU32(0, u.NumVerts)
	putU32(1, u.LatentDim)
	putU32(2, u.KHis)
	putU32(3, u.InputDim)
	putU32(4, u.RMSNumGroups)
	putU32(5, u.PoolNumGroups)
	putF32(6, u.RMSEps)
	putF32(7, u.LNEps)
	putF32(8, u.MaxLogScaleDelta)
	putF32(9, u.ScaleMin)
	putF32(10, u.ScaleMax)
	putU32(11, u.Pad0)

	o := u.Offsets
	putU32(12, o.EncW1)
	putU32(13, o.EncB1)
	putU32(14, o.EncW2)
	putU32(15, o.EncB2)
	putU32(16, o.AggLNWeight)
	putU32(17, o.AggLNBias)
	putU32(18, o.AggW1)
	putU32(19, o.AggB1)
	putU32(20, o.AggW2)
	putU32(21, o.AggB2)
	putU32(22, o.DirLNWeight)
	putU32(23, o.DirLNBias)
	putU32(24, o.DirW1)
	putU32(25, o.DirB1)
	putU32(26, o.DirW2)
	putU32(27, o.DirB2)
	putU32(28, o.ScaleLNWeight)
	putU32(29, o.ScaleLNBias)
	putU32(30, o.ScaleW1)
	putU32(31, o.ScaleB1)
	putU32(32, o.ScaleW2)
	putU32(33, o.ScaleB2)
	putU32(34, 0)
	putU32(35, 0)
}

// NeDOResidentSession holds pre-uploaded weights, persistent GPU scratch buffers,
// compiled WGSL compute pipelines, and cached bind groups for zero-copy,
// zero-readback NeDO inference recorded onto GoSX's shared GPUCommandEncoder.
type NeDOResidentSession struct {
	cfg           nedo.Config
	offsets       nedo.WeightOffsets
	maxVerts      uint32
	scratchLayout NeDOScratchLayout
	lastNumVerts  uint32
	closed        bool
	gpu           nedoGPUResources
}

// NewNeDOResidentSession on Backend creates a resident NeDO session using the
// backend's adopted external GPUDevice (via SetExternalDevice) or a newly
// requested WebGPU device if none was injected.
func (b *Backend) NewNeDOResidentSession(ctx context.Context, weights *nedo.Weights, maxVerts uint32) (*NeDOResidentSession, error) {
	if b == nil {
		return nil, fmt.Errorf("webgpu nedo: nil backend")
	}
	b.mu.Lock()
	ext := b.externalDevice
	b.mu.Unlock()
	return NewNeDOResidentSession(ctx, ext, weights, maxVerts)
}

// NewNeDOResidentSession uploads packed NeDO weights once, compiles all 8 WGSL
// pipelines once, and allocates persistent scratch storage buffers for up to
// maxVerts vertices. Pass a GoSX jsgpu.Device.NativeDevice() as externalDevice
// on js/wasm to share GoSX's GPUDevice with zero copies.
func NewNeDOResidentSession(ctx context.Context, externalDevice any, weights *nedo.Weights, maxVerts uint32) (*NeDOResidentSession, error) {
	if weights == nil {
		return nil, fmt.Errorf("webgpu nedo: nil weights")
	}
	layout, err := ComputeNeDOScratchLayout(weights.Config, maxVerts)
	if err != nil {
		return nil, err
	}
	flat, offs, err := weights.PackFlatWeights()
	if err != nil {
		return nil, err
	}
	s := &NeDOResidentSession{
		cfg:           weights.Config,
		offsets:       offs,
		maxVerts:      maxVerts,
		scratchLayout: layout,
	}
	if err := s.initGPU(ctx, externalDevice, flat); err != nil {
		return nil, err
	}
	return s, nil
}

// Config returns the NeDO v1 configuration bound to this session.
func (s *NeDOResidentSession) Config() nedo.Config {
	return s.cfg
}

// MaxVerts returns the maximum vertex capacity allocated for this session.
func (s *NeDOResidentSession) MaxVerts() uint32 {
	return s.maxVerts
}

// WeightOffsets returns the float32 offsets into the packed resident weights buffer.
func (s *NeDOResidentSession) WeightOffsets() nedo.WeightOffsets {
	return s.offsets
}

// ScratchLayout returns the byte sizes of all GPU buffers owned by this session.
func (s *NeDOResidentSession) ScratchLayout() NeDOScratchLayout {
	return s.scratchLayout
}

// Uniforms constructs the NeDOUniforms struct for numVerts.
func (s *NeDOResidentSession) Uniforms(numVerts uint32) (NeDOUniforms, error) {
	if s == nil {
		return NeDOUniforms{}, fmt.Errorf("webgpu nedo: nil session")
	}
	if numVerts == 0 || numVerts > s.maxVerts {
		return NeDOUniforms{}, fmt.Errorf("webgpu nedo: numVerts %d out of range [1, %d]", numVerts, s.maxVerts)
	}
	return BuildNeDOUniforms(s.cfg, s.offsets, numVerts)
}

// DispatchPlan returns the exact 8 ordered dispatches for numVerts.
func (s *NeDOResidentSession) DispatchPlan(numVerts uint32) (NeDODispatchPlan, error) {
	if s == nil {
		return NeDODispatchPlan{}, fmt.Errorf("webgpu nedo: nil session")
	}
	if numVerts == 0 || numVerts > s.maxVerts {
		return NeDODispatchPlan{}, fmt.Errorf("webgpu nedo: numVerts %d out of range [1, %d]", numVerts, s.maxVerts)
	}
	return ComputeNeDODispatchPlan(s.cfg, numVerts)
}

func ceilDivU32(n, d uint32) uint32 {
	return (n + d - 1) / d
}
