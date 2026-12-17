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

// NeDOV2UniformBytes is the byte size of the nedo_v2 uniform layout. It is
// deliberately identical to NeDOUniformBytes (144): v2 reuses the former
// pad1/pad2 slots as u32 laplacian_agg/local_scale flags, so v1 and v2
// kernels can share one uniform buffer and the v1 session contract is
// unchanged.
const NeDOV2UniformBytes = NeDOUniformBytes

// NeDOV3UniformBytes is the byte size of the nedo_v3 uniform layout. It is
// deliberately identical to NeDOUniformBytes (144): v3 reuses slot 11
// (formerly pad0) for the f32 local_scale_max bound and slot 34 as the
// laplacian_agg/global-context bitmask, so v1, v2 and v3 kernels can share
// one uniform buffer.
const NeDOV3UniformBytes = NeDOUniformBytes

// NeDOV3MaxAggInputDim is the largest aggregation input width supported by
// the nedo_v3 WGSL kernels: LaplacianAgg + GlobalContext at the maximum
// latent width gives 3 * 128 = 384 channels, which fixes the size of the
// private aggregation array in nedo_csr_agg_lap_glob_ffn.
const NeDOV3MaxAggInputDim = 384

// NeDOV4UniformBytes is the byte size of the nedo_v4 uniform layout. It is
// deliberately identical to NeDOUniformBytes (144): v4 reuses slot 11 for
// the f32 local_scale_max bound, slot 34 as the
// laplacian/global/edge-weight aggregation bitmask and slot 35 as the
// local-scale/residual-skip/curvature-precond output bitmask, so v1, v2,
// v3 and v4 kernels can share one uniform buffer.
const NeDOV4UniformBytes = NeDOUniformBytes

// NeDOV4MaxAggInputDim is the largest aggregation input width supported by
// the nedo_v4 WGSL kernels: LaplacianAgg + GlobalContext at the maximum
// latent width gives 3 * 128 = 384 channels, as in nedo_v3.
const NeDOV4MaxAggInputDim = 384

// NeDOLocalScaleMax is the default (nedo_v2) bound for the per-vertex local
// log-scale channel d3 in nedo_dir_local_scale_head / nedo_apply_local_scale,
// applied as clamp(d3, -NeDOLocalScaleMax, NeDOLocalScaleMax) when the uniform
// local_scale_max slot (slot 11) is zero. nedo_v3 carries its configured bound
// (default 4.0) in that slot instead; see Config.EffectiveLocalScaleMax.
const NeDOLocalScaleMax float32 = 2.0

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
// LaplacianAgg and LocalScale occupy slots 34/35 (the former pad1/pad2):
// they are zero for nedo_v1 and carry flags otherwise. Slot 34 is a bitmask
// in nedo_v3: bit 0 (1) = LaplacianAgg, bit 1 (2) = GlobalContext, bit 2 (4) = EdgeWeightAgg (nedo_v4), so v2
// without GlobalContext still encodes 1, GlobalContext-only encodes 2 and
// Laplacian+Global (nedo_v3) encodes 3 and nedo_v4 (laplacian+global+edge-weight) encodes 7. Slot 35 is a bitmask in nedo_v4: bit 0 (1) = LocalScale,
// bit 1 (2) = ResidualSkip, bit 2 (4) = CurvaturePrecond, so nedo_v3
// encodes 1 and nedo_v4 encodes 7 (the v2/v3 WGSL `!= 0` checks still
// hold). Slot 11 (Pad0, the former pad0) carries the f32 bits of the
// effective local_scale_max bound when
// LocalScale is set, and 0 otherwise, so the v1 layout is unchanged.
// The v1 WGSL struct still names those slots pad0/pad1/pad2 and ignores them.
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
	// Pad0 is slot 11: the f32 bit pattern of cfg.EffectiveLocalScaleMax()
	// when cfg.LocalScale is set (nedo_v2 default 2.0, nedo_v3 default 4.0),
	// else 0. The v2/v3 WGSL struct names this slot local_scale_max.
	Pad0 uint32

	Offsets nedo.WeightOffsets

	// LaplacianAgg is the slot-34 aggregation bitmask: bit 0 = cfg.LaplacianAgg,
	// bit 1 = cfg.GlobalContext, bit 2 = cfg.EdgeWeightAgg (0 for nedo_v1, 7 for nedo_v4).
	LaplacianAgg uint32
	// LocalScale is the slot-35 output bitmask: bit 0 = cfg.LocalScale,
	// bit 1 = cfg.ResidualSkip, bit 2 = cfg.CurvaturePrecond (1 for
	// nedo_v2/v3, 7 for nedo_v4, 0 otherwise).
	LocalScale uint32
}

// NeDOV2Uniforms is the nedo_v2 view of NeDOUniforms: same 144-byte layout,
// with slots 34/35 carrying the laplacian_agg/local_scale u32 flags and
// slots 16..21 (off_agg_*) selecting the current aggregation layer.
type NeDOV2Uniforms = NeDOUniforms

// NeDOV3Uniforms is the nedo_v3 view of NeDOUniforms: same 144-byte layout,
// with slot 11 carrying local_scale_max, slot 34 carrying the
// laplacian_agg/global-context bitmask, and slot 35 the local_scale flag.
type NeDOV3Uniforms = NeDOUniforms

// NeDOV4Uniforms is the nedo_v4 view of NeDOUniforms: same 144-byte layout,
// with slot 11 carrying local_scale_max, slot 34 carrying the
// laplacian/global/edge-weight bitmask (7 for DefaultConfigV4) and slot 35
// the local-scale/residual-skip/curvature-precond bitmask (7 for v4).
type NeDOV4Uniforms = NeDOUniforms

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

// SelectNeDOResidentFastKernels exposes feature-gated fast kernels to resident callers.
func SelectNeDOResidentFastKernels(flags WebGPUFeatureFlags) []NeDOKernel {
	return SelectNeDOFastWGSLKernels(flags)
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
		DirOutBytes:       mv * uint64(cfg.DirOutDim()) * 4,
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
	// Slot 34 is a bitmask: bit 0 = LaplacianAgg, bit 1 = GlobalContext.
	// v2 without GlobalContext therefore still encodes 1 (as before), v3
	// with both encodes 3, GlobalContext-only encodes 2, and v1 encodes 0.
	aggFlags := uint32(0)
	if cfg.LaplacianAgg {
		aggFlags |= 1
	}
	if cfg.GlobalContext {
		aggFlags |= 2
	}
	if cfg.EdgeWeightAgg {
		aggFlags |= 4
	}
	// Slot 35 is an output bitmask: bit 0 = LocalScale, bit 1 =
	// ResidualSkip, bit 2 = CurvaturePrecond. nedo_v2/v3 therefore still
	// encode 1 (their WGSL checks `local_scale != 0`) and nedo_v4 encodes
	// 7, with the 144-byte layout unchanged.
	var localScale uint32
	if cfg.LocalScale {
		localScale |= 1
	}
	if cfg.ResidualSkip {
		localScale |= 2
	}
	if cfg.CurvaturePrecond {
		localScale |= 4
	}
	// Slot 11 carries local_scale_max only when the head actually emits the
	// clamped d3 channel; leaving it 0 for nedo_v1 preserves the v1 layout
	// (and the WGSL select() fallback keeps the 2.0 default for v2).
	var pad0 uint32
	if cfg.LocalScale {
		pad0 = math.Float32bits(cfg.EffectiveLocalScaleMax())
	}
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
		Pad0:             pad0,
		Offsets:          offs,
		LaplacianAgg:     aggFlags,
		LocalScale:       localScale,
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
	putU32(34, u.LaplacianAgg)
	putU32(35, u.LocalScale)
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

// NeDOV2DispatchPlan captures the exact ordered WebGPU dispatches for a
// nedo_v2 forward pass: the v1 rms/encode stages, one nedo_csr_agg_lap_ffn
// dispatch per aggregation layer, then the v2 dir/apply stages around the
// reused v1 scale pool/finalize stages. For DefaultConfigV2 (2 layers)
// that is 9 dispatches. A GlobalContext (nedo_v3) config instead emits a
// nedo_global_mean + nedo_csr_agg_lap_glob_ffn pair per aggregation layer
// (the CPU forward recomputes the global mean of the current ping-pong
// buffer before every layer), for 13 dispatches at DefaultConfigV3's
// 3 layers.
type NeDOV2DispatchPlan struct {
	NumVerts      uint32
	RMSNumGroups  uint32
	PoolNumGroups uint32
	AggLayers     uint32
	// NumAggLayers mirrors cfg.NumAggLayers / EffectiveAggLayers (same value
	// as AggLayers) for callers using the config field name.
	NumAggLayers  uint32
	AggInputDim   uint32
	DirOutDim     uint32
	LaplacianAgg  bool
	GlobalContext bool
	LocalScale    bool
	// LocalScaleMax is cfg.EffectiveLocalScaleMax() when cfg.LocalScale is
	// set (mirroring uniform slot 11), else 0.
	LocalScaleMax    float32
	InputDim         uint32
	EdgeWeightAgg    bool
	CurvaturePrecond bool
	ResidualSkip     bool
	Dispatches       []NeDODispatchEntry
}

// NeDOV3DispatchPlan is the nedo_v3 view of NeDOV2DispatchPlan: identical
// layout and planning rules, with GlobalContext configs emitting the
// nedo_global_mean / nedo_csr_agg_lap_glob_ffn dispatches.
type NeDOV3DispatchPlan = NeDOV2DispatchPlan

// NeDOV4DispatchPlan is the nedo_v4 view of NeDOV2DispatchPlan: identical
// layout and metadata fields, plus the v4 InputDim/EdgeWeightAgg/
// CurvaturePrecond/ResidualSkip fields. For an ArchV4 config its
// Dispatches are the 15-entry v4 sequence (stats pair, encode, a
// global-mean + edge-weighted aggregation pair per layer, newton head,
// scale pool/finalize, newton-skip apply).
type NeDOV4DispatchPlan = NeDOV2DispatchPlan

// NeDOV2ScratchLayout reports the persistent GPU buffer sizes for a nedo_v2
// session. It mirrors NeDOScratchLayout, with DirOutBytes sized for
// DirOutDim channels per vertex (4 when LocalScale is set, else 3) and the
// shared 144-byte uniform layout. GlobalContext (nedo_v3) configs add a
// GlobalMeanBytes buffer (one f32 per latent channel) holding the
// per-channel mean consumed by nedo_csr_agg_lap_glob_ffn.
type NeDOV2ScratchLayout struct {
	WeightsBytes      uint64
	UniformBytes      uint64
	RMSPartialsBytes  uint64
	V0Bytes           uint64
	V1Bytes           uint64
	DirOutBytes       uint64
	PoolPartialsBytes uint64
	// DiagHBytes is maxVerts*4 for a nedo_v4 config (the per-vertex
	// curvature diagonal diag_h, caller-owned input), else 0.
	DiagHBytes uint64
	// PCurrBytes is maxVerts*3*4 for nedo_v4 (preconditioned gradients
	// p_curr = grad_curr / max(diag_h, 1e-8)), else 0.
	PCurrBytes uint64
	// SqrtDiagBytes is maxVerts*4 for nedo_v4 (sqrt(max(diag_h, 1e-8)) per
	// vertex, written by the stats/encode stages and read by the
	// EdgeWeightAgg aggregation), else 0.
	SqrtDiagBytes uint64
	// PrecondStatsBytes is NeDORMSMaxWorkgroups*2*4 for nedo_v4 (per-group
	// sum_p2 / sum_log_h partials consumed by nedo_v4_stats_finalize; the
	// final rms_g/rms_p/mean_log_h live in scale_state[1]/[4]/[5]), else 0.
	PrecondStatsBytes uint64
	// GlobalMeanBytes is LatentDim*4 when cfg.GlobalContext is set, else 0.
	GlobalMeanBytes uint64
	AggLayers       uint32
	// NumAggLayers mirrors cfg.NumAggLayers (same value as AggLayers).
	NumAggLayers  uint32
	AggInputDim   uint32
	DirOutDim     uint32
	GlobalContext bool
	LaplacianAgg  bool
	LocalScale    bool
	// LocalScaleMax is cfg.EffectiveLocalScaleMax() when cfg.LocalScale is
	// set (mirroring uniform slot 11), else 0.
	LocalScaleMax    float32
	InputDim         uint32
	EdgeWeightAgg    bool
	CurvaturePrecond bool
	ResidualSkip     bool
}

// NeDOV4ScratchLayout is the nedo_v4 view of NeDOV2ScratchLayout: identical
// fields, including the v4 DiagHBytes/PCurrBytes/SqrtDiagBytes/
// PrecondStatsBytes buffers (all zero for non-v4 configs).
type NeDOV4ScratchLayout = NeDOV2ScratchLayout

// NeDOV3ScratchLayout is the nedo_v3 view of NeDOV2ScratchLayout: identical
// fields, including GlobalMeanBytes for the global-context buffer.
type NeDOV3ScratchLayout = NeDOV2ScratchLayout

// TotalBytes returns the combined GPU memory allocated by a v2 session.
func (l NeDOV2ScratchLayout) TotalBytes() uint64 {
	return l.WeightsBytes + l.UniformBytes + l.RMSPartialsBytes +
		l.V0Bytes + l.V1Bytes + l.DirOutBytes + l.PoolPartialsBytes + l.GlobalMeanBytes + l.DiagHBytes + l.PCurrBytes +
		l.SqrtDiagBytes + l.PrecondStatsBytes
}

// ComputeNeDOV2DispatchPlan computes exact workgroup counts for a nedo_v2
// forward pass. A nedo_v1 config is also accepted (one aggregation layer,
// 3-channel direction output) so callers can plan uniformly; the v2
// kernels branch on the uniform laplacian_agg/local_scale flags. A nedo_v3
// (GlobalContext) config is likewise accepted: each aggregation layer is
// preceded by nedo_global_mean and uses nedo_csr_agg_lap_glob_ffn, whose
// private array is sized for AggInputDim up to 384 (3 * 128).
func ComputeNeDOV2DispatchPlan(cfg nedo.Config, numVerts uint32) (NeDOV2DispatchPlan, error) {
	if isNeDOV4Config(cfg) {
		return ComputeNeDOV4DispatchPlan(cfg, numVerts)
	}
	if err := cfg.Validate(); err != nil {
		return NeDOV2DispatchPlan{}, err
	}
	if numVerts == 0 || numVerts > NeDOMaxVerts {
		return NeDOV2DispatchPlan{}, fmt.Errorf("webgpu nedo: numVerts %d must be in [1, %d]", numVerts, NeDOMaxVerts)
	}
	if cfg.AggInputDim() > NeDOV3MaxAggInputDim {
		return NeDOV2DispatchPlan{}, fmt.Errorf("webgpu nedo: agg input dim %d exceeds WGSL limit %d", cfg.AggInputDim(), NeDOV3MaxAggInputDim)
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
	aggLayers := uint32(cfg.EffectiveAggLayers())
	dispatchCap := 7 + aggLayers
	if cfg.GlobalContext {
		dispatchCap += aggLayers
	}
	dispatches := make([]NeDODispatchEntry, 0, dispatchCap)
	dispatches = append(dispatches,
		NeDODispatchEntry{Entry: "nedo_rms_reduce_part", Workgroups: [3]uint32{rmsGroups, 1, 1}},
		NeDODispatchEntry{Entry: "nedo_rms_finalize", Workgroups: [3]uint32{1, 1, 1}},
		NeDODispatchEntry{Entry: "nedo_encode_mlp", Workgroups: [3]uint32{vertGroups64, 1, 1}},
	)
	for layer := uint32(0); layer < aggLayers; layer++ {
		if cfg.GlobalContext {
			// nedo_global_mean is a single 128-thread workgroup: lane c owns
			// latent channel c and averages that channel over all vertices
			// of the current ping-pong buffer (exactly the CPU vBar mean).
			dispatches = append(dispatches, NeDODispatchEntry{Entry: "nedo_global_mean", Workgroups: [3]uint32{1, 1, 1}})
			dispatches = append(dispatches, NeDODispatchEntry{Entry: "nedo_csr_agg_lap_glob_ffn", Workgroups: [3]uint32{vertGroups64, 1, 1}})
		} else {
			dispatches = append(dispatches, NeDODispatchEntry{Entry: "nedo_csr_agg_lap_ffn", Workgroups: [3]uint32{vertGroups64, 1, 1}})
		}
	}
	dispatches = append(dispatches,
		NeDODispatchEntry{Entry: "nedo_dir_local_scale_head", Workgroups: [3]uint32{vertGroups64, 1, 1}},
		NeDODispatchEntry{Entry: "nedo_scale_pool_part", Workgroups: [3]uint32{poolGroups, h, 1}},
		NeDODispatchEntry{Entry: "nedo_scale_finalize", Workgroups: [3]uint32{1, 1, 1}},
		NeDODispatchEntry{Entry: "nedo_apply_local_scale", Workgroups: [3]uint32{elemGroups256, 1, 1}},
	)
	var localScaleMax float32
	if cfg.LocalScale {
		localScaleMax = cfg.EffectiveLocalScaleMax()
	}
	return NeDOV2DispatchPlan{
		NumVerts:      numVerts,
		RMSNumGroups:  rmsGroups,
		PoolNumGroups: poolGroups,
		AggLayers:     aggLayers,
		NumAggLayers:  aggLayers,
		AggInputDim:   uint32(cfg.AggInputDim()),
		DirOutDim:     uint32(cfg.DirOutDim()),
		LaplacianAgg:  cfg.LaplacianAgg,
		GlobalContext: cfg.GlobalContext,
		LocalScale:    cfg.LocalScale,
		LocalScaleMax: localScaleMax,
		Dispatches:    dispatches,
	}, nil
}

// ComputeNeDOV3DispatchPlan computes exact workgroup counts for a nedo_v3
// forward pass. It shares the v2 planner: GlobalContext configs (including
// DefaultConfigV3) emit nedo_global_mean + nedo_csr_agg_lap_glob_ffn per
// aggregation layer and accept AggInputDim up to 384.
func ComputeNeDOV3DispatchPlan(cfg nedo.Config, numVerts uint32) (NeDOV3DispatchPlan, error) {
	return ComputeNeDOV2DispatchPlan(cfg, numVerts)
}

// isNeDOV4Config reports whether cfg should use the nedo_v4 WGSL pipeline:
// an ArchV4 config, or any config enabling a v4-only feature
// (CurvaturePrecond, EdgeWeightAgg, ResidualSkip).
func isNeDOV4Config(cfg nedo.Config) bool {
	return cfg.IsV4() || cfg.CurvaturePrecond || cfg.EdgeWeightAgg || cfg.ResidualSkip
}

// ComputeNeDOV4DispatchPlan computes exact workgroup counts for a nedo_v4
// forward pass, in dispatch order: nedo_v4_stats_part (rms_num_groups,
// grid-stride over vertices), nedo_v4_stats_finalize (1), nedo_v4_encode_mlp
// (ceil(N/64)), then per aggregation layer a nedo_global_mean (1) +
// nedo_v4_csr_agg_lap_glob_ffn (ceil(N/64)) pair, then
// nedo_v4_dir_newton_head (ceil(N/64)), nedo_scale_pool_part
// (pool_num_groups, latent_dim), nedo_scale_finalize (1) and
// nedo_v4_apply_newton_skip (ceil(N/64)). DefaultConfigV4 (4 layers)
// therefore plans 15 dispatches. ComputeNeDOV2DispatchPlan delegates here
// for ArchV4 configs, so both planners agree on a v4 config.
func ComputeNeDOV4DispatchPlan(cfg nedo.Config, numVerts uint32) (NeDOV4DispatchPlan, error) {
	if err := cfg.Validate(); err != nil {
		return NeDOV4DispatchPlan{}, err
	}
	if numVerts == 0 || numVerts > NeDOMaxVerts {
		return NeDOV4DispatchPlan{}, fmt.Errorf("webgpu nedo: numVerts %d must be in [1, %d]", numVerts, NeDOMaxVerts)
	}
	if cfg.AggInputDim() > NeDOV4MaxAggInputDim {
		return NeDOV4DispatchPlan{}, fmt.Errorf("webgpu nedo: agg input dim %d exceeds WGSL limit %d", cfg.AggInputDim(), NeDOV4MaxAggInputDim)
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
	h := uint32(cfg.LatentDim)
	aggLayers := uint32(cfg.EffectiveAggLayers())
	dispatches := make([]NeDODispatchEntry, 0, 7+2*aggLayers)
	dispatches = append(dispatches,
		NeDODispatchEntry{Entry: "nedo_v4_stats_part", Workgroups: [3]uint32{rmsGroups, 1, 1}},
		NeDODispatchEntry{Entry: "nedo_v4_stats_finalize", Workgroups: [3]uint32{1, 1, 1}},
		NeDODispatchEntry{Entry: "nedo_v4_encode_mlp", Workgroups: [3]uint32{vertGroups64, 1, 1}},
	)
	for layer := uint32(0); layer < aggLayers; layer++ {
		dispatches = append(dispatches,
			NeDODispatchEntry{Entry: "nedo_global_mean", Workgroups: [3]uint32{1, 1, 1}},
			NeDODispatchEntry{Entry: "nedo_v4_csr_agg_lap_glob_ffn", Workgroups: [3]uint32{vertGroups64, 1, 1}},
		)
	}
	dispatches = append(dispatches,
		NeDODispatchEntry{Entry: "nedo_v4_dir_newton_head", Workgroups: [3]uint32{vertGroups64, 1, 1}},
		NeDODispatchEntry{Entry: "nedo_scale_pool_part", Workgroups: [3]uint32{poolGroups, h, 1}},
		NeDODispatchEntry{Entry: "nedo_scale_finalize", Workgroups: [3]uint32{1, 1, 1}},
		NeDODispatchEntry{Entry: "nedo_v4_apply_newton_skip", Workgroups: [3]uint32{vertGroups64, 1, 1}},
	)
	var localScaleMax float32
	if cfg.LocalScale {
		localScaleMax = cfg.EffectiveLocalScaleMax()
	}
	return NeDOV4DispatchPlan{
		NumVerts:         numVerts,
		RMSNumGroups:     rmsGroups,
		PoolNumGroups:    poolGroups,
		AggLayers:        aggLayers,
		NumAggLayers:     aggLayers,
		AggInputDim:      uint32(cfg.AggInputDim()),
		DirOutDim:        uint32(cfg.DirOutDim()),
		LaplacianAgg:     cfg.LaplacianAgg,
		GlobalContext:    cfg.GlobalContext,
		LocalScale:       cfg.LocalScale,
		LocalScaleMax:    localScaleMax,
		InputDim:         uint32(cfg.InputDim),
		EdgeWeightAgg:    cfg.EdgeWeightAgg,
		CurvaturePrecond: cfg.CurvaturePrecond,
		ResidualSkip:     cfg.ResidualSkip,
		Dispatches:       dispatches,
	}, nil
}

// ComputeNeDOV2ScratchLayout computes byte sizes of all GPU buffers owned
// by a nedo_v2 session. WeightsBytes uses cfg.ParamCount() so Laplacian
// (2*h) aggregation inputs, extra aggregation layers and the 4-channel
// direction head are all accounted for. GlobalContext configs additionally
// account for the 3*h aggregation input (up to 384) and the per-channel
// global-mean buffer.
func ComputeNeDOV2ScratchLayout(cfg nedo.Config, maxVerts uint32) (NeDOV2ScratchLayout, error) {
	if err := cfg.Validate(); err != nil {
		return NeDOV2ScratchLayout{}, err
	}
	if maxVerts == 0 || maxVerts > NeDOMaxVerts {
		return NeDOV2ScratchLayout{}, fmt.Errorf("webgpu nedo: maxVerts %d must be in [1, %d]", maxVerts, NeDOMaxVerts)
	}
	if cfg.AggInputDim() > NeDOV3MaxAggInputDim {
		return NeDOV2ScratchLayout{}, fmt.Errorf("webgpu nedo: agg input dim %d exceeds WGSL limit %d", cfg.AggInputDim(), NeDOV3MaxAggInputDim)
	}
	h := uint64(cfg.LatentDim)
	mv := uint64(maxVerts)
	var globalMeanBytes uint64
	if cfg.GlobalContext || isNeDOV4Config(cfg) {
		globalMeanBytes = h * 4
	}
	var localScaleMax float32
	if cfg.LocalScale {
		localScaleMax = cfg.EffectiveLocalScaleMax()
	}
	var diagHBytes, pCurrBytes, sqrtDiagBytes, precondStatsBytes uint64
	var v4InputDim uint32
	var v4EdgeWeightAgg, v4CurvaturePrecond, v4ResidualSkip bool
	if isNeDOV4Config(cfg) {
		diagHBytes = mv * 4
		pCurrBytes = mv * 3 * 4
		sqrtDiagBytes = mv * 4
		precondStatsBytes = uint64(NeDORMSMaxWorkgroups) * 2 * 4
		v4InputDim = uint32(cfg.InputDim)
		v4EdgeWeightAgg = cfg.EdgeWeightAgg
		v4CurvaturePrecond = cfg.CurvaturePrecond
		v4ResidualSkip = cfg.ResidualSkip
	}
	return NeDOV2ScratchLayout{
		WeightsBytes:      uint64(cfg.ParamCount()) * 4,
		UniformBytes:      NeDOV2UniformBytes,
		RMSPartialsBytes:  uint64(NeDORMSMaxWorkgroups) * 4,
		V0Bytes:           mv * h * 4,
		V1Bytes:           mv * h * 4,
		DirOutBytes:       mv * uint64(cfg.DirOutDim()) * 4,
		PoolPartialsBytes: h * uint64(NeDOPoolMaxWorkgroups) * 4,
		GlobalMeanBytes:   globalMeanBytes,
		DiagHBytes:        diagHBytes,
		PCurrBytes:        pCurrBytes,
		SqrtDiagBytes:     sqrtDiagBytes,
		PrecondStatsBytes: precondStatsBytes,
		InputDim:          v4InputDim,
		EdgeWeightAgg:     v4EdgeWeightAgg,
		CurvaturePrecond:  v4CurvaturePrecond,
		ResidualSkip:      v4ResidualSkip,
		AggLayers:         uint32(cfg.EffectiveAggLayers()),
		NumAggLayers:      uint32(cfg.EffectiveAggLayers()),
		AggInputDim:       uint32(cfg.AggInputDim()),
		DirOutDim:         uint32(cfg.DirOutDim()),
		GlobalContext:     cfg.GlobalContext,
		LaplacianAgg:      cfg.LaplacianAgg,
		LocalScale:        cfg.LocalScale,
		LocalScaleMax:     localScaleMax,
	}, nil
}

// ComputeNeDOV3ScratchLayout computes byte sizes of all GPU buffers owned
// by a nedo_v3 session. It shares the v2 layout computation (including
// GlobalMeanBytes and the 384 agg-input limit).
func ComputeNeDOV3ScratchLayout(cfg nedo.Config, maxVerts uint32) (NeDOV3ScratchLayout, error) {
	return ComputeNeDOV2ScratchLayout(cfg, maxVerts)
}

// ComputeNeDOV4ScratchLayout computes byte sizes of all GPU buffers owned
// by a nedo_v4 session. It shares the v2 layout computation, which fills
// the v4 DiagHBytes/PCurrBytes/SqrtDiagBytes/PrecondStatsBytes fields (and
// DirOutBytes for DirOutDim=5) for ArchV4 configs and leaves them zero for
// earlier architectures, keeping v2/v3 layouts bit-identical.
func ComputeNeDOV4ScratchLayout(cfg nedo.Config, maxVerts uint32) (NeDOV4ScratchLayout, error) {
	return ComputeNeDOV2ScratchLayout(cfg, maxVerts)
}

// BuildNeDOV2Uniforms constructs the shared 144-byte uniform struct for a
// nedo_v2 forward pass, with laplacian_agg/local_scale u32 flags derived
// from cfg (slots 34/35). Layer 0 aggregation offsets are copied from offs.
func BuildNeDOV2Uniforms(cfg nedo.Config, offs nedo.WeightOffsets, numVerts uint32) (NeDOV2Uniforms, error) {
	if _, err := ComputeNeDOV2DispatchPlan(cfg, numVerts); err != nil {
		return NeDOV2Uniforms{}, err
	}
	return BuildNeDOUniforms(cfg, offs, numVerts)
}

// BuildNeDOV2UniformsForAggLayer is BuildNeDOV2Uniforms with off_agg_*
// slots pointed at aggregation layer `layer`: layer 0 uses offs.Agg*,
// layer l > 0 uses offs.ExtraAgg[l-1]. Hosts repack this uniform between
// repeated nedo_csr_agg_lap_ffn dispatches and ping-pong v0/v1 buffers.
func BuildNeDOV2UniformsForAggLayer(cfg nedo.Config, offs nedo.WeightOffsets, numVerts uint32, layer int) (NeDOV2Uniforms, error) {
	u, err := BuildNeDOV2Uniforms(cfg, offs, numVerts)
	if err != nil {
		return NeDOV2Uniforms{}, err
	}
	if layer < 0 || layer >= cfg.EffectiveAggLayers() {
		return NeDOV2Uniforms{}, fmt.Errorf("webgpu nedo: agg layer %d out of range [0, %d)", layer, cfg.EffectiveAggLayers())
	}
	if layer == 0 {
		return u, nil
	}
	if layer-1 >= len(offs.ExtraAgg) {
		return NeDOV2Uniforms{}, fmt.Errorf("webgpu nedo: agg layer %d has no packed offsets (ExtraAgg len %d)", layer, len(offs.ExtraAgg))
	}
	eo := offs.ExtraAgg[layer-1]
	u.Offsets.AggLNWeight = eo.LNWeight
	u.Offsets.AggLNBias = eo.LNBias
	u.Offsets.AggW1 = eo.W1
	u.Offsets.AggB1 = eo.B1
	u.Offsets.AggW2 = eo.W2
	u.Offsets.AggB2 = eo.B2
	return u, nil
}

// BuildNeDOV3Uniforms constructs the shared 144-byte uniform struct for a
// nedo_v3 forward pass: slot 11 carries local_scale_max (4.0 by default),
// slot 34 carries the laplacian/global bitmask (3 for DefaultConfigV3) and
// slot 35 the local_scale flag, via BuildNeDOUniforms.
func BuildNeDOV3Uniforms(cfg nedo.Config, offs nedo.WeightOffsets, numVerts uint32) (NeDOV3Uniforms, error) {
	return BuildNeDOV2Uniforms(cfg, offs, numVerts)
}

// BuildNeDOV3UniformsForAggLayer is BuildNeDOV3Uniforms with off_agg_* slots
// pointed at aggregation layer `layer`, mirroring
// BuildNeDOV2UniformsForAggLayer. Hosts repack this uniform between each
// nedo_global_mean + nedo_csr_agg_lap_glob_ffn pair.
func BuildNeDOV3UniformsForAggLayer(cfg nedo.Config, offs nedo.WeightOffsets, numVerts uint32, layer int) (NeDOV3Uniforms, error) {
	return BuildNeDOV2UniformsForAggLayer(cfg, offs, numVerts, layer)
}

// BuildNeDOV4Uniforms constructs the shared 144-byte uniform struct for a
// nedo_v4 forward pass: slot 11 carries local_scale_max (4.0 by default),
// slot 34 carries the laplacian/global/edge-weight bitmask (7 for
// DefaultConfigV4) and slot 35 the local-scale/residual-skip/
// curvature-precond bitmask (7 for v4), via BuildNeDOUniforms.
func BuildNeDOV4Uniforms(cfg nedo.Config, offs nedo.WeightOffsets, numVerts uint32) (NeDOV4Uniforms, error) {
	if _, err := ComputeNeDOV4DispatchPlan(cfg, numVerts); err != nil {
		return NeDOV4Uniforms{}, err
	}
	return BuildNeDOUniforms(cfg, offs, numVerts)
}

// BuildNeDOV4UniformsForAggLayer is BuildNeDOV4Uniforms with off_agg_* slots
// pointed at aggregation layer `layer`, mirroring
// BuildNeDOV2UniformsForAggLayer. Hosts repack this uniform between each
// nedo_global_mean + nedo_v4_csr_agg_lap_glob_ffn pair.
func BuildNeDOV4UniformsForAggLayer(cfg nedo.Config, offs nedo.WeightOffsets, numVerts uint32, layer int) (NeDOV4Uniforms, error) {
	u, err := BuildNeDOV4Uniforms(cfg, offs, numVerts)
	if err != nil {
		return NeDOV4Uniforms{}, err
	}
	if layer < 0 || layer >= cfg.EffectiveAggLayers() {
		return NeDOV4Uniforms{}, fmt.Errorf("webgpu nedo: agg layer %d out of range [0, %d)", layer, cfg.EffectiveAggLayers())
	}
	if layer == 0 {
		return u, nil
	}
	if layer-1 >= len(offs.ExtraAgg) {
		return NeDOV4Uniforms{}, fmt.Errorf("webgpu nedo: agg layer %d has no packed offsets (ExtraAgg len %d)", layer, len(offs.ExtraAgg))
	}
	eo := offs.ExtraAgg[layer-1]
	u.Offsets.AggLNWeight = eo.LNWeight
	u.Offsets.AggLNBias = eo.LNBias
	u.Offsets.AggW1 = eo.W1
	u.Offsets.AggB1 = eo.B1
	u.Offsets.AggW2 = eo.W2
	u.Offsets.AggB2 = eo.B2
	return u, nil
}

func ceilDivU32(n, d uint32) uint32 {
	return (n + d - 1) / d
}
