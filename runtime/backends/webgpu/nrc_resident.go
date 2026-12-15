package webgpu

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"

	"m31labs.dev/eos/runtime/nrc"
)

// NRCMaxQueries caps a single 1D dispatch of nrc_query_radiance (ceil(N/64) <= 65535).
const NRCMaxQueries uint32 = 4194240

// NRCQueryRecord represents one 3D ray-hit query for the WebGPU NRC shaders.
// Packed into 16 float32 values (64 bytes) by PackNRCQueryRecords.
type NRCQueryRecord struct {
	Pos       [3]float32
	Roughness float32
	ViewDir   [3]float32
	Valid     bool
	Normal    [3]float32
	Albedo    [3]float32
}

// PackNRCQueryRecords encodes recs into the 16-float-per-record GPU storage layout.
func PackNRCQueryRecords(recs []NRCQueryRecord) []float32 {
	out := make([]float32, len(recs)*int(NRCQueryStrideFloats))
	for i, r := range recs {
		base := i * int(NRCQueryStrideFloats)
		out[base+0] = r.Pos[0]
		out[base+1] = r.Pos[1]
		out[base+2] = r.Pos[2]
		out[base+3] = r.Roughness
		out[base+4] = r.ViewDir[0]
		out[base+5] = r.ViewDir[1]
		out[base+6] = r.ViewDir[2]
		if r.Valid {
			out[base+7] = 1.0
		}
		out[base+8] = r.Normal[0]
		out[base+9] = r.Normal[1]
		out[base+10] = r.Normal[2]
		out[base+12] = r.Albedo[0]
		out[base+13] = r.Albedo[1]
		out[base+14] = r.Albedo[2]
	}
	return out
}

// NRCQueryBindings holds caller-owned WebGPU GPUBuffer handles for zero-readback
// batched NRC radiance evaluation.
type NRCQueryBindings struct {
	Queries     any // required: array<f32>, len >= numQueries * NRCQueryStrideFloats
	OutRadiance any // required: array<f32>, len >= numQueries * outStride (default 4)
	OutStride   uint32
}

// Validate checks required query buffer handles and output stride.
func (b NRCQueryBindings) Validate() error {
	if b.Queries == nil {
		return fmt.Errorf("webgpu nrc: Queries buffer is nil")
	}
	if b.OutRadiance == nil {
		return fmt.Errorf("webgpu nrc: OutRadiance buffer is nil")
	}
	if b.OutStride != 0 && b.OutStride != 3 && b.OutStride != 4 {
		return fmt.Errorf("webgpu nrc: OutStride %d must be 3 or 4", b.OutStride)
	}
	return nil
}

// NRCTrainBindings holds caller-owned WebGPU GPUBuffer handles for zero-readback
// online path-traced suffix training steps.
type NRCTrainBindings struct {
	TrainQueries any // required: array<f32>, len >= numSamples * NRCQueryStrideFloats
	TrainTargets any // required: array<f32>, len >= numSamples * 3 (linear HDR target RGB)
}

// Validate checks required training buffer handles.
func (b NRCTrainBindings) Validate() error {
	if b.TrainQueries == nil {
		return fmt.Errorf("webgpu nrc: TrainQueries buffer is nil")
	}
	if b.TrainTargets == nil {
		return fmt.Errorf("webgpu nrc: TrainTargets buffer is nil")
	}
	return nil
}

// NRCUniforms mirrors WGSL struct NRCUniforms (128 bytes, 16-byte aligned).
type NRCUniforms struct {
	NumQueries  uint32
	NumTrain    uint32
	HiddenDim   uint32
	NumLayers   uint32
	FreqBands   uint32
	InputDim    uint32
	QueryStride uint32
	OutStride   uint32
	ActMode     uint32
	OutActMode  uint32
	ParamCount  uint32
	LR          float32
	GradClip    float32
	Beta1       float32
	Beta2       float32
	BiasCorr1   float32
	BiasCorr2   float32
	AdamEps     float32
	Offsets     nrc.WeightOffsets
}

// BuildNRCUniforms constructs a validated NRCUniforms for query and/or online train dispatches.
func BuildNRCUniforms(cfg nrc.Config, offs nrc.WeightOffsets, numQueries, numTrain, outStride uint32, lr float32, adamStep int) NRCUniforms {
	if outStride == 0 {
		outStride = 4
	}
	if lr <= 0 {
		lr = cfg.LearningRate
	}
	var actMode uint32
	if cfg.Activation == nrc.ActivationGELU {
		actMode = 1
	}
	var outActMode uint32
	if cfg.OutputAct == nrc.OutputActReLU {
		outActMode = 1
	}
	step := adamStep
	if step < 1 {
		step = 1
	}
	bc1 := float32(1.0 - math.Pow(float64(nrc.DefaultAdamBeta1), float64(step)))
	bc2 := float32(1.0 - math.Pow(float64(nrc.DefaultAdamBeta2), float64(step)))
	return NRCUniforms{
		NumQueries:  numQueries,
		NumTrain:    numTrain,
		HiddenDim:   uint32(cfg.HiddenDim),
		NumLayers:   uint32(cfg.NumLayers),
		FreqBands:   uint32(cfg.FreqBands),
		InputDim:    uint32(cfg.InputDim),
		QueryStride: NRCQueryStrideFloats,
		OutStride:   outStride,
		ActMode:     actMode,
		OutActMode:  outActMode,
		ParamCount:  offs.TotalElements,
		LR:          lr,
		GradClip:    cfg.EffectiveGradClip(),
		Beta1:       nrc.DefaultAdamBeta1,
		Beta2:       nrc.DefaultAdamBeta2,
		BiasCorr1:   bc1,
		BiasCorr2:   bc2,
		AdamEps:     nrc.DefaultAdamEps,
		Offsets:     offs,
	}
}

// PackBytes encodes u into the exact 128-byte little-endian WGSL uniform layout.
func (u NRCUniforms) PackBytes() [NRCUniformBytes]byte {
	var out [NRCUniformBytes]byte
	u.WriteBytes(out[:])
	return out
}

// WriteBytes writes u into dst (len >= NRCUniformBytes) with zero heap allocations.
func (u NRCUniforms) WriteBytes(dst []byte) {
	putU := func(slot int, v uint32) { binary.LittleEndian.PutUint32(dst[slot*4:], v) }
	putF := func(slot int, v float32) { binary.LittleEndian.PutUint32(dst[slot*4:], math.Float32bits(v)) }

	putU(0, u.NumQueries)
	putU(1, u.NumTrain)
	putU(2, u.HiddenDim)
	putU(3, u.NumLayers)
	putU(4, u.FreqBands)
	putU(5, u.InputDim)
	putU(6, u.QueryStride)
	putU(7, u.OutStride)
	putU(8, u.ActMode)
	putU(9, u.OutActMode)
	putU(10, u.ParamCount)
	putU(11, 0)
	putF(12, u.LR)
	putF(13, u.GradClip)
	putF(14, u.Beta1)
	putF(15, u.Beta2)
	putF(16, u.BiasCorr1)
	putF(17, u.BiasCorr2)
	putF(18, u.AdamEps)
	putU(19, 0)
	putU(20, u.Offsets.HiddenW[0])
	putU(21, u.Offsets.HiddenB[0])
	putU(22, u.Offsets.HiddenW[1])
	putU(23, u.Offsets.HiddenB[1])
	putU(24, u.Offsets.HiddenW[2])
	putU(25, u.Offsets.HiddenB[2])
	putU(26, u.Offsets.HiddenW[3])
	putU(27, u.Offsets.HiddenB[3])
	putU(28, u.Offsets.OutW)
	putU(29, u.Offsets.OutB)
	putU(30, 0)
	putU(31, 0)
}

// NRCDispatchEntry describes one NRC compute dispatch.
type NRCDispatchEntry struct {
	Entry      string
	Workgroups [3]uint32
}

// NRCDispatchPlan describes the ordered compute dispatches for query or online train.
type NRCDispatchPlan struct {
	Count      uint32
	Dispatches []NRCDispatchEntry
}

// NRCScratchLayout reports persistent GPU memory owned by NRCResidentSession.
type NRCScratchLayout struct {
	WeightsBytes     uint64
	AdamMBytes       uint64
	AdamVBytes       uint64
	UniformBytes     uint64
	TrainActsBytes   uint64
	TrainDeltasBytes uint64
}

// TotalBytes returns the combined GPU allocation owned by NRCResidentSession.
func (l NRCScratchLayout) TotalBytes() uint64 {
	return l.WeightsBytes + l.AdamMBytes + l.AdamVBytes +
		l.UniformBytes + l.TrainActsBytes + l.TrainDeltasBytes
}

// ComputeNRCQueryDispatchPlan computes workgroup bounds for nrc_query_radiance.
func ComputeNRCQueryDispatchPlan(numQueries uint32) (NRCDispatchPlan, error) {
	if numQueries == 0 || numQueries > NRCMaxQueries {
		return NRCDispatchPlan{}, fmt.Errorf("webgpu nrc: numQueries %d must be in [1, %d]", numQueries, NRCMaxQueries)
	}
	return NRCDispatchPlan{
		Count: numQueries,
		Dispatches: []NRCDispatchEntry{
			{Entry: "nrc_query_radiance", Workgroups: [3]uint32{ceilDivU32(numQueries, 64), 1, 1}},
		},
	}, nil
}

// ComputeNRCTrainDispatchPlan computes workgroup bounds for online backprop + Adam update.
func ComputeNRCTrainDispatchPlan(cfg nrc.Config, numSamples uint32) (NRCDispatchPlan, error) {
	if err := cfg.Validate(); err != nil {
		return NRCDispatchPlan{}, err
	}
	if numSamples == 0 || numSamples > NRCMaxQueries {
		return NRCDispatchPlan{}, fmt.Errorf("webgpu nrc: numSamples %d must be in [1, %d]", numSamples, NRCMaxQueries)
	}
	paramWG := ceilDivU32(uint32(cfg.ParamCount()), 64)
	return NRCDispatchPlan{
		Count: numSamples,
		Dispatches: []NRCDispatchEntry{
			{Entry: "nrc_train_forward_backward", Workgroups: [3]uint32{ceilDivU32(numSamples, 64), 1, 1}},
			{Entry: "nrc_train_adam_update", Workgroups: [3]uint32{paramWG, 1, 1}},
		},
	}, nil
}

// ComputeNRCScratchLayout computes GPU buffer sizes for NRCResidentSession.
func ComputeNRCScratchLayout(cfg nrc.Config, maxTrainSamples uint32) (NRCScratchLayout, error) {
	if err := cfg.Validate(); err != nil {
		return NRCScratchLayout{}, err
	}
	paramBytes := uint64(cfg.ParamCount()) * 4
	trainSamples := uint64(maxTrainSamples)
	if trainSamples == 0 {
		trainSamples = 1
	}
	return NRCScratchLayout{
		WeightsBytes:     paramBytes,
		AdamMBytes:       paramBytes,
		AdamVBytes:       paramBytes,
		UniformBytes:     2 * NRCUniformBytes, // separate query + train uniform buffers
		TrainActsBytes:   trainSamples * uint64(NRCTrainActStrideFloats) * 4,
		TrainDeltasBytes: trainSamples * uint64(NRCTrainDeltaStrideFloats) * 4,
	}, nil
}

// NRCResidentSession holds resident NRC MLP weights, Adam moment buffers,
// compiled WGSL compute pipelines, and cached bind groups for zero-readback
// batched radiance queries and online GPU learning on GoSX's shared GPUDevice.
type NRCResidentSession struct {
	cfg             nrc.Config
	offsets         nrc.WeightOffsets
	maxQueries      uint32
	maxTrainSamples uint32
	scratchLayout   NRCScratchLayout
	adamStep        int
	lastNumQueries  uint32
	lastOutStride   uint32
	closed          bool
	gpu             nrcGPUResources
}

// NewNRCResidentSession on Backend creates a resident NRC session adopting the
// backend's external GPUDevice (SetExternalDevice) or requesting a browser device.
func (b *Backend) NewNRCResidentSession(ctx context.Context, weights *nrc.Weights, maxQueries, maxTrainSamples uint32) (*NRCResidentSession, error) {
	if b == nil {
		return nil, fmt.Errorf("webgpu nrc: nil backend")
	}
	b.mu.Lock()
	ext := b.externalDevice
	b.mu.Unlock()
	return NewNRCResidentSession(ctx, ext, weights, maxQueries, maxTrainSamples)
}

// NewNRCResidentSession uploads NRC weights once, compiles all 3 WGSL pipelines
// once, and allocates persistent online-learning scratch buffers.
func NewNRCResidentSession(ctx context.Context, externalDevice any, weights *nrc.Weights, maxQueries, maxTrainSamples uint32) (*NRCResidentSession, error) {
	if weights == nil {
		return nil, fmt.Errorf("webgpu nrc: nil weights")
	}
	if maxQueries == 0 || maxQueries > NRCMaxQueries {
		return nil, fmt.Errorf("webgpu nrc: maxQueries %d must be in [1, %d]", maxQueries, NRCMaxQueries)
	}
	if maxTrainSamples > NRCMaxQueries {
		return nil, fmt.Errorf("webgpu nrc: maxTrainSamples %d exceeds %d", maxTrainSamples, NRCMaxQueries)
	}
	flat, offs, err := weights.PackFlatWeights()
	if err != nil {
		return nil, err
	}
	layout, err := ComputeNRCScratchLayout(weights.Config, maxTrainSamples)
	if err != nil {
		return nil, err
	}
	s := &NRCResidentSession{
		cfg:             weights.Config,
		offsets:         offs,
		maxQueries:      maxQueries,
		maxTrainSamples: maxTrainSamples,
		scratchLayout:   layout,
	}
	if err := s.initGPU(ctx, externalDevice, flat); err != nil {
		return nil, err
	}
	return s, nil
}

// Config returns the NRC configuration bound to this session.
func (s *NRCResidentSession) Config() nrc.Config { return s.cfg }

// WeightOffsets returns the float32 layer offsets inside the resident GPU weight buffer.
func (s *NRCResidentSession) WeightOffsets() nrc.WeightOffsets { return s.offsets }

// MaxQueries returns the configured query capacity.
func (s *NRCResidentSession) MaxQueries() uint32 { return s.maxQueries }

// MaxTrainSamples returns the configured online training batch capacity.
func (s *NRCResidentSession) MaxTrainSamples() uint32 { return s.maxTrainSamples }

// AdamStep returns the number of GPU online training steps recorded on this session.
func (s *NRCResidentSession) AdamStep() int { return s.adamStep }

// ScratchLayout returns persistent GPU memory byte counts owned by this session.
func (s *NRCResidentSession) ScratchLayout() NRCScratchLayout { return s.scratchLayout }

// QueryDispatchPlan returns the compute dispatch plan for numQueries.
func (s *NRCResidentSession) QueryDispatchPlan(numQueries uint32) (NRCDispatchPlan, error) {
	if s == nil {
		return NRCDispatchPlan{}, fmt.Errorf("webgpu nrc: nil session")
	}
	if numQueries == 0 || numQueries > s.maxQueries {
		return NRCDispatchPlan{}, fmt.Errorf("webgpu nrc: numQueries %d out of range [1, %d]", numQueries, s.maxQueries)
	}
	return ComputeNRCQueryDispatchPlan(numQueries)
}

// TrainDispatchPlan returns the online training dispatch plan for numSamples.
func (s *NRCResidentSession) TrainDispatchPlan(numSamples uint32) (NRCDispatchPlan, error) {
	if s == nil {
		return NRCDispatchPlan{}, fmt.Errorf("webgpu nrc: nil session")
	}
	if numSamples == 0 || numSamples > s.maxTrainSamples {
		return NRCDispatchPlan{}, fmt.Errorf("webgpu nrc: numSamples %d out of range [1, %d]", numSamples, s.maxTrainSamples)
	}
	return ComputeNRCTrainDispatchPlan(s.cfg, numSamples)
}
