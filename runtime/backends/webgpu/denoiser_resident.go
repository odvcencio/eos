package webgpu

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"

	"m31labs.dev/eos/runtime/imagerestore"
)

// DenoiserMode selects between the 3-channel RGB denoiser (eos-tiny-denoiser-w4-v1)
// and the 13-channel temporal G-Buffer path-tracer/GI denoiser (eos-gbuf-denoiser-w4-v1).
type DenoiserMode string

const (
	// DenoiserModeRGB runs Eos's exact 6-conv 3->16->16->16->16->3 Q4+FP16 RGB denoiser.
	DenoiserModeRGB DenoiserMode = imagerestore.ModelName
	// DenoiserModeGBuffer runs the 13-channel temporal G-Buffer GI/path-tracer variant
	// (noisyRGB(3) + albedo(3) + normal(3) + depth(1) + reprojected prevRGB(3)) with
	// motion-vector reprojection and 3x3 YCoCg variance clamping.
	DenoiserModeGBuffer DenoiserMode = "eos-gbuf-denoiser-w4-v1"
)

// DenoiserConfig configures a resident WebGPU denoiser session.
type DenoiserConfig struct {
	Mode              DenoiserMode
	MaxWidth          uint32
	MaxHeight         uint32
	InputPixelStride  uint32  // 3 (RGB) or 4 (RGBA/HDR4F); default 3
	OutputPixelStride uint32  // 3 (RGB) or 4 (RGBA/HDR4F); default 3
	GBufferStride     uint32  // >= 7 floats/pixel (albedo[3], normal[3], depth[1]); default 8
	VelocityStride    uint32  // >= 3 floats/pixel (uv_offset[2], reactive[1]); default 4
	Strength          float32 // residual blend strength in [0, 1]; default 1.0
	TemporalAlpha     float32 // history blend in [0, 0.95]; default 0 for RGB, 0.85 for GBuffer
	VarianceGamma     float32 // 3x3 YCoCg variance clamp radius; default 1.25
	DepthThreshold    float32 // relative depth disocclusion threshold; default 0.05
	NormalThreshold   float32 // dot(curr_n, prev_n) disocclusion threshold; default 0.85
	ReactiveScale     float32 // multiplier on velocity.b reactive mask; default 1.0
	ClampMode         uint32  // DenoiserClampNone/SRGB/HDR
	ActivationMode    uint32  // DenoiserActSiLU/ReLU/LeakyReLU
	LogHDR            bool    // log(1+x) domain for high dynamic range GI
	Q4ZeroPoint       float32 // default 8.0 matching imagerestore offset-binary Q4
}

// DefaultDenoiserConfig returns a validated config for eos-tiny-denoiser-w4-v1 RGB mode.
func DefaultDenoiserConfig(maxWidth, maxHeight uint32) DenoiserConfig {
	return DenoiserConfig{
		Mode:              DenoiserModeRGB,
		MaxWidth:          maxWidth,
		MaxHeight:         maxHeight,
		InputPixelStride:  3,
		OutputPixelStride: 3,
		GBufferStride:     8,
		VelocityStride:    4,
		Strength:          1.0,
		TemporalAlpha:     0.0,
		VarianceGamma:     1.25,
		DepthThreshold:    0.05,
		NormalThreshold:   0.85,
		ReactiveScale:     1.0,
		ClampMode:         DenoiserClampSRGB,
		ActivationMode:    DenoiserActSiLU,
		LogHDR:            false,
		Q4ZeroPoint:       DefaultDenoiserQ4ZeroPoint,
	}
}

// DefaultGBufferDenoiserConfig returns a validated config for eos-gbuf-denoiser-w4-v1
// temporal HDR path-tracing / GI denoising in GoSX PhaseBeforePostFX.
func DefaultGBufferDenoiserConfig(maxWidth, maxHeight uint32) DenoiserConfig {
	return DenoiserConfig{
		Mode:              DenoiserModeGBuffer,
		MaxWidth:          maxWidth,
		MaxHeight:         maxHeight,
		InputPixelStride:  4,
		OutputPixelStride: 4,
		GBufferStride:     8,
		VelocityStride:    4,
		Strength:          1.0,
		TemporalAlpha:     0.85,
		VarianceGamma:     1.25,
		DepthThreshold:    0.05,
		NormalThreshold:   0.85,
		ReactiveScale:     1.0,
		ClampMode:         DenoiserClampHDR,
		ActivationMode:    DenoiserActSiLU,
		LogHDR:            true,
		Q4ZeroPoint:       DefaultDenoiserQ4ZeroPoint,
	}
}

func (c DenoiserConfig) withDefaults() DenoiserConfig {
	if c.Mode == "" {
		c.Mode = DenoiserModeRGB
	}
	if c.InputPixelStride == 0 {
		if c.Mode == DenoiserModeGBuffer {
			c.InputPixelStride = 4
		} else {
			c.InputPixelStride = 3
		}
	}
	if c.OutputPixelStride == 0 {
		c.OutputPixelStride = c.InputPixelStride
	}
	if c.GBufferStride == 0 {
		c.GBufferStride = 8
	}
	if c.VelocityStride == 0 {
		c.VelocityStride = 4
	}
	if c.Strength == 0 {
		c.Strength = 1.0
	}
	if c.VarianceGamma == 0 {
		c.VarianceGamma = 1.25
	}
	if c.DepthThreshold == 0 {
		c.DepthThreshold = 0.05
	}
	if c.NormalThreshold == 0 {
		c.NormalThreshold = 0.85
	}
	if c.ReactiveScale == 0 {
		c.ReactiveScale = 1.0
	}
	if c.Q4ZeroPoint == 0 {
		c.Q4ZeroPoint = DefaultDenoiserQ4ZeroPoint
	}
	return c
}

// Validate checks bounds and consistency of c.
func (c DenoiserConfig) Validate() error {
	c = c.withDefaults()
	if c.Mode != DenoiserModeRGB && c.Mode != DenoiserModeGBuffer {
		return fmt.Errorf("webgpu denoiser: unsupported mode %q", c.Mode)
	}
	if c.MaxWidth == 0 || c.MaxHeight == 0 || c.MaxWidth > 8192 || c.MaxHeight > 8192 {
		return fmt.Errorf("webgpu denoiser: max dimensions %dx%d must be in [1, 8192]", c.MaxWidth, c.MaxHeight)
	}
	if c.InputPixelStride < 3 || c.InputPixelStride > 4 {
		return fmt.Errorf("webgpu denoiser: InputPixelStride %d must be 3 or 4", c.InputPixelStride)
	}
	if c.OutputPixelStride < 3 || c.OutputPixelStride > 4 {
		return fmt.Errorf("webgpu denoiser: OutputPixelStride %d must be 3 or 4", c.OutputPixelStride)
	}
	if c.GBufferStride < 7 {
		return fmt.Errorf("webgpu denoiser: GBufferStride %d must be >= 7", c.GBufferStride)
	}
	if c.VelocityStride < 3 {
		return fmt.Errorf("webgpu denoiser: VelocityStride %d must be >= 3", c.VelocityStride)
	}
	if c.Strength < 0 || c.Strength > 1 || math.IsNaN(float64(c.Strength)) {
		return fmt.Errorf("webgpu denoiser: Strength %v must be in [0, 1]", c.Strength)
	}
	if c.TemporalAlpha < 0 || c.TemporalAlpha > 0.95 || math.IsNaN(float64(c.TemporalAlpha)) {
		return fmt.Errorf("webgpu denoiser: TemporalAlpha %v must be in [0, 0.95]", c.TemporalAlpha)
	}
	if c.ClampMode > DenoiserClampHDR {
		return fmt.Errorf("webgpu denoiser: ClampMode %d out of range [0, 2]", c.ClampMode)
	}
	if c.ActivationMode > DenoiserActLeakyReLU {
		return fmt.Errorf("webgpu denoiser: ActivationMode %d out of range [0, 2]", c.ActivationMode)
	}
	return nil
}

// InputChannels returns 3 for RGB mode or 13 for G-Buffer mode.
func (c DenoiserConfig) InputChannels() uint32 {
	if c.Mode == DenoiserModeGBuffer {
		return DenoiserGBufferInputChannels
	}
	return DenoiserRGBInputChannels
}

// TemporalEnabled reports whether temporal motion-vector reprojection runs before the stem.
func (c DenoiserConfig) TemporalEnabled() bool {
	return c.Mode == DenoiserModeGBuffer || c.TemporalAlpha > 0
}

// DenoiserBindings holds caller-owned WebGPU GPUBuffer handles bound directly by
// DenoiserResidentSession with zero copies and zero CPU readback.
type DenoiserBindings struct {
	NoisyRGB any // required: array<f32>, len >= width*height*InputPixelStride
	OutHDR   any // required: array<f32>, len >= width*height*OutputPixelStride

	// Temporal / G-Buffer inputs (required when Mode == DenoiserModeGBuffer or TemporalAlpha > 0):
	PrevHDR  any // previous frame denoised HDR array<f32>
	Velocity any // motion vectors: rg = uv offset, b = reactive mask
	CurrGBuf any // current frame G-Buffer: albedo(3), normal(3), depth(1)
	PrevGBuf any // previous frame G-Buffer: albedo(3), normal(3), depth(1)

	// HasPrevFrame should be false on frame 0 / camera cuts to flush temporal history cleanly.
	HasPrevFrame bool
}

// Validate checks that required buffers for cfg are non-nil.
func (b DenoiserBindings) Validate(cfg DenoiserConfig) error {
	if b.NoisyRGB == nil {
		return fmt.Errorf("webgpu denoiser: NoisyRGB buffer is nil")
	}
	if b.OutHDR == nil {
		return fmt.Errorf("webgpu denoiser: OutHDR buffer is nil")
	}
	if cfg.TemporalEnabled() {
		if b.PrevHDR == nil {
			return fmt.Errorf("webgpu denoiser: PrevHDR buffer is nil in temporal/G-Buffer mode")
		}
		if b.Velocity == nil {
			return fmt.Errorf("webgpu denoiser: Velocity buffer is nil in temporal/G-Buffer mode")
		}
		if b.CurrGBuf == nil {
			return fmt.Errorf("webgpu denoiser: CurrGBuf buffer is nil in temporal/G-Buffer mode")
		}
		if b.PrevGBuf == nil {
			return fmt.Errorf("webgpu denoiser: PrevGBuf buffer is nil in temporal/G-Buffer mode")
		}
	}
	return nil
}

// PackedDenoiserWeights holds GPU-ready packed FP16, Q4, and FP32-scale buffers
// extracted directly from a sealed *imagerestore.Model (or G-Buffer model).
type PackedDenoiserWeights struct {
	InputChannels uint32
	WeightsF16U32 []uint32  // packed little-endian FP16: stem.w, stem.b, body[0..3].b, head.w, head.b
	WeightsQ4U32  []uint32  // packed little-endian offset-binary Q4: down1.w, down2.w, body.w, up.w (4 x 288 u32)
	ScalesF32     []float32 // 4 x 16 FP32 per-output-channel scales

	StemWeightF16Off uint32
	StemBiasF16Off   uint32
	BodyBiasF16Off   [4]uint32
	BodyWeightQ4Off  [4]uint32 // u32 word offsets into WeightsQ4U32
	BodyScaleOff     [4]uint32 // f32 element offsets into ScalesF32
	HeadWeightF16Off uint32
	HeadBiasF16Off   uint32
}

// TotalBytes returns the combined GPU weight footprint in bytes.
func (p PackedDenoiserWeights) TotalBytes() uint64 {
	return uint64(len(p.WeightsF16U32))*4 + uint64(len(p.WeightsQ4U32))*4 + uint64(len(p.ScalesF32))*4
}

// PackDenoiserModelWeights converts a sealed *imagerestore.Model into packed GPU
// storage buffers without re-quantizing or altering Q4 nibble codes. When
// inChannels == 13 (G-Buffer mode), the 3 RGB stem channels are copied into
// input channels [0..2] and channels [3..12] are zero-initialized.
func PackDenoiserModelWeights(model *imagerestore.Model, inChannels uint32) (PackedDenoiserWeights, error) {
	if model == nil {
		return PackedDenoiserWeights{}, fmt.Errorf("webgpu denoiser: nil imagerestore.Model")
	}
	if inChannels == 0 {
		inChannels = DenoiserRGBInputChannels
	}
	if inChannels != DenoiserRGBInputChannels && inChannels != DenoiserGBufferInputChannels {
		return PackedDenoiserWeights{}, fmt.Errorf("webgpu denoiser: unsupported stem inChannels %d (want 3 or 13)", inChannels)
	}

	stemLayer := model.Layer(0)
	headLayer := model.Layer(imagerestore.LayerCount - 1)
	if len(stemLayer.Weight) != 16*3*9*2 || len(stemLayer.Bias) != 16*2 {
		return PackedDenoiserWeights{}, fmt.Errorf("webgpu denoiser: invalid stem tensor lengths")
	}
	if len(headLayer.Weight) != 3*16*9*2 || len(headLayer.Bias) != 3*2 {
		return PackedDenoiserWeights{}, fmt.Errorf("webgpu denoiser: invalid head tensor lengths")
	}

	// Build stem FP16 bytes (expand 3 -> 13 input channels when running in G-Buffer mode).
	var stemWeightBytes []byte
	if inChannels == DenoiserRGBInputChannels {
		stemWeightBytes = append([]byte(nil), stemLayer.Weight...)
	} else {
		stemWeightBytes = make([]byte, 16*int(inChannels)*9*2)
		for oc := 0; oc < 16; oc++ {
			srcOff := oc * 3 * 9 * 2
			dstOff := oc * int(inChannels) * 9 * 2
			copy(stemWeightBytes[dstOff:dstOff+3*9*2], stemLayer.Weight[srcOff:srcOff+3*9*2])
		}
	}

	var f16Bytes []byte
	appendF16 := func(raw []byte) uint32 {
		offHalf := uint32(len(f16Bytes) / 2)
		f16Bytes = append(f16Bytes, raw...)
		return offHalf
	}

	var out PackedDenoiserWeights
	out.InputChannels = inChannels
	out.StemWeightF16Off = appendF16(stemWeightBytes)
	out.StemBiasF16Off = appendF16(stemLayer.Bias)

	out.WeightsQ4U32 = make([]uint32, 0, 4*288)
	out.ScalesF32 = make([]float32, 0, 4*16)

	for b := 0; b < 4; b++ {
		layer := model.Layer(b + 1)
		if len(layer.Weight) != 16*16*9/2 || len(layer.Bias) != 16*2 || len(layer.Scale) != 16*4 {
			return PackedDenoiserWeights{}, fmt.Errorf("webgpu denoiser: invalid body layer %d tensor lengths", b)
		}
		out.BodyBiasF16Off[b] = appendF16(layer.Bias)
		out.BodyWeightQ4Off[b] = uint32(len(out.WeightsQ4U32))
		for i := 0; i < len(layer.Weight); i += 4 {
			out.WeightsQ4U32 = append(out.WeightsQ4U32, binary.LittleEndian.Uint32(layer.Weight[i:]))
		}
		out.BodyScaleOff[b] = uint32(len(out.ScalesF32))
		for i := 0; i < len(layer.Scale); i += 4 {
			out.ScalesF32 = append(out.ScalesF32, math.Float32frombits(binary.LittleEndian.Uint32(layer.Scale[i:])))
		}
	}

	out.HeadWeightF16Off = appendF16(headLayer.Weight)
	out.HeadBiasF16Off = appendF16(headLayer.Bias)
	// Pad FP16 byte stream to 4-byte boundary for u32 storage buffer upload.
	for len(f16Bytes)%4 != 0 {
		f16Bytes = append(f16Bytes, 0)
	}
	out.WeightsF16U32 = make([]uint32, len(f16Bytes)/4)
	for i := range out.WeightsF16U32 {
		out.WeightsF16U32[i] = binary.LittleEndian.Uint32(f16Bytes[i*4:])
	}
	return out, nil
}

// NewZeroIdentityDenoiserModel builds a valid sealed 6,758-byte *imagerestore.Model
// whose weights and biases decode to exact zero (0x88 Q4 codes), making the
// residual network an exact identity mapping on [0, 1] inputs.
func NewZeroIdentityDenoiserModel() (*imagerestore.Model, error) {
	payload := make([]byte, 0, imagerestore.PayloadBytes)
	// stem: [16, 3, 3, 3] F16 + [16] F16
	payload = append(payload, make([]byte, 16*3*9*2+16*2)...)
	// 4 body Q4 layers: [16, 16, 3, 3] Q4 (0x88 = zero) + [16] F16 bias + [16] F32 scale (1.0)
	for range 4 {
		w := make([]byte, 16*16*9/2)
		for i := range w {
			w[i] = 0x88
		}
		payload = append(payload, w...)
		payload = append(payload, make([]byte, 16*2)...)
		for range 16 {
			payload = binary.LittleEndian.AppendUint32(payload, math.Float32bits(1.0))
		}
	}
	// head: [3, 16, 3, 3] F16 + [3] F16
	payload = append(payload, make([]byte, 3*16*9*2+3*2)...)
	sealed, err := imagerestore.Seal(payload)
	if err != nil {
		return nil, err
	}
	// Write to in-memory decode via imagerestore; note imagerestore exposes Read(path).
	// Use a small helper or DecodeSealedBytes if needed; here we seal and keep the bytes.
	return decodeSealedDenoiserBytes(sealed)
}

// DenoiserDispatchEntry describes one compute dispatch in a denoiser frame pass.
type DenoiserDispatchEntry struct {
	Stage      string
	Entry      string
	Workgroups [3]uint32
}

// DenoiserDispatchPlan captures the exact ordered WebGPU dispatches for width x height.
type DenoiserDispatchPlan struct {
	Width      uint32
	Height     uint32
	HalfW      uint32
	HalfH      uint32
	QuarterW   uint32
	QuarterH   uint32
	Dispatches []DenoiserDispatchEntry
}

// DenoiserScratchLayout reports the persistent GPU buffer sizes owned by a session.
type DenoiserScratchLayout struct {
	WeightsF16Bytes uint64
	WeightsQ4Bytes  uint64
	ScalesBytes     uint64
	UniformBytes    uint64
	DetailBufBytes  uint64
	HalfBufBytes    uint64
	QuarterBufBytes uint64
	BodyBufBytes    uint64
	UpOutBufBytes   uint64
	ReprojBufBytes  uint64
}

// TotalBytes returns the combined GPU memory allocated by DenoiserResidentSession.
func (l DenoiserScratchLayout) TotalBytes() uint64 {
	return l.WeightsF16Bytes + l.WeightsQ4Bytes + l.ScalesBytes + l.UniformBytes +
		l.DetailBufBytes + l.HalfBufBytes + l.QuarterBufBytes +
		l.BodyBufBytes + l.UpOutBufBytes + l.ReprojBufBytes
}

// ComputeDenoiserDispatchPlan returns the exact ordered compute dispatches for width x height.
func ComputeDenoiserDispatchPlan(cfg DenoiserConfig, width, height uint32) (DenoiserDispatchPlan, error) {
	cfg = cfg.withDefaults()
	if err := cfg.Validate(); err != nil {
		return DenoiserDispatchPlan{}, err
	}
	if width == 0 || height == 0 || width > cfg.MaxWidth || height > cfg.MaxHeight {
		return DenoiserDispatchPlan{}, fmt.Errorf("webgpu denoiser: dimensions %dx%d out of [1..%d, 1..%d]",
			width, height, cfg.MaxWidth, cfg.MaxHeight)
	}
	halfW, halfH := (width+1)/2, (height+1)/2
	quarterW, quarterH := (halfW+1)/2, (halfH+1)/2

	fullWG := [3]uint32{ceilDivU32(width, 8), ceilDivU32(height, 8), 1}
	halfWG := [3]uint32{ceilDivU32(halfW, 8), ceilDivU32(halfH, 8), 1}
	quarterWG := [3]uint32{ceilDivU32(quarterW, 8), ceilDivU32(quarterH, 8), 1}

	dispatches := make([]DenoiserDispatchEntry, 0, 7)
	if cfg.TemporalEnabled() {
		dispatches = append(dispatches, DenoiserDispatchEntry{
			Stage: "temporal_reproject", Entry: "eos_temporal_reproject", Workgroups: fullWG,
		})
	}
	dispatches = append(dispatches,
		DenoiserDispatchEntry{Stage: "stem", Entry: "eos_denoiser_stem_f16", Workgroups: fullWG},
		DenoiserDispatchEntry{Stage: "down1", Entry: "eos_denoiser_body_q4", Workgroups: halfWG},
		DenoiserDispatchEntry{Stage: "down2", Entry: "eos_denoiser_body_q4", Workgroups: quarterWG},
		DenoiserDispatchEntry{Stage: "body", Entry: "eos_denoiser_body_q4", Workgroups: quarterWG},
		DenoiserDispatchEntry{Stage: "up", Entry: "eos_denoiser_body_q4", Workgroups: halfWG},
		DenoiserDispatchEntry{Stage: "head", Entry: "eos_denoiser_head_f16", Workgroups: fullWG},
	)
	return DenoiserDispatchPlan{
		Width:      width,
		Height:     height,
		HalfW:      halfW,
		HalfH:      halfH,
		QuarterW:   quarterW,
		QuarterH:   quarterH,
		Dispatches: dispatches,
	}, nil
}

// ComputeDenoiserScratchLayout computes persistent GPU memory sizes for a session.
func ComputeDenoiserScratchLayout(cfg DenoiserConfig, packed PackedDenoiserWeights) (DenoiserScratchLayout, error) {
	cfg = cfg.withDefaults()
	if err := cfg.Validate(); err != nil {
		return DenoiserScratchLayout{}, err
	}
	w, h := uint64(cfg.MaxWidth), uint64(cfg.MaxHeight)
	halfW, halfH := (w+1)/2, (h+1)/2
	quarterW, quarterH := (halfW+1)/2, (halfH+1)/2
	chBytes := uint64(DenoiserHiddenChannels) * 4

	reprojBytes := uint64(16) // minimal placeholder buffer when temporal is disabled
	if cfg.TemporalEnabled() {
		reprojBytes = w * h * 4 * 4 // 4 floats (RGB + confidence) per pixel
	}

	return DenoiserScratchLayout{
		WeightsF16Bytes: uint64(len(packed.WeightsF16U32)) * 4,
		WeightsQ4Bytes:  uint64(len(packed.WeightsQ4U32)) * 4,
		ScalesBytes:     uint64(len(packed.ScalesF32)) * 4,
		UniformBytes:    DenoiserStemUniformBytes + 4*DenoiserBodyUniformBytes + DenoiserHeadUniformBytes + DenoiserTemporalUniformBytes,
		DetailBufBytes:  w * h * chBytes,
		HalfBufBytes:    halfW * halfH * chBytes,
		QuarterBufBytes: quarterW * quarterH * chBytes,
		BodyBufBytes:    quarterW * quarterH * chBytes,
		UpOutBufBytes:   halfW * halfH * chBytes,
		ReprojBufBytes:  reprojBytes,
	}, nil
}

// DenoiserFrameUniforms holds pre-packed uniform byte arrays for all 7 stages
// with zero heap allocations per frame.
type DenoiserFrameUniforms struct {
	Temporal [DenoiserTemporalUniformBytes]byte
	Stem     [DenoiserStemUniformBytes]byte
	Body     [4][DenoiserBodyUniformBytes]byte
	Head     [DenoiserHeadUniformBytes]byte
}

// PackDenoiserFrameUniforms encodes all denoiser uniform structs for width x height
// with zero allocations.
func PackDenoiserFrameUniforms(dst *DenoiserFrameUniforms, cfg DenoiserConfig, packed PackedDenoiserWeights, width, height uint32, hasPrevFrame bool) {
	cfg = cfg.withDefaults()
	halfW, halfH := (width+1)/2, (height+1)/2
	quarterW, quarterH := (halfW+1)/2, (halfH+1)/2

	putU := func(b []byte, slot int, v uint32) {
		binary.LittleEndian.PutUint32(b[slot*4:], v)
	}
	putF := func(b []byte, slot int, v float32) {
		binary.LittleEndian.PutUint32(b[slot*4:], math.Float32bits(v))
	}
	clearBytes := func(b []byte) {
		for i := range b {
			b[i] = 0
		}
	}

	var logHDRFlag uint32
	if cfg.LogHDR {
		logHDRFlag = 1
	}

	// 1. Temporal reproject uniforms
	clearBytes(dst.Temporal[:])
	var tFlags uint32
	if cfg.Mode == DenoiserModeGBuffer {
		tFlags |= 1 // enable G-Buffer depth/normal disocclusion test
	}
	if hasPrevFrame {
		tFlags |= 2
	}
	putU(dst.Temporal[:], 0, width)
	putU(dst.Temporal[:], 1, height)
	putU(dst.Temporal[:], 2, cfg.InputPixelStride)
	putU(dst.Temporal[:], 3, cfg.OutputPixelStride)
	putU(dst.Temporal[:], 4, cfg.VelocityStride)
	putU(dst.Temporal[:], 5, cfg.GBufferStride)
	putU(dst.Temporal[:], 6, 4) // reproj_out is always 4 floats/pixel (rgb + conf)
	putU(dst.Temporal[:], 7, tFlags)
	putF(dst.Temporal[:], 8, cfg.VarianceGamma)
	putF(dst.Temporal[:], 9, cfg.DepthThreshold)
	putF(dst.Temporal[:], 10, cfg.NormalThreshold)
	putF(dst.Temporal[:], 11, cfg.ReactiveScale)

	// 2. Stem uniforms
	clearBytes(dst.Stem[:])
	putU(dst.Stem[:], 0, width)
	putU(dst.Stem[:], 1, height)
	putU(dst.Stem[:], 2, packed.InputChannels)
	putU(dst.Stem[:], 3, cfg.InputPixelStride)
	putU(dst.Stem[:], 4, cfg.GBufferStride)
	putU(dst.Stem[:], 5, 4)
	putU(dst.Stem[:], 6, packed.StemWeightF16Off)
	putU(dst.Stem[:], 7, packed.StemBiasF16Off)
	putU(dst.Stem[:], 8, cfg.ActivationMode)
	putU(dst.Stem[:], 9, logHDRFlag)
	putF(dst.Stem[:], 10, 1.0)

	// 3. Four Q4 body stages: down1, down2, body, up
	type bodySpec struct {
		inW, inH, outW, outH uint32
		stride, upsample     uint32
		addSkip              uint32
	}
	specs := [4]bodySpec{
		{width, height, halfW, halfH, 2, 0, 0},          // down1
		{halfW, halfH, quarterW, quarterH, 2, 0, 0},     // down2
		{quarterW, quarterH, quarterW, quarterH, 1, 0, 0}, // body
		{quarterW, quarterH, halfW, halfH, 1, 1, 1},     // up + residual skip from half
	}
	for i, sp := range specs {
		clearBytes(dst.Body[i][:])
		putU(dst.Body[i][:], 0, sp.inW)
		putU(dst.Body[i][:], 1, sp.inH)
		putU(dst.Body[i][:], 2, sp.outW)
		putU(dst.Body[i][:], 3, sp.outH)
		putU(dst.Body[i][:], 4, sp.stride)
		putU(dst.Body[i][:], 5, sp.upsample)
		putU(dst.Body[i][:], 6, sp.addSkip)
		putU(dst.Body[i][:], 7, cfg.ActivationMode)
		putU(dst.Body[i][:], 8, packed.BodyWeightQ4Off[i])
		putU(dst.Body[i][:], 9, packed.BodyBiasF16Off[i])
		putU(dst.Body[i][:], 10, packed.BodyScaleOff[i])
		putF(dst.Body[i][:], 11, cfg.Q4ZeroPoint)
	}

	// 4. Head uniforms
	clearBytes(dst.Head[:])
	putU(dst.Head[:], 0, width)
	putU(dst.Head[:], 1, height)
	putU(dst.Head[:], 2, halfW)
	putU(dst.Head[:], 3, halfH)
	putU(dst.Head[:], 4, 1) // use_skip = 1 (detail + upsample(upOut))
	putU(dst.Head[:], 5, cfg.InputPixelStride)
	putU(dst.Head[:], 6, cfg.OutputPixelStride)
	putU(dst.Head[:], 7, 4)
	putU(dst.Head[:], 8, packed.HeadWeightF16Off)
	putU(dst.Head[:], 9, packed.HeadBiasF16Off)
	putU(dst.Head[:], 10, cfg.ClampMode)
	putU(dst.Head[:], 11, logHDRFlag)
	putF(dst.Head[:], 12, cfg.Strength)
	temporalAlpha := cfg.TemporalAlpha
	if !hasPrevFrame {
		temporalAlpha = 0
	}
	putF(dst.Head[:], 13, temporalAlpha)
	putF(dst.Head[:], 14, 1.0)
}

// DenoiserResidentSession holds pre-uploaded Q4/FP16 denoiser weights, compiled
// WGSL pipelines, and reusable GPU scratch buffers for zero-readback denoising
// recorded onto GoSX's shared GPUCommandEncoder (PhaseBeforePostFX).
type DenoiserResidentSession struct {
	cfg           DenoiserConfig
	packed        PackedDenoiserWeights
	scratchLayout DenoiserScratchLayout
	lastW         uint32
	lastH         uint32
	lastHasPrev   bool
	uniformsValid bool
	closed        bool
	gpu           denoiserGPUResources
}

// NewDenoiserResidentSession on Backend creates a resident denoiser session using
// the backend's adopted external GPUDevice (SetExternalDevice) or a browser WebGPU device.
func (b *Backend) NewDenoiserResidentSession(ctx context.Context, model *imagerestore.Model, cfg DenoiserConfig) (*DenoiserResidentSession, error) {
	if b == nil {
		return nil, fmt.Errorf("webgpu denoiser: nil backend")
	}
	b.mu.Lock()
	ext := b.externalDevice
	b.mu.Unlock()
	return NewDenoiserResidentSession(ctx, ext, model, cfg)
}

// NewDenoiserResidentSession uploads packed Q4+FP16 denoiser weights once,
// compiles all 4 WGSL compute pipelines once, and allocates persistent
// multi-scale activation buffers for up to cfg.MaxWidth x cfg.MaxHeight.
func NewDenoiserResidentSession(ctx context.Context, externalDevice any, model *imagerestore.Model, cfg DenoiserConfig) (*DenoiserResidentSession, error) {
	cfg = cfg.withDefaults()
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	packed, err := PackDenoiserModelWeights(model, cfg.InputChannels())
	if err != nil {
		return nil, err
	}
	layout, err := ComputeDenoiserScratchLayout(cfg, packed)
	if err != nil {
		return nil, err
	}
	s := &DenoiserResidentSession{
		cfg:           cfg,
		packed:        packed,
		scratchLayout: layout,
	}
	if err := s.initGPU(ctx, externalDevice); err != nil {
		return nil, err
	}
	return s, nil
}

// Config returns the validated DenoiserConfig bound to this session.
func (s *DenoiserResidentSession) Config() DenoiserConfig { return s.cfg }

// PackedWeights returns the packed GPU weight metadata for this session.
func (s *DenoiserResidentSession) PackedWeights() PackedDenoiserWeights { return s.packed }

// ScratchLayout returns the byte sizes of all GPU buffers owned by this session.
func (s *DenoiserResidentSession) ScratchLayout() DenoiserScratchLayout { return s.scratchLayout }

// DispatchPlan returns the ordered compute dispatches for width x height.
func (s *DenoiserResidentSession) DispatchPlan(width, height uint32) (DenoiserDispatchPlan, error) {
	if s == nil {
		return DenoiserDispatchPlan{}, fmt.Errorf("webgpu denoiser: nil session")
	}
	return ComputeDenoiserDispatchPlan(s.cfg, width, height)
}

// DenoiseCPU executes Eos's exact 6-convolution Q4+FP16 denoiser on CPU using
// the identical packed FP16/Q4 weight representation uploaded to WebGPU.
// Input rgb is interleaved float32 [y, x, c] of length w*h*3 (values typically
// in [0, 1]), returning clamped [0, 1] denoised interleaved RGB of length w*h*3.
func DenoiseCPU(model *imagerestore.Model, rgb []float32, w, h int) []float32 {
	if model == nil || w <= 0 || h <= 0 || len(rgb) < w*h*3 {
		return nil
	}
	packed, err := PackDenoiserModelWeights(model, DenoiserRGBInputChannels)
	if err != nil {
		return nil
	}

	readF16 := func(halfIdx uint32) float32 {
		word := packed.WeightsF16U32[halfIdx>>1]
		var bits uint16
		if halfIdx&1 == 0 {
			bits = uint16(word & 0xffff)
		} else {
			bits = uint16(word >> 16)
		}
		return denoiserHalfToFloat32(bits)
	}
	readQ4 := func(layer int, wi uint32) float32 {
		oc := wi / 144
		word := packed.WeightsQ4U32[packed.BodyWeightQ4Off[layer]+(wi>>3)]
		q := (word >> ((wi & 7) * 4)) & 15
		return (float32(q) - DefaultDenoiserQ4ZeroPoint) * packed.ScalesF32[packed.BodyScaleOff[layer]+oc]
	}
	silu := func(x float32) float32 {
		xc := float64(x)
		if xc > 20 {
			xc = 20
		} else if xc < -20 {
			xc = -20
		}
		return float32(float64(x) / (1.0 + math.Exp(-xc)))
	}

	halfW, halfH := (w+1)/2, (h+1)/2
	quarterW, quarterH := (halfW+1)/2, (halfH+1)/2

	// 1. Stem: 3 -> 16, stride 1, pad 1, SiLU
	detail := make([]float32, w*h*16)
	var stemW [16 * 3 * 9]float32
	for i := range stemW {
		stemW[i] = readF16(packed.StemWeightF16Off + uint32(i))
	}
	var stemB [16]float32
	for i := range stemB {
		stemB[i] = readF16(packed.StemBiasF16Off + uint32(i))
	}
	for oy := 0; oy < h; oy++ {
		for ox := 0; ox < w; ox++ {
			base := (oy*w + ox) * 16
			for oc := 0; oc < 16; oc++ {
				sum := stemB[oc]
				for ky := 0; ky < 3; ky++ {
					iy := oy + ky - 1
					if iy < 0 || iy >= h {
						continue
					}
					for kx := 0; kx < 3; kx++ {
						ix := ox + kx - 1
						if ix < 0 || ix >= w {
							continue
						}
						src := (iy*w + ix) * 3
						for ic := 0; ic < 3; ic++ {
							sum += rgb[src+ic] * stemW[((oc*3+ic)*3+ky)*3+kx]
						}
					}
				}
				detail[base+oc] = silu(sum)
			}
		}
	}

	runBodyQ4 := func(layer int, in, skip []float32, inW, inH, outW, outH, stride int, upsample, addSkip bool) []float32 {
		out := make([]float32, outW*outH*16)
		var bw [16 * 16 * 9]float32
		for i := range bw {
			bw[i] = readQ4(layer, uint32(i))
		}
		var bb [16]float32
		for i := range bb {
			bb[i] = readF16(packed.BodyBiasF16Off[layer] + uint32(i))
		}
		boundW, boundH := inW, inH
		if upsample {
			boundW, boundH = outW, outH
		}
		for oy := 0; oy < outH; oy++ {
			for ox := 0; ox < outW; ox++ {
				outBase := (oy*outW + ox) * 16
				for oc := 0; oc < 16; oc++ {
					sum := bb[oc]
					for ky := 0; ky < 3; ky++ {
						y := oy*stride + ky - 1
						if y < 0 || y >= boundH {
							continue
						}
						iy := y
						if upsample {
							iy = y * inH / outH
						}
						for kx := 0; kx < 3; kx++ {
							x := ox*stride + kx - 1
							if x < 0 || x >= boundW {
								continue
							}
							ix := x
							if upsample {
								ix = x * inW / outW
							}
							src := (iy*inW + ix) * 16
							for ic := 0; ic < 16; ic++ {
								sum += in[src+ic] * bw[((oc*16+ic)*3+ky)*3+kx]
							}
						}
					}
					v := silu(sum)
					if addSkip {
						v += skip[outBase+oc]
					}
					out[outBase+oc] = v
				}
			}
		}
		return out
	}

	// 2..5: down1, down2, body, up(+skip)
	half := runBodyQ4(0, detail, nil, w, h, halfW, halfH, 2, false, false)
	quarter := runBodyQ4(1, half, nil, halfW, halfH, quarterW, quarterH, 2, false, false)
	body := runBodyQ4(2, quarter, nil, quarterW, quarterH, quarterW, quarterH, 1, false, false)
	upOut := runBodyQ4(3, body, half, quarterW, quarterH, halfW, halfH, 1, true, true)

	// 6. Head: 16 -> 3 on detail + nearest_upsample(upOut), plus residual rgb clamped to [0, 1]
	var headW [3 * 16 * 9]float32
	for i := range headW {
		headW[i] = readF16(packed.HeadWeightF16Off + uint32(i))
	}
	var headB [3]float32
	for i := range headB {
		headB[i] = readF16(packed.HeadBiasF16Off + uint32(i))
	}

	out := make([]float32, w*h*3)
	for oy := 0; oy < h; oy++ {
		for ox := 0; ox < w; ox++ {
			outBase := (oy*w + ox) * 3
			for oc := 0; oc < 3; oc++ {
				sum := headB[oc]
				for ky := 0; ky < 3; ky++ {
					iy := oy + ky - 1
					if iy < 0 || iy >= h {
						continue
					}
					sy := iy * halfH / h
					for kx := 0; kx < 3; kx++ {
						ix := ox + kx - 1
						if ix < 0 || ix >= w {
							continue
						}
						sx := ix * halfW / w
						dBase := (iy*w + ix) * 16
						sBase := (sy*halfW + sx) * 16
						for ic := 0; ic < 16; ic++ {
							v := detail[dBase+ic] + upOut[sBase+ic]
							sum += v * headW[((oc*16+ic)*3+ky)*3+kx]
						}
					}
				}
				val := rgb[outBase+oc] + sum
				if val < 0 {
					val = 0
				} else if val > 1 {
					val = 1
				}
				out[outBase+oc] = val
			}
		}
	}
	return out
}

func denoiserHalfToFloat32(bits uint16) float32 {
	sign := uint32(bits&0x8000) << 16
	exp := (bits >> 10) & 0x1f
	mant := uint32(bits & 0x03ff)
	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		exp32 := uint32(127 - 15 + 1)
		for mant&0x0400 == 0 {
			mant <<= 1
			exp32--
		}
		mant &= 0x03ff
		return math.Float32frombits(sign | (exp32 << 23) | (mant << 13))
	case 0x1f:
		return math.Float32frombits(sign | 0x7f800000 | (mant << 13))
	default:
		exp32 := uint32(exp) + (127 - 15)
		return math.Float32frombits(sign | (exp32 << 23) | (mant << 13))
	}
}
