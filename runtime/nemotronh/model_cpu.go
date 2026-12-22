package nemotronh

import (
	"encoding/binary"
	"fmt"
	"math"
	"sort"
)

// A product that feeds an add or subtract is wrapped in float32(...): arm64
// would otherwise fuse the two and round differently from amd64.

// Basic scalar activations (FP32).

func SiLU(x float32) float32 {
	return x / (1.0 + float32(math.Exp(float64(-x))))
}

func Sigmoid(x float32) float32 {
	return 1.0 / (1.0 + float32(math.Exp(float64(-x))))
}

func Softplus(x float32) float32 {
	if x > 20.0 {
		return x
	}
	if x < -20.0 {
		return float32(math.Exp(float64(x)))
	}
	return float32(math.Log1p(math.Exp(float64(x))))
}

func ReLU2(x float32) float32 {
	if x <= 0 {
		return 0
	}
	return x * x
}

func clampF32(x, lo, hi float32) float32 {
	if x < lo {
		return lo
	}
	if x > hi {
		return hi
	}
	return x
}

// LinearF32 computes out[t, o] = sum_k x[t, k] * weight[o, k] (+ bias[o] if non-nil).
func LinearF32(x, weight, bias []float32, seqLen, inDim, outDim int, out []float32) {
	for t := 0; t < seqLen; t++ {
		xr := x[t*inDim : (t+1)*inDim]
		or := out[t*outDim : (t+1)*outDim]
		for o := 0; o < outDim; o++ {
			wr := weight[o*inDim : (o+1)*inDim]
			var acc float32
			for k := 0; k < inDim; k++ {
				acc += float32(xr[k] * wr[k])
			}
			if bias != nil {
				acc += bias[o]
			}
			or[o] = acc
		}
	}
}

// =========================================================================
// NemotronHRMSNorm
// =========================================================================

func RMSNormF32(x, weight, out []float32, seqLen, hidden int, eps float32) {
	invH := float32(1.0) / float32(hidden)
	for t := 0; t < seqLen; t++ {
		xr := x[t*hidden : (t+1)*hidden]
		or := out[t*hidden : (t+1)*hidden]
		var sumSq float32
		for i := 0; i < hidden; i++ {
			sumSq += float32(xr[i] * xr[i])
		}
		inv := float32(1.0 / math.Sqrt(float64(float32(sumSq*invH)+eps)))
		for i := 0; i < hidden; i++ {
			or[i] = xr[i] * inv * weight[i]
		}
	}
}

// =========================================================================
// MambaRMSNormGated (norm_before_gate = false)
// Matches HF MambaRMSNormGated: silu(z) * x THEN per-group RMSNorm * weight.
// =========================================================================

func MambaRMSNormGatedF32(x, z, weight, out []float32, seqLen, interSize, groupSize int, eps float32) {
	nGroups := interSize / groupSize
	invG := float32(1.0) / float32(groupSize)
	for t := 0; t < seqLen; t++ {
		base := t * interSize
		for g := 0; g < nGroups; g++ {
			gBase := base + g*groupSize
			var sumSq float32
			for i := 0; i < groupSize; i++ {
				v := x[gBase+i]
				if z != nil {
					v *= SiLU(z[gBase+i])
				}
				out[gBase+i] = v
				sumSq += float32(v * v)
			}
			inv := float32(1.0 / math.Sqrt(float64(float32(sumSq*invG)+eps)))
			wBase := g * groupSize
			for i := 0; i < groupSize; i++ {
				out[gBase+i] = out[gBase+i] * inv * weight[wBase+i]
			}
		}
	}
}

// =========================================================================
// HybridStateCache
// =========================================================================

type MambaLayerState struct {
	LayerIdx  int
	ConvState []float32 // [convDim * convKernel]
	SSMState  []float32 // [numHeads * headDim * ssmStateSize]
}

type AttnLayerKVCache struct {
	LayerIdx int
	IsQ4     bool
	SeqLen   int
	NumKV    int
	HeadDim  int
	// FP16 cache (stored as raw IEEE binary16 uint16 values)
	KFP16 []uint16 // [seqLen * numKV * headDim]
	VFP16 []uint16
	// Q4 cache (symmetric group=16, identical to EOSKV1)
	KCodes  []byte   // [seqLen * numKV * (headDim/2)]
	KScales []uint16 // [seqLen * numKV * (headDim/16)]
	VCodes  []byte
	VScales []uint16
}

func (c *AttnLayerKVCache) Reset() {
	c.SeqLen = 0
	c.KFP16 = c.KFP16[:0]
	c.VFP16 = c.VFP16[:0]
	c.KCodes = c.KCodes[:0]
	c.KScales = c.KScales[:0]
	c.VCodes = c.VCodes[:0]
	c.VScales = c.VScales[:0]
}

func (c *AttnLayerKVCache) AppendToken(k, v []float32) error {
	if len(k) != c.NumKV*c.HeadDim || len(v) != c.NumKV*c.HeadDim {
		return fmt.Errorf("kv cache: expected %d elements, got k=%d v=%d", c.NumKV*c.HeadDim, len(k), len(v))
	}
	if c.IsQ4 {
		codeBytes := c.NumKV * (c.HeadDim / 2)
		scaleElems := c.NumKV * (c.HeadDim / Q4KVGroupSize)
		kc := make([]byte, codeBytes)
		ks := make([]uint16, scaleElems)
		vc := make([]byte, codeBytes)
		vs := make([]uint16, scaleElems)
		if err := QuantizeQ4KVRow(k, kc, ks); err != nil {
			return err
		}
		if err := QuantizeQ4KVRow(v, vc, vs); err != nil {
			return err
		}
		c.KCodes = append(c.KCodes, kc...)
		c.KScales = append(c.KScales, ks...)
		c.VCodes = append(c.VCodes, vc...)
		c.VScales = append(c.VScales, vs...)
	} else {
		for i := range k {
			c.KFP16 = append(c.KFP16, Float32ToHalf(k[i]))
			c.VFP16 = append(c.VFP16, Float32ToHalf(v[i]))
		}
	}
	c.SeqLen++
	return nil
}

func (c *AttnLayerKVCache) ReadKV(pos, kvHead int, kDst, vDst []float32) error {
	if pos < 0 || pos >= c.SeqLen || kvHead < 0 || kvHead >= c.NumKV {
		return fmt.Errorf("kv cache: out of bounds pos=%d/%d kv=%d/%d", pos, c.SeqLen, kvHead, c.NumKV)
	}
	if c.IsQ4 {
		cRow := c.NumKV * (c.HeadDim / 2)
		sRow := c.NumKV * (c.HeadDim / Q4KVGroupSize)
		cOff := pos*cRow + kvHead*(c.HeadDim/2)
		sOff := pos*sRow + kvHead*(c.HeadDim/Q4KVGroupSize)
		if err := DequantizeQ4KVRow(c.KCodes[cOff:cOff+c.HeadDim/2], c.KScales[sOff:sOff+c.HeadDim/Q4KVGroupSize], kDst[:c.HeadDim]); err != nil {
			return err
		}
		return DequantizeQ4KVRow(c.VCodes[cOff:cOff+c.HeadDim/2], c.VScales[sOff:sOff+c.HeadDim/Q4KVGroupSize], vDst[:c.HeadDim])
	}
	off := (pos*c.NumKV + kvHead) * c.HeadDim
	for d := 0; d < c.HeadDim; d++ {
		kDst[d] = HalfToFloat32(c.KFP16[off+d])
		vDst[d] = HalfToFloat32(c.VFP16[off+d])
	}
	return nil
}

type HybridStateCache struct {
	Cfg         NemotronHConfig
	Q4KV        bool
	MambaFP16   bool
	MambaStates map[int]*MambaLayerState
	AttnCaches  map[int]*AttnLayerKVCache
	MambaOrder  []int
	AttnOrder   []int
}

func NewHybridStateCache(cfg NemotronHConfig, q4KV bool) (*HybridStateCache, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	c := &HybridStateCache{
		Cfg:         cfg,
		Q4KV:        q4KV,
		MambaStates: make(map[int]*MambaLayerState),
		AttnCaches:  make(map[int]*AttnLayerKVCache),
	}
	convLen := cfg.MambaConvDim() * cfg.ConvKernel
	ssmLen := cfg.MambaNumHeads * cfg.MambaHeadDim * cfg.SSMStateSize
	for i, lt := range cfg.LayersBlockType {
		switch lt {
		case LayerMamba:
			c.MambaStates[i] = &MambaLayerState{
				LayerIdx:  i,
				ConvState: make([]float32, convLen),
				SSMState:  make([]float32, ssmLen),
			}
			c.MambaOrder = append(c.MambaOrder, i)
		case LayerAttention:
			c.AttnCaches[i] = &AttnLayerKVCache{
				LayerIdx: i,
				IsQ4:     q4KV,
				NumKV:    cfg.NumKeyValueHeads,
				HeadDim:  cfg.HeadDim,
			}
			c.AttnOrder = append(c.AttnOrder, i)
		}
	}
	return c, nil
}

func (c *HybridStateCache) Reset() {
	for _, st := range c.MambaStates {
		clear(st.ConvState)
		clear(st.SSMState)
	}
	for _, kv := range c.AttnCaches {
		kv.Reset()
	}
}

func (c *HybridStateCache) SeqLen() int {
	if len(c.AttnOrder) == 0 {
		return 0
	}
	return c.AttnCaches[c.AttnOrder[0]].SeqLen
}

func f32SliceToBytes(src []float32, fp16 bool) []byte {
	if fp16 {
		b := make([]byte, len(src)*2)
		for i, v := range src {
			binary.LittleEndian.PutUint16(b[i*2:], Float32ToHalf(v))
		}
		return b
	}
	b := make([]byte, len(src)*4)
	for i, v := range src {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(v))
	}
	return b
}

func bytesToF32Slice(src []byte, dst []float32, fp16 bool) error {
	if fp16 {
		if len(src) != len(dst)*2 {
			return fmt.Errorf("eoskv2: fp16 byte len=%d != %d", len(src), len(dst)*2)
		}
		for i := range dst {
			dst[i] = HalfToFloat32(binary.LittleEndian.Uint16(src[i*2:]))
		}
		return nil
	}
	if len(src) != len(dst)*4 {
		return fmt.Errorf("eoskv2: fp32 byte len=%d != %d", len(src), len(dst)*4)
	}
	for i := range dst {
		dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(src[i*4:]))
	}
	return nil
}

func u16SliceToBytes(src []uint16) []byte {
	b := make([]byte, len(src)*2)
	for i, v := range src {
		binary.LittleEndian.PutUint16(b[i*2:], v)
	}
	return b
}

func bytesToU16Slice(src []byte) []uint16 {
	out := make([]uint16, len(src)/2)
	for i := range out {
		out[i] = binary.LittleEndian.Uint16(src[i*2:])
	}
	return out
}

// ExportEOSKV2 packs the hybrid state cache into an EOSKV2 snapshot.
func (c *HybridStateCache) ExportEOSKV2(firstToken int, mambaFP16 bool) (*HybridStateSnapshot, error) {
	var flags uint32
	if c.Q4KV {
		flags |= EOSKV2FlagKVQ4
	}
	if mambaFP16 {
		flags |= EOSKV2FlagMambaFP16
	}
	snap := &HybridStateSnapshot{
		Flags:           flags,
		SeqLen:          c.SeqLen(),
		FirstToken:      firstToken,
		MambaConvDim:    c.Cfg.MambaConvDim(),
		MambaConvKernel: c.Cfg.ConvKernel,
		MambaNumHeads:   c.Cfg.MambaNumHeads,
		MambaHeadDim:    c.Cfg.MambaHeadDim,
		SSMStateSize:    c.Cfg.SSMStateSize,
		NumKVHeads:      c.Cfg.NumKeyValueHeads,
		AttnHeadDim:     c.Cfg.HeadDim,
		MambaLayers:     make([]MambaLayerSnapshot, len(c.MambaOrder)),
		AttnLayers:      make([]AttnLayerKVSnapshot, len(c.AttnOrder)),
	}
	for i, li := range c.MambaOrder {
		st := c.MambaStates[li]
		snap.MambaLayers[i] = MambaLayerSnapshot{
			LayerIdx:  li,
			ConvState: f32SliceToBytes(st.ConvState, mambaFP16),
			SSMState:  f32SliceToBytes(st.SSMState, mambaFP16),
		}
	}
	for i, li := range c.AttnOrder {
		kv := c.AttnCaches[li]
		al := AttnLayerKVSnapshot{LayerIdx: li}
		if c.Q4KV {
			al.KCodes = append([]byte(nil), kv.KCodes...)
			al.VCodes = append([]byte(nil), kv.VCodes...)
			al.KScales = u16SliceToBytes(kv.KScales)
			al.VScales = u16SliceToBytes(kv.VScales)
		} else {
			al.KCache = u16SliceToBytes(kv.KFP16)
			al.VCache = u16SliceToBytes(kv.VFP16)
		}
		snap.AttnLayers[i] = al
	}
	if err := snap.Validate(); err != nil {
		return nil, err
	}
	return snap, nil
}

// ImportEOSKV2 loads an EOSKV2 snapshot into the hybrid state cache.
func (c *HybridStateCache) ImportEOSKV2(snap *HybridStateSnapshot) error {
	if err := snap.Validate(); err != nil {
		return err
	}
	fp16 := snap.Flags&EOSKV2FlagMambaFP16 != 0
	for _, ml := range snap.MambaLayers {
		st, ok := c.MambaStates[ml.LayerIdx]
		if !ok {
			return fmt.Errorf("eoskv2: unexpected mamba layer %d", ml.LayerIdx)
		}
		if err := bytesToF32Slice(ml.ConvState, st.ConvState, fp16); err != nil {
			return err
		}
		if err := bytesToF32Slice(ml.SSMState, st.SSMState, fp16); err != nil {
			return err
		}
	}
	for _, al := range snap.AttnLayers {
		kv, ok := c.AttnCaches[al.LayerIdx]
		if !ok {
			return fmt.Errorf("eoskv2: unexpected attn layer %d", al.LayerIdx)
		}
		kv.IsQ4 = snap.IsKVQ4()
		kv.SeqLen = snap.SeqLen
		if kv.IsQ4 {
			kv.KCodes = append([]byte(nil), al.KCodes...)
			kv.VCodes = append([]byte(nil), al.VCodes...)
			kv.KScales = bytesToU16Slice(al.KScales)
			kv.VScales = bytesToU16Slice(al.VScales)
		} else {
			kv.KFP16 = bytesToU16Slice(al.KCache)
			kv.VFP16 = bytesToU16Slice(al.VCache)
		}
	}
	return nil
}

// =========================================================================
// Mamba2Mixer
// =========================================================================

type Mamba2Mixer struct {
	LayerIdx     int
	HiddenSize   int
	NumHeads     int
	HeadDim      int
	InterSize    int
	SSMStateSize int
	NGroups      int
	GroupSize    int
	ConvKernel   int
	ConvDim      int
	ChunkSize    int
	UseConvBias  bool
	RMSNormEps   float32
	DTMin        float32
	DTMax        float32

	InProjWeight  []float32 // [inter + convDim + numHeads, hidden]
	Conv1dWeight  []float32 // [convDim, convKernel]
	Conv1dBias    []float32 // [convDim]
	DTBias        []float32 // [numHeads]
	ALog          []float32 // [numHeads]
	D             []float32 // [numHeads]
	NormWeight    []float32 // [inter]
	OutProjWeight []float32 // [hidden, inter]
}

func NewMamba2Mixer(cfg NemotronHConfig, layerIdx int) *Mamba2Mixer {
	inter := cfg.MambaIntermediateSize()
	lo, hi := cfg.EffectiveTimeStepLimit()
	return &Mamba2Mixer{
		LayerIdx:     layerIdx,
		HiddenSize:   cfg.HiddenSize,
		NumHeads:     cfg.MambaNumHeads,
		HeadDim:      cfg.MambaHeadDim,
		InterSize:    inter,
		SSMStateSize: cfg.SSMStateSize,
		NGroups:      cfg.NGroups,
		GroupSize:    inter / cfg.NGroups,
		ConvKernel:   cfg.ConvKernel,
		ConvDim:      cfg.MambaConvDim(),
		ChunkSize:    cfg.ChunkSize,
		UseConvBias:  cfg.UseConvBias,
		RMSNormEps:   cfg.EffectiveRMSNormEps(),
		DTMin:        lo,
		DTMax:        hi,
	}
}

// Step performs single-token decode matching HF NemotronHMamba2Mixer.torch_forward (cache_position > 0).
func (m *Mamba2Mixer) Step(hidden []float32, st *MambaLayerState) []float32 {
	inProjDim := m.InterSize + m.ConvDim + m.NumHeads
	proj := make([]float32, inProjDim)
	LinearF32(hidden, m.InProjWeight, nil, 1, m.HiddenSize, inProjDim, proj)

	z := proj[:m.InterSize]
	xBCIn := proj[m.InterSize : m.InterSize+m.ConvDim]
	dtRaw := proj[m.InterSize+m.ConvDim:]

	// Causal depthwise conv1d state update + SiLU
	xBC := make([]float32, m.ConvDim)
	K := m.ConvKernel
	for c := 0; c < m.ConvDim; c++ {
		cs := st.ConvState[c*K : (c+1)*K]
		for k := 0; k < K-1; k++ {
			cs[k] = cs[k+1]
		}
		cs[K-1] = xBCIn[c]
		var sum float32
		w := m.Conv1dWeight[c*K : (c+1)*K]
		for k := 0; k < K; k++ {
			sum += float32(cs[k] * w[k])
		}
		if m.UseConvBias && m.Conv1dBias != nil {
			sum += m.Conv1dBias[c]
		}
		xBC[c] = SiLU(sum)
	}

	gState := m.NGroups * m.SSMStateSize
	x := xBC[:m.InterSize]
	B := xBC[m.InterSize : m.InterSize+gState]
	C := xBC[m.InterSize+gState:]

	y := make([]float32, m.InterSize)
	headsPerGroup := m.NumHeads / m.NGroups
	for h := 0; h < m.NumHeads; h++ {
		g := h / headsPerGroup
		aVal := float32(-math.Exp(float64(m.ALog[h])))
		dt := clampF32(Softplus(dtRaw[h]+m.DTBias[h]), m.DTMin, m.DTMax)
		dA := float32(math.Exp(float64(dt * aVal)))
		bVec := B[g*m.SSMStateSize : (g+1)*m.SSMStateSize]
		cVec := C[g*m.SSMStateSize : (g+1)*m.SSMStateSize]
		dSkip := m.D[h]
		for d := 0; d < m.HeadDim; d++ {
			hd := h*m.HeadDim + d
			xhd := x[hd]
			sRow := st.SSMState[hd*m.SSMStateSize : (hd+1)*m.SSMStateSize]
			var acc float32
			for n := 0; n < m.SSMStateSize; n++ {
				nv := float32(sRow[n]*dA) + float32(dt*bVec[n]*xhd)
				sRow[n] = nv
				acc += float32(nv * cVec[n])
			}
			y[hd] = acc + float32(dSkip*xhd)
		}
	}

	normed := make([]float32, m.InterSize)
	MambaRMSNormGatedF32(y, z, m.NormWeight, normed, 1, m.InterSize, m.GroupSize, m.RMSNormEps)

	out := make([]float32, m.HiddenSize)
	LinearF32(normed, m.OutProjWeight, nil, 1, m.InterSize, m.HiddenSize, out)
	return out
}

// ForwardSSDScan performs the chunk-128 SSD prefill scan directly on activated (x, B, C, dt).
// Input shapes:
//   x: [seqLen * numHeads * headDim]
//   B: [seqLen * nGroups * ssmStateSize]
//   C: [seqLen * nGroups * ssmStateSize]
//   dtRaw: [seqLen * numHeads] (before softplus/dt_bias)
// Returns y [seqLen * numHeads * headDim] and updates ssmState [numHeads * headDim * ssmStateSize].
func (m *Mamba2Mixer) ForwardSSDScan(x, B, C, dtRaw []float32, seqLen int, ssmState []float32) []float32 {
	H := m.NumHeads
	HD := m.HeadDim
	N := m.SSMStateSize
	G := m.NGroups
	Q := m.ChunkSize
	if Q <= 0 {
		Q = 128
	}
	headsPerGroup := H / G
	nChunks := (seqLen + Q - 1) / Q
	padLen := nChunks * Q

	y := make([]float32, seqLen*H*HD)
	aVals := make([]float32, H)
	for h := 0; h < H; h++ {
		aVals[h] = float32(-math.Exp(float64(m.ALog[h])))
	}

	// Pre-discretize padded dt, A*dt, x*dt per chunk.
	dtP := make([]float32, padLen*H)
	for t := 0; t < seqLen; t++ {
		for h := 0; h < H; h++ {
			dtP[t*H+h] = clampF32(Softplus(dtRaw[t*H+h]+m.DTBias[h]), m.DTMin, m.DTMax)
		}
	}

	// Working buffers per chunk/head.
	aCum := make([]float32, Q)
	gMat := make([]float32, Q*Q)
	xScaled := make([]float32, Q*HD)
	bDecay := make([]float32, Q*N)
	localState := make([]float32, HD*N)

	for h := 0; h < H; h++ {
		g := h / headsPerGroup
		aH := aVals[h]
		dH := m.D[h]
		prevState := ssmState[h*HD*N : (h+1)*HD*N]
		clear(prevState)

		for c := 0; c < nChunks; c++ {
			tStart := c * Q
			// 1. A_cumsum for chunk c, head h
			var run float32
			for l := 0; l < Q; l++ {
				t := tStart + l
				run += float32(aH * dtP[t*H+h])
				aCum[l] = run
			}

			// Prepare x_scaled [Q, HD] for this chunk/head
			for l := 0; l < Q; l++ {
				t := tStart + l
				if t < seqLen {
					dtv := dtP[t*H+h]
					xRow := x[(t*H+h)*HD : (t*H+h+1)*HD]
					xsRow := xScaled[l*HD : (l+1)*HD]
					for d := 0; d < HD; d++ {
						xsRow[d] = xRow[d] * dtv
					}
				} else {
					clear(xScaled[l*HD : (l+1)*HD])
				}
			}

			// 2. Intra-chunk G = C @ B^T masked lower-triangular * exp(A_cum[l] - A_cum[s])
			for l := 0; l < Q; l++ {
				tl := tStart + l
				if tl >= seqLen {
					clear(gMat[l*Q : (l+1)*Q])
					continue
				}
				cVec := C[(tl*G+g)*N : (tl*G+g+1)*N]
				for s := 0; s <= l; s++ {
					ts := tStart + s
					bVec := B[(ts*G+g)*N : (ts*G+g+1)*N]
					var dot float32
					for n := 0; n < N; n++ {
						dot += float32(cVec[n] * bVec[n])
					}
					gMat[l*Q+s] = dot * float32(math.Exp(float64(aCum[l]-aCum[s])))
				}
				for s := l + 1; s < Q; s++ {
					gMat[l*Q+s] = 0
				}
			}

			// 3. Y_diag = M @ x_scaled, Y_off = exp(A_cum[l]) * (C @ prevState^T), + D*x
			for l := 0; l < Q; l++ {
				t := tStart + l
				if t >= seqLen {
					continue
				}
				yRow := y[(t*H+h)*HD : (t*H+h+1)*HD]
				xOrig := x[(t*H+h)*HD : (t*H+h+1)*HD]
				cVec := C[(t*G+g)*N : (t*G+g+1)*N]
				stateDecay := float32(math.Exp(float64(aCum[l])))
				mRow := gMat[l*Q : (l+1)*Q]
				for d := 0; d < HD; d++ {
					var yDiag float32
					for s := 0; s <= l; s++ {
						yDiag += float32(mRow[s] * xScaled[s*HD+d])
					}
					sRow := prevState[d*N : (d+1)*N]
					var cDotS float32
					for n := 0; n < N; n++ {
						cDotS += float32(cVec[n] * sRow[n])
					}
					yRow[d] = yDiag + float32(stateDecay*cDotS) + float32(dH*xOrig[d])
				}
			}

			// 4. Intra-chunk state: B_decay = B * exp(A_cum[Q-1] - A_cum[s]), localState = x_scaled^T @ B_decay
			aEnd := aCum[Q-1]
			for s := 0; s < Q; s++ {
				ts := tStart + s
				bdRow := bDecay[s*N : (s+1)*N]
				if ts < seqLen {
					dec := float32(math.Exp(float64(aEnd - aCum[s])))
					bVec := B[(ts*G+g)*N : (ts*G+g+1)*N]
					for n := 0; n < N; n++ {
						bdRow[n] = bVec[n] * dec
					}
				} else {
					clear(bdRow)
				}
			}
			clear(localState)
			for s := 0; s < Q; s++ {
				xsRow := xScaled[s*HD : (s+1)*HD]
				bdRow := bDecay[s*N : (s+1)*N]
				for d := 0; d < HD; d++ {
					xd := xsRow[d]
					lsRow := localState[d*N : (d+1)*N]
					for n := 0; n < N; n++ {
						lsRow[n] += float32(xd * bdRow[n])
					}
				}
			}

			// 5. Inter-chunk recurrence update: prevState = exp(A_cum[Q-1]) * prevState + localState
			chunkDecay := float32(math.Exp(float64(aEnd)))
			for i := 0; i < HD*N; i++ {
				prevState[i] = float32(chunkDecay*prevState[i]) + localState[i]
			}
		}
	}
	return y
}

// PrefillSSD performs full Mamba-2 prefill using causal conv1d + chunk-128 SSD scan + gated RMSNorm + out_proj.
func (m *Mamba2Mixer) PrefillSSD(hidden []float32, seqLen int, st *MambaLayerState) []float32 {
	inProjDim := m.InterSize + m.ConvDim + m.NumHeads
	proj := make([]float32, seqLen*inProjDim)
	LinearF32(hidden, m.InProjWeight, nil, seqLen, m.HiddenSize, inProjDim, proj)

	z := make([]float32, seqLen*m.InterSize)
	xBCRaw := make([]float32, seqLen*m.ConvDim)
	dtRaw := make([]float32, seqLen*m.NumHeads)
	for t := 0; t < seqLen; t++ {
		pr := proj[t*inProjDim : (t+1)*inProjDim]
		copy(z[t*m.InterSize:(t+1)*m.InterSize], pr[:m.InterSize])
		copy(xBCRaw[t*m.ConvDim:(t+1)*m.ConvDim], pr[m.InterSize:m.InterSize+m.ConvDim])
		copy(dtRaw[t*m.NumHeads:(t+1)*m.NumHeads], pr[m.InterSize+m.ConvDim:])
	}

	// Init conv state with last ConvKernel raw xBC frames (left-padded with zeros).
	K := m.ConvKernel
	if st != nil {
		clear(st.ConvState)
		for k := 0; k < K; k++ {
			srcT := seqLen - K + k
			if srcT < 0 {
				continue
			}
			for c := 0; c < m.ConvDim; c++ {
				st.ConvState[c*K+k] = xBCRaw[srcT*m.ConvDim+c]
			}
		}
	}

	// Causal depthwise conv1d + bias + SiLU.
	gState := m.NGroups * m.SSMStateSize
	x := make([]float32, seqLen*m.InterSize)
	B := make([]float32, seqLen*gState)
	C := make([]float32, seqLen*gState)
	for t := 0; t < seqLen; t++ {
		for c := 0; c < m.ConvDim; c++ {
			var sum float32
			w := m.Conv1dWeight[c*K : (c+1)*K]
			for k := 0; k < K; k++ {
				srcT := t - (K - 1) + k
				if srcT >= 0 {
					sum += float32(xBCRaw[srcT*m.ConvDim+c] * w[k])
				}
			}
			if m.UseConvBias && m.Conv1dBias != nil {
				sum += m.Conv1dBias[c]
			}
			v := SiLU(sum)
			if c < m.InterSize {
				x[t*m.InterSize+c] = v
			} else if c < m.InterSize+gState {
				B[t*gState+(c-m.InterSize)] = v
			} else {
				C[t*gState+(c-m.InterSize-gState)] = v
			}
		}
	}

	ssmState := make([]float32, m.NumHeads*m.HeadDim*m.SSMStateSize)
	y := m.ForwardSSDScan(x, B, C, dtRaw, seqLen, ssmState)
	if st != nil {
		copy(st.SSMState, ssmState)
	}

	normed := make([]float32, seqLen*m.InterSize)
	MambaRMSNormGatedF32(y, z, m.NormWeight, normed, seqLen, m.InterSize, m.GroupSize, m.RMSNormEps)

	out := make([]float32, seqLen*m.HiddenSize)
	LinearF32(normed, m.OutProjWeight, nil, seqLen, m.InterSize, m.HiddenSize, out)
	return out
}

// =========================================================================
// NemotronHTopkRouter
// =========================================================================

type NemotronHTopkRouter struct {
	HiddenSize          int
	NRoutedExperts      int
	TopK                int
	NGroup              int
	TopkGroup           int
	NormTopkProb        bool
	RoutedScalingFactor float32
	Weight              []float32 // [nRouted, hidden]
	EScoreCorrBias      []float32 // [nRouted]
}

type scoredIdx struct {
	idx int
	val float32
}

func topKDesc(vals []float32, k int) []int {
	items := make([]scoredIdx, len(vals))
	for i, v := range vals {
		items[i] = scoredIdx{idx: i, val: v}
	}
	sort.SliceStable(items, func(i, j int) bool {
		return items[i].val > items[j].val
	})
	if k > len(items) {
		k = len(items)
	}
	out := make([]int, k)
	for i := 0; i < k; i++ {
		out[i] = items[i].idx
	}
	return out
}

// Route returns topkIndices [seqLen * topK] and topkWeights [seqLen * topK].
func (r *NemotronHTopkRouter) Route(hidden []float32, seqLen int) ([]int, []float32) {
	E := r.NRoutedExperts
	K := r.TopK
	G := r.NGroup
	if G <= 0 {
		G = 1
	}
	KG := r.TopkGroup
	if KG <= 0 {
		KG = G
	}
	expertsPerGroup := E / G

	logits := make([]float32, seqLen*E)
	LinearF32(hidden, r.Weight, nil, seqLen, r.HiddenSize, E, logits)

	indices := make([]int, seqLen*K)
	weights := make([]float32, seqLen*K)
	scores := make([]float32, E)
	choice := make([]float32, E)
	groupScores := make([]float32, G)

	for t := 0; t < seqLen; t++ {
		lr := logits[t*E : (t+1)*E]
		for e := 0; e < E; e++ {
			s := Sigmoid(lr[e])
			scores[e] = s
			var bias float32
			if r.EScoreCorrBias != nil {
				bias = r.EScoreCorrBias[e]
			}
			choice[e] = s + bias
		}

		// Group scores: sum of top-2 scores_for_choice within each group.
		for g := 0; g < G; g++ {
			gs := choice[g*expertsPerGroup : (g+1)*expertsPerGroup]
			top2 := topKDesc(gs, 2)
			var sum float32
			for _, idx := range top2 {
				sum += gs[idx]
			}
			groupScores[g] = sum
		}
		topGroups := topKDesc(groupScores, KG)
		groupMask := make([]bool, G)
		for _, g := range topGroups {
			groupMask[g] = true
		}
		for g := 0; g < G; g++ {
			if !groupMask[g] {
				clear(choice[g*expertsPerGroup : (g+1)*expertsPerGroup])
			}
		}

		topE := topKDesc(choice, K)
		var sumW float32
		for i, ei := range topE {
			indices[t*K+i] = ei
			w := scores[ei]
			weights[t*K+i] = w
			sumW += w
		}
		if r.NormTopkProb {
			denom := sumW + 1e-20
			for i := 0; i < K; i++ {
				weights[t*K+i] /= denom
			}
		}
		for i := 0; i < K; i++ {
			weights[t*K+i] *= r.RoutedScalingFactor
		}
	}
	return indices, weights
}

// =========================================================================
// NemotronHMLP (2-matrix ReLU^2, no gate_proj) & NemotronHMOE
// =========================================================================

type NemotronHMLP struct {
	HiddenSize int
	InterSize  int
	UpWeight   []float32 // [inter, hidden]
	DownWeight []float32 // [hidden, inter]
}

// ForwardDense computes down_proj(relu(up_proj(x))^2) densely.
func (m *NemotronHMLP) ForwardDense(x []float32, seqLen int) []float32 {
	act := make([]float32, seqLen*m.InterSize)
	LinearF32(x, m.UpWeight, nil, seqLen, m.HiddenSize, m.InterSize, act)
	for i := range act {
		act[i] = ReLU2(act[i])
	}
	out := make([]float32, seqLen*m.HiddenSize)
	LinearF32(act, m.DownWeight, nil, seqLen, m.InterSize, m.HiddenSize, out)
	return out
}

// ForwardSparse computes down_proj(relu(up_proj(x))^2) skipping exact-zero intermediate channels.
// Returns (output, activeChannels, totalChannels).
// Because additions of +0.0 are skipped while keeping the exact accumulation order of non-zero
// channels, output matches ForwardDense bit-for-bit on finite values.
func (m *NemotronHMLP) ForwardSparse(x []float32, seqLen int) ([]float32, int, int) {
	act := make([]float32, seqLen*m.InterSize)
	LinearF32(x, m.UpWeight, nil, seqLen, m.HiddenSize, m.InterSize, act)
	out := make([]float32, seqLen*m.HiddenSize)
	active := 0
	total := seqLen * m.InterSize
	for t := 0; t < seqLen; t++ {
		ar := act[t*m.InterSize : (t+1)*m.InterSize]
		nz := make([]int, 0, m.InterSize/4)
		for j := 0; j < m.InterSize; j++ {
			v := ReLU2(ar[j])
			ar[j] = v
			if v != 0.0 {
				nz = append(nz, j)
			}
		}
		active += len(nz)
		or := out[t*m.HiddenSize : (t+1)*m.HiddenSize]
		for h := 0; h < m.HiddenSize; h++ {
			wr := m.DownWeight[h*m.InterSize : (h+1)*m.InterSize]
			var acc float32
			for _, j := range nz {
				acc += float32(ar[j] * wr[j])
			}
			or[h] = acc
		}
	}
	return out, active, total
}

type NemotronHMOE struct {
	HiddenSize int
	Router     *NemotronHTopkRouter
	Experts    []*NemotronHMLP
	Shared     *NemotronHMLP
}

func (m *NemotronHMOE) Forward(hidden []float32, seqLen int, sparse bool) ([]float32, int, int) {
	indices, weights := m.Router.Route(hidden, seqLen)
	K := m.Router.TopK
	out := make([]float32, seqLen*m.HiddenSize)
	activeTotal, chanTotal := 0, 0

	for t := 0; t < seqLen; t++ {
		tokX := hidden[t*m.HiddenSize : (t+1)*m.HiddenSize]
		tokOut := out[t*m.HiddenSize : (t+1)*m.HiddenSize]
		for k := 0; k < K; k++ {
			ei := indices[t*K+k]
			ew := weights[t*K+k]
			var eo []float32
			if sparse {
				var a, tot int
				eo, a, tot = m.Experts[ei].ForwardSparse(tokX, 1)
				activeTotal += a
				chanTotal += tot
			} else {
				eo = m.Experts[ei].ForwardDense(tokX, 1)
				chanTotal += m.Experts[ei].InterSize
				activeTotal += m.Experts[ei].InterSize
			}
			for h := 0; h < m.HiddenSize; h++ {
				tokOut[h] += float32(ew * eo[h])
			}
		}
	}
	if m.Shared != nil {
		var shOut []float32
		if sparse {
			var a, tot int
			shOut, a, tot = m.Shared.ForwardSparse(hidden, seqLen)
			activeTotal += a
			chanTotal += tot
		} else {
			shOut = m.Shared.ForwardDense(hidden, seqLen)
		}
		for i := range out {
			out[i] += shOut[i]
		}
	}
	return out, activeTotal, chanTotal
}

// =========================================================================
// NemotronHAttention (NoPE GQA — no RoPE, no bias)
// =========================================================================

type NemotronHAttention struct {
	LayerIdx   int
	HiddenSize int
	NumHeads   int
	NumKVHeads int
	HeadDim    int
	Scale      float32
	QWeight    []float32 // [numHeads * headDim, hidden]
	KWeight    []float32 // [numKVHeads * headDim, hidden]
	VWeight    []float32 // [numKVHeads * headDim, hidden]
	OWeight    []float32 // [hidden, numHeads * headDim]
}

func NewNemotronHAttention(cfg NemotronHConfig, layerIdx int) *NemotronHAttention {
	return &NemotronHAttention{
		LayerIdx:   layerIdx,
		HiddenSize: cfg.HiddenSize,
		NumHeads:   cfg.NumAttentionHeads,
		NumKVHeads: cfg.NumKeyValueHeads,
		HeadDim:    cfg.HeadDim,
		Scale:      float32(1.0 / math.Sqrt(float64(cfg.HeadDim))),
	}
}

// Forward computes causal NoPE GQA attention, optionally appending/reading from cache.
func (a *NemotronHAttention) Forward(hidden []float32, seqLen int, cache *AttnLayerKVCache) ([]float32, error) {
	qDim := a.NumHeads * a.HeadDim
	kvDim := a.NumKVHeads * a.HeadDim
	q := make([]float32, seqLen*qDim)
	k := make([]float32, seqLen*kvDim)
	v := make([]float32, seqLen*kvDim)
	LinearF32(hidden, a.QWeight, nil, seqLen, a.HiddenSize, qDim, q)
	LinearF32(hidden, a.KWeight, nil, seqLen, a.HiddenSize, kvDim, k)
	LinearF32(hidden, a.VWeight, nil, seqLen, a.HiddenSize, kvDim, v)

	var pastLen int
	if cache != nil {
		pastLen = cache.SeqLen
		for t := 0; t < seqLen; t++ {
			if err := cache.AppendToken(k[t*kvDim:(t+1)*kvDim], v[t*kvDim:(t+1)*kvDim]); err != nil {
				return nil, err
			}
		}
	}

	attnOut := make([]float32, seqLen*qDim)
	groupRep := a.NumHeads / a.NumKVHeads
	kBuf := make([]float32, a.HeadDim)
	vBuf := make([]float32, a.HeadDim)

	for t := 0; t < seqLen; t++ {
		totalLen := pastLen + t + 1
		scores := make([]float32, totalLen)
		for h := 0; h < a.NumHeads; h++ {
			kvh := h / groupRep
			qVec := q[t*qDim+h*a.HeadDim : t*qDim+(h+1)*a.HeadDim]
			maxS := float32(-math.MaxFloat32)
			for s := 0; s < totalLen; s++ {
				var kVec []float32
				if cache != nil {
					if err := cache.ReadKV(s, kvh, kBuf, vBuf); err != nil {
						return nil, err
					}
					kVec = kBuf
				} else {
					kVec = k[s*kvDim+kvh*a.HeadDim : s*kvDim+(kvh+1)*a.HeadDim]
				}
				var dot float32
				for d := 0; d < a.HeadDim; d++ {
					dot += float32(qVec[d] * kVec[d])
				}
				sc := float32(dot * a.Scale)
				scores[s] = sc
				if sc > maxS {
					maxS = sc
				}
			}
			var sumE float32
			for s := 0; s < totalLen; s++ {
				e := float32(math.Exp(float64(scores[s] - maxS)))
				scores[s] = e
				sumE += e
			}
			invSum := float32(1.0) / sumE
			oVec := attnOut[t*qDim+h*a.HeadDim : t*qDim+(h+1)*a.HeadDim]
			clear(oVec)
			for s := 0; s < totalLen; s++ {
				p := scores[s] * invSum
				var vVec []float32
				if cache != nil {
					if err := cache.ReadKV(s, kvh, kBuf, vBuf); err != nil {
						return nil, err
					}
					vVec = vBuf
				} else {
					vVec = v[s*kvDim+kvh*a.HeadDim : s*kvDim+(kvh+1)*a.HeadDim]
				}
				for d := 0; d < a.HeadDim; d++ {
					oVec[d] += float32(p * vVec[d])
				}
			}
		}
	}

	out := make([]float32, seqLen*a.HiddenSize)
	LinearF32(attnOut, a.OWeight, nil, seqLen, qDim, a.HiddenSize, out)
	return out, nil
}
