package eosruntime

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"m31labs.dev/eos/runtime/backend"
)

const moENeedleV3Version = uint32(3)

const loopedMoELoRAOperatorABI = "looped-moe-lora-v1"

// Holds v3 adapter metadata.
type MoENeedleV3Spec struct {
	NeedleSpec
	FormatVersion  int            `json:"format_version"`
	InferenceClass InferenceClass `json:"inference_class,omitempty"`
	BaseModel      string         `json:"base_model,omitempty"`
	GeometryHash   string         `json:"geometry_hash,omitempty"`
	OperatorABI    string         `json:"operator_abi"`
	QuantFormat    string         `json:"quant_format,omitempty"`
	Rank           int            `json:"rank"`
	Alpha          float32        `json:"alpha"`
}

// Holds v3 needle weights.
type MoENeedleV3 struct {
	Spec          MoENeedleV3Spec
	Weights       backend.MoELoRAWeights
	PayloadSHA256 string
}

type moENeedleV3Record struct {
	Layer    int       `json:"layer"`
	Target   string    `json:"target"`
	InDim    int       `json:"in_dim"`
	OutDim   int       `json:"out_dim"`
	Rank     int       `json:"rank"`
	Alpha    float32   `json:"alpha"`
	Scale    float32   `json:"scale"`
	DType    string    `json:"dtype"`
	ABytes   uint32    `json:"a_bytes"`
	BBytes   uint32    `json:"b_bytes"`
	Q4Bytes  uint32    `json:"q4_bytes"`
	Q4Scales []float32 `json:"q4_scales,omitempty"`
}

type moENeedleV3Bias struct {
	Layer  int
	Target backend.MoENeedleTarget
	Values []float32
}

func v3SyncSpec(spec *MoENeedleV3Spec) {
	if spec == nil {
		return
	}
	if spec.Rank == 0 && spec.NeedleSpec.Rank != 0 {
		spec.Rank = spec.NeedleSpec.Rank
	}
	if spec.Rank != 0 {
		spec.NeedleSpec.Rank = spec.Rank
	}
	if spec.Alpha == 0 && spec.NeedleSpec.Alpha != 0 {
		spec.Alpha = spec.NeedleSpec.Alpha
	}
	if spec.Alpha != 0 {
		spec.NeedleSpec.Alpha = spec.Alpha
	}
	if spec.BaseModel == "" && spec.NeedleSpec.BaseModel != "" {
		spec.BaseModel = spec.NeedleSpec.BaseModel
	}
	if spec.BaseModel != "" {
		spec.NeedleSpec.BaseModel = spec.BaseModel
	}
	if spec.FormatVersion == 0 {
		spec.FormatVersion = int(moENeedleV3Version)
	}
}

func v3SpecAlpha(spec MoENeedleV3Spec) float32 {
	if spec.Alpha != 0 {
		return spec.Alpha
	}
	return spec.NeedleSpec.Alpha
}

func v3BF16ToF32Slice(src []uint16) []float32 {
	out := make([]float32, len(src))
	for i, v := range src {
		out[i] = math.Float32frombits(uint32(v) << 16)
	}
	return out
}

func v3ProjScale(p backend.MoELoRAProjection) float32 {
	if p.Scale != 0 {
		return p.Scale
	}
	if p.Rank > 0 {
		return 1
	}
	return 0
}

func v3ProjScaleForSpec(p backend.MoELoRAProjection, spec MoENeedleV3Spec) float32 {
	if p.Scale != 0 {
		return p.Scale
	}
	if p.Rank > 0 {
		alpha := v3SpecAlpha(spec)
		if alpha != 0 {
			return alpha / float32(p.Rank)
		}
		return 1
	}
	return 0
}

func v3ProjAlpha(p backend.MoELoRAProjection, spec MoENeedleV3Spec) float32 {
	if p.Rank <= 0 {
		return v3SpecAlpha(spec)
	}
	if p.Scale != 0 {
		return p.Scale * float32(p.Rank)
	}
	if a := v3SpecAlpha(spec); a != 0 {
		return a
	}
	return float32(p.Rank)
}

func v3DecodeQ4Matrix(codes []byte, scales []float32, rows, cols int) ([]float32, error) {
	if rows <= 0 || cols <= 0 {
		return nil, fmt.Errorf("invalid q4 matrix shape %dx%d", rows, cols)
	}
	gs := DefaultQ4GroupSize
	if gs <= 0 {
		gs = 64
	}
	bytesPerRow := (cols + 1) / 2
	groupsPerRow := (cols + gs - 1) / gs
	if len(codes) != rows*bytesPerRow {
		return nil, fmt.Errorf("q4 codes len %d, want %d", len(codes), rows*bytesPerRow)
	}
	if len(scales) < rows*groupsPerRow {
		return nil, fmt.Errorf("q4 scales len %d, want at least %d", len(scales), rows*groupsPerRow)
	}
	w := &LinearWeight{Rows: rows, Cols: cols, Format: WeightFormatQ4, GroupSize: gs, Q4: codes, Scales: scales}
	out := make([]float32, rows*cols)
	row := make([]float32, cols)
	for r := 0; r < rows; r++ {
		if err := w.LookupRow(r, row); err != nil {
			return nil, err
		}
		copy(out[r*cols:], row)
	}
	return out, nil
}

func v3QuantizeQ4Matrix(vals []float32, rows, cols int) ([]byte, []float32, error) {
	w, err := QuantizeLinearWeight(rows, cols, vals, WeightFormatQ4, DefaultQ4GroupSize)
	if err != nil {
		return nil, nil, err
	}
	return append([]byte(nil), w.Q4...), append([]float32(nil), w.Scales...), nil
}

func v3ProjF32AB(p backend.MoELoRAProjection) (a []float32, b []float32, err error) {
	if p.Rank <= 0 {
		return nil, nil, nil
	}
	if p.InDim <= 0 || p.OutDim <= 0 {
		return nil, nil, fmt.Errorf("projection %s layer %d invalid dims %d->%d", p.Target, p.Layer, p.InDim, p.OutDim)
	}
	wantA := p.Rank * p.InDim
	wantB := p.OutDim * p.Rank
	if len(p.AF32) > 0 || len(p.BF32) > 0 {
		if len(p.AF32) != wantA || len(p.BF32) != wantB {
			return nil, nil, fmt.Errorf("projection %s layer %d f32 payload len (%d,%d), want (%d,%d)", p.Target, p.Layer, len(p.AF32), len(p.BF32), wantA, wantB)
		}
		return p.AF32, p.BF32, nil
	}
	if len(p.ABF16) > 0 || len(p.BBF16) > 0 {
		if len(p.ABF16) != wantA || len(p.BBF16) != wantB {
			return nil, nil, fmt.Errorf("projection %s layer %d bf16 payload len (%d,%d), want (%d,%d)", p.Target, p.Layer, len(p.ABF16), len(p.BBF16), wantA, wantB)
		}
		return v3BF16ToF32Slice(p.ABF16), v3BF16ToF32Slice(p.BBF16), nil
	}
	return nil, nil, fmt.Errorf("projection %s layer %d missing A/B payload", p.Target, p.Layer)
}

func v3AppendU32(buf []byte, v uint32) []byte {
	var tmp [4]byte
	binary.LittleEndian.PutUint32(tmp[:], v)
	return append(buf, tmp[:]...)
}

func v3AppendU64(buf []byte, v uint64) []byte {
	var tmp [8]byte
	binary.LittleEndian.PutUint64(tmp[:], v)
	return append(buf, tmp[:]...)
}

func v3AppendF32(buf []byte, vals []float32) []byte {
	for _, v := range vals {
		buf = v3AppendU32(buf, math.Float32bits(v))
	}
	return buf
}

func v3AppendBF16(buf []byte, vals []uint16) []byte {
	for _, v := range vals {
		var tmp [2]byte
		binary.LittleEndian.PutUint16(tmp[:], v)
		buf = append(buf, tmp[:]...)
	}
	return buf
}

func v3EncodeProjPayload(p backend.MoELoRAProjection, spec MoENeedleV3Spec) (moENeedleV3Record, []byte, []byte, []byte, error) {
	if p.Target == "" || !backend.ValidMoENeedleTarget(p.Target) {
		return moENeedleV3Record{}, nil, nil, nil, fmt.Errorf("invalid needle target %q", p.Target)
	}
	alpha := v3ProjAlpha(p, spec)
	scale := v3ProjScaleForSpec(p, spec)
	if p.Rank > 0 && (p.InDim <= 0 || p.OutDim <= 0) {
		return moENeedleV3Record{}, nil, nil, nil, fmt.Errorf("projection %s layer %d invalid dims %d->%d", p.Target, p.Layer, p.InDim, p.OutDim)
	}
	dtype := strings.ToLower(strings.TrimSpace(p.DType))
	hasF32 := len(p.AF32) > 0 || len(p.BF32) > 0
	hasBF16 := len(p.ABF16) > 0 || len(p.BBF16) > 0
	biasOnly := p.Rank <= 0 && len(p.BiasDelta) > 0
	if dtype == "" {
		switch {
		case hasF32:
			dtype = "f32"
		case hasBF16:
			dtype = "bf16"
		case biasOnly:
			dtype = "bias"
		default:
			dtype = "f32"
		}
	}
	rec := moENeedleV3Record{Layer: p.Layer, Target: string(p.Target), InDim: p.InDim, OutDim: p.OutDim, Rank: p.Rank, Alpha: alpha, Scale: scale, DType: dtype}
	var aPayload, bPayload, q4Bytes []byte
	switch dtype {
	case "bias":
		if !biasOnly && p.Rank > 0 {
			return moENeedleV3Record{}, nil, nil, nil, fmt.Errorf("projection %s layer %d bias dtype with rank %d", p.Target, p.Layer, p.Rank)
		}
	case "bf16":
		var aBF, bBF []uint16
		if hasBF16 {
			aBF, bBF = p.ABF16, p.BBF16
		} else {
			aF, bF, err := v3ProjF32AB(p)
			if err != nil {
				return moENeedleV3Record{}, nil, nil, nil, err
			}
			aBF, bBF = f32ToBF16Slice(aF), f32ToBF16Slice(bF)
		}
		if p.Rank > 0 && (len(aBF) != p.Rank*p.InDim || len(bBF) != p.OutDim*p.Rank) {
			return moENeedleV3Record{}, nil, nil, nil, fmt.Errorf("projection %s layer %d bf16 payload mismatch", p.Target, p.Layer)
		}
		aPayload = v3AppendBF16(nil, aBF)
		bPayload = v3AppendBF16(nil, bBF)
	case "f32":
		aF, bF, err := v3ProjF32AB(p)
		if err != nil {
			return moENeedleV3Record{}, nil, nil, nil, err
		}
		aPayload = v3AppendF32(nil, aF)
		bPayload = v3AppendF32(nil, bF)
	case "q4":
		aF, bF, err := v3ProjF32AB(p)
		if err != nil {
			return moENeedleV3Record{}, nil, nil, nil, err
		}
		aCodes, aScales, err := v3QuantizeQ4Matrix(aF, p.Rank, p.InDim)
		if err != nil {
			return moENeedleV3Record{}, nil, nil, nil, err
		}
		bCodes, bScales, err := v3QuantizeQ4Matrix(bF, p.OutDim, p.Rank)
		if err != nil {
			return moENeedleV3Record{}, nil, nil, nil, err
		}
		q4Bytes = append(aCodes, bCodes...)
		rec.Q4Scales = append(aScales, bScales...)
	default:
		return moENeedleV3Record{}, nil, nil, nil, fmt.Errorf("projection %s layer %d unsupported dtype %q", p.Target, p.Layer, dtype)
	}
	rec.ABytes = uint32(len(aPayload))
	rec.BBytes = uint32(len(bPayload))
	rec.Q4Bytes = uint32(len(q4Bytes))
	return rec, aPayload, bPayload, q4Bytes, nil
}

func marshalMoENeedleV3(needle *MoENeedleV3) ([]byte, error) {
	if needle == nil {
		return nil, fmt.Errorf("nil v3 needle")
	}
	spec := needle.Spec
	v3SyncSpec(&spec)
	spec.FormatVersion = int(moENeedleV3Version)
	projs := append([]backend.MoELoRAProjection(nil), needle.Weights.Projections...)
	sort.SliceStable(projs, func(i, j int) bool {
		if projs[i].Layer != projs[j].Layer {
			return projs[i].Layer < projs[j].Layer
		}
		if projs[i].Target != projs[j].Target {
			return projs[i].Target < projs[j].Target
		}
		if projs[i].InDim != projs[j].InDim {
			return projs[i].InDim < projs[j].InDim
		}
		return projs[i].OutDim < projs[j].OutDim
	})
	specJSON, err := json.Marshal(spec)
	if err != nil {
		return nil, fmt.Errorf("marshal v3 spec: %w", err)
	}
	var buf []byte
	buf = append(buf, []byte("EOSN")...)
	buf = v3AppendU32(buf, moENeedleV3Version)
	buf = v3AppendU64(buf, uint64(len(specJSON)))
	buf = append(buf, specJSON...)
	buf = v3AppendU32(buf, uint32(len(projs)))
	var biases []moENeedleV3Bias
	for _, p := range projs {
		rec, aPayload, bPayload, q4Bytes, err := v3EncodeProjPayload(p, spec)
		if err != nil {
			return nil, err
		}
		hdr, err := json.Marshal(rec)
		if err != nil {
			return nil, fmt.Errorf("marshal v3 record: %w", err)
		}
		buf = v3AppendU32(buf, uint32(len(hdr)))
		buf = append(buf, hdr...)
		buf = append(buf, aPayload...)
		buf = append(buf, bPayload...)
		buf = append(buf, q4Bytes...)
		if len(p.BiasDelta) > 0 {
			biases = append(biases, moENeedleV3Bias{Layer: p.Layer, Target: p.Target, Values: append([]float32(nil), p.BiasDelta...)})
		}
	}
	buf = v3AppendU32(buf, uint32(len(biases)))
	for _, b := range biases {
		buf = v3AppendU32(buf, uint32(int32(b.Layer)))
		tgt := string(b.Target)
		buf = append(buf, byte(len(tgt)))
		buf = append(buf, tgt...)
		buf = v3AppendU32(buf, uint32(len(b.Values)))
		buf = v3AppendF32(buf, b.Values)
	}
	sum := sha256.Sum256(buf)
	out := append(buf, sum[:]...)
	return out, nil
}

func parseMoENeedleV3(raw []byte, path string) (*MoENeedleV3, error) {
	if len(raw) < 4+4+8+4+32 {
		return nil, fmt.Errorf("v3 needle %q truncated (%d bytes)", path, len(raw))
	}
	if string(raw[0:4]) != "EOSN" {
		return nil, fmt.Errorf("v3 needle %q bad magic %q", path, string(raw[0:4]))
	}
	if v := binary.LittleEndian.Uint32(raw[4:8]); v != moENeedleV3Version {
		return nil, fmt.Errorf("v3 needle %q has version %d, want %d", path, v, moENeedleV3Version)
	}
	limit := len(raw) - 32
	sum := sha256.Sum256(raw[:limit])
	if hex.EncodeToString(sum[:]) != hex.EncodeToString(raw[limit:]) {
		return nil, fmt.Errorf("v3 needle %q checksum mismatch: got %s, want %s", path, hex.EncodeToString(sum[:]), hex.EncodeToString(raw[limit:]))
	}
	off := 8
	need := func(n int) error {
		if n < 0 || off+n > limit {
			return fmt.Errorf("v3 needle %q truncated at offset %d", path, off)
		}
		return nil
	}
	readU32 := func() (uint32, error) {
		if err := need(4); err != nil {
			return 0, err
		}
		v := binary.LittleEndian.Uint32(raw[off : off+4])
		off += 4
		return v, nil
	}
	readU64 := func() (uint64, error) {
		if err := need(8); err != nil {
			return 0, err
		}
		v := binary.LittleEndian.Uint64(raw[off : off+8])
		off += 8
		return v, nil
	}
	specLen, err := readU64()
	if err != nil {
		return nil, err
	}
	if specLen > uint64(limit-off) {
		return nil, fmt.Errorf("v3 needle %q invalid spec length %d", path, specLen)
	}
	var spec MoENeedleV3Spec
	if err := json.Unmarshal(raw[off:off+int(specLen)], &spec); err != nil {
		return nil, fmt.Errorf("parse v3 spec %q: %w", path, err)
	}
	off += int(specLen)
	v3SyncSpec(&spec)
	if spec.FormatVersion != int(moENeedleV3Version) {
		return nil, fmt.Errorf("v3 needle %q spec version %d, want %d", path, spec.FormatVersion, moENeedleV3Version)
	}
	count, err := readU32()
	if err != nil {
		return nil, err
	}
	projs := make([]backend.MoELoRAProjection, 0, count)
	for i := uint32(0); i < count; i++ {
		hdrLen, err := readU32()
		if err != nil {
			return nil, err
		}
		if int(hdrLen) > limit-off {
			return nil, fmt.Errorf("v3 needle %q record %d header out of bounds", path, i)
		}
		var rec moENeedleV3Record
		if err := json.Unmarshal(raw[off:off+int(hdrLen)], &rec); err != nil {
			return nil, fmt.Errorf("parse v3 record %q: %w", path, err)
		}
		off += int(hdrLen)
		payloadLen := int(rec.ABytes) + int(rec.BBytes) + int(rec.Q4Bytes)
		if payloadLen < 0 || payloadLen > limit-off {
			return nil, fmt.Errorf("v3 needle %q record %d payload out of bounds", path, i)
		}
		aRaw := raw[off : off+int(rec.ABytes)]
		off += int(rec.ABytes)
		bRaw := raw[off : off+int(rec.BBytes)]
		off += int(rec.BBytes)
		q4Raw := raw[off : off+int(rec.Q4Bytes)]
		off += int(rec.Q4Bytes)
		proj := backend.MoELoRAProjection{Layer: rec.Layer, Target: backend.MoENeedleTarget(rec.Target), InDim: rec.InDim, OutDim: rec.OutDim, Rank: rec.Rank, Scale: rec.Scale, DType: rec.DType}
		if rec.Target != "" && !backend.ValidMoENeedleTarget(proj.Target) {
			return nil, fmt.Errorf("v3 needle %q record %d invalid target %q", path, i, rec.Target)
		}
		switch rec.DType {
		case "bf16":
			if rec.Rank > 0 && (int(rec.ABytes) != rec.Rank*rec.InDim*2 || int(rec.BBytes) != rec.OutDim*rec.Rank*2) {
				return nil, fmt.Errorf("v3 needle %q record %d bf16 size mismatch", path, i)
			}
			proj.ABF16 = make([]uint16, len(aRaw)/2)
			for j := range proj.ABF16 {
				proj.ABF16[j] = binary.LittleEndian.Uint16(aRaw[2*j:])
			}
			proj.BBF16 = make([]uint16, len(bRaw)/2)
			for j := range proj.BBF16 {
				proj.BBF16[j] = binary.LittleEndian.Uint16(bRaw[2*j:])
			}
		case "f32":
			if rec.Rank > 0 && (int(rec.ABytes) != rec.Rank*rec.InDim*4 || int(rec.BBytes) != rec.OutDim*rec.Rank*4) {
				return nil, fmt.Errorf("v3 needle %q record %d f32 size mismatch", path, i)
			}
			proj.AF32 = make([]float32, len(aRaw)/4)
			for j := range proj.AF32 {
				proj.AF32[j] = math.Float32frombits(binary.LittleEndian.Uint32(aRaw[4*j:]))
			}
			proj.BF32 = make([]float32, len(bRaw)/4)
			for j := range proj.BF32 {
				proj.BF32[j] = math.Float32frombits(binary.LittleEndian.Uint32(bRaw[4*j:]))
			}
		case "q4":
			if rec.Rank > 0 {
				aCodesLen := rec.Rank * ((rec.InDim + 1) / 2)
				bCodesLen := rec.OutDim * ((rec.Rank + 1) / 2)
				if int(rec.Q4Bytes) != aCodesLen+bCodesLen {
					return nil, fmt.Errorf("v3 needle %q record %d q4 size mismatch", path, i)
				}
				gs := DefaultQ4GroupSize
				if gs <= 0 {
					gs = 64
				}
				aGroups := rec.Rank * ((rec.InDim + gs - 1) / gs)
				if len(rec.Q4Scales) < aGroups {
					return nil, fmt.Errorf("v3 needle %q record %d q4 scales missing", path, i)
				}
				aF, err := v3DecodeQ4Matrix(q4Raw[:aCodesLen], rec.Q4Scales[:aGroups], rec.Rank, rec.InDim)
				if err != nil {
					return nil, err
				}
				bScales := rec.Q4Scales[aGroups:]
				bF, err := v3DecodeQ4Matrix(q4Raw[aCodesLen:], bScales, rec.OutDim, rec.Rank)
				if err != nil {
					return nil, err
				}
				proj.AF32 = aF
				proj.BF32 = bF
				codes := append([]byte(nil), q4Raw...)
				proj.PackedQ4 = &backend.MoELoRAQ4{A: codes[:aCodesLen:aCodesLen], B: codes[aCodesLen:], AScales: rec.Q4Scales[:aGroups:aGroups], BScales: bScales}
			}
		case "bias", "":
		default:
			return nil, fmt.Errorf("v3 needle %q record %d unsupported dtype %q", path, i, rec.DType)
		}
		projs = append(projs, proj)
	}
	biasCount, err := readU32()
	if err != nil {
		return nil, err
	}
	for i := uint32(0); i < biasCount; i++ {
		layerU, err := readU32()
		if err != nil {
			return nil, err
		}
		layer := int(int32(layerU))
		if err := need(1); err != nil {
			return nil, err
		}
		tgtLen := int(raw[off])
		off++
		if err := need(tgtLen); err != nil {
			return nil, err
		}
		tgt := string(raw[off : off+tgtLen])
		off += tgtLen
		n, err := readU32()
		if err != nil {
			return nil, err
		}
		if int(n)*4 > limit-off {
			return nil, fmt.Errorf("v3 needle %q bias %d out of bounds", path, i)
		}
		vals := make([]float32, n)
		for j := range vals {
			vals[j] = math.Float32frombits(binary.LittleEndian.Uint32(raw[off+4*j:]))
		}
		off += int(n) * 4
		found := false
		for idx := range projs {
			if projs[idx].Layer == layer && string(projs[idx].Target) == tgt && len(projs[idx].BiasDelta) == 0 {
				projs[idx].BiasDelta = vals
				found = true
				break
			}
		}
		if !found && tgt != "" {
			projs = append(projs, backend.MoELoRAProjection{Layer: layer, Target: backend.MoENeedleTarget(tgt), BiasDelta: vals, DType: "bias", OutDim: int(n)})
		}
	}
	if off != limit {
		return nil, fmt.Errorf("v3 needle %q trailing payload bytes %d", path, limit-off)
	}
	shaHex := hex.EncodeToString(sum[:])
	weights := backend.MoELoRAWeights{AdapterID: spec.ID, Digest: shaHex, InferenceClass: string(spec.InferenceClass), Projections: projs}
	return &MoENeedleV3{Spec: spec, Weights: weights, PayloadSHA256: shaHex}, nil
}

// Hashes looped geometry canonically.
func ComputeLoopedGeometryHash(cfg LoopedMoEConfig) string {
	c := cfg
	c.resolveAliases()
	c.normalizeLayerTypes()
	c.syncAliases()
	canonical := fmt.Sprintf("eos.loopedMoE.geom.v3|h=%d|l=%d|vocab=%d|unpadded=%d|heads=%d|kv=%d|hd=%d|swa_heads=%d|swa_kv=%d|swa_hd=%d|slide=%d|drel=%d|rel=%d|logfloor=%d|logalpha=%g|eps=%g|qkclip=%g|relclip=%g|sconv=%d|conv=%d|block=%d|experts=%d|topk=%d|inter=%d|gatecap=%g|upcap=%g|finalcap=%g|route=%g|scoring=%s|loop=%d,%d,%d,gate=%d|types=%s|local=%v", c.HiddenSize, c.numLayers(), c.VocabSize, c.UnpaddedVocabSize, c.attentionHeads(), c.kvHeads(), c.headWidth(), c.swaAttentionHeads(), c.swaKVHeads(), c.swaHeadWidth(), c.slidingWindowSize(), c.DRel, c.RelExtent, c.LogScalingNFloor, c.LogScalingAlpha, c.RMSNormEpsilon, c.QKL2ClipThreshold, c.RelL2ClipThreshold, c.SConvKernel, c.ConvKernel, c.AttnResBlockSize, c.numExperts(), c.expertsPerToken(), c.moeIntermediate(), c.gateSoftcap(), c.upSoftcap(), c.FinalLogitSoftcapping, c.RouteScale, c.scoringFunc(), c.loopStart(), c.loopEnd(), c.loopPasses(), c.effectiveGateRank(), strings.Join(c.LayerTypes, ","), c.LocalLayerIDs)
	sum := sha256.Sum256([]byte(canonical))
	return hex.EncodeToString(sum[:])
}

// Saves v3 needle file.
func SaveMoENeedleV3(path string, needle *MoENeedleV3) error {
	if strings.TrimSpace(path) == "" {
		return fmt.Errorf("v3 needle path is required")
	}
	out, err := marshalMoENeedleV3(needle)
	if err != nil {
		return err
	}
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("create needle dir: %w", err)
	}
	tmpFile, err := os.CreateTemp(dir, ".eosn-v3-*.tmp")
	if err != nil {
		return fmt.Errorf("create temp v3 needle: %w", err)
	}
	tmpName := tmpFile.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpName)
		}
	}()
	if _, err := tmpFile.Write(out); err != nil {
		_ = tmpFile.Close()
		return err
	}
	if err := tmpFile.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpName, path); err != nil {
		return err
	}
	cleanup = false
	shaHex := hex.EncodeToString(out[len(out)-32:])
	needle.PayloadSHA256 = shaHex
	if needle.Weights.Digest == "" {
		needle.Weights.Digest = shaHex
	}
	return nil
}

// Loads v3 needle file.
func LoadMoENeedleV3(path string) (*MoENeedleV3, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read v3 needle: %w", err)
	}
	return parseMoENeedleV3(raw, path)
}

// Inspects v3 needle file.
func InspectMoENeedleV3(path string) (*MoENeedleV3, error) {
	return LoadMoENeedleV3(path)
}

// Converts needle payloads to q4.
func QuantizeMoENeedleToQ4(src *MoENeedleV3) (*MoENeedleV3, error) {
	if src == nil {
		return nil, fmt.Errorf("nil v3 needle")
	}
	out := &MoENeedleV3{Spec: src.Spec}
	v3SyncSpec(&out.Spec)
	out.Weights.AdapterID = src.Weights.AdapterID
	out.Weights.InferenceClass = src.Weights.InferenceClass
	for _, p := range src.Weights.Projections {
		cp := p
		cp.AF32 = append([]float32(nil), p.AF32...)
		cp.BF32 = append([]float32(nil), p.BF32...)
		cp.ABF16 = append([]uint16(nil), p.ABF16...)
		cp.BBF16 = append([]uint16(nil), p.BBF16...)
		cp.BiasDelta = append([]float32(nil), p.BiasDelta...)
		if cp.Rank > 0 {
			aF, bF, err := v3ProjF32AB(cp)
			if err != nil {
				return nil, err
			}
			aCodes, aScales, err := v3QuantizeQ4Matrix(aF, cp.Rank, cp.InDim)
			if err != nil {
				return nil, err
			}
			bCodes, bScales, err := v3QuantizeQ4Matrix(bF, cp.OutDim, cp.Rank)
			if err != nil {
				return nil, err
			}
			aDeq, err := v3DecodeQ4Matrix(aCodes, aScales, cp.Rank, cp.InDim)
			if err != nil {
				return nil, err
			}
			bDeq, err := v3DecodeQ4Matrix(bCodes, bScales, cp.OutDim, cp.Rank)
			if err != nil {
				return nil, err
			}
			cp.AF32 = aDeq
			cp.BF32 = bDeq
			cp.ABF16 = nil
			cp.BBF16 = nil
			cp.PackedQ4 = &backend.MoELoRAQ4{A: aCodes, B: bCodes, AScales: aScales, BScales: bScales}
			cp.DType = "q4"
			if cp.Scale == 0 {
				cp.Scale = v3ProjScaleForSpec(cp, out.Spec)
			}
		}
		out.Weights.Projections = append(out.Weights.Projections, cp)
	}
	out.Spec.QuantFormat = "q4"
	raw, err := marshalMoENeedleV3(out)
	if err != nil {
		return nil, err
	}
	shaHex := hex.EncodeToString(raw[len(raw)-32:])
	out.PayloadSHA256 = shaHex
	out.Weights.Digest = shaHex
	return out, nil
}

// Merges LoRA delta into q4 matrix.
func MergeMoENeedleIntoDenseQ4(matrix []byte, scales []float32, rows, cols int, proj backend.MoELoRAProjection) ([]byte, []float32, error) {
	if rows <= 0 || cols <= 0 {
		return nil, nil, fmt.Errorf("invalid dense q4 shape %dx%d", rows, cols)
	}
	if proj.InDim != cols || proj.OutDim != rows || proj.Rank <= 0 {
		return nil, nil, fmt.Errorf("projection %s dims %d->%d rank %d mismatch dense %dx%d", proj.Target, proj.InDim, proj.OutDim, proj.Rank, rows, cols)
	}
	gs := DefaultQ4GroupSize
	if gs <= 0 {
		gs = 64
	}
	bytesPerRow := (cols + 1) / 2
	groupsPerRow := (cols + gs - 1) / gs
	if len(matrix) != rows*bytesPerRow {
		return nil, nil, fmt.Errorf("dense q4 codes len %d, want %d", len(matrix), rows*bytesPerRow)
	}
	if len(scales) != rows*groupsPerRow {
		return nil, nil, fmt.Errorf("dense q4 scales len %d, want %d", len(scales), rows*groupsPerRow)
	}
	vals, err := v3DecodeQ4Matrix(matrix, scales, rows, cols)
	if err != nil {
		return nil, nil, err
	}
	aF, bF, err := v3ProjF32AB(proj)
	if err != nil {
		return nil, nil, err
	}
	scale := proj.Scale
	if scale == 0 && proj.Rank > 0 {
		scale = 1
	}
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			var dot float32
			for k := 0; k < proj.Rank; k++ {
				dot += bF[r*proj.Rank+k] * aF[k*cols+c]
			}
			vals[r*cols+c] += scale * dot
		}
	}
	w, err := QuantizeLinearWeight(rows, cols, vals, WeightFormatQ4, DefaultQ4GroupSize)
	if err != nil {
		return nil, nil, err
	}
	return append([]byte(nil), w.Q4...), append([]float32(nil), w.Scales...), nil
}

func v3ParsePEFTLayer(module string) int {
	parts := strings.Split(module, ".")
	for i, part := range parts {
		low := strings.ToLower(part)
		if (low == "layers" || low == "layer") && i+1 < len(parts) {
			if n, err := strconv.Atoi(parts[i+1]); err == nil {
				return n
			}
		}
		if strings.HasPrefix(low, "layers") || strings.HasPrefix(low, "layer") {
			numPart := strings.TrimLeft(low, "layer"+"s")
			if numPart != "" {
				if n, err := strconv.Atoi(numPart); err == nil {
					return n
				}
			}
		}
	}
	return -1
}

func v3MapPEFTModule(module string) (backend.MoENeedleTarget, bool) {
	low := strings.ToLower(module)
	switch {
	case strings.Contains(low, "lm_head") || strings.Contains(low, "unembed") || strings.Contains(low, "embed_tokens") || strings.Contains(low, "vocab"):
		return backend.MoETargetVocabHead, true
	case strings.Contains(low, "ctrl_attn") || strings.Contains(low, "controllers.attn") || strings.Contains(low, "ctrl.attn"):
		return backend.MoETargetCtrlAttn, true
	case strings.Contains(low, "ctrl_k") || strings.Contains(low, "controllers.k") || strings.Contains(low, "ctrl.k"):
		return backend.MoETargetCtrlK, true
	case strings.Contains(low, "ctrl_v") || strings.Contains(low, "controllers.v") || strings.Contains(low, "ctrl.v"):
		return backend.MoETargetCtrlV, true
	case strings.Contains(low, "ctrl_mlp") || strings.Contains(low, "controllers.mlp") || strings.Contains(low, "ctrl.mlp"):
		return backend.MoETargetCtrlMLP, true
	case strings.Contains(low, "router"):
		if strings.Contains(low, "bias") {
			return backend.MoETargetRouterBias, true
		}
		return backend.MoETargetRouter, true
	case strings.Contains(low, "q_proj") || strings.Contains(low, ".wq") || strings.HasSuffix(low, ".q"):
		return backend.MoETargetAttnQ, true
	case strings.Contains(low, "k_proj") || strings.Contains(low, ".wk") || strings.HasSuffix(low, ".k"):
		return backend.MoETargetAttnK, true
	case strings.Contains(low, "v_proj") || strings.Contains(low, ".wv") || strings.HasSuffix(low, ".v"):
		return backend.MoETargetAttnV, true
	case strings.Contains(low, "gate_proj"):
		if strings.Contains(low, "mlp") {
			return backend.MoETargetMLPParallel, true
		}
		return backend.MoETargetAttnGate, true
	case strings.Contains(low, "out_proj") || strings.Contains(low, "o_proj") || strings.Contains(low, ".wo"):
		return backend.MoETargetAttnOut, true
	case strings.Contains(low, "mlp"):
		return backend.MoETargetMLPParallel, true
	default:
		return "", false
	}
}

func v3ParsePEFTKey(name string) (module, side string, ok bool) {
	trimmed := strings.TrimSpace(name)
	for _, prefix := range []string{"base_model.model.", "base_model.", "model.language_model.", "model.llm.", "model."} {
		if strings.HasPrefix(trimmed, prefix) {
			trimmed = strings.TrimPrefix(trimmed, prefix)
			break
		}
	}
	for _, marker := range []struct{ text, side string }{{".lora_embedding_A", "A"}, {".lora_embedding_B", "B"}, {"lora_embedding_A", "A"}, {"lora_embedding_B", "B"}, {".lora_A", "A"}, {".lora_B", "B"}} {
		if idx := strings.Index(trimmed, marker.text); idx > 0 {
			mod := strings.TrimSuffix(trimmed[:idx], ".")
			return mod, marker.side, true
		}
	}
	return "", "", false
}

// Imports PEFT adapter directory.
func ImportPEFTToMoENeedleV3(adapterDir string, spec MoENeedleV3Spec) (*MoENeedleV3, error) {
	if strings.TrimSpace(adapterDir) == "" {
		return nil, fmt.Errorf("PEFT adapter directory is required")
	}
	var adapterCfg hfPEFTAdapterConfig
	if cfgBytes, err := os.ReadFile(filepath.Join(adapterDir, "adapter_config.json")); err == nil {
		if err := json.Unmarshal(cfgBytes, &adapterCfg); err != nil {
			return nil, fmt.Errorf("parse adapter_config.json: %w", err)
		}
	} else if !os.IsNotExist(err) {
		return nil, fmt.Errorf("read adapter_config.json: %w", err)
	}
	if adapterCfg.PEFTType != "" && !strings.EqualFold(adapterCfg.PEFTType, "LORA") {
		return nil, fmt.Errorf("unsupported PEFT type %q (want LORA)", adapterCfg.PEFTType)
	}
	if specBytes, err := os.ReadFile(filepath.Join(adapterDir, "needle_spec.json")); err == nil {
		var fileSpec MoENeedleV3Spec
		if err := json.Unmarshal(specBytes, &fileSpec); err != nil {
			return nil, fmt.Errorf("parse needle_spec.json: %w", err)
		}
		if spec.ID == "" {
			spec.NeedleSpec.ID = fileSpec.ID
		}
		if spec.Name == "" {
			spec.Name = fileSpec.Name
		}
		if spec.BaseModel == "" && fileSpec.BaseModel != "" {
			spec.BaseModel = fileSpec.BaseModel
		}
		if spec.GeometryHash == "" {
			spec.GeometryHash = fileSpec.GeometryHash
		}
		if spec.OperatorABI == "" {
			spec.OperatorABI = fileSpec.OperatorABI
		}
		if spec.Rank == 0 {
			spec.Rank = fileSpec.Rank
			if spec.Rank == 0 {
				spec.Rank = fileSpec.NeedleSpec.Rank
			}
		}
		if spec.Alpha == 0 {
			spec.Alpha = fileSpec.Alpha
			if spec.Alpha == 0 {
				spec.Alpha = fileSpec.NeedleSpec.Alpha
			}
		}
	} else if !os.IsNotExist(err) {
		return nil, fmt.Errorf("read needle_spec.json: %w", err)
	}
	collection, err := readLMSafeTensorsCollectionFromDir(adapterDir)
	if err != nil {
		return nil, fmt.Errorf("read PEFT safetensors collection: %w", err)
	}
	if len(collection.Tensors) == 0 {
		return nil, fmt.Errorf("no tensors found in PEFT directory %q", adapterDir)
	}
	names := make([]string, 0, len(collection.Tensors))
	for name := range collection.Tensors {
		names = append(names, name)
	}
	sort.Strings(names)
	loaded, err := LoadSafeTensorFloat32Data(collection, filepath.Dir(collection.Path), names)
	if err != nil {
		return nil, fmt.Errorf("load PEFT safetensors data: %w", err)
	}
	type abPair struct {
		module string
		layer  int
		target backend.MoENeedleTarget
		rank   int
		inDim  int
		outDim int
		aVals  []float32
		bVals  []float32
	}
	pairs := make(map[string]*abPair)
	var order []string
	var biasProjs []abPair
	biasSeen := make(map[string]bool)
	for _, name := range names {
		lowName := strings.ToLower(name)
		isLoRA, _, _ := v3ParsePEFTKey(name)
		_ = isLoRA
		if strings.Contains(lowName, "router") && strings.Contains(lowName, "bias") && !strings.Contains(lowName, "lora") {
			mod, _, _ := v3ParsePEFTKey(name)
			_ = mod
			layer := v3ParsePEFTLayer(name)
			key := fmt.Sprintf("bias:%d", layer)
			if biasSeen[key] {
				continue
			}
			biasSeen[key] = true
			td := loaded[name]
			biasProjs = append(biasProjs, abPair{module: name, layer: layer, target: backend.MoETargetRouterBias, outDim: len(td.Values), aVals: td.Values})
			continue
		}
		module, side, ok := v3ParsePEFTKey(name)
		if !ok {
			continue
		}
		target, mapped := v3MapPEFTModule(module)
		if !mapped {
			return nil, fmt.Errorf("PEFT tensor %q unsupported module %q", name, module)
		}
		layer := v3ParsePEFTLayer(module)
		td := loaded[name]
		if len(td.Shape) != 2 {
			return nil, fmt.Errorf("PEFT tensor %q shape %v must be 2D", name, td.Shape)
		}
		key := module
		p := pairs[key]
		if p == nil {
			p = &abPair{module: module, layer: layer, target: target}
			pairs[key] = p
			order = append(order, key)
		}
		switch side {
		case "A":
			rank, inDim := int(td.Shape[0]), int(td.Shape[1])
			if rank <= 0 || inDim <= 0 || len(td.Values) != rank*inDim {
				return nil, fmt.Errorf("PEFT tensor %q invalid lora_A shape %v", name, td.Shape)
			}
			if p.rank != 0 && p.rank != rank {
				return nil, fmt.Errorf("PEFT module %q rank mismatch", module)
			}
			if p.inDim != 0 && p.inDim != inDim {
				return nil, fmt.Errorf("PEFT module %q in dim mismatch", module)
			}
			p.rank = rank
			p.inDim = inDim
			p.aVals = td.Values
		case "B":
			outDim, rank := int(td.Shape[0]), int(td.Shape[1])
			if rank <= 0 || outDim <= 0 || len(td.Values) != outDim*rank {
				return nil, fmt.Errorf("PEFT tensor %q invalid lora_B shape %v", name, td.Shape)
			}
			if p.rank != 0 && p.rank != rank {
				return nil, fmt.Errorf("PEFT module %q rank mismatch", module)
			}
			if p.outDim != 0 && p.outDim != outDim {
				return nil, fmt.Errorf("PEFT module %q out dim mismatch", module)
			}
			p.rank = rank
			p.outDim = outDim
			p.bVals = td.Values
		}
	}
	if len(pairs) == 0 && len(biasProjs) == 0 {
		return nil, fmt.Errorf("no supported LoRA tensors found in %q", adapterDir)
	}
	if spec.Rank == 0 {
		spec.Rank = spec.NeedleSpec.Rank
	}
	if spec.Rank == 0 {
		spec.Rank = adapterCfg.R
	}
	if spec.Rank == 0 {
		for _, key := range order {
			if pairs[key].rank > 0 {
				spec.Rank = pairs[key].rank
				break
			}
		}
	}
	if spec.Alpha == 0 {
		spec.Alpha = spec.NeedleSpec.Alpha
	}
	if spec.Alpha == 0 {
		spec.Alpha = adapterCfg.LoraAlpha
	}
	if spec.Alpha == 0 && spec.Rank > 0 {
		spec.Alpha = float32(spec.Rank)
	}
	if spec.ID == "" {
		spec.ID = filepath.Base(filepath.Clean(adapterDir))
	}
	if spec.Name == "" && spec.NeedleSpec.Name == "" {
		spec.Name = spec.ID
	}
	if spec.BaseModel == "" {
		spec.BaseModel = adapterCfg.BaseModelNameOrPath
	}
	v3SyncSpec(&spec)
	spec.FormatVersion = int(moENeedleV3Version)
	if strings.TrimSpace(spec.OperatorABI) == "" {
		spec.OperatorABI = loopedMoELoRAOperatorABI
	}
	if spec.InferenceClass == "" {
		spec.InferenceClass = InferenceClassLoopedHybridMoE
	}
	if strings.TrimSpace(spec.QuantFormat) == "" {
		spec.QuantFormat = "bf16"
	}
	sort.Strings(order)
	var projs []backend.MoELoRAProjection
	targetSet := make(map[string]struct{})
	for _, key := range order {
		p := pairs[key]
		if len(p.aVals) == 0 || len(p.bVals) == 0 {
			return nil, fmt.Errorf("PEFT module %q missing lora_A or lora_B tensor", p.module)
		}
		if p.rank <= 0 {
			return nil, fmt.Errorf("PEFT module %q missing rank", p.module)
		}
		alpha := spec.Alpha
		if alpha == 0 {
			alpha = float32(p.rank)
		}
		scale := alpha / float32(p.rank)
		projs = append(projs, backend.MoELoRAProjection{Layer: p.layer, Target: p.target, InDim: p.inDim, OutDim: p.outDim, Rank: p.rank, Scale: scale, DType: "bf16", ABF16: f32ToBF16Slice(p.aVals), BBF16: f32ToBF16Slice(p.bVals)})
		targetSet[string(p.target)] = struct{}{}
	}
	for _, bp := range biasProjs {
		projs = append(projs, backend.MoELoRAProjection{Layer: bp.layer, Target: backend.MoETargetRouterBias, OutDim: bp.outDim, Scale: 0, DType: "bias", BiasDelta: append([]float32(nil), bp.aVals...)})
		targetSet[string(backend.MoETargetRouterBias)] = struct{}{}
	}
	if len(spec.Targets) == 0 {
		for tgt := range targetSet {
			spec.Targets = append(spec.Targets, tgt)
		}
		sort.Strings(spec.Targets)
	}
	needle := &MoENeedleV3{Spec: spec, Weights: backend.MoELoRAWeights{AdapterID: spec.ID, InferenceClass: string(spec.InferenceClass), Projections: projs}}
	raw, err := marshalMoENeedleV3(needle)
	if err != nil {
		return nil, err
	}
	shaHex := hex.EncodeToString(raw[len(raw)-32:])
	needle.PayloadSHA256 = shaHex
	needle.Weights.Digest = shaHex
	return needle, nil
}
