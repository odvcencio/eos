package eosruntime

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

// v3TestNormVec returns deterministic Gaussian values scaled by scale.
func v3TestNormVec(rng *rand.Rand, n int, scale float32) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(rng.NormFloat64()) * scale
	}
	return v
}

// v3TestUniformVec returns deterministic uniform values in (-bound, bound).
// Uniform data has a small crest factor, which keeps Q4 round-trip error
// well behaved relative to the signal magnitude.
func v3TestUniformVec(rng *rand.Rand, n int, bound float32) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = (rng.Float32()*2 - 1) * bound
	}
	return v
}

// v3TestDyadicVec returns multiples of 0.25 in [-1.75, 1.75]. Every value is
// exactly representable in BF16, so BF16 round-trips must be bit-exact.
func v3TestDyadicVec(n int, seed int) []float32 {
	v := make([]float32, n)
	for i := range v {
		k := ((i + seed*3) % 15) - 7
		v[i] = float32(k) * 0.25
	}
	return v
}

func v3TestF32Proj(rng *rand.Rand, layer int, target backend.MoENeedleTarget, inDim, outDim, rank int, scale float32, bias []float32) backend.MoELoRAProjection {
	return backend.MoELoRAProjection{
		Layer: layer, Target: target, InDim: inDim, OutDim: outDim, Rank: rank, Scale: scale, DType: "f32",
		AF32:      v3TestNormVec(rng, rank*inDim, 0.1),
		BF32:      v3TestNormVec(rng, outDim*rank, 0.1),
		BiasDelta: append([]float32(nil), bias...),
	}
}

func v3TestBF16Proj(rng *rand.Rand, layer int, target backend.MoENeedleTarget, inDim, outDim, rank int, scale float32, bias []float32) backend.MoELoRAProjection {
	aF := v3TestNormVec(rng, rank*inDim, 0.1)
	bF := v3TestNormVec(rng, outDim*rank, 0.1)
	return backend.MoELoRAProjection{
		Layer: layer, Target: target, InDim: inDim, OutDim: outDim, Rank: rank, Scale: scale, DType: "bf16",
		ABF16:     f32ToBF16Slice(aF),
		BBF16:     f32ToBF16Slice(bF),
		BiasDelta: append([]float32(nil), bias...),
	}
}

func v3TestFindProj(t *testing.T, projs []backend.MoELoRAProjection, target backend.MoENeedleTarget, layer int) backend.MoELoRAProjection {
	t.Helper()
	for _, p := range projs {
		if p.Target == target && p.Layer == layer {
			return p
		}
	}
	t.Fatalf("projection target=%s layer=%d not found among %d projections", target, layer, len(projs))
	return backend.MoELoRAProjection{}
}

func v3TestAssertF32Equal(t *testing.T, label string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s len %d, want %d", label, len(got), len(want))
	}
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("%s[%d] = %v (bits %08x), want %v (bits %08x)", label, i, got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
		}
	}
}

func v3TestAssertU16Equal(t *testing.T, label string, got, want []uint16) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s len %d, want %d", label, len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("%s[%d] = %04x, want %04x", label, i, got[i], want[i])
		}
	}
}

// v3TestDecodeQ4 dequantises a rows x cols Q4 matrix using LinearWeight,
// mirroring the decoding path used by the v3 needle code.
func v3TestDecodeQ4(t *testing.T, codes []byte, scales []float32, rows, cols int) []float32 {
	t.Helper()
	w := &LinearWeight{Rows: rows, Cols: cols, Format: WeightFormatQ4, GroupSize: DefaultQ4GroupSize, Q4: codes, Scales: scales}
	out := make([]float32, rows*cols)
	row := make([]float32, cols)
	for r := 0; r < rows; r++ {
		if err := w.LookupRow(r, row); err != nil {
			t.Fatalf("decode q4 row %d: %v", r, err)
		}
		copy(out[r*cols:], row)
	}
	return out
}

type v3TestSTTensor struct {
	name  string
	shape []int
	data  []float32
}

// v3TestWriteSafetensors writes a standard F32 safetensors file: an 8-byte
// little-endian header length, a JSON header padded to a multiple of 8
// bytes, then the raw float32 payload in sorted-name order.
func v3TestWriteSafetensors(t *testing.T, path string, tensors []v3TestSTTensor) {
	t.Helper()
	sorted := append([]v3TestSTTensor(nil), tensors...)
	for i := 0; i < len(sorted); i++ {
		for j := i + 1; j < len(sorted); j++ {
			if sorted[j].name < sorted[i].name {
				sorted[i], sorted[j] = sorted[j], sorted[i]
			}
		}
	}
	header := map[string]any{"__metadata__": map[string]string{"format": "pt"}}
	var payload []byte
	for _, tensor := range sorted {
		start := int64(len(payload))
		for _, v := range tensor.data {
			var b [4]byte
			binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
			payload = append(payload, b[:]...)
		}
		header[tensor.name] = map[string]any{
			"dtype":        "F32",
			"shape":        tensor.shape,
			"data_offsets": []int64{start, int64(len(payload))},
		}
	}
	headerBytes, err := json.Marshal(header)
	if err != nil {
		t.Fatalf("marshal safetensors header: %v", err)
	}
	if rem := len(headerBytes) % 8; rem != 0 {
		headerBytes = append(headerBytes, bytes.Repeat([]byte{' '}, 8-rem)...)
	}
	var buf []byte
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(headerBytes)))
	buf = append(buf, lenBuf[:]...)
	buf = append(buf, headerBytes...)
	buf = append(buf, payload...)
	if err := os.WriteFile(path, buf, 0o644); err != nil {
		t.Fatalf("write safetensors %s: %v", path, err)
	}
}

func TestMoENeedleV3RoundTripAndTamper(t *testing.T) {
	rng := rand.New(rand.NewSource(99))
	spec := MoENeedleV3Spec{
		NeedleSpec: NeedleSpec{
			ID:          "moe-needle-v3-roundtrip",
			Name:        "MoE Needle V3 Roundtrip",
			Description: "synthetic v3 roundtrip fixture",
			Category:    "test",
			BaseModel:   "synthetic-looped-moe",
			Rank:        2,
			Alpha:       8,
			Targets:     []string{"attn_out", "attn_q", "ctrl_attn", "mlp_parallel", "router", "router_bias", "vocab_head"},
		},
		FormatVersion:  3,
		InferenceClass: InferenceClassLoopedHybridMoE,
		BaseModel:      "synthetic-looped-moe",
		GeometryHash:   strings.Repeat("0123456789abcdef", 4),
		OperatorABI:    loopedMoELoRAOperatorABI,
		QuantFormat:    "mixed",
		Rank:           2,
		Alpha:          8,
	}
	// Deliberately unordered: marshaling sorts by (layer, target, dims) and
	// the loader must return every projection intact regardless. The needle
	// mixes BF16 payloads, F32 payloads, a LoRA router with a bias delta, a
	// bias-only router_bias projection, and a vocab_head on layer -1.
	projs := []backend.MoELoRAProjection{
		v3TestF32Proj(rng, -1, backend.MoETargetVocabHead, 8, 10, 2, 0.5, nil),
		{Layer: 2, Target: backend.MoETargetRouterBias, OutDim: 4, DType: "bias", BiasDelta: []float32{0.25, -0.5, 0.75, -1}},
		v3TestBF16Proj(rng, 0, backend.MoETargetAttnQ, 8, 6, 2, 4, nil),
		v3TestBF16Proj(rng, 3, backend.MoETargetCtrlAttn, 8, 8, 2, 4, nil),
		v3TestF32Proj(rng, 1, backend.MoETargetMLPParallel, 8, 12, 2, 4, nil),
		v3TestF32Proj(rng, 1, backend.MoETargetAttnOut, 6, 8, 2, 4, nil),
		v3TestF32Proj(rng, 2, backend.MoETargetRouter, 8, 4, 2, 2, []float32{0.125, -0.25, 0.375, -0.5}),
	}
	needle := &MoENeedleV3{
		Spec: spec,
		Weights: backend.MoELoRAWeights{
			AdapterID:      spec.ID,
			InferenceClass: string(spec.InferenceClass),
			Projections:    projs,
		},
	}

	dir := t.TempDir()
	path := filepath.Join(dir, "nested", "roundtrip.eosn")
	if err := SaveMoENeedleV3(path, needle); err != nil {
		t.Fatalf("SaveMoENeedleV3: %v", err)
	}
	if len(needle.PayloadSHA256) != 64 {
		t.Fatalf("SaveMoENeedleV3 PayloadSHA256 = %q, want 64 hex chars", needle.PayloadSHA256)
	}
	if _, err := hex.DecodeString(needle.PayloadSHA256); err != nil {
		t.Fatalf("SaveMoENeedleV3 PayloadSHA256 is not hex: %v", err)
	}
	if needle.Weights.Digest != needle.PayloadSHA256 {
		t.Fatalf("SaveMoENeedleV3 Weights.Digest = %q, want PayloadSHA256 %q", needle.Weights.Digest, needle.PayloadSHA256)
	}

	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read saved needle: %v", err)
	}
	if len(raw) < 52 {
		t.Fatalf("saved needle too small: %d bytes", len(raw))
	}
	if string(raw[0:4]) != "EOSN" {
		t.Fatalf("saved needle magic = %q, want EOSN", string(raw[0:4]))
	}
	if v := binary.LittleEndian.Uint32(raw[4:8]); v != moENeedleV3Version {
		t.Fatalf("saved needle version = %d, want %d", v, moENeedleV3Version)
	}
	sum := sha256.Sum256(raw[:len(raw)-32])
	if hex.EncodeToString(sum[:]) != needle.PayloadSHA256 {
		t.Fatalf("SHA-256 of payload = %s, want PayloadSHA256 %s", hex.EncodeToString(sum[:]), needle.PayloadSHA256)
	}
	if hex.EncodeToString(raw[len(raw)-32:]) != needle.PayloadSHA256 {
		t.Fatalf("trailing checksum = %s, want PayloadSHA256 %s", hex.EncodeToString(raw[len(raw)-32:]), needle.PayloadSHA256)
	}

	loaded, err := LoadMoENeedleV3(path)
	if err != nil {
		t.Fatalf("LoadMoENeedleV3: %v", err)
	}
	inspected, err := InspectMoENeedleV3(path)
	if err != nil {
		t.Fatalf("InspectMoENeedleV3: %v", err)
	}
	if inspected.PayloadSHA256 != loaded.PayloadSHA256 || inspected.Spec.ID != loaded.Spec.ID || len(inspected.Weights.Projections) != len(loaded.Weights.Projections) {
		t.Fatalf("InspectMoENeedleV3 disagrees with LoadMoENeedleV3: inspect sha=%q id=%q projs=%d, load sha=%q id=%q projs=%d",
			inspected.PayloadSHA256, inspected.Spec.ID, len(inspected.Weights.Projections), loaded.PayloadSHA256, loaded.Spec.ID, len(loaded.Weights.Projections))
	}

	ls := loaded.Spec
	if ls.ID != spec.ID || ls.NeedleSpec.ID != spec.ID {
		t.Fatalf("loaded ID = %q/%q, want %q", ls.ID, ls.NeedleSpec.ID, spec.ID)
	}
	if ls.Name != spec.Name || ls.Description != spec.Description || ls.Category != spec.Category {
		t.Fatalf("loaded name/description/category = %q/%q/%q, want %q/%q/%q", ls.Name, ls.Description, ls.Category, spec.Name, spec.Description, spec.Category)
	}
	if ls.BaseModel != spec.BaseModel || ls.NeedleSpec.BaseModel != spec.BaseModel {
		t.Fatalf("loaded BaseModel = %q/%q, want %q", ls.BaseModel, ls.NeedleSpec.BaseModel, spec.BaseModel)
	}
	if ls.FormatVersion != 3 {
		t.Fatalf("loaded FormatVersion = %d, want 3", ls.FormatVersion)
	}
	if ls.InferenceClass != spec.InferenceClass {
		t.Fatalf("loaded InferenceClass = %q, want %q", ls.InferenceClass, spec.InferenceClass)
	}
	if ls.GeometryHash != spec.GeometryHash {
		t.Fatalf("loaded GeometryHash = %q, want %q", ls.GeometryHash, spec.GeometryHash)
	}
	if ls.OperatorABI != spec.OperatorABI {
		t.Fatalf("loaded OperatorABI = %q, want %q", ls.OperatorABI, spec.OperatorABI)
	}
	if ls.QuantFormat != spec.QuantFormat {
		t.Fatalf("loaded QuantFormat = %q, want %q", ls.QuantFormat, spec.QuantFormat)
	}
	if ls.Rank != 2 || ls.NeedleSpec.Rank != 2 {
		t.Fatalf("loaded Rank = %d/%d, want 2", ls.Rank, ls.NeedleSpec.Rank)
	}
	if ls.Alpha != 8 || ls.NeedleSpec.Alpha != 8 {
		t.Fatalf("loaded Alpha = %v/%v, want 8", ls.Alpha, ls.NeedleSpec.Alpha)
	}
	if len(ls.Targets) != len(spec.Targets) {
		t.Fatalf("loaded Targets = %v, want %v", ls.Targets, spec.Targets)
	}
	for i := range spec.Targets {
		if ls.Targets[i] != spec.Targets[i] {
			t.Fatalf("loaded Targets[%d] = %q, want %q (all: %v)", i, ls.Targets[i], spec.Targets[i], ls.Targets)
		}
	}
	if loaded.PayloadSHA256 != needle.PayloadSHA256 {
		t.Fatalf("loaded PayloadSHA256 = %q, want %q", loaded.PayloadSHA256, needle.PayloadSHA256)
	}
	if loaded.Weights.Digest != loaded.PayloadSHA256 {
		t.Fatalf("loaded Weights.Digest = %q, want PayloadSHA256 %q", loaded.Weights.Digest, loaded.PayloadSHA256)
	}
	if loaded.Weights.AdapterID != spec.ID {
		t.Fatalf("loaded Weights.AdapterID = %q, want %q", loaded.Weights.AdapterID, spec.ID)
	}
	if loaded.Weights.InferenceClass != string(spec.InferenceClass) {
		t.Fatalf("loaded Weights.InferenceClass = %q, want %q", loaded.Weights.InferenceClass, string(spec.InferenceClass))
	}
	if len(loaded.Weights.Projections) != len(projs) {
		t.Fatalf("loaded %d projections, want %d", len(loaded.Weights.Projections), len(projs))
	}

	coverage := []struct {
		target backend.MoENeedleTarget
		layer  int
	}{
		{backend.MoETargetAttnQ, 0},
		{backend.MoETargetAttnOut, 1},
		{backend.MoETargetMLPParallel, 1},
		{backend.MoETargetRouter, 2},
		{backend.MoETargetRouterBias, 2},
		{backend.MoETargetCtrlAttn, 3},
		{backend.MoETargetVocabHead, -1},
	}
	for _, cov := range coverage {
		_ = v3TestFindProj(t, loaded.Weights.Projections, cov.target, cov.layer)
	}

	for _, exp := range projs {
		got := v3TestFindProj(t, loaded.Weights.Projections, exp.Target, exp.Layer)
		label := fmt.Sprintf("%s/layer%d", exp.Target, exp.Layer)
		if got.InDim != exp.InDim || got.OutDim != exp.OutDim || got.Rank != exp.Rank || got.DType != exp.DType || got.Scale != exp.Scale {
			t.Fatalf("%s header mismatch: got in=%d out=%d rank=%d dtype=%q scale=%v, want in=%d out=%d rank=%d dtype=%q scale=%v",
				label, got.InDim, got.OutDim, got.Rank, got.DType, got.Scale, exp.InDim, exp.OutDim, exp.Rank, exp.DType, exp.Scale)
		}
		switch exp.DType {
		case "bf16":
			v3TestAssertU16Equal(t, label+" A-BF16", got.ABF16, exp.ABF16)
			v3TestAssertU16Equal(t, label+" B-BF16", got.BBF16, exp.BBF16)
			if len(got.AF32) != 0 || len(got.BF32) != 0 {
				t.Fatalf("%s bf16 projection unexpectedly carries F32 payload (%d/%d values)", label, len(got.AF32), len(got.BF32))
			}
			// The decoded BF16 values must also match decoding the originals.
			v3TestAssertF32Equal(t, label+" A-decoded", v3BF16ToF32Slice(got.ABF16), v3BF16ToF32Slice(exp.ABF16))
			v3TestAssertF32Equal(t, label+" B-decoded", v3BF16ToF32Slice(got.BBF16), v3BF16ToF32Slice(exp.BBF16))
		case "f32":
			v3TestAssertF32Equal(t, label+" A-F32", got.AF32, exp.AF32)
			v3TestAssertF32Equal(t, label+" B-F32", got.BF32, exp.BF32)
			if len(got.ABF16) != 0 || len(got.BBF16) != 0 {
				t.Fatalf("%s f32 projection unexpectedly carries BF16 payload (%d/%d values)", label, len(got.ABF16), len(got.BBF16))
			}
		case "bias":
			if len(got.AF32) != 0 || len(got.BF32) != 0 || len(got.ABF16) != 0 || len(got.BBF16) != 0 {
				t.Fatalf("%s bias-only projection unexpectedly carries A/B payload", label)
			}
		default:
			t.Fatalf("%s unexpected fixture dtype %q", label, exp.DType)
		}
		if len(exp.BiasDelta) > 0 {
			v3TestAssertF32Equal(t, label+" BiasDelta", got.BiasDelta, exp.BiasDelta)
		} else if len(got.BiasDelta) != 0 {
			t.Fatalf("%s unexpectedly gained BiasDelta %v, want none", label, got.BiasDelta)
		}
	}

	// Flip one payload byte (the last byte before the SHA-256 trailer): the
	// stored checksum no longer matches the recomputed digest.
	tampered := append([]byte(nil), raw...)
	tampered[len(tampered)-33] ^= 0xFF
	tamperPath := filepath.Join(dir, "tampered.eosn")
	if err := os.WriteFile(tamperPath, tampered, 0o644); err != nil {
		t.Fatalf("write tampered needle: %v", err)
	}
	if _, err := LoadMoENeedleV3(tamperPath); err == nil {
		t.Fatalf("LoadMoENeedleV3 accepted a needle with a flipped payload byte")
	} else if !strings.Contains(err.Error(), "checksum") {
		t.Fatalf("LoadMoENeedleV3 tampered error = %v, want a checksum error", err)
	}
	if _, err := InspectMoENeedleV3(tamperPath); err == nil || !strings.Contains(err.Error(), "checksum") {
		t.Fatalf("InspectMoENeedleV3 tampered error = %v, want a checksum error", err)
	}

	// Flip one byte of the checksum trailer itself.
	tamperedTrailer := append([]byte(nil), raw...)
	tamperedTrailer[len(tamperedTrailer)-1] ^= 0x01
	trailerPath := filepath.Join(dir, "tampered-trailer.eosn")
	if err := os.WriteFile(trailerPath, tamperedTrailer, 0o644); err != nil {
		t.Fatalf("write trailer-tampered needle: %v", err)
	}
	if _, err := LoadMoENeedleV3(trailerPath); err == nil {
		t.Fatalf("LoadMoENeedleV3 accepted a needle with a flipped checksum byte")
	} else if !strings.Contains(err.Error(), "checksum") {
		t.Fatalf("LoadMoENeedleV3 trailer-tamper error = %v, want a checksum error", err)
	}

	// The untouched file must still load.
	if _, err := LoadMoENeedleV3(path); err != nil {
		t.Fatalf("LoadMoENeedleV3 after tampering copies: %v", err)
	}
}

func TestMoENeedleV3Q4QuantizeAndMerge(t *testing.T) {
	const rows = 16
	const cols = 64
	const rank = 4
	const projScale = float32(1.5)

	rng := rand.New(rand.NewSource(7))
	wFP := v3TestUniformVec(rng, rows*cols, 0.5)
	aOrig := v3TestUniformVec(rng, rank*cols, 0.2)
	bOrig := v3TestUniformVec(rng, rows*rank, 0.2)
	a2Orig := v3TestUniformVec(rng, rank*16, 0.2)
	b2Orig := v3TestUniformVec(rng, 32*rank, 0.2)
	biasDelta := []float32{0.25, -0.5, 0.75, -1}

	srcSpec := MoENeedleV3Spec{
		NeedleSpec: NeedleSpec{
			ID:        "moe-needle-v3-q4",
			Name:      "MoE Needle V3 Q4",
			BaseModel: "synthetic-looped-moe",
			Rank:      rank,
			Alpha:     6,
			Targets:   []string{"attn_out", "mlp_parallel", "router_bias"},
		},
		FormatVersion:  3,
		InferenceClass: InferenceClassLoopedHybridMoE,
		BaseModel:      "synthetic-looped-moe",
		OperatorABI:    loopedMoELoRAOperatorABI,
		QuantFormat:    "bf16",
		Rank:           rank,
		Alpha:          6,
	}
	src := &MoENeedleV3{
		Spec: srcSpec,
		Weights: backend.MoELoRAWeights{
			AdapterID:      srcSpec.ID,
			InferenceClass: string(srcSpec.InferenceClass),
			Projections: []backend.MoELoRAProjection{
				{Layer: 0, Target: backend.MoETargetAttnOut, InDim: cols, OutDim: rows, Rank: rank, Scale: projScale, DType: "f32",
					AF32: append([]float32(nil), aOrig...), BF32: append([]float32(nil), bOrig...)},
				{Layer: 1, Target: backend.MoETargetMLPParallel, InDim: 16, OutDim: 32, Rank: rank, Scale: projScale, DType: "f32",
					AF32: append([]float32(nil), a2Orig...), BF32: append([]float32(nil), b2Orig...)},
				{Layer: 2, Target: backend.MoETargetRouterBias, OutDim: 4, DType: "bias",
					BiasDelta: append([]float32(nil), biasDelta...)},
			},
		},
	}

	if _, err := QuantizeMoENeedleToQ4(nil); err == nil {
		t.Fatalf("QuantizeMoENeedleToQ4(nil) should error")
	}

	q, err := QuantizeMoENeedleToQ4(src)
	if err != nil {
		t.Fatalf("QuantizeMoENeedleToQ4: %v", err)
	}
	if q.Spec.QuantFormat != "q4" {
		t.Fatalf("quantized QuantFormat = %q, want %q", q.Spec.QuantFormat, "q4")
	}
	if q.Spec.ID != srcSpec.ID || q.Spec.Rank != rank || q.Spec.Alpha != 6 || q.Spec.BaseModel != srcSpec.BaseModel {
		t.Fatalf("quantized spec identity changed: got id=%q rank=%d alpha=%v base=%q", q.Spec.ID, q.Spec.Rank, q.Spec.Alpha, q.Spec.BaseModel)
	}
	if len(q.PayloadSHA256) != 64 || q.PayloadSHA256 != q.Weights.Digest {
		t.Fatalf("quantized digest = %q / weights digest %q, want equal 64-char SHA-256", q.PayloadSHA256, q.Weights.Digest)
	}
	if len(q.Weights.Projections) != len(src.Weights.Projections) {
		t.Fatalf("quantized %d projections, want %d", len(q.Weights.Projections), len(src.Weights.Projections))
	}

	// The source needle must be untouched by quantization.
	if src.Spec.QuantFormat == "q4" {
		t.Fatalf("source QuantFormat mutated to q4 by QuantizeMoENeedleToQ4")
	}
	srcMerge := v3TestFindProj(t, src.Weights.Projections, backend.MoETargetAttnOut, 0)
	if srcMerge.DType != "f32" {
		t.Fatalf("source projection DType = %q after quantize, want f32 (source mutated)", srcMerge.DType)
	}
	v3TestAssertF32Equal(t, "source attn_out A after quantize", srcMerge.AF32, aOrig)
	v3TestAssertF32Equal(t, "source attn_out B after quantize", srcMerge.BF32, bOrig)

	qp := v3TestFindProj(t, q.Weights.Projections, backend.MoETargetAttnOut, 0)
	if qp.DType != "q4" {
		t.Fatalf("quantized attn_out DType = %q, want q4", qp.DType)
	}
	if qp.InDim != cols || qp.OutDim != rows || qp.Rank != rank || qp.Layer != 0 || qp.Target != backend.MoETargetAttnOut {
		t.Fatalf("quantized attn_out shape changed: in=%d out=%d rank=%d layer=%d target=%s", qp.InDim, qp.OutDim, qp.Rank, qp.Layer, qp.Target)
	}
	if qp.Scale != projScale {
		t.Fatalf("quantized attn_out Scale = %v, want %v", qp.Scale, projScale)
	}
	if len(qp.AF32) != rank*cols || len(qp.BF32) != rows*rank {
		t.Fatalf("quantized attn_out payload lens (%d,%d), want (%d,%d)", len(qp.AF32), len(qp.BF32), rank*cols, rows*rank)
	}
	if len(qp.ABF16) != 0 || len(qp.BBF16) != 0 {
		t.Fatalf("quantized attn_out still carries BF16 payload (%d/%d values), want none", len(qp.ABF16), len(qp.BBF16))
	}
	cosA := loopedCosine(qp.AF32, aOrig)
	cosB := loopedCosine(qp.BF32, bOrig)
	t.Logf("q4 dequantized attn_out cosines: A=%.6f B=%.6f", cosA, cosB)
	if cosA < 0.95 || cosB < 0.95 {
		t.Fatalf("q4-dequantized A/B too lossy: cosA=%.6f cosB=%.6f, want both > 0.95", cosA, cosB)
	}

	mp := v3TestFindProj(t, q.Weights.Projections, backend.MoETargetMLPParallel, 1)
	if mp.DType != "q4" || mp.InDim != 16 || mp.OutDim != 32 || mp.Rank != rank || len(mp.AF32) != rank*16 || len(mp.BF32) != 32*rank {
		t.Fatalf("quantized mlp_parallel header/payload wrong: dtype=%q in=%d out=%d rank=%d alen=%d blen=%d", mp.DType, mp.InDim, mp.OutDim, mp.Rank, len(mp.AF32), len(mp.BF32))
	}
	if cos := loopedCosine(mp.AF32, a2Orig); cos < 0.90 {
		t.Fatalf("q4-dequantized mlp_parallel A cosine = %.6f, want > 0.90", cos)
	}
	if cos := loopedCosine(mp.BF32, b2Orig); cos < 0.90 {
		t.Fatalf("q4-dequantized mlp_parallel B cosine = %.6f, want > 0.90", cos)
	}

	bp := v3TestFindProj(t, q.Weights.Projections, backend.MoETargetRouterBias, 2)
	if bp.DType != "bias" || bp.Rank != 0 || bp.OutDim != 4 {
		t.Fatalf("quantized router_bias header wrong: dtype=%q rank=%d out=%d, want bias-only", bp.DType, bp.Rank, bp.OutDim)
	}
	v3TestAssertF32Equal(t, "quantized router_bias BiasDelta", bp.BiasDelta, biasDelta)

	// The quantized needle must survive an .eosn round-trip as q4.
	qPath := filepath.Join(t.TempDir(), "quantized.eosn")
	if err := SaveMoENeedleV3(qPath, q); err != nil {
		t.Fatalf("SaveMoENeedleV3(quantized): %v", err)
	}
	loadedQ, err := LoadMoENeedleV3(qPath)
	if err != nil {
		t.Fatalf("LoadMoENeedleV3(quantized): %v", err)
	}
	if loadedQ.Spec.QuantFormat != "q4" {
		t.Fatalf("reloaded QuantFormat = %q, want q4", loadedQ.Spec.QuantFormat)
	}
	lqp := v3TestFindProj(t, loadedQ.Weights.Projections, backend.MoETargetAttnOut, 0)
	if lqp.DType != "q4" || lqp.InDim != cols || lqp.OutDim != rows || lqp.Rank != rank || len(lqp.AF32) != rank*cols || len(lqp.BF32) != rows*rank {
		t.Fatalf("reloaded q4 attn_out header/payload wrong: dtype=%q in=%d out=%d rank=%d alen=%d blen=%d", lqp.DType, lqp.InDim, lqp.OutDim, lqp.Rank, len(lqp.AF32), len(lqp.BF32))
	}
	for _, p := range []backend.MoELoRAProjection{qp, lqp} {
		packed := p.PackedQ4
		if packed == nil || len(packed.A) != rank*((cols+1)/2) || len(packed.B) != rows*((rank+1)/2) || len(packed.AScales) != rank || len(packed.BScales) != rows {
			t.Fatal("missing packed v3 Q4 matrices")
		}
		a, err := v3DecodeQ4Matrix(packed.A, packed.AScales, rank, cols)
		if err != nil {
			t.Fatal(err)
		}
		b, err := v3DecodeQ4Matrix(packed.B, packed.BScales, rows, rank)
		if err != nil {
			t.Fatal(err)
		}
		v3TestAssertF32Equal(t, "packed A", a, p.AF32)
		v3TestAssertF32Equal(t, "packed B", b, p.BF32)
	}
	if cos := loopedCosine(lqp.AF32, qp.AF32); cos < 0.98 {
		t.Fatalf("reloaded q4 A vs quantized A cosine = %.6f, want > 0.98", cos)
	}
	if cos := loopedCosine(lqp.BF32, qp.BF32); cos < 0.98 {
		t.Fatalf("reloaded q4 B vs quantized B cosine = %.6f, want > 0.98", cos)
	}

	// Merge the quantized LoRA update into a dense Q4 matrix.
	dense, err := QuantizeLinearWeight(rows, cols, wFP, WeightFormatQ4, DefaultQ4GroupSize)
	if err != nil {
		t.Fatalf("QuantizeLinearWeight(dense): %v", err)
	}
	if want := rows * ((cols + 1) / 2); len(dense.Q4) != want {
		t.Fatalf("dense Q4 codes len %d, want %d", len(dense.Q4), want)
	}
	codes, scales, err := MergeMoENeedleIntoDenseQ4(dense.Q4, dense.Scales, rows, cols, qp)
	if err != nil {
		t.Fatalf("MergeMoENeedleIntoDenseQ4: %v", err)
	}
	if len(codes) != len(dense.Q4) || len(scales) != len(dense.Scales) {
		t.Fatalf("merged Q4 lens (%d codes, %d scales), want (%d, %d)", len(codes), len(scales), len(dense.Q4), len(dense.Scales))
	}
	if bytes.Equal(codes, dense.Q4) {
		t.Fatalf("merged Q4 codes identical to dense codes; LoRA update had no effect")
	}
	mergedFP := v3TestDecodeQ4(t, codes, scales, rows, cols)
	if len(mergedFP) != rows*cols {
		t.Fatalf("decoded merged len %d, want %d", len(mergedFP), rows*cols)
	}

	expected := func(a, b []float32) []float32 {
		out := make([]float32, rows*cols)
		for r := 0; r < rows; r++ {
			for c := 0; c < cols; c++ {
				var dot float32
				for k := 0; k < rank; k++ {
					dot += b[r*rank+k] * a[k*cols+c]
				}
				out[r*cols+c] = wFP[r*cols+c] + projScale*dot
			}
		}
		return out
	}
	cosOrig := loopedCosine(mergedFP, expected(aOrig, bOrig))
	cosQuant := loopedCosine(mergedFP, expected(qp.AF32, qp.BF32))
	t.Logf("merged Q4 cosines: vs FP32 W+scale*B@A (original A/B) = %.6f, vs FP32 with q4-dequantized A/B = %.6f", cosOrig, cosQuant)
	if cosOrig <= 0.98 {
		t.Fatalf("merged Q4 cosine vs FP32 W+scale*B@A = %.6f, want > 0.98", cosOrig)
	}
	if cosQuant <= 0.98 {
		t.Fatalf("merged Q4 cosine vs FP32 W+scale*Bq4@Aq4 = %.6f, want > 0.98", cosQuant)
	}

	// A zero update must reproduce the dense matrix (up to requantization).
	zeroProj := backend.MoELoRAProjection{
		Layer: 0, Target: backend.MoETargetAttnOut, InDim: cols, OutDim: rows, Rank: rank, Scale: projScale, DType: "f32",
		AF32: make([]float32, rank*cols), BF32: make([]float32, rows*rank),
	}
	zCodes, zScales, err := MergeMoENeedleIntoDenseQ4(dense.Q4, dense.Scales, rows, cols, zeroProj)
	if err != nil {
		t.Fatalf("MergeMoENeedleIntoDenseQ4(zero update): %v", err)
	}
	zFP := v3TestDecodeQ4(t, zCodes, zScales, rows, cols)
	wDeq := v3TestDecodeQ4(t, dense.Q4, dense.Scales, rows, cols)
	if cos := loopedCosine(zFP, wDeq); cos <= 0.98 {
		t.Fatalf("zero-update merge cosine vs dequantized dense = %.6f, want > 0.98", cos)
	}

	// Dimension mismatches are rejected.
	bad := qp
	bad.InDim = cols - 1
	if _, _, err := MergeMoENeedleIntoDenseQ4(dense.Q4, dense.Scales, rows, cols, bad); err == nil {
		t.Fatalf("MergeMoENeedleIntoDenseQ4 with mismatched InDim should error")
	} else if !strings.Contains(err.Error(), "mismatch") {
		t.Fatalf("MergeMoENeedleIntoDenseQ4 mismatch error = %v, want it to mention mismatch", err)
	}
}

func TestMoENeedleV3PEFTImport(t *testing.T) {
	dir := t.TempDir()

	// Rank-2 dyadic values are exact in BF16, so the importer (which stores
	// PEFT tensors as BF16) must reproduce them bit-for-bit. Distinct
	// in/out dims per target catch A/B transposes.
	aAttn := v3TestDyadicVec(2*6, 1)   // attn_out layer 0: A is [rank=2, in=6]
	bAttn := v3TestDyadicVec(4*2, 2)   // B is [out=4, rank=2]
	aMLP := v3TestDyadicVec(2*5, 3)    // mlp_parallel layer 1: A [2,5]
	bMLP := v3TestDyadicVec(7*2, 4)    // B [7,2]
	aRouter := v3TestDyadicVec(2*8, 5) // router layer 2: A [2,8]
	bRouter := v3TestDyadicVec(3*2, 6) // B [3,2]
	routerBias := []float32{0.25, -0.5, 1}
	decoy := v3TestDyadicVec(4*6, 7) // base (non-LoRA) weight: must be ignored

	v3TestWriteSafetensors(t, filepath.Join(dir, "adapter_model.safetensors"), []v3TestSTTensor{
		{name: "base_model.model.layers.0.attn.wo_ud.lora_A.weight", shape: []int{2, 6}, data: aAttn},
		{name: "base_model.model.layers.0.attn.wo_ud.lora_B.weight", shape: []int{4, 2}, data: bAttn},
		{name: "base_model.model.layers.1.mlp_parallel.lora_A.weight", shape: []int{2, 5}, data: aMLP},
		{name: "base_model.model.layers.1.mlp_parallel.lora_B.weight", shape: []int{7, 2}, data: bMLP},
		{name: "base_model.model.layers.2.router.lora_A.weight", shape: []int{2, 8}, data: aRouter},
		{name: "base_model.model.layers.2.router.lora_B.weight", shape: []int{3, 2}, data: bRouter},
		{name: "base_model.model.layers.2.router.bias", shape: []int{3}, data: routerBias},
		{name: "base_model.model.layers.0.attn.wo_ud.weight", shape: []int{4, 6}, data: decoy},
	})

	adapterCfg := hfPEFTAdapterConfig{
		PEFTType:            "LORA",
		TaskType:            "CAUSAL_LM",
		R:                   2,
		LoraAlpha:           4,
		LoraDropout:         0,
		Bias:                "none",
		TargetModules:       []string{"attn.wo_ud", "mlp_parallel", "router"},
		BaseModelNameOrPath: "synthetic-looped-moe",
		FanInFanOut:         false,
		InferenceMode:       true,
	}
	cfgBytes, err := json.MarshalIndent(adapterCfg, "", "  ")
	if err != nil {
		t.Fatalf("marshal adapter_config.json: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "adapter_config.json"), append(cfgBytes, '\n'), 0o644); err != nil {
		t.Fatalf("write adapter_config.json: %v", err)
	}

	// An empty caller spec exercises the fallbacks: rank/alpha/base model
	// come from adapter_config.json, the ID from the directory name.
	needle, err := ImportPEFTToMoENeedleV3(dir, MoENeedleV3Spec{})
	if err != nil {
		t.Fatalf("ImportPEFTToMoENeedleV3: %v", err)
	}
	if needle.Spec.Rank != 2 || needle.Spec.NeedleSpec.Rank != 2 {
		t.Fatalf("imported Rank = %d/%d, want 2 (from adapter_config r)", needle.Spec.Rank, needle.Spec.NeedleSpec.Rank)
	}
	if needle.Spec.Alpha != 4 || needle.Spec.NeedleSpec.Alpha != 4 {
		t.Fatalf("imported Alpha = %v/%v, want 4 (from adapter_config lora_alpha)", needle.Spec.Alpha, needle.Spec.NeedleSpec.Alpha)
	}
	if needle.Spec.BaseModel != "synthetic-looped-moe" || needle.Spec.NeedleSpec.BaseModel != "synthetic-looped-moe" {
		t.Fatalf("imported BaseModel = %q/%q, want synthetic-looped-moe (from adapter_config)", needle.Spec.BaseModel, needle.Spec.NeedleSpec.BaseModel)
	}
	if wantID := filepath.Base(filepath.Clean(dir)); needle.Spec.ID != wantID {
		t.Fatalf("imported ID = %q, want directory base %q", needle.Spec.ID, wantID)
	}
	if needle.Spec.Name != needle.Spec.ID {
		t.Fatalf("imported Name = %q, want it to fall back to ID %q", needle.Spec.Name, needle.Spec.ID)
	}
	if needle.Spec.FormatVersion != 3 {
		t.Fatalf("imported FormatVersion = %d, want 3", needle.Spec.FormatVersion)
	}
	if needle.Spec.OperatorABI != loopedMoELoRAOperatorABI {
		t.Fatalf("imported OperatorABI = %q, want %q", needle.Spec.OperatorABI, loopedMoELoRAOperatorABI)
	}
	if needle.Spec.InferenceClass != InferenceClassLoopedHybridMoE {
		t.Fatalf("imported InferenceClass = %q, want %q", needle.Spec.InferenceClass, InferenceClassLoopedHybridMoE)
	}
	if needle.Spec.QuantFormat != "bf16" {
		t.Fatalf("imported QuantFormat = %q, want bf16", needle.Spec.QuantFormat)
	}
	if len(needle.PayloadSHA256) != 64 || needle.PayloadSHA256 != needle.Weights.Digest {
		t.Fatalf("imported digest = %q / weights digest %q, want equal 64-char SHA-256", needle.PayloadSHA256, needle.Weights.Digest)
	}
	if needle.Weights.AdapterID != needle.Spec.ID {
		t.Fatalf("imported Weights.AdapterID = %q, want spec ID %q", needle.Weights.AdapterID, needle.Spec.ID)
	}
	wantTargets := []string{"attn_out", "mlp_parallel", "router", "router_bias"}
	if len(needle.Spec.Targets) != len(wantTargets) {
		t.Fatalf("imported Targets = %v, want %v", needle.Spec.Targets, wantTargets)
	}
	for i := range wantTargets {
		if needle.Spec.Targets[i] != wantTargets[i] {
			t.Fatalf("imported Targets[%d] = %q, want %q (all: %v)", i, needle.Spec.Targets[i], wantTargets[i], needle.Spec.Targets)
		}
	}
	if len(needle.Weights.Projections) != 4 {
		t.Fatalf("imported %d projections, want 4 (3 LoRA pairs + router bias; decoy base tensor ignored): %+v", len(needle.Weights.Projections), needle.Weights.Projections)
	}

	type wantProj struct {
		target backend.MoENeedleTarget
		layer  int
		inDim  int
		outDim int
		a      []float32
		b      []float32
	}
	for _, want := range []wantProj{
		{backend.MoETargetAttnOut, 0, 6, 4, aAttn, bAttn},
		{backend.MoETargetMLPParallel, 1, 5, 7, aMLP, bMLP},
		{backend.MoETargetRouter, 2, 8, 3, aRouter, bRouter},
	} {
		p := v3TestFindProj(t, needle.Weights.Projections, want.target, want.layer)
		label := fmt.Sprintf("%s/layer%d", want.target, want.layer)
		if p.Rank != 2 || p.InDim != want.inDim || p.OutDim != want.outDim {
			t.Fatalf("%s rank/in/out = %d/%d/%d, want 2/%d/%d", label, p.Rank, p.InDim, p.OutDim, want.inDim, want.outDim)
		}
		if p.DType != "bf16" {
			t.Fatalf("%s DType = %q, want bf16", label, p.DType)
		}
		if p.Scale != 2 {
			t.Fatalf("%s Scale = %v, want alpha/rank = 2", label, p.Scale)
		}
		v3TestAssertU16Equal(t, label+" A-BF16", p.ABF16, f32ToBF16Slice(want.a))
		v3TestAssertU16Equal(t, label+" B-BF16", p.BBF16, f32ToBF16Slice(want.b))
		v3TestAssertF32Equal(t, label+" A-decoded", v3BF16ToF32Slice(p.ABF16), want.a)
		v3TestAssertF32Equal(t, label+" B-decoded", v3BF16ToF32Slice(p.BBF16), want.b)
		if len(p.AF32) != 0 || len(p.BF32) != 0 {
			t.Fatalf("%s unexpectedly carries F32 payload (%d/%d values); PEFT import stores BF16", label, len(p.AF32), len(p.BF32))
		}
	}

	bp := v3TestFindProj(t, needle.Weights.Projections, backend.MoETargetRouterBias, 2)
	if bp.DType != "bias" || bp.Rank != 0 || bp.OutDim != 3 {
		t.Fatalf("imported router_bias header = dtype=%q rank=%d out=%d, want bias-only with out=3", bp.DType, bp.Rank, bp.OutDim)
	}
	v3TestAssertF32Equal(t, "imported router_bias BiasDelta", bp.BiasDelta, routerBias)

	// The imported needle must persist through the v3 container.
	importPath := filepath.Join(t.TempDir(), "peft-imported.eosn")
	if err := SaveMoENeedleV3(importPath, needle); err != nil {
		t.Fatalf("SaveMoENeedleV3(imported): %v", err)
	}
	loaded, err := LoadMoENeedleV3(importPath)
	if err != nil {
		t.Fatalf("LoadMoENeedleV3(imported): %v", err)
	}
	if loaded.Spec.QuantFormat != "bf16" || loaded.Spec.Rank != 2 || loaded.Spec.Alpha != 4 {
		t.Fatalf("reloaded imported spec = quant=%q rank=%d alpha=%v, want bf16/2/4", loaded.Spec.QuantFormat, loaded.Spec.Rank, loaded.Spec.Alpha)
	}
	lp := v3TestFindProj(t, loaded.Weights.Projections, backend.MoETargetAttnOut, 0)
	v3TestAssertU16Equal(t, "reloaded attn_out A-BF16", lp.ABF16, f32ToBF16Slice(aAttn))
	v3TestAssertU16Equal(t, "reloaded attn_out B-BF16", lp.BBF16, f32ToBF16Slice(bAttn))
	lbp := v3TestFindProj(t, loaded.Weights.Projections, backend.MoETargetRouterBias, 2)
	v3TestAssertF32Equal(t, "reloaded router_bias BiasDelta", lbp.BiasDelta, routerBias)
}

func TestMoENeedleV3AttachDecoder(t *testing.T) {
	synth := buildSyntheticFixture(t)
	model, err := NewLoopedMoEDecoder(synth.cfg, synth.reader(), synth.fp32Experts(), LoopedMoEOptions{})
	if err != nil {
		t.Fatalf("NewLoopedMoEDecoder: %v", err)
	}
	tokens := []int{1, 5, 12, 3, 19, 7, 25, 8}

	baseline := runLoopedTokens(t, model, tokens)
	loopedCheckFiniteRange(t, "baseline", baseline)
	if d := loopedMaxAbsDiff(baseline, runLoopedTokens(t, model, tokens)); d != 0 {
		t.Fatalf("unattached decode is nondeterministic: repeat-run max diff = %g", d)
	}

	hidden := synth.cfg.HiddenSize
	heads, _, headDim, _, _ := synth.cfg.LayerGeometry(1)
	attnDim := heads * headDim
	numExperts := synth.cfg.numExperts()
	vocab := model.VocabSize()

	rng := rand.New(rand.NewSource(2024))
	mk := func(layer int, target backend.MoENeedleTarget, inDim, outDim int) backend.MoELoRAProjection {
		return backend.MoELoRAProjection{
			Layer: layer, Target: target, InDim: inDim, OutDim: outDim, Rank: 2, Scale: 0.5, DType: "f32",
			AF32: v3TestNormVec(rng, 2*inDim, 0.1),
			BF32: v3TestNormVec(rng, outDim*2, 0.1),
		}
	}
	biasDelta := make([]float32, numExperts)
	for i := range biasDelta {
		v := float32(i+1) * 0.2
		if i%2 == 1 {
			v = -v
		}
		biasDelta[i] = v
	}
	// Every projection uses dims the decoder actually feeds at that target:
	// attn_q/attn_out on layer 1, mlp_parallel and the router (+bias delta)
	// on layer 1, ctrl_attn on loop layer 3 (exercised on loop passes > 0),
	// and vocab_head against the unpadded vocab size.
	projs := []backend.MoELoRAProjection{
		mk(1, backend.MoETargetAttnQ, hidden, attnDim),
		mk(1, backend.MoETargetAttnOut, attnDim, hidden),
		mk(1, backend.MoETargetMLPParallel, hidden, hidden),
		mk(1, backend.MoETargetRouter, hidden, numExperts),
		{Layer: 1, Target: backend.MoETargetRouterBias, OutDim: numExperts, DType: "bias", BiasDelta: biasDelta},
		mk(3, backend.MoETargetCtrlAttn, hidden, hidden),
		mk(-1, backend.MoETargetVocabHead, hidden, vocab),
	}
	spec := MoENeedleV3Spec{
		NeedleSpec: NeedleSpec{
			ID:        "moe-needle-v3-attach",
			Name:      "MoE Needle V3 Attach",
			BaseModel: "synthetic-looped-moe",
			Rank:      2,
			Alpha:     1,
			Targets:   []string{"attn_out", "attn_q", "ctrl_attn", "mlp_parallel", "router", "router_bias", "vocab_head"},
		},
		FormatVersion:  3,
		InferenceClass: InferenceClassLoopedHybridMoE,
		BaseModel:      "synthetic-looped-moe",
		GeometryHash:   ComputeLoopedGeometryHash(synth.cfg),
		OperatorABI:    loopedMoELoRAOperatorABI,
		QuantFormat:    "f32",
		Rank:           2,
		Alpha:          1,
	}
	needle := &MoENeedleV3{
		Spec: spec,
		Weights: backend.MoELoRAWeights{
			AdapterID:      spec.ID,
			InferenceClass: string(spec.InferenceClass),
			Projections:    projs,
		},
	}

	if err := model.AttachNeedle(nil); err == nil {
		t.Fatalf("AttachNeedle(nil) should error")
	}
	if err := model.AttachNeedle(needle); err != nil {
		t.Fatalf("AttachNeedle: %v", err)
	}
	if model.needle == nil {
		t.Fatalf("decoder did not retain the attached needle")
	}
	if len(model.attachedLoRA) != len(projs) {
		t.Fatalf("attachedLoRA len = %d, want %d", len(model.attachedLoRA), len(projs))
	}

	attached := runLoopedTokens(t, model, tokens)
	loopedCheckFiniteRange(t, "attached", attached)
	attachedAgain := runLoopedTokens(t, model, tokens)
	if d := loopedMaxAbsDiff(attached, attachedAgain); d != 0 {
		t.Fatalf("attached decode is nondeterministic: repeat-run max diff = %g", d)
	}
	diff := loopedMaxAbsDiff(attached, baseline)
	cos := loopedCosine(attached, baseline)
	t.Logf("attached vs baseline logits: maxAbsDiff=%.6f cosine=%.6f", diff, cos)
	if diff <= 1e-3 {
		t.Fatalf("attached logits should differ from the unattached baseline: maxAbsDiff=%g cosine=%g", diff, cos)
	}

	// A request can bypass both the LoRA projections and the router delta
	// while the next infill still uses the original adapter.
	for _, active := range []bool{false, false, true, true, false} {
		if err := model.setNeedleActive(active); err != nil {
			t.Fatal(err)
		}
		want := baseline
		if active {
			want = attached
		}
		if d := loopedMaxAbsDiff(runLoopedTokens(t, model, tokens), want); d != 0 {
			t.Fatalf("needle active=%t max logits difference %g", active, d)
		}
	}

	if err := model.DetachNeedle(); err != nil {
		t.Fatalf("DetachNeedle: %v", err)
	}
	if model.needle != nil || len(model.attachedLoRA) != 0 || len(model.routerBiasByLayer) != 0 {
		t.Fatalf("DetachNeedle did not clear needle state: needle=%v attached=%d routerBiasLayers=%d", model.needle != nil, len(model.attachedLoRA), len(model.routerBiasByLayer))
	}
	restored := runLoopedTokens(t, model, tokens)
	if d := loopedMaxAbsDiff(restored, baseline); d != 0 {
		t.Fatalf("logits after DetachNeedle differ from baseline: maxAbsDiff=%g\nrestored=%v\nbaseline=%v", d, restored, baseline)
	}
	if err := model.DetachNeedle(); err != nil {
		t.Fatalf("second DetachNeedle should be a no-op success: %v", err)
	}
}

func TestLoopedRouterDeltas(t *testing.T) {
	for _, globalFirst := range []bool{true, false} {
		m := &LoopedMoEDecoder{}
		state := &LoopedMoEState{scratch: &LoopedMoEScratch{}}
		base := []float32{4, 1 << 24}
		projs := []backend.MoELoRAProjection{
			{Target: backend.MoETargetRouterBias, Layer: -1, OutDim: 2, DType: "bias", BiasDelta: []float32{2, -1 << 24}},
			{Target: backend.MoETargetRouterBias, Layer: 1, OutDim: 2, DType: "bias", BiasDelta: []float32{3, 1}},
		}
		// The second element also checks rounding in adapter order.
		want := []float32{9, 1}
		if !globalFirst {
			projs[0], projs[1] = projs[1], projs[0]
			want[1] = 0
		}
		if err := m.AttachNeedle(&MoENeedleV3{Weights: backend.MoELoRAWeights{Projections: projs}}); err != nil {
			t.Fatal(err)
		}
		for _, p := range projs {
			clear(p.BiasDelta)
		}
		check := func(layer int, want []float32) {
			t.Helper()
			if got := m.routerBiasForLayer(state, layer, base); !slices.Equal(got, want) {
				t.Fatalf("globalFirst=%t layer=%d got %v want %v", globalFirst, layer, got, want)
			}
		}
		check(0, []float32{6, 0})
		check(1, want)
		if err := m.setNeedleActive(false); err != nil {
			t.Fatal(err)
		}
		check(1, base)
		if err := m.setNeedleActive(true); err != nil {
			t.Fatal(err)
		}
		check(1, want)
		if err := m.DetachNeedle(); err != nil {
			t.Fatal(err)
		}
		check(1, []float32{4, 1 << 24})
	}
}

func TestLoopedRouterDeltasIgnoreMismatchedWidths(t *testing.T) {
	for _, bad := range [][]float32{{10}, {10, 20, 30}} {
		for _, shared := range []bool{true, false} {
			m := &LoopedMoEDecoder{}
			state := &LoopedMoEState{scratch: &LoopedMoEScratch{}}
			projs := []backend.MoELoRAProjection{
				{Target: backend.MoETargetRouterBias, Layer: -1, OutDim: len(bad), DType: "bias", BiasDelta: bad},
				{Target: backend.MoETargetRouterBias, Layer: 1, OutDim: 2, DType: "bias", BiasDelta: []float32{0, 1}},
			}
			if !shared {
				projs[0].Layer, projs[1].Layer = 1, -1
			}
			if err := m.AttachNeedle(&MoENeedleV3{Weights: backend.MoELoRAWeights{Projections: projs}}); err != nil {
				t.Fatal(err)
			}
			base := []float32{0, 0}
			want := []float32{0, 1}
			if got := m.routerBiasForLayer(state, 1, base); !slices.Equal(got, want) {
				t.Fatalf("bad=%v shared=%t got %v want %v", bad, shared, got, want)
			}
			if shared {
				want = base
			}
			if got := m.routerBiasForLayer(state, 0, base); !slices.Equal(got, want) {
				t.Fatalf("unrelated layer bad=%v shared=%t got %v want %v", bad, shared, got, want)
			}
		}
	}
}
