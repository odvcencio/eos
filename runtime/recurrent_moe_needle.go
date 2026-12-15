package eosruntime

import (
	"context"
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
	"sync"

	"github.com/odvcencio/gotreesitter/grammars"
	"m31labs.dev/eos/runtime/backend"
)

const (
	needleV2FileVersion  = uint32(2)
	RecurrentMoELoRAOperatorABI = "rmoe-resident-lora-v1"
)

// RecurrentMoEGeometryHash returns a deterministic SHA-256 hex digest over normalized
// RecurrentMoE hybrid DeltaNet + IndexedAttention + SharedExpert geometry.
func RecurrentMoEGeometryHash(cfg RecurrentMoETextConfig) string {
	canonical := fmt.Sprintf(
		"eos.recurrentMoE.geom.v1|h=%d|l=%d|e=%d|k=%d|ew=%d|sw=%d|rs=%d|rr=%d|lkh=%d|lvh=%d|lkw=%d|lvw=%d|ah=%d|kvh=%d|hd=%d|lt=%s",
		cfg.HiddenSize,
		cfg.NumLayers,
		cfg.NumExperts,
		cfg.ExpertsPerToken,
		cfg.ExpertWidth,
		cfg.SharedExpertWidth,
		cfg.ResidualStreams,
		cfg.ResidualRank,
		cfg.LinearKeyHeads,
		cfg.LinearValueHeads,
		cfg.LinearKeyWidth,
		cfg.LinearValueWidth,
		cfg.AttentionHeads,
		cfg.KVHeads,
		cfg.HeadWidth,
		strings.Join(cfg.LayerTypes, ","),
	)
	sum := sha256.Sum256([]byte(canonical))
	return hex.EncodeToString(sum[:])
}

// RecurrentMoENeedleV2Spec extends NeedleSpec with RecurrentMoE-specific fingerprints and
// Activated LoRA (aLoRA) invocation policy for `.eosn` v2 adapters.
type RecurrentMoENeedleV2Spec struct {
	NeedleSpec
	FormatVersion        int    `json:"format_version"`
	BaseCheckpointSHA256 string `json:"base_checkpoint_sha256,omitempty"`
	PackedArtifactSHA256 string `json:"packed_artifact_sha256,omitempty"`
	TokenizerSHA256      string `json:"tokenizer_sha256,omitempty"`
	OperatorABI          string `json:"operator_abi"`
	GeometryHash         string `json:"geometry_hash,omitempty"`
	ActivationPolicy     string `json:"activation_policy,omitempty"` // "alora" (default) or "full"
	ActivationSuffix     string `json:"activation_suffix,omitempty"` // invocation boundary tokens fed after base prefix clone
}

// RecurrentMoENeedleV2Tensor holds one canonical BF16 LoRA pair (A: [Rank, InDim], B: [OutDim, Rank]).
type RecurrentMoENeedleV2Tensor struct {
	ModulePath string   `json:"module_path"`
	Layer      int      `json:"layer"`
	Target     string   `json:"target"` // "linear_attn.out_proj", "self_attn.o_proj", or "mlp.shared_expert.down_proj"
	InDim      int      `json:"in_dim"`
	OutDim     int      `json:"out_dim"`
	Rank       int      `json:"rank"`
	Alpha      float32  `json:"alpha"`
	Scale      float32  `json:"scale"`
	A          []uint16 `json:"-"`
	B          []uint16 `json:"-"`
}

// RecurrentMoENeedleV2Package is the in-memory representation of an `.eosn` v2 RecurrentMoE Needle.
type RecurrentMoENeedleV2Package struct {
	Spec          RecurrentMoENeedleV2Spec     `json:"spec"`
	Tensors       []RecurrentMoENeedleV2Tensor `json:"tensors"`
	PayloadSHA256 string                `json:"payload_sha256"`
	FileBytes     int64                 `json:"file_bytes"`
}

type recurrentMoENeedleV2Record struct {
	ModulePath   string  `json:"module_path"`
	Layer        int     `json:"layer"`
	Target       string  `json:"target"`
	InDim        int     `json:"in_dim"`
	OutDim       int     `json:"out_dim"`
	Rank         int     `json:"rank"`
	Alpha        float32 `json:"alpha"`
	Scale        float32 `json:"scale"`
	DType        string  `json:"dtype"`
	AOrientation string  `json:"a_orientation"`
	BOrientation string  `json:"b_orientation"`
	AOffset      uint64  `json:"a_offset"`
	ABytes       uint64  `json:"a_bytes"`
	BOffset      uint64  `json:"b_offset"`
	BBytes       uint64  `json:"b_bytes"`
}

type recurrentMoENeedleV2Manifest struct {
	Spec          RecurrentMoENeedleV2Spec     `json:"spec"`
	Tensors       []recurrentMoENeedleV2Record `json:"tensors"`
	PayloadSHA256 string                `json:"payload_sha256"`
}

func align16U64(n uint64) uint64 {
	return (n + 15) &^ 15
}

func f32ToBF16Slice(src []float32) []uint16 {
	out := make([]uint16, len(src))
	for i, v := range src {
		bits := math.Float32bits(v)
		// Round-to-nearest-even BF16 conversion.
		lsb := (bits >> 16) & 1
		out[i] = uint16((bits + 0x7fff + lsb) >> 16)
	}
	return out
}

// ResolveRecurrentMoELoRATarget maps a HuggingFace or canonical RecurrentMoE module path to its
// layer index, backend target slot, and expected (inDim, outDim) dimensions.
func ResolveRecurrentMoELoRATarget(cfg RecurrentMoETextConfig, modulePath string) (layer, target, inDim, outDim int, canonicalTarget string, err error) {
	p := strings.TrimSpace(modulePath)
	for _, prefix := range []string{"model.language_model.", "model.llm.", "language_model.model.", "model.", "language_model."} {
		p = strings.TrimPrefix(p, prefix)
	}
	parts := strings.Split(p, ".")
	if len(parts) < 3 || (parts[0] != "layers" && parts[0] != "layer") {
		return 0, 0, 0, 0, "", fmt.Errorf("unsupported RecurrentMoE LoRA module path %q", modulePath)
	}
	layerIdx, convErr := strconv.Atoi(parts[1])
	if convErr != nil || layerIdx < 0 || layerIdx >= cfg.NumLayers {
		return 0, 0, 0, 0, "", fmt.Errorf("RecurrentMoE LoRA module path %q layer index out of range [0, %d)", modulePath, cfg.NumLayers)
	}
	suffix := strings.Join(parts[2:], ".")
	isDelta := layerIdx < len(cfg.LayerTypes) && cfg.LayerTypes[layerIdx] == "linear_attention"

	switch suffix {
	case "linear_attn.out_proj":
		if !isDelta {
			return 0, 0, 0, 0, "", fmt.Errorf("RecurrentMoE LoRA target %q requires a linear_attention (DeltaNet) layer, got %q", modulePath, cfg.LayerTypes[layerIdx])
		}
		return layerIdx, backend.RecurrentMoELoRATargetAttnOut, cfg.LinearValueHeads * cfg.LinearValueWidth, cfg.HiddenSize, "linear_attn.out_proj", nil
	case "self_attn.o_proj":
		if isDelta {
			return 0, 0, 0, 0, "", fmt.Errorf("RecurrentMoE LoRA target %q requires an IndexedAttention layer, got linear_attention", modulePath)
		}
		return layerIdx, backend.RecurrentMoELoRATargetAttnOut, cfg.AttentionHeads * cfg.HeadWidth, cfg.HiddenSize, "self_attn.o_proj", nil
	case "attn_out":
		if isDelta {
			return layerIdx, backend.RecurrentMoELoRATargetAttnOut, cfg.LinearValueHeads * cfg.LinearValueWidth, cfg.HiddenSize, "linear_attn.out_proj", nil
		}
		return layerIdx, backend.RecurrentMoELoRATargetAttnOut, cfg.AttentionHeads * cfg.HeadWidth, cfg.HiddenSize, "self_attn.o_proj", nil
	case "mlp.shared_expert.down_proj", "shared_down":
		return layerIdx, backend.RecurrentMoELoRATargetSharedDown, cfg.SharedExpertWidth, cfg.HiddenSize, "mlp.shared_expert.down_proj", nil
	default:
		return 0, 0, 0, 0, "", fmt.Errorf("unsupported RecurrentMoE LoRA target %q (initial ABI supports linear_attn.out_proj, self_attn.o_proj, mlp.shared_expert.down_proj)", modulePath)
	}
}

// BuildRecurrentMoENeedleV2FromBF16 validates, sorts, and checksums a RecurrentMoE `.eosn` v2 Needle.
func BuildRecurrentMoENeedleV2FromBF16(spec RecurrentMoENeedleV2Spec, tensors []RecurrentMoENeedleV2Tensor) (*RecurrentMoENeedleV2Package, error) {
	if len(tensors) == 0 {
		return nil, fmt.Errorf("RecurrentMoE Needle v2 requires at least one projection")
	}
	spec.FormatVersion = int(needleV2FileVersion)
	if strings.TrimSpace(spec.OperatorABI) == "" {
		spec.OperatorABI = RecurrentMoELoRAOperatorABI
	}
	if strings.TrimSpace(spec.ActivationPolicy) == "" {
		spec.ActivationPolicy = "alora"
	}
	copied := make([]RecurrentMoENeedleV2Tensor, len(tensors))
	for i, t := range tensors {
		if t.Rank < 1 || t.Rank > backend.RecurrentMoELoRAMaxRank {
			return nil, fmt.Errorf("RecurrentMoE Needle v2 tensor %q rank %d out of [1, %d]", t.ModulePath, t.Rank, backend.RecurrentMoELoRAMaxRank)
		}
		if t.InDim <= 0 || t.OutDim <= 0 {
			return nil, fmt.Errorf("RecurrentMoE Needle v2 tensor %q dims (%d->%d) must be positive", t.ModulePath, t.InDim, t.OutDim)
		}
		if len(t.A) != t.Rank*t.InDim || len(t.B) != t.OutDim*t.Rank {
			return nil, fmt.Errorf("RecurrentMoE Needle v2 tensor %q payload len (%d,%d), want (%d,%d)",
				t.ModulePath, len(t.A), len(t.B), t.Rank*t.InDim, t.OutDim*t.Rank)
		}
		if t.Alpha == 0 && t.Scale == 0 {
			t.Alpha = float32(t.Rank)
			t.Scale = 1.0
		} else if t.Scale == 0 {
			t.Scale = t.Alpha / float32(t.Rank)
		} else if t.Alpha == 0 {
			t.Alpha = t.Scale * float32(t.Rank)
		}
		t.A = append([]uint16(nil), t.A...)
		t.B = append([]uint16(nil), t.B...)
		copied[i] = t
	}
	sort.Slice(copied, func(i, j int) bool {
		if copied[i].Layer != copied[j].Layer {
			return copied[i].Layer < copied[j].Layer
		}
		if copied[i].Target != copied[j].Target {
			return copied[i].Target < copied[j].Target
		}
		return copied[i].ModulePath < copied[j].ModulePath
	})
	if spec.Rank == 0 {
		spec.Rank = copied[0].Rank
	}
	if spec.Alpha == 0 {
		spec.Alpha = copied[0].Alpha
	}
	pkg := &RecurrentMoENeedleV2Package{Spec: spec, Tensors: copied}
	_, payload, err := serializeRecurrentMoENeedleV2Payload(pkg)
	if err != nil {
		return nil, err
	}
	sum := sha256.Sum256(payload)
	pkg.PayloadSHA256 = hex.EncodeToString(sum[:])
	return pkg, nil
}

func serializeRecurrentMoENeedleV2Payload(pkg *RecurrentMoENeedleV2Package) ([]recurrentMoENeedleV2Record, []byte, error) {
	if pkg == nil || len(pkg.Tensors) == 0 {
		return nil, nil, fmt.Errorf("empty RecurrentMoE Needle v2 package")
	}
	records := make([]recurrentMoENeedleV2Record, 0, len(pkg.Tensors))
	var offset uint64
	for _, t := range pkg.Tensors {
		aBytes := uint64(len(t.A)) * 2
		bBytes := uint64(len(t.B)) * 2
		aOff := align16U64(offset)
		bOff := align16U64(aOff + aBytes)
		offset = align16U64(bOff + bBytes)
		records = append(records, recurrentMoENeedleV2Record{
			ModulePath:   t.ModulePath,
			Layer:        t.Layer,
			Target:       t.Target,
			InDim:        t.InDim,
			OutDim:       t.OutDim,
			Rank:         t.Rank,
			Alpha:        t.Alpha,
			Scale:        t.Scale,
			DType:        "bf16",
			AOrientation: "rank_x_in",
			BOrientation: "out_x_rank",
			AOffset:      aOff,
			ABytes:       aBytes,
			BOffset:      bOff,
			BBytes:       bBytes,
		})
	}
	payload := make([]byte, offset)
	for i, rec := range records {
		t := pkg.Tensors[i]
		aDst := payload[rec.AOffset : rec.AOffset+rec.ABytes]
		for j, v := range t.A {
			binary.LittleEndian.PutUint16(aDst[2*j:], v)
		}
		bDst := payload[rec.BOffset : rec.BOffset+rec.BBytes]
		for j, v := range t.B {
			binary.LittleEndian.PutUint16(bDst[2*j:], v)
		}
	}
	return records, payload, nil
}

// SaveRecurrentMoENeedleV2 writes pkg atomically in `.eosn` v2 format (16-byte aligned BF16 payload + SHA-256).
func SaveRecurrentMoENeedleV2(path string, pkg *RecurrentMoENeedleV2Package) error {
	if strings.TrimSpace(path) == "" {
		return fmt.Errorf("RecurrentMoE Needle v2 path is required")
	}
	records, payload, err := serializeRecurrentMoENeedleV2Payload(pkg)
	if err != nil {
		return err
	}
	sum := sha256.Sum256(payload)
	shaHex := hex.EncodeToString(sum[:])
	spec := pkg.Spec
	spec.FormatVersion = int(needleV2FileVersion)
	if strings.TrimSpace(spec.OperatorABI) == "" {
		spec.OperatorABI = RecurrentMoELoRAOperatorABI
	}
	manifest := recurrentMoENeedleV2Manifest{
		Spec:          spec,
		Tensors:       records,
		PayloadSHA256: shaHex,
	}
	manifestBytes, err := json.Marshal(manifest)
	if err != nil {
		return fmt.Errorf("marshal RecurrentMoE Needle v2 manifest: %w", err)
	}
	// Pad manifest region so the binary payload starts on a 16-byte file boundary.
	payloadStart := int(align16U64(uint64(needleHeaderBytes + len(manifestBytes))))
	padBytes := payloadStart - (needleHeaderBytes + len(manifestBytes))
	paddedManifestLen := len(manifestBytes) + padBytes

	out := make([]byte, payloadStart+len(payload))
	copy(out[0:4], needleFileMagic)
	binary.LittleEndian.PutUint32(out[4:8], needleV2FileVersion)
	binary.LittleEndian.PutUint32(out[8:12], uint32(paddedManifestLen))
	copy(out[12:12+len(manifestBytes)], manifestBytes)
	for i := 0; i < padBytes; i++ {
		out[12+len(manifestBytes)+i] = ' '
	}
	copy(out[payloadStart:], payload)

	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("create needle dir: %w", err)
	}
	tmpFile, err := os.CreateTemp(dir, ".eosn-v2-*.tmp")
	if err != nil {
		return fmt.Errorf("create temp RecurrentMoE Needle v2: %w", err)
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
	pkg.PayloadSHA256 = shaHex
	pkg.FileBytes = int64(len(out))
	return nil
}

// LoadRecurrentMoENeedleV2 reads and strictly verifies an `.eosn` v2 RecurrentMoE Needle container.
func LoadRecurrentMoENeedleV2(path string) (*RecurrentMoENeedleV2Package, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read RecurrentMoE Needle v2: %w", err)
	}
	if len(raw) < needleHeaderBytes {
		return nil, fmt.Errorf("RecurrentMoE Needle v2 %q truncated (%d bytes)", path, len(raw))
	}
	if string(raw[0:4]) != needleFileMagic {
		return nil, fmt.Errorf("RecurrentMoE Needle v2 %q bad magic %q", path, string(raw[0:4]))
	}
	version := binary.LittleEndian.Uint32(raw[4:8])
	if version != needleV2FileVersion {
		return nil, fmt.Errorf("RecurrentMoE Needle v2 %q has version %d, want %d", path, version, needleV2FileVersion)
	}
	manifestLen := binary.LittleEndian.Uint32(raw[8:12])
	if manifestLen == 0 || uint64(needleHeaderBytes)+uint64(manifestLen) > uint64(len(raw)) {
		return nil, fmt.Errorf("RecurrentMoE Needle v2 %q invalid manifest length %d", path, manifestLen)
	}
	manifestEnd := needleHeaderBytes + int(manifestLen)
	var manifest recurrentMoENeedleV2Manifest
	if err := json.Unmarshal(raw[needleHeaderBytes:manifestEnd], &manifest); err != nil {
		return nil, fmt.Errorf("parse RecurrentMoE Needle v2 manifest %q: %w", path, err)
	}
	payload := raw[manifestEnd:]
	sum := sha256.Sum256(payload)
	gotSHA := hex.EncodeToString(sum[:])
	if !strings.EqualFold(gotSHA, manifest.PayloadSHA256) {
		return nil, fmt.Errorf("RecurrentMoE Needle v2 %q payload SHA-256 mismatch: got %s, want %s", path, gotSHA, manifest.PayloadSHA256)
	}
	payloadLen := uint64(len(payload))
	tensors := make([]RecurrentMoENeedleV2Tensor, 0, len(manifest.Tensors))
	for _, rec := range manifest.Tensors {
		if rec.DType != "bf16" {
			return nil, fmt.Errorf("RecurrentMoE Needle v2 %q tensor %q unsupported dtype %q (want bf16)", path, rec.ModulePath, rec.DType)
		}
		if rec.AOrientation != "rank_x_in" || rec.BOrientation != "out_x_rank" {
			return nil, fmt.Errorf("RecurrentMoE Needle v2 %q tensor %q unsupported orientation (%q, %q)", path, rec.ModulePath, rec.AOrientation, rec.BOrientation)
		}
		if rec.Rank < 1 || rec.Rank > backend.RecurrentMoELoRAMaxRank || rec.InDim <= 0 || rec.OutDim <= 0 {
			return nil, fmt.Errorf("RecurrentMoE Needle v2 %q tensor %q invalid shape/rank", path, rec.ModulePath)
		}
		wantABytes := uint64(rec.Rank) * uint64(rec.InDim) * 2
		wantBBytes := uint64(rec.OutDim) * uint64(rec.Rank) * 2
		if rec.ABytes != wantABytes || rec.BBytes != wantBBytes {
			return nil, fmt.Errorf("RecurrentMoE Needle v2 %q tensor %q byte count mismatch", path, rec.ModulePath)
		}
		if rec.AOffset%16 != 0 || rec.BOffset%16 != 0 {
			return nil, fmt.Errorf("RecurrentMoE Needle v2 %q tensor %q offsets (%d,%d) not 16-byte aligned", path, rec.ModulePath, rec.AOffset, rec.BOffset)
		}
		if rec.AOffset > payloadLen || rec.ABytes > payloadLen-rec.AOffset ||
			rec.BOffset > payloadLen || rec.BBytes > payloadLen-rec.BOffset {
			return nil, fmt.Errorf("RecurrentMoE Needle v2 %q tensor %q payload out of bounds", path, rec.ModulePath)
		}
		a := make([]uint16, rec.Rank*rec.InDim)
		aRaw := payload[rec.AOffset : rec.AOffset+rec.ABytes]
		for i := range a {
			a[i] = binary.LittleEndian.Uint16(aRaw[2*i:])
		}
		b := make([]uint16, rec.OutDim*rec.Rank)
		bRaw := payload[rec.BOffset : rec.BOffset+rec.BBytes]
		for i := range b {
			b[i] = binary.LittleEndian.Uint16(bRaw[2*i:])
		}
		tensors = append(tensors, RecurrentMoENeedleV2Tensor{
			ModulePath: rec.ModulePath,
			Layer:      rec.Layer,
			Target:     rec.Target,
			InDim:      rec.InDim,
			OutDim:     rec.OutDim,
			Rank:       rec.Rank,
			Alpha:      rec.Alpha,
			Scale:      rec.Scale,
			A:          a,
			B:          b,
		})
	}
	return &RecurrentMoENeedleV2Package{
		Spec:          manifest.Spec,
		Tensors:       tensors,
		PayloadSHA256: gotSHA,
		FileBytes:     int64(len(raw)),
	}, nil
}

// RecurrentMoENeedleFingerprints specifies optional compatibility checks enforced when loading a Needle.
type RecurrentMoENeedleFingerprints struct {
	BaseCheckpointSHA256 string
	PackedArtifactSHA256 string
	TokenizerSHA256      string
}

// ToBackendWeights validates compatibility fingerprints and resolves every module path
// against cfg into canonical backend.RecurrentMoELoRAWeights ready for LoadRecurrentMoELoRA.
func (pkg *RecurrentMoENeedleV2Package) ToBackendWeights(cfg RecurrentMoETextConfig, fp RecurrentMoENeedleFingerprints) (backend.RecurrentMoELoRAWeights, error) {
	if pkg == nil {
		return backend.RecurrentMoELoRAWeights{}, fmt.Errorf("nil RecurrentMoE Needle v2 package")
	}
	if pkg.Spec.OperatorABI != "" && pkg.Spec.OperatorABI != RecurrentMoELoRAOperatorABI {
		return backend.RecurrentMoELoRAWeights{}, fmt.Errorf("RecurrentMoE Needle %q operator ABI %q != %q", pkg.Spec.ID, pkg.Spec.OperatorABI, RecurrentMoELoRAOperatorABI)
	}
	if pkg.Spec.GeometryHash != "" {
		wantGeom := RecurrentMoEGeometryHash(cfg)
		if !strings.EqualFold(pkg.Spec.GeometryHash, wantGeom) {
			return backend.RecurrentMoELoRAWeights{}, fmt.Errorf("RecurrentMoE Needle %q geometry hash mismatch", pkg.Spec.ID)
		}
	}
	if fp.BaseCheckpointSHA256 != "" && pkg.Spec.BaseCheckpointSHA256 != "" && !strings.EqualFold(fp.BaseCheckpointSHA256, pkg.Spec.BaseCheckpointSHA256) {
		return backend.RecurrentMoELoRAWeights{}, fmt.Errorf("RecurrentMoE Needle %q base checkpoint fingerprint mismatch", pkg.Spec.ID)
	}
	if fp.PackedArtifactSHA256 != "" && pkg.Spec.PackedArtifactSHA256 != "" && !strings.EqualFold(fp.PackedArtifactSHA256, pkg.Spec.PackedArtifactSHA256) {
		return backend.RecurrentMoELoRAWeights{}, fmt.Errorf("RecurrentMoE Needle %q packed artifact fingerprint mismatch", pkg.Spec.ID)
	}
	if fp.TokenizerSHA256 != "" && pkg.Spec.TokenizerSHA256 != "" && !strings.EqualFold(fp.TokenizerSHA256, pkg.Spec.TokenizerSHA256) {
		return backend.RecurrentMoELoRAWeights{}, fmt.Errorf("RecurrentMoE Needle %q tokenizer fingerprint mismatch", pkg.Spec.ID)
	}

	projs := make([]backend.RecurrentMoELoRAProjection, 0, len(pkg.Tensors))
	for _, t := range pkg.Tensors {
		path := t.ModulePath
		if path == "" {
			path = fmt.Sprintf("layers.%d.%s", t.Layer, t.Target)
		}
		layer, targetSlot, wantIn, wantOut, _, err := ResolveRecurrentMoELoRATarget(cfg, path)
		if err != nil {
			return backend.RecurrentMoELoRAWeights{}, fmt.Errorf("RecurrentMoE Needle %q: %w", pkg.Spec.ID, err)
		}
		if t.InDim != wantIn || t.OutDim != wantOut {
			return backend.RecurrentMoELoRAWeights{}, fmt.Errorf("RecurrentMoE Needle %q %q shape (%d->%d), want (%d->%d)",
				pkg.Spec.ID, path, t.InDim, t.OutDim, wantIn, wantOut)
		}
		projs = append(projs, backend.RecurrentMoELoRAProjection{
			Layer:  layer,
			Target: targetSlot,
			InDim:  t.InDim,
			OutDim: t.OutDim,
			Rank:   t.Rank,
			Scale:  t.Scale,
			A:      t.A,
			B:      t.B,
		})
	}
	digest := pkg.PayloadSHA256
	if digest == "" {
		digest = pkg.Spec.ID
	}
	return backend.RecurrentMoELoRAWeights{
		AdapterID:   pkg.Spec.ID,
		Digest:      digest,
		Projections: projs,
	}, nil
}

func (m *RecurrentMoETextModel) loraManager() backend.RecurrentMoELoRAManager {
	if m == nil {
		return nil
	}
	if mgr, ok := m.routedDecode.(backend.RecurrentMoELoRAManager); ok {
		return mgr
	}
	if mgr, ok := m.denseDecode.(backend.RecurrentMoELoRAManager); ok {
		return mgr
	}
	return nil
}

// LoadLoRANeedle validates and uploads an `.eosn` v2 Needle onto RecurrentMoE's resident GPU backend.
func (m *RecurrentMoETextModel) LoadLoRANeedle(pkg *RecurrentMoENeedleV2Package, fp RecurrentMoENeedleFingerprints) (backend.RecurrentMoELoRAHandle, error) {
	mgr := m.loraManager()
	if mgr == nil {
		return nil, fmt.Errorf("RecurrentMoE backend does not support resident multi-LoRA adapters")
	}
	weights, err := pkg.ToBackendWeights(m.cfg, fp)
	if err != nil {
		return nil, err
	}
	return mgr.LoadRecurrentMoELoRA(weights)
}

// ---------------------------------------------------------------------------
// DelegateBackend bridge for RecurrentMoE-35B-A3B (/v1/delegate)
// ---------------------------------------------------------------------------

// DelegateBackend abstracts candidate generation + verification execution so
// DelegateEngine can share routing, repo context, AST checks, and tri-state
// command verification across dense DecoderModel and RecurrentMoE TTC multi-LoRA ensembles.
type DelegateBackend interface {
	RunDelegate(
		ctx context.Context,
		req DelegateRequest,
		prompt string,
		selected []RoutedNeedle,
		astEntry *grammars.LangEntry,
		verifyTimeoutSec int,
		requireVerify bool,
	) (DelegateResponse, error)
	ClearAdapterCache()
	Close() error
}

type cachedRecurrentMoENeedle struct {
	pkg    *RecurrentMoENeedleV2Package
	handle backend.RecurrentMoELoRAHandle
}

// RecurrentMoEDelegateBackend runs B=8 heterogeneous Activated-LoRA Needle ensembles
// on RecurrentMoE-35B-A3B via single-prefill GenerateTTC with per-branch gotreesitter
// AST validation and async deduplicated tri-state command verification outside
// GPU scheduler exclusion.
type RecurrentMoEDelegateBackend struct {
	model        *RecurrentMoETextModel
	tokenizer    *HFBPETokenizer
	fingerprints RecurrentMoENeedleFingerprints
	maxCache     int

	mu      sync.Mutex
	inMem   map[string]*RecurrentMoENeedleV2Package // explicit in-memory packages (by ID/path)
	handles map[string]*cachedRecurrentMoENeedle
	order   []string
}

func NewRecurrentMoEDelegateBackend(model *RecurrentMoETextModel, tok *HFBPETokenizer, maxCache int, fp RecurrentMoENeedleFingerprints) *RecurrentMoEDelegateBackend {
	if maxCache <= 0 {
		maxCache = 16
	}
	return &RecurrentMoEDelegateBackend{
		model:        model,
		tokenizer:    tok,
		fingerprints: fp,
		maxCache:     maxCache,
		inMem:        make(map[string]*RecurrentMoENeedleV2Package),
		handles:      make(map[string]*cachedRecurrentMoENeedle, maxCache),
	}
}

// PutNeedlePackage registers an in-memory `.eosn` v2 Needle package by ID (useful for hot-loading or tests).
func (b *RecurrentMoEDelegateBackend) PutNeedlePackage(pkg *RecurrentMoENeedleV2Package) {
	if b == nil || pkg == nil {
		return
	}
	key := strings.TrimSpace(pkg.Spec.ID)
	if key == "" {
		return
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	b.inMem[key] = pkg
}

func (b *RecurrentMoEDelegateBackend) ClearAdapterCache() {
	if b == nil {
		return
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	for k, c := range b.handles {
		if c != nil && c.handle != nil {
			_ = c.handle.Release()
		}
		delete(b.handles, k)
	}
	b.order = nil
}

func (b *RecurrentMoEDelegateBackend) Close() error {
	b.ClearAdapterCache()
	return nil
}

func (b *RecurrentMoEDelegateBackend) loadHandleLocked(key string, entry NeedleIndexEntry) (*cachedRecurrentMoENeedle, error) {
	if c, ok := b.handles[key]; ok {
		b.touchLocked(key)
		return c, nil
	}
	var pkg *RecurrentMoENeedleV2Package
	if mem, ok := b.inMem[entry.Spec.ID]; ok {
		pkg = mem
	} else if entry.Path != "" {
		if mem, ok := b.inMem[entry.Path]; ok {
			pkg = mem
		} else {
			loaded, err := LoadRecurrentMoENeedleV2(entry.Path)
			if err != nil {
				return nil, err
			}
			pkg = loaded
		}
	} else {
		return nil, fmt.Errorf("needle %q has no path or in-memory v2 package", entry.Spec.ID)
	}
	handle, err := b.model.LoadLoRANeedle(pkg, b.fingerprints)
	if err != nil {
		return nil, err
	}
	entryCache := &cachedRecurrentMoENeedle{pkg: pkg, handle: handle}
	b.handles[key] = entryCache
	b.touchLocked(key)
	for len(b.order) > b.maxCache {
		evict := b.order[0]
		b.order = b.order[1:]
		if old := b.handles[evict]; old != nil && old.handle != nil {
			_ = old.handle.Release()
		}
		delete(b.handles, evict)
	}
	return entryCache, nil
}

func (b *RecurrentMoEDelegateBackend) touchLocked(key string) {
	for i, k := range b.order {
		if k == key {
			copy(b.order[i:], b.order[i+1:])
			b.order[len(b.order)-1] = key
			return
		}
	}
	b.order = append(b.order, key)
}

func (b *RecurrentMoEDelegateBackend) RunDelegate(
	ctx context.Context,
	req DelegateRequest,
	prompt string,
	selected []RoutedNeedle,
	astEntry *grammars.LangEntry,
	verifyTimeoutSec int,
	requireVerify bool,
) (DelegateResponse, error) {
	if b == nil || b.model == nil || b.tokenizer == nil {
		return DelegateResponse{}, fmt.Errorf("RecurrentMoE delegate backend is not initialized")
	}
	promptIDs := b.tokenizer.Encode(prompt)
	if len(promptIDs) == 0 {
		return DelegateResponse{}, fmt.Errorf("encoded surgical prompt produced zero tokens")
	}
	maxNewTokens := req.MaxNewTokens
	if maxNewTokens <= 0 {
		maxNewTokens = defaultDelegateMaxNewTokens
	}
	if maxPos := b.model.cfg.MaxPositions; maxPos > 0 && len(promptIDs) >= maxPos {
		keep := maxPos - min(maxNewTokens+32, maxPos/2)
		if keep < 1 {
			keep = 1
		}
		if len(promptIDs) > keep {
			promptIDs = promptIDs[len(promptIDs)-keep:]
		}
	}
	exec := b.model.batchExecutor()
	maxBatch := 1
	if exec != nil {
		maxBatch = exec.MaxResidentBatch()
	}
	samples := req.Candidates
	if samples <= 0 {
		samples = min(8, maxBatch) // Astra's default B=8 heterogeneous ensemble!
	}
	if samples > maxBatch {
		samples = maxBatch
	}
	if samples < 2 {
		return DelegateResponse{}, fmt.Errorf("RecurrentMoE delegate ensemble requires MaxResidentBatch >= 2 (got %d)", maxBatch)
	}

	// Load up to top 3 compatible `.eosn` v2 Needles onto the GPU (cached LRU).
	type loadedSpecialist struct {
		id     string
		digest string
		suffix string
		handle backend.RecurrentMoELoRAHandle
	}
	var specialists []loadedSpecialist
	if b.model.loraManager() != nil && len(selected) > 0 {
		b.mu.Lock()
		for _, rn := range selected {
			if len(specialists) >= 3 {
				break
			}
			key := firstNonEmpty(rn.Entry.Spec.ID, rn.Entry.Path)
			if key == "" {
				continue
			}
			cached, err := b.loadHandleLocked(key, rn.Entry)
			if err != nil {
				// Skip non-v2 or incompatible needles gracefully rather than failing base decode.
				continue
			}
			specialists = append(specialists, loadedSpecialist{
				id:     cached.handle.AdapterID(),
				digest: cached.handle.Digest(),
				suffix: cached.pkg.Spec.ActivationSuffix,
				handle: cached.handle,
			})
		}
		b.mu.Unlock()
	}

	// Build Astra's exact B=8 heterogeneous ensemble layout:
	//   Slot 0: Protected base greedy anchor
	//   Slot 1: Base stochastic branch
	//   Slots 2..samples-1: 2 samples each from top <= 3 Needles (round-robin if samples > 2 + 2*len(specialists))
	branchAdapters := make([]RecurrentMoEBranchAdapter, samples)
	if len(specialists) > 0 && samples > 2 {
		slot := 2
		for _, sp := range specialists {
			for copyIdx := 0; copyIdx < 2 && slot < samples; copyIdx++ {
				branchAdapters[slot] = RecurrentMoEBranchAdapter{
					AdapterID:        sp.id,
					Digest:           sp.digest,
					Handle:           sp.handle,
					ActivationSuffix: sp.suffix,
				}
				slot++
			}
		}
		for slot < samples {
			sp := specialists[(slot-2)%len(specialists)]
			branchAdapters[slot] = RecurrentMoEBranchAdapter{
				AdapterID:        sp.id,
				Digest:           sp.digest,
				Handle:           sp.handle,
				ActivationSuffix: sp.suffix,
			}
			slot++
		}
	}

	stopIDs, stopStrings := collectDelegateStopControls(b.tokenizer)

	// Store per-candidate verification metadata (populated concurrently inside async VerifierFunc!).
	var outMu sync.Mutex
	outcomesByText := make(map[string]delegateCandidateOutcome, samples)

	verifierFn := func(vctx context.Context, cand RecurrentMoETTCCandidate) (float64, bool, string, error) {
		patch := stripCodeFenceWrapper(cand.Text)
		astValid, astOK, diags, astReason := verifyCandidateAST(astEntry, req.Prefix, patch, req.Suffix, nil)
		substrOK, substrReason := verifyCandidateSubstrings(patch, selected)
		queryOK, queryReason := verifyCandidateTreeSitterQueriesAndScope(astEntry, req.Prefix, req.Target, patch, req.Suffix, selected)

		cmdOK := true
		cmdStatus := "not_run"
		var cmdOut, cmdReason string
		if astOK && substrOK && queryOK {
			cmdStatus, cmdOK, cmdOut, cmdReason = runCandidateShellVerifierStatus(vctx, req, patch, selected, verifyTimeoutSec)
		}

		allPassed := astOK && substrOK && queryOK && cmdOK
		reason := firstNonEmpty(astReason, substrReason, queryReason, cmdReason)
		out := delegateCandidateOutcome{
			index:          cand.Index,
			patch:          patch,
			astValid:       astValid,
			verifierPassed: allPassed,
			verifierStatus: cmdStatus,
			verifierOutput: cmdOut,
			diagnostics:    diags,
			reason:         reason,
		}
		outMu.Lock()
		outcomesByText[cand.Text] = out
		outMu.Unlock()

		// Deterministic fallback ranking score within the eligibility partition.
		score := 0.0
		if astValid {
			score += 10.0
		}
		score -= float64(len(diags))
		if strings.TrimSpace(patch) != "" {
			score += 1.0
		}
		if cmdStatus == "passed" {
			score += 5.0
		}
		return score, allPassed, reason, nil
	}

	ttcRes, err := b.model.GenerateTTC(ctx, promptIDs, RecurrentMoETTCOptions{
		Mode:                  RecurrentMoETTCBestOfN,
		Verifier:              RecurrentMoETTCVerifyLogProb,
		Samples:               samples,
		MaxNewTokens:          maxNewTokens,
		Temperature:           0.55,
		TopK:                  40,
		TopP:                  0.95,
		Seed:                  42,
		IncludeGreedyAnchor:   true,
		StopTokenIDs:          stopIDs,
		StopStrings:           stopStrings,
		Tokenizer:             b.tokenizer,
		VerifierFunc:          verifierFn,
		BranchAdapters:        branchAdapters,
		PreserveAdapterQuotas: true,
	})
	if err != nil {
		return DelegateResponse{}, fmt.Errorf("RecurrentMoE delegate ensemble: %w", err)
	}

	win := ttcRes.Winner
	outMu.Lock()
	outcome := outcomesByText[win.Text]
	outMu.Unlock()

	if ttcRes.WinnerVerified {
		return DelegateResponse{
			Status:           "verified",
			Patch:            outcome.patch,
			SelectedNeedles:  selected,
			CandidateIndex:   win.Index,
			CandidatesTried:  len(ttcRes.Candidates),
			ASTValid:         outcome.astValid,
			VerifierPassed:   true,
			VerifierStatus:   outcome.verifierStatus,
			VerifierOutput:   outcome.verifierOutput,
			WinningAdapterID: win.AdapterID,
		}, nil
	}

	status := "escalate"
	if !requireVerify {
		status = "verified"
	}
	return DelegateResponse{
		Status:           status,
		Patch:            outcome.patch,
		SelectedNeedles:  selected,
		CandidateIndex:   win.Index,
		CandidatesTried:  len(ttcRes.Candidates),
		ASTValid:         outcome.astValid,
		VerifierPassed:   false,
		VerifierStatus:   outcome.verifierStatus,
		VerifierOutput:   outcome.verifierOutput,
		Reason:           outcome.reason,
		Diagnostics:      outcome.diagnostics,
		WinningAdapterID: win.AdapterID,
	}, nil
}

// BuildRecurrentMoETTCBranchAdapters routes or resolves `.eosn` v2 RecurrentMoE Needles from
// this DelegateEngine and maps them into the heterogeneous Activated-LoRA branch
// layout (Slot 0 protected base greedy anchor, Slot 1 base stochastic, remaining
// slots assigned to routed specialists).
func (e *DelegateEngine) BuildRecurrentMoETTCBranchAdapters(ctx context.Context, promptText string, needleIDs []string, autoRoute bool, samples int) ([]RecurrentMoEBranchAdapter, []string) {
	if e == nil || e.registry == nil || samples < 2 {
		return nil, nil
	}
	qb, ok := e.backend.(*RecurrentMoEDelegateBackend)
	if !ok || qb == nil {
		return nil, nil
	}

	var selected []RoutedNeedle
	if len(needleIDs) > 0 {
		for _, id := range needleIDs {
			trimmed := strings.TrimSpace(id)
			if trimmed == "" {
				continue
			}
			for _, entry := range e.registry.Entries {
				if entry.Spec.ID == trimmed {
					selected = append(selected, RoutedNeedle{Entry: entry, Score: 1.0, Weight: 1.0})
					break
				}
			}
		}
	} else if autoRoute && strings.TrimSpace(promptText) != "" {
		routed, err := e.registry.Route(ctx, e.embedder, NeedleRouteQuery{
			Task: promptText,
			TopK: 3,
		})
		if err == nil {
			selected = routed
		}
	}
	if len(selected) == 0 {
		return nil, nil
	}

	type loadedSpec struct {
		id     string
		digest string
		suffix string
		handle backend.RecurrentMoELoRAHandle
	}
	var specialists []loadedSpec
	var ids []string
	qb.mu.Lock()
	for _, rn := range selected {
		if len(specialists) >= 3 {
			break
		}
		key := firstNonEmpty(rn.Entry.Spec.ID, rn.Entry.Path)
		if key == "" {
			continue
		}
		cached, err := qb.loadHandleLocked(key, rn.Entry)
		if err != nil {
			continue
		}
		specialists = append(specialists, loadedSpec{
			id:     cached.handle.AdapterID(),
			digest: cached.handle.Digest(),
			suffix: cached.pkg.Spec.ActivationSuffix,
			handle: cached.handle,
		})
		ids = append(ids, cached.handle.AdapterID())
	}
	qb.mu.Unlock()
	if len(specialists) == 0 {
		return nil, nil
	}

	branchAdapters := make([]RecurrentMoEBranchAdapter, samples)
	startSlot := 1
	if samples > 2 {
		startSlot = 2 // preserve Slot 0 greedy base + Slot 1 stochastic base
	}
	slot := startSlot
	for _, sp := range specialists {
		for copyIdx := 0; copyIdx < 2 && slot < samples; copyIdx++ {
			branchAdapters[slot] = RecurrentMoEBranchAdapter{
				AdapterID:        sp.id,
				Digest:           sp.digest,
				Handle:           sp.handle,
				ActivationSuffix: sp.suffix,
			}
			slot++
		}
	}
	for slot < samples {
		sp := specialists[(slot-startSlot)%len(specialists)]
		branchAdapters[slot] = RecurrentMoEBranchAdapter{
			AdapterID:        sp.id,
			Digest:           sp.digest,
			Handle:           sp.handle,
			ActivationSuffix: sp.suffix,
		}
		slot++
	}
	return branchAdapters, ids
}
