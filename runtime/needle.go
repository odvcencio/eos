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
)

const (
	needleFileMagic   = "EOSN"
	needleFileVersion = uint32(1)
	needleHeaderBytes = 12 // 4 magic + 4 version + 4 manifestLen
)

// BackbonePreset defines a named Eos looped-transformer backbone configuration.
type BackbonePreset struct {
	Name        string        `json:"name"`
	Description string        `json:"description"`
	Config      DecoderConfig `json:"config"`
	VocabSize   int           `json:"vocab_size"`
}

var needleBackbonePresets = []BackbonePreset{
	{
		Name:        "needle-27m",
		Description: "27M surgical LoRA backbone (8 physical / 16 logical layers, GQA 8/2, loop [2,6)x3, SWA 256)",
		VocabSize:   8192,
		Config: DecoderConfig{
			ModelType:             "eos_loop",
			VocabSize:             8192,
			HiddenSize:            512,
			IntermediateSize:      1408,
			NumHiddenLayers:       8,
			NumAttentionHeads:     8,
			NumKeyValueHeads:      2,
			HeadDim:               64,
			MaxPositionEmbeddings: 8192,
			RMSNormEps:            1e-6,
			RopeTheta:             1e6,
			TieWordEmbeddings:     true,
			LoopStart:             2,
			LoopEnd:               6,
			LoopPasses:            3,
			SlidingWindowSize:     256,
			GlobalLayerStride:     4,
			FinalLogitSoftcap:     30,
		},
	},
	{
		Name:        "needle-88m",
		Description: "88M surgical LoRA backbone (12 physical / 24 logical layers, GQA 12/4, loop [3,9)x3, SWA 512)",
		VocabSize:   16384,
		Config: DecoderConfig{
			ModelType:             "eos_loop",
			VocabSize:             16384,
			HiddenSize:            768,
			IntermediateSize:      2048,
			NumHiddenLayers:       12,
			NumAttentionHeads:     12,
			NumKeyValueHeads:      4,
			HeadDim:               64,
			MaxPositionEmbeddings: 8192,
			RMSNormEps:            1e-6,
			RopeTheta:             1e6,
			TieWordEmbeddings:     true,
			LoopStart:             3,
			LoopEnd:               9,
			LoopPasses:            3,
			SlidingWindowSize:     512,
			GlobalLayerStride:     4,
			FinalLogitSoftcap:     30,
		},
	},
	{
		Name:        "needle-214m",
		Description: "214M surgical LoRA backbone (16 physical / 32 logical layers, GQA 16/4, loop [4,12)x3, SWA 1024)",
		VocabSize:   32768,
		Config: DecoderConfig{
			ModelType:             "eos_loop",
			VocabSize:             32768,
			HiddenSize:            1024,
			IntermediateSize:      2816,
			NumHiddenLayers:       16,
			NumAttentionHeads:     16,
			NumKeyValueHeads:      4,
			HeadDim:               64,
			MaxPositionEmbeddings: 8192,
			RMSNormEps:            1e-6,
			RopeTheta:             1e6,
			TieWordEmbeddings:     true,
			LoopStart:             4,
			LoopEnd:               12,
			LoopPasses:            3,
			SlidingWindowSize:     1024,
			GlobalLayerStride:     4,
			FinalLogitSoftcap:     30,
		},
	},
	{
		Name:        "needle-396m",
		Description: "396M surgical LoRA backbone (20 physical / 44 logical layers, GQA 20/4, loop [4,16)x3, SWA 1024)",
		VocabSize:   32768,
		Config: DecoderConfig{
			ModelType:             "eos_loop",
			VocabSize:             32768,
			HiddenSize:            1280,
			IntermediateSize:      3584,
			NumHiddenLayers:       20,
			NumAttentionHeads:     20,
			NumKeyValueHeads:      4,
			HeadDim:               64,
			MaxPositionEmbeddings: 8192,
			RMSNormEps:            1e-6,
			RopeTheta:             1e6,
			TieWordEmbeddings:     true,
			LoopStart:             4,
			LoopEnd:               16,
			LoopPasses:            3,
			SlidingWindowSize:     1024,
			GlobalLayerStride:     4,
			FinalLogitSoftcap:     30,
		},
	},
	{
		Name:        "needle-538m",
		Description: "538M surgical LoRA backbone (20 physical / 44 logical layers, GQA 24/4, loop [4,16)x3, SWA 1024)",
		VocabSize:   32768,
		Config: DecoderConfig{
			ModelType:             "eos_loop",
			VocabSize:             32768,
			HiddenSize:            1536,
			IntermediateSize:      4096,
			NumHiddenLayers:       20,
			NumAttentionHeads:     24,
			NumKeyValueHeads:      4,
			HeadDim:               64,
			MaxPositionEmbeddings: 8192,
			RMSNormEps:            1e-6,
			RopeTheta:             1e6,
			TieWordEmbeddings:     true,
			LoopStart:             4,
			LoopEnd:               16,
			LoopPasses:            3,
			SlidingWindowSize:     1024,
			GlobalLayerStride:     4,
			FinalLogitSoftcap:     30,
		},
	},
}

// ListBackbonePresets returns all supported Eos Needle backbone presets in ascending size order.
func ListBackbonePresets() []BackbonePreset {
	out := make([]BackbonePreset, len(needleBackbonePresets))
	copy(out, needleBackbonePresets)
	return out
}

// ResolveBackbonePreset resolves a named backbone preset (case-insensitive, normalized).
func ResolveBackbonePreset(name string) (BackbonePreset, error) {
	norm := strings.ToLower(strings.TrimSpace(name))
	norm = strings.ReplaceAll(norm, "_", "-")
	norm = strings.ReplaceAll(norm, " ", "-")
	if norm != "" && !strings.HasPrefix(norm, "needle-") {
		norm = "needle-" + norm
	}
	for _, p := range needleBackbonePresets {
		if p.Name == norm {
			if err := p.Config.NormalizeAndValidate(); err != nil {
				return BackbonePreset{}, err
			}
			return p, nil
		}
	}
	return BackbonePreset{}, fmt.Errorf("unknown needle backbone preset %q", name)
}

// DecoderConfigGeometryHash returns a deterministic SHA-256 hex digest over normalized
// architectural geometry so LoRA needles can verify backbone compatibility.
func DecoderConfigGeometryHash(cfg DecoderConfig) string {
	kvHeads := cfg.NumKeyValueHeads
	if kvHeads == 0 && cfg.NumAttentionHeads > 0 {
		kvHeads = cfg.NumAttentionHeads
	}
	headDim := cfg.HeadDim
	if headDim == 0 && cfg.NumAttentionHeads > 0 && cfg.HiddenSize%cfg.NumAttentionHeads == 0 {
		headDim = cfg.HiddenSize / cfg.NumAttentionHeads
	}
	canonical := fmt.Sprintf(
		"eos.decoder.geom.v1|h=%d|i=%d|l=%d|q=%d|kv=%d|hd=%d|ls=%d|le=%d|lp=%d",
		cfg.HiddenSize,
		cfg.IntermediateSize,
		cfg.NumHiddenLayers,
		cfg.NumAttentionHeads,
		kvHeads,
		headDim,
		cfg.LoopStart,
		cfg.LoopEnd,
		cfg.LoopPasses,
	)
	sum := sha256.Sum256([]byte(canonical))
	return hex.EncodeToString(sum[:])
}

// NeedleVerifierSpec describes how a minted LoRA needle's output is verified.
type NeedleVerifierSpec struct {
	VerifyAST           bool     `json:"verify_ast,omitempty"`
	Command             string   `json:"command,omitempty"`
	TimeoutSeconds      int      `json:"timeout_seconds,omitempty"`
	RequiredSubstrings  []string `json:"required_substrings,omitempty"`
	ForbiddenSubstrings []string `json:"forbidden_substrings,omitempty"`
	RequiredQueries     []string `json:"required_queries,omitempty"`
	ForbiddenQueries    []string `json:"forbidden_queries,omitempty"`
	PreserveSiblings    bool     `json:"preserve_siblings,omitempty"`
}

// NeedleMetrics captures training and evaluation telemetry for a LoRA needle.
type NeedleMetrics struct {
	TrainSteps     int     `json:"train_steps,omitempty"`
	InitialLoss    float32 `json:"initial_loss,omitempty"`
	FinalLoss      float32 `json:"final_loss,omitempty"`
	PassAt1        float64 `json:"pass_at_1,omitempty"`
	PassAtN        float64 `json:"pass_at_n,omitempty"`
	EscalationRate float64 `json:"escalation_rate,omitempty"`
	TeacherModel   string  `json:"teacher_model,omitempty"`
	CreatedAt      string  `json:"created_at,omitempty"`
}

// NeedleSpec describes metadata, target architecture, and verification rules for a LoRA needle.
type NeedleSpec struct {
	ID               string             `json:"id"`
	Name             string             `json:"name"`
	Description      string             `json:"description,omitempty"`
	Category         string             `json:"category,omitempty"`
	Languages        []string           `json:"languages,omitempty"`
	Tags             []string           `json:"tags,omitempty"`
	BaseModel        string             `json:"base_model,omitempty"`
	BaseGeometryHash string             `json:"base_geometry_hash,omitempty"`
	TokenGate        *NeedleTokenGate   `json:"token_gate,omitempty"`
	Completion       string             `json:"completion,omitempty"`
	Rank             int                `json:"rank"`
	Alpha            float32            `json:"alpha"`
	Targets          []string           `json:"targets,omitempty"`
	PromptTemplate   string             `json:"prompt_template,omitempty"`
	Verifier         NeedleVerifierSpec `json:"verifier,omitempty"`
	Metrics          NeedleMetrics      `json:"metrics,omitempty"`
}

// NeedleTensor holds one LoRA A or B matrix in f32, q8, or q4 format.
type NeedleTensor struct {
	Name      string            `json:"name"`
	Rows      int               `json:"rows"`
	Cols      int               `json:"cols"`
	Format    WeightQuantFormat `json:"format"`
	GroupSize int               `json:"group_size,omitempty"`
	F32       []float32         `json:"-"`
	Q8        []int8            `json:"-"`
	Q4        []byte            `json:"-"`
	Scales    []float32         `json:"-"`
}

// DequantizeF32 reconstructs row-major float32 values [Rows, Cols] using LinearWeight.
func (t NeedleTensor) DequantizeF32() ([]float32, error) {
	if t.Rows <= 0 || t.Cols <= 0 {
		return nil, fmt.Errorf("needle tensor %q dims [%d, %d] must be positive", t.Name, t.Rows, t.Cols)
	}
	n := t.Rows * t.Cols
	switch t.Format {
	case WeightFormatF32:
		if len(t.F32) != n {
			return nil, fmt.Errorf("needle tensor %q f32 len = %d, want %d", t.Name, len(t.F32), n)
		}
		return append([]float32(nil), t.F32...), nil
	case WeightFormatQ8:
		gs := t.GroupSize
		if gs <= 0 {
			gs = defaultLinearWeightGroupSize
		}
		groupsPerRow := (t.Cols + gs - 1) / gs
		if len(t.Q8) != n {
			return nil, fmt.Errorf("needle tensor %q q8 len = %d, want %d", t.Name, len(t.Q8), n)
		}
		if len(t.Scales) != t.Rows*groupsPerRow {
			return nil, fmt.Errorf("needle tensor %q scales len = %d, want %d", t.Name, len(t.Scales), t.Rows*groupsPerRow)
		}
		lw := &LinearWeight{
			Rows:      t.Rows,
			Cols:      t.Cols,
			Format:    WeightFormatQ8,
			GroupSize: gs,
			Q8:        t.Q8,
			Scales:    t.Scales,
		}
		return dequantizeLinearWeightF32(lw)
	case WeightFormatQ4:
		gs := t.GroupSize
		if gs <= 0 {
			gs = defaultLinearWeightGroupSize
		}
		bytesPerRow := (t.Cols + 1) / 2
		groupsPerRow := (t.Cols + gs - 1) / gs
		if len(t.Q4) != t.Rows*bytesPerRow {
			return nil, fmt.Errorf("needle tensor %q q4 len = %d, want %d", t.Name, len(t.Q4), t.Rows*bytesPerRow)
		}
		if len(t.Scales) != t.Rows*groupsPerRow {
			return nil, fmt.Errorf("needle tensor %q scales len = %d, want %d", t.Name, len(t.Scales), t.Rows*groupsPerRow)
		}
		lw := &LinearWeight{
			Rows:      t.Rows,
			Cols:      t.Cols,
			Format:    WeightFormatQ4,
			GroupSize: gs,
			Q4:        t.Q4,
			Scales:    t.Scales,
		}
		return dequantizeLinearWeightF32(lw)
	default:
		return nil, fmt.Errorf("needle tensor %q unsupported format %q", t.Name, t.Format)
	}
}

// NeedlePackage is the in-memory representation of a `.needle` LoRA adapter container.
type NeedlePackage struct {
	Spec          NeedleSpec              `json:"spec"`
	Tensors       map[string]NeedleTensor `json:"tensors"`
	Order         []string                `json:"order"`
	PayloadSHA256 string                  `json:"payload_sha256"`
	FileBytes     int64                   `json:"file_bytes"`
}

type parsedNeedleTensorName struct {
	layer  int
	module string
	side   string // "lora_A" or "lora_B"
}

func parseNeedleTensorName(name string) (parsedNeedleTensorName, error) {
	parts := strings.Split(name, ".")
	if len(parts) != 4 || parts[0] != "layer" {
		return parsedNeedleTensorName{}, fmt.Errorf("invalid needle tensor name %q (want layer.<idx>.<module>.lora_{A,B})", name)
	}
	layerIdx, err := strconv.Atoi(parts[1])
	if err != nil || layerIdx < 0 {
		return parsedNeedleTensorName{}, fmt.Errorf("invalid layer index in needle tensor name %q", name)
	}
	mod := strings.TrimSpace(parts[2])
	if mod == "" || mod != parts[2] {
		return parsedNeedleTensorName{}, fmt.Errorf("invalid module name in needle tensor name %q", name)
	}
	side := parts[3]
	if side != "lora_A" && side != "lora_B" {
		return parsedNeedleTensorName{}, fmt.Errorf("invalid LoRA side in needle tensor name %q (want lora_A or lora_B)", name)
	}
	return parsedNeedleTensorName{layer: layerIdx, module: mod, side: side}, nil
}

// QuantizeNeedleFromF32 validates LoRA tensor shapes/names, quantizes weights to Q8 (default) or F32,
// and returns a checksummed NeedlePackage.
func QuantizeNeedleFromF32(spec NeedleSpec, weights map[string][]float32, format WeightQuantFormat, groupSize int) (*NeedlePackage, error) {
	if spec.Rank <= 0 {
		return nil, fmt.Errorf("needle rank must be > 0, got %d", spec.Rank)
	}
	if spec.Alpha < 0 {
		return nil, fmt.Errorf("needle alpha must be >= 0, got %g", spec.Alpha)
	}
	if spec.Alpha == 0 {
		spec.Alpha = float32(spec.Rank)
	}
	if len(weights) == 0 {
		return nil, fmt.Errorf("needle weights map cannot be empty")
	}

	var normFmt WeightQuantFormat
	if strings.TrimSpace(string(format)) == "" {
		normFmt = WeightFormatQ8
	} else {
		parsed, err := ParseWeightQuantFormat(string(format))
		if err != nil {
			return nil, err
		}
		normFmt = parsed
	}
	if normFmt != WeightFormatQ8 && normFmt != WeightFormatQ4 && normFmt != WeightFormatF32 {
		return nil, fmt.Errorf("needle format %q unsupported (want q8, q4, or f32)", normFmt)
	}
	if (normFmt == WeightFormatQ8 || normFmt == WeightFormatQ4) && groupSize <= 0 {
		groupSize = defaultLinearWeightGroupSize
	}

	type sortableName struct {
		name   string
		parsed parsedNeedleTensorName
	}
	names := make([]sortableName, 0, len(weights))
	targetSet := make(map[string]struct{})
	for name := range weights {
		p, err := parseNeedleTensorName(name)
		if err != nil {
			return nil, err
		}
		names = append(names, sortableName{name: name, parsed: p})
		targetSet[p.module] = struct{}{}
	}
	sort.Slice(names, func(i, j int) bool {
		a, b := names[i].parsed, names[j].parsed
		if a.layer != b.layer {
			return a.layer < b.layer
		}
		if a.module != b.module {
			return a.module < b.module
		}
		return a.side < b.side
	})

	if len(spec.Targets) == 0 {
		targets := make([]string, 0, len(targetSet))
		for m := range targetSet {
			targets = append(targets, m)
		}
		sort.Strings(targets)
		spec.Targets = targets
	}

	tensors := make(map[string]NeedleTensor, len(names))
	order := make([]string, 0, len(names))
	for _, item := range names {
		vals := weights[item.name]
		if len(vals) == 0 || len(vals)%spec.Rank != 0 {
			return nil, fmt.Errorf("needle tensor %q len=%d must be positive and divisible by rank=%d", item.name, len(vals), spec.Rank)
		}
		var rows, cols int
		if item.parsed.side == "lora_A" {
			rows = spec.Rank
			cols = len(vals) / spec.Rank
		} else {
			cols = spec.Rank
			rows = len(vals) / spec.Rank
		}

		lw, err := QuantizeLinearWeight(rows, cols, vals, normFmt, groupSize)
		if err != nil {
			return nil, fmt.Errorf("quantize %q: %w", item.name, err)
		}
		tensors[item.name] = NeedleTensor{
			Name:      item.name,
			Rows:      lw.Rows,
			Cols:      lw.Cols,
			Format:    lw.Format,
			GroupSize: lw.GroupSize,
			F32:       lw.F32,
			Q8:        lw.Q8,
			Q4:        lw.Q4,
			Scales:    lw.Scales,
		}
		order = append(order, item.name)
	}

	pkg := &NeedlePackage{
		Spec:    spec,
		Tensors: tensors,
		Order:   order,
	}
	_, payload, err := serializeNeedlePayload(pkg)
	if err != nil {
		return nil, err
	}
	sum := sha256.Sum256(payload)
	pkg.PayloadSHA256 = hex.EncodeToString(sum[:])
	return pkg, nil
}

type needleFileTensorRecord struct {
	Name         string            `json:"name"`
	Rows         int               `json:"rows"`
	Cols         int               `json:"cols"`
	Format       WeightQuantFormat `json:"format"`
	GroupSize    int               `json:"group_size,omitempty"`
	DataOffset   uint64            `json:"data_offset"`
	DataBytes    uint64            `json:"data_bytes"`
	ScalesOffset uint64            `json:"scales_offset,omitempty"`
	ScalesBytes  uint64            `json:"scales_bytes,omitempty"`
}

type needleFileManifest struct {
	Spec          NeedleSpec               `json:"spec"`
	Tensors       []needleFileTensorRecord `json:"tensors"`
	PayloadSHA256 string                   `json:"payload_sha256"`
}

func serializeNeedlePayload(pkg *NeedlePackage) ([]needleFileTensorRecord, []byte, error) {
	if pkg == nil {
		return nil, nil, fmt.Errorf("nil needle package")
	}
	order := pkg.Order
	if len(order) == 0 && len(pkg.Tensors) > 0 {
		order = make([]string, 0, len(pkg.Tensors))
		for k := range pkg.Tensors {
			order = append(order, k)
		}
		sort.Strings(order)
	}
	if len(order) == 0 {
		return nil, nil, fmt.Errorf("needle package has no tensors")
	}

	records := make([]needleFileTensorRecord, 0, len(order))
	var totalBytes uint64
	for _, name := range order {
		t, ok := pkg.Tensors[name]
		if !ok {
			return nil, nil, fmt.Errorf("needle package missing tensor %q listed in order", name)
		}
		if t.Rows <= 0 || t.Cols <= 0 {
			return nil, nil, fmt.Errorf("needle tensor %q dims [%d, %d] must be positive", name, t.Rows, t.Cols)
		}
		n := t.Rows * t.Cols
		rec := needleFileTensorRecord{
			Name:      name,
			Rows:      t.Rows,
			Cols:      t.Cols,
			Format:    t.Format,
			GroupSize: t.GroupSize,
		}
		switch t.Format {
		case WeightFormatF32:
			if len(t.F32) != n {
				return nil, nil, fmt.Errorf("needle tensor %q f32 len=%d, want %d", name, len(t.F32), n)
			}
			rec.DataOffset = totalBytes
			rec.DataBytes = uint64(n) * 4
			totalBytes += rec.DataBytes
		case WeightFormatQ8:
			gs := t.GroupSize
			if gs <= 0 {
				gs = defaultLinearWeightGroupSize
			}
			rec.GroupSize = gs
			groupsPerRow := (t.Cols + gs - 1) / gs
			if len(t.Q8) != n {
				return nil, nil, fmt.Errorf("needle tensor %q q8 len=%d, want %d", name, len(t.Q8), n)
			}
			if len(t.Scales) != t.Rows*groupsPerRow {
				return nil, nil, fmt.Errorf("needle tensor %q scales len=%d, want %d", name, len(t.Scales), t.Rows*groupsPerRow)
			}
			rec.DataOffset = totalBytes
			rec.DataBytes = uint64(n)
			totalBytes += rec.DataBytes
			rec.ScalesOffset = totalBytes
			rec.ScalesBytes = uint64(len(t.Scales)) * 4
			totalBytes += rec.ScalesBytes
		case WeightFormatQ4:
			gs := t.GroupSize
			if gs <= 0 {
				gs = defaultLinearWeightGroupSize
			}
			rec.GroupSize = gs
			bytesPerRow := (t.Cols + 1) / 2
			groupsPerRow := (t.Cols + gs - 1) / gs
			if len(t.Q4) != t.Rows*bytesPerRow {
				return nil, nil, fmt.Errorf("needle tensor %q q4 len=%d, want %d", name, len(t.Q4), t.Rows*bytesPerRow)
			}
			if len(t.Scales) != t.Rows*groupsPerRow {
				return nil, nil, fmt.Errorf("needle tensor %q scales len=%d, want %d", name, len(t.Scales), t.Rows*groupsPerRow)
			}
			rec.DataOffset = totalBytes
			rec.DataBytes = uint64(len(t.Q4))
			totalBytes += rec.DataBytes
			rec.ScalesOffset = totalBytes
			rec.ScalesBytes = uint64(len(t.Scales)) * 4
			totalBytes += rec.ScalesBytes
		default:
			return nil, nil, fmt.Errorf("needle tensor %q unsupported format %q", name, t.Format)
		}
		records = append(records, rec)
	}

	payload := make([]byte, totalBytes)
	for _, rec := range records {
		t := pkg.Tensors[rec.Name]
		switch rec.Format {
		case WeightFormatF32:
			dst := payload[rec.DataOffset : rec.DataOffset+rec.DataBytes]
			for i, v := range t.F32 {
				binary.LittleEndian.PutUint32(dst[i*4:], math.Float32bits(v))
			}
		case WeightFormatQ8:
			dstQ := payload[rec.DataOffset : rec.DataOffset+rec.DataBytes]
			for i, q := range t.Q8 {
				dstQ[i] = byte(q)
			}
			dstS := payload[rec.ScalesOffset : rec.ScalesOffset+rec.ScalesBytes]
			for i, s := range t.Scales {
				binary.LittleEndian.PutUint32(dstS[i*4:], math.Float32bits(s))
			}
		case WeightFormatQ4:
			dstQ := payload[rec.DataOffset : rec.DataOffset+rec.DataBytes]
			copy(dstQ, t.Q4)
			dstS := payload[rec.ScalesOffset : rec.ScalesOffset+rec.ScalesBytes]
			for i, s := range t.Scales {
				binary.LittleEndian.PutUint32(dstS[i*4:], math.Float32bits(s))
			}
		}
	}
	return records, payload, nil
}

// SaveNeedleFile writes pkg to path in the binary `.needle` container format (EOSN v1).
func SaveNeedleFile(path string, pkg *NeedlePackage) error {
	if strings.TrimSpace(path) == "" {
		return fmt.Errorf("needle file path is required")
	}
	records, payload, err := serializeNeedlePayload(pkg)
	if err != nil {
		return err
	}
	sum := sha256.Sum256(payload)
	shaHex := hex.EncodeToString(sum[:])

	manifest := needleFileManifest{
		Spec:          pkg.Spec,
		Tensors:       records,
		PayloadSHA256: shaHex,
	}
	manifestBytes, err := json.Marshal(manifest)
	if err != nil {
		return fmt.Errorf("marshal needle manifest: %w", err)
	}

	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("create needle dir: %w", err)
	}

	totalLen := needleHeaderBytes + len(manifestBytes) + len(payload)
	out := make([]byte, totalLen)
	copy(out[0:4], needleFileMagic)
	binary.LittleEndian.PutUint32(out[4:8], needleFileVersion)
	binary.LittleEndian.PutUint32(out[8:12], uint32(len(manifestBytes)))
	copy(out[12:12+len(manifestBytes)], manifestBytes)
	copy(out[12+len(manifestBytes):], payload)

	tmpFile, err := os.CreateTemp(dir, ".needle-*.tmp")
	if err != nil {
		return fmt.Errorf("create temp needle file: %w", err)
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
		return fmt.Errorf("write needle file: %w", err)
	}
	if err := tmpFile.Close(); err != nil {
		return fmt.Errorf("close needle file: %w", err)
	}
	if err := os.Rename(tmpName, path); err != nil {
		return fmt.Errorf("rename needle file: %w", err)
	}
	cleanup = false

	pkg.PayloadSHA256 = shaHex
	pkg.FileBytes = int64(totalLen)
	return nil
}

// LoadNeedleFile reads and checksum-verifies a `.needle` binary container from path.
func LoadNeedleFile(path string) (*NeedlePackage, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read needle file: %w", err)
	}
	if len(raw) < needleHeaderBytes {
		return nil, fmt.Errorf("needle file %q truncated (%d bytes)", path, len(raw))
	}
	if string(raw[0:4]) != needleFileMagic {
		return nil, fmt.Errorf("needle file %q bad magic %q (want %q)", path, string(raw[0:4]), needleFileMagic)
	}
	version := binary.LittleEndian.Uint32(raw[4:8])
	if version != needleFileVersion {
		return nil, fmt.Errorf("needle file %q unsupported version %d (want %d)", path, version, needleFileVersion)
	}
	manifestLen := binary.LittleEndian.Uint32(raw[8:12])
	if manifestLen == 0 || uint64(needleHeaderBytes)+uint64(manifestLen) > uint64(len(raw)) {
		return nil, fmt.Errorf("needle file %q invalid manifest length %d", path, manifestLen)
	}

	manifestEnd := needleHeaderBytes + int(manifestLen)
	var manifest needleFileManifest
	if err := json.Unmarshal(raw[needleHeaderBytes:manifestEnd], &manifest); err != nil {
		return nil, fmt.Errorf("parse needle manifest %q: %w", path, err)
	}

	payload := raw[manifestEnd:]
	sum := sha256.Sum256(payload)
	gotSHA := hex.EncodeToString(sum[:])
	if !strings.EqualFold(gotSHA, manifest.PayloadSHA256) {
		return nil, fmt.Errorf("needle file %q payload SHA-256 mismatch: got %s, want %s", path, gotSHA, manifest.PayloadSHA256)
	}

	tensors := make(map[string]NeedleTensor, len(manifest.Tensors))
	order := make([]string, 0, len(manifest.Tensors))
	payloadLen := uint64(len(payload))
	for _, rec := range manifest.Tensors {
		if rec.Rows <= 0 || rec.Cols <= 0 {
			return nil, fmt.Errorf("needle tensor %q invalid dims [%d, %d]", rec.Name, rec.Rows, rec.Cols)
		}
		if rec.DataOffset > payloadLen || rec.DataBytes > payloadLen-rec.DataOffset {
			return nil, fmt.Errorf("needle tensor %q data range [%d, +%d) out of bounds (%d)", rec.Name, rec.DataOffset, rec.DataBytes, payloadLen)
		}
		n := uint64(rec.Rows) * uint64(rec.Cols)
		nt := NeedleTensor{
			Name:      rec.Name,
			Rows:      rec.Rows,
			Cols:      rec.Cols,
			Format:    rec.Format,
			GroupSize: rec.GroupSize,
		}
		switch rec.Format {
		case WeightFormatF32:
			if rec.DataBytes != n*4 {
				return nil, fmt.Errorf("needle tensor %q f32 byte count=%d, want %d", rec.Name, rec.DataBytes, n*4)
			}
			src := payload[rec.DataOffset : rec.DataOffset+rec.DataBytes]
			f32 := make([]float32, n)
			for i := range f32 {
				f32[i] = math.Float32frombits(binary.LittleEndian.Uint32(src[i*4:]))
			}
			nt.F32 = f32
		case WeightFormatQ8:
			gs := rec.GroupSize
			if gs <= 0 {
				gs = defaultLinearWeightGroupSize
			}
			nt.GroupSize = gs
			groupsPerRow := (rec.Cols + gs - 1) / gs
			expectedScales := uint64(rec.Rows) * uint64(groupsPerRow) * 4
			if rec.DataBytes != n {
				return nil, fmt.Errorf("needle tensor %q q8 byte count=%d, want %d", rec.Name, rec.DataBytes, n)
			}
			if rec.ScalesOffset > payloadLen || rec.ScalesBytes > payloadLen-rec.ScalesOffset {
				return nil, fmt.Errorf("needle tensor %q scales range [%d, +%d) out of bounds (%d)", rec.Name, rec.ScalesOffset, rec.ScalesBytes, payloadLen)
			}
			if rec.ScalesBytes != expectedScales {
				return nil, fmt.Errorf("needle tensor %q scales byte count=%d, want %d", rec.Name, rec.ScalesBytes, expectedScales)
			}
			srcQ := payload[rec.DataOffset : rec.DataOffset+rec.DataBytes]
			q8 := make([]int8, n)
			for i, b := range srcQ {
				q8[i] = int8(b)
			}
			srcS := payload[rec.ScalesOffset : rec.ScalesOffset+rec.ScalesBytes]
			scales := make([]float32, rec.Rows*groupsPerRow)
			for i := range scales {
				scales[i] = math.Float32frombits(binary.LittleEndian.Uint32(srcS[i*4:]))
			}
			nt.Q8 = q8
			nt.Scales = scales
		case WeightFormatQ4:
			gs := rec.GroupSize
			if gs <= 0 {
				gs = defaultLinearWeightGroupSize
			}
			nt.GroupSize = gs
			bytesPerRow := (rec.Cols + 1) / 2
			groupsPerRow := (rec.Cols + gs - 1) / gs
			expectedData := uint64(rec.Rows) * uint64(bytesPerRow)
			expectedScales := uint64(rec.Rows) * uint64(groupsPerRow) * 4
			if rec.DataBytes != expectedData {
				return nil, fmt.Errorf("needle tensor %q q4 byte count=%d, want %d", rec.Name, rec.DataBytes, expectedData)
			}
			if rec.ScalesOffset > payloadLen || rec.ScalesBytes > payloadLen-rec.ScalesOffset {
				return nil, fmt.Errorf("needle tensor %q scales range [%d, +%d) out of bounds (%d)", rec.Name, rec.ScalesOffset, rec.ScalesBytes, payloadLen)
			}
			if rec.ScalesBytes != expectedScales {
				return nil, fmt.Errorf("needle tensor %q scales byte count=%d, want %d", rec.Name, rec.ScalesBytes, expectedScales)
			}
			q4 := make([]byte, expectedData)
			copy(q4, payload[rec.DataOffset:rec.DataOffset+rec.DataBytes])
			srcS := payload[rec.ScalesOffset : rec.ScalesOffset+rec.ScalesBytes]
			scales := make([]float32, rec.Rows*groupsPerRow)
			for i := range scales {
				scales[i] = math.Float32frombits(binary.LittleEndian.Uint32(srcS[i*4:]))
			}
			nt.Q4 = q4
			nt.Scales = scales
		default:
			return nil, fmt.Errorf("needle tensor %q unsupported format %q", rec.Name, rec.Format)
		}
		tensors[rec.Name] = nt
		order = append(order, rec.Name)
	}

	return &NeedlePackage{
		Spec:          manifest.Spec,
		Tensors:       tensors,
		Order:         order,
		PayloadSHA256: gotSHA,
		FileBytes:     int64(len(raw)),
	}, nil
}

// ToDecoderLoRA converts a NeedlePackage into a DecoderLoRAAdapter compatible with
// DecoderModel.SetLoRA. When both lora_A and lora_B of a target projection are stored
// in WeightFormatQ4, their packed Q4 nibbles and scales are preserved directly for
// compact CPU and CUDA execution without expanding to float32.
func (pkg *NeedlePackage) ToDecoderLoRA(cfg DecoderConfig, weight float32) (DecoderLoRAAdapter, error) {
	if pkg == nil {
		return DecoderLoRAAdapter{}, fmt.Errorf("nil needle package")
	}
	if err := cfg.NormalizeAndValidate(); err != nil {
		return DecoderLoRAAdapter{}, fmt.Errorf("invalid decoder config: %w", err)
	}
	if math.IsNaN(float64(weight)) || math.IsInf(float64(weight), 0) {
		return DecoderLoRAAdapter{}, fmt.Errorf("invalid needle weight %v", weight)
	}
	wantGeom := DecoderConfigGeometryHash(cfg)
	if gotGeom := strings.TrimSpace(pkg.Spec.BaseGeometryHash); gotGeom != "" && gotGeom != wantGeom {
		return DecoderLoRAAdapter{}, fmt.Errorf(
			"needle %q base geometry hash %s does not match decoder geometry %s",
			pkg.Spec.ID, gotGeom, wantGeom,
		)
	}

	rank := pkg.Spec.Rank
	if rank <= 0 {
		return DecoderLoRAAdapter{}, fmt.Errorf("needle %q rank must be > 0, got %d", pkg.Spec.ID, rank)
	}
	alpha := pkg.Spec.Alpha
	if math.IsNaN(float64(alpha)) || math.IsInf(float64(alpha), 0) || alpha < 0 {
		return DecoderLoRAAdapter{}, fmt.Errorf("needle %q invalid alpha %v", pkg.Spec.ID, alpha)
	}
	if alpha == 0 {
		alpha = float32(rank) * 2
	}
	if len(pkg.Tensors) == 0 {
		return DecoderLoRAAdapter{}, fmt.Errorf("needle %q contains no tensors", pkg.Spec.ID)
	}

	hidden := cfg.HiddenSize
	inter := cfg.IntermediateSize
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim

	expectedDims := func(mod string) (inDim, outDim int, err error) {
		switch mod {
		case "q_proj":
			return hidden, qDim, nil
		case "k_proj":
			return hidden, kvDim, nil
		case "v_proj":
			return hidden, kvDim, nil
		case "o_proj":
			return qDim, hidden, nil
		case "gate_proj":
			return hidden, inter, nil
		case "up_proj":
			return hidden, inter, nil
		case "down_proj":
			return inter, hidden, nil
		default:
			return 0, 0, fmt.Errorf("unsupported needle LoRA module %q", mod)
		}
	}

	type pairKey struct {
		layer  int
		module string
	}
	type tensorPair struct {
		a    NeedleTensor
		b    NeedleTensor
		hasA bool
		hasB bool
	}

	pairs := make(map[pairKey]*tensorPair)
	keys := make([]pairKey, 0, len(pkg.Tensors)/2)
	for name, nt := range pkg.Tensors {
		parsed, err := parseNeedleTensorName(name)
		if err != nil {
			return DecoderLoRAAdapter{}, err
		}
		if parsed.layer < 0 || parsed.layer >= cfg.NumHiddenLayers {
			return DecoderLoRAAdapter{}, fmt.Errorf(
				"needle tensor %q layer %d out of range [0, %d)",
				name, parsed.layer, cfg.NumHiddenLayers,
			)
		}
		k := pairKey{layer: parsed.layer, module: parsed.module}
		p, ok := pairs[k]
		if !ok {
			p = &tensorPair{}
			pairs[k] = p
			keys = append(keys, k)
		}
		if parsed.side == "lora_A" {
			p.a = nt
			p.hasA = true
		} else {
			p.b = nt
			p.hasB = true
		}
	}

	sort.Slice(keys, func(i, j int) bool {
		if keys[i].layer != keys[j].layer {
			return keys[i].layer < keys[j].layer
		}
		return keys[i].module < keys[j].module
	})

	layers := make([]DecoderLoRALayer, cfg.NumHiddenLayers)
	for _, k := range keys {
		p := pairs[k]
		if !p.hasA || !p.hasB {
			return DecoderLoRAAdapter{}, fmt.Errorf(
				"needle %q layer %d module %q missing lora_A or lora_B",
				pkg.Spec.ID, k.layer, k.module,
			)
		}
		inDim, outDim, err := expectedDims(k.module)
		if err != nil {
			return DecoderLoRAAdapter{}, err
		}
		if p.a.Rows != rank || p.a.Cols != inDim {
			return DecoderLoRAAdapter{}, fmt.Errorf(
				"needle layer.%d.%s.lora_A shape [%d, %d], want [%d, %d]",
				k.layer, k.module, p.a.Rows, p.a.Cols, rank, inDim,
			)
		}
		if p.b.Rows != outDim || p.b.Cols != rank {
			return DecoderLoRAAdapter{}, fmt.Errorf(
				"needle layer.%d.%s.lora_B shape [%d, %d], want [%d, %d]",
				k.layer, k.module, p.b.Rows, p.b.Cols, outDim, rank,
			)
		}

		var mat *DecoderLoRAMatrix
		gsA := p.a.GroupSize
		if gsA <= 0 {
			gsA = defaultLinearWeightGroupSize
		}
		gsB := p.b.GroupSize
		if gsB <= 0 {
			gsB = defaultLinearWeightGroupSize
		}
		if p.a.Format == WeightFormatQ4 && p.b.Format == WeightFormatQ4 && gsA == gsB {
			mat = &DecoderLoRAMatrix{
				Rank:      rank,
				InDim:     inDim,
				OutDim:    outDim,
				Format:    WeightFormatQ4,
				GroupSize: gsA,
				AQ4:       append([]byte(nil), p.a.Q4...),
				AScales:   append([]float32(nil), p.a.Scales...),
				BQ4:       append([]byte(nil), p.b.Q4...),
				BScales:   append([]float32(nil), p.b.Scales...),
			}
		} else {
			aVals, err := p.a.DequantizeF32()
			if err != nil {
				return DecoderLoRAAdapter{}, fmt.Errorf("dequantize layer.%d.%s.lora_A: %w", k.layer, k.module, err)
			}
			bVals, err := p.b.DequantizeF32()
			if err != nil {
				return DecoderLoRAAdapter{}, fmt.Errorf("dequantize layer.%d.%s.lora_B: %w", k.layer, k.module, err)
			}
			mat = &DecoderLoRAMatrix{
				Rank:   rank,
				InDim:  inDim,
				OutDim: outDim,
				A:      aVals,
				B:      bVals,
			}
		}

		dst := &layers[k.layer]
		switch k.module {
		case "q_proj":
			dst.QProj = mat
		case "k_proj":
			dst.KProj = mat
		case "v_proj":
			dst.VProj = mat
		case "o_proj":
			dst.OProj = mat
		case "gate_proj":
			dst.GateProj = mat
		case "up_proj":
			dst.UpProj = mat
		case "down_proj":
			dst.DownProj = mat
		}
	}

	id := strings.TrimSpace(pkg.Spec.ID)
	if id == "" {
		id = strings.TrimSpace(pkg.Spec.Name)
	}
	return DecoderLoRAAdapter{
		ID:     id,
		Scale:  weight * (alpha / float32(rank)),
		Layers: layers,
	}, nil
}

// PEFTExportReport summarizes an ExportNeedleToPEFT output directory.
type PEFTExportReport struct {
	Status       string   `json:"status"`
	NeedleID     string   `json:"needle_id"`
	OutDir       string   `json:"out_dir"`
	DType        string   `json:"dtype"`
	TensorCount  int      `json:"tensor_count"`
	AdapterBytes int64    `json:"adapter_bytes"`
	Files        []string `json:"files"`
}

type hfPEFTAdapterConfig struct {
	PEFTType           string   `json:"peft_type"`
	TaskType           string   `json:"task_type"`
	R                  int      `json:"r"`
	LoraAlpha          float32  `json:"lora_alpha"`
	LoraDropout        float64  `json:"lora_dropout"`
	Bias               string   `json:"bias"`
	TargetModules      []string `json:"target_modules"`
	BaseModelNameOrPath string  `json:"base_model_name_or_path"`
	FanInFanOut        bool     `json:"fan_in_fan_out"`
	InferenceMode      bool     `json:"inference_mode"`
}

func peftSubmoduleGroup(module string) (string, error) {
	switch module {
	case "q_proj", "k_proj", "v_proj", "o_proj":
		return "self_attn", nil
	case "gate_proj", "up_proj", "down_proj":
		return "mlp", nil
	default:
		return "", fmt.Errorf("unsupported PEFT LoRA target module %q", module)
	}
}

func needleNameToPEFT(name string) (string, string, error) {
	parsed, err := parseNeedleTensorName(name)
	if err != nil {
		return "", "", err
	}
	group, err := peftSubmoduleGroup(parsed.module)
	if err != nil {
		return "", "", err
	}
	peftName := fmt.Sprintf("base_model.model.model.layers.%d.%s.%s.%s.weight",
		parsed.layer, group, parsed.module, parsed.side)
	return peftName, parsed.module, nil
}

func peftNameToNeedle(name string) (string, parsedNeedleTensorName, error) {
	trimmed := name
	for _, prefix := range []string{"base_model.model.model.layers.", "base_model.model.layers.", "model.layers.", "layers."} {
		if strings.HasPrefix(trimmed, prefix) {
			trimmed = strings.TrimPrefix(trimmed, prefix)
			break
		}
	}
	parts := strings.Split(trimmed, ".")
	// Expected: <L>.<group>.<mod>.lora_{A,B}.weight (5 parts) or <L>.<group>.<mod>.lora_{A,B} (4 parts)
	if len(parts) == 5 && parts[4] == "weight" {
		parts = parts[:4]
	}
	if len(parts) != 4 {
		return "", parsedNeedleTensorName{}, fmt.Errorf("unrecognized PEFT tensor name %q", name)
	}
	layerIdx, err := strconv.Atoi(parts[0])
	if err != nil || layerIdx < 0 {
		return "", parsedNeedleTensorName{}, fmt.Errorf("invalid layer index in PEFT tensor name %q", name)
	}
	if parts[1] != "self_attn" && parts[1] != "mlp" {
		return "", parsedNeedleTensorName{}, fmt.Errorf("unsupported PEFT submodule group %q in %q", parts[1], name)
	}
	mod := parts[2]
	if _, err := peftSubmoduleGroup(mod); err != nil {
		return "", parsedNeedleTensorName{}, fmt.Errorf("in %q: %w", name, err)
	}
	side := parts[3]
	if side != "lora_A" && side != "lora_B" {
		return "", parsedNeedleTensorName{}, fmt.Errorf("invalid LoRA side %q in %q", side, name)
	}
	needleName := fmt.Sprintf("layer.%d.%s.%s", layerIdx, mod, side)
	return needleName, parsedNeedleTensorName{layer: layerIdx, module: mod, side: side}, nil
}

// ExportNeedleToPEFT exports a NeedlePackage to a Hugging Face PEFT adapter directory
// containing adapter_model.safetensors, adapter_config.json, needle_spec.json, LICENSE, and README.md.
func ExportNeedleToPEFT(pkg *NeedlePackage, outDir string, dtype string) (PEFTExportReport, error) {
	if pkg == nil {
		return PEFTExportReport{}, fmt.Errorf("nil needle package")
	}
	if strings.TrimSpace(outDir) == "" {
		return PEFTExportReport{}, fmt.Errorf("output directory is required")
	}
	dtypeLower, stDType, _, err := normalizeExportDType(dtype)
	if err != nil {
		return PEFTExportReport{}, err
	}

	order := pkg.Order
	if len(order) == 0 && len(pkg.Tensors) > 0 {
		order = make([]string, 0, len(pkg.Tensors))
		for k := range pkg.Tensors {
			order = append(order, k)
		}
		sort.Strings(order)
	}
	if len(order) == 0 {
		return PEFTExportReport{}, fmt.Errorf("needle package has no tensors")
	}

	exportTensors := make([]hfExportTensor, 0, len(order))
	moduleSet := make(map[string]struct{})
	for _, name := range order {
		nt, ok := pkg.Tensors[name]
		if !ok {
			return PEFTExportReport{}, fmt.Errorf("missing tensor %q", name)
		}
		peftName, mod, err := needleNameToPEFT(name)
		if err != nil {
			return PEFTExportReport{}, err
		}
		vals, err := nt.DequantizeF32()
		if err != nil {
			return PEFTExportReport{}, fmt.Errorf("dequantize %q: %w", name, err)
		}
		exportTensors = append(exportTensors, hfExportTensor{
			name:  peftName,
			shape: []int{nt.Rows, nt.Cols},
			data:  vals,
		})
		moduleSet[mod] = struct{}{}
	}

	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return PEFTExportReport{}, fmt.Errorf("create PEFT output dir: %w", err)
	}

	safetensorsPath := filepath.Join(outDir, "adapter_model.safetensors")
	adapterBytes, err := writeHFSafeTensorsFile(safetensorsPath, stDType, exportTensors)
	if err != nil {
		return PEFTExportReport{}, fmt.Errorf("write adapter_model.safetensors: %w", err)
	}

	targets := append([]string(nil), pkg.Spec.Targets...)
	if len(targets) == 0 {
		for m := range moduleSet {
			targets = append(targets, m)
		}
		sort.Strings(targets)
	}

	adapterCfg := hfPEFTAdapterConfig{
		PEFTType:            "LORA",
		TaskType:            "CAUSAL_LM",
		R:                   pkg.Spec.Rank,
		LoraAlpha:           pkg.Spec.Alpha,
		LoraDropout:         0.0,
		Bias:                "none",
		TargetModules:       targets,
		BaseModelNameOrPath: pkg.Spec.BaseModel,
		FanInFanOut:         false,
		InferenceMode:       true,
	}
	cfgBytes, err := json.MarshalIndent(adapterCfg, "", "  ")
	if err != nil {
		return PEFTExportReport{}, fmt.Errorf("marshal adapter_config.json: %w", err)
	}
	if err := os.WriteFile(filepath.Join(outDir, "adapter_config.json"), append(cfgBytes, '\n'), 0o644); err != nil {
		return PEFTExportReport{}, fmt.Errorf("write adapter_config.json: %w", err)
	}

	specBytes, err := json.MarshalIndent(pkg.Spec, "", "  ")
	if err != nil {
		return PEFTExportReport{}, fmt.Errorf("marshal needle_spec.json: %w", err)
	}
	if err := os.WriteFile(filepath.Join(outDir, "needle_spec.json"), append(specBytes, '\n'), 0o644); err != nil {
		return PEFTExportReport{}, fmt.Errorf("write needle_spec.json: %w", err)
	}

	if err := os.WriteFile(filepath.Join(outDir, "LICENSE"), []byte(buildHFLicenseText("apache-2.0")), 0o644); err != nil {
		return PEFTExportReport{}, fmt.Errorf("write LICENSE: %w", err)
	}

	readme := buildNeedlePEFTReadme(pkg.Spec, dtypeLower, len(exportTensors))
	if err := os.WriteFile(filepath.Join(outDir, "README.md"), []byte(readme), 0o644); err != nil {
		return PEFTExportReport{}, fmt.Errorf("write README.md: %w", err)
	}

	files := []string{
		"adapter_model.safetensors",
		"adapter_config.json",
		"needle_spec.json",
		"LICENSE",
		"README.md",
	}
	return PEFTExportReport{
		Status:       "ok",
		NeedleID:     pkg.Spec.ID,
		OutDir:       outDir,
		DType:        dtypeLower,
		TensorCount:  len(exportTensors),
		AdapterBytes: adapterBytes,
		Files:        files,
	}, nil
}

func buildNeedlePEFTReadme(spec NeedleSpec, dtype string, tensorCount int) string {
	var b strings.Builder
	b.WriteString("---\n")
	b.WriteString("library_name: peft\n")
	b.WriteString("license: apache-2.0\n")
	if strings.TrimSpace(spec.BaseModel) != "" {
		fmt.Fprintf(&b, "base_model: %s\n", spec.BaseModel)
	}
	b.WriteString("tags:\n- eos\n- needle\n- lora\n")
	for _, tag := range spec.Tags {
		if t := strings.TrimSpace(tag); t != "" {
			fmt.Fprintf(&b, "- %s\n", t)
		}
	}
	b.WriteString("---\n\n")
	title := spec.Name
	if strings.TrimSpace(title) == "" {
		title = spec.ID
	}
	if strings.TrimSpace(title) == "" {
		title = "Eos LoRA Needle"
	}
	fmt.Fprintf(&b, "# %s\n\n", title)
	if strings.TrimSpace(spec.Description) != "" {
		fmt.Fprintf(&b, "%s\n\n", spec.Description)
	}
	fmt.Fprintf(&b, "- **Needle ID**: `%s`\n", spec.ID)
	fmt.Fprintf(&b, "- **Base Model**: `%s`\n", spec.BaseModel)
	fmt.Fprintf(&b, "- **LoRA Rank / Alpha**: `r=%d`, `alpha=%g`\n", spec.Rank, spec.Alpha)
	fmt.Fprintf(&b, "- **Export DType**: `%s`\n", dtype)
	fmt.Fprintf(&b, "- **Tensors**: `%d`\n", tensorCount)
	return b.String()
}

// ImportNeedleFromPEFT loads a Hugging Face PEFT LoRA directory (adapter_config.json,
// optional needle_spec.json, and adapter_model.safetensors) and returns a quantized NeedlePackage.
func ImportNeedleFromPEFT(peftDir string, format WeightQuantFormat) (*NeedlePackage, error) {
	if strings.TrimSpace(peftDir) == "" {
		return nil, fmt.Errorf("PEFT directory is required")
	}

	cfgBytes, err := os.ReadFile(filepath.Join(peftDir, "adapter_config.json"))
	if err != nil {
		return nil, fmt.Errorf("read adapter_config.json: %w", err)
	}
	var adapterCfg hfPEFTAdapterConfig
	if err := json.Unmarshal(cfgBytes, &adapterCfg); err != nil {
		return nil, fmt.Errorf("parse adapter_config.json: %w", err)
	}
	if adapterCfg.PEFTType != "" && !strings.EqualFold(adapterCfg.PEFTType, "LORA") {
		return nil, fmt.Errorf("unsupported PEFT type %q (want LORA)", adapterCfg.PEFTType)
	}

	var spec NeedleSpec
	if specBytes, err := os.ReadFile(filepath.Join(peftDir, "needle_spec.json")); err == nil {
		if err := json.Unmarshal(specBytes, &spec); err != nil {
			return nil, fmt.Errorf("parse needle_spec.json: %w", err)
		}
	} else if !os.IsNotExist(err) {
		return nil, fmt.Errorf("read needle_spec.json: %w", err)
	}

	if spec.ID == "" {
		spec.ID = filepath.Base(filepath.Clean(peftDir))
	}
	if spec.Name == "" {
		spec.Name = spec.ID
	}
	if spec.Rank <= 0 {
		spec.Rank = adapterCfg.R
	}
	if spec.Alpha == 0 {
		spec.Alpha = adapterCfg.LoraAlpha
	}
	if spec.BaseModel == "" {
		spec.BaseModel = adapterCfg.BaseModelNameOrPath
	}
	if len(spec.Targets) == 0 && len(adapterCfg.TargetModules) > 0 {
		spec.Targets = append([]string(nil), adapterCfg.TargetModules...)
	}
	if spec.Rank <= 0 {
		return nil, fmt.Errorf("PEFT adapter rank must be > 0, got %d", spec.Rank)
	}

	collection, err := readLMSafeTensorsCollectionFromDir(peftDir)
	if err != nil {
		return nil, fmt.Errorf("read PEFT safetensors collection: %w", err)
	}
	if len(collection.Tensors) == 0 {
		return nil, fmt.Errorf("no tensors found in PEFT directory %q", peftDir)
	}

	tensorNames := make([]string, 0, len(collection.Tensors))
	for name := range collection.Tensors {
		tensorNames = append(tensorNames, name)
	}
	sort.Strings(tensorNames)

	loaded, err := LoadSafeTensorFloat32Data(collection, filepath.Dir(collection.Path), tensorNames)
	if err != nil {
		return nil, fmt.Errorf("load PEFT safetensors data: %w", err)
	}

	weights := make(map[string][]float32, len(loaded))
	for _, peftName := range tensorNames {
		td, ok := loaded[peftName]
		if !ok {
			return nil, fmt.Errorf("missing loaded tensor %q", peftName)
		}
		if len(td.Shape) != 2 {
			return nil, fmt.Errorf("PEFT tensor %q shape %v must be 2D", peftName, td.Shape)
		}
		needleName, parsed, err := peftNameToNeedle(peftName)
		if err != nil {
			return nil, err
		}
		if parsed.side == "lora_A" && int(td.Shape[0]) != spec.Rank {
			return nil, fmt.Errorf("PEFT tensor %q lora_A rows=%d != rank=%d", peftName, td.Shape[0], spec.Rank)
		}
		if parsed.side == "lora_B" && int(td.Shape[1]) != spec.Rank {
			return nil, fmt.Errorf("PEFT tensor %q lora_B cols=%d != rank=%d", peftName, td.Shape[1], spec.Rank)
		}
		weights[needleName] = td.Values
	}

	return QuantizeNeedleFromF32(spec, weights, format, defaultLinearWeightGroupSize)
}
