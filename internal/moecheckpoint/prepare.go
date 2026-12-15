package moecheckpoint

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"unsafe"

	eos "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
)

const nvfp4Denom = 448

type PrepareOptions struct {
	Progress      func(string)
	DenseOnly     bool
	StreamRanges  bool
	ExpertFormats []backend.ExpertPacking
	ExpertPacking backend.ExpertPacking
	Packing       backend.ExpertPacking
}

type PreparePlan struct {
	DownloadBytes      int64 `json:"download_bytes"`
	RetainedBytes      int64 `json:"retained_bytes"`
	PeakStagingBytes   int64 `json:"peak_staging_bytes"`
	EstimatedVRAMBytes int64 `json:"estimated_vram_bytes"`
	RemainingRanges    int   `json:"remaining_ranges"`
}

type expertBank struct {
	path       string
	rows, cols int
	packing    backend.ExpertPacking
}

func (s *Source) bank(layer int, down bool) expertBank {
	return s.packedBank(layer, down, backend.ExpertQ4)
}

func (s *Source) packedBank(layer int, down bool, packing backend.ExpertPacking) expertBank {
	suffix := "q4g64"
	if packing == backend.ExpertTQ3 {
		suffix = "tq3g128-v1"
	}
	if down {
		return expertBank{filepath.Join(s.Dir, fmt.Sprintf("layer-%02d-down.%s", layer, suffix)), s.Config.HiddenSize, s.Config.ExpertWidth, packing}
	}
	return expertBank{filepath.Join(s.Dir, fmt.Sprintf("layer-%02d-gate-up.%s", layer, suffix)), 2 * s.Config.ExpertWidth, s.Config.HiddenSize, packing}
}

type expertMode int

const (
	modeFloat expertMode = iota
	modeMXFP8
	modeNVFP4
)

type mattressWork struct {
	codes    tensorSpan
	scale    tensorSpan
	amax     tensorSpan
	denom    tensorSpan
	hasScale bool
	hasAmax  bool
	hasDenom bool
	interleaved bool
	interleavedKnown bool
	mode     expertMode
	rows     int
	cols     int
	down     bool
}

func (m mattressWork) rawBytes() int64 {
	total := m.codes.size
	if m.hasScale {
		total += m.scale.size
	}
	if m.hasAmax {
		total += m.amax.size
	}
	return total
}

type layerWork struct {
	layer       int
	gateFormats []backend.ExpertPacking
	downFormats []backend.ExpertPacking
	gate        mattressWork
	down        mattressWork
}

type pending struct {
	densePending []tensorSpan
	allDense     []tensorSpan
	layers       []layerWork
	formats      []backend.ExpertPacking
	denseOnly    bool
}

func resolveExpertFormats(opts PrepareOptions) ([]backend.ExpertPacking, error) {
	var formats []backend.ExpertPacking
	switch {
	case len(opts.ExpertFormats) > 0:
		formats = opts.ExpertFormats
	case opts.Packing != "":
		formats = []backend.ExpertPacking{opts.Packing}
	case opts.ExpertPacking != "":
		formats = []backend.ExpertPacking{opts.ExpertPacking}
	default:
		formats = []backend.ExpertPacking{backend.ExpertQ4}
	}
	out := make([]backend.ExpertPacking, 0, len(formats))
	seen := map[backend.ExpertPacking]bool{}
	for _, format := range formats {
		parsed, err := backend.ParseExpertPacking(string(format))
		if err != nil {
			return nil, err
		}
		if !seen[parsed] {
			seen[parsed] = true
			out = append(out, parsed)
		}
	}
	return out, nil
}

// PlanPrepare estimates download, retention, staging, and VRAM.
func (s *Source) PlanPrepare(opts PrepareOptions) (PreparePlan, error) {
	work, err := s.pending(opts)
	if err != nil {
		return PreparePlan{}, err
	}
	plan := PreparePlan{}
	for _, span := range work.densePending {
		plan.RemainingRanges++
		plan.RetainedBytes += span.size
		if !s.local {
			plan.DownloadBytes += span.size
		}
		plan.PeakStagingBytes = max(plan.PeakStagingBytes, span.size)
	}
	for _, layer := range work.layers {
		if len(layer.gateFormats) > 0 {
			plan.RemainingRanges++
			if !s.local {
				plan.DownloadBytes += layer.gate.rawBytes()
			}
			plan.PeakStagingBytes = max(plan.PeakStagingBytes, layer.gate.rawBytes())
			for _, format := range layer.gateFormats {
				bank := s.packedBank(layer.layer, false, format)
				plan.RetainedBytes += int64(s.Config.NumExperts) * int64(format.MatrixBytes(bank.rows, bank.cols))
			}
		}
		if len(layer.downFormats) > 0 {
			plan.RemainingRanges++
			if !s.local {
				plan.DownloadBytes += layer.down.rawBytes()
			}
			plan.PeakStagingBytes = max(plan.PeakStagingBytes, layer.down.rawBytes())
			for _, format := range layer.downFormats {
				bank := s.packedBank(layer.layer, true, format)
				plan.RetainedBytes += int64(s.Config.NumExperts) * int64(format.MatrixBytes(bank.rows, bank.cols))
			}
		}
	}
	plan.EstimatedVRAMBytes = s.estimatedVRAM(work)
	return plan, nil
}

func (s *Source) estimatedVRAM(work *pending) int64 {
	cfg := s.Config
	var denseTotal int64
	for _, span := range work.allDense {
		denseTotal += span.size
	}
	if work.denseOnly {
		return denseTotal
	}
	if cfg.NumLayers <= 0 || cfg.NumExperts <= 0 || cfg.HiddenSize <= 0 || cfg.ExpertWidth <= 0 {
		return denseTotal
	}
	format := backend.ExpertQ4
	if len(work.formats) > 0 {
		format = work.formats[0]
	}
	if cfg.HiddenSize%format.GroupSize() != 0 || cfg.ExpertWidth%format.GroupSize() != 0 {
		return denseTotal
	}
	total := denseTotal
	gate := int64(format.MatrixBytes(2*cfg.ExpertWidth, cfg.HiddenSize))
	down := int64(format.MatrixBytes(cfg.HiddenSize, cfg.ExpertWidth))
	total += int64(cfg.NumLayers) * int64(cfg.NumExperts) * (gate + down)
	return total
}

func parseExpertTensorName(name, prefix string) (layer int, kind string, interleaved bool, ok bool) {
	if prefix != "" && !strings.HasSuffix(prefix, ".") {
		prefix += "."
	}
	if !strings.HasPrefix(name, prefix) {
		return 0, "", false, false
	}
	rest := strings.TrimPrefix(name, prefix)
	if !strings.HasPrefix(rest, "layers.") {
		return 0, "", false, false
	}
	rest = strings.TrimPrefix(rest, "layers.")
	dot := strings.Index(rest, ".")
	if dot <= 0 {
		return 0, "", false, false
	}
	n, err := strconv.Atoi(rest[:dot])
	if err != nil || n < 0 {
		return 0, "", false, false
	}
	rest = rest[dot+1:]
	if !strings.HasPrefix(rest, "mlp.experts.") {
		return 0, "", false, false
	}
	token := strings.TrimSuffix(strings.TrimPrefix(rest, "mlp.experts."), ".weight")
	switch token {
	case "w13_weight", "w13":
		return n, "gateUp", true, true
	case "gate_up_proj", "gate_up", "gateup_proj":
		return n, "gateUp", false, true
	case "w2_weight", "w2":
		return n, "down", false, true
	case "down_proj", "down":
		return n, "down", false, true
	default:
		return 0, "", false, false
	}
}

func parseExpertAny(name string) (layer int, kind string, interleaved bool, ok bool) {
	candidates := []string{"model.llm.", "model.language_model.", "language_model.model.", "model.", ""}
	for _, prefix := range candidates {
		if l, k, inter, found := parseExpertTensorName(name, prefix); found {
			return l, k, inter, true
		}
	}
	if idx := strings.Index(name, ".layers."); idx >= 0 {
		if l, k, inter, found := parseExpertTensorName(name, name[:idx+1]); found {
			return l, k, inter, true
		}
	}
	start := strings.Index(name, "layers.")
	if start < 0 {
		return 0, "", false, false
	}
	rest := name[start+len("layers."):]
	dot := strings.Index(rest, ".")
	if dot <= 0 {
		return 0, "", false, false
	}
	n, err := strconv.Atoi(rest[:dot])
	if err != nil || n < 0 {
		return 0, "", false, false
	}
	rest = rest[dot+1:]
	parts := strings.Split(rest, ".")
	expertsIdx := -1
	for i, part := range parts {
		if part == "experts" {
			expertsIdx = i
			break
		}
	}
	if expertsIdx < 0 || expertsIdx+1 >= len(parts) {
		return 0, "", false, false
	}
	token := strings.TrimSuffix(strings.Join(parts[expertsIdx+1:], "."), ".weight")
	switch token {
	case "w13_weight", "w13":
		return n, "gateUp", true, true
	case "gate_up_proj", "gate_up", "gateup_proj":
		return n, "gateUp", false, true
	case "w2_weight", "w2":
		return n, "down", false, true
	case "down_proj", "down":
		return n, "down", false, true
	default:
		return 0, "", false, false
	}
}

func denseTensorForPrepare(name, prefix string) bool {
	if skippedNonTextTensor(name) {
		return false
	}
	if strings.Contains(name, ".experts.") {
		return false
	}
	if _, _, _, ok := parseExpertAny(name); ok {
		return false
	}
	if name == "lm_head.weight" || name == "lm_head" || name == "model.norm.weight" || name == "norm.weight" {
		return true
	}
	if strings.HasSuffix(name, "lm_head.weight") {
		return true
	}
	if strings.HasSuffix(name, "model.norm.weight") {
		return true
	}
	if prefix == "" {
		return true
	}
	preparedPrefix := prefix
	if !strings.HasSuffix(preparedPrefix, ".") {
		preparedPrefix += "."
	}
	return strings.HasPrefix(name, preparedPrefix)
}

func skippedNonTextTensor(name string) bool {
	lower := strings.ToLower(name)
	for _, prefix := range []string{"model.visual.", "model.vision_tower.", "model.audio.", "visual.", "vision_tower.", "audio_tower.", "audio."} {
		if strings.HasPrefix(lower, prefix) {
			return true
		}
	}
	for _, seg := range []string{".visual.", ".vision_tower.", ".audio_tower.", ".audio."} {
		if strings.Contains(lower, seg) {
			return true
		}
	}
	return false
}

func expertTensorNameVariants(base, suffix string) []string {
	variants := []string{base + suffix, strings.TrimSuffix(base, ".weight") + suffix}
	if strings.HasSuffix(base, "_weight") {
		variants = append(variants, strings.TrimSuffix(base, "_weight")+suffix)
	} else {
		variants = append(variants, base+"_weight"+suffix)
	}
	return variants
}

func (s *Source) spanFromCandidates(candidates []string, set map[string]bool) (tensorSpan, bool, error) {
	for _, cand := range candidates {
		span, ok, err := s.spanFromSet(cand, set)
		if err != nil {
			return tensorSpan{}, false, err
		}
		if ok {
			return span, true, nil
		}
	}
	return tensorSpan{}, false, nil
}

func mattressIsInterleaved(m mattressWork) bool {
	if m.interleavedKnown {
		return m.interleaved
	}
	if m.interleaved {
		return true
	}
	if _, _, interleaved, ok := parseExpertAny(m.codes.name); ok {
		return interleaved
	}
	return !m.down
}

func parseExpertName(name string) (layer int, mattress string, ok bool) {
	layer, kind, _, ok := parseExpertAny(name)
	if !ok {
		return 0, "", false
	}
	if kind == "gateUp" {
		return layer, "w13_weight", true
	}
	return layer, "w2_weight", true
}

func expertModeFor(dtype string, hasScale, hasAmax bool) expertMode {
	if hasAmax {
		return modeNVFP4
	}
	normalized := strings.ToUpper(dtype)
	if hasScale && (normalized == "F8_E4M3" || normalized == "U8" || normalized == "UINT8" || normalized == "I8") {
		return modeMXFP8
	}
	switch normalized {
	case "BF16", "F32", "FP32", "F16", "FP16":
		return modeFloat
	}
	if hasScale {
		return modeMXFP8
	}
	if normalized == "F8_E4M3" || normalized == "U8" || normalized == "UINT8" {
		return modeMXFP8
	}
	return modeFloat
}

func (s *Source) inferConfig() error {
	names := s.tensorNames()
	if len(names) == 0 {
		return nil
	}
	nameSet := make(map[string]bool, len(names))
	for _, name := range names {
		nameSet[name] = true
	}
	maxLayer := -1
	var firstGate string
	for _, name := range names {
		layer, kind, _, ok := parseExpertAny(name)
		if !ok {
			continue
		}
		if layer > maxLayer {
			maxLayer = layer
		}
		if kind == "gateUp" && (firstGate == "" || layer == 0) {
			firstGate = name
		}
	}
	if s.Config.NumLayers == 0 && maxLayer >= 0 {
		s.Config.NumLayers = maxLayer + 1
	}
	if firstGate == "" {
		return nil
	}
	if s.Config.HiddenSize != 0 && s.Config.ExpertWidth != 0 && s.Config.NumExperts != 0 {
		return nil
	}
	span, err := s.span(firstGate)
	if err != nil || len(span.shape) != 3 {
		return nil
	}
	hasScale := false
	for _, cand := range expertTensorNameVariants(firstGate, "_scale") {
		if nameSet[cand] {
			hasScale = true
			break
		}
	}
	hasAmax := false
	for _, cand := range expertTensorNameVariants(firstGate, "_amax") {
		if nameSet[cand] {
			hasAmax = true
			break
		}
	}
	mode := expertModeFor(span.dtype, hasScale, hasAmax)
	logicalCols := int(span.shape[2])
	if mode == modeNVFP4 {
		logicalCols *= 2
	}
	if s.Config.NumExperts == 0 {
		s.Config.NumExperts = int(span.shape[0])
	}
	if s.Config.ExpertWidth == 0 {
		s.Config.ExpertWidth = int(span.shape[1]) / 2
	}
	if s.Config.HiddenSize == 0 {
		s.Config.HiddenSize = logicalCols
	}
	return nil
}

func (s *Source) spanFromSet(name string, set map[string]bool) (tensorSpan, bool, error) {
	if !set[name] {
		return tensorSpan{}, false, nil
	}
	span, err := s.span(name)
	if err != nil {
		return tensorSpan{}, false, err
	}
	return span, true, nil
}

func (s *Source) mattress(layer int, down bool, nameSet map[string]bool) (mattressWork, error) {
	prefix := s.TensorPrefix()
	if prefix != "" && !strings.HasSuffix(prefix, ".") {
		prefix += "."
	}
	tokens := []string{"w13_weight", "gate_up_proj", "w13_weight.weight", "gate_up_proj.weight", "w13"}
	if down {
		tokens = []string{"w2_weight", "down_proj", "w2_weight.weight", "down_proj.weight", "w2"}
	}
	base := ""
	for _, tok := range tokens {
		cand := fmt.Sprintf("%slayers.%d.mlp.experts.%s", prefix, layer, tok)
		if nameSet[cand] {
			base = cand
			break
		}
	}
	if base == "" {
		names := make([]string, 0, len(nameSet))
		for n := range nameSet {
			names = append(names, n)
		}
		slices.Sort(names)
		for _, cand := range names {
			l, k, _, ok := parseExpertAny(cand)
			if !ok || l != layer {
				continue
			}
			if down && k == "down" {
				base = cand
				break
			}
			if !down && k == "gateUp" {
				base = cand
				break
			}
		}
	}
	if base == "" {
		kindFallback := "w13_weight"
		if down {
			kindFallback = "w2_weight"
		}
		base = fmt.Sprintf("%slayers.%d.mlp.experts.%s", prefix, layer, kindFallback)
	}
	interleaved := false
	interleavedKnown := false
	if _, k, inter, ok := parseExpertAny(base); ok && ((down && k == "down") || (!down && k == "gateUp")) {
		interleaved = inter
		interleavedKnown = true
	} else if !down && strings.Contains(base, "w13") {
		interleaved = true
		interleavedKnown = true
	}
	codes, err := s.span(base)
	if err != nil {
		return mattressWork{}, err
	}
	if len(codes.shape) != 3 {
		return mattressWork{}, fmt.Errorf("expert tensor %s has shape %v, want 3D", base, codes.shape)
	}
	scale, hasScale, err := s.spanFromCandidates(expertTensorNameVariants(base, "_scale"), nameSet)
	if err != nil {
		return mattressWork{}, err
	}
	amax, hasAmax, err := s.spanFromCandidates(expertTensorNameVariants(base, "_amax"), nameSet)
	if err != nil {
		return mattressWork{}, err
	}
	denom, hasDenom, err := s.spanFromCandidates(expertTensorNameVariants(base, "_outer_scale_denominator"), nameSet)
	if err != nil {
		return mattressWork{}, err
	}
	mode := expertModeFor(codes.dtype, hasScale, hasAmax)
	rows := int(codes.shape[1])
	cols := int(codes.shape[2])
	if mode == modeNVFP4 {
		cols *= 2
	}
	experts := int(codes.shape[0])
	cfg := s.Config
	if cfg.NumExperts > 0 && experts != cfg.NumExperts {
		return mattressWork{}, fmt.Errorf("expert tensor %s has %d experts, want %d", base, experts, cfg.NumExperts)
	}
	if cfg.HiddenSize > 0 && cfg.ExpertWidth > 0 {
		var wantRows, wantCols int
		if down {
			wantRows, wantCols = cfg.HiddenSize, cfg.ExpertWidth
		} else {
			wantRows, wantCols = 2*cfg.ExpertWidth, cfg.HiddenSize
		}
		if rows != wantRows || cols != wantCols {
			return mattressWork{}, fmt.Errorf("expert tensor %s has logical shape [%d %d], want [%d %d]", base, rows, cols, wantRows, wantCols)
		}
	}
	if hasScale && mode != modeFloat {
		var wantPerExpert int
		if mode == modeNVFP4 {
			if rows*cols%16 != 0 {
				return mattressWork{}, fmt.Errorf("NVFP4 tensor %s shape [%d] is not 16-aligned", base, codes.shape)
			}
			wantPerExpert = rows * cols / 16
		} else {
			if rows*cols%32 != 0 {
				return mattressWork{}, fmt.Errorf("MXFP8 tensor %s shape [%d] is not 32-aligned", base, codes.shape)
			}
			wantPerExpert = rows * cols / 32
		}
		if scale.size != int64(experts*wantPerExpert) {
			return mattressWork{}, fmt.Errorf("expert scale %s has %d bytes, want %d", scale.name, scale.size, experts*wantPerExpert)
		}
	}
	return mattressWork{codes: codes, scale: scale, amax: amax, denom: denom, hasScale: hasScale, hasAmax: hasAmax, hasDenom: hasDenom, mode: mode, rows: rows, cols: cols, down: down, interleaved: interleaved, interleavedKnown: interleavedKnown}, nil
}

func (s *Source) pending(opts PrepareOptions) (*pending, error) {
	formats, err := resolveExpertFormats(opts)
	if err != nil {
		return nil, err
	}
	if err := s.inferConfig(); err != nil {
		return nil, err
	}
	names := s.tensorNames()
	nameSet := make(map[string]bool, len(names))
	for _, name := range names {
		nameSet[name] = true
	}
	work := &pending{formats: formats, denseOnly: opts.DenseOnly}
	prefix := s.TensorPrefix()
	for _, name := range names {
		if !denseTensorForPrepare(name, prefix) {
			continue
		}
		span, err := s.span(name)
		if err != nil {
			return nil, err
		}
		work.allDense = append(work.allDense, span)
		if !sameSize(s.tensorPath(name), span.size) {
			work.densePending = append(work.densePending, span)
		}
	}
	if opts.DenseOnly {
		return work, nil
	}
	cfg := s.Config
	if cfg.NumLayers <= 0 || cfg.NumExperts <= 0 || cfg.HiddenSize <= 0 || cfg.ExpertWidth <= 0 {
		return nil, fmt.Errorf("incomplete routed MoE config: layers=%d experts=%d hidden=%d expert_width=%d", cfg.NumLayers, cfg.NumExperts, cfg.HiddenSize, cfg.ExpertWidth)
	}
	for _, format := range formats {
		if cfg.HiddenSize%format.GroupSize() != 0 || cfg.ExpertWidth%format.GroupSize() != 0 {
			return nil, fmt.Errorf("expert dimensions hidden=%d width=%d incompatible with %s packing", cfg.HiddenSize, cfg.ExpertWidth, format)
		}
	}
	for layer := range cfg.NumLayers {
		var gateFormats, downFormats []backend.ExpertPacking
		for _, format := range formats {
			gate := s.packedBank(layer, false, format)
			if !sameSize(gate.path, int64(cfg.NumExperts)*int64(format.MatrixBytes(gate.rows, gate.cols))) {
				gateFormats = append(gateFormats, format)
			}
			downBank := s.packedBank(layer, true, format)
			if !sameSize(downBank.path, int64(cfg.NumExperts)*int64(format.MatrixBytes(downBank.rows, downBank.cols))) {
				downFormats = append(downFormats, format)
			}
		}
		if len(gateFormats) == 0 && len(downFormats) == 0 {
			continue
		}
		lw := layerWork{layer: layer, gateFormats: gateFormats, downFormats: downFormats}
		if len(gateFormats) > 0 {
			m, err := s.mattress(layer, false, nameSet)
			if err != nil {
				return nil, err
			}
			lw.gate = m
		}
		if len(downFormats) > 0 {
			m, err := s.mattress(layer, true, nameSet)
			if err != nil {
				return nil, err
			}
			lw.down = m
		}
		work.layers = append(work.layers, lw)
	}
	return work, nil
}

// Writes dense tensors and packed banks.
func (s *Source) Prepare(opts PrepareOptions) error {
	work, err := s.pending(opts)
	if err != nil {
		return err
	}
	for _, span := range work.densePending {
		if opts.Progress != nil {
			opts.Progress(fmt.Sprintf("preparing %s from %s (%.2f GB)", span.name, span.shard, float64(span.size)/1e9))
		}
		if err := s.ctxCheck(); err != nil {
			return err
		}
		if s.local {
			if err := s.copyLocalTensor(span); err != nil {
				return err
			}
		} else if err := s.fetch(span.shard, s.tensorPath(span.name), span.offset, span.size, span.size); err != nil {
			return err
		}
	}
	for _, layer := range work.layers {
		if opts.Progress != nil {
			opts.Progress(fmt.Sprintf("packing layer %d experts", layer.layer))
		}
		if len(layer.gateFormats) > 0 {
			if err := s.packMattress(layer.gate, layer.gateFormats); err != nil {
				return fmt.Errorf("pack layer %d gate-up: %w", layer.layer, err)
			}
		}
		if len(layer.downFormats) > 0 {
			if err := s.packMattress(layer.down, layer.downFormats); err != nil {
				return fmt.Errorf("pack layer %d down: %w", layer.layer, err)
			}
		}
	}
	if len(work.allDense) > 0 {
		if err := s.BuildDenseQ4Cache(work.allDense); err != nil {
			return fmt.Errorf("build dense Q4 cache: %w", err)
		}
	}
	return nil
}

func (s *Source) ctxCheck() error {
	if s.ctx != nil {
		return s.ctx.Err()
	}
	return nil
}

func (s *Source) copyLocalTensor(span tensorSpan) error {
	path := filepath.Join(s.localDirOrDir(), span.shard)
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	return writeAtomic(s.tensorPath(span.name), func(out *os.File) error {
		_, err := io.CopyN(out, io.NewSectionReader(f, span.offset, span.size), span.size)
		return err
	})
}

func readSliceAt(reader io.ReaderAt, base, offset, size int64) ([]byte, error) {
	if size < 0 {
		return nil, fmt.Errorf("negative slice size %d", size)
	}
	buf := make([]byte, size)
	if size == 0 {
		return buf, nil
	}
	if _, err := reader.ReadAt(buf, base+offset); err != nil {
		return nil, err
	}
	return buf, nil
}

func (s *Source) openTensor(span tensorSpan) (io.ReaderAt, int64, func(), error) {
	if s.local {
		f, err := os.Open(filepath.Join(s.localDirOrDir(), span.shard))
		if err != nil {
			return nil, 0, nil, err
		}
		return f, span.offset, func() { _ = f.Close() }, nil
	}
	tmp := s.tmpTensorPath(span.name)
	if err := s.fetch(span.shard, tmp, span.offset, span.size, span.size); err != nil {
		return nil, 0, nil, err
	}
	f, err := os.Open(tmp)
	if err != nil {
		_ = os.Remove(tmp)
		return nil, 0, nil, err
	}
	return f, 0, func() {
		_ = f.Close()
		_ = os.Remove(tmp)
	}, nil
}

func decodeHalf(bits uint16) float32 {
	exp := int((bits >> 10) & 0x1F)
	frac := float64(bits & 0x3FF)
	var mag float64
	switch {
	case exp == 0:
		mag = math.Ldexp(frac/1024, -14)
	case exp == 31:
		if frac != 0 {
			return float32(math.NaN())
		}
		mag = math.Inf(1)
	default:
		mag = math.Ldexp(1+frac/1024, exp-15)
	}
	if bits>>15 != 0 {
		return float32(-mag)
	}
	return float32(mag)
}

func decodeFloat32Values(dtype string, raw []byte) ([]float32, error) {
	normalized := strings.ToUpper(dtype)
	switch normalized {
	case "F32", "FP32":
		if len(raw)%4 != 0 {
			return nil, fmt.Errorf("F32 tensor has %d bytes", len(raw))
		}
		out := make([]float32, len(raw)/4)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
		}
		return out, nil
	case "BF16":
		if len(raw)%2 != 0 {
			return nil, fmt.Errorf("BF16 tensor has %d bytes", len(raw))
		}
		out := make([]float32, len(raw)/2)
		for i := range out {
			bits := uint32(binary.LittleEndian.Uint16(raw[i*2:])) << 16
			out[i] = math.Float32frombits(bits)
		}
		return out, nil
	case "F16", "FP16":
		if len(raw)%2 != 0 {
			return nil, fmt.Errorf("F16 tensor has %d bytes", len(raw))
		}
		out := make([]float32, len(raw)/2)
		for i := range out {
			out[i] = decodeHalf(binary.LittleEndian.Uint16(raw[i*2:]))
		}
		return out, nil
	case "F8_E4M3", "E4M3":
		out := make([]float32, len(raw))
		for i, b := range raw {
			out[i] = DecodeF8E4M3FN(b)
		}
		return out, nil
	case "U8", "UINT8":
		out := make([]float32, len(raw))
		for i, b := range raw {
			out[i] = float32(b)
		}
		return out, nil
	case "I8", "INT8":
		out := make([]float32, len(raw))
		for i, b := range raw {
			out[i] = float32(int8(b))
		}
		return out, nil
	default:
		return nil, fmt.Errorf("unsupported float tensor dtype %q", dtype)
	}
}

func amaxForExpert(values []float32, expert int) (float32, error) {
	if len(values) == 1 {
		return values[0], nil
	}
	if expert >= 0 && expert < len(values) {
		return values[expert], nil
	}
	return 0, fmt.Errorf("amax tensor has %d values, no value for expert %d", len(values), expert)
}

func dequantizeForMode(m mattressWork, codes, scales []byte, amaxValues []float32, denom float32, expert int) ([]float32, error) {
	switch m.mode {
	case modeNVFP4:
		amax, err := amaxForExpert(amaxValues, expert)
		if err != nil {
			return nil, err
		}
		return DequantizeNVFP4Matrix(codes, scales, amax, denom, m.rows, m.cols)
	case modeMXFP8:
		if !m.hasScale {
			scales = make([]byte, m.rows*m.cols/32)
			for i := range scales {
				scales[i] = 127
			}
		}
		return DequantizeMXFP8Matrix(codes, scales, m.rows, m.cols)
	default:
		return decodeFloat32Values(m.codes.dtype, codes)
	}
}

func packFloatValues(values []float32, rows, cols int, packing backend.ExpertPacking, name string) ([]byte, error) {
	if len(values) != rows*cols {
		return nil, fmt.Errorf("values for %s have %d elements, want %d", name, len(values), rows*cols)
	}
	var raw []byte
	if len(values) > 0 && hostLittleEndian() {
		// PackRoutedExpertWeights consumes Bytes synchronously; values outlives the call.
		raw = unsafe.Slice((*byte)(unsafe.Pointer(&values[0])), len(values)*4)
	} else {
		raw = make([]byte, len(values)*4)
		for i, v := range values {
			binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
		}
	}
	data := eos.SafeTensorData{Name: name, DType: "F32", Shape: []int64{int64(rows), int64(cols)}, ByteLength: int64(len(raw)), Bytes: raw}
	return eos.PackRoutedExpertWeights(data, rows, cols, packing)
}

func hostLittleEndian() bool {
	var v uint16 = 1
	return *(*byte)(unsafe.Pointer(&v)) == 1
}

func (s *Source) packMattress(m mattressWork, formats []backend.ExpertPacking) error {
	codesReader, codesBase, cleanupCodes, err := s.openTensor(m.codes)
	if err != nil {
		return err
	}
	defer cleanupCodes()
	var scaleReader io.ReaderAt
	var scaleBase int64
	if m.hasScale {
		r, base, cleanup, err := s.openTensor(m.scale)
		if err != nil {
			return err
		}
		defer cleanup()
		scaleReader, scaleBase = r, base
	}
	var amaxValues []float32
	if m.hasAmax {
		r, base, cleanup, err := s.openTensor(m.amax)
		if err != nil {
			return err
		}
		defer cleanup()
		raw, err := readSliceAt(r, base, 0, m.amax.size)
		if err != nil {
			return err
		}
		amaxValues, err = decodeFloat32Values(m.amax.dtype, raw)
		if err != nil {
			return err
		}
		if len(amaxValues) == 0 {
			return fmt.Errorf("empty amax tensor %s", m.amax.name)
		}
	}
	denomValue := float32(nvfp4Denom)
	if m.hasDenom {
		r, base, cleanup, err := s.openTensor(m.denom)
		if err != nil {
			return err
		}
		defer cleanup()
		raw, err := readSliceAt(r, base, 0, m.denom.size)
		if err != nil {
			return err
		}
		vals, err := decodeFloat32Values(m.denom.dtype, raw)
		if err != nil {
			return err
		}
		if !(len(vals) == 1 && vals[0] > 0 && !math.IsNaN(float64(vals[0])) && !math.IsInf(float64(vals[0]), 0)) {
			return fmt.Errorf("invalid outer scale denominator tensor %s", m.denom.name)
		}
		denomValue = vals[0]
	}
	experts := s.Config.NumExperts
	if experts <= 0 {
		return fmt.Errorf("invalid expert count %d", experts)
	}
	if m.codes.size%int64(experts) != 0 {
		return fmt.Errorf("expert tensor %s size %d not divisible by %d experts", m.codes.name, m.codes.size, experts)
	}
	codesPer := m.codes.size / int64(experts)
	var scalePer int64
	if m.hasScale {
		if m.scale.size%int64(experts) != 0 {
			return fmt.Errorf("expert scale %s size %d not divisible by %d experts", m.scale.name, m.scale.size, experts)
		}
		scalePer = m.scale.size / int64(experts)
	}
	for _, format := range formats {
		bank := s.packedBank(expertLayerOf(m), m.down, format)
		bankPath := bank.path
		err := writeAtomic(bankPath, func(out *os.File) error {
			batch := min(runtime.GOMAXPROCS(0), 16)
			for start := 0; start < experts; start += batch {
				if err := s.ctxCheck(); err != nil {
					return err
				}
				end := min(start+batch, experts)
				results := make([][]byte, end-start)
				errs := make([]error, end-start)
				var wg sync.WaitGroup
				for offset := range end - start {
					expert := start + offset
					wg.Add(1)
					go func(offset, expert int) {
						defer wg.Done()
						if err := s.ctxCheck(); err != nil {
							errs[offset] = err
							return
						}
						codesRaw, err := readSliceAt(codesReader, codesBase, int64(expert)*codesPer, codesPer)
						if err != nil {
							errs[offset] = err
							return
						}
						var scalesRaw []byte
						if m.hasScale {
							scalesRaw, err = readSliceAt(scaleReader, scaleBase, int64(expert)*scalePer, scalePer)
							if err != nil {
								errs[offset] = err
								return
							}
						}
						values, err := dequantizeForMode(m, codesRaw, scalesRaw, amaxValues, denomValue, expert)
						if err != nil {
							errs[offset] = err
							return
						}
						if !m.down {
							if mattressIsInterleaved(m) {
							values, err = DeinterleaveGateUpRows(values, m.rows, m.cols)
						}
							if err != nil {
								errs[offset] = err
								return
							}
						}
						packed, err := packFloatValues(values, m.rows, m.cols, format, m.codes.name)
						if err != nil {
							errs[offset] = err
							return
						}
						results[offset] = packed
					}(offset, expert)
				}
				wg.Wait()
				for i := range results {
					if errs[i] != nil {
						return errs[i]
					}
					if _, err := out.Write(results[i]); err != nil {
						return err
					}
				}
			}
			return nil
		})
		if err != nil {
			return err
		}
	}
	return nil
}

func expertLayerOf(m mattressWork) int {
	layer, _, _, _ := parseExpertAny(m.codes.name)
	return layer
}

func (s *Source) expertLayout(packing backend.ExpertPacking) (gateBytes, downBytes int, total int64, err error) {
	cfg := s.Config
	if cfg.NumLayers <= 0 || cfg.NumExperts <= 0 || cfg.HiddenSize <= 0 || cfg.ExpertWidth <= 0 ||
		cfg.HiddenSize%packing.GroupSize() != 0 || cfg.ExpertWidth%packing.GroupSize() != 0 {
		return 0, 0, 0, fmt.Errorf("invalid packed routed MoE expert dimensions")
	}
	gateBytes = packing.MatrixBytes(2*cfg.ExpertWidth, cfg.HiddenSize)
	downBytes = packing.MatrixBytes(cfg.HiddenSize, cfg.ExpertWidth)
	for layer := range cfg.NumLayers {
		if !sameSize(s.packedBank(layer, false, packing).path, int64(cfg.NumExperts)*int64(gateBytes)) ||
			!sameSize(s.packedBank(layer, true, packing).path, int64(cfg.NumExperts)*int64(downBytes)) {
			return 0, 0, 0, fmt.Errorf("incomplete %s expert bank at layer %d, run prepare first", packing, layer)
		}
	}
	total = int64(cfg.NumLayers) * int64(cfg.NumExperts) * int64(gateBytes+downBytes)
	return gateBytes, downBytes, total, nil
}

// ExpertBanks returns a bank reader.
func (s *Source) ExpertBanks(packing backend.ExpertPacking) (backend.ExpertBankReader, int64, error) {
	if _, err := backend.ParseExpertPacking(string(packing)); err != nil {
		return nil, 0, err
	}
	_, _, total, err := s.expertLayout(packing)
	if err != nil {
		return nil, 0, err
	}
	return func(layer int, down bool) ([]byte, error) {
		if layer < 0 || layer >= s.Config.NumLayers {
			return nil, fmt.Errorf("invalid expert bank layer %d", layer)
		}
		return os.ReadFile(s.packedBank(layer, down, packing).path)
	}, total, nil
}

// ExpertPages returns a packed expert page reader.
func (s *Source) ExpertPages(packing backend.ExpertPacking, inMemory bool) (eos.PackedExpertReader, int64, error) {
	if _, err := backend.ParseExpertPacking(string(packing)); err != nil {
		return nil, 0, err
	}
	if inMemory {
		return s.loadExpertPages(packing)
	}
	return s.openExpertPages(packing)
}

// LoadPackedExperts loads Q4 banks into memory.
func (s *Source) LoadPackedExperts() (eos.PackedExpertReader, int64, error) {
	return s.loadExpertPages(backend.ExpertQ4)
}

// OpenPackedExpertsOnDisk reads pages from disk.
func (s *Source) OpenPackedExpertsOnDisk() (eos.PackedExpertReader, int64, error) {
	return s.openExpertPages(backend.ExpertQ4)
}

func (s *Source) loadExpertPages(packing backend.ExpertPacking) (eos.PackedExpertReader, int64, error) {
	type pages struct{ gateUp, down []byte }
	gateBytes, downBytes, total, err := s.expertLayout(packing)
	if err != nil {
		return nil, 0, err
	}
	host := make([]pages, s.Config.NumLayers)
	for layer := range host {
		var err error
		host[layer].gateUp, err = os.ReadFile(s.packedBank(layer, false, packing).path)
		if err != nil {
			return nil, 0, err
		}
		host[layer].down, err = os.ReadFile(s.packedBank(layer, true, packing).path)
		if err != nil {
			return nil, 0, err
		}
		if len(host[layer].gateUp) != s.Config.NumExperts*gateBytes || len(host[layer].down) != s.Config.NumExperts*downBytes {
			return nil, 0, fmt.Errorf("packed expert bank changed while reading layer %d", layer)
		}
	}
	read := func(layer, id int) (backend.Q4ExpertPage, error) {
		if layer < 0 || layer >= len(host) || id < 0 || id >= s.Config.NumExperts {
			return backend.Q4ExpertPage{}, fmt.Errorf("invalid routed MoE expert %d in layer %d", id, layer)
		}
		return backend.Q4ExpertPage{
			GateUp: host[layer].gateUp[id*gateBytes : (id+1)*gateBytes],
			Down:   host[layer].down[id*downBytes : (id+1)*downBytes],
		}, nil
	}
	return read, total, nil
}

func (s *Source) openExpertPages(packing backend.ExpertPacking) (eos.PackedExpertReader, int64, error) {
	gateBytes, downBytes, total, err := s.expertLayout(packing)
	if err != nil {
		return nil, 0, err
	}
	read := func(layer, id int) (backend.Q4ExpertPage, error) {
		if layer < 0 || layer >= s.Config.NumLayers || id < 0 || id >= s.Config.NumExperts {
			return backend.Q4ExpertPage{}, fmt.Errorf("invalid routed MoE expert %d in layer %d", id, layer)
		}
		gateUp, err := readExpertPage(s.packedBank(layer, false, packing).path, id, gateBytes)
		if err != nil {
			return backend.Q4ExpertPage{}, err
		}
		down, err := readExpertPage(s.packedBank(layer, true, packing).path, id, downBytes)
		return backend.Q4ExpertPage{GateUp: gateUp, Down: down}, err
	}
	return read, total, nil
}

func readExpertPage(path string, id, size int) ([]byte, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	page := make([]byte, size)
	if _, err := file.ReadAt(page, int64(id)*int64(size)); err != nil {
		return nil, fmt.Errorf("read packed expert from %s: %w", filepath.Base(path), err)
	}
	return page, nil
}
