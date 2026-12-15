package eosruntime

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"

	"m31labs.dev/eos/runtime/backend"
)

// DecoderEmbedderQLoRAConfig configures pure-Eos GradCache QLoRA contrastive
// fine-tuning of a sealed Q4 causal decoder embedder (e.g., Qwen3-Embedding-8B).
type DecoderEmbedderQLoRAConfig struct {
	BaseModelPath    string
	TrainPairsPath   string
	EvalPairsPath    string
	OutNeedlePath    string
	OutPEFTDir       string
	NeedleID         string
	QueryInstruction string

	Rank           int
	Alpha          float32
	Targets        string
	LoRAFormat     WeightQuantFormat
	InitLoRAPath   string
	EvalOnly       bool
	Steps          int
	EvalEvery      int
	LogEvery       int
	BatchPairs     int
	MicroBatchSeqs int
	MaxHardNegs    int
	SeqLen         int
	Temperature    float32
	MatryoshkaDims []int
	LearningRate   float32
	WarmupSteps    int
	WeightDecay    float32
	MaxGradNorm    float32
	Seed           int64

	MineHardNegsOutPath string
	MineHardNegsK       int
	MineHardNegsMargin  float64
}

// DecoderEmbedderDimEval holds retrieval evaluation metrics at a specific Matryoshka dimension.
type DecoderEmbedderDimEval struct {
	Dim          int     `json:"dim"`
	RecallAt1    float64 `json:"recall_at_1"`
	MRRAt10      float64 `json:"mrr_at_10"`
	MeanPosCos   float64 `json:"mean_pos_cos"`
	MeanNegCos   float64 `json:"mean_neg_cos"`
	CosineMargin float64 `json:"cosine_margin"`
}

// DecoderEmbedderEvalMetrics summarizes retrieval metrics across Matryoshka dimensions.
type DecoderEmbedderEvalMetrics struct {
	Examples   int                      `json:"examples"`
	Candidates int                      `json:"candidates"`
	ByDim      []DecoderEmbedderDimEval `json:"by_dim"`
}

// DecoderEmbedderEvalSnapshot captures averaged held-out metrics at a specific step.
type DecoderEmbedderEvalSnapshot struct {
	Step            int                         `json:"step"`
	AvgRecallAt1    float64                     `json:"avg_recall_at_1"`
	AvgMRRAt10      float64                     `json:"avg_mrr_at_10"`
	AvgCosineMargin float64                     `json:"avg_cosine_margin"`
	Metrics         *DecoderEmbedderEvalMetrics `json:"metrics,omitempty"`
}

// DecoderEmbedderQLoRAReport summarizes completed QLoRA contrastive fine-tuning.
type DecoderEmbedderQLoRAReport struct {
	Status               string                        `json:"status"`
	BaseModelPath        string                        `json:"base_model_path"`
	BaseModelName        string                        `json:"base_model_name"`
	OutNeedlePath        string                        `json:"out_needle_path,omitempty"`
	OutPEFTDir           string                        `json:"out_peft_dir,omitempty"`
	InitLoRAPath         string                        `json:"init_lora_path,omitempty"`
	EvalOnly             bool                          `json:"eval_only,omitempty"`
	NeedleID             string                        `json:"needle_id,omitempty"`
	NeedleBytes          int64                         `json:"needle_bytes,omitempty"`
	NeedleSHA256         string                        `json:"needle_sha256,omitempty"`
	Rank                 int                           `json:"rank"`
	Alpha                float32                       `json:"alpha"`
	Targets              string                        `json:"targets"`
	LoRAFormat           WeightQuantFormat             `json:"lora_format,omitempty"`
	LoRAParams           int                           `json:"lora_params"`
	Steps                int                           `json:"steps"`
	BatchPairs           int                           `json:"batch_pairs"`
	MicroBatchSeqs       int                           `json:"micro_batch_seqs"`
	SeqLen               int                           `json:"seq_len"`
	MatryoshkaDims       []int                         `json:"matryoshka_dims"`
	Temperature          float32                       `json:"temperature"`
	InitialLoss          float64                       `json:"initial_loss,omitempty"`
	FinalLoss            float64                       `json:"final_loss,omitempty"`
	LossHistory          []float64                     `json:"loss_history,omitempty"`
	EvalHistory          []DecoderEmbedderEvalSnapshot `json:"eval_history,omitempty"`
	BestEvalStep         int                           `json:"best_eval_step,omitempty"`
	BestEvalMRRAt10      float64                       `json:"best_eval_mrr_at_10,omitempty"`
	MinedHardNegsPath    string                        `json:"mined_hard_negs_path,omitempty"`
	MinedPairs           int                           `json:"mined_pairs,omitempty"`
	MinedCandidates      int                           `json:"mined_candidates,omitempty"`
	MinedMeanHardNegCos  float64                       `json:"mined_mean_hard_neg_cos,omitempty"`
	SlabWeightsBytes     int                           `json:"slab_weights_bytes"`
	SlabCheckpointsBytes int                           `json:"slab_checkpoints_bytes"`
	SlabScratchBytes     int                           `json:"slab_scratch_bytes"`
	ElapsedSeconds       float64                       `json:"elapsed_seconds"`
	AvgStepSeconds       float64                       `json:"avg_step_seconds,omitempty"`
	BeforeEval           *DecoderEmbedderEvalMetrics   `json:"before_eval,omitempty"`
	AfterEval            *DecoderEmbedderEvalMetrics   `json:"after_eval,omitempty"`
	PEFTReport           *PEFTExportReport             `json:"peft_report,omitempty"`
}

type qloraContrastivePair struct {
	Query     string
	Positive  string
	Negatives []string
}

func loadQLoRAContrastivePairs(path string) ([]qloraContrastivePair, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var pairs []qloraContrastivePair
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	lineNo := 0
	for scanner.Scan() {
		lineNo++
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var raw struct {
			Query         string   `json:"query"`
			QueryText     string   `json:"query_text"`
			Prompt        string   `json:"prompt"`
			Positive      string   `json:"positive"`
			PositiveText  string   `json:"positive_text"`
			Pos           string   `json:"pos"`
			Document      string   `json:"document"`
			Doc           string   `json:"doc"`
			Negatives     []string `json:"negatives"`
			HardNegatives []string `json:"hard_negatives"`
			Negs          []string `json:"negs"`
			Negative      string   `json:"negative"`
		}
		if err := json.Unmarshal([]byte(line), &raw); err != nil {
			return nil, fmt.Errorf("%s:%d: %w", path, lineNo, err)
		}
		q := firstNonEmptyString(raw.Query, raw.QueryText, raw.Prompt)
		p := firstNonEmptyString(raw.Positive, raw.PositiveText, raw.Pos, raw.Document, raw.Doc)
		if strings.TrimSpace(q) == "" || strings.TrimSpace(p) == "" {
			return nil, fmt.Errorf("%s:%d: pair missing query or positive text", path, lineNo)
		}
		var negs []string
		for _, slice := range [][]string{raw.Negatives, raw.HardNegatives, raw.Negs} {
			for _, n := range slice {
				if tr := strings.TrimSpace(n); tr != "" {
					negs = append(negs, tr)
				}
			}
		}
		if tr := strings.TrimSpace(raw.Negative); tr != "" {
			negs = append(negs, tr)
		}
		pairs = append(pairs, qloraContrastivePair{
			Query:     q,
			Positive:  p,
			Negatives: negs,
		})
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	if len(pairs) == 0 {
		return nil, fmt.Errorf("%s: dataset contains no valid pairs", path)
	}
	return pairs, nil
}

func normalizeMatryoshkaDims(requested []int, hiddenSize int) []int {
	if len(requested) == 0 {
		defaults := []int{256, 512, 1024, 2048, hiddenSize}
		requested = defaults
	}
	seen := make(map[int]struct{})
	var out []int
	for _, d := range requested {
		if d > 0 && d <= hiddenSize {
			if _, ok := seen[d]; !ok {
				seen[d] = struct{}{}
				out = append(out, d)
			}
		}
	}
	if _, ok := seen[hiddenSize]; !ok {
		out = append(out, hiddenSize)
	}
	sort.Ints(out)
	return out
}

func encodeQLoRAContrastiveSeq(
	tok *HFBPETokenizer,
	trailing []int32,
	padID int32,
	prefix, text string,
	seqLen int,
) ([]int32, int) {
	ids := tok.Encode(prefix + text)
	maxBody := seqLen - len(trailing)
	if maxBody < 0 {
		maxBody = 0
	}
	if len(ids) > maxBody {
		ids = ids[:maxBody]
	}
	padded := make([]int32, seqLen)
	for i := range padded {
		padded[i] = padID
	}
	pos := 0
	for _, id := range ids {
		if pos < seqLen {
			padded[pos] = id
			pos++
		}
	}
	for _, tid := range trailing {
		if pos < seqLen {
			padded[pos] = tid
			pos++
		}
	}
	lastPos := pos - 1
	if lastPos < 0 {
		lastPos = 0
	}
	return padded, lastPos
}

func extractQ4AndNormsFromDecoderModel(model *DecoderModel) (map[string]backend.FastQ4Weight, map[string][]float32, int, error) {
	if model == nil || model.EmbedTokens == nil {
		return nil, nil, 0, fmt.Errorf("decoder model missing embed_tokens")
	}
	toQ4 := func(name string, w *LinearWeight) (backend.FastQ4Weight, error) {
		if w == nil {
			return backend.FastQ4Weight{}, fmt.Errorf("missing linear weight %q", name)
		}
		if w.Format != WeightFormatQ4 {
			return backend.FastQ4Weight{}, fmt.Errorf("weight %q format = %q, want %q for QLoRA", name, w.Format, WeightFormatQ4)
		}
		gs := w.GroupSize
		if gs <= 0 {
			gs = defaultLinearWeightGroupSize
		}
		return backend.FastQ4Weight{
			Rows:      w.Rows,
			Cols:      w.Cols,
			GroupSize: gs,
			Q4:        w.Q4,
			Scales:    w.Scales,
		}, nil
	}

	q4Weights := make(map[string]backend.FastQ4Weight, 1+len(model.Layers)*7)
	normsF32 := make(map[string][]float32, 1+len(model.Layers)*4)
	var err error
	if q4Weights["tok_embed"], err = toQ4("embed_tokens", model.EmbedTokens); err != nil {
		return nil, nil, 0, err
	}
	groupSize := q4Weights["tok_embed"].GroupSize

	for l, lw := range model.Layers {
		if q4Weights[fmt.Sprintf("layer.%d.wq", l)], err = toQ4("q_proj", lw.QProj); err != nil {
			return nil, nil, 0, err
		}
		if q4Weights[fmt.Sprintf("layer.%d.wk", l)], err = toQ4("k_proj", lw.KProj); err != nil {
			return nil, nil, 0, err
		}
		if q4Weights[fmt.Sprintf("layer.%d.wv", l)], err = toQ4("v_proj", lw.VProj); err != nil {
			return nil, nil, 0, err
		}
		if q4Weights[fmt.Sprintf("layer.%d.wo", l)], err = toQ4("o_proj", lw.OProj); err != nil {
			return nil, nil, 0, err
		}
		if q4Weights[fmt.Sprintf("layer.%d.wgate", l)], err = toQ4("gate_proj", lw.GateProj); err != nil {
			return nil, nil, 0, err
		}
		if q4Weights[fmt.Sprintf("layer.%d.wup", l)], err = toQ4("up_proj", lw.UpProj); err != nil {
			return nil, nil, 0, err
		}
		if q4Weights[fmt.Sprintf("layer.%d.wdown", l)], err = toQ4("down_proj", lw.DownProj); err != nil {
			return nil, nil, 0, err
		}
		normsF32[fmt.Sprintf("layer.%d.norm1_w", l)] = lw.InputLayernorm
		normsF32[fmt.Sprintf("layer.%d.norm2_w", l)] = lw.PostAttentionLayernorm
		if model.Config.UseQKNorm {
			normsF32[fmt.Sprintf("layer.%d.q_norm", l)] = lw.QNorm
			normsF32[fmt.Sprintf("layer.%d.k_norm", l)] = lw.KNorm
		}
	}
	normsF32["final_norm_w"] = model.Norm
	return q4Weights, normsF32, groupSize, nil
}

func embedSeqsMicrobatched(
	ctx context.Context,
	eng backend.FastTransformerEngine,
	seqs [][]int32,
	lastPos []int,
	microBatch, seqLen, hiddenSize int,
) ([][]float32, error) {
	total := len(seqs)
	out := make([][]float32, total)
	mbTokens := make([]int32, microBatch*seqLen)
	for start := 0; start < total; start += microBatch {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		end := start + microBatch
		if end > total {
			end = total
		}
		for b := 0; b < microBatch; b++ {
			dst := mbTokens[b*seqLen : (b+1)*seqLen]
			if start+b < end {
				copy(dst, seqs[start+b])
			} else {
				clear(dst)
			}
		}
		hidden, err := eng.ForwardHidden(mbTokens, microBatch, seqLen)
		if err != nil {
			return nil, err
		}
		for b := 0; b < end-start; b++ {
			idx := start + b
			off := (b*seqLen + lastPos[idx]) * hiddenSize
			vec := make([]float32, hiddenSize)
			copy(vec, hidden[off:off+hiddenSize])
			out[idx] = vec
		}
	}
	return out, nil
}

func computeMatryoshkaInfoNCEGrads(
	H [][]float32,
	dH [][]float32,
	numQueries int,
	tau float64,
	dims []int,
	posTexts []string,
	candTexts []string,
) float64 {
	totalSeqs := len(H)
	numCands := totalSeqs - numQueries
	weight := 1.0 / float64(len(dims))
	totalLoss := 0.0

	dv := make([][]float64, totalSeqs)
	normed := make([][]float64, totalSeqs)
	norms := make([]float64, totalSeqs)
	logits := make([]float64, numCands)
	probs := make([]float64, numCands)
	masked := make([]bool, numCands)

	for _, m := range dims {
		for s := 0; s < totalSeqs; s++ {
			if len(normed[s]) < m {
				normed[s] = make([]float64, m)
				dv[s] = make([]float64, m)
			} else {
				clear(dv[s][:m])
			}
			var sq float64
			hs := H[s]
			for k := 0; k < m; k++ {
				val := float64(hs[k])
				sq += val * val
			}
			nrm := math.Sqrt(sq + 1e-12)
			norms[s] = nrm
			inv := 1.0 / nrm
			vs := normed[s]
			for k := 0; k < m; k++ {
				vs[k] = float64(hs[k]) * inv
			}
		}

		dimLoss := 0.0
		for i := 0; i < numQueries; i++ {
			qi := normed[i]
			qPos := ""
			if posTexts != nil && i < len(posTexts) {
				qPos = posTexts[i]
			}
			maxL := math.Inf(-1)
			for j := 0; j < numCands; j++ {
				if j != i && qPos != "" && candTexts != nil && j < len(candTexts) && candTexts[j] == qPos {
					masked[j] = true
					continue
				}
				masked[j] = false
				cj := normed[numQueries+j]
				var dot float64
				for k := 0; k < m; k++ {
					dot += qi[k] * cj[k]
				}
				sc := dot / tau
				logits[j] = sc
				if sc > maxL {
					maxL = sc
				}
			}
			var sumExp float64
			for j := 0; j < numCands; j++ {
				if masked[j] {
					probs[j] = 0
					continue
				}
				p := math.Exp(logits[j] - maxL)
				probs[j] = p
				sumExp += p
			}
			invSum := 1.0 / sumExp
			for j := 0; j < numCands; j++ {
				if !masked[j] {
					probs[j] *= invSum
				}
			}
			posProb := probs[i]
			if posProb < 1e-30 {
				posProb = 1e-30
			}
			dimLoss += -math.Log(posProb) / float64(numQueries)

			dqi := dv[i]
			invScale := 1.0 / (float64(numQueries) * tau)
			for j := 0; j < numCands; j++ {
				if masked[j] {
					continue
				}
				g := probs[j]
				if j == i {
					g -= 1.0
				}
				g *= invScale
				cj := normed[numQueries+j]
				dcj := dv[numQueries+j]
				for k := 0; k < m; k++ {
					dqi[k] += g * cj[k]
					dcj[k] += g * qi[k]
				}
			}
		}
		totalLoss += weight * dimLoss

		for s := 0; s < totalSeqs; s++ {
			vs := normed[s]
			dvs := dv[s]
			var proj float64
			for k := 0; k < m; k++ {
				proj += dvs[k] * vs[k]
			}
			invN := weight / norms[s]
			dhs := dH[s]
			for k := 0; k < m; k++ {
				dhs[k] += float32(invN * (dvs[k] - proj*vs[k]))
			}
		}
	}
	return totalLoss
}

func evalQLoRAContrastive(
	ctx context.Context,
	eng backend.FastTransformerEngine,
	tok *HFBPETokenizer,
	trailing []int32,
	padID int32,
	queryPrefix string,
	evalPairs []qloraContrastivePair,
	microBatch, seqLen, hiddenSize int,
	dims []int,
) (*DecoderEmbedderEvalMetrics, error) {
	if len(evalPairs) == 0 {
		return nil, nil
	}
	e := len(evalPairs)
	cands := make([]string, 0, e*2)
	candSet := make(map[string]struct{}, e*2)
	for _, p := range evalPairs {
		cands = append(cands, p.Positive)
		candSet[p.Positive] = struct{}{}
	}
	for _, p := range evalPairs {
		for _, n := range p.Negatives {
			if _, ok := candSet[n]; !ok {
				candSet[n] = struct{}{}
				cands = append(cands, n)
			}
		}
	}

	seqs := make([][]int32, 0, e+len(cands))
	lastPos := make([]int, 0, e+len(cands))
	for _, p := range evalPairs {
		toks, lp := encodeQLoRAContrastiveSeq(tok, trailing, padID, queryPrefix, p.Query, seqLen)
		seqs = append(seqs, toks)
		lastPos = append(lastPos, lp)
	}
	for _, c := range cands {
		toks, lp := encodeQLoRAContrastiveSeq(tok, trailing, padID, "", c, seqLen)
		seqs = append(seqs, toks)
		lastPos = append(lastPos, lp)
	}

	vecs, err := embedSeqsMicrobatched(ctx, eng, seqs, lastPos, microBatch, seqLen, hiddenSize)
	if err != nil {
		return nil, err
	}
	qVecs := vecs[:e]
	cVecs := vecs[e:]

	evalDims := dims
	byDim := make([]DecoderEmbedderDimEval, 0, len(evalDims))
	for _, m := range evalDims {
		qn := make([][]float64, e)
		cn := make([][]float64, len(cands))
		normPrefix := func(v []float32) []float64 {
			out := make([]float64, m)
			var sq float64
			for k := 0; k < m; k++ {
				val := float64(v[k])
				out[k] = val
				sq += val * val
			}
			inv := 1.0 / math.Sqrt(sq+1e-12)
			for k := 0; k < m; k++ {
				out[k] *= inv
			}
			return out
		}
		for i := range qVecs {
			qn[i] = normPrefix(qVecs[i])
		}
		for j := range cVecs {
			cn[j] = normPrefix(cVecs[j])
		}

		var r1, mrr10, sumPos, sumNeg float64
		var negCount int
		posTrim := make([]string, e)
		candTrim := make([]string, len(cands))
		for i := range evalPairs {
			posTrim[i] = strings.TrimSpace(evalPairs[i].Positive)
		}
		for j := range cands {
			candTrim[j] = strings.TrimSpace(cands[j])
		}
		for i := 0; i < e; i++ {
			qi := qn[i]
			posScore := 0.0
			for k := 0; k < m; k++ {
				posScore += qi[k] * cn[i][k]
			}
			sumPos += posScore
			rank := 1
			for j := 0; j < len(cands); j++ {
				if j == i || candTrim[j] == posTrim[i] {
					continue
				}
				var sc float64
				for k := 0; k < m; k++ {
					sc += qi[k] * cn[j][k]
				}
				sumNeg += sc
				negCount++
				if sc >= posScore {
					rank++
				}
			}
			if rank == 1 {
				r1 += 1.0
			}
			if rank <= 10 {
				mrr10 += 1.0 / float64(rank)
			}
		}
		meanPos := sumPos / float64(e)
		meanNeg := 0.0
		if negCount > 0 {
			meanNeg = sumNeg / float64(negCount)
		}
		byDim = append(byDim, DecoderEmbedderDimEval{
			Dim:          m,
			RecallAt1:    r1 / float64(e),
			MRRAt10:      mrr10 / float64(e),
			MeanPosCos:   meanPos,
			MeanNegCos:   meanNeg,
			CosineMargin: meanPos - meanNeg,
		})
	}
	return &DecoderEmbedderEvalMetrics{
		Examples:   e,
		Candidates: len(cands),
		ByDim:      byDim,
	}, nil
}

func summarizeEvalMetrics(step int, m *DecoderEmbedderEvalMetrics) DecoderEmbedderEvalSnapshot {
	if m == nil || len(m.ByDim) == 0 {
		return DecoderEmbedderEvalSnapshot{Step: step, Metrics: m}
	}
	var sumR1, sumMRR, sumMargin float64
	for _, d := range m.ByDim {
		sumR1 += d.RecallAt1
		sumMRR += d.MRRAt10
		sumMargin += d.CosineMargin
	}
	inv := 1.0 / float64(len(m.ByDim))
	return DecoderEmbedderEvalSnapshot{
		Step:            step,
		AvgRecallAt1:    sumR1 * inv,
		AvgMRRAt10:      sumMRR * inv,
		AvgCosineMargin: sumMargin * inv,
		Metrics:         m,
	}
}

func canonicalLoRATargetCSV(targets []string, tensors map[string]NeedleTensor) string {
	src := targets
	if len(src) == 0 && len(tensors) > 0 {
		set := make(map[string]struct{})
		for name := range tensors {
			if p, err := parseNeedleTensorName(name); err == nil {
				set[p.module] = struct{}{}
			}
		}
		for m := range set {
			src = append(src, m)
		}
	}
	normSet := make(map[string]struct{}, len(src))
	for _, raw := range src {
		for _, part := range strings.Split(raw, ",") {
			switch strings.ToLower(strings.TrimSpace(part)) {
			case "q", "q_proj":
				normSet["q_proj"] = struct{}{}
			case "k", "k_proj":
				normSet["k_proj"] = struct{}{}
			case "v", "v_proj":
				normSet["v_proj"] = struct{}{}
			case "o", "o_proj":
				normSet["o_proj"] = struct{}{}
			case "gate", "gate_proj":
				normSet["gate_proj"] = struct{}{}
			case "up", "up_proj":
				normSet["up_proj"] = struct{}{}
			case "down", "down_proj":
				normSet["down_proj"] = struct{}{}
			}
		}
	}
	out := make([]string, 0, len(normSet))
	for k := range normSet {
		out = append(out, k)
	}
	sort.Strings(out)
	return strings.Join(out, ",")
}

func dotF32Unrolled8(a, b []float32) float64 {
	var s0, s1, s2, s3 float64
	n := len(a)
	i := 0
	for ; i+3 < n; i += 4 {
		s0 += float64(a[i]) * float64(b[i])
		s1 += float64(a[i+1]) * float64(b[i+1])
		s2 += float64(a[i+2]) * float64(b[i+2])
		s3 += float64(a[i+3]) * float64(b[i+3])
	}
	sum := (s0 + s1) + (s2 + s3)
	for ; i < n; i++ {
		sum += float64(a[i]) * float64(b[i])
	}
	return sum
}

func normalizeF32Copy(v []float32) []float32 {
	out := make([]float32, len(v))
	var sq float64
	for _, x := range v {
		fx := float64(x)
		sq += fx * fx
	}
	inv := float32(1.0 / math.Sqrt(sq+1e-12))
	for i, x := range v {
		out[i] = x * inv
	}
	return out
}

func mineNeuralHardNegatives(
	ctx context.Context,
	eng backend.FastTransformerEngine,
	tok *HFBPETokenizer,
	trailing []int32,
	padID int32,
	queryPrefix string,
	pairs []qloraContrastivePair,
	microBatch, seqLen, hiddenSize int,
	k int,
	margin float64,
	outPath string,
) (int, int, float64, error) {
	mineStart := time.Now()
	cands := make([]string, 0, len(pairs)*2)
	candIdx := make(map[string]int, len(pairs)*2)
	posIdx := make([]int, len(pairs))
	posTrim := make([]string, len(pairs))

	addCand := func(raw string) int {
		tr := strings.TrimSpace(raw)
		if tr == "" {
			return -1
		}
		if idx, ok := candIdx[tr]; ok {
			return idx
		}
		idx := len(cands)
		candIdx[tr] = idx
		cands = append(cands, raw)
		return idx
	}
	for i, p := range pairs {
		posTrim[i] = strings.TrimSpace(p.Positive)
		posIdx[i] = addCand(p.Positive)
	}
	for _, p := range pairs {
		for _, n := range p.Negatives {
			_ = addCand(n)
		}
	}

	seqs := make([][]int32, 0, len(pairs)+len(cands))
	lastPos := make([]int, 0, len(pairs)+len(cands))
	for _, p := range pairs {
		toks, lp := encodeQLoRAContrastiveSeq(tok, trailing, padID, queryPrefix, p.Query, seqLen)
		seqs = append(seqs, toks)
		lastPos = append(lastPos, lp)
	}
	for _, c := range cands {
		toks, lp := encodeQLoRAContrastiveSeq(tok, trailing, padID, "", c, seqLen)
		seqs = append(seqs, toks)
		lastPos = append(lastPos, lp)
	}

	vecs, err := embedSeqsMicrobatched(ctx, eng, seqs, lastPos, microBatch, seqLen, hiddenSize)
	if err != nil {
		return 0, 0, 0, fmt.Errorf("embed for hard-negative mining: %w", err)
	}
	qNorm := make([][]float32, len(pairs))
	for i := range pairs {
		qNorm[i] = normalizeF32Copy(vecs[i])
	}
	cNorm := make([][]float32, len(cands))
	for j := range cands {
		cNorm[j] = normalizeF32Copy(vecs[len(pairs)+j])
	}

	minedNegs := make([][]string, len(pairs))
	meanCosSum := make([]float64, len(pairs))
	meanCosCnt := make([]int, len(pairs))

	workers := runtime.GOMAXPROCS(0)
	if workers < 1 {
		workers = 1
	}
	if workers > len(pairs) {
		workers = len(pairs)
	}
	type scoredCand struct {
		idx   int
		score float64
	}
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		startIdx := (w * len(pairs)) / workers
		endIdx := ((w + 1) * len(pairs)) / workers
		wg.Add(1)
		go func(lo, hi int) {
			defer wg.Done()
			buf := make([]scoredCand, 0, len(cands))
			for i := lo; i < hi; i++ {
				qi := qNorm[i]
				pIdx := posIdx[i]
				posCos := dotF32Unrolled8(qi, cNorm[pIdx])
				fnCap := math.Min(0.95, posCos-margin)
				if posCos < 0.25 {
					fnCap = math.Min(0.95, posCos+0.05)
				}
				buf = buf[:0]
				for j := range cands {
					if j == pIdx || strings.TrimSpace(cands[j]) == posTrim[i] {
						continue
					}
					sc := dotF32Unrolled8(qi, cNorm[j])
					if sc < 0.95 {
						buf = append(buf, scoredCand{idx: j, score: sc})
					}
				}
				sort.Slice(buf, func(a, b int) bool {
					return buf[a].score > buf[b].score
				})
				chosen := make([]string, 0, k)
				used := make([]bool, len(buf))
				var sumC float64
				for idx, sc := range buf {
					if sc.score <= fnCap {
						chosen = append(chosen, cands[sc.idx])
						used[idx] = true
						sumC += sc.score
						if len(chosen) >= k {
							break
						}
					}
				}
				if len(chosen) < k {
					for idx, sc := range buf {
						if used[idx] {
							continue
						}
						chosen = append(chosen, cands[sc.idx])
						sumC += sc.score
						if len(chosen) >= k {
							break
						}
					}
				}
				minedNegs[i] = chosen
				meanCosSum[i] = sumC
				meanCosCnt[i] = len(chosen)
			}
		}(startIdx, endIdx)
	}
	wg.Wait()

	if err := os.MkdirAll(filepath.Dir(outPath), 0o755); err != nil {
		return 0, 0, 0, err
	}
	tmpPath := outPath + ".tmp"
	f, err := os.Create(tmpPath)
	if err != nil {
		return 0, 0, 0, err
	}
	bw := bufio.NewWriter(f)
	var totalCos float64
	var totalCnt int
	for i, p := range pairs {
		rec := map[string]any{
			"query":     p.Query,
			"positive":  p.Positive,
			"negatives": minedNegs[i],
		}
		line, err := json.Marshal(rec)
		if err != nil {
			_ = f.Close()
			_ = os.Remove(tmpPath)
			return 0, 0, 0, err
		}
		if _, err := bw.Write(line); err != nil {
			_ = f.Close()
			_ = os.Remove(tmpPath)
			return 0, 0, 0, err
		}
		if err := bw.WriteByte('\n'); err != nil {
			_ = f.Close()
			_ = os.Remove(tmpPath)
			return 0, 0, 0, err
		}
		totalCos += meanCosSum[i]
		totalCnt += meanCosCnt[i]
	}
	if err := bw.Flush(); err != nil {
		_ = f.Close()
		_ = os.Remove(tmpPath)
		return 0, 0, 0, err
	}
	if err := f.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return 0, 0, 0, err
	}
	if err := os.Rename(tmpPath, outPath); err != nil {
		_ = os.Remove(tmpPath)
		return 0, 0, 0, err
	}
	meanCos := 0.0
	if totalCnt > 0 {
		meanCos = totalCos / float64(totalCnt)
	}
	fmt.Fprintf(os.Stderr, "[qlora-mine] mined %d pairs x %d hard negs from %d passages (mean_hard_neg_cos=%.4f) in %.1fs -> %s\n",
		len(pairs), k, len(cands), meanCos, time.Since(mineStart).Seconds(), outPath)
	return len(pairs), len(cands), meanCos, nil
}

// RunDecoderEmbedderQLoRATraining runs pure-Eos GradCache Matryoshka contrastive QLoRA
// fine-tuning on a frozen Q4 causal decoder embedder and writes a sealed .needle adapter.
func RunDecoderEmbedderQLoRATraining(ctx context.Context, cfg DecoderEmbedderQLoRAConfig) (DecoderEmbedderQLoRAReport, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	started := time.Now()
	if strings.TrimSpace(cfg.BaseModelPath) == "" {
		return DecoderEmbedderQLoRAReport{}, fmt.Errorf("base model .mll path is required")
	}
	if cfg.EvalOnly {
		if strings.TrimSpace(cfg.EvalPairsPath) == "" {
			return DecoderEmbedderQLoRAReport{}, fmt.Errorf("eval pairs JSONL path is required when EvalOnly is true")
		}
	} else {
		if strings.TrimSpace(cfg.TrainPairsPath) == "" {
			return DecoderEmbedderQLoRAReport{}, fmt.Errorf("train pairs JSONL path is required")
		}
		if strings.TrimSpace(cfg.OutNeedlePath) == "" {
			return DecoderEmbedderQLoRAReport{}, fmt.Errorf("output .needle path is required")
		}
	}

	var initNeedle *NeedlePackage
	var initWeights map[string][]float32
	if strings.TrimSpace(cfg.InitLoRAPath) != "" {
		var err error
		initNeedle, err = LoadNeedleFile(cfg.InitLoRAPath)
		if err != nil {
			return DecoderEmbedderQLoRAReport{}, fmt.Errorf("load init LoRA needle %q: %w", cfg.InitLoRAPath, err)
		}
		if cfg.Rank > 0 && cfg.Rank != initNeedle.Spec.Rank {
			return DecoderEmbedderQLoRAReport{}, fmt.Errorf("init LoRA rank=%d conflicts with requested rank=%d", initNeedle.Spec.Rank, cfg.Rank)
		}
		cfg.Rank = initNeedle.Spec.Rank
		if cfg.Alpha <= 0 {
			cfg.Alpha = initNeedle.Spec.Alpha
		}
		needleTargets := canonicalLoRATargetCSV(initNeedle.Spec.Targets, initNeedle.Tensors)
		if strings.TrimSpace(cfg.Targets) == "" || cfg.EvalOnly {
			cfg.Targets = needleTargets
		} else {
			reqCanon := canonicalLoRATargetCSV([]string{cfg.Targets}, nil)
			// Only allow preset names ("slim", "attn", "all") or exact CSV match.
			switch strings.TrimSpace(cfg.Targets) {
			case "slim":
				reqCanon = "down_proj,o_proj,q_proj,v_proj"
			case "attn":
				reqCanon = "k_proj,o_proj,q_proj,v_proj"
			case "all":
				reqCanon = "down_proj,gate_proj,k_proj,o_proj,q_proj,up_proj,v_proj"
			}
			if needleTargets != "" && reqCanon != "" && needleTargets != reqCanon {
				return DecoderEmbedderQLoRAReport{}, fmt.Errorf("init LoRA targets (%s) conflict with requested targets (%s -> %s)", needleTargets, cfg.Targets, reqCanon)
			}
			if needleTargets != "" {
				cfg.Targets = needleTargets
			}
		}
		initWeights = make(map[string][]float32, len(initNeedle.Tensors))
		for name, nt := range initNeedle.Tensors {
			vals, err := nt.DequantizeF32()
			if err != nil {
				return DecoderEmbedderQLoRAReport{}, fmt.Errorf("dequantize init LoRA tensor %q: %w", name, err)
			}
			initWeights[name] = vals
		}
	}

	if cfg.Rank <= 0 {
		if cfg.EvalOnly && initNeedle == nil {
			cfg.Rank = 4
			cfg.Alpha = 8
			if strings.TrimSpace(cfg.Targets) == "" {
				cfg.Targets = "slim"
			}
		} else {
			cfg.Rank = 16
		}
	}
	if cfg.Alpha <= 0 {
		cfg.Alpha = float32(cfg.Rank) * 2
	}
	if strings.TrimSpace(cfg.Targets) == "" {
		cfg.Targets = "all"
	}
	if cfg.LoRAFormat == "" {
		cfg.LoRAFormat = WeightFormatF32
	}
	if cfg.LoRAFormat != WeightFormatF32 && cfg.LoRAFormat != WeightFormatQ4 {
		return DecoderEmbedderQLoRAReport{}, fmt.Errorf("unsupported lora format %q (want f32 or q4)", cfg.LoRAFormat)
	}
	if cfg.Steps <= 0 {
		cfg.Steps = 60
	}
	if cfg.LogEvery <= 0 {
		cfg.LogEvery = 5
	}
	if strings.TrimSpace(cfg.MineHardNegsOutPath) != "" && cfg.MineHardNegsK <= 0 {
		cfg.MineHardNegsK = 4
	}
	if cfg.MineHardNegsMargin <= 0 {
		cfg.MineHardNegsMargin = 0.03
	}
	if cfg.BatchPairs <= 0 {
		cfg.BatchPairs = 16
	}
	if cfg.MicroBatchSeqs <= 0 {
		cfg.MicroBatchSeqs = 4
	}
	if cfg.MaxHardNegs < 0 {
		cfg.MaxHardNegs = 0
	}
	if cfg.SeqLen <= 0 {
		cfg.SeqLen = 128
	}
	if cfg.Temperature <= 0 {
		cfg.Temperature = 0.05
	}
	if cfg.LearningRate <= 0 {
		cfg.LearningRate = 2e-4
	}
	if cfg.WarmupSteps <= 0 {
		cfg.WarmupSteps = max(1, cfg.Steps/10)
	}
	if cfg.WeightDecay < 0 {
		cfg.WeightDecay = 0.01
	}
	if cfg.MaxGradNorm <= 0 {
		cfg.MaxGradNorm = 1.0
	}
	if cfg.Seed == 0 {
		cfg.Seed = 42
	}

	var trainPairs []qloraContrastivePair
	if strings.TrimSpace(cfg.TrainPairsPath) != "" {
		var err error
		trainPairs, err = loadQLoRAContrastivePairs(cfg.TrainPairsPath)
		if err != nil {
			return DecoderEmbedderQLoRAReport{}, fmt.Errorf("load train pairs: %w", err)
		}
	}
	var evalPairs []qloraContrastivePair
	if strings.TrimSpace(cfg.EvalPairsPath) != "" {
		var err error
		evalPairs, err = loadQLoRAContrastivePairs(cfg.EvalPairsPath)
		if err != nil {
			return DecoderEmbedderQLoRAReport{}, fmt.Errorf("load eval pairs: %w", err)
		}
	}

	pkg, err := LoadPretrainedLMPackage(cfg.BaseModelPath)
	if err != nil {
		return DecoderEmbedderQLoRAReport{}, err
	}
	decCfg := pkg.Config
	baseModelName := pkg.ModelName
	tok := pkg.Tokenizer
	if tok == nil {
		pkg.Model.Close()
		return DecoderEmbedderQLoRAReport{}, fmt.Errorf("base package %q has no embedded tokenizer", cfg.BaseModelPath)
	}
	if initNeedle != nil && initNeedle.Spec.BaseGeometryHash != "" {
		expectedGeom := DecoderConfigGeometryHash(decCfg)
		if initNeedle.Spec.BaseGeometryHash != expectedGeom {
			pkg.Model.Close()
			return DecoderEmbedderQLoRAReport{}, fmt.Errorf("init LoRA base_geometry_hash=%s does not match base model %s", initNeedle.Spec.BaseGeometryHash, expectedGeom)
		}
	}
	if cfg.SeqLen > decCfg.MaxPositionEmbeddings && decCfg.MaxPositionEmbeddings > 0 {
		cfg.SeqLen = decCfg.MaxPositionEmbeddings
	}
	matDims := normalizeMatryoshkaDims(cfg.MatryoshkaDims, decCfg.HiddenSize)

	queryInstruction := strings.TrimSpace(cfg.QueryInstruction)
	if queryInstruction == "" && strings.EqualFold(decCfg.ModelType, "qwen3") {
		queryInstruction = qwen3RetrievalInstruction
	}
	var queryPrefix string
	if queryInstruction != "" {
		queryPrefix = "Instruct: " + queryInstruction + "\nQuery: "
	}

	q4Weights, normsF32, groupSize, err := extractQ4AndNormsFromDecoderModel(pkg.Model)
	if err != nil {
		pkg.Model.Close()
		return DecoderEmbedderQLoRAReport{}, err
	}
	pkg.Model = nil
	pkg = nil
	runtime.GC()

	engCfg := backend.FastTransformerConfig{
		VocabSize:               decCfg.VocabSize,
		MaxSeqLen:               cfg.SeqLen,
		MaxBatchSize:            cfg.MicroBatchSeqs,
		ModelDim:                decCfg.HiddenSize,
		FFNDim:                  decCfg.IntermediateSize,
		NumLayers:               decCfg.NumHiddenLayers,
		NumQHeads:               decCfg.NumAttentionHeads,
		NumKVHeads:              decCfg.NumKeyValueHeads,
		Causal:                  true,
		UseRMSNorm:              true,
		UseSwiGLU:               true,
		UseBF16:                 true,
		ActivationCheckpointing: true,
		UseQKNorm:               decCfg.UseQKNorm,
		UseQ4Base:               true,
		Q4GroupSize:             groupSize,
		EmbeddingOnly:           true,
		NormEps:                 float32(decCfg.RMSNormEps),
		RoPEBase:                float32(decCfg.RopeTheta),
		LearningRate:            cfg.LearningRate,
		WeightDecay:             cfg.WeightDecay,
		MaxGradNorm:             cfg.MaxGradNorm,
		LoRARank:                cfg.Rank,
		LoRAAlpha:               cfg.Alpha,
		LoRATargets:             cfg.Targets,
	}
	eng, err := backend.NewFastTransformerEngine(engCfg)
	if err != nil {
		return DecoderEmbedderQLoRAReport{}, fmt.Errorf("init QLoRA CUDA engine: %w", err)
	}
	defer eng.Close()

	qloraEng, ok := eng.(backend.FastTransformerQLoRAEngine)
	if !ok {
		return DecoderEmbedderQLoRAReport{}, fmt.Errorf("engine %T does not implement FastTransformerQLoRAEngine", eng)
	}
	if err := qloraEng.LoadWeightsQ4(q4Weights, normsF32); err != nil {
		return DecoderEmbedderQLoRAReport{}, fmt.Errorf("upload Q4 weights to GPU: %w", err)
	}
	// Release host weight maps promptly once uploaded to GPU.
	q4Weights = nil
	normsF32 = nil
	runtime.GC()

	if initWeights != nil {
		if err := eng.LoadLoRAF32(initWeights); err != nil {
			return DecoderEmbedderQLoRAReport{}, fmt.Errorf("load init LoRA %q: %w", cfg.InitLoRAPath, err)
		}
		fmt.Fprintf(os.Stderr, "[qlora] loaded init LoRA from %s (rank=%d alpha=%g targets=%s tensors=%d)\n",
			cfg.InitLoRAPath, cfg.Rank, cfg.Alpha, cfg.Targets, len(initWeights))
		initWeights = nil
	} else {
		if err := eng.ResetLoRA(cfg.Seed); err != nil {
			return DecoderEmbedderQLoRAReport{}, fmt.Errorf("reset LoRA: %w", err)
		}
	}
	slabW, _, slabC, slabS := eng.SlabBytes()

	trailing := tok.TrailingSpecialTokenIDs()
	var padID int32
	if len(trailing) > 0 {
		padID = trailing[0]
	} else if eosID, hasEOS := tok.EOSTokenID(); hasEOS {
		padID = eosID
	}

	if cfg.EvalOnly {
		evalRes, err := evalQLoRAContrastive(ctx, eng, tok, trailing, padID, queryPrefix, evalPairs, cfg.MicroBatchSeqs, cfg.SeqLen, decCfg.HiddenSize, matDims)
		if err != nil {
			return DecoderEmbedderQLoRAReport{}, fmt.Errorf("eval-only: %w", err)
		}
		snap := summarizeEvalMetrics(0, evalRes)
		return DecoderEmbedderQLoRAReport{
			Status:               "ok",
			BaseModelPath:        cfg.BaseModelPath,
			BaseModelName:        baseModelName,
			InitLoRAPath:         cfg.InitLoRAPath,
			EvalOnly:             true,
			Rank:                 cfg.Rank,
			Alpha:                cfg.Alpha,
			Targets:              cfg.Targets,
			LoRAParams:           eng.LoRAParams(),
			BatchPairs:           cfg.BatchPairs,
			MicroBatchSeqs:       cfg.MicroBatchSeqs,
			SeqLen:               cfg.SeqLen,
			MatryoshkaDims:       matDims,
			SlabWeightsBytes:     slabW,
			SlabCheckpointsBytes: slabC,
			SlabScratchBytes:     slabS,
			ElapsedSeconds:       time.Since(started).Seconds(),
			BestEvalMRRAt10:      snap.AvgMRRAt10,
			BeforeEval:           evalRes,
			AfterEval:            evalRes,
		}, nil
	}

	var beforeEval *DecoderEmbedderEvalMetrics
	var evalHistory []DecoderEmbedderEvalSnapshot
	bestStep := 0
	bestMRR := -1.0
	var bestEval *DecoderEmbedderEvalMetrics
	var bestWeights map[string][]float32
	if len(evalPairs) > 0 {
		beforeEval, err = evalQLoRAContrastive(ctx, eng, tok, trailing, padID, queryPrefix, evalPairs, cfg.MicroBatchSeqs, cfg.SeqLen, decCfg.HiddenSize, matDims)
		if err != nil {
			return DecoderEmbedderQLoRAReport{}, fmt.Errorf("eval before training: %w", err)
		}
		snap := summarizeEvalMetrics(0, beforeEval)
		evalHistory = append(evalHistory, snap)
		bestMRR = snap.AvgMRRAt10
		bestEval = beforeEval
		if cfg.EvalEvery > 0 {
			bestWeights, err = eng.ExportLoRAF32()
			if err != nil {
				return DecoderEmbedderQLoRAReport{}, fmt.Errorf("snapshot initial LoRA weights: %w", err)
			}
		}
		fmt.Fprintf(os.Stderr, "[qlora-eval] step 0/%d avg_r1=%.4f avg_mrr10=%.4f avg_margin=%.4f\n",
			cfg.Steps, snap.AvgRecallAt1, snap.AvgMRRAt10, snap.AvgCosineMargin)
	}

	rng := rand.New(rand.NewSource(cfg.Seed))
	perm := make([]int, len(trainPairs))
	for i := range perm {
		perm[i] = i
	}
	shufflePerm := func() {
		rng.Shuffle(len(perm), func(i, j int) { perm[i], perm[j] = perm[j], perm[i] })
	}
	shufflePerm()
	cursor := 0
	nextBatchPairs := func(n int) []qloraContrastivePair {
		batch := make([]qloraContrastivePair, 0, n)
		seenPos := make(map[string]struct{}, n)
		attempts := 0
		maxAttempts := len(perm) * 2
		for len(batch) < n {
			if cursor >= len(perm) {
				shufflePerm()
				cursor = 0
			}
			cand := trainPairs[perm[cursor]]
			cursor++
			attempts++
			pt := strings.TrimSpace(cand.Positive)
			if _, dup := seenPos[pt]; dup && attempts < maxAttempts {
				continue
			}
			seenPos[pt] = struct{}{}
			batch = append(batch, cand)
		}
		return batch
	}

	mbTokens := make([]int32, cfg.MicroBatchSeqs*cfg.SeqLen)
	dOut := make([]float32, cfg.MicroBatchSeqs*cfg.SeqLen*decCfg.HiddenSize)
	lossHistory := make([]float64, 0, cfg.Steps)
	trainStart := time.Now()

	for step := 0; step < cfg.Steps; step++ {
		if err := ctx.Err(); err != nil {
			return DecoderEmbedderQLoRAReport{}, err
		}
		pairs := nextBatchPairs(cfg.BatchPairs)
		B := len(pairs)
		seqs := make([][]int32, 0, B*(2+cfg.MaxHardNegs))
		lastPos := make([]int, 0, B*(2+cfg.MaxHardNegs))
		posTexts := make([]string, B)
		candTexts := make([]string, 0, B*(1+cfg.MaxHardNegs))
		for i, p := range pairs {
			toks, lp := encodeQLoRAContrastiveSeq(tok, trailing, padID, queryPrefix, p.Query, cfg.SeqLen)
			seqs = append(seqs, toks)
			lastPos = append(lastPos, lp)
			posTexts[i] = strings.TrimSpace(p.Positive)
		}
		for _, p := range pairs {
			toks, lp := encodeQLoRAContrastiveSeq(tok, trailing, padID, "", p.Positive, cfg.SeqLen)
			seqs = append(seqs, toks)
			lastPos = append(lastPos, lp)
			candTexts = append(candTexts, strings.TrimSpace(p.Positive))
		}
		if cfg.MaxHardNegs > 0 {
			for _, p := range pairs {
				posTrim := strings.TrimSpace(p.Positive)
				added := 0
				for _, neg := range p.Negatives {
					if added >= cfg.MaxHardNegs {
						break
					}
					negTrim := strings.TrimSpace(neg)
					if negTrim == "" || negTrim == posTrim {
						continue
					}
					toks, lp := encodeQLoRAContrastiveSeq(tok, trailing, padID, "", neg, cfg.SeqLen)
					seqs = append(seqs, toks)
					lastPos = append(lastPos, lp)
					candTexts = append(candTexts, negTrim)
					added++
				}
			}
		}

		// Pass 1: GradCache ForwardHidden across microbatches.
		H, err := embedSeqsMicrobatched(ctx, eng, seqs, lastPos, cfg.MicroBatchSeqs, cfg.SeqLen, decCfg.HiddenSize)
		if err != nil {
			return DecoderEmbedderQLoRAReport{}, fmt.Errorf("step %d forward: %w", step+1, err)
		}

		dH := make([][]float32, len(seqs))
		for i := range dH {
			dH[i] = make([]float32, decCfg.HiddenSize)
		}
		stepLoss := computeMatryoshkaInfoNCEGrads(H, dH, B, float64(cfg.Temperature), matDims, posTexts, candTexts)
		lossHistory = append(lossHistory, stepLoss)

		// Pass 2: GradCache BackwardFromHidden across microbatches.
		if err := eng.ZeroGrads(); err != nil {
			return DecoderEmbedderQLoRAReport{}, fmt.Errorf("step %d zero grads: %w", step+1, err)
		}
		numMicrobatches := (len(seqs) + cfg.MicroBatchSeqs - 1) / cfg.MicroBatchSeqs
		for start := 0; start < len(seqs); start += cfg.MicroBatchSeqs {
			end := start + cfg.MicroBatchSeqs
			if end > len(seqs) {
				end = len(seqs)
			}
			for b := 0; b < cfg.MicroBatchSeqs; b++ {
				dst := mbTokens[b*cfg.SeqLen : (b+1)*cfg.SeqLen]
				if start+b < end {
					copy(dst, seqs[start+b])
				} else {
					clear(dst)
				}
			}
			// Re-run forward backbone for each microbatch when multiple microbatches share slabCheckpoints.
			if numMicrobatches > 1 || start > 0 {
				if _, err := eng.ForwardHidden(mbTokens, cfg.MicroBatchSeqs, cfg.SeqLen); err != nil {
					return DecoderEmbedderQLoRAReport{}, fmt.Errorf("step %d recompute forward: %w", step+1, err)
				}
			}
			clear(dOut)
			for b := 0; b < end-start; b++ {
				idx := start + b
				off := (b*cfg.SeqLen + lastPos[idx]) * decCfg.HiddenSize
				copy(dOut[off:off+decCfg.HiddenSize], dH[idx])
			}
			if err := qloraEng.BackwardFromHidden(dOut, cfg.MicroBatchSeqs, cfg.SeqLen, false); err != nil {
				return DecoderEmbedderQLoRAReport{}, fmt.Errorf("step %d backward: %w", step+1, err)
			}
		}

		// Cosine decay with linear warmup.
		baseLR := float64(cfg.LearningRate)
		minLR := baseLR * 0.05
		var curLR float64
		if step < cfg.WarmupSteps {
			curLR = baseLR * float64(step+1) / float64(cfg.WarmupSteps)
		} else {
			denom := max(1, cfg.Steps-cfg.WarmupSteps)
			progress := float64(step+1-cfg.WarmupSteps) / float64(denom)
			curLR = minLR + 0.5*(baseLR-minLR)*(1.0+math.Cos(math.Pi*progress))
		}
		if err := eng.SetLearningRate(float32(curLR)); err != nil {
			return DecoderEmbedderQLoRAReport{}, err
		}
		if _, err := eng.StepOptimizer(1.0); err != nil {
			return DecoderEmbedderQLoRAReport{}, fmt.Errorf("step %d optimizer: %w", step+1, err)
		}

		if step == 0 || (step+1)%cfg.LogEvery == 0 || step+1 == cfg.Steps {
			fmt.Fprintf(os.Stderr, "[qlora] step %d/%d loss=%.4f lr=%.2e seqs=%d elapsed=%.1fs\n",
				step+1, cfg.Steps, stepLoss, curLR, len(seqs), time.Since(trainStart).Seconds())
		}

		if cfg.EvalEvery > 0 && len(evalPairs) > 0 && (step+1)%cfg.EvalEvery == 0 && step+1 < cfg.Steps {
			ev, err := evalQLoRAContrastive(ctx, eng, tok, trailing, padID, queryPrefix, evalPairs, cfg.MicroBatchSeqs, cfg.SeqLen, decCfg.HiddenSize, matDims)
			if err != nil {
				return DecoderEmbedderQLoRAReport{}, fmt.Errorf("eval step %d: %w", step+1, err)
			}
			snap := summarizeEvalMetrics(step+1, ev)
			evalHistory = append(evalHistory, snap)
			fmt.Fprintf(os.Stderr, "[qlora-eval] step %d/%d avg_r1=%.4f avg_mrr10=%.4f avg_margin=%.4f\n",
				step+1, cfg.Steps, snap.AvgRecallAt1, snap.AvgMRRAt10, snap.AvgCosineMargin)
			if snap.AvgMRRAt10 > bestMRR {
				bestMRR = snap.AvgMRRAt10
				bestStep = step + 1
				bestEval = ev
				bestWeights, err = eng.ExportLoRAF32()
				if err != nil {
					return DecoderEmbedderQLoRAReport{}, fmt.Errorf("snapshot best LoRA step %d: %w", step+1, err)
				}
			}
		}
	}

	var afterEval *DecoderEmbedderEvalMetrics
	var loraWeights map[string][]float32
	if len(evalPairs) > 0 {
		finalEval, err := evalQLoRAContrastive(ctx, eng, tok, trailing, padID, queryPrefix, evalPairs, cfg.MicroBatchSeqs, cfg.SeqLen, decCfg.HiddenSize, matDims)
		if err != nil {
			return DecoderEmbedderQLoRAReport{}, fmt.Errorf("eval after training: %w", err)
		}
		finalSnap := summarizeEvalMetrics(cfg.Steps, finalEval)
		evalHistory = append(evalHistory, finalSnap)
		fmt.Fprintf(os.Stderr, "[qlora-eval] step %d/%d avg_r1=%.4f avg_mrr10=%.4f avg_margin=%.4f\n",
			cfg.Steps, cfg.Steps, finalSnap.AvgRecallAt1, finalSnap.AvgMRRAt10, finalSnap.AvgCosineMargin)
		if cfg.EvalEvery > 0 && bestWeights != nil && finalSnap.AvgMRRAt10 < bestMRR {
			if err := eng.LoadLoRAF32(bestWeights); err != nil {
				return DecoderEmbedderQLoRAReport{}, fmt.Errorf("restore best LoRA step %d: %w", bestStep, err)
			}
			loraWeights = bestWeights
			afterEval = bestEval
		} else {
			bestStep = cfg.Steps
			bestMRR = finalSnap.AvgMRRAt10
			afterEval = finalEval
			loraWeights, err = eng.ExportLoRAF32()
			if err != nil {
				return DecoderEmbedderQLoRAReport{}, fmt.Errorf("export LoRA weights: %w", err)
			}
		}
	} else {
		bestStep = cfg.Steps
		loraWeights, err = eng.ExportLoRAF32()
		if err != nil {
			return DecoderEmbedderQLoRAReport{}, fmt.Errorf("export LoRA weights: %w", err)
		}
	}
	needleID := strings.TrimSpace(cfg.NeedleID)
	if needleID == "" {
		base := filepath.Base(cfg.OutNeedlePath)
		needleID = sanitizeNeedleID(strings.TrimSuffix(base, filepath.Ext(base)))
	}
	if needleID == "" {
		needleID = "embedder-qlora"
	}
	spec := NeedleSpec{
		ID:               needleID,
		Name:             needleID,
		BaseModel:        baseModelName,
		BaseGeometryHash: DecoderConfigGeometryHash(decCfg),
		Rank:             cfg.Rank,
		Alpha:            cfg.Alpha,
		Targets:          collectNeedleTargetsFromWeights(loraWeights),
		Metrics: NeedleMetrics{
			TrainSteps:  cfg.Steps,
			InitialLoss: float32(lossHistory[0]),
			FinalLoss:   float32(lossHistory[len(lossHistory)-1]),
			CreatedAt:   time.Now().UTC().Format(time.RFC3339),
		},
	}
	needlePkg, err := QuantizeNeedleFromF32(spec, loraWeights, cfg.LoRAFormat, defaultLinearWeightGroupSize)
	if err != nil {
		return DecoderEmbedderQLoRAReport{}, fmt.Errorf("QuantizeNeedleFromF32: %w", err)
	}
	if err := SaveNeedleFile(cfg.OutNeedlePath, needlePkg); err != nil {
		return DecoderEmbedderQLoRAReport{}, fmt.Errorf("SaveNeedleFile: %w", err)
	}
	needleSHA, _ := sha256FileHex(cfg.OutNeedlePath)

	var peftRep *PEFTExportReport
	if strings.TrimSpace(cfg.OutPEFTDir) != "" {
		rep, err := ExportNeedleToPEFT(needlePkg, cfg.OutPEFTDir, "bf16")
		if err != nil {
			return DecoderEmbedderQLoRAReport{}, fmt.Errorf("ExportNeedleToPEFT: %w", err)
		}
		peftRep = &rep
	}

	var minedPairs, minedCands int
	var minedMeanCos float64
	if strings.TrimSpace(cfg.MineHardNegsOutPath) != "" {
		minedPairs, minedCands, minedMeanCos, err = mineNeuralHardNegatives(
			ctx, eng, tok, trailing, padID, queryPrefix, trainPairs,
			cfg.MicroBatchSeqs, cfg.SeqLen, decCfg.HiddenSize,
			cfg.MineHardNegsK, cfg.MineHardNegsMargin, cfg.MineHardNegsOutPath,
		)
		if err != nil {
			return DecoderEmbedderQLoRAReport{}, err
		}
	}

	elapsed := time.Since(started).Seconds()
	return DecoderEmbedderQLoRAReport{
		Status:               "ok",
		BaseModelPath:        cfg.BaseModelPath,
		BaseModelName:        baseModelName,
		OutNeedlePath:        cfg.OutNeedlePath,
		OutPEFTDir:           cfg.OutPEFTDir,
		InitLoRAPath:         cfg.InitLoRAPath,
		NeedleID:             needleID,
		NeedleBytes:          needlePkg.FileBytes,
		NeedleSHA256:         needleSHA,
		Rank:                 cfg.Rank,
		Alpha:                cfg.Alpha,
		Targets:              cfg.Targets,
		LoRAFormat:           cfg.LoRAFormat,
		LoRAParams:           eng.LoRAParams(),
		Steps:                cfg.Steps,
		BatchPairs:           cfg.BatchPairs,
		MicroBatchSeqs:       cfg.MicroBatchSeqs,
		SeqLen:               cfg.SeqLen,
		MatryoshkaDims:       matDims,
		Temperature:          cfg.Temperature,
		InitialLoss:          lossHistory[0],
		FinalLoss:            lossHistory[len(lossHistory)-1],
		LossHistory:          lossHistory,
		EvalHistory:          evalHistory,
		BestEvalStep:         bestStep,
		BestEvalMRRAt10:      bestMRR,
		MinedHardNegsPath:    cfg.MineHardNegsOutPath,
		MinedPairs:           minedPairs,
		MinedCandidates:      minedCands,
		MinedMeanHardNegCos:  minedMeanCos,
		SlabWeightsBytes:     slabW,
		SlabCheckpointsBytes: slabC,
		SlabScratchBytes:     slabS,
		ElapsedSeconds:       elapsed,
		AvgStepSeconds:       elapsed / float64(cfg.Steps),
		BeforeEval:           beforeEval,
		AfterEval:            afterEval,
		PEFTReport:           peftRep,
	}, nil
}
