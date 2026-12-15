package omni

import (
	"archive/zip"
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
)

const (
	beirTopK                = 10
	beirBootstrapReplicates = 10000
	beirBootstrapSeed       = 1042
)

var beirBaseURL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/"

var beirArchives = map[string]string{
	"fiqa":       "32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02",
	"scifact":    "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165",
	"nfcorpus":   "efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b",
	"scidocs":    "96640201687767c9b1fcc5af7a80b90fb325b37fa25329c2586c25edcfa17ef1",
	"arguana":    "cfdf79adce27a401b3cd3ea267903134dbfab2c6afeb95d7fe5724a00bf7557b",
	"trec-covid": "120f42a7864d2214234537733c0d2c6684e42fdfafff2c5eacf98afca6656aa0",
}

var beirOrder = []string{"fiqa", "scifact", "nfcorpus", "scidocs", "arguana", "trec-covid"}

var nanoOrder = []string{
	"nanoclimatefever", "nanofever", "nanohotpotqa", "nanomsmarco",
	"nanonq", "nanoquoraretrieval", "nanodbpedia", "nanotouche2020",
}

var beirDiscounts = func() (d [beirTopK]float64) {
	for i := range d {
		d[i] = 1 / math.Log2(float64(i+2))
	}
	return d
}()

// EvalConfig holds model paths.
type EvalConfig struct {
	BasePath          string
	RetDistillPath    string
	RetBinaryPath     string
	InteractionsPath  string
	BEIRDir           string
	NanoDir           string
	OutDir            string
	DownloadBEIR      bool
}

// PairedDelta holds one comparison.
type PairedDelta struct {
	Macro float64    `json:"macro"`
	Delta float64    `json:"delta"`
	CI95  [2]float64 `json:"ci95"`
}

// EvalReport holds panel scores.
type EvalReport struct {
	BEIR   map[string]map[string]float64   `json:"beir"`
	Nano   map[string]map[string]float64   `json:"nano,omitempty"`
	Hybrid map[string]map[string]float64   `json:"hybrid"`
	Paired map[string]PairedDelta          `json:"paired"`
}

type beirTask struct {
	name       string
	maskSelf   bool
	docIDs     []string
	docTexts   []string
	docIndex   map[string]int
	queryIDs   []string
	queryTexts []string
	rel        map[string]map[string]float64
	ideal      []float64
	positives  []int
	selfRow    []int64
}

type beirVariantScores struct {
	ndcg   map[*beirTask][]float64
	recall map[*beirTask][]float64
}

type beirEmbedArm struct {
	name  string
	embed func(string) []float32
}

type beirHybridArm struct {
	name    string
	model   *Model
	bigrams bool
}

// EvalSuite runs evaluation.
func EvalSuite(ctx context.Context, cfg EvalConfig) (*EvalReport, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	base, err := beirLoadModel(cfg.BasePath)
	if err != nil {
		return nil, err
	}
	retDistill, err := beirLoadModel(cfg.RetDistillPath)
	if err != nil {
		return nil, err
	}
	retBinary, err := beirLoadModel(cfg.RetBinaryPath)
	if err != nil {
		return nil, err
	}
	interactions, err := beirLoadInteractions(cfg.InteractionsPath)
	if err != nil {
		return nil, err
	}
	if cfg.OutDir != "" {
		if err := os.MkdirAll(cfg.OutDir, 0o755); err != nil {
			return nil, err
		}
	}
	var embedArms []beirEmbedArm
	if base != nil {
		embedArms = append(embedArms,
			beirEmbedArm{name: "focus_raw", embed: base.Embed},
			beirEmbedArm{name: "focus_short", embed: base.EmbedShort},
		)
	}
	if retDistill != nil {
		embedArms = append(embedArms,
			beirEmbedArm{name: "retdistill_raw", embed: retDistill.Embed},
			beirEmbedArm{name: "retdistill_short", embed: retDistill.EmbedShort},
		)
	}
	if retBinary != nil {
		embedArms = append(embedArms, beirEmbedArm{name: "retbinary_short", embed: retBinary.EmbedShort})
	}
	if retDistill != nil {
		alphaWhole, alphaPairs := interactions.AlphaWhole, interactions.AlphaPairs
		embedArms = append(embedArms, beirEmbedArm{
			name:  "retdistill_interactions",
			embed: func(text string) []float32 { return retDistill.EmbedInteractions(text, alphaWhole, alphaPairs) },
		})
	}
	var hybridArms []beirHybridArm
	if base != nil {
		hybridArms = append(hybridArms, beirHybridArm{name: "focus_hybrid_words", model: base})
	}
	if retDistill != nil {
		hybridArms = append(hybridArms,
			beirHybridArm{name: "retdistill_hybrid_words", model: retDistill},
			beirHybridArm{name: "retdistill_hybrid_bigrams", model: retDistill, bigrams: true},
		)
	}
	if len(embedArms) == 0 && len(hybridArms) == 0 {
		return nil, fmt.Errorf("no models configured")
	}
	beirTasks, err := beirLoadBEIRTasks(ctx, cfg.BEIRDir, cfg.DownloadBEIR)
	if err != nil {
		return nil, err
	}
	var nanoTasks []*beirTask
	if cfg.NanoDir != "" {
		nanoTasks, err = beirLoadNanoTasks(cfg.NanoDir)
		if err != nil {
			return nil, err
		}
	}
	allTasks := make([]*beirTask, 0, len(beirTasks)+len(nanoTasks))
	allTasks = append(allTasks, beirTasks...)
	allTasks = append(allTasks, nanoTasks...)
	if len(allTasks) == 0 {
		return nil, fmt.Errorf("no evaluation tasks found")
	}
	report := &EvalReport{
		BEIR:   make(map[string]map[string]float64),
		Nano:   make(map[string]map[string]float64),
		Hybrid: make(map[string]map[string]float64),
		Paired: make(map[string]PairedDelta),
	}
	standaloneScores := make(map[string]*beirVariantScores, len(embedArms))
	for _, arm := range embedArms {
		standaloneScores[arm.name] = &beirVariantScores{
			ndcg:   make(map[*beirTask][]float64),
			recall: make(map[*beirTask][]float64),
		}
	}
	hybridScores := make(map[string]*beirVariantScores, len(hybridArms))
	for _, arm := range hybridArms {
		hybridScores[arm.name] = &beirVariantScores{
			ndcg:   make(map[*beirTask][]float64),
			recall: make(map[*beirTask][]float64),
		}
	}
	evaluate := func(panel string, task *beirTask) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		for _, arm := range embedArms {
			ndcg, recall, err := beirEvalStandalone(ctx, task, arm)
			if err != nil {
				return fmt.Errorf("%s %s: %w", arm.name, task.name, err)
			}
			dst := report.BEIR
			if panel == "nano" {
				dst = report.Nano
			}
			inner := dst[arm.name]
			if inner == nil {
				inner = make(map[string]float64)
				dst[arm.name] = inner
			}
			inner[task.name] = beirMean(ndcg)
			standaloneScores[arm.name].ndcg[task] = ndcg
			standaloneScores[arm.name].recall[task] = recall
		}
		for _, arm := range hybridArms {
			ndcg, recall, err := beirEvalHybrid(ctx, task, arm)
			if err != nil {
				return fmt.Errorf("%s %s: %w", arm.name, task.name, err)
			}
			inner := report.Hybrid[arm.name]
			if inner == nil {
				inner = make(map[string]float64)
				report.Hybrid[arm.name] = inner
			}
			inner[task.name] = beirMean(ndcg)
			hybridScores[arm.name].ndcg[task] = ndcg
			hybridScores[arm.name].recall[task] = recall
		}
		return nil
	}
	for _, task := range beirTasks {
		if err := evaluate("beir", task); err != nil {
			return nil, err
		}
	}
	for _, task := range nanoTasks {
		if err := evaluate("nano", task); err != nil {
			return nil, err
		}
	}
	standaloneNames := make([]string, 0, len(embedArms))
	for _, arm := range embedArms {
		standaloneNames = append(standaloneNames, arm.name)
	}
	hybridNames := make([]string, 0, len(hybridArms))
	for _, arm := range hybridArms {
		hybridNames = append(hybridNames, arm.name)
	}
	beirAddMacros(report.BEIR, standaloneNames, beirTasks, standaloneScores)
	if cfg.NanoDir != "" {
		beirAddMacros(report.Nano, standaloneNames, nanoTasks, standaloneScores)
	}
	beirAddMacros(report.Hybrid, hybridNames, allTasks, hybridScores)
	combinedScores := make(map[string]*beirVariantScores, len(standaloneScores)+len(hybridScores))
	for name, scores := range standaloneScores {
		combinedScores[name] = scores
	}
	for name, scores := range hybridScores {
		combinedScores[name] = scores
	}
	allNames := append(append([]string{}, standaloneNames...), hybridNames...)
	beirAddComparisons(report.Paired, allNames, standaloneNames, "focus_short", allTasks, combinedScores)
	beirAddComparisons(report.Paired, allNames, hybridNames, "focus_hybrid_words", allTasks, combinedScores)
	if cfg.OutDir != "" {
		if err := beirWriteJSON(filepath.Join(cfg.OutDir, "retdistill-beir.json"), report.BEIR); err != nil {
			return nil, err
		}
		if cfg.NanoDir != "" {
			if err := beirWriteJSON(filepath.Join(cfg.OutDir, "retdistill-nano.json"), report.Nano); err != nil {
				return nil, err
			}
		}
		if err := beirWriteJSON(filepath.Join(cfg.OutDir, "retdistill-hybrid.json"), report.Hybrid); err != nil {
			return nil, err
		}
	}
	return report, nil
}

func beirLoadModel(path string) (*Model, error) {
	if path == "" {
		return nil, nil
	}
	model, err := Load(path)
	if err != nil {
		return nil, fmt.Errorf("load %s: %w", path, err)
	}
	return model, nil
}

func beirLoadInteractions(path string) (InteractionConfig, error) {
	var cfg InteractionConfig
	if path == "" {
		return cfg, nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return cfg, err
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return cfg, fmt.Errorf("parse interactions %s: %w", path, err)
	}
	var wrapped struct {
		Interactions *InteractionConfig `json:"interactions"`
		Config       *InteractionConfig `json:"interaction_config"`
	}
	if err := json.Unmarshal(data, &wrapped); err != nil {
		return cfg, fmt.Errorf("parse interactions %s: %w", path, err)
	}
	if wrapped.Interactions != nil {
		cfg = *wrapped.Interactions
	} else if wrapped.Config != nil {
		cfg = *wrapped.Config
	}
	for _, value := range []float64{cfg.AlphaWhole, cfg.AlphaPairs, cfg.DevMRR10} {
		if math.IsNaN(value) || math.IsInf(value, 0) {
			return cfg, fmt.Errorf("nonfinite interaction value in %s", path)
		}
	}
	return cfg, nil
}

func beirWriteJSON(path string, value any) error {
	data, err := json.MarshalIndent(value, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	return os.WriteFile(path, data, 0o644)
}

func beirMean(values []float64) float64 {
	if len(values) == 0 {
		return 0
	}
	sum := 0.
	for _, value := range values {
		sum += value
	}
	return sum / float64(len(values))
}

func beirAddMacros(dst map[string]map[string]float64, names []string, tasks []*beirTask, scores map[string]*beirVariantScores) {
	if len(tasks) == 0 {
		return
	}
	for _, name := range names {
		variant, ok := scores[name]
		if !ok {
			continue
		}
		inner := dst[name]
		if inner == nil {
			inner = make(map[string]float64)
			dst[name] = inner
		}
		inner["ndcg@10"] = beirMacro(variant.ndcg, tasks)
		inner["recall@10"] = beirMacro(variant.recall, tasks)
	}
}

func beirMacro(perTask map[*beirTask][]float64, tasks []*beirTask) float64 {
	if len(tasks) == 0 {
		return 0
	}
	sum, count := 0., 0
	for _, task := range tasks {
		values, ok := perTask[task]
		if !ok || len(values) == 0 {
			continue
		}
		sum += beirMean(values)
		count++
	}
	if count == 0 {
		return 0
	}
	return sum / float64(count)
}

func beirAddComparisons(dst map[string]PairedDelta, variants, primary []string, reference string, tasks []*beirTask, scores map[string]*beirVariantScores) {
	referenceScores, ok := scores[reference]
	if !ok || referenceScores == nil {
		return
	}
	macros := make(map[string]float64, len(variants))
	for _, name := range variants {
		if variant, ok := scores[name]; ok && variant != nil {
			macros[name] = beirMacro(variant.ndcg, tasks)
		}
	}
	cis := beirBootstrapCIs(variants, reference, tasks, scores)
	primarySet := make(map[string]bool, len(primary))
	for _, name := range primary {
		primarySet[name] = true
	}
	for _, name := range variants {
		if name == reference {
			continue
		}
		ci, ok := cis[name]
		if !ok {
			continue
		}
		paired := PairedDelta{Macro: macros[name], Delta: macros[name] - macros[reference], CI95: ci}
		dst[name+"-vs-"+reference] = paired
		dst[name+"-"+reference] = paired
		if primarySet[name] {
			dst[name] = paired
		}
	}
}

func beirBootstrapCIs(variants []string, reference string, tasks []*beirTask, scores map[string]*beirVariantScores) map[string][2]float64 {
	out := make(map[string][2]float64)
	referenceScores, ok := scores[reference]
	if !ok || referenceScores == nil {
		return out
	}
	var others []string
	for _, name := range variants {
		if name != reference {
			if _, ok := scores[name]; ok {
				others = append(others, name)
			}
		}
	}
	if len(others) == 0 {
		return out
	}
	var usable []*beirTask
	for _, task := range tasks {
		refValues, ok := referenceScores.ndcg[task]
		if !ok || len(refValues) == 0 {
			continue
		}
		valid := true
		for _, name := range others {
			values, ok := scores[name].ndcg[task]
			if !ok || len(values) != len(refValues) {
				valid = false
				break
			}
		}
		if valid {
			usable = append(usable, task)
		}
	}
	if len(usable) == 0 {
		return out
	}
	totals := make([]float64, beirBootstrapReplicates*len(others))
	for taskIndex, task := range usable {
		refValues := referenceScores.ndcg[task]
		n := len(refValues)
		diffs := make([]float64, len(others)*n)
		for variantIndex, name := range others {
			values := scores[name].ndcg[task]
			for i, value := range values {
				diffs[variantIndex*n+i] = value - refValues[i]
			}
		}
		rng := rand.New(rand.NewPCG(beirBootstrapSeed, uint64(taskIndex+1)*0x9e3779b97f4a7c15))
		scale := 1 / float64(n*len(usable))
		for replicate := range beirBootstrapReplicates {
			base := replicate * len(others)
			for range n {
				idx := rng.IntN(n)
				for variantIndex := range others {
					totals[base+variantIndex] += diffs[variantIndex*n+idx] * scale
				}
			}
		}
	}
	for variantIndex, name := range others {
		column := make([]float64, beirBootstrapReplicates)
		for replicate := range beirBootstrapReplicates {
			column[replicate] = totals[replicate*len(others)+variantIndex]
		}
		slices.Sort(column)
		out[name] = [2]float64{beirQuantile(column, 0.025), beirQuantile(column, 0.975)}
	}
	return out
}

func beirQuantile(sorted []float64, q float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	position := q * float64(len(sorted)-1)
	lower := int(math.Floor(position))
	upper := int(math.Ceil(position))
	if lower == upper {
		return sorted[lower]
	}
	fraction := position - float64(lower)
	return sorted[lower]*(1-fraction) + sorted[upper]*fraction
}

func beirEvalStandalone(ctx context.Context, task *beirTask, arm beirEmbedArm) ([]float64, []float64, error) {
	docVecs := make([][]float32, len(task.docTexts))
	for i, text := range task.docTexts {
		if i%1024 == 0 {
			if err := ctx.Err(); err != nil {
				return nil, nil, err
			}
		}
		docVecs[i] = arm.embed(text)
	}
	queryVecs := make([][]float32, len(task.queryTexts))
	for i, text := range task.queryTexts {
		queryVecs[i] = arm.embed(text)
	}
	return beirScoreDense(task, queryVecs, docVecs)
}

func beirScoreDense(task *beirTask, queryVecs, docVecs [][]float32) ([]float64, []float64, error) {
	if len(queryVecs) != len(task.queryIDs) {
		return nil, nil, fmt.Errorf("query count mismatch")
	}
	if len(docVecs) == 0 || len(docVecs) != len(task.docIDs) {
		return nil, nil, fmt.Errorf("document count mismatch")
	}
	dim := len(docVecs[0])
	if dim == 0 {
		return nil, nil, fmt.Errorf("empty document vector")
	}
	for _, vector := range docVecs {
		if len(vector) != dim || !beirFinite32(vector) {
			return nil, nil, fmt.Errorf("invalid document vector")
		}
	}
	for _, vector := range queryVecs {
		if len(vector) != dim || !beirFinite32(vector) {
			return nil, nil, fmt.Errorf("invalid query vector")
		}
	}
	ndcg := make([]float64, len(queryVecs))
	recall := make([]float64, len(queryVecs))
	workers := runtime.GOMAXPROCS(0)
	if workers > len(queryVecs) {
		workers = len(queryVecs)
	}
	if workers < 1 {
		workers = 1
	}
	jobs := make(chan int, len(queryVecs))
	for i := range queryVecs {
		jobs <- i
	}
	close(jobs)
	errCh := make(chan error, workers)
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for qi := range jobs {
				query := queryVecs[qi]
				scores := make([]float64, len(docVecs))
				for di, doc := range docVecs {
					sum := 0.
					for k, value := range query {
						sum += float64(value) * float64(doc[k])
					}
					if math.IsNaN(sum) || math.IsInf(sum, 0) {
						errCh <- fmt.Errorf("nonfinite score")
						return
					}
					scores[di] = sum
				}
				if task.maskSelf && task.selfRow[qi] >= 0 {
					scores[task.selfRow[qi]] = math.Inf(-1)
				}
				top := beirTopRows(scores)
				valueNDCG, valueRecall := beirGainsNDCGRecall(task, qi, top)
				ndcg[qi] = valueNDCG
				recall[qi] = valueRecall
			}
		}()
	}
	wg.Wait()
	close(errCh)
	if err := <-errCh; err != nil {
		return nil, nil, err
	}
	return ndcg, recall, nil
}

func beirFinite32(vector []float32) bool {
	for _, value := range vector {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			return false
		}
	}
	return true
}

func beirWorseRow(a, b int, scores []float64) bool {
	if scores[a] != scores[b] {
		return scores[a] < scores[b]
	}
	return a > b
}

func beirTopRows(scores []float64) []int {
	k := min(beirTopK, len(scores))
	top := make([]int, 0, k)
	worst := 0
	refreshWorst := func() {
		worst = 0
		for i := 1; i < len(top); i++ {
			if beirWorseRow(top[i], top[worst], scores) {
				worst = i
			}
		}
	}
	for row, score := range scores {
		if len(top) < k {
			top = append(top, row)
			refreshWorst()
			continue
		}
		if k == 0 {
			break
		}
		if score > scores[top[worst]] {
			top[worst] = row
			refreshWorst()
		}
	}
	slices.SortFunc(top, func(a, b int) int {
		if scores[a] != scores[b] {
			if scores[a] < scores[b] {
				return 1
			}
			return -1
		}
		if a < b {
			return -1
		}
		if a > b {
			return 1
		}
		return 0
	})
	return top
}

func beirGainsNDCGRecall(task *beirTask, queryIndex int, rows []int) (float64, float64) {
	relRow := task.rel[task.queryIDs[queryIndex]]
	dcg, hits := 0., 0
	for rank, row := range rows {
		if rank >= beirTopK {
			break
		}
		gain := relRow[task.docIDs[row]]
		if gain > 0 {
			dcg += gain * beirDiscounts[rank]
			hits++
		}
	}
	return dcg / task.ideal[queryIndex], float64(hits) / float64(task.positives[queryIndex])
}

func beirScoreHits(task *beirTask, hits [][]Hit) ([]float64, []float64, error) {
	if len(hits) != len(task.queryIDs) {
		return nil, nil, fmt.Errorf("query count mismatch")
	}
	ndcg := make([]float64, len(hits))
	recall := make([]float64, len(hits))
	for qi, rowHits := range hits {
		relRow := task.rel[task.queryIDs[qi]]
		dcg, hitsCount, rank := 0., 0, 0
		for _, hit := range rowHits {
			if hit.Row < 0 || hit.Row >= int64(len(task.docIDs)) {
				return nil, nil, fmt.Errorf("hit row out of range")
			}
			if math.IsNaN(hit.Score) || math.IsInf(hit.Score, 0) {
				return nil, nil, fmt.Errorf("nonfinite hit score")
			}
			if task.maskSelf && task.selfRow[qi] >= 0 && hit.Row == task.selfRow[qi] {
				continue
			}
			if rank >= beirTopK {
				break
			}
			gain := relRow[task.docIDs[hit.Row]]
			if gain > 0 {
				dcg += gain * beirDiscounts[rank]
				hitsCount++
			}
			rank++
		}
		ndcg[qi] = dcg / task.ideal[qi]
		recall[qi] = float64(hitsCount) / float64(task.positives[qi])
	}
	return ndcg, recall, nil
}

func beirEvalHybrid(ctx context.Context, task *beirTask, arm beirHybridArm) ([]float64, []float64, error) {
	if arm.model == nil {
		return nil, nil, fmt.Errorf("missing hybrid model")
	}
	var buf bytes.Buffer
	docs := func(yield func(string, error) bool) {
		for _, text := range task.docTexts {
			if !yield(text, nil) {
				return
			}
		}
	}
	bigramCfg := HybridIndexConfig{BigramSlots: 8}
	var count int64
	var err error
	if arm.bigrams {
		count, err = arm.model.WriteHybridInteractionIndex(&buf, docs, bigramCfg)
	} else {
		count, err = arm.model.WriteHybridIndex(&buf, docs)
	}
	if err != nil {
		return nil, nil, err
	}
	if count != int64(len(task.docIDs)) {
		return nil, nil, fmt.Errorf("hybrid index count mismatch")
	}
	idx, err := arm.model.OpenIndex(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
	if err != nil {
		if !arm.bigrams {
			return nil, nil, err
		}
		idx = &Index{model: arm.model, src: bytes.NewReader(buf.Bytes()), count: count, hybrid: true}
	}
	hits := make([][]Hit, len(task.queryTexts))
	for i, text := range task.queryTexts {
		if err := ctx.Err(); err != nil {
			return nil, nil, err
		}
		fetch := beirTopK
		if task.maskSelf && task.selfRow[i] >= 0 && len(task.docIDs) > beirTopK {
			fetch++
		}
		if len(task.docIDs) < fetch {
			fetch = len(task.docIDs)
		}
		if fetch < 1 {
			return nil, nil, fmt.Errorf("empty corpus")
		}
		search := func(limit int) ([]Hit, error) {
			if arm.bigrams {
				return idx.SearchWithBigrams(text, limit, bigramCfg)
			}
			return idx.Search(text, limit)
		}
		found, err := search(fetch)
		if err != nil && fetch > beirTopK {
			found, err = search(beirTopK)
		}
		if err != nil {
			return nil, nil, err
		}
		hits[i] = found
	}
	return beirScoreHits(task, hits)
}

func beirMaskSelf(name string) bool {
	switch name {
	case "scidocs", "arguana", "trec-covid":
		return true
	default:
		return false
	}
}

func beirFileExists(path string) bool {
	info, err := os.Stat(path)
	return err == nil && !info.IsDir()
}

func beirFolderExists(dir, name string) bool {
	return beirFileExists(filepath.Join(dir, name, "corpus.jsonl"))
}

func beirTaskExists(dir, name string) bool {
	return beirFolderExists(dir, name) || beirFileExists(filepath.Join(dir, name+".zip"))
}

func beirSelectBEIRTasks(dir string, download bool) ([]string, error) {
	if dir == "" {
		return nil, nil
	}
	info, err := os.Stat(dir)
	if err != nil {
		if os.IsNotExist(err) && download {
			if err := os.MkdirAll(dir, 0o755); err != nil {
				return nil, err
			}
			return append([]string{}, beirOrder...), nil
		}
		return nil, err
	}
	if !info.IsDir() {
		return nil, fmt.Errorf("beir directory %s is not a directory", dir)
	}
	seen := make(map[string]bool)
	out := make([]string, 0, len(beirOrder))
	for _, name := range beirOrder {
		if download || beirTaskExists(dir, name) {
			out = append(out, name)
			seen[name] = true
		}
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	for _, entry := range entries {
		name := entry.Name()
		if entry.IsDir() {
			if !seen[name] && beirFileExists(filepath.Join(dir, name, "corpus.jsonl")) {
				out = append(out, name)
				seen[name] = true
			}
			continue
		}
		if strings.HasSuffix(name, ".zip") {
			base := strings.TrimSuffix(name, ".zip")
			if !seen[base] {
				out = append(out, base)
				seen[base] = true
			}
		}
	}
	if beirFileExists(filepath.Join(dir, "corpus.jsonl")) {
		base := filepath.Base(dir)
		if !seen[base] && !download {
			out = append(out, base)
		}
	}
	return out, nil
}

func beirSelectNanoTasks(dir string) ([]string, error) {
	if dir == "" {
		return nil, nil
	}
	info, err := os.Stat(dir)
	if err != nil {
		return nil, err
	}
	if !info.IsDir() {
		return nil, fmt.Errorf("nano directory %s is not a directory", dir)
	}
	seen := make(map[string]bool)
	out := make([]string, 0, len(nanoOrder))
	for _, name := range nanoOrder {
		if beirTaskExists(dir, name) {
			out = append(out, name)
			seen[name] = true
		}
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	for _, entry := range entries {
		name := entry.Name()
		if entry.IsDir() {
			if !seen[name] && beirFileExists(filepath.Join(dir, name, "corpus.jsonl")) {
				out = append(out, name)
				seen[name] = true
			}
			continue
		}
		if strings.HasSuffix(name, ".zip") {
			base := strings.TrimSuffix(name, ".zip")
			if !seen[base] {
				out = append(out, base)
				seen[base] = true
			}
		}
	}
	if beirFileExists(filepath.Join(dir, "corpus.jsonl")) {
		base := filepath.Base(dir)
		if !seen[base] {
			out = append(out, base)
		}
	}
	return out, nil
}

func beirLoadBEIRTasks(ctx context.Context, dir string, download bool) ([]*beirTask, error) {
	names, err := beirSelectBEIRTasks(dir, download)
	if err != nil {
		return nil, err
	}
	tasks := make([]*beirTask, 0, len(names))
	for _, name := range names {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		task, err := beirLoadBEIRTask(ctx, dir, name, download)
		if err != nil {
			return nil, err
		}
		tasks = append(tasks, task)
	}
	return tasks, nil
}

func beirLoadNanoTasks(dir string) ([]*beirTask, error) {
	names, err := beirSelectNanoTasks(dir)
	if err != nil {
		return nil, err
	}
	tasks := make([]*beirTask, 0, len(names))
	for _, name := range names {
		task, err := beirLoadNanoTask(dir, name)
		if err != nil {
			return nil, err
		}
		tasks = append(tasks, task)
	}
	return tasks, nil
}

func beirLoadBEIRTask(ctx context.Context, dir, name string, download bool) (*beirTask, error) {
	maskSelf := beirMaskSelf(name)
	folder := filepath.Join(dir, name)
	if !beirFileExists(filepath.Join(folder, "corpus.jsonl")) && filepath.Base(dir) == name && beirFileExists(filepath.Join(dir, "corpus.jsonl")) {
		folder = dir
	}
	if beirFileExists(filepath.Join(folder, "corpus.jsonl")) {
		return beirLoadFolder(folder, name, maskSelf)
	}
	archive := filepath.Join(dir, name+".zip")
	if beirFileExists(archive) {
		return beirLoadZip(archive, name, maskSelf)
	}
	if download {
		archive, err := beirDownloadArchive(ctx, dir, name)
		if err != nil {
			return nil, err
		}
		return beirLoadZip(archive, name, maskSelf)
	}
	return nil, fmt.Errorf("beir task %q not found in %s", name, dir)
}

func beirLoadNanoTask(dir, name string) (*beirTask, error) {
	folder := filepath.Join(dir, name)
	if !beirFileExists(filepath.Join(folder, "corpus.jsonl")) && filepath.Base(dir) == name && beirFileExists(filepath.Join(dir, "corpus.jsonl")) {
		folder = dir
	}
	if beirFileExists(filepath.Join(folder, "corpus.jsonl")) {
		return beirLoadFolder(folder, name, true)
	}
	archive := filepath.Join(dir, name+".zip")
	if beirFileExists(archive) {
		return beirLoadZip(archive, name, true)
	}
	return nil, fmt.Errorf("nano task %q not found in %s", name, dir)
}

func beirSHA256File(path string) (string, error) {
	file, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer file.Close()
	hasher := sha256.New()
	if _, err := io.Copy(hasher, file); err != nil {
		return "", err
	}
	return hex.EncodeToString(hasher.Sum(nil)), nil
}

func beirVerifyArchive(path, name string) error {
	expected, ok := beirArchives[name]
	if !ok {
		return nil
	}
	got, err := beirSHA256File(path)
	if err != nil {
		return err
	}
	if got != expected {
		return fmt.Errorf("corrupt archive %s: sha256 mismatch", name)
	}
	return nil
}

func beirDownloadArchive(ctx context.Context, dir, name string) (string, error) {
	expected, ok := beirArchives[name]
	if !ok {
		return "", fmt.Errorf("unknown beir archive %q", name)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	url := strings.TrimSuffix(beirBaseURL, "/") + "/" + name + ".zip"
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return "", err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("download %s: %s", name, resp.Status)
	}
	tmp, err := os.CreateTemp(dir, "."+name+"-*.tmp")
	if err != nil {
		return "", err
	}
	tmpName := tmp.Name()
	cleanup := func() { _ = os.Remove(tmpName) }
	hasher := sha256.New()
	if _, err := io.Copy(io.MultiWriter(tmp, hasher), resp.Body); err != nil {
		_ = tmp.Close()
		cleanup()
		return "", err
	}
	if err := tmp.Close(); err != nil {
		cleanup()
		return "", err
	}
	if got := hex.EncodeToString(hasher.Sum(nil)); got != expected {
		cleanup()
		return "", fmt.Errorf("bad archive %s: sha256 mismatch", name)
	}
	archive := filepath.Join(dir, name+".zip")
	if err := os.Rename(tmpName, archive); err != nil {
		cleanup()
		return "", err
	}
	return archive, nil
}

func beirLoadZip(path, name string, maskSelf bool) (*beirTask, error) {
	if err := beirVerifyArchive(path, name); err != nil {
		return nil, err
	}
	reader, err := zip.OpenReader(path)
	if err != nil {
		return nil, err
	}
	defer reader.Close()
	members := make(map[string]*zip.File, len(reader.File))
	for _, file := range reader.File {
		if !file.FileInfo().IsDir() {
			members[file.Name] = file
		}
	}
	find := func(candidates ...string) (*zip.File, error) {
		for _, candidate := range candidates {
			if file, ok := members[candidate]; ok {
				return file, nil
			}
		}
		return nil, fmt.Errorf("beir archive %s missing %s", name, candidates[0])
	}
	corpusFile, err := find(name+"/corpus.jsonl", "corpus.jsonl")
	if err != nil {
		return nil, err
	}
	queryFile, err := find(name+"/queries.jsonl", "queries.jsonl")
	if err != nil {
		return nil, err
	}
	qrelFile, err := find(name+"/qrels/test.tsv", "qrels/test.tsv", name+"/qrels.tsv", "qrels.tsv")
	if err != nil {
		return nil, err
	}
	corpusReader, err := corpusFile.Open()
	if err != nil {
		return nil, err
	}
	docIDs, docTexts, parseErr := beirParseCorpus(corpusReader)
	closeErr := corpusReader.Close()
	if parseErr != nil {
		return nil, parseErr
	}
	if closeErr != nil {
		return nil, closeErr
	}
	queryReader, err := queryFile.Open()
	if err != nil {
		return nil, err
	}
	queryTextsByID, parseErr := beirParseQueries(queryReader)
	closeErr = queryReader.Close()
	if parseErr != nil {
		return nil, parseErr
	}
	if closeErr != nil {
		return nil, closeErr
	}
	qrelReader, err := qrelFile.Open()
	if err != nil {
		return nil, err
	}
	rel, parseErr := beirParseQrels(qrelReader)
	closeErr = qrelReader.Close()
	if parseErr != nil {
		return nil, parseErr
	}
	if closeErr != nil {
		return nil, closeErr
	}
	return beirBuildTask(name, maskSelf, docIDs, docTexts, queryTextsByID, rel)
}

func beirLoadFolder(dir, name string, maskSelf bool) (*beirTask, error) {
	corpusPath := filepath.Join(dir, "corpus.jsonl")
	corpusFile, err := os.Open(corpusPath)
	if err != nil {
		return nil, err
	}
	docIDs, docTexts, parseErr := beirParseCorpus(corpusFile)
	closeErr := corpusFile.Close()
	if parseErr != nil {
		return nil, parseErr
	}
	if closeErr != nil {
		return nil, closeErr
	}
	queryPath := filepath.Join(dir, "queries.jsonl")
	queryFile, err := os.Open(queryPath)
	if err != nil {
		return nil, err
	}
	queryTextsByID, parseErr := beirParseQueries(queryFile)
	closeErr = queryFile.Close()
	if parseErr != nil {
		return nil, parseErr
	}
	if closeErr != nil {
		return nil, closeErr
	}
	qrelPath := filepath.Join(dir, "qrels", "test.tsv")
	if !beirFileExists(qrelPath) {
		qrelPath = filepath.Join(dir, "qrels.tsv")
	}
	qrelFile, err := os.Open(qrelPath)
	if err != nil {
		return nil, err
	}
	rel, parseErr := beirParseQrels(qrelFile)
	closeErr = qrelFile.Close()
	if parseErr != nil {
		return nil, parseErr
	}
	if closeErr != nil {
		return nil, closeErr
	}
	return beirBuildTask(name, maskSelf, docIDs, docTexts, queryTextsByID, rel)
}

func beirForEachLine(reader io.Reader, fn func(string) error) error {
	buffered := bufio.NewReaderSize(reader, 64<<10)
	for {
		line, err := buffered.ReadString('\n')
		if line != "" {
			if fnErr := fn(strings.TrimRight(line, "\r\n")); fnErr != nil {
				return fnErr
			}
		}
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
	}
}

func beirRecordID(id, alt json.RawMessage) (string, error) {
	raw := id
	if len(raw) == 0 {
		raw = alt
	}
	if len(raw) == 0 {
		return "", fmt.Errorf("missing record id")
	}
	text := strings.TrimSpace(string(raw))
	if strings.HasPrefix(text, "\"") {
		var value string
		if err := json.Unmarshal(raw, &value); err != nil {
			return "", err
		}
		return value, nil
	}
	return text, nil
}

func beirRecordText(text, body, contents *string) string {
	if text != nil {
		return *text
	}
	if body != nil {
		return *body
	}
	if contents != nil {
		return *contents
	}
	return ""
}

func beirParseCorpus(reader io.Reader) ([]string, []string, error) {
	var ids, texts []string
	index := make(map[string]int)
	err := beirForEachLine(reader, func(line string) error {
		if strings.TrimSpace(line) == "" {
			return nil
		}
		var record struct {
			ID       json.RawMessage `json:"_id"`
			AltID    json.RawMessage `json:"id"`
			Title    *string         `json:"title"`
			Text     *string         `json:"text"`
			Body     *string         `json:"body"`
			Contents *string         `json:"contents"`
		}
		if err := json.Unmarshal([]byte(line), &record); err != nil {
			return err
		}
		id, err := beirRecordID(record.ID, record.AltID)
		if err != nil {
			return err
		}
		title := ""
		if record.Title != nil {
			title = *record.Title
		}
		text := strings.TrimSpace(beirRecordText(record.Text, record.Body, record.Contents))
		docText := strings.TrimSpace(title + " " + text)
		if existing, ok := index[id]; ok {
			texts[existing] = docText
			return nil
		}
		index[id] = len(ids)
		ids = append(ids, id)
		texts = append(texts, docText)
		return nil
	})
	if err != nil {
		return nil, nil, err
	}
	return ids, texts, nil
}

func beirParseQueries(reader io.Reader) (map[string]string, error) {
	queries := make(map[string]string)
	err := beirForEachLine(reader, func(line string) error {
		if strings.TrimSpace(line) == "" {
			return nil
		}
		var record struct {
			ID       json.RawMessage `json:"_id"`
			AltID    json.RawMessage `json:"id"`
			Text     *string         `json:"text"`
			Body     *string         `json:"body"`
			Contents *string         `json:"contents"`
		}
		if err := json.Unmarshal([]byte(line), &record); err != nil {
			return err
		}
		id, err := beirRecordID(record.ID, record.AltID)
		if err != nil {
			return err
		}
		queries[id] = beirRecordText(record.Text, record.Body, record.Contents)
		return nil
	})
	if err != nil {
		return nil, err
	}
	return queries, nil
}

func beirParseQrels(reader io.Reader) (map[string]map[string]float64, error) {
	rel := make(map[string]map[string]float64)
	first := true
	err := beirForEachLine(reader, func(line string) error {
		if strings.TrimSpace(line) == "" {
			return nil
		}
		parts := strings.Split(line, "\t")
		if len(parts) < 3 {
			parts = strings.Fields(line)
		}
		if len(parts) < 3 {
			if first {
				first = false
				return nil
			}
			return fmt.Errorf("malformed qrel line %q", line)
		}
		gradeText := strings.TrimSpace(parts[2])
		if first {
			first = false
			if _, err := strconv.ParseFloat(gradeText, 64); err != nil {
				return nil
			}
		}
		grade, err := strconv.ParseFloat(gradeText, 64)
		if err != nil {
			return fmt.Errorf("malformed qrel grade %q", gradeText)
		}
		if grade <= 0 {
			return nil
		}
		queryID := strings.TrimSpace(parts[0])
		docID := strings.TrimSpace(parts[1])
		if rel[queryID] == nil {
			rel[queryID] = make(map[string]float64)
		}
		rel[queryID][docID] = grade
		return nil
	})
	if err != nil {
		return nil, err
	}
	return rel, nil
}

func beirBuildTask(name string, maskSelf bool, docIDs, docTexts []string, queryTextsByID map[string]string, rel map[string]map[string]float64) (*beirTask, error) {
	if len(docIDs) == 0 {
		return nil, fmt.Errorf("empty corpus in %s", name)
	}
	if len(docIDs) != len(docTexts) {
		return nil, fmt.Errorf("corpus mismatch in %s", name)
	}
	if len(rel) == 0 {
		return nil, fmt.Errorf("empty qrels in %s", name)
	}
	docIndex := make(map[string]int, len(docIDs))
	for i, id := range docIDs {
		docIndex[id] = i
	}
	queryIDs := make([]string, 0, len(rel))
	for queryID := range rel {
		queryIDs = append(queryIDs, queryID)
	}
	slices.Sort(queryIDs)
	task := &beirTask{
		name:       name,
		maskSelf:   maskSelf,
		docIDs:     docIDs,
		docTexts:   docTexts,
		docIndex:   docIndex,
		queryIDs:   queryIDs,
		queryTexts: make([]string, len(queryIDs)),
		rel:        rel,
		ideal:      make([]float64, len(queryIDs)),
		positives:  make([]int, len(queryIDs)),
		selfRow:    make([]int64, len(queryIDs)),
	}
	for i, queryID := range queryIDs {
		task.queryTexts[i] = queryTextsByID[queryID]
		row := rel[queryID]
		task.positives[i] = len(row)
		grades := make([]float64, 0, len(row))
		for _, grade := range row {
			grades = append(grades, grade)
		}
		slices.SortFunc(grades, func(a, b float64) int {
			if a > b {
				return -1
			}
			if a < b {
				return 1
			}
			return 0
		})
		ideal := 0.
		for rank, grade := range grades {
			if rank >= beirTopK {
				break
			}
			ideal += grade * beirDiscounts[rank]
		}
		if !(ideal > 0) {
			return nil, fmt.Errorf("empty relevance in %s", name)
		}
		task.ideal[i] = ideal
		if docRow, ok := docIndex[queryID]; ok {
			task.selfRow[i] = int64(docRow)
		} else {
			task.selfRow[i] = -1
		}
	}
	return task, nil
}
