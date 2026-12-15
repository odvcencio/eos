package omni

import (
	"bufio"
	"cmp"
	"container/heap"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"iter"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
)

// HybridIndexConfig sets bigram slots.
type HybridIndexConfig struct {
	BigramSlots int `json:"bigram_slots"`
}

func (c HybridIndexConfig) dsSlots() int {
	return min(16, max(0, c.BigramSlots))
}

func dsNormalize64(x []float64) float64 {
	norm := 0.
	for _, v := range x {
		norm += v * v
	}
	if norm <= 0 || math.IsNaN(norm) {
		for i := range x {
			x[i] = 0
		}
		return 0
	}
	norm = math.Sqrt(norm)
	for i := range x {
		x[i] /= norm
	}
	return norm
}

func dsTo32(x []float64) []float32 {
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = float32(v)
	}
	return out
}

func (m *Model) dsEmbedIDs(ids []int) []float32 {
	if m == nil {
		return make([]float32, 512)
	}
	if m.order != nil {
		return m.ordered(ids)
	}
	out := make([]float32, m.width)
	if m.width <= 0 || m.bits <= 0 {
		return out
	}
	plane := m.width / 8
	stride := m.bits * plane
	mid := (1 << m.bits) - 1
	for _, id := range ids {
		if id < 0 || id >= len(m.scales) || m.scales[id] == 0 {
			continue
		}
		if (id+1)*stride > len(m.packed) {
			continue
		}
		scale := m.scales[id]
		row := m.packed[id*stride : (id+1)*stride]
		for i := 0; i < plane; i++ {
			a, b, c := row[i], byte(0), byte(0)
			if m.bits > 1 {
				b = row[i+plane]
			}
			if m.bits > 2 {
				c = row[i+2*plane]
			}
			for d := 0; d < 8; d++ {
				v := int((a & 1) | ((b & 1) << 1) | ((c & 1) << 2))
				out[i*8+d] += float32(2*v-mid) * scale
				a >>= 1
				b >>= 1
				c >>= 1
			}
		}
	}
	var sum float64
	for _, x := range out {
		sum += float64(x) * float64(x)
	}
	if sum > 0 {
		s := float32(1 / math.Sqrt(sum))
		for i := range out {
			out[i] *= s
		}
	}
	return out
}

// EmbedShort blends segment embeddings.
func (m *Model) EmbedShort(text string) []float32 {
	if m == nil {
		return make([]float32, 512)
	}
	ids := m.Tokenize(text)
	dim := 512
	if m.width > 0 {
		dim = m.width
	}
	if m.order != nil {
		dim = 512
	}
	if len(ids) == 0 {
		return make([]float32, dim)
	}
	base := m.Embed(text)
	if len(base) == 0 {
		base = make([]float32, dim)
	}
	vShort := make([]float64, len(base))
	const size = 48
	for segIdx, start := 0, 0; start < len(ids); segIdx, start = segIdx+1, start+size {
		end := min(len(ids), start+size)
		seg := m.dsEmbedIDs(ids[start:end])
		seg64 := make([]float64, len(seg))
		for i, v := range seg {
			seg64[i] = float64(v)
		}
		dsNormalize64(seg64)
		w := math.Sqrt(float64(end-start)) / math.Pow(1+float64(segIdx), 0.6)
		for i := range vShort {
			if i < len(seg64) {
				vShort[i] += w * seg64[i]
			}
		}
	}
	dsNormalize64(vShort)
	taper := min(1., max(0., (float64(len(ids))-64)/96))
	out := make([]float64, len(base))
	for i, v := range base {
		fv := float64(v)
		out[i] = fv + taper*(vShort[i]-fv)
	}
	dsNormalize64(out)
	return dsTo32(out)
}

func (m *Model) dsContinuation(id int) bool {
	if m == nil {
		return false
	}
	if m.order != nil && id >= 0 && id < len(m.order.continuation) {
		return m.order.continuation[id]
	}
	for tok, mid := range m.vocab {
		if mid == id {
			return strings.HasPrefix(tok, "##")
		}
	}
	return false
}

func (m *Model) dsTokenWeights(ids []int) []float64 {
	out := make([]float64, len(ids))
	if m == nil || len(ids) == 0 {
		return out
	}
	scaleAt := func(id int) float64 {
		if id < 0 || id >= len(m.scales) {
			return 0
		}
		return float64(m.scales[id])
	}
	if m.order == nil {
		for i, id := range ids {
			out[i] = scaleAt(id)
		}
		return out
	}
	p := m.order
	n := len(ids)
	freq := make(map[int]int, min(n, 64))
	for _, id := range ids {
		freq[id]++
	}
	ramp := min(1., max(0., (float64(n)-8)/24))
	u := float64(n) / p.tfLength
	tf := 1 / (1 + u*u)
	var cosine map[int]float64
	var length, lead float64
	if p.idf != nil {
		cosine = m.coherence(freq)
		length = min(math.Log2(float64(n)), 10)/5 - 1
		lead = min(1., max(0., float64(n-5)/15))
	}
	sim := 0.
	for i, id := range ids {
		s := scaleAt(id)
		z := float64(n-1-2*i) / float64(max(1, n-1))
		rep := 1/math.Sqrt(float64(freq[id])) - 1
		weight := s * (1 + p.repeat*tf*rep + p.front*z*ramp)
		if p.mix != 0 {
			x := [20]float64{z, z * ramp, 0, tf, rep, p.relativeAt(id), 0, 0, 0, 0, sim, 0}
			if i < 16 {
				x[2] = ramp
			}
			if m.dsContinuation(id) {
				x[6] = 1
			}
			if i > 0 {
				x[8] = p.relativeAt(ids[i-1])
			}
			if i+1 < n {
				next := ids[i+1]
				if m.dsContinuation(next) {
					x[7] = 1
				}
				x[9] = p.relativeAt(next)
				row, nextRow := m.signs(id), m.signs(next)
				x[11] = agreement(&row, &nextRow)
			}
			sim = x[11]
			if p.idf != nil {
				x[12] = cosine[id] * 3
				x[13] = p.idfAt(id)
				if i > 0 {
					x[14] += .5 * p.idfAt(ids[i-1])
				}
				if i+1 < n {
					x[14] += .5 * p.idfAt(ids[i+1])
				}
				x[15] = length
				if i < 5 {
					x[16] = lead
				}
				if id >= 0 && id < len(p.kind) {
					copy(x[17:], p.kind[id][:])
				}
			}
			weight *= p.adjust(&x)
		}
		out[i] = weight
	}
	return out
}

func (p *orderPool) relativeAt(id int) float64 {
	if p == nil || id < 0 || id >= len(p.relative) {
		return 0
	}
	return p.relative[id]
}

func (p *orderPool) idfAt(id int) float64 {
	if p == nil || id < 0 || id >= len(p.idf) {
		return 0
	}
	return p.idf[id]
}

type interactionWordSpan struct {
	code         uint32
	weight       float64
	hybridWeight float64
	hash         uint16
}

func (m *Model) dsWordSpans(ids []int, weights []float64) []interactionWordSpan {
	var spans []interactionWordSpan
	var code uint32
	var energy, rarity float64
	var length int
	flush := func() {
		if length == 0 {
			return
		}
		mean := rarity / float64(length)
		root := math.Sqrt(energy)
		sp := interactionWordSpan{code: code}
		if energy > 0 {
			sp.weight = root * (1 + .5*mean)
			sp.hybridWeight = root * (1 + .6*mean)
			sp.hash = uint16(1 + mix32(code)%65535)
		}
		spans = append(spans, sp)
		code, energy, rarity, length = 0, 0, 0, 0
	}
	for i, id := range ids {
		if i == 0 || !m.dsContinuation(id) {
			flush()
		}
		length++
		code += mix32(uint32(id) ^ (uint32(length) * 0x9e3779b1))
		w := 0.
		if i < len(weights) {
			w = weights[i]
		}
		energy += w * w
		if m != nil && m.order != nil {
			rarity += m.order.idfAt(id)
		}
	}
	flush()
	return spans
}

func dsAddSketch(dst []float64, code uint32, weight float64) {
	if weight == 0 {
		return
	}
	for lane := 0; lane < 16; lane++ {
		v := mix32(code + uint32(lane+1)*0x9e3779b1)
		for bit := 0; bit < 32; bit++ {
			s := -1.
			if v>>uint(bit)&1 != 0 {
				s = 1
			}
			dst[lane*32+bit] += weight * s
		}
	}
}

func (m *Model) dsInteractionVecs(ids []int) (whole, pairs []float64) {
	whole = make([]float64, 512)
	pairs = make([]float64, 512)
	if m == nil || len(ids) == 0 {
		return whole, pairs
	}
	spans := m.dsWordSpans(ids, m.dsTokenWeights(ids))
	for _, sp := range spans {
		dsAddSketch(whole, sp.code, sp.weight)
	}
	for i := 0; i+1 < len(spans); i++ {
		a, b := spans[i], spans[i+1]
		pw := math.Sqrt(max(0, a.weight) * max(0, b.weight))
		code := mix32(a.code ^ mix32(b.code+4099))
		dsAddSketch(pairs, code, pw)
	}
	dsNormalize64(whole)
	dsNormalize64(pairs)
	return whole, pairs
}

// EmbedInteractions adds sketch embeddings.
func (m *Model) EmbedInteractions(text string, alphaWhole, alphaPairs float64) []float32 {
	base := m.EmbedShort(text)
	if m == nil || len(base) != 512 {
		return base
	}
	whole, pairs := m.dsInteractionVecs(m.Tokenize(text))
	out := make([]float64, 512)
	for i := range out {
		out[i] = float64(base[i]) + alphaWhole*whole[i] + alphaPairs*pairs[i]
	}
	dsNormalize64(out)
	return dsTo32(out)
}

type dsWeightedHash struct {
	hash   uint16
	weight float64
}

func dsSortedWeightedHashes(weights map[uint16]float64) []dsWeightedHash {
	out := make([]dsWeightedHash, 0, len(weights))
	for h, w := range weights {
		out = append(out, dsWeightedHash{h, w})
	}
	slices.SortFunc(out, func(a, b dsWeightedHash) int {
		if d := cmp.Compare(b.weight, a.weight); d != 0 {
			return d
		}
		return cmp.Compare(a.hash, b.hash)
	})
	return out
}

func dsSelectWordPair(words, pairs []dsWeightedHash, slots int) ([]dsWeightedHash, []dsWeightedHash) {
	slots = min(16, max(0, slots))
	wordLimit := termSlots - slots
	selWords := words[:min(wordLimit, len(words))]
	selPairs := pairs[:min(slots, len(pairs))]
	wi, pi := len(selWords), len(selPairs)
	for len(selWords)+len(selPairs) < termSlots {
		if wi < len(words) {
			selWords = append(selWords, words[wi])
			wi++
		} else if slots > 0 && pi < len(pairs) {
			selPairs = append(selPairs, pairs[pi])
			pi++
		} else {
			break
		}
	}
	return selWords, selPairs
}

func (m *Model) dsWordPairMaps(ids []int) (map[uint16]float64, map[uint16]float64) {
	wordWeights := make(map[uint16]float64)
	pairWeights := make(map[uint16]float64)
	if m == nil || len(ids) == 0 {
		return wordWeights, pairWeights
	}
	spans := m.dsWordSpans(ids, m.dsTokenWeights(ids))
	for _, sp := range spans {
		if sp.hash != 0 && sp.hybridWeight > 0 {
			wordWeights[sp.hash] += sp.hybridWeight
		}
	}
	for i := 0; i+1 < len(spans); i++ {
		a, b := spans[i], spans[i+1]
		pw := math.Sqrt(max(0, a.weight) * max(0, b.weight))
		if pw <= 0 {
			continue
		}
		code := mix32(a.code ^ mix32(b.code+4099))
		h := uint16(1 + code%65535)
		pairWeights[h] += pw
	}
	return wordWeights, pairWeights
}

func (m *Model) dsHybridInteractionRow(dst []byte, text string, slots int) {
	ids := m.Tokenize(text)
	vec := m.dsEmbedIDs(ids)
	quantize3(dst[:vectorBytes], vec)
	clear(dst[vectorBytes:])
	wordWeights, pairWeights := m.dsWordPairMaps(ids)
	words := dsSortedWeightedHashes(wordWeights)
	pairs := dsSortedWeightedHashes(pairWeights)
	selWords, selPairs := dsSelectWordPair(words, pairs, slots)
	seen := make(map[uint16]bool, termSlots)
	var hashes []uint16
	for _, list := range [][]dsWeightedHash{selWords, selPairs} {
		for _, e := range list {
			if e.hash != 0 && !seen[e.hash] {
				seen[e.hash] = true
				hashes = append(hashes, e.hash)
			}
		}
	}
	slices.Sort(hashes)
	for i, h := range hashes[:min(termSlots, len(hashes))] {
		binary.LittleEndian.PutUint16(dst[vectorBytes+2*i:], h)
	}
}

func (m *Model) dsInteractionTerms(text string, slots int) []term {
	wordWeights, pairWeights := m.dsWordPairMaps(m.Tokenize(text))
	words := dsSortedWeightedHashes(wordWeights)
	pairs := dsSortedWeightedHashes(pairWeights)
	selWords, selPairs := dsSelectWordPair(words, pairs, slots)
	combined := make(map[uint16]float64)
	for _, list := range [][]dsWeightedHash{selWords, selPairs} {
		for _, e := range list {
			combined[e.hash] += e.weight
		}
	}
	out := make([]term, 0, len(combined))
	sum := 0.
	for h, w := range combined {
		out = append(out, term{h, w})
		sum += w
	}
	if sum > 0 {
		for i := range out {
			out[i].weight /= sum
		}
	}
	slices.SortFunc(out, func(a, b term) int { return cmp.Compare(a.hash, b.hash) })
	return out
}

// WriteHybridInteractionIndex writes interaction index.
func (m *Model) WriteHybridInteractionIndex(w io.Writer, docs iter.Seq2[string, error], cfg HybridIndexConfig) (int64, error) {
	if m == nil || !m.supportsHybrid() {
		return 0, fmt.Errorf("hybrid interaction indexing requires a Focus-family model")
	}
	if w == nil || docs == nil {
		return 0, fmt.Errorf("invalid hybrid interaction index inputs")
	}
	slots := cfg.dsSlots()
	dst := bufio.NewWriterSize(w, 64<<10)
	sum := sha256.New()
	checked := io.MultiWriter(dst, sum)
	if _, err := checked.Write(m.indexHeader(true)); err != nil {
		return 0, err
	}
	row := make([]byte, 256)
	var count int64
	for text, err := range docs {
		if err != nil {
			return count, err
		}
		m.dsHybridInteractionRow(row, text, slots)
		if _, err := checked.Write(row); err != nil {
			return count, err
		}
		count++
	}
	if _, err := dst.Write(sum.Sum(nil)); err != nil {
		return count, err
	}
	return count, dst.Flush()
}

// SearchWithBigrams ranks hybrid candidates.
func (idx *Index) SearchWithBigrams(text string, k int, cfg HybridIndexConfig) ([]Hit, error) {
	if idx == nil || idx.model == nil || k <= 0 {
		return nil, fmt.Errorf("invalid index or top count")
	}
	if !idx.hybrid {
		return idx.Search(text, k)
	}
	if k > shortlist {
		return nil, fmt.Errorf("hybrid search supports at most %d hits", shortlist)
	}
	q := idx.model.Embed(text)
	terms := idx.model.dsInteractionTerms(text, cfg.dsSlots())
	tags := make(map[int64][64]byte, shortlist)
	width := len(q) / 2
	src := bufio.NewReaderSize(io.NewSectionReader(idx.src, indexHeaderSize, idx.count*int64(width)), 64<<10)
	best := make(hits, 0, min(int64(shortlist), idx.count, 1024))
	row := make([]byte, width)
	for i := int64(0); i < idx.count; i++ {
		if _, err := io.ReadFull(src, row); err != nil {
			return nil, err
		}
		h := Hit{Row: i, Score: score3(q, row)}
		if len(best) == shortlist && rankHit(h, best[0]) >= 0 {
			continue
		}
		if len(best) == shortlist {
			delete(tags, best[0].Row)
		}
		tags[i] = [64]byte(row[vectorBytes:])
		if len(best) < shortlist {
			best = append(best, h)
			if len(best) == shortlist {
				heap.Init(&best)
			}
		} else {
			best[0] = h
			heap.Fix(&best, 0)
		}
	}
	for i := range best {
		h := tags[best[i].Row]
		best[i].Score += bonus * overlap(terms, h[:])
	}
	slices.SortFunc(best, rankHit)
	return best[:min(k, len(best))], nil
}

// DistillConfig sets distillation inputs.
type DistillConfig struct {
	DataDir   string `json:"data_dir"`
	BasePath  string `json:"base_path"`
	OutDir    string `json:"out_dir"`
	Epochs    int    `json:"epochs"`
	BatchSize int    `json:"batch_size"`
	Seed      int64  `json:"seed"`
	// ShortPooling blends 48-token segment embeddings (EmbedShort) into training.
	ShortPooling bool `json:"short_pooling,omitempty"`
	// RetentionWeight weights retention of the base embeddings/scores (default 2.0).
	RetentionWeight float64 `json:"retention_weight,omitempty"`
	// LR is the peak Adam learning rate (default 2e-3).
	LR float64 `json:"lr,omitempty"`
	// TempStudent is the student softmax temperature (default 0.05).
	TempStudent float64 `json:"temp_student,omitempty"`
	// TempTeacher is the teacher softmax temperature (default 0.04).
	TempTeacher float64 `json:"temp_teacher,omitempty"`
	// STERounds is the number of sign-flip rounds in Arm 2 (default 1).
	STERounds int `json:"ste_rounds,omitempty"`
}

// dsNormalizedDistillConfig fills zero-valued optional fields with defaults.
func dsNormalizedDistillConfig(cfg DistillConfig) DistillConfig {
	if cfg.RetentionWeight <= 0 {
		cfg.RetentionWeight = 2.0
	}
	if cfg.LR <= 0 {
		cfg.LR = 2e-3
	}
	if cfg.TempStudent <= 0 {
		cfg.TempStudent = 0.05
	}
	if cfg.TempTeacher <= 0 {
		cfg.TempTeacher = 0.04
	}
	if cfg.STERounds <= 0 {
		cfg.STERounds = 1
	}
	return cfg
}

// InteractionConfig holds interaction weights.
type InteractionConfig struct {
	AlphaWhole float64 `json:"alpha_whole"`
	AlphaPairs float64 `json:"alpha_pairs"`
	DevMRR10   float64 `json:"dev_mrr10"`
}

// DistillReport summarizes distillation outputs.
type DistillReport struct {
	BasePath         string            `json:"base_path"`
	RetDistillPath   string            `json:"ret_distill_path"`
	RetBinaryPath    string            `json:"ret_binary_path"`
	InteractionsPath string            `json:"interactions_path"`
	DevReportPath    string            `json:"dev_report_path"`
	RetDistillBytes  int64             `json:"ret_distill_bytes"`
	RetBinaryBytes   int64             `json:"ret_binary_bytes"`
	TrainTriples     int               `json:"train_triples"`
	DevTriples       int               `json:"dev_triples"`
	BestEpoch        int               `json:"best_epoch"`
	BestFlipBps      int               `json:"best_flip_bps"`
	BaselineDevMRR10 float64           `json:"baseline_dev_mrr10"`
	DistillDevMRR10  float64           `json:"distill_dev_mrr10"`
	BinaryDevMRR10   float64           `json:"binary_dev_mrr10"`
	Interactions     InteractionConfig `json:"interactions"`
	ShortPooling     bool              `json:"short_pooling,omitempty"`
	RetentionWeight  float64           `json:"retention_weight,omitempty"`
	TeacherDim       int               `json:"teacher_dim,omitempty"`
}

func dsNormalizedHash(text string) [sha256.Size]byte {
	fields := strings.Fields(strings.ToLower(text))
	return sha256.Sum256([]byte(strings.Join(fields, " ")))
}

func dsReadTexts(path string) ([]string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var texts []string
	var present []bool
	seenID := make(map[int]bool)
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 64<<10), 16<<20)
	lineNo := 0
	for scanner.Scan() {
		lineNo++
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		if strings.HasPrefix(line, "\"") {
			var s string
			if err := json.Unmarshal([]byte(line), &s); err != nil {
				return nil, fmt.Errorf("parse text line %d: %w", lineNo, err)
			}
			texts = append(texts, s)
			present = append(present, true)
			continue
		}
		var obj struct {
			ID   *int    `json:"id"`
			Text *string `json:"text"`
		}
		if err := json.Unmarshal([]byte(line), &obj); err != nil {
			return nil, fmt.Errorf("parse text line %d: %w", lineNo, err)
		}
		if obj.Text == nil {
			return nil, fmt.Errorf("text line %d missing text field", lineNo)
		}
		if obj.ID == nil {
			texts = append(texts, *obj.Text)
			present = append(present, true)
			continue
		}
		id := *obj.ID
		if id < 0 {
			return nil, fmt.Errorf("text line %d negative id", lineNo)
		}
		if seenID[id] {
			return nil, fmt.Errorf("duplicate text id %d", id)
		}
		seenID[id] = true
		for len(texts) <= id {
			texts = append(texts, "")
			present = append(present, false)
		}
		texts[id] = *obj.Text
		present[id] = true
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	for i, ok := range present {
		if !ok {
			return nil, fmt.Errorf("missing text id %d", i)
		}
	}
	return texts, nil
}

func dsReadTriples(path string, count int) ([][3]int, [][3]int, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, err
	}
	var raw struct {
		Train [][3]int `json:"train"`
		Dev   [][3]int `json:"dev"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, nil, fmt.Errorf("parse triples: %w", err)
	}
	validate := func(name string, triples [][3]int) error {
		for i, t := range triples {
			for _, id := range t {
				if id < 0 || id >= count {
					return fmt.Errorf("%s triple %d id %d out of range", name, i, id)
				}
			}
		}
		return nil
	}
	if err := validate("train", raw.Train); err != nil {
		return nil, nil, err
	}
	if err := validate("dev", raw.Dev); err != nil {
		return nil, nil, err
	}
	return raw.Train, raw.Dev, nil
}

func dsReadTeacher(path string, count, dim int) ([]float32, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	want := count * dim * 4
	if len(data) != want {
		return nil, fmt.Errorf("teacher %s has %d bytes, want %d", path, len(data), want)
	}
	out := make([]float32, count*dim)
	for i := range out {
		v := math.Float32frombits(binary.LittleEndian.Uint32(data[4*i:]))
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, fmt.Errorf("teacher %s nonfinite value %d", path, i)
		}
		out[i] = v
	}
	for row := 0; row < count; row++ {
		norm := 0.
		for d := 0; d < dim; d++ {
			v := float64(out[row*dim+d])
			norm += v * v
		}
		if norm > 0 {
			norm = math.Sqrt(norm)
			for d := 0; d < dim; d++ {
				out[row*dim+d] = float32(float64(out[row*dim+d]) / norm)
			}
		}
	}
	return out, nil
}

// dsReadTeacherMatrix reads a row-normalized teacher matrix of count x dim float32.
func dsReadTeacherMatrix(path string, count, dim int) ([]float32, error) {
	return dsReadTeacher(path, count, dim)
}

// dsInferTeacherDim infers the teacher dimension from file sizes: each file
// holds count*dim float32 values, so dim = (bytes/4)/count. All files must agree.
// This supports e.g. 384d and 1024d teachers without hardcoding a width.
func dsInferTeacherDim(count int, paths ...string) (int, error) {
	if count <= 0 {
		return 0, fmt.Errorf("teacher dimension inference requires at least one text")
	}
	dim := 0
	for _, path := range paths {
		info, err := os.Stat(path)
		if err != nil {
			return 0, err
		}
		denom := int64(4 * count)
		if info.Size()%denom != 0 {
			return 0, fmt.Errorf("teacher %s has %d bytes, want a multiple of %d (4*%d texts)", path, info.Size(), denom, count)
		}
		d := int(info.Size() / denom)
		if d <= 0 {
			return 0, fmt.Errorf("teacher %s implies an empty dimension", path)
		}
		if dim == 0 {
			dim = d
		} else if d != dim {
			return 0, fmt.Errorf("teacher dimension mismatch: %s implies %dd, another teacher implies %dd", path, d, dim)
		}
	}
	if dim == 0 {
		return 0, fmt.Errorf("teacher dimension inference requires at least one teacher file")
	}
	return dim, nil
}

type distillContext struct {
	model        *Model
	editable     *EditableModel
	texts        []string
	ids          [][]int
	hashes       [][sha256.Size]byte
	z0           []float32
	train        [][3]int
	dev          [][3]int
	referenced   []int
	teacherBGE   []float32
	teacherMini  []float32
	teacherDim   int
	signs        []float32
	baseSigns    []float32
	initScales   []float64
	netLen       int
	featWidth    int
	hidden       int
	mix          float64
	initNet      []float64
	initPool     [8]float64
	idf          []float64
	kind         [][3]float64
	cont         []bool
	relative     []float64
	angle        float64
	cues         map[int]bool
	feats        [][]float64
	shortPooling bool
	retWeight    float64
	lrMax        float64
	tempS        float64
	tempT        float64
	steRounds    int
}

func (c *distillContext) poolOffset() int { return c.netLen }
func (c *distillContext) multOffset() int { return c.netLen + 8 }
func (c *distillContext) paramLen() int   { return c.netLen + 8 + len(c.initScales) }
func (c *distillContext) vocabSize() int  { return len(c.initScales) }
func (c *distillContext) hasIDF() bool    { return c.featWidth == 20 }
func (c *distillContext) initialParams() []float64 {
	p := make([]float64, c.paramLen())
	copy(p, c.initNet)
	copy(p[c.poolOffset():], c.initPool[:])
	for i := c.multOffset(); i < len(p); i++ {
		p[i] = 1
	}
	return p
}

func dsNewDistillContext(m *Model, editable *EditableModel, texts []string, train, dev [][3]int, teacherBGE, teacherMini []float32) (*distillContext, error) {
	dim := 0
	if len(texts) > 0 {
		dim = len(teacherBGE) / len(texts)
	}
	return dsNewDistillContextWithTeacherDim(m, editable, texts, train, dev, teacherBGE, teacherMini, dim, DistillConfig{})
}

func dsNewDistillContextWithTeacherDim(m *Model, editable *EditableModel, texts []string, train, dev [][3]int, teacherBGE, teacherMini []float32, teacherDim int, cfg DistillConfig) (*distillContext, error) {
	if m == nil || m.order == nil {
		return nil, fmt.Errorf("distillation requires an ordered omni model")
	}
	if len(texts) == 0 {
		return nil, fmt.Errorf("distillation requires at least one text")
	}
	for name, triples := range map[string][][3]int{"train": train, "dev": dev} {
		for i, t := range triples {
			for _, id := range t {
				if id < 0 || id >= len(texts) {
					return nil, fmt.Errorf("%s triple %d id %d out of range", name, i, id)
				}
			}
		}
	}
	if len(teacherBGE) != len(teacherMini) || len(texts) == 0 || len(teacherBGE)%len(texts) != 0 {
		return nil, fmt.Errorf("teacher vectors do not match text count")
	}
	dim := len(teacherBGE) / len(texts)
	if teacherDim > 0 && teacherDim != dim {
		return nil, fmt.Errorf("teacher dimension mismatch: vectors imply %dd, want %dd", dim, teacherDim)
	}
	if dim <= 0 {
		return nil, fmt.Errorf("teacher vectors are empty")
	}
	if m.width != 512 || m.bits != 1 {
		return nil, fmt.Errorf("distillation requires a 1-bit 512-wide model")
	}
	vocab := len(m.scales)
	if vocab == 0 || len(m.packed) < vocab*64 {
		return nil, fmt.Errorf("distillation model vocabulary is incomplete")
	}
	ncfg := dsNormalizedDistillConfig(cfg)
	c := &distillContext{model: m, editable: editable, texts: texts, train: train, dev: dev, teacherBGE: teacherBGE, teacherMini: teacherMini, teacherDim: dim, mix: m.order.mix, shortPooling: ncfg.ShortPooling, retWeight: ncfg.RetentionWeight, lrMax: ncfg.LR, tempS: ncfg.TempStudent, tempT: ncfg.TempTeacher, steRounds: ncfg.STERounds}
	c.ids = make([][]int, len(texts))
	c.hashes = make([][sha256.Size]byte, len(texts))
	c.z0 = make([]float32, len(texts)*512)
	for i, text := range texts {
		c.ids[i] = m.Tokenize(text)
		c.hashes[i] = dsNormalizedHash(text)
		var emb []float32
		if c.shortPooling {
			emb = m.EmbedShort(text)
		} else {
			emb = m.dsEmbedIDs(c.ids[i])
		}
		if len(emb) != 512 {
			return nil, fmt.Errorf("distillation embedding width mismatch")
		}
		copy(c.z0[i*512:], emb)
	}
	c.initScales = make([]float64, vocab)
	for i, s := range m.scales {
		c.initScales[i] = float64(s)
	}
	c.signs = make([]float32, vocab*512)
	for id := 0; id < vocab; id++ {
		for d := 0; d < 512; d++ {
			v := float32(-1)
			if m.packed[id*64+d/8]>>(uint(d)&7)&1 != 0 {
				v = 1
			}
			c.signs[id*512+d] = v
		}
	}
	c.baseSigns = slices.Clone(c.signs)
	c.featWidth, c.hidden = 12, 8
	if m.order.idf != nil {
		c.featWidth, c.hidden = 20, 10
	}
	c.netLen = c.featWidth*c.hidden + 2*c.hidden + 1
	if len(m.order.net) != 0 && len(m.order.net) != c.netLen {
		return nil, fmt.Errorf("unexpected gate size %d", len(m.order.net))
	}
	c.initNet = make([]float64, c.netLen)
	copy(c.initNet, m.order.net)
	o := m.order
	c.initPool = [8]float64{o.front, o.repeat, o.tfLength, o.orderLength, o.position, o.next, o.skip, o.role}
	c.idf = make([]float64, vocab)
	copy(c.idf, o.idf)
	c.kind = make([][3]float64, vocab)
	copy(c.kind, o.kind)
	c.cont = make([]bool, vocab)
	copy(c.cont, o.continuation)
	c.relative = make([]float64, vocab)
	if len(o.relative) == vocab {
		copy(c.relative, o.relative)
	} else {
		sorted := slices.Clone(c.initScales)
		slices.Sort(sorted)
		median := 0.
		if len(sorted) > 0 {
			median = sorted[(len(sorted)-1)/2]
		}
		if median != 0 {
			for i, s := range c.initScales {
				c.relative[i] = min(3, s/median) - 1
			}
		}
	}
	c.angle = o.angle
	c.cues = o.cues
	refSet := make(map[int]bool)
	for _, triples := range [][][3]int{train, dev} {
		for _, t := range triples {
			for _, id := range t {
				refSet[id] = true
			}
		}
	}
	for id := range refSet {
		c.referenced = append(c.referenced, id)
	}
	slices.Sort(c.referenced)
	c.feats = make([][]float64, len(texts))
	c.dsBuildFeatureCache()
	return c, nil
}

func (c *distillContext) dsBuildFeatureCache() {
	c.feats = make([][]float64, len(c.texts))
	for _, id := range c.referenced {
		c.feats[id] = c.dsComputeFeatures(c.ids[id])
	}
}

func (c *distillContext) dsCoherence(freq map[int]int, unique []int) map[int]float64 {
	out := make(map[int]float64, len(unique))
	if len(unique) < 2 {
		return out
	}
	var total [512]float64
	for _, id := range unique {
		w := float64(freq[id]) * c.initScales[id]
		if w == 0 {
			continue
		}
		row := c.signs[id*512 : id*512+512]
		for d := range total {
			total[d] += w * float64(row[d])
		}
	}
	for _, id := range unique {
		w := float64(freq[id]) * c.initScales[id]
		row := c.signs[id*512 : id*512+512]
		dot, size := 0., 0.
		for d := range total {
			dd := float64(row[d])*total[d] - w
			dot += dd
			size += dd * dd
		}
		// dd is residual times this sign, so size is residual norm squared.
		if size > 512*1e-6 {
			out[id] = min(1., max(-1., dot/math.Sqrt(size*512)))
		}
	}
	return out
}

func (c *distillContext) dsComputeFeatures(ids []int) []float64 {
	n := len(ids)
	if n == 0 {
		return nil
	}
	fw := c.featWidth
	out := make([]float64, n*fw)
	freq := make(map[int]int)
	uniqueSet := make(map[int]bool)
	for _, id := range ids {
		freq[id]++
		uniqueSet[id] = true
	}
	unique := make([]int, 0, len(uniqueSet))
	for id := range uniqueSet {
		unique = append(unique, id)
	}
	slices.Sort(unique)
	ramp := min(1., max(0., (float64(n)-8)/24))
	u := float64(n) / c.initPool[2]
	tf := 0.
	if c.initPool[2] != 0 {
		tf = 1 / (1 + u*u)
	}
	var cosine map[int]float64
	var lengthFeat, lead float64
	if c.hasIDF() {
		cosine = c.dsCoherence(freq, unique)
		lengthFeat = min(math.Log2(float64(n)), 10)/5 - 1
		lead = min(1., max(0., float64(n-5)/15))
	}
	at := func(arr []float64, id int) float64 {
		if id < 0 || id >= len(arr) {
			return 0
		}
		return arr[id]
	}
	contAt := func(id int) bool {
		if id < 0 || id >= len(c.cont) {
			return false
		}
		return c.cont[id]
	}
	signDot := func(a, b int) float64 {
		if a < 0 || b < 0 || a >= c.vocabSize() || b >= c.vocabSize() {
			return 0
		}
		dot := 0.
		ra := c.signs[a*512 : a*512+512]
		rb := c.signs[b*512 : b*512+512]
		for d := range ra {
			dot += float64(ra[d]) * float64(rb[d])
		}
		return dot / 128
	}
	sim := 0.
	for i, id := range ids {
		x := out[i*fw : i*fw+fw]
		z := float64(n-1-2*i) / float64(max(1, n-1))
		rep := 1/math.Sqrt(float64(freq[id])) - 1
		x[0], x[1], x[3], x[4] = z, z*ramp, tf, rep
		x[5] = at(c.relative, id)
		if i < 16 {
			x[2] = ramp
		}
		if contAt(id) {
			x[6] = 1
		}
		if i > 0 {
			x[8] = at(c.relative, ids[i-1])
		}
		if i+1 < n {
			next := ids[i+1]
			if contAt(next) {
				x[7] = 1
			}
			x[9] = at(c.relative, next)
			x[11] = signDot(id, next)
		}
		x[10] = sim
		sim = x[11]
		if c.hasIDF() {
			x[12] = cosine[id] * 3
			x[13] = at(c.idf, id)
			if i > 0 {
				x[14] += .5 * at(c.idf, ids[i-1])
			}
			if i+1 < n {
				x[14] += .5 * at(c.idf, ids[i+1])
			}
			x[15] = lengthFeat
			if i < 5 {
				x[16] = lead
			}
			if id >= 0 && id < len(c.kind) {
				copy(x[17:], c.kind[id][:])
			}
		}
	}
	return out
}

type dsOcc struct {
	textIdx int
	ids     []int
	feats   []float64
	eff     []float64
	weights []float64
	stem    []float64
	adjust  []float64
	tanhY   []float64
	tanhH   []float64
	raw     []float64
	draw    []float64
	emb     []float64
	norm    float64
	rotated bool
	rotSin  float64
	rotCos  float64
	// Short-pooling state (only when short is true): base occurrence, 48-token
	// segment occurrences, and the blend intermediates needed for exact backward.
	short      bool
	taper      float64
	baseOcc    *dsOcc
	baseEmb    []float64
	segOccs    []dsOcc
	segWeights []float64
	segEmbFlat []float64
	vShort     []float64
	vShortUnit []float64
	vShortNorm float64
	blend      []float64
	outNorm    float64
}

func (c *distillContext) dsEffScale(params []float64, id int, useSTE bool) float64 {
	if id < 0 || id >= c.vocabSize() {
		return 0
	}
	init := c.initScales[id]
	mult := params[c.multOffset()+id]
	clamped := min(1.25, max(0.75, mult))
	eff := init * clamped
	if !useSTE {
		return eff
	}
	initCount := init * 8192
	q := math.Round(eff * 8192)
	lo := math.Ceil(0.75*initCount - 1e-9)
	hi := math.Floor(1.25*initCount + 1e-9)
	q = min(hi, max(lo, q))
	q = min(2047, max(0, q))
	if initCount == 0 {
		return 0
	}
	return q / 8192
}

func (c *distillContext) dsForwardOcc(params []float64, textIdx int, useSTE bool, occ *dsOcc, embDst []float64) {
	ids := c.ids[textIdx]
	var feats []float64
	if textIdx >= 0 && textIdx < len(c.feats) {
		feats = c.feats[textIdx]
	}
	c.dsForwardOccIDs(params, ids, feats, useSTE, occ, embDst)
	occ.textIdx = textIdx
}

func (c *distillContext) dsForwardOccIDs(params []float64, ids []int, feats []float64, useSTE bool, occ *dsOcc, embDst []float64) {
	occ.textIdx = -1
	occ.ids = ids
	occ.emb = embDst
	occ.short = false
	occ.baseOcc = nil
	occ.baseEmb = nil
	occ.segOccs = nil
	occ.segWeights = nil
	occ.segEmbFlat = nil
	occ.vShort = nil
	occ.vShortUnit = nil
	occ.vShortNorm = 0
	occ.blend = nil
	occ.outNorm = 0
	occ.taper = 0
	n := len(occ.ids)
	occ.eff = make([]float64, n)
	occ.weights = make([]float64, n)
	occ.stem = make([]float64, n)
	occ.adjust = make([]float64, n)
	occ.tanhY = make([]float64, n)
	occ.tanhH = make([]float64, n*c.hidden)
	occ.raw = make([]float64, 512)
	occ.draw = make([]float64, 512)
	occ.norm = 0
	occ.rotated = false
	occ.rotSin, occ.rotCos = 0, 1
	if feats != nil {
		occ.feats = feats
	} else {
		occ.feats = c.dsComputeFeatures(occ.ids)
	}
	if n == 0 {
		clear(embDst)
		return
	}
	front := params[c.poolOffset()+0]
	repeatP := params[c.poolOffset()+1]
	tfLen := params[c.poolOffset()+2]
	orderLen := params[c.poolOffset()+3]
	posP := params[c.poolOffset()+4]
	nextP := params[c.poolOffset()+5]
	skipP := params[c.poolOffset()+6]
	roleP := params[c.poolOffset()+7]
	tf := 0.
	if tfLen != 0 {
		u := float64(n) / tfLen
		tf = 1 / (1 + u*u)
	}
	atten := 0.
	if orderLen != 0 {
		v := float64(n) / orderLen
		atten = 1 / (1 + v*v)
	}
	fw, hidden := c.featWidth, c.hidden
	hiddenBiasBase := fw * hidden
	outBase := hiddenBiasBase + hidden
	outBiasIdx := outBase + hidden
	prevID, prev2ID := -1, -1
	prevEff, prev2Eff := 0., 0.
	var hiddenPre [10]float64
	for i, id := range occ.ids {
		eff := c.dsEffScale(params, id, useSTE)
		occ.eff[i] = eff
		feats := occ.feats[i*fw : i*fw+fw]
		z := feats[0]
		x1 := feats[1]
		rep := feats[4]
		stem := 1 + repeatP*tf*rep + front*x1
		occ.stem[i] = stem
		adjust := 1.
		if c.mix != 0 && outBiasIdx < len(params) {
			y := params[outBiasIdx]
			for k := 0; k < hidden; k++ {
				v := params[hiddenBiasBase+k]
				base := k * fw
				for j := 0; j < fw; j++ {
					xj := feats[j]
					if j == 3 {
						xj = tf
					}
					v += params[base+j] * xj
				}
				hiddenPre[k] = v
				th := math.Tanh(v)
				occ.tanhH[i*hidden+k] = th
				y += params[outBase+k] * th
			}
			ty := math.Tanh(y)
			occ.tanhY[i] = ty
			adjust = 1 + .75*c.mix*ty
		} else {
			occ.tanhY[i] = 0
			for k := 0; k < hidden; k++ {
				occ.tanhH[i*hidden+k] = math.Tanh(hiddenPre[k])
			}
		}
		occ.adjust[i] = adjust
		w := eff * stem * adjust
		occ.weights[i] = w
		if id < 0 || id >= c.vocabSize() {
			prev2ID, prev2Eff = prevID, prevEff
			prevID, prevEff = id, eff
			continue
		}
		row := c.signs[id*512 : id*512+512]
		posCoeff := atten * posP * eff * z
		roleCoeff := 0.
		if z != 0 {
			roleCoeff = atten * roleP * eff * math.Copysign(1, z)
		}
		var nextCoeff, skipCoeff float64
		var prevRow, prev2Row []float32
		if i >= 1 && prevID >= 0 && prevID < c.vocabSize() {
			nextCoeff = atten * nextP * math.Sqrt(max(0, eff*prevEff))
			prevRow = c.signs[prevID*512 : prevID*512+512]
		}
		if i >= 2 && prev2ID >= 0 && prev2ID < c.vocabSize() {
			skipCoeff = atten * skipP * math.Sqrt(max(0, eff*prev2Eff))
			prev2Row = c.signs[prev2ID*512 : prev2ID*512+512]
		}
		for d := 0; d < 512; d++ {
			rv := float64(row[d])
			v := w*rv + posCoeff*dsRotVal(row, d)
			if roleCoeff != 0 {
				v += roleCoeff * float64(row[(d-97+512)%512])
			}
			if prevRow != nil {
				v += nextCoeff * float64(prevRow[(d-113+512)%512]) * rv
			}
			if prev2Row != nil {
				v += skipCoeff * float64(prev2Row[(d-113+512)%512]) * rv
			}
			occ.raw[d] += v
		}
		prev2ID, prev2Eff = prevID, prevEff
		prevID, prevEff = id, eff
	}
	if c.angle != 0 && len(c.cues) > 0 {
		for i, id := range occ.ids {
			hit := c.cues[id]
			if !hit && i > 0 {
				hit = c.cues[occ.ids[i-1]*8192+id]
			}
			if hit {
				u := max(0., float64(n-20)/24)
				occ.rotSin, occ.rotCos = math.Sincos(c.angle / (1 + u*u))
				for j := 0; j < 256; j++ {
					x, y := occ.raw[j], occ.raw[j+256]
					occ.raw[j] = occ.rotCos*x - occ.rotSin*y
					occ.raw[j+256] = occ.rotSin*x + occ.rotCos*y
				}
				occ.rotated = true
				break
			}
		}
	}
	norm := 0.
	for _, v := range occ.raw {
		norm += v * v
	}
	if norm > 0 {
		occ.norm = math.Sqrt(norm)
		inv := 1 / occ.norm
		for d := range embDst {
			embDst[d] = occ.raw[d] * inv
		}
	} else {
		occ.norm = 0
		clear(embDst)
	}
}

func dsRotVal(row []float32, d int) float64 {
	if d < 256 {
		return -float64(row[d+256])
	}
	return float64(row[d-256])
}

type dsPartial struct {
	net  []float64
	pool [8]float64
	mult []float64
}

func (c *distillContext) dsBackwardOcc(params []float64, occ *dsOcc, demb []float64, partial *dsPartial) {
	c.dsBackwardOccInto(params, occ, demb, partial)
}

// dsNormVecGrad backpropagates through unit normalization unit=x/||x||:
// dx = (upstream - unit*(unit.upstream)) / norm.
func dsNormVecGrad(unit []float64, norm float64, upstream []float64) []float64 {
	out := make([]float64, len(unit))
	if norm == 0 || len(unit) == 0 {
		return out
	}
	dot := 0.
	for i := range unit {
		if i < len(upstream) {
			dot += unit[i] * upstream[i]
		}
	}
	for i := range unit {
		up := 0.
		if i < len(upstream) {
			up = upstream[i]
		}
		out[i] = (up - unit[i]*dot) / norm
	}
	return out
}

func (c *distillContext) dsBackwardOccInto(params []float64, occ *dsOcc, demb []float64, partial *dsPartial) {
	clear(occ.draw)
	if occ.norm == 0 || len(occ.ids) == 0 {
		return
	}
	dot := 0.
	for d := 0; d < 512; d++ {
		dot += demb[d] * occ.emb[d]
	}
	for d := 0; d < 512; d++ {
		occ.draw[d] = (demb[d] - occ.emb[d]*dot) / occ.norm
	}
	if occ.rotated {
		s, co := occ.rotSin, occ.rotCos
		for j := 0; j < 256; j++ {
			a, b := occ.draw[j], occ.draw[j+256]
			occ.draw[j] = co*a + s*b
			occ.draw[j+256] = -s*a + co*b
		}
	}
	n := len(occ.ids)
	fw, hidden := c.featWidth, c.hidden
	hiddenBiasBase := fw * hidden
	outBase := hiddenBiasBase + hidden
	outBiasIdx := outBase + hidden
	front := params[c.poolOffset()+0]
	repeatP := params[c.poolOffset()+1]
	tfLen := params[c.poolOffset()+2]
	orderLen := params[c.poolOffset()+3]
	posP := params[c.poolOffset()+4]
	nextP := params[c.poolOffset()+5]
	skipP := params[c.poolOffset()+6]
	roleP := params[c.poolOffset()+7]
	tf := 0.
	if tfLen != 0 {
		u := float64(n) / tfLen
		tf = 1 / (1 + u*u)
	}
	atten := 0.
	if orderLen != 0 {
		v := float64(n) / orderLen
		atten = 1 / (1 + v*v)
	}
	dsVals := make([]float64, n)
	dtf := 0.
	datten := 0.
	for i, id := range occ.ids {
		eff := occ.eff[i]
		feats := occ.feats[i*fw : i*fw+fw]
		z := feats[0]
		x1 := feats[1]
		rep := feats[4]
		stem := occ.stem[i]
		adjust := occ.adjust[i]
		ds := 0.
		if id >= 0 && id < c.vocabSize() {
			row := c.signs[id*512 : id*512+512]
			dw := 0.
			for d := 0; d < 512; d++ {
				dw += occ.draw[d] * float64(row[d])
			}
			dstem := dw * eff * adjust
			partial.pool[0] += dstem * x1
			partial.pool[1] += dstem * tf * rep
			dtf += dstem * repeatP * rep
			ds += dw * stem * adjust
			if c.mix != 0 && outBiasIdx < len(params) {
				ty := occ.tanhY[i]
				dy := dw * eff * stem * .75 * c.mix * (1 - ty*ty)
				partial.net[outBiasIdx] += dy
				for k := 0; k < hidden; k++ {
					th := occ.tanhH[i*hidden+k]
					partial.net[outBase+k] += dy * th
					dpre := dy * params[outBase+k] * (1 - th*th)
					partial.net[hiddenBiasBase+k] += dpre
					base := k * fw
					for j := 0; j < fw; j++ {
						xj := feats[j]
						if j == 3 {
							xj = tf
						}
						partial.net[base+j] += dpre * xj
					}
					dtf += dpre * params[base+3]
				}
			}
			dpos := 0.
			for d := 0; d < 512; d++ {
				dpos += occ.draw[d] * dsRotVal(row, d)
			}
			partial.pool[4] += dpos * atten * eff * z
			ds += dpos * atten * posP * z
			datten += dpos * posP * eff * z
			if z != 0 {
				sgn := math.Copysign(1, z)
				drole := 0.
				for d := 0; d < 512; d++ {
					drole += occ.draw[d] * float64(row[(d-97+512)%512])
				}
				partial.pool[7] += drole * atten * eff * sgn
				ds += drole * atten * roleP * sgn
				datten += drole * roleP * eff * sgn
			}
			if i >= 1 {
				prevID := occ.ids[i-1]
				prevEff := occ.eff[i-1]
				if prevID >= 0 && prevID < c.vocabSize() {
					prevRow := c.signs[prevID*512 : prevID*512+512]
					dnext := 0.
					for d := 0; d < 512; d++ {
						dnext += occ.draw[d] * float64(prevRow[(d-113+512)%512]) * float64(row[d])
					}
					sqrtTerm := math.Sqrt(max(0, eff*prevEff))
					partial.pool[5] += dnext * atten * sqrtTerm
					datten += dnext * nextP * sqrtTerm
					coef := dnext * atten * nextP * .5
					if eff > 0 {
						ds += coef * math.Sqrt(max(0, prevEff/eff))
					}
					if prevEff > 0 {
						dsVals[i-1] += coef * math.Sqrt(max(0, eff/prevEff))
					}
				}
			}
			if i >= 2 {
				prev2ID := occ.ids[i-2]
				prev2Eff := occ.eff[i-2]
				if prev2ID >= 0 && prev2ID < c.vocabSize() {
					prev2Row := c.signs[prev2ID*512 : prev2ID*512+512]
					dskip := 0.
					for d := 0; d < 512; d++ {
						dskip += occ.draw[d] * float64(prev2Row[(d-113+512)%512]) * float64(row[d])
					}
					sqrtTerm := math.Sqrt(max(0, eff*prev2Eff))
					partial.pool[6] += dskip * atten * sqrtTerm
					datten += dskip * skipP * sqrtTerm
					coef := dskip * atten * skipP * .5
					if eff > 0 {
						ds += coef * math.Sqrt(max(0, prev2Eff/eff))
					}
					if prev2Eff > 0 {
						dsVals[i-2] += coef * math.Sqrt(max(0, eff/prev2Eff))
					}
				}
			}
		}
		dsVals[i] += ds
	}
	_ = front
	if tfLen != 0 {
		u := float64(n) / tfLen
		partial.pool[2] += dtf * (2 * u * u * tf * tf / tfLen)
	}
	if orderLen != 0 {
		v := float64(n) / orderLen
		partial.pool[3] += datten * (2 * v * v * atten * atten / orderLen)
	}
	for i, id := range occ.ids {
		if id < 0 || id >= c.vocabSize() {
			continue
		}
		mult := params[c.multOffset()+id]
		if mult > .75 && mult < 1.25 {
			partial.mult[id] += dsVals[i] * c.initScales[id]
		}
	}
}

// dsForwardOccAuto is dsForwardOcc with EmbedShort short-pooling when enabled
// and the text is longer than 64 tokens; otherwise it delegates to dsForwardOcc.
// For len(ids) <= 64 the EmbedShort taper is 0, so both paths coincide exactly.
func (c *distillContext) dsForwardOccAuto(params []float64, textIdx int, useSTE bool, occ *dsOcc, embDst []float64) {
	ids := c.ids[textIdx]
	if !c.shortPooling || len(ids) <= 64 {
		c.dsForwardOcc(params, textIdx, useSTE, occ, embDst)
		return
	}
	var feats []float64
	if textIdx >= 0 && textIdx < len(c.feats) {
		feats = c.feats[textIdx]
	}
	occ.textIdx = textIdx
	occ.ids = ids
	occ.feats = feats
	occ.emb = embDst
	occ.baseOcc = &dsOcc{}
	occ.baseEmb = make([]float64, 512)
	c.dsForwardOccIDs(params, ids, feats, useSTE, occ.baseOcc, occ.baseEmb)
	nSeg := (len(ids) + 47) / 48
	occ.segOccs = make([]dsOcc, nSeg)
	occ.segWeights = make([]float64, nSeg)
	occ.segEmbFlat = make([]float64, nSeg*512)
	occ.vShort = make([]float64, 512)
	for s := 0; s < nSeg; s++ {
		start := s * 48
		end := min(len(ids), start+48)
		segEmb := occ.segEmbFlat[s*512 : (s+1)*512]
		c.dsForwardOccIDs(params, ids[start:end], nil, useSTE, &occ.segOccs[s], segEmb)
		w := math.Sqrt(float64(end-start)) / math.Pow(1+float64(s), 0.6)
		occ.segWeights[s] = w
		for d := 0; d < 512; d++ {
			occ.vShort[d] += w * segEmb[d]
		}
	}
	vNorm2 := 0.
	for _, v := range occ.vShort {
		vNorm2 += v * v
	}
	occ.vShortNorm = math.Sqrt(vNorm2)
	occ.vShortUnit = make([]float64, 512)
	if occ.vShortNorm > 0 {
		for d := range occ.vShort {
			occ.vShortUnit[d] = occ.vShort[d] / occ.vShortNorm
		}
	}
	occ.taper = min(1., max(0., (float64(len(ids))-64)/96))
	occ.blend = make([]float64, 512)
	for d := 0; d < 512; d++ {
		occ.blend[d] = occ.baseEmb[d] + occ.taper*(occ.vShortUnit[d]-occ.baseEmb[d])
	}
	outNorm2 := 0.
	for _, v := range occ.blend {
		outNorm2 += v * v
	}
	occ.outNorm = math.Sqrt(outNorm2)
	occ.short = true
	if occ.outNorm > 0 {
		for d := range occ.blend {
			embDst[d] = occ.blend[d] / occ.outNorm
		}
	} else {
		clear(embDst)
	}
}

// dsBackwardOccAuto backpropagates through dsForwardOccAuto: through the output
// normalization, the taper blend, the vShort normalization, and each segment
// and base occurrence. Non-short occurrences delegate to dsBackwardOccInto.
func (c *distillContext) dsBackwardOccAuto(params []float64, occ *dsOcc, demb []float64, partial *dsPartial) {
	if !occ.short {
		c.dsBackwardOccInto(params, occ, demb, partial)
		return
	}
	dBlend := dsNormVecGrad(occ.emb, occ.outNorm, demb)
	dBase := make([]float64, 512)
	dVShortUnit := make([]float64, 512)
	for d := 0; d < 512; d++ {
		dBase[d] = (1 - occ.taper) * dBlend[d]
		dVShortUnit[d] = occ.taper * dBlend[d]
	}
	dVShort := dsNormVecGrad(occ.vShortUnit, occ.vShortNorm, dVShortUnit)
	if occ.baseOcc != nil {
		c.dsBackwardOccInto(params, occ.baseOcc, dBase, partial)
	}
	for s := range occ.segOccs {
		dSeg := make([]float64, 512)
		w := occ.segWeights[s]
		for d := 0; d < 512; d++ {
			dSeg[d] = w * dVShort[d]
		}
		c.dsBackwardOccInto(params, &occ.segOccs[s], dSeg, partial)
	}
}

func dsRowSoftmax(logits, probs, logProbs []float64) {
	maxv := logits[0]
	for _, v := range logits[1:] {
		maxv = max(maxv, v)
	}
	sum := 0.
	for i, v := range logits {
		e := math.Exp(v - maxv)
		probs[i] = e
		sum += e
	}
	if sum == 0 {
		clear(probs)
		for i := range logProbs {
			logProbs[i] = -1e30
		}
		return
	}
	logSum := maxv + math.Log(sum)
	for i := range logits {
		probs[i] /= sum
		logProbs[i] = logits[i] - logSum
	}
}

func (c *distillContext) dsBatchLossAndGrad(params []float64, batch [][3]int, useSTE, needGrad, wantSignGrad bool) (float64, []float64, []float64, []int) {
	B := len(batch)
	if B == 0 {
		return 0, make([]float64, c.paramLen()), nil, nil
	}
	occCount := 3 * B
	embFlat := make([]float64, occCount*512)
	textOf := func(occ int) int {
		if occ < B {
			return batch[occ][0]
		} else if occ < 2*B {
			return batch[occ-B][1]
		}
		return batch[occ-2*B][2]
	}
	caches := make([]dsOcc, occCount)
	workers := runtime.GOMAXPROCS(0)
	if workers > occCount {
		workers = occCount
	}
	if workers < 1 {
		workers = 1
	}
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for occ := w; occ < occCount; occ += workers {
				c.dsForwardOccAuto(params, textOf(occ), useSTE, &caches[occ], embFlat[occ*512:occ*512+512])
			}
		}(w)
	}
	wg.Wait()
	embAt := func(occ int) []float64 { return embFlat[occ*512 : occ*512+512] }
	dimPass := 2 * B
	size := B * dimPass
	S := make([]float64, size)
	S0 := make([]float64, size)
	TB := make([]float64, size)
	TM := make([]float64, size)
	passText := func(j int) int {
		if j < B {
			return batch[j][1]
		}
		return batch[j-B][2]
	}
	for i := 0; i < B; i++ {
		qText := batch[i][0]
		qEmb := embAt(i)
		for j := 0; j < dimPass; j++ {
			pText := passText(j)
			pEmb := embAt(B + j)
			dot := 0.
			for d := 0; d < 512; d++ {
				dot += qEmb[d] * pEmb[d]
			}
			S[i*dimPass+j] = dot
			dot0 := 0.
			zq := c.z0[qText*512 : qText*512+512]
			zp := c.z0[pText*512 : pText*512+512]
			for d := 0; d < 512; d++ {
				dot0 += float64(zq[d]) * float64(zp[d])
			}
			S0[i*dimPass+j] = dot0
			tdim := c.teacherDim
			tb := 0.
			for d := 0; d < tdim; d++ {
				tb += float64(c.teacherBGE[qText*tdim+d]) * float64(c.teacherBGE[pText*tdim+d])
			}
			TB[i*dimPass+j] = tb
			tm := 0.
			for d := 0; d < tdim; d++ {
				tm += float64(c.teacherMini[qText*tdim+d]) * float64(c.teacherMini[pText*tdim+d])
			}
			TM[i*dimPass+j] = tm
		}
	}
	var dS []float64
	if needGrad {
		dS = make([]float64, size)
	}
	loss := 0.
	// Retention on embeddings.
	retEmb := 0.
	for occ := 0; occ < occCount; occ++ {
		tid := textOf(occ)
		z := c.z0[tid*512 : tid*512+512]
		e := embAt(occ)
		for d := 0; d < 512; d++ {
			diff := e[d] - float64(z[d])
			retEmb += diff * diff
		}
	}
	retEmb /= float64(occCount)
	retScore := 0.
	for idx := range S {
		diff := S[idx] - S0[idx]
		retScore += diff * diff
	}
	retScore /= float64(size)
	retW := c.retWeight
	if retW <= 0 {
		retW = 2.0
	}
	tempS := c.tempS
	if tempS <= 0 {
		tempS = 0.05
	}
	tempT := c.tempT
	if tempT <= 0 {
		tempT = 0.04
	}
	loss += retW * (retEmb + .5*retScore)
	if needGrad {
		for idx := range S {
			dS[idx] += retW * (S[idx] - S0[idx]) / float64(size)
		}
	}
	// Residual score loss includes 2*0.5 from retention and unit MSE/KL scales below.
	logits := make([]float64, dimPass)
	probs := make([]float64, dimPass)
	logProbs := make([]float64, dimPass)
	tProbs := make([]float64, dimPass)
	tLogProbs := make([]float64, dimPass)
	// Dual-teacher KL with asymmetric temperatures.
	for i := 0; i < B; i++ {
		for j := 0; j < dimPass; j++ {
			logits[j] = S[i*dimPass+j] / tempS
		}
		dsRowSoftmax(logits, probs, logProbs)
		for _, T := range [][]float64{TB, TM} {
			for j := 0; j < dimPass; j++ {
				logits[j] = T[i*dimPass+j] / tempT
			}
			dsRowSoftmax(logits, tProbs, tLogProbs)
			kl := 0.
			for j := 0; j < dimPass; j++ {
				if tProbs[j] > 0 {
					kl += tProbs[j] * (tLogProbs[j] - logProbs[j])
				}
				if needGrad {
					dS[i*dimPass+j] += (probs[j] - tProbs[j]) / tempS / (float64(B) * 2)
				}
			}
			loss += kl / (float64(B) * 2)
		}
	}
	// Classification over passages, masking duplicate positives.
	for i := 0; i < B; i++ {
		posHash := c.hashes[batch[i][1]]
		for j := 0; j < dimPass; j++ {
			v := S[i*dimPass+j] * 24
			if j != i && c.hashes[passText(j)] == posHash {
				v = -1e30
			}
			logits[j] = v
		}
		dsRowSoftmax(logits, probs, logProbs)
		loss += .25 * (-logProbs[i]) / float64(B)
		if needGrad {
			for j := 0; j < dimPass; j++ {
				y := 0.
				if j == i {
					y = 1
				}
				p := probs[j]
				if logits[j] <= -1e29 {
					p = 0
				}
				dS[i*dimPass+j] += .25 * 24 * (p - y) / float64(B)
			}
		}
	}
	// Paired teacher gap regression.
	for i := 0; i < B; i++ {
		gapS := S[i*dimPass+i] - S[i*dimPass+B+i]
		gapT := .5 * ((TB[i*dimPass+i] - TB[i*dimPass+B+i]) + (TM[i*dimPass+i] - TM[i*dimPass+B+i]))
		diff := gapS - gapT
		loss += 4 * diff * diff / float64(B)
		if needGrad {
			g := 4 * 2 * diff / float64(B)
			dS[i*dimPass+i] += g
			dS[i*dimPass+B+i] -= g
		}
	}
	if !needGrad {
		return loss, nil, nil, nil
	}
	demb := make([]float64, occCount*512)
	for occ := 0; occ < occCount; occ++ {
		tid := textOf(occ)
		z := c.z0[tid*512 : tid*512+512]
		e := embAt(occ)
		base := occ * 512
		for d := 0; d < 512; d++ {
			demb[base+d] += 2 * retW * (e[d] - float64(z[d])) / float64(occCount)
		}
	}
	for i := 0; i < B; i++ {
		qEmb := embAt(i)
		for j := 0; j < dimPass; j++ {
			g := dS[i*dimPass+j]
			if g == 0 {
				continue
			}
			pEmb := embAt(B + j)
			for d := 0; d < 512; d++ {
				demb[i*512+d] += g * pEmb[d]
				demb[(B+j)*512+d] += g * qEmb[d]
			}
		}
	}
	partials := make([]dsPartial, workers)
	for w := range partials {
		partials[w].net = make([]float64, c.netLen)
		partials[w].mult = make([]float64, c.vocabSize())
	}
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for occ := w; occ < occCount; occ += workers {
				c.dsBackwardOccAuto(params, &caches[occ], demb[occ*512:occ*512+512], &partials[w])
			}
		}(w)
	}
	wg.Wait()
	grad := make([]float64, c.paramLen())
	for w := range partials {
		for i := range partials[w].net {
			grad[i] += partials[w].net[i]
		}
		for k := 0; k < 8; k++ {
			grad[c.poolOffset()+k] += partials[w].pool[k]
		}
		for i := range partials[w].mult {
			grad[c.multOffset()+i] += partials[w].mult[i]
		}
	}
	var signGrad []float64
	var touched []int
	if wantSignGrad {
		signGrad = make([]float64, c.vocabSize()*512)
		seen := make([]bool, c.vocabSize())
		for occ := range caches {
			cn := &caches[occ]
			var subs []*dsOcc
			if cn.short && cn.baseOcc != nil {
				subs = append(subs, cn.baseOcc)
				for s := range cn.segOccs {
					subs = append(subs, &cn.segOccs[s])
				}
			} else {
				subs = append(subs, cn)
			}
			for _, sub := range subs {
				if sub.norm == 0 {
					continue
				}
				for pos, id := range sub.ids {
					if id < 0 || id >= c.vocabSize() {
						continue
					}
					w := sub.weights[pos]
					if w == 0 {
						continue
					}
					if !seen[id] {
						seen[id] = true
						touched = append(touched, id)
					}
					base := id * 512
					for d := 0; d < 512; d++ {
						signGrad[base+d] += sub.draw[d] * w
					}
				}
			}
		}
	}
	return loss, grad, signGrad, touched
}

func dsDistillLossOnly(c *distillContext, params []float64, batch [][3]int, useSTE bool) float64 {
	loss, _, _, _ := c.dsBatchLossAndGrad(params, batch, useSTE, false, false)
	return loss
}

func (c *distillContext) dsClampParams(params []float64, freezeMult bool) {
	lo := [8]float64{0, 0, 8, 8, 0, 0, 0, 0}
	hi := [8]float64{.65, 1, 256, 256, 1, 1, 1, 1}
	for i := 0; i < 8; i++ {
		off := c.poolOffset() + i
		params[off] = min(hi[i], max(lo[i], params[off]))
	}
	if freezeMult {
		for i := c.multOffset(); i < len(params); i++ {
			params[i] = 1
		}
		return
	}
	for i := c.multOffset(); i < len(params); i++ {
		params[i] = min(1.25, max(.75, params[i]))
	}
}

func (c *distillContext) dsTrainParams(goCtx context.Context, params []float64, epochs, batchSize int, seed int64, freezeMult bool, onEpoch func(int, []float64) error) error {
	if len(params) != c.paramLen() {
		return fmt.Errorf("distillation parameter length mismatch")
	}
	if epochs <= 0 || len(c.train) == 0 {
		return nil
	}
	if batchSize <= 0 {
		batchSize = 128
	}
	batchesPerEpoch := (len(c.train) + batchSize - 1) / batchSize
	totalSteps := epochs * batchesPerEpoch
	s := uint64(seed)
	rng := rand.New(rand.NewPCG(s^0x9e3779b97f4a7c15, (s>>32)^0xd1b54a32d192ed03))
	mAdam := make([]float64, len(params))
	vAdam := make([]float64, len(params))
	step := 0
	for epoch := 1; epoch <= epochs; epoch++ {
		perm := make([]int, len(c.train))
		for i := range perm {
			perm[i] = i
		}
		rng.Shuffle(len(perm), func(i, j int) { perm[i], perm[j] = perm[j], perm[i] })
		for start := 0; start < len(perm); start += batchSize {
			if goCtx != nil {
				if err := goCtx.Err(); err != nil {
					return err
				}
			}
			end := min(len(perm), start+batchSize)
			batch := make([][3]int, 0, end-start)
			for _, ti := range perm[start:end] {
				batch = append(batch, c.train[ti])
			}
			_, grad, _, _ := c.dsBatchLossAndGrad(params, batch, true, true, false)
			step++
			progress := float64(step) / float64(max(1, totalSteps))
			lrMax := c.lrMax
			if lrMax <= 0 {
				lrMax = 2e-3
			}
			lr := lrMax * (.1 + .9*.5*(1+math.Cos(math.Pi*progress)))
			b1pow := math.Pow(.9, float64(step))
			b2pow := math.Pow(.999, float64(step))
			for i := range params {
				if freezeMult && i >= c.multOffset() {
					continue
				}
				g := grad[i]
				if math.IsNaN(g) || math.IsInf(g, 0) {
					return fmt.Errorf("nonfinite distillation gradient at parameter %d", i)
				}
				mAdam[i] = .9*mAdam[i] + .1*g
				vAdam[i] = .999*vAdam[i] + .001*g*g
				mh := mAdam[i] / (1 - b1pow)
				vh := vAdam[i] / (1 - b2pow)
				upd := lr * mh / (math.Sqrt(vh) + 1e-8)
				if i < c.netLen {
					upd += lr * .01 * params[i]
				}
				params[i] -= upd
				if math.IsNaN(params[i]) || math.IsInf(params[i], 0) {
					return fmt.Errorf("nonfinite distillation parameter %d", i)
				}
			}
			c.dsClampParams(params, freezeMult)
		}
		if onEpoch != nil {
			if err := onEpoch(epoch, params); err != nil {
				return err
			}
		}
	}
	return nil
}

func dsDevMRRFromGetter(dev [][3]int, get func(int) []float64) float64 {
	if len(dev) == 0 {
		return 0
	}
	candSet := make(map[int]bool)
	for _, t := range dev {
		candSet[t[1]] = true
		candSet[t[2]] = true
	}
	candidates := make([]int, 0, len(candSet))
	for id := range candSet {
		candidates = append(candidates, id)
	}
	slices.Sort(candidates)
	posIndex := make(map[int]int, len(candidates))
	for i, id := range candidates {
		posIndex[id] = i
	}
	dot := func(a, b []float64) float64 {
		d := 0.
		for i := range a {
			if i < len(b) {
				d += a[i] * b[i]
			}
		}
		return d
	}
	total := 0.
	for _, t := range dev {
		q := get(t[0])
		pos := get(t[1])
		posScore := dot(q, pos)
		rank := 1
		for ci, cid := range candidates {
			if cid == t[1] {
				continue
			}
			score := dot(q, get(cid))
			if score > posScore || (score == posScore && ci < posIndex[t[1]]) {
				rank++
			}
		}
		if rank <= 10 {
			total += 1 / float64(rank)
		}
	}
	return total / float64(len(dev))
}

func dsDevMRR(model *Model, texts []string, dev [][3]int) float64 {
	cache := make(map[int][]float64)
	get := func(id int) []float64 {
		if v, ok := cache[id]; ok {
			return v
		}
		emb := model.Embed(texts[id])
		v := make([]float64, len(emb))
		for i, x := range emb {
			v[i] = float64(x)
		}
		cache[id] = v
		return v
	}
	return dsDevMRRFromGetter(dev, get)
}

func (c *distillContext) dsBuildEditable(params []float64, signs []float32) (*EditableModel, error) {
	if c.editable == nil {
		return nil, fmt.Errorf("editable base model unavailable")
	}
	if c.netLen != 221 {
		return nil, fmt.Errorf("distillation packing requires 221 gate weights")
	}
	e := &EditableModel{TokensJSON: slices.Clone(c.editable.TokensJSON), IDFBins: c.editable.IDFBins, Pool: c.editable.Pool, Cues: slices.Clone(c.editable.Cues)}
	for id := 0; id < c.vocabSize(); id++ {
		for d := 0; d < 512; d++ {
			e.SetSign(id, d, signs[id*512+d] > 0)
		}
		initCount := int(c.editable.Scales[id])
		if initCount == 0 {
			e.Scales[id] = 0
			continue
		}
		mult := min(1.25, max(.75, params[c.multOffset()+id]))
		q := int(math.Round(float64(initCount) * mult))
		lo := (3*initCount + 3) / 4
		hi := (5 * initCount) / 4
		q = min(hi, max(lo, q))
		e.Scales[id] = uint16(min(2047, max(0, q)))
	}
	loPool := [8]float64{0, 0, 8, 8, 0, 0, 0, 0}
	hiPool := [8]float64{.65, 1, 256, 256, 1, 1, 1, 1}
	for i := 0; i < 8; i++ {
		v := params[c.poolOffset()+i]
		e.Pool[i] = float32(min(hiPool[i], max(loPool[i], v)))
	}
	for i := 0; i < 221 && i < len(params); i++ {
		e.Net[i] = params[i]
	}
	return e, nil
}

// dsDevMRR evaluates dev MRR@10 for a packed model, using EmbedShort
// pooling when short pooling is enabled and Embed otherwise.
func (c *distillContext) dsDevMRR(model *Model) float64 {
	if !c.shortPooling {
		return dsDevMRR(model, c.texts, c.dev)
	}
	cache := make(map[int][]float64)
	get := func(id int) []float64 {
		if v, ok := cache[id]; ok {
			return v
		}
		emb := model.EmbedShort(c.texts[id])
		v := make([]float64, len(emb))
		for i, x := range emb {
			v[i] = float64(x)
		}
		cache[id] = v
		return v
	}
	return dsDevMRRFromGetter(c.dev, get)
}

func (c *distillContext) dsPackAndEval(params []float64, signs []float32) ([]byte, *Model, float64, error) {
	e, err := c.dsBuildEditable(params, signs)
	if err != nil {
		return nil, nil, 0, err
	}
	packed, err := e.PackOmni()
	if err != nil {
		return nil, nil, 0, err
	}
	if len(packed) > MaxBudgetBytes {
		return nil, nil, 0, fmt.Errorf("packed omni exceeds %d bytes", MaxBudgetBytes)
	}
	model, err := Decode(packed)
	if err != nil {
		return nil, nil, 0, err
	}
	return packed, model, c.dsDevMRR(model), nil
}

// DistillInitialParams returns starting parameters.
func DistillInitialParams(m *Model) ([]float64, error) {
	if m == nil || m.order == nil {
		return nil, fmt.Errorf("distillation requires an ordered omni model")
	}
	fw, hidden := 12, 8
	if m.order.idf != nil {
		fw, hidden = 20, 10
	}
	netLen := fw*hidden + 2*hidden + 1
	params := make([]float64, netLen+8+len(m.scales))
	if len(m.order.net) != netLen {
		return nil, fmt.Errorf("unexpected gate size %d", len(m.order.net))
	}
	copy(params, m.order.net)
	o := m.order
	copy(params[netLen:], []float64{o.front, o.repeat, o.tfLength, o.orderLength, o.position, o.next, o.skip, o.role})
	for i := netLen + 8; i < len(params); i++ {
		params[i] = 1
	}
	return params, nil
}

// DistillStepCheck checks analytic gradients.
func DistillStepCheck(m *Model, texts []string, triples [][3]int, teacherBGE, teacherMini []float32, params []float64, batch []int, indices []int, eps float64) (analytic []float64, numeric []float64, maxErr float64, err error) {
	c, cerr := dsNewDistillContext(m, nil, texts, triples, nil, teacherBGE, teacherMini)
	if cerr != nil {
		return nil, nil, 0, cerr
	}
	if params == nil {
		params = c.initialParams()
	}
	if len(params) != c.paramLen() {
		return nil, nil, 0, fmt.Errorf("distillation parameter length mismatch")
	}
	var batchTriples [][3]int
	if len(batch) == 0 {
		batchTriples = triples
	} else {
		for _, bi := range batch {
			if bi < 0 || bi >= len(triples) {
				return nil, nil, 0, fmt.Errorf("batch triple %d out of range", bi)
			}
			batchTriples = append(batchTriples, triples[bi])
		}
	}
	if len(batchTriples) == 0 {
		return nil, nil, 0, fmt.Errorf("distillation gradient check batch is empty")
	}
	if eps <= 0 {
		eps = 1e-6
	}
	if len(indices) == 0 {
		cand := []int{0, c.poolOffset(), c.poolOffset() + 2, c.poolOffset() + 4}
		found := -1
		for _, t := range batchTriples {
			for _, tid := range t {
				for _, id := range c.ids[tid] {
					if id >= 5 && id < c.vocabSize() && c.initScales[id] > 0 {
						found = id
						break
					}
				}
				if found >= 0 {
					break
				}
			}
			if found >= 0 {
				break
			}
		}
		if found >= 0 {
			cand = append(cand, c.multOffset()+found)
		}
		seen := make(map[int]bool)
		for _, idx := range cand {
			if idx >= 0 && idx < len(params) && !seen[idx] {
				seen[idx] = true
				indices = append(indices, idx)
			}
		}
	}
	for _, idx := range indices {
		if idx < 0 || idx >= len(params) {
			return nil, nil, 0, fmt.Errorf("gradient index %d out of range", idx)
		}
	}
	_, grad, _, _ := c.dsBatchLossAndGrad(params, batchTriples, false, true, false)
	analytic = make([]float64, len(indices))
	numeric = make([]float64, len(indices))
	for pos, idx := range indices {
		analytic[pos] = grad[idx]
		orig := params[idx]
		params[idx] = orig + eps
		lp := dsDistillLossOnly(c, params, batchTriples, false)
		params[idx] = orig - eps
		lm := dsDistillLossOnly(c, params, batchTriples, false)
		params[idx] = orig
		numeric[pos] = (lp - lm) / (2 * eps)
		maxErr = max(maxErr, math.Abs(analytic[pos]-numeric[pos]))
	}
	return analytic, numeric, maxErr, nil
}

type dsFlipEntry struct {
	token int
	dim   int
	flat  int
	score float64
}

// Distill trains distilled models.
func Distill(ctx context.Context, cfg DistillConfig) (*DistillReport, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	cfg = dsNormalizedDistillConfig(cfg)
	if cfg.DataDir == "" {
		return nil, fmt.Errorf("distillation data directory is required")
	}
	if cfg.BasePath == "" {
		return nil, fmt.Errorf("distillation base path is required")
	}
	outDir := cfg.OutDir
	if outDir == "" {
		outDir = "."
	}
	epochs := cfg.Epochs
	if epochs <= 0 {
		epochs = 4
	}
	batchSize := cfg.BatchSize
	if batchSize <= 0 {
		batchSize = 128
	}
	texts, err := dsReadTexts(filepath.Join(cfg.DataDir, "texts.jsonl"))
	if err != nil {
		return nil, err
	}
	train, dev, err := dsReadTriples(filepath.Join(cfg.DataDir, "triples.json"), len(texts))
	if err != nil {
		return nil, err
	}
	bgePath := filepath.Join(cfg.DataDir, "teacher_bge.f32")
	miniPath := filepath.Join(cfg.DataDir, "teacher_minilm.f32")
	teacherDim, err := dsInferTeacherDim(len(texts), bgePath, miniPath)
	if err != nil {
		return nil, err
	}
	teacherBGE, err := dsReadTeacherMatrix(bgePath, len(texts), teacherDim)
	if err != nil {
		return nil, err
	}
	teacherMini, err := dsReadTeacherMatrix(miniPath, len(texts), teacherDim)
	if err != nil {
		return nil, err
	}
	archive, err := os.ReadFile(cfg.BasePath)
	if err != nil {
		return nil, err
	}
	model, err := Decode(archive)
	if err != nil {
		return nil, err
	}
	editable, err := ExtractEditable(archive)
	if err != nil {
		return nil, err
	}
	c, err := dsNewDistillContextWithTeacherDim(model, editable, texts, train, dev, teacherBGE, teacherMini, teacherDim, cfg)
	if err != nil {
		return nil, err
	}
	baselinePacked, _, baselineScore, err := c.dsPackAndEval(c.initialParams(), c.baseSigns)
	if err != nil {
		return nil, err
	}
	// Arm 1: gate, pooling, and scale distillation.
	bestPacked := baselinePacked
	bestScore := baselineScore
	bestEpoch := 0
	params1 := c.initialParams()
	onEpoch := func(epoch int, params []float64) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		packed, _, score, err := c.dsPackAndEval(params, c.baseSigns)
		if err != nil {
			return err
		}
		if score > bestScore {
			bestScore = score
			bestEpoch = epoch
			bestPacked = packed
		}
		return nil
	}
	if err := c.dsTrainParams(ctx, params1, epochs, batchSize, cfg.Seed, false, onEpoch); err != nil {
		return nil, err
	}
	// Arm 2: consensus sign flips, then gate and pooling refinement.
	binaryPacked := baselinePacked
	binaryScore := baselineScore
	bestFlipBps := 0
	c.signs = slices.Clone(c.baseSigns)
	c.dsBuildFeatureCache()
	if len(train) > 0 {
		counts := make([]int, c.vocabSize())
		for _, t := range train {
			for _, tid := range t {
				for _, id := range c.ids[tid] {
					if id >= 0 && id < len(counts) {
						counts[id]++
					}
				}
			}
		}
		anyEligible := false
		for id := 5; id < len(counts); id++ {
			if counts[id] >= 32 {
				anyEligible = true
				break
			}
		}
		if anyEligible {
			steRounds := cfg.STERounds
			if steRounds <= 0 {
				steRounds = 1
			}
			bestSignsOverall := slices.Clone(c.baseSigns)
			for round := 1; round <= steRounds; round++ {
				curSigns := slices.Clone(c.signs)
				prevBinaryScore := binaryScore
				initParams := c.initialParams()
				totalSigns := c.vocabSize() * 512
				first := make([]float64, totalSigns)
				second := make([]float64, totalSigns)
				squares := make([]float64, totalSigns)
				perm := make([]int, len(train))
				for i := range perm {
					perm[i] = i
				}
				sv := uint64(cfg.Seed) + uint64(round-1)*0x9e3779b97f4a7c15
				rng := rand.New(rand.NewPCG(sv^0xa0761d6478bd642f, (sv>>32)^0xe7037ed1a0b428db))
				rng.Shuffle(len(perm), func(i, j int) { perm[i], perm[j] = perm[j], perm[i] })
				step := 0
				for start := 0; start < len(perm); start += batchSize {
					if err := ctx.Err(); err != nil {
						return nil, err
					}
					step++
					end := min(len(perm), start+batchSize)
					batch := make([][3]int, 0, end-start)
					for _, ti := range perm[start:end] {
						batch = append(batch, train[ti])
					}
					_, _, signGrad, touched := c.dsBatchLossAndGrad(initParams, batch, true, true, true)
					target := second
					if step%2 == 1 {
						target = first
					}
					for _, id := range touched {
						base := id * 512
						for d := 0; d < 512; d++ {
							v := signGrad[base+d]
							target[base+d] += v
							squares[base+d] += v * v
						}
					}
				}
				var entries []dsFlipEntry
				for id := 5; id < c.vocabSize(); id++ {
					if counts[id] < 32 {
						continue
					}
					var rowEntries []dsFlipEntry
					for d := 0; d < 512; d++ {
						idx := id*512 + d
						sgn := float64(curSigns[idx])
						if first[idx]*sgn <= 0 || second[idx]*sgn <= 0 {
							continue
						}
						denom := math.Sqrt(squares[idx])
						if denom < 1e-10 {
							denom = 1e-10
						}
						rowEntries = append(rowEntries, dsFlipEntry{token: id, dim: d, flat: idx, score: (first[idx] + second[idx]) * sgn / denom})
					}
					slices.SortFunc(rowEntries, func(a, b dsFlipEntry) int {
						if dd := cmp.Compare(b.score, a.score); dd != 0 {
							return dd
						}
						return cmp.Compare(a.dim, b.dim)
					})
					entries = append(entries, rowEntries[:min(32, len(rowEntries))]...)
				}
				first, second, squares = nil, nil, nil
				slices.SortFunc(entries, func(a, b dsFlipEntry) int {
					if dd := cmp.Compare(b.score, a.score); dd != 0 {
						return dd
					}
					return cmp.Compare(a.flat, b.flat)
				})
				bestFlipScore := math.Inf(-1)
				var bestFlipSigns []float32
				var bestFlipPackedBytes []byte
				bestFlipBpsCandidate := 0
				foundFlip := false
				for _, bps := range []int{25, 50, 100} {
					n := totalSigns * bps / 10000
					if n > len(entries) {
						n = len(entries)
					}
					if n == 0 {
						continue
					}
					signsCand := slices.Clone(curSigns)
					for _, e := range entries[:n] {
						signsCand[e.flat] *= -1
					}
					c.signs = signsCand
					c.dsBuildFeatureCache()
					packed, _, score, err := c.dsPackAndEval(initParams, signsCand)
					if err != nil {
						return nil, err
					}
					if !foundFlip || score > bestFlipScore {
						foundFlip = true
						bestFlipScore = score
						bestFlipSigns = slices.Clone(signsCand)
						bestFlipPackedBytes = packed
						bestFlipBpsCandidate = bps
					}
				}
				if foundFlip {
					c.signs = bestFlipSigns
					c.dsBuildFeatureCache()
					paramsRef := c.initialParams()
					if err := c.dsTrainParams(ctx, paramsRef, 1, batchSize, cfg.Seed+7919, true, nil); err != nil {
						return nil, err
					}
					refinedPacked, _, refinedScore, err := c.dsPackAndEval(paramsRef, bestFlipSigns)
					if err != nil {
						return nil, err
					}
					if bestFlipScore > binaryScore {
						binaryScore = bestFlipScore
						binaryPacked = bestFlipPackedBytes
						bestFlipBps = bestFlipBpsCandidate
					}
					if refinedScore > binaryScore {
						binaryScore = refinedScore
						binaryPacked = refinedPacked
						bestFlipBps = bestFlipBpsCandidate
					}
				}
				improved := foundFlip && binaryScore > prevBinaryScore
				if improved {
					bestSignsOverall = slices.Clone(bestFlipSigns)
					c.signs = slices.Clone(bestFlipSigns)
				} else {
					c.signs = slices.Clone(bestSignsOverall)
				}
				c.dsBuildFeatureCache()
				if !improved {
					break
				}
			}
			c.signs = slices.Clone(c.baseSigns)
			c.dsBuildFeatureCache()
		}
	}
	// Arm 3: interaction weights on held-out dev triples.
	distillModel, err := Decode(bestPacked)
	if err != nil {
		return nil, err
	}
	bestInter := InteractionConfig{}
	bestInterScore := math.Inf(-1)
	for _, aw := range []float64{0, .05, .10, .15} {
		for _, ap := range []float64{0, .05, .10, .15} {
			score := 0.
			if len(dev) > 0 {
				cache := make(map[int][]float64)
				get := func(id int) []float64 {
					if v, ok := cache[id]; ok {
						return v
					}
					emb := distillModel.EmbedInteractions(texts[id], aw, ap)
					v := make([]float64, len(emb))
					for i, x := range emb {
						v[i] = float64(x)
					}
					cache[id] = v
					return v
				}
				score = dsDevMRRFromGetter(dev, get)
			}
			if score > bestInterScore {
				bestInterScore = score
				bestInter = InteractionConfig{AlphaWhole: aw, AlphaPairs: ap, DevMRR10: score}
			}
		}
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return nil, err
	}
	if len(bestPacked) > MaxBudgetBytes || len(binaryPacked) > MaxBudgetBytes {
		return nil, fmt.Errorf("packed omni exceeds %d bytes", MaxBudgetBytes)
	}
	retDistillPath := filepath.Join(outDir, "omni-563k-retdistill.omni")
	retBinaryPath := filepath.Join(outDir, "omni-563k-retbinary.omni")
	interactionsPath := filepath.Join(outDir, "retdistill-interactions.json")
	devReportPath := filepath.Join(outDir, "retdistill-dev.json")
	if err := os.WriteFile(retDistillPath, bestPacked, 0o644); err != nil {
		return nil, err
	}
	if err := os.WriteFile(retBinaryPath, binaryPacked, 0o644); err != nil {
		return nil, err
	}
	interData, err := json.MarshalIndent(bestInter, "", "  ")
	if err != nil {
		return nil, err
	}
	interData = append(interData, '\n')
	if err := os.WriteFile(interactionsPath, interData, 0o644); err != nil {
		return nil, err
	}
	report := &DistillReport{
		BasePath:         cfg.BasePath,
		RetDistillPath:   retDistillPath,
		RetBinaryPath:    retBinaryPath,
		InteractionsPath: interactionsPath,
		DevReportPath:    devReportPath,
		RetDistillBytes:  int64(len(bestPacked)),
		RetBinaryBytes:   int64(len(binaryPacked)),
		TrainTriples:     len(train),
		DevTriples:       len(dev),
		BestEpoch:        bestEpoch,
		BestFlipBps:      bestFlipBps,
		BaselineDevMRR10: baselineScore,
		DistillDevMRR10:  bestScore,
		BinaryDevMRR10:   binaryScore,
		Interactions:     bestInter,
		ShortPooling:     cfg.ShortPooling,
		RetentionWeight:  cfg.RetentionWeight,
		TeacherDim:       teacherDim,
	}
	reportData, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		return nil, err
	}
	reportData = append(reportData, '\n')
	if err := os.WriteFile(devReportPath, reportData, 0o644); err != nil {
		return nil, err
	}
	return report, nil
}
