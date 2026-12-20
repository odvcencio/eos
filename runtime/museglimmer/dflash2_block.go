package museglimmer

import (
	"fmt"
	"math"
	"runtime"
	"slices"
	"sync"
)

// applyRows reuses each INT8 weight row across all positions before moving
// to the next row. Never unpack the whole assistant or replicate its weights.
func (m *draftLinear) applyRows(x [][]float32) [][]float32 {
	out := make([][]float32, len(x))
	if m.q8 == nil || len(x) == 1 {
		for i := range x {
			out[i] = m.apply(x[i])
		}
		return out
	}
	q := m.q8
	for i := range out {
		out[i] = make([]float32, q.Rows)
	}
	var wg sync.WaitGroup
	step := max(1, (q.Rows+runtime.GOMAXPROCS(0)-1)/runtime.GOMAXPROCS(0))
	for start := 0; start < q.Rows; start += step {
		wg.Add(1)
		go func(start int) {
			defer wg.Done()
			for r := start; r < min(start+step, q.Rows); r++ {
				row := q.Q8[r*q.Cols : (r+1)*q.Cols]
				for i, in := range x {
					out[i][r] = dotInt8F32(row, in) * q.Scales[r]
				}
			}
		}(start)
	}
	wg.Wait()
	return out
}

// draftRows keeps the anchor and masks separate. Position zero is the target
// context, position one the anchor, and the remaining rows use the target's
// mask embedding. The common position offset cancels out of rotary scores.
func (d *RealDFlash2Drafter) draftRows(anchor, mask []float32, taps [][]float32, count int) [][]float32 {
	c := d.Config
	h := c.HiddenSize
	if h <= 0 || len(anchor) != h || len(taps) != len(d.targetIDs) || len(taps) == 0 ||
		len(d.layers) != c.NumHiddenLayers || len(d.layers) == 0 || d.fc.cols != len(taps)*h || d.fc.rows != h ||
		count < 0 || count > 0 && (count >= c.DFlashConfig.BlockSize || len(mask) != h) {
		return nil
	}
	concat := make([]float32, 0, d.fc.cols)
	for _, tap := range taps {
		if len(tap) != h {
			return nil
		}
		concat = append(concat, tap...)
	}
	context := d.fc.apply(concat)
	if d.hiddenNorm != nil {
		context = norm(context, d.hiddenNorm, c.RMSNormEps)
	}
	x := make([][]float32, count+1)
	x[0] = slices.Clone(anchor)
	for pos := 1; pos < len(x); pos++ {
		x[pos] = slices.Clone(mask)
	}
	for i := range d.layers {
		l := &d.layers[i]
		y, delta := l.attentionConv.prepareRows(x, l.inputNorm, c)
		att := l.attentionRows(y, context, c, d.theta)
		l.attentionConv.addRows(x, att, delta, c)
		y, delta = l.mlpConv.prepareRows(x, l.postNorm, c)
		gate, up := l.gate.applyRows(y), l.up.applyRows(y)
		for pos, row := range gate {
			for j, v := range row {
				row[j] = v / (1 + float32(math.Exp(-float64(v)))) * up[pos][j]
			}
		}
		l.mlpConv.addRows(x, l.down.applyRows(gate), delta, c)
	}
	if d.normW != nil {
		for i := range x {
			x[i] = norm(x[i], d.normW, c.RMSNormEps)
		}
	}
	return x
}

// Both halves of a layer's dynamic grouped convolution use coefficients
// predicted from the same normalized input. Tap t looks back t positions.
func (conv *draftConv) filter(x, delta [][]float32, side int, c AssistantConfig) [][]float32 {
	h, group, k := c.HiddenSize, c.DFlashConfig.ConvGroupSize, c.DFlashConfig.ConvKernelSize
	out := make([][]float32, len(x))
	for pos := range x {
		out[pos] = make([]float32, h)
		for lag := 0; lag < k && lag <= pos; lag++ {
			tap := side*k + lag
			base := conv.base[tap*h:]
			d := delta[pos][tap*(h/group):]
			for ch, v := range x[pos-lag] {
				out[pos][ch] += v * (base[ch] + d[ch/group])
			}
		}
	}
	return out
}

func (conv *draftConv) prepareRows(x [][]float32, weight []float32, c AssistantConfig) ([][]float32, [][]float32) {
	y := make([][]float32, len(x))
	for i := range x {
		y[i] = norm(x[i], weight, c.RMSNormEps)
	}
	if conv.base == nil {
		return y, nil
	}
	delta := conv.proj.applyRows(y)
	return conv.filter(y, delta, 0, c), delta
}

func (conv *draftConv) addRows(x, y, delta [][]float32, c AssistantConfig) {
	if conv.base != nil {
		y = conv.filter(y, delta, 1, c)
	}
	for i := range x {
		for j, v := range y[i] {
			x[i][j] += v
		}
	}
}

func draftRoPEAt(x []float32, theta float64, pos int) {
	half := len(x) / 2
	for i := 0; i < half; i++ {
		s, c := math.Sincos(float64(pos) * math.Pow(theta, -float64(i)/float64(half)))
		u, v := float64(x[i]), float64(x[i+half])
		x[i], x[i+half] = float32(c*u-s*v), float32(s*u+c*v)
	}
}

// Glimmer's assistant uses noncausal grouped-query attention over the entire
// draft block and the available target context. No draft KV survives a call.
func (l *draftLayer) attentionRows(x [][]float32, context []float32, c AssistantConfig, theta float64) [][]float32 {
	kv := append([][]float32{context}, x...)
	keys, vals, queries := l.k.applyRows(kv), l.v.applyRows(kv), l.q.applyRows(x)
	dim, group := c.HeadDim, c.NumAttentionHeads/c.NumKeyValueHeads
	scale := 1 / math.Sqrt(float64(dim))
	for pos, key := range keys {
		for i := 0; i < len(key); i += dim {
			k := key[i : i+dim]
			copy(k, norm(k, l.kNorm, c.RMSNormEps))
			draftRoPEAt(k, theta, pos)
		}
	}
	scores := make([]float64, len(keys))
	for pos, q := range queries {
		for head := 0; head < c.NumAttentionHeads; head++ {
			offset := (head / group) * dim
			view := q[head*dim:][:dim]
			query := norm(view, l.qNorm, c.RMSNormEps)
			draftRoPEAt(query, theta, pos+1)
			maximum := math.Inf(-1)
			for i, row := range keys {
				k := row[offset:][:dim]
				var score float64
				for j, v := range query {
					score += float64(v) * float64(k[j])
				}
				scores[i] = score * scale
				maximum = math.Max(maximum, scores[i])
			}
			var total float64
			for i, s := range scores {
				scores[i] = math.Exp(s - maximum)
				total += scores[i]
			}
			clear(view)
			for i, s := range scores {
				p := float32(s / total)
				for j, v := range vals[i][offset:][:dim] {
					view[j] += p * v
				}
			}
		}
	}
	return l.o.applyRows(queries)
}

// ResetContext clears the CPU reference sliding-window context KV cache.
func (d *RealDFlash2Drafter) ResetContext() {
	if d == nil {
		return
	}
	d.ctxLen = 0
}

func (d *RealDFlash2Drafter) ensureContextCache() int {
	w := d.Config.EffectiveSlidingWindow()
	if w < 1 {
		w = 1
	}
	kvDim := d.Config.NumKeyValueHeads * d.Config.HeadDim
	if d.ctxWindow == w && len(d.kCache) == len(d.layers) && len(d.vCache) == len(d.layers) {
		return w
	}
	d.ctxWindow = w
	d.ctxLen = 0
	d.kCache = make([][][]float32, len(d.layers))
	d.vCache = make([][][]float32, len(d.layers))
	for i := range d.layers {
		d.kCache[i] = make([][]float32, w)
		d.vCache[i] = make([][]float32, w)
		for s := 0; s < w; s++ {
			d.kCache[i][s] = make([]float32, kvDim)
			d.vCache[i][s] = make([]float32, kvDim)
		}
	}
	return w
}

// IngestContext projects committed target tap rows ([row][tapIdx][H]) through
// fc + hiddenNorm + per-layer k_proj/v_proj (+ kNorm & RoPE at sequence pos)
// into the sliding-window ring cache.
func (d *RealDFlash2Drafter) IngestContext(tapsByRow [][][]float32) error {
	if d == nil || len(tapsByRow) == 0 {
		return nil
	}
	c := d.Config
	h := c.HiddenSize
	if h <= 0 || len(d.targetIDs) == 0 || len(d.layers) != c.NumHiddenLayers || len(d.layers) == 0 ||
		d.fc.cols != len(d.targetIDs)*h || d.fc.rows != h {
		return fmt.Errorf("dflash2: invalid drafter geometry for context ingest")
	}
	w := d.ensureContextCache()
	ctxRows := make([][]float32, len(tapsByRow))
	concat := make([]float32, d.fc.cols)
	for r, taps := range tapsByRow {
		if len(taps) != len(d.targetIDs) {
			return fmt.Errorf("dflash2: row %d has %d taps, want %d", r, len(taps), len(d.targetIDs))
		}
		off := 0
		for ti, tap := range taps {
			if len(tap) != h {
				return fmt.Errorf("dflash2: row %d tap %d len %d, want %d", r, ti, len(tap), h)
			}
			copy(concat[off:off+h], tap)
			off += h
		}
		ctx := d.fc.apply(concat)
		if d.hiddenNorm != nil {
			ctx = norm(ctx, d.hiddenNorm, c.RMSNormEps)
		}
		ctxRows[r] = ctx
	}
	dim := c.HeadDim
	ctxStart := d.ctxLen
	for li := range d.layers {
		l := &d.layers[li]
		keys := l.k.applyRows(ctxRows)
		vals := l.v.applyRows(ctxRows)
		for r := range ctxRows {
			pos := ctxStart + r
			slot := pos % w
			kRow := keys[r]
			for i := 0; i < len(kRow); i += dim {
				kh := kRow[i : i+dim]
				copy(kh, norm(kh, l.kNorm, c.RMSNormEps))
				draftRoPEAt(kh, d.theta, pos)
			}
			copy(d.kCache[li][slot], kRow)
			copy(d.vCache[li][slot], vals[r])
		}
	}
	d.ctxLen = ctxStart + len(tapsByRow)
	return nil
}

// draftRowsWithContext ingests any newly committed target taps into the
// persistent sliding-window context KV ring, then drafts [anchor, mask_1..mask_count]
// attending non-causally over all visible cached context keys plus the block itself.
func (d *RealDFlash2Drafter) draftRowsWithContext(anchor, mask []float32, newTaps [][][]float32, count int) [][]float32 {
	c := d.Config
	h := c.HiddenSize
	if h <= 0 || len(anchor) != h || len(d.targetIDs) == 0 ||
		len(d.layers) != c.NumHiddenLayers || len(d.layers) == 0 || d.fc.cols != len(d.targetIDs)*h || d.fc.rows != h ||
		count < 0 || (count > 0 && (count >= c.DFlashConfig.BlockSize || len(mask) != h)) {
		return nil
	}
	if len(newTaps) > 0 {
		if err := d.IngestContext(newTaps); err != nil {
			return nil
		}
	}
	w := d.ensureContextCache()
	totalCtx := d.ctxLen
	x := make([][]float32, count+1)
	x[0] = slices.Clone(anchor)
	for pos := 1; pos < len(x); pos++ {
		x[pos] = slices.Clone(mask)
	}
	for i := range d.layers {
		l := &d.layers[i]
		y, delta := l.attentionConv.prepareRows(x, l.inputNorm, c)
		att := l.attentionRowsWithCache(y, d.kCache[i], d.vCache[i], totalCtx, w, c, d.theta)
		l.attentionConv.addRows(x, att, delta, c)
		y, delta = l.mlpConv.prepareRows(x, l.postNorm, c)
		gate, up := l.gate.applyRows(y), l.up.applyRows(y)
		for pos, row := range gate {
			for j, v := range row {
				row[j] = v / (1 + float32(math.Exp(-float64(v)))) * up[pos][j]
			}
		}
		l.mlpConv.addRows(x, l.down.applyRows(gate), delta, c)
	}
	if d.normW != nil {
		for i := range x {
			x[i] = norm(x[i], d.normW, c.RMSNormEps)
		}
	}
	return x
}

func (l *draftLayer) attentionRowsWithCache(x [][]float32, kCache, vCache [][]float32, totalCtx, window int, c AssistantConfig, theta float64) [][]float32 {
	kBlk, vBlk, queries := l.k.applyRows(x), l.v.applyRows(x), l.q.applyRows(x)
	dim, group := c.HeadDim, c.NumAttentionHeads/c.NumKeyValueHeads
	scale := 1 / math.Sqrt(float64(dim))
	for pos, key := range kBlk {
		for i := 0; i < len(key); i += dim {
			k := key[i : i+dim]
			copy(k, norm(k, l.kNorm, c.RMSNormEps))
			draftRoPEAt(k, theta, totalCtx+pos)
		}
	}
	activeCtx := min(totalCtx, window)
	startPos := totalCtx - activeCtx
	scores := make([]float64, activeCtx+len(kBlk))
	for pos, q := range queries {
		qPos := totalCtx + pos
		for head := 0; head < c.NumAttentionHeads; head++ {
			offset := (head / group) * dim
			view := q[head*dim:][:dim]
			query := norm(view, l.qNorm, c.RMSNormEps)
			draftRoPEAt(query, theta, qPos)
			maximum := math.Inf(-1)
			nScores := 0
			for p := startPos; p < totalCtx; p++ {
				if qPos-p >= window {
					scores[nScores] = math.Inf(-1)
					nScores++
					continue
				}
				k := kCache[p%window][offset:][:dim]
				var score float64
				for j, v := range query {
					score += float64(v) * float64(k[j])
				}
				sc := score * scale
				scores[nScores] = sc
				maximum = math.Max(maximum, sc)
				nScores++
			}
			for _, row := range kBlk {
				k := row[offset:][:dim]
				var score float64
				for j, v := range query {
					score += float64(v) * float64(k[j])
				}
				sc := score * scale
				scores[nScores] = sc
				maximum = math.Max(maximum, sc)
				nScores++
			}
			var total float64
			for i := 0; i < nScores; i++ {
				if math.IsInf(scores[i], -1) {
					scores[i] = 0
					continue
				}
				scores[i] = math.Exp(scores[i] - maximum)
				total += scores[i]
			}
			clear(view)
			idx := 0
			for p := startPos; p < totalCtx; p++ {
				if scores[idx] != 0 {
					wt := float32(scores[idx] / total)
					for j, v := range vCache[p%window][offset:][:dim] {
						view[j] += wt * v
					}
				}
				idx++
			}
			for _, row := range vBlk {
				wt := float32(scores[idx] / total)
				for j, v := range row[offset:][:dim] {
					view[j] += wt * v
				}
				idx++
			}
		}
	}
	return l.o.applyRows(queries)
}

// selectCandidate shortlists the target LM head's top-k logits, then adds
// the learned transition score conditioned on the previous chosen token.
func (d *RealDFlash2Drafter) selectCandidate(hidden, logits []float32, prev int, multiplier float32) int {
	return d.selectCandidateScaled(hidden, logits, prev, multiplier, 0)
}

func (d *RealDFlash2Drafter) selectCandidateScaled(hidden, logits []float32, prev int, multiplier, softcap float32) int {
	c := d.Config.DFlashConfig
	k, rank := min(c.SelectorTopK, len(logits)), c.SelectorRank
	if len(logits) != d.Config.VocabSize || prev < 0 || prev >= len(logits) {
		return -1
	}
	var z []float32
	if rank > 0 {
		if k <= 0 || d.hiddenProj.rows != rank || d.hiddenProj.cols != len(hidden) ||
			len(d.predBook) != len(logits)*rank || len(d.succBook) != len(logits)*rank {
			return -1
		}
		z = d.hiddenProj.apply(hidden)
		pred := d.predBook[prev*rank:][:rank]
		for i := range z {
			z[i] *= pred[i]
		}
	} else {
		k = 1
	}
	ids := make([]int, 0, k)
	for id, logit := range logits {
		if math.IsNaN(float64(logit)) || math.IsInf(float64(logit), 0) {
			return -1
		}
		if len(ids) == k {
			if logit <= logits[ids[k-1]] {
				continue
			}
			ids = ids[:k-1]
		}
		i := len(ids)
		ids = append(ids, id)
		for i > 0 && logit > logits[ids[i-1]] {
			ids[i] = ids[i-1]
			i--
		}
		ids[i] = id
	}
	if multiplier == 0 {
		multiplier = 1
	}
	best, score := -1, float32(math.Inf(-1))
	for _, id := range ids {
		s := logits[id] * multiplier
		if softcap > 0 {
			s = softcap * float32(math.Tanh(float64(s/softcap)))
		}
		for i, v := range z {
			s += v * d.succBook[id*rank+i]
		}
		if math.IsNaN(float64(s)) || math.IsInf(float64(s), 0) {
			return -1
		}
		if s > score {
			best, score = id, s
		}
	}
	return best
}

func proposeWithTarget(drafter TokenDrafter, anchor []float32, taps [][]float32, history []int, maxDraft, vocab int,
	embed func(int) ([]float32, error), logits func([]float32) ([]float32, error), multiplier float32) ([]int, error) {
	d, ok := drafter.(*RealDFlash2Drafter)
	if !ok || d == nil || d.synthetic != nil {
		return drafter.Propose(anchor, taps, history, maxDraft), nil
	}
	if maxDraft <= 0 || len(history) == 0 {
		return nil, nil
	}
	c := d.Config.DFlashConfig
	if c.MaskTokenID < 0 || c.MaskTokenID >= vocab || d.Config.VocabSize != vocab || c.BlockSize < 2 || len(anchor) != d.Config.HiddenSize {
		return lookupDraft(history, maxDraft), nil
	}
	mask, err := embed(c.MaskTokenID)
	if err != nil {
		return nil, fmt.Errorf("DFlash-2 mask embedding: %w", err)
	}
	count := min(maxDraft, c.BlockSize-1)
	rows := d.draftRows(anchor, mask, taps, count)
	if len(rows) != count+1 {
		return lookupDraft(history, maxDraft), nil
	}
	prev := history[len(history)-1]
	draft := make([]int, 0, count)
	for _, h := range rows[1:] {
		unary, err := logits(h)
		if err != nil {
			return nil, fmt.Errorf("DFlash-2 target LM head: %w", err)
		}
		id := d.selectCandidate(h, unary, prev, multiplier)
		if id < 0 {
			return lookupDraft(history, maxDraft), nil
		}
		draft = append(draft, id)
		prev = id
	}
	return draft, nil
}
