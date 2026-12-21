package mistral

import "fmt"

// BatchExpertUnion builds a deterministic union and translates each route to union indexes.
func BatchExpertUnion(routes [][]int) ([]int, [][]int) {
	set := map[int]struct{}{}
	for _, r := range routes {
		for _, id := range r {
			set[id] = struct{}{}
		}
	}
	ids := make([]int, 0, len(set))
	for id := range set {
		ids = append(ids, id)
	}
	sortInts(ids)
	indexes := make(map[int]int, len(ids))
	for i, id := range ids {
		indexes[id] = i
	}
	out := make([][]int, len(routes))
	for i, r := range routes {
		out[i] = make([]int, len(r))
		for j, id := range r {
			out[i][j] = indexes[id]
		}
	}
	return ids, out
}

func sortInts(a []int) {
	for i := 1; i < len(a); i++ {
		v := a[i]
		j := i
		for j > 0 && a[j-1] > v {
			a[j] = a[j-1]
			j--
		}
		a[j] = v
	}
}

// ApplyBatchedLinear uses a device batched kernel when available; false signals scalar fallback.
func ApplyBatchedLinear(dev Device, w *gpuWeight, rows, cols, batch int, x []float32) ([]float32, bool, error) {
	return applyMatMul(dev, w, rows, cols, batch, x)
}

// PrefillBatchedLinear executes a dense linear projection over batch tokens via
// ApplyBatchedLinear when a batched device kernel is available, falling back to
// scalarFn token-by-token otherwise. Returns (out[batch*rows], usedBatched, err).
func PrefillBatchedLinear(
	dev Device,
	w *gpuWeight,
	rows, cols, batch int,
	x []float32,
	scalarFn func(rowX []float32) ([]float32, error),
) ([]float32, bool, error) {
	if rows <= 0 || cols <= 0 || batch <= 0 || len(x) != batch*cols {
		return nil, false, fmt.Errorf("mistral: invalid batched linear shape (rows=%d cols=%d batch=%d len=%d)", rows, cols, batch, len(x))
	}
	if dev != nil && w != nil && batch > 1 {
		out, used, err := ApplyBatchedLinear(dev, w, rows, cols, batch, x)
		if err != nil {
			return nil, used, err
		}
		if used {
			return out, true, nil
		}
	}
	if scalarFn == nil {
		return nil, false, fmt.Errorf("mistral: scalar fallback required for batched linear")
	}
	out := make([]float32, batch*rows)
	for b := 0; b < batch; b++ {
		rowOut, err := scalarFn(x[b*cols : (b+1)*cols])
		if err != nil {
			return nil, false, err
		}
		if len(rowOut) != rows {
			return nil, false, fmt.Errorf("mistral: scalar linear returned %d values, want %d", len(rowOut), rows)
		}
		copy(out[b*rows:(b+1)*rows], rowOut)
	}
	return out, false, nil
}

// PrefillBatchedMoE groups routed experts across a tile via BatchExpertUnion so
// each active expert weight is read and invoked ONCE per tile instead of once per
// token. applyExpert receives the expertID, stacked activations [count, dim], and
// token count, returning stacked outputs [count, dim]. Returns (out[batch*dim],
// uniqueExpertCount, err).
func PrefillBatchedMoE(
	routes [][]int,
	weights [][]float32,
	x []float32,
	dim int,
	applyExpert func(expertID int, tokensX []float32, tokenCount int) ([]float32, error),
) ([]float32, int, error) {
	batch := len(routes)
	if batch == 0 || dim <= 0 || len(x) != batch*dim || len(weights) != batch || applyExpert == nil {
		return nil, 0, fmt.Errorf("mistral: invalid batched MoE arguments")
	}
	for b := 0; b < batch; b++ {
		if len(routes[b]) != len(weights[b]) {
			return nil, 0, fmt.Errorf("mistral: route/weight length mismatch at token %d", b)
		}
	}
	unionIDs, mapped := BatchExpertUnion(routes)
	if len(unionIDs) == 0 {
		return make([]float32, batch*dim), 0, nil
	}

	type routeRef struct {
		tok int
		w   float32
	}
	buckets := make([][]routeRef, len(unionIDs))
	for b := 0; b < batch; b++ {
		for j, uIdx := range mapped[b] {
			buckets[uIdx] = append(buckets[uIdx], routeRef{tok: b, w: weights[b][j]})
		}
	}

	out := make([]float32, batch*dim)
	var batchX []float32
	for uIdx, expertID := range unionIDs {
		refs := buckets[uIdx]
		if len(refs) == 0 {
			continue
		}
		need := len(refs) * dim
		if cap(batchX) < need {
			batchX = make([]float32, need)
		}
		bx := batchX[:need]
		for i, ref := range refs {
			copy(bx[i*dim:(i+1)*dim], x[ref.tok*dim:(ref.tok+1)*dim])
		}
		ey, err := applyExpert(expertID, bx, len(refs))
		if err != nil {
			return nil, len(unionIDs), err
		}
		if len(ey) != need {
			return nil, len(unionIDs), fmt.Errorf("mistral: expert %d returned %d floats, want %d", expertID, len(ey), need)
		}
		for i, ref := range refs {
			dst := out[ref.tok*dim : (ref.tok+1)*dim]
			src := ey[i*dim : (i+1)*dim]
			w := ref.w
			for d := 0; d < dim; d++ {
				dst[d] += src[d] * w
			}
		}
	}
	return out, len(unionIDs), nil
}

// PrefillTileBatch evaluates prompt tokens in bounded tiles using runTile,
// returning the final token's logits.
func PrefillTileBatch(tokens []int, tileSize int, runTile func(tile []int) ([]float32, error)) ([]float32, error) {
	if runTile == nil || len(tokens) == 0 || tileSize <= 0 {
		return nil, fmt.Errorf("mistral: invalid prefill tile arguments")
	}
	var logits []float32
	for start := 0; start < len(tokens); start += tileSize {
		end := min(len(tokens), start+tileSize)
		v, err := runTile(tokens[start:end])
		if err != nil {
			return nil, err
		}
		logits = v
	}
	return logits, nil
}

// PrefillBatched processes prompt tokens in bounded tiles via runTile when
// provided, or falls back to token-by-token PrefillPromptTokens otherwise.
func PrefillBatched(tokens []int, tileSize int, runTile func(tile []int) ([]float32, error), stepFn func(int) ([]float32, error)) ([]float32, error) {
	if runTile != nil {
		return PrefillTileBatch(tokens, tileSize, runTile)
	}
	return PrefillPromptTokens(stepFn, tokens, tileSize)
}

// PrefillPromptTokens evaluates prompt tokens in bounded tiles and returns final logits.
func PrefillPromptTokens(stepFn func(int) ([]float32, error), tokens []int, tileSize int) ([]float32, error) {
	if stepFn == nil || len(tokens) == 0 || tileSize <= 0 {
		return nil, fmt.Errorf("mistral: invalid prefill arguments")
	}
	var logits []float32
	for start := 0; start < len(tokens); start += tileSize {
		end := min(len(tokens), start+tileSize)
		for _, tok := range tokens[start:end] {
			v, e := stepFn(tok)
			if e != nil {
				return nil, e
			}
			logits = v
		}
	}
	return logits, nil
}

// MistralPromptLookupDraft finds a repeated recent 2/3-token n-gram and drafts its continuation.
func MistralPromptLookupDraft(history []int, maxDraft int) []int {
	if maxDraft <= 0 || len(history) < 4 {
		return nil
	}
	n := len(history)
	for width := 3; width >= 2; width-- {
		if n < width+1 {
			continue
		}
		suffix := history[n-width-1 : n-1]
		for start := 0; start+width < n-width; start++ {
			match := true
			for j := 0; j < width; j++ {
				if history[start+j] != suffix[j] {
					match = false
					break
				}
			}
			if match {
				end := min(maxDraft, n-(start+width))
				if end <= 0 {
					return nil
				}
				return append([]int(nil), history[start+width:start+width+end]...)
			}
		}
	}
	return nil
}
