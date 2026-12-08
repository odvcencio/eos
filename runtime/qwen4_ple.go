package eosruntime

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"sync"

	"m31labs.dev/eos/runtime/backend"
)

type qwen4PLE struct {
	read                 Qwen4TensorReader
	prefix               string
	key, value           *LinearWeight
	norms                [3][]float32
	conv                 []float32
	mult, offsets, sizes []int64
	shardNames           []string
	rowsPerShard         int64
	width, embedWidth    int
	heads, ngram, eos    int
	kernel, history      int
	eps                  float32
}

type qwen4PLEState struct {
	tokens []int
	conv   []float32
}

// Qwen4TensorRow identifies an embedding row to stage before a decoder step.
type Qwen4TensorRow struct {
	Tensor string
	Index  int64
}

// Qwen4TensorBatchReader loads multiple prepared leading-axis tensor rows in one pass.
type Qwen4TensorBatchReader func(rows []Qwen4TensorRow) ([]SafeTensorData, error)

func newQwen4PLE(cfg Qwen4TextConfig, read Qwen4TensorReader, prefix string, format WeightQuantFormat) (*qwen4PLE, error) {
	heads := (cfg.NGramSize - 1) * cfg.NGramHeads
	if cfg.NGramSize < 2 || heads <= 0 || cfg.PLEWidth < heads || cfg.PLEWidth%heads != 0 || cfg.PLEConvWidth < 1 {
		return nil, fmt.Errorf("invalid Qwen4 PLE geometry")
	}
	p := &qwen4PLE{read: read, prefix: prefix + "ple_embedding.", width: cfg.HiddenSize, embedWidth: cfg.PLEWidth,
		heads: cfg.NGramHeads, ngram: cfg.NGramSize, eos: cfg.EndToken, kernel: cfg.PLEConvWidth,
		history: (cfg.PLEConvWidth - 1) * cfg.NGramSize, eps: cfg.RMSNormEpsilon}
	var err error
	p.mult, err = qwen4IntVector(read, p.prefix+"layer_multipliers", p.ngram)
	if err != nil {
		return nil, err
	}
	p.offsets, err = qwen4IntVector(read, p.prefix+"ngram_heads_offsets", heads)
	if err != nil {
		return nil, err
	}
	p.sizes, err = qwen4IntVector(read, p.prefix+"ngram_heads_vocab_sizes", heads)
	if err != nil {
		return nil, err
	}
	var totalRows int64
	for i, size := range p.sizes {
		if size <= 0 || p.offsets[i] != totalRows || totalRows > math.MaxInt64-size {
			return nil, fmt.Errorf("invalid Qwen4 n-gram partition %d", i)
		}
		totalRows += size
	}
	if cfg.NGramShards > 0 {
		divisor := int64(max(1, cfg.NGramDivisor))
		padded := ((totalRows + divisor - 1) / divisor) * divisor
		p.rowsPerShard = (padded + int64(cfg.NGramShards) - 1) / int64(cfg.NGramShards)
		p.shardNames = make([]string, cfg.NGramShards)
		for s := range p.shardNames {
			p.shardNames[s] = fmt.Sprintf("%sngram_embedding.shard_%d.weight", p.prefix, s)
		}
	}
	streamsWidth := cfg.HiddenSize * cfg.ResidualStreams
	p.key, err = qwen4MatrixFormat(read, prefix+"key_proj.weight", nil, streamsWidth, p.embedWidth, format)
	if err != nil {
		return nil, err
	}
	p.value, err = qwen4MatrixFormat(read, prefix+"value_proj.weight", nil, p.width, p.embedWidth, format)
	if err != nil {
		return nil, err
	}
	for i, name := range []string{"norm_key", "norm_query", "norm_conv"} {
		p.norms[i], err = qwen4Tensor(read, prefix+name+".weight", nil, int64(streamsWidth))
		if err != nil {
			return nil, err
		}
		for j := range p.norms[i] {
			p.norms[i][j]++
		}
	}
	p.conv, err = qwen4Tensor(read, prefix+"conv1d.weight", nil, int64(streamsWidth), 1, int64(p.kernel))
	return p, err
}

func qwen4IntVector(read Qwen4TensorReader, name string, count int) ([]int64, error) {
	tensor, err := read(name, nil)
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", name, err)
	}
	if tensor.DType != "I64" || !slices.Equal(tensor.Shape, []int64{int64(count)}) || len(tensor.Bytes) != count*8 {
		return nil, fmt.Errorf("invalid Qwen4 integer vector %s", name)
	}
	values := make([]int64, count)
	for i := range values {
		values[i] = int64(binary.LittleEndian.Uint64(tensor.Bytes[i*8:]))
	}
	return values, nil
}

func (p *qwen4PLE) rows(token int, previous []int) []int64 {
	shifted := make([]int, p.ngram)
	shifted[0] = token
	for i := 1; i < len(shifted); i++ {
		shifted[i] = p.eos
		if i <= len(previous) && (i == 1 || shifted[i-1] != p.eos) {
			shifted[i] = previous[len(previous)-i]
		}
	}
	rows := make([]int64, len(p.sizes))
	mixed := int64(shifted[0]) * p.mult[0]
	for distance := 1; distance < p.ngram; distance++ {
		mixed ^= int64(shifted[distance]) * p.mult[distance]
		firstHead := (distance - 1) * p.heads
		for head := firstHead; head < firstHead+p.heads; head++ {
			remainder := mixed % p.sizes[head]
			if remainder < 0 {
				remainder += p.sizes[head]
			}
			rows[head] = p.offsets[head] + remainder
		}
	}
	return rows
}

func (p *qwen4PLE) step(streams []float32, token int, state *qwen4PLEState) error {
	embeddings := make([]float32, p.embedWidth)
	if err := p.readEmbeddings(embeddings, token, state.tokens); err != nil {
		return err
	}
	keys, value := make([]float32, len(streams)), make([]float32, p.width)
	queries, gated := make([]float32, p.width), make([]float32, len(streams))
	p.key.MatVec(keys, embeddings, nil)
	p.value.MatVec(value, embeddings, nil)
	invSqrt := float32(1 / math.Sqrt(float64(p.width)))
	for start := 0; start < len(streams); start += p.width {
		end := start + p.width
		rmsNormInto(keys[start:end], keys[start:end], p.norms[0][start:end], p.eps)
		rmsNormInto(queries, streams[start:end], p.norms[1][start:end], p.eps)
		score := backend.DotF32(keys[start:end], queries) * invSqrt
		gate := float32(math.Copysign(math.Sqrt(max(1e-6, math.Abs(float64(score)))), float64(score)))
		if score == 0 {
			gate = 0
		}
		weight := qwen4Sigmoid(gate)
		for i, v := range value {
			gated[start+i] = v * weight
			streams[start+i] += gated[start+i]
		}
		rmsNormInto(gated[start:end], gated[start:end], p.norms[2][start:end], p.eps)
	}
	for channel, cur := range gated {
		weights := p.conv[channel*p.kernel : (channel+1)*p.kernel]
		history := state.conv[channel*p.history : (channel+1)*p.history]
		var sum float32
		for j := 0; j < p.kernel-1; j++ {
			sum += history[j*p.ngram] * weights[j]
		}
		sum += cur * weights[p.kernel-1]
		streams[channel] += sum * qwen4Sigmoid(sum)
		if len(history) > 0 {
			copy(history, history[1:])
			history[len(history)-1] = cur
		}
	}
	p.recordToken(state, token)
	return nil
}

func (p *qwen4PLE) readEmbeddings(embeddings []float32, token int, previous []int) error {
	return p.readEmbeddingsCached(embeddings, token, previous, nil)
}

func (p *qwen4PLE) readEmbeddingsCached(embeddings []float32, token int, previous []int, cache map[int64][]float32) error {
	return p.readEmbeddingsFrom(p.read, embeddings, token, previous, cache)
}

func (p *qwen4PLE) readEmbeddingsFrom(read Qwen4TensorReader, embeddings []float32, token int, previous []int, cache map[int64][]float32) error {
	rows := p.rows(token, previous)
	headWidth := p.embedWidth / len(rows)
	for i, row := range rows {
		if values, ok := cache[row]; ok {
			copy(embeddings[i*headWidth:], values)
			continue
		}
		slice := p.embeddingRow(row)
		values, err := qwen4Tensor(read, slice.Tensor, &slice.Index, int64(headWidth))
		if err != nil {
			return err
		}
		if cache != nil {
			cache[row] = values
		}
		copy(embeddings[i*headWidth:], values)
	}
	return nil
}

func (p *qwen4PLE) readEmbeddingsBatch(batch Qwen4TensorBatchReader, embeddings []float32, token int, previous []int) error {
	rows := p.rows(token, previous)
	width := p.embedWidth / len(rows)
	reqs := make([]Qwen4TensorRow, len(rows))
	for i, r := range rows {
		reqs[i] = p.embeddingRow(r)
	}
	fetched, err := batch(reqs)
	if err != nil {
		return err
	}
	for i, data := range fetched {
		if !slices.Equal(data.Shape, []int64{int64(width)}) {
			return fmt.Errorf("Qwen4 tensor %q shape %v, want [%d]", reqs[i].Tensor, data.Shape, width)
		}
		if err := decodeSafeTensorFloat32Into(embeddings[i*width:(i+1)*width], data); err != nil {
			return err
		}
	}
	return nil
}

func (p *qwen4PLE) readEmbeddingsParallel(read Qwen4TensorReader, embeddings []float32, token int, previous []int) error {
	rows := p.rows(token, previous)
	width := p.embedWidth / len(rows)
	const maxWorkers = 16
	workers := min(maxWorkers, len(rows))
	var failures [maxWorkers]error
	var group sync.WaitGroup
	for worker := range workers {
		group.Go(func() {
			for i := worker; i < len(rows); i += workers {
				row := p.embeddingRow(rows[i])
				if err := qwen4TensorInto(embeddings[i*width:(i+1)*width], read, row.Tensor, &row.Index, int64(width)); err != nil {
					failures[worker] = err
					return
				}
			}
		})
	}
	group.Wait()
	for _, err := range failures {
		if err != nil {
			return err
		}
	}
	return nil
}

func (p *qwen4PLE) embeddingRow(row int64) Qwen4TensorRow {
	if p.rowsPerShard > 0 {
		shard := row / p.rowsPerShard
		var tensor string
		if int(shard) < len(p.shardNames) {
			tensor = p.shardNames[shard]
		} else {
			tensor = fmt.Sprintf("%sngram_embedding.shard_%d.weight", p.prefix, shard)
		}
		return Qwen4TensorRow{Tensor: tensor, Index: row % p.rowsPerShard}
	}
	return Qwen4TensorRow{Tensor: p.prefix + "ngram_embedding.weight", Index: row}
}

func (p *qwen4PLE) recordToken(state *qwen4PLEState, token int) {
	state.tokens = append(state.tokens, token)
	if len(state.tokens) >= p.ngram {
		copy(state.tokens, state.tokens[1:])
		state.tokens = state.tokens[:p.ngram-1]
	}
}

func (p *qwen4PLE) loadDecode(executor backend.Qwen4RoutedDecodeExecutor, layer int) error {
	key, err := qwen4Q4Projection(p.key)
	if err != nil {
		return err
	}
	value, err := qwen4Q4Projection(p.value)
	if err != nil {
		return err
	}
	return executor.LoadDecodePLE(layer, backend.Qwen4DecodePLEWeights{
		Key: key, Value: value, KeyNorm: p.norms[0], QueryNorm: p.norms[1], ConvNorm: p.norms[2], Conv: p.conv,
		NGram: p.ngram, Kernel: p.kernel, Epsilon: p.eps,
	})
}
