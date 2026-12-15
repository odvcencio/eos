package eosruntime

import (
	"math"
	"slices"
	"testing"
)

func TestRecurrentMoEEmbeddingRowsReuseAndEvict(t *testing.T) {
	const token = "model.language_model.embed_tokens.weight"
	const ngram = "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_1.weight"
	const unrelated = "model.language_model.layers.2.mlp.gate.weight"
	reads := make(map[string]int)
	cache := newRecurrentMoEEmbeddingCache(768)
	read := cache(func(tensor string, _ *int64) (SafeTensorData, error) {
		reads[tensor]++
		return SafeTensorData{Name: tensor, Shape: []int64{128}, DType: "BF16", Bytes: make([]byte, 256)}, nil
	})
	readLocal := cache(func(tensor string, _ *int64) (SafeTensorData, error) {
		t.Fatalf("local reader missed cached row for %q", tensor)
		return SafeTensorData{}, nil
	})
	var row int64 = 37
	for _, tensor := range []string{token, token, ngram, ngram, token, unrelated, unrelated} {
		if _, err := read(tensor, &row); err != nil {
			t.Fatal(err)
		}
	}
	if reads[token] != 2 || reads[ngram] != 1 || reads[unrelated] != 2 {
		t.Fatalf("Unexpected reads with one-row cache: %v", reads)
	}
	if _, err := readLocal(token, &row); err != nil {
		t.Fatal(err)
	}
	if _, err := read(token, nil); err != nil {
		t.Fatal(err)
	}
	if reads[token] != 3 {
		t.Fatalf("Whole tensor unexpectedly read from the row cache: %v", reads)
	}
}

func TestRecurrentMoEPrefillBlockProjectionMatchesTokenProjection(t *testing.T) {
	const rows, cols, tokens = 69, 4096, 5
	data, input := make([]float32, rows*cols), make([]float32, tokens*cols)
	for i := range data {
		data[i] = float32((i*17+i/cols)%193-96) / 128
	}
	for i := range input {
		input[i] = float32((i*11+i/cols)%89-44) / 512
	}
	for _, format := range []WeightQuantFormat{WeightFormatF32, WeightFormatQ4, WeightFormatQ8} {
		t.Run(string(format), func(t *testing.T) {
			weight, err := QuantizeLinearWeight(rows, cols, data, format, 64)
			if err != nil {
				t.Fatal(err)
			}
			got := weight.projectBlock(input)
			want := make([]float32, rows)
			for token := range tokens {
				weight.MatVec(want, input[token*cols:(token+1)*cols], nil)
				for i, expected := range want {
					value := got[token*rows+i]
					if delta := math.Abs(float64(value - expected)); math.IsNaN(delta) || delta > 2e-6 {
						t.Fatalf("block output at token %d, row %d is %g, want %g", token, i, value, expected)
					}
				}
			}
		})
	}
}

func TestRecurrentMoEPrefillResidualMixMatchesTokenMix(t *testing.T) {
	const streams, hidden, rank, tokens = 4, 64, 64, 7
	const width = streams * hidden
	matrix := func(rows, cols int, format WeightQuantFormat) *LinearWeight {
		t.Helper()
		data := make([]float32, rows*cols)
		for i := range data {
			data[i] = float32((i*17+i/cols)%193-96) / 128
		}
		weight, err := QuantizeLinearWeight(rows, cols, data, format, 64)
		if err != nil {
			t.Fatal(err)
		}
		return weight
	}
	r := recurrentMoEResidual{streams: streams, eps: 1e-6, norm: make([]float32, width),
		mixDown: matrix(rank, width, WeightFormatQ4), mixUp: matrix(width, rank, WeightFormatQ4),
		inject: matrix(streams, width, WeightFormatF32)}
	for i := range r.norm {
		r.norm[i] = 1 + float32(i%11-5)/64
	}
	input := make([]float32, tokens*width)
	for i := range input {
		input[i] = float32((i*11+i/width)%89-44) / 512
	}
	mixed, injection := make([]float32, tokens*hidden), make([]float32, tokens*streams)
	r.mixBlock(input, mixed, injection)
	for token := range tokens {
		var wantMixed [hidden]float32
		var wantInjection [streams]float32
		r.mix(input[token*width:(token+1)*width], wantMixed[:], wantInjection[:])
		if !slices.Equal(mixed[token*hidden:(token+1)*hidden], wantMixed[:]) ||
			!slices.Equal(injection[token*streams:(token+1)*streams], wantInjection[:]) {
			t.Fatalf("block residual mix differs from token mix at token %d", token)
		}
	}
}

func TestRecurrentMoEPLEPinnedCheckpointRows(t *testing.T) {
	// The BF16 checkpoint stores these hashing parameters in its PLE buffers.
	p := recurrentMoEPLE{ngram: 3, heads: 8, eos: 248044,
		mult:    []int64{23703573157769, 20109073645365, 8052911324071},
		offsets: []int64{0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747},
		sizes:   []int64{10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339},
	}
	want := []int64{5817802, 15445861, 28172644, 31295962, 45343665, 59183969, 64143666, 74769949, 82542929, 92327656, 102280581, 112464788, 122865665, 133616366, 147882173, 156076241}
	if got := p.rows(315, []int{785, 6722}); !slices.Equal(got, want) {
		t.Fatalf("checkpoint n-gram rows = %v, want %v", got, want)
	}
	if got, reset := p.rows(315, []int{785, p.eos}), p.rows(315, nil); !slices.Equal(got, reset) {
		t.Fatalf("EOS should reset n-gram history: %v != %v", got, reset)
	}
	p.prefix, p.rowsPerShard, p.embedWidth = "ple.", 20_000_000, len(want)
	var reads, prefetched []RecurrentMoETensorRow
	p.read = func(name string, index *int64) (SafeTensorData, error) {
		reads = append(reads, RecurrentMoETensorRow{Tensor: name, Index: *index})
		return SafeTensorData{Name: name, DType: "BF16", Shape: []int64{1}, Bytes: make([]byte, 2)}, nil
	}
	model := RecurrentMoETextModel{layers: []recurrentMoETextLayer{{ple: &p}}, prefetchPLE: func(rows []RecurrentMoETensorRow) error {
		prefetched = slices.Clone(rows)
		return nil
	}}
	previous := append(make([]int, 0, 3), 785, 6722)
	state := RecurrentMoETextState{layers: []recurrentMoETextLayerState{{ple: recurrentMoEPLEState{tokens: previous}}}}
	if err := model.stagePLE(315, &state); err != nil {
		t.Fatal(err)
	}
	if err := p.readEmbeddings(make([]float32, p.embedWidth), 315, previous); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(prefetched, reads) || len(prefetched) != len(want) ||
		prefetched[0] != (RecurrentMoETensorRow{Tensor: "ple.ngram_embedding.shard_0.weight", Index: 5817802}) ||
		prefetched[len(want)-1] != (RecurrentMoETensorRow{Tensor: "ple.ngram_embedding.shard_7.weight", Index: 16076241}) {
		t.Fatalf("prefetch rows %v do not match reads %v", prefetched, reads)
	}

	tokens := []int32{315, int32(p.eos), 1420}
	reads = reads[:0]
	if err := model.stageResidentPrefillPLE(tokens, &state, []int{0}); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(state.layers[0].ple.tokens, []int{785, 6722}) {
		t.Fatalf("prefetch changed the prompt token history: %v", state.layers[0].ple.tokens)
	}
	history := recurrentMoEPLEState{tokens: slices.Clone(previous)}
	embeddings := make([]float32, p.embedWidth)
	for _, token := range tokens {
		if err := p.readEmbeddings(embeddings, int(token), history.tokens); err != nil {
			t.Fatal(err)
		}
		p.recordToken(&history, int(token))
	}
	if !slices.Equal(prefetched, reads) || len(prefetched) != len(want)*len(tokens) {
		t.Fatalf("prompt prefetch rows %v do not match reads %v", prefetched, reads)
	}
}

func TestRecurrentMoEQSASelectsBlocksAndKeepsCausalTail(t *testing.T) {
	query := []float32{1, 0, 0, 1}
	keys := []float32{1, 1, -5, 3, 1, 0}
	want := []int{2, 3, 6}
	if got := recurrentMoESelectBlocks(query, keys, 2, 2, 2, 1, 7); !slices.Equal(got, want) {
		t.Fatalf("QSA selected tokens = %v, want %v", got, want)
	}
}
