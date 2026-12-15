package eosruntime

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"slices"
	"testing"
)

func TestParallelResidentPLEKeepsCausalRowOrder(t *testing.T) {
	p := recurrentMoEPLE{ngram: 3, heads: 2, eos: 99, embedWidth: 8,
		mult: []int64{1099511627689, 9771840529, 241352397}, offsets: []int64{0, 79, 162, 251},
		sizes: []int64{79, 83, 89, 97}, rowsPerShard: 101, prefix: "test.",
		read: func(name string, row *int64) (SafeTensorData, error) {
			value := float32((len(name)+int(*row))*7 - 19)
			bytes := make([]byte, 8)
			binary.LittleEndian.PutUint32(bytes, math.Float32bits(value))
			binary.LittleEndian.PutUint32(bytes[4:], math.Float32bits(-value))
			return SafeTensorData{Name: name, Shape: []int64{2}, DType: "F32", Bytes: bytes}, nil
		},
	}
	tokens := make([]int32, 67)
	for i := range tokens {
		tokens[i] = int32(i * i % 113)
		if i%11 == 0 {
			tokens[i] = int32(p.eos)
		}
	}
	initial := []int{13, 21}
	serial, parallel := recurrentMoEPLEState{tokens: slices.Clone(initial)}, recurrentMoEPLEState{tokens: slices.Clone(initial)}
	want, got := make([]float32, len(tokens)*p.embedWidth), make([]float32, len(tokens)*p.embedWidth)
	for i, token := range tokens {
		start := i * p.embedWidth
		reference := want[start : start+p.embedWidth]
		if err := p.readEmbeddings(reference, int(token), serial.tokens); err != nil {
			t.Fatal(err)
		}
		decoded := make([]float32, p.embedWidth)
		if err := p.readEmbeddingsParallel(p.read, decoded, int(token), serial.tokens); err != nil || !slices.Equal(decoded, reference) {
			t.Fatalf("decode position %d returned %v, %v", i, decoded, err)
		}
		p.recordToken(&serial, int(token))
	}
	if err := gatherResidentPLE(context.Background(), p.read, &p, &parallel, tokens, got); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(want, got) || !slices.Equal(serial.tokens, parallel.tokens) {
		t.Fatal("parallel gather changed the input rows or the boundary")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	aborted := recurrentMoEPLEState{tokens: slices.Clone(initial)}
	if err := gatherResidentPLE(ctx, p.read, &p, &aborted, tokens, got); !errors.Is(err, context.Canceled) || !slices.Equal(initial, aborted.tokens) {
		t.Fatalf("canceled gather changed its boundary: %v, %v", aborted.tokens, err)
	}
}
