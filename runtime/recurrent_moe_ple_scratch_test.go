package eosruntime

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"slices"
	"testing"
)

func residentPLEScratchFakeRead(name string, row *int64) (SafeTensorData, error) {
	value := float32((len(name)+int(*row))*7 - 19)
	bytes := make([]byte, 8)
	binary.LittleEndian.PutUint32(bytes, math.Float32bits(value))
	binary.LittleEndian.PutUint32(bytes[4:], math.Float32bits(-value))
	return SafeTensorData{Name: name, Shape: []int64{2}, DType: "F32", Bytes: bytes}, nil
}

func residentPLEScratchPLE() recurrentMoEPLE {
	return recurrentMoEPLE{
		ngram: 3, heads: 2, eos: 99, embedWidth: 8,
		mult: []int64{1099511627689, 9771840529, 241352397}, offsets: []int64{0, 79, 162, 251},
		sizes: []int64{79, 83, 89, 97}, rowsPerShard: 101, prefix: "test.",
		read: residentPLEScratchFakeRead,
	}
}

func TestResidentPLEScratchReuseAndFailures(t *testing.T) {
	var scratch residentPLEScratch
	p := residentPLEScratchPLE()
	initial := []int{13, 21}
	serial := recurrentMoEPLEState{tokens: slices.Clone(initial)}
	boundary := recurrentMoEPLEState{tokens: slices.Clone(initial)}

	goodBatch := func(rows []RecurrentMoETensorRow) ([]SafeTensorData, error) {
		out := make([]SafeTensorData, len(rows))
		for i, row := range rows {
			idx := row.Index
			data, err := residentPLEScratchFakeRead(row.Tensor, &idx)
			if err != nil {
				return nil, err
			}
			out[i] = data
		}
		return out, nil
	}
	shortBatch := func(rows []RecurrentMoETensorRow) ([]SafeTensorData, error) {
		out, err := goodBatch(rows)
		if err != nil || len(out) == 0 {
			return out, err
		}
		return out[:len(out)-1], nil
	}
	longBatch := func(rows []RecurrentMoETensorRow) ([]SafeTensorData, error) {
		out, err := goodBatch(rows)
		if err != nil || len(out) == 0 {
			return out, err
		}
		return append(slices.Clone(out), out[0]), nil
	}

	runSuccess := func(tokens []int32) {
		t.Helper()
		want := make([]float32, len(tokens)*p.embedWidth)
		for i, token := range tokens {
			start := i * p.embedWidth
			if err := p.readEmbeddings(want[start:start+p.embedWidth], int(token), serial.tokens); err != nil {
				t.Fatal(err)
			}
			p.recordToken(&serial, int(token))
		}
		got := make([]float32, len(tokens)*p.embedWidth)
		if err := scratch.gather(context.Background(), goodBatch, p.read, &p, &boundary, tokens, got); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(want, got) {
			t.Fatalf("scratch output mismatch for tokens %v\nwant %v\ngot  %v", tokens, want, got)
		}
		if !slices.Equal(serial.tokens, boundary.tokens) {
			t.Fatalf("scratch boundary %v, want serial %v", boundary.tokens, serial.tokens)
		}
	}

	block1 := []int32{13, 21, 99, 5, 5, 7, 13, 21, 99, 5}
	runSuccess(block1)

	// Repeated tokens whose n-grams cross the previous block boundary.
	retryBlock := []int32{5, 7, 13, 21, 99, 5, 5, 7, 13, 99}
	before := slices.Clone(boundary.tokens)

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := scratch.gather(ctx, goodBatch, p.read, &p, &boundary, retryBlock, make([]float32, len(retryBlock)*p.embedWidth)); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled gather err = %v, want context.Canceled", err)
	}
	if !slices.Equal(before, boundary.tokens) {
		t.Fatalf("canceled gather advanced boundary: %v -> %v", before, boundary.tokens)
	}
	for name, batch := range map[string]RecurrentMoETensorBatchReader{"short": shortBatch, "long": longBatch} {
		if err := scratch.gather(context.Background(), batch, p.read, &p, &boundary, retryBlock, make([]float32, len(retryBlock)*p.embedWidth)); err == nil {
			t.Fatalf("%s batch unexpectedly succeeded", name)
		}
		if !slices.Equal(before, boundary.tokens) {
			t.Fatalf("%s batch advanced boundary: %v -> %v", name, before, boundary.tokens)
		}
	}

	runSuccess(retryBlock)
	runSuccess([]int32{5, 7})
	runSuccess([]int32{7, 13, 21, 5, 99, 5, 7, 5, 7, 13, 21, 5, 5, 99})
}

func BenchmarkResidentPLEScratch(b *testing.B) {
	p := residentPLEScratchPLE()
	// Loaded sharded checkpoints cache tensor names during initialization.
	p.shardNames = []string{"test.ngram_embedding.shard_0.weight", "test.ngram_embedding.shard_1.weight", "test.ngram_embedding.shard_2.weight", "test.ngram_embedding.shard_3.weight"}
	initial := []int{13, 21}
	const n = 1024
	tokens := make([]int32, n)
	for i := range tokens {
		tokens[i] = int32(i*i%113 + i%7)
		if i%11 == 0 {
			tokens[i] = int32(p.eos)
		}
	}
	output := make([]float32, n*p.embedWidth)

	// Preallocated deterministic batch: every call returns the same backing
	// slice truncated to the requested length, with no per-row allocation.
	const maxRows = n * 4 // len(p.sizes) rows per token before de-duplication
	prepared := make([]SafeTensorData, maxRows)
	shape := []int64{2}
	for i := range prepared {
		value := float32(i*7 - 19)
		bytes := make([]byte, 8)
		binary.LittleEndian.PutUint32(bytes, math.Float32bits(value))
		binary.LittleEndian.PutUint32(bytes[4:], math.Float32bits(-value))
		prepared[i] = SafeTensorData{Name: "test.ple", Shape: shape, DType: "F32", Bytes: bytes}
	}
	batch := func(rows []RecurrentMoETensorRow) ([]SafeTensorData, error) {
		return prepared[:len(rows)], nil
	}

	reset := func(s *recurrentMoEPLEState) { s.tokens = append(s.tokens[:0], initial...) }
	reuseBoundary := recurrentMoEPLEState{tokens: slices.Clone(initial)}

	b.Run("fresh", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			var fresh residentPLEScratch
			reset(&reuseBoundary)
			if err := fresh.gather(context.Background(), batch, p.read, &p, &reuseBoundary, tokens, output); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("reuse", func(b *testing.B) {
		var scratch residentPLEScratch
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			reset(&reuseBoundary)
			if err := scratch.gather(context.Background(), batch, p.read, &p, &reuseBoundary, tokens, output); err != nil {
				b.Fatal(err)
			}
		}
	})
}
