package eosruntime

import (
	"context"
	"errors"
	"math"
	"runtime"
	"slices"
	"testing"
)

func referencePLERows(p *recurrentMoEPLE, token int, previous []int) []int64 {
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

func testNgramPLE(ngram int) *recurrentMoEPLE {
	heads := 2
	if ngram == 4 {
		heads = 3
	}
	count := heads * (ngram - 1)
	sizes := make([]int64, count)
	offsets := make([]int64, count)
	var offset int64
	for i := range sizes {
		sizes[i] = int64(67 + 17*i + ngram)
		offsets[i] = offset
		offset += sizes[i] + 3
	}
	mults := []int64{1099511627689, -9771840529, 241352397, 98765432181, 1217}
	return &recurrentMoEPLE{
		ngram: ngram, heads: heads, eos: 99,
		mult:  append([]int64(nil), mults[:ngram]...),
		sizes: sizes, offsets: offsets,
	}
}

func TestRecurrentMoEPLERowsIntoMatchesOldLogic(t *testing.T) {
	tokens := []int{0, 1, 7, 42, 99, 100, -1, -42, 1_000_000}
	histories := [][]int{
		nil,
		{},
		{5},
		{99},
		{-3},
		{5, 99},
		{99, 5},
		{5, 99, 7},
		{99, 99, 5},
		{-3, 99, -4, 8},
		{1, 2, 3, 4, 5, 6, 7},
		{8, -9, 99, -11, 99, 13},
	}
	for ngram := 2; ngram <= 5; ngram++ {
		p := testNgramPLE(ngram)
		for _, token := range tokens {
			for _, previous := range histories {
				got := make([]int64, len(p.sizes))
				for i := range got {
					got[i] = -12345
				}
				p.rowsInto(got, token, previous)
				if want := referencePLERows(p, token, previous); !slices.Equal(got, want) {
					t.Fatalf("ngram=%d token=%d previous=%v: rowsInto=%v, old=%v", ngram, token, previous, got, want)
				}
			}
		}
	}
}

func TestRecurrentMoERotaryIntoBitwiseMatchesSincos(t *testing.T) {
	frequencies := []float64{0, 1, -0.25, 0.5, 0.0001, 0.123456789, math.Pi / 2, 12345.6789}
	a := &recurrentMoEAttention{invFrequency: frequencies}
	positions := []int{0, 1, 2, 127, 8192, 1_000_003, 1 << 20, math.MaxInt32}
	for _, position := range positions {
		sines := make([]float32, len(frequencies))
		cosines := make([]float32, len(frequencies))
		for i := range sines {
			sines[i], cosines[i] = 999, -999
		}
		a.rotaryInto(position, sines, cosines)
		for i, frequency := range frequencies {
			wantS, wantC := math.Sincos(float64(position) * frequency)
			if math.Float32bits(sines[i]) != math.Float32bits(float32(wantS)) ||
				math.Float32bits(cosines[i]) != math.Float32bits(float32(wantC)) {
				t.Fatalf("position=%d i=%d freq=%v: got (%v,%v), want bits (%v,%v)",
					position, i, frequency, sines[i], cosines[i], math.Float32bits(float32(wantS)), math.Float32bits(float32(wantC)))
			}
		}
	}
}

func TestRecurrentMoEGatherPrefillEmbeddingsIntoReusesDstAndValidates(t *testing.T) {
	m := &RecurrentMoETextModel{}
	m.cfg.HiddenSize = 2
	m.cfg.VocabSize = 4
	rows := map[int32][]float32{
		0: {0, 1}, 1: {10, 11}, 2: {20, 21}, 3: {30, 31},
		4: {40, 41}, -1: {-10, -11}, -5: {-50, -51},
	}
	pattern := []int32{0, 1, 2, 3, 3, 2, 1, 0, 2}
	for _, length := range []int{0, 1, 2, 7, 8, 9, 15, 16, 17} {
		tokens := make([]int32, length)
		for i := range tokens {
			tokens[i] = pattern[i%len(pattern)]
		}
		needed := length * m.cfg.HiddenSize
		dst := make([]float32, needed+4, needed+4)
		for i := range dst {
			dst[i] = -777
		}
		got, err := m.gatherPrefillEmbeddingsInto(nil, tokens, rows, dst)
		if err != nil {
			t.Fatalf("length=%d: %v", length, err)
		}
		if len(got) != needed {
			t.Fatalf("length=%d: len=%d, want %d", length, len(got), needed)
		}
		if needed > 0 && &got[0] != &dst[0] {
			t.Fatalf("length=%d: dst backing not reused", length)
		}
		for i, token := range tokens {
			want := rows[token]
			if segment := got[i*2 : i*2+2]; !slices.Equal(segment, want) {
				t.Fatalf("length=%d token=%d at %d: got %v, want %v", length, token, i, segment, want)
			}
		}
		for i := needed; i < len(dst); i++ {
			if dst[i] != -777 {
				t.Fatalf("length=%d: dst tail overwritten at %d: %v", length, i, dst[i])
			}
		}
		if needed > 0 {
			got[0] = 999
			if rows[tokens[0]][0] == 999 {
				t.Fatalf("length=%d: returned slice aliases cached row", length)
			}
			got[0] = rows[tokens[0]][0]
		}
	}
	for _, tokens := range [][]int32{{4}, {-1}, {0, 1, 4, 2}, {0, -5}, {3, 2, 1, 100}} {
		dst := make([]float32, len(tokens)*2)
		if _, err := m.gatherPrefillEmbeddingsInto(nil, tokens, rows, dst); err == nil {
			t.Fatalf("tokens=%v: expected invalid-token error despite cached rows", tokens)
		}
	}
}

func BenchmarkRecurrentMoEHostBlock(b *testing.B) {
	b.ReportAllocs()
	const hidden, distinct = 2048, 128
	a := &recurrentMoEAttention{}
	a.invFrequency = make([]float64, 32)
	for i := range a.invFrequency {
		a.invFrequency[i] = float64(i+1) * 0.01
	}
	m := &RecurrentMoETextModel{}
	m.cfg.HiddenSize, m.cfg.VocabSize = hidden, distinct
	tokens := make([]int32, 1024)
	for i := range tokens {
		tokens[i] = int32(i % distinct)
	}
	rows := make(map[int32][]float32, distinct)
	for id := range distinct {
		row := make([]float32, hidden)
		for j := range row {
			row[j] = float32(id+1) + float32(j%7)*0.5
		}
		rows[int32(id)] = row
	}
	b.Run("Fresh", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for range b.N {
			emb, err := m.gatherPrefillEmbeddings(nil, tokens, rows)
			if err != nil {
				b.Fatal(err)
			}
			buf := make([]float32, 0, len(tokens)*64)
			for pos := range tokens {
				sines, cosines := a.rotary(pos)
				buf = append(buf, sines...)
				buf = append(buf, cosines...)
			}
			runtime.KeepAlive(emb)
			runtime.KeepAlive(buf)
		}
	})
	b.Run("Reuse", func(b *testing.B) {
		b.ReportAllocs()
		dsts := [][]float32{make([]float32, len(tokens)*hidden), make([]float32, len(tokens)*hidden)}
		rot := [2][]float32{make([]float32, len(tokens)*64), make([]float32, len(tokens)*64)}
		b.ResetTimer()
		for i := range b.N {
			emb, err := m.gatherPrefillEmbeddingsInto(nil, tokens, rows, dsts[i&1])
			if err != nil {
				b.Fatal(err)
			}
			for pos := range tokens {
				dst := rot[i&1][pos*64 : (pos+1)*64]
				a.rotaryInto(pos, dst[:32], dst[32:])
			}
			runtime.KeepAlive(emb)
			runtime.KeepAlive(rot)
		}
	})
}

func TestRecurrentMoEEmbeddingBatchCount(t *testing.T) {
	tokens := []int32{100, 101, 102, 103, 104, 105, 106, 107}
	for _, n := range []int{7, 9} {
		m := &RecurrentMoETextModel{}
		m.cfg.HiddenSize, m.cfg.VocabSize = 2, 1024
		rows := map[int32][]float32{999: {9, 9}}
		dst := make([]float32, len(tokens)*2)
		for i := range dst {
			dst[i] = -1
		}
		m.preparedPLEBatch = func([]RecurrentMoETensorRow) ([]SafeTensorData, error) {
			out := make([]SafeTensorData, n)
			for i := range out {
				out[i] = SafeTensorData{DType: "F32", Shape: []int64{2}, Bytes: make([]byte, 8)}
			}
			return out, nil
		}
		out, err := m.gatherPrefillEmbeddingsInto(nil, tokens, rows, dst)
		if err == nil {
			t.Fatalf("n=%d: got nil error", n)
		}
		if out != nil {
			t.Fatalf("n=%d: got stale output %v", n, out)
		}
		if len(rows) != 1 || rows[999][0] != 9 || rows[999][1] != 9 {
			t.Fatalf("n=%d: cache mutated: %v", n, rows)
		}
		for i, v := range dst {
			if v != -1 {
				t.Fatalf("n=%d: dst[%d]=%v, want -1", n, i, v)
			}
		}
	}
}

func TestRecurrentMoEResidentLookaheadTail(t *testing.T) {
	prompt := []int32{1, 2, 3, 4, 2, 3, 4, 1, 3}
	run := func(ctx context.Context, blockSize int, onBetween func(int)) ([]int, int, int, int, error) {
		fb := &fakeRecurrentMoEBatchBackend{maxBatch: 2, vocabSize: 6, eosToken: 5}
		var positions []int
		fb.onResidentPrefill = func(pos, _ int) { positions = append(positions, pos) }
		m, _ := newFakeRecurrentMoEBatchTestModel(t, fb)
		m.prefillBlockSize = blockSize
		between := 0
		_, _, device, _, err := m.prepareResidentPromptInterleaved(ctx, prompt, len(prompt), false, nil, func() {
			between++
			if onBetween != nil {
				onBetween(between)
			}
		})
		if device != nil {
			if closeErr := device.delta.Close(); closeErr != nil {
				t.Fatal(closeErr)
			}
		}
		return positions, between, fb.lastAcc, fb.lastPos, err
	}

	positions, between, acc, lastPos, err := run(context.Background(), 2, nil)
	if err != nil {
		t.Fatalf("small-block prefill: %v", err)
	}
	wantPositions := []int{2, 4, 6, 8, 9}
	if !slices.Equal(positions, wantPositions) {
		t.Fatalf("block positions = %v, want %v", positions, wantPositions)
	}
	if between != len(wantPositions)-1 {
		t.Fatalf("betweenBlocks calls = %d, want %d", between, len(wantPositions)-1)
	}
	if lastPos != len(prompt) {
		t.Fatalf("lastPos = %d, want %d", lastPos, len(prompt))
	}

	refPositions, refBetween, refAcc, refLastPos, err := run(context.Background(), len(prompt), nil)
	if err != nil {
		t.Fatalf("reference prefill: %v", err)
	}
	if !slices.Equal(refPositions, []int{len(prompt)}) || refBetween != 0 {
		t.Fatalf("reference positions=%v between=%d, want [%d] and 0", refPositions, refBetween, len(prompt))
	}
	if acc != refAcc || lastPos != refLastPos {
		t.Fatalf("tail mismatch: acc=%d lastPos=%d, reference acc=%d lastPos=%d", acc, lastPos, refAcc, refLastPos)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	positions, _, _, _, err = run(ctx, 2, func(int) { cancel() })
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled prefill error = %v, want context.Canceled", err)
	}
	if len(positions) >= len(wantPositions) {
		t.Fatalf("cancelled prefill completed blocks %v, want early stop", positions)
	}
}
