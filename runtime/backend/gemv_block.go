package backend

import "sync"

// MatVecF32Block applies the same weight to token-major vectors, keeping a
// tile of weight rows hot across the block.
func MatVecF32Block(dst, weight, input []float32, rows, cols int) {
	if rows <= 0 || cols <= 0 {
		return
	}
	tokens := len(input) / cols
	if tokens < 2 || forceScalar.Load() || !(simdAVX2FMA || simdNEON) || cols < 8 {
		for token := range tokens {
			MatVecF32(dst[token*rows:], weight, input[token*cols:(token+1)*cols], nil, rows, cols)
		}
		return
	}
	forEachWeightTile(rows, cols, func(first, last int) {
		for token := range tokens {
			matVecF32SIMDRange(dst[token*rows:], weight, input[token*cols:(token+1)*cols], nil, first, last, cols)
		}
	})
}

// MatVecQ4Block reuses weight rows across a block with the same activation
// quantization and dot products as MatVecQ4.
func MatVecQ4Block(dst []float32, weight []byte, scales, input []float32, rows, cols, groupSize int) {
	if rows <= 0 || cols <= 0 {
		return
	}
	if groupSize <= 0 {
		groupSize = 64
	}
	tokens := len(input) / cols
	if tokens < 2 || !Q4MatVecQuantizesInput(cols, groupSize) {
		for token := range tokens {
			MatVecQ4(dst[token*rows:], weight, scales, input[token*cols:(token+1)*cols], nil, rows, cols, groupSize)
		}
		return
	}
	quantized := make([]*q4QuantScratch, tokens)
	for token := range tokens {
		scratch := q4ScratchPool.Get().(*q4QuantScratch)
		quantizeXForQ4(input[token*cols:(token+1)*cols], groupSize, scratch)
		quantized[token] = scratch
	}
	forEachWeightTile(rows, cols, func(first, last int) {
		for token, scratch := range quantized {
			matVecQ4SIMDRange(dst[token*rows:], weight, scales, scratch.xEven, scratch.xOdd, scratch.xScales,
				scratch.xSums, nil, first, last, cols, groupSize)
		}
	})
	for _, scratch := range quantized {
		q4ScratchPool.Put(scratch)
	}
}

func forEachWeightTile(rows, cols int, compute func(first, last int)) {
	const tileRows = 16
	tiles := (rows + tileRows - 1) / tileRows
	workers := min(tiles, gemvWorkers(rows, cols))
	chunk := (tiles + workers - 1) / workers
	run := func(first int) {
		for tile := first; tile < min(first+chunk, tiles); tile++ {
			compute(tile*tileRows, min((tile+1)*tileRows, rows))
		}
	}
	var wg sync.WaitGroup
	for first := chunk; first < tiles; first += chunk {
		wg.Add(1)
		go func() {
			defer wg.Done()
			run(first)
		}()
	}
	run(0)
	wg.Wait()
}
