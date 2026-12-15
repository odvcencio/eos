//go:build linux && (amd64 || arm64)

package cuda

import (
	"context"
	"fmt"
	"math"
	"math/rand"
	"os"
	"slices"
	"testing"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

func TestRecurrentMoECUDAIndexBoundsExactSelection(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	const width, tokens, topK, rows, stride = 128, 1024, 512, 96, 32768
	const past, block = 65539, 4
	const keys = (past + tokens) / block
	packing := backend.ExpertTQ3
	spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
	m, err := NewResidentExperts(context.Background(), 0, width, width, 1, 1, 1, packing, spec,
		func(_ int, down bool) ([]byte, error) {
			if down {
				return make([]byte, packing.MatrixBytes(width, width)), nil
			}
			return make([]byte, packing.MatrixBytes(2*width, width)), nil
		}, 1)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = m.Close() })
	r := m.r
	if r.smMajor < 12 && !(r.smMajor == 8 && r.smMinor == 9) {
		t.Skip("bounded scoring is enabled on Ada SM89 and Blackwell or newer")
	}
	rng := rand.New(rand.NewSource(407))
	q := make([]float32, tokens*5*width)
	k := make([]uint16, keys*width)
	for i := range q {
		q[i] = float32(rng.NormFloat64())
	}
	for i := range k {
		k[i] = float32ToFloat16(float32(rng.NormFloat64()))
	}
	// Nonfinite and out-of-range vectors must fall back to exact scoring.
	q[3*5*width+11] = float32(math.Inf(1))
	q[5*5*width+width+17] = float32(math.NaN())
	k[7*width+15] = float32ToFloat16(2048)
	scalar, bounded := make([]uint32, tokens*topK), make([]uint32, tokens*topK)
	for _, tc := range []struct {
		name     string
		input    []float32
		borrowed bool
	}{{"finite-and-invalid", q, false}, {"overflow-and-ties", make([]float32, len(q)), false}, {"borrowed-aux", q, true}} {
		t.Run(tc.name, func(t *testing.T) {
			if err := r.withContext(func() error {
				a := residentIndexedAttention{
					tokens: tokens, idxHeads: 4, idxWidth: width, idxBlock: block,
					idxBudget: topK * block, idxScoreCap: stride, idxScoreRows: rows,
				}
				if err := a.loadIndexerBoundKernels(r); err != nil {
					return err
				}
				if err := r.loadPrefillKernels(
					prefillKernel{"eos_rmoe_indexer_score_prefill_wide", &a.idxScorePrefillWide},
					prefillKernel{"eos_rmoe_indexer_topk_prefill", &a.idxTopKPrefill},
				); err != nil {
					return err
				}
				var keyBuffer uint64
				if err := r.allocatePrefillBuffers(
					prefillBuffer{&a.idxQKOut, len(q)}, prefillBuffer{&keyBuffer, len(k) / 2},
					prefillBuffer{&a.idxScores, rows * stride}, prefillBuffer{&a.idxSelBlocks, tokens * topK},
				); err != nil {
					return err
				}
				if err := routedCUDAError("upload index keys", r.d.upload(keyBuffer, unsafe.Pointer(&k[0]), uintptr(2*len(k)))); err != nil {
					return err
				}
				if err := routedCUDAError("upload index queries", r.d.upload(a.idxQKOut, unsafe.Pointer(&tc.input[0]), uintptr(4*len(tc.input)))); err != nil {
					return err
				}
				past32, block32, topK32, stride32 := int32(past), int32(block), int32(topK), int32(stride)
				var null uint64
				for off := 0; off < tokens; off += rows {
					chunk := min(rows, tokens-off)
					off32, chunk32 := int32(off), int32(chunk)
					if err := r.gpuLaunch(a.idxScorePrefillWide, 128, (chunk+15)/16, 512,
						unsafe.Pointer(&a.idxQKOut), unsafe.Pointer(&keyBuffer), unsafe.Pointer(&a.idxScores),
						unsafe.Pointer(&past32), unsafe.Pointer(&off32), unsafe.Pointer(&chunk32),
						unsafe.Pointer(&block32), unsafe.Pointer(&topK32), unsafe.Pointer(&stride32)); err != nil {
						return err
					}
					if err := r.gpuLaunch(a.idxTopKPrefill, 1, chunk, 256, unsafe.Pointer(&a.idxScores),
						unsafe.Pointer(&null), unsafe.Pointer(&null), unsafe.Pointer(&past32), unsafe.Pointer(&off32),
						unsafe.Pointer(&a.idxSelBlocks), unsafe.Pointer(&block32), unsafe.Pointer(&topK32), unsafe.Pointer(&stride32)); err != nil {
						return err
					}
				}
				if err := routedCUDAError("read scalar top-k", r.d.download(unsafe.Pointer(&scalar[0]), a.idxSelBlocks, uintptr(4*len(scalar)))); err != nil {
					return err
				}
				if err := routedCUDAError("reset top-k", r.d.memset32(a.idxSelBlocks, ^uint32(0), uintptr(len(scalar)))); err != nil {
					return err
				}
				if tc.borrowed {
					if err := r.allocate(&a.idxBoundAux, indexerBoundAuxBytes, true); err != nil {
						return err
					}
					a.idxScoresBorrowed = true
				}
				ok, err := a.selectBoundedPrefill(r, keyBuffer, past, tokens)
				if err != nil {
					return err
				}
				if !ok {
					return fmt.Errorf("bounded sparse indexer did not run")
				}
				if tc.borrowed && (a.idxBounds.queryCodes != a.idxBoundAux || a.idxBounds.bytes != 256*stride || a.idxBounds.counts+4*indexerBoundQueryRows > a.idxBoundAux+indexerBoundAuxBytes) {
					return fmt.Errorf("unexpected auxiliary workspace layout: %+v", a.idxBounds)
				}
				return routedCUDAError("read bounded top-k", r.d.download(unsafe.Pointer(&bounded[0]), a.idxSelBlocks, uintptr(4*len(bounded))))
			}); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(scalar, bounded) {
				for i := range scalar {
					if scalar[i] != bounded[i] {
						t.Fatalf("query %d rank %d: bounded key %d, scalar key %d", i/topK, i%topK, bounded[i], scalar[i])
					}
				}
			}
		})
	}
}
