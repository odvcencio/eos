//go:build linux && (amd64 || arm64)

package cuda

import (
	"context"
	"fmt"
	"math"
	"math/rand"
	"os"
	"testing"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

func TestRecurrentMoECUDASparseQ4PrefillBits(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	const width = 128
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
		t.Skipf("sparse q4 prefill kernel requires sm_89 or sm_12x or newer, got sm_%d%d", r.smMajor, r.smMinor)
	}

	const (
		past         = 2047
		tokens       = 13
		heads        = 16
		kvHeads      = 2
		headDim      = 512
		kvHeadBytes  = 144
		kvHeadWords  = kvHeadBytes / 4
		splits       = 1
		splitWidth   = 256
		kvMode       = 3
		sparseActive = 1
		idxBudget    = 2048
		idxBlock     = 4
		idxBudgetBlk = 512
		positions    = past + tokens
		selPerToken  = idxBudgetBlk
	)
	scale := float32(1.0 / 16.0)

	query := make([]float32, tokens*heads*headDim)
	rngQ := rand.New(rand.NewSource(101))
	for i := range query {
		query[i] = float32(rngQ.NormFloat64())
	}

	// Each K/V row holds 128 bytes of nibbles followed by
	// four half2 pairs with minimum -0.25 and scale 0.03125.
	const packedHalf2 = uint32(0x2800b400)
	makeKV := func(seed int64) []uint32 {
		kv := make([]uint32, positions*kvHeads*kvHeadWords)
		rng := rand.New(rand.NewSource(seed))
		for i := range kv {
			kv[i] = rng.Uint32()
		}
		for p := 0; p < positions*kvHeads; p++ {
			base := p * kvHeadWords
			for j := 0; j < 4; j++ {
				kv[base+32+j] = packedHalf2
			}
		}
		return kv
	}
	keys := makeKV(202)
	values := makeKV(303)

	sel := make([]uint32, tokens*selPerToken)
	rngS := rand.New(rand.NewSource(404))
	for tok := 0; tok < tokens; tok++ {
		perm := rngS.Perm((past + tok + 1) / idxBlock)
		for i := 0; i < selPerToken; i++ {
			sel[tok*selPerToken+i] = uint32(perm[i])
		}
	}

	outLen := tokens * heads * splitWidth
	metaLen := tokens * heads * 2
	refOut := make([]uint32, outLen)
	optOut := make([]uint32, outLen)
	refMeta := make([]uint32, metaLen)
	optMeta := make([]uint32, metaLen)

	err = r.withContext(func() error {
		var ref, opt uintptr
		if err := r.loadPrefillKernels(
			prefillKernel{"eos_rmoe_sparse_attend_grouped_q4", &ref},
			prefillKernel{"eos_rmoe_sparse_attend_q4_gqa8_prefill", &opt},
		); err != nil {
			return err
		}
		var queryDev, keysDev, valuesDev, selDev, outDev, metaDev uint64
		if err := r.allocatePrefillBuffers(
			prefillBuffer{&queryDev, len(query)},
			prefillBuffer{&keysDev, len(keys)},
			prefillBuffer{&valuesDev, len(values)},
			prefillBuffer{&selDev, len(sel)},
			prefillBuffer{&outDev, outLen},
			prefillBuffer{&metaDev, metaLen},
		); err != nil {
			return err
		}
		uploads := []struct {
			name string
			dst  uint64
			src  unsafe.Pointer
			n    uintptr
		}{
			{"queryGate", queryDev, unsafe.Pointer(&query[0]), uintptr(4 * len(query))},
			{"keys", keysDev, unsafe.Pointer(&keys[0]), uintptr(4 * len(keys))},
			{"values", valuesDev, unsafe.Pointer(&values[0]), uintptr(4 * len(values))},
			{"selected blocks", selDev, unsafe.Pointer(&sel[0]), uintptr(4 * len(sel))},
		}
		for _, u := range uploads {
			if err := routedCUDAError("upload "+u.name, r.d.upload(u.dst, u.src, u.n)); err != nil {
				return err
			}
		}

		var devicePosition uint64 // null
		past32, heads32, kvHeads32, splits32 := int32(past), int32(heads), int32(kvHeads), int32(splits)
		kvMode32, kvHeadBytes32 := int32(kvMode), int32(kvHeadBytes)
		sparseActive32, idxBudget32, idxBlock32, idxBudgetBlocks32 := int32(sparseActive), int32(idxBudget), int32(idxBlock), int32(idxBudgetBlk)

		check := func(name string, bits []uint32) error {
			for i, b := range bits {
				if b&0x7f800000 == 0x7f800000 {
					return fmt.Errorf("nonfinite %s at %d: %#08x", name, i, b)
				}
			}
			return nil
		}
		run := func(kernel uintptr, out, meta []uint32) error {
			if err := routedCUDAError("poison split output", r.d.memset32(outDev, 0x7fc00001, uintptr(outLen))); err != nil {
				return err
			}
			if err := routedCUDAError("poison split meta", r.d.memset32(metaDev, 0x7fc00001, uintptr(metaLen))); err != nil {
				return err
			}
			if err := r.gpuLaunch(kernel, 4, tokens, 256,
				unsafe.Pointer(&queryDev), unsafe.Pointer(&keysDev), unsafe.Pointer(&valuesDev),
				unsafe.Pointer(&selDev), unsafe.Pointer(&outDev), unsafe.Pointer(&metaDev),
				unsafe.Pointer(&devicePosition), unsafe.Pointer(&past32), unsafe.Pointer(&heads32),
				unsafe.Pointer(&kvHeads32), unsafe.Pointer(&splits32), unsafe.Pointer(&scale),
				unsafe.Pointer(&kvMode32), unsafe.Pointer(&kvHeadBytes32), unsafe.Pointer(&sparseActive32),
				unsafe.Pointer(&idxBudget32), unsafe.Pointer(&idxBlock32), unsafe.Pointer(&idxBudgetBlocks32)); err != nil {
				return err
			}
			if err := routedCUDAError("download split output", r.d.download(unsafe.Pointer(&out[0]), outDev, uintptr(4*len(out)))); err != nil {
				return err
			}
			if err := routedCUDAError("download split meta", r.d.download(unsafe.Pointer(&meta[0]), metaDev, uintptr(4*len(meta)))); err != nil {
				return err
			}
			if err := check("output", out); err != nil {
				return err
			}
			return check("splitMeta", meta)
		}
		if err := run(ref, refOut, refMeta); err != nil {
			return err
		}
		return run(opt, optOut, optMeta)
	})
	if err != nil {
		t.Fatal(err)
	}
	for i := range refOut {
		if refOut[i] != optOut[i] {
			t.Fatalf("sparse q4 prefill output bits mismatch at token %d head %d element %d: prefill=%#08x grouped=%#08x (float %v vs %v)",
				i/(heads*splitWidth), (i/splitWidth)%heads, i%splitWidth,
				optOut[i], refOut[i], math.Float32frombits(optOut[i]), math.Float32frombits(refOut[i]))
		}
	}
	for i := range refMeta {
		if refMeta[i] != optMeta[i] {
			t.Fatalf("sparse q4 prefill splitMeta bits mismatch at token %d head %d element %d: prefill=%#08x grouped=%#08x (float %v vs %v)",
				i/(heads*2), (i/2)%heads, i%2,
				optMeta[i], refMeta[i], math.Float32frombits(optMeta[i]), math.Float32frombits(refMeta[i]))
		}
	}
}
