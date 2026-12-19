//go:build linux && cgo

package cuda

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

// Exercise the same forward/backward pair for parity and timing. The last
// positions can contain padding whose IDs also occur in the valid prefix.
func documentAttentionPair(t testing.TB, k *FastKernels, q, key, v, dy []float32, docs []int32, length, valid, qh int, bf16, causal bool, window int) (func(), [4]uint64) {
	t.Helper()
	const dim = 64
	keep := func(p uint64, err error) uint64 {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { k.Free(p) })
		return p
	}
	upload := func(x []float32) uint64 {
		if bf16 {
			return keep(uploadAsBF16(t, k, x), nil)
		}
		return keep(k.UploadF32(x))
	}
	var docPtr, lens uint64
	if docs != nil {
		docPtr = keep(k.UploadI32(docs))
	}
	if valid < length {
		lens = keep(k.UploadI32([]int32{int32(valid)}))
	}
	dq, dk, dv, dout := upload(q), upload(key), upload(v), upload(dy)
	scratch := func(n int) uint64 { return keep(k.AllocF32(n)) }
	lse, row := scratch(length*qh), scratch(length*qh)
	dst := [4]uint64{scratch(len(q)), scratch(len(q)), scratch(len(key)), scratch(len(v))}
	return func() {
		if err := k.FlashAttnFwdWindowDoc(0, dq, dk, dv, dst[0], lse, lens, docPtr, 1, length, qh, 1, dim, .125, causal, window, bf16); err != nil {
			t.Fatal(err)
		}
		if err := k.FlashAttnBwdWindowDoc(0, dq, dk, dv, dst[0], dout, lse, row, dst[1], dst[2], dst[3], lens, docPtr, 1, length, qh, 1, dim, .125, causal, window, bf16); err != nil {
			t.Fatal(err)
		}
	}, dst
}

func TestFastDocumentTiles(t *testing.T) {
	k := requireFastKernels(t)
	defer k.Close()
	const length, valid, qh, dim = 269, 257, 2, 64
	docs := make([]int32, length)
	for i := range docs {
		docs[i] = []int32{-3, 11, -3, 7, 11}[i/64]
	}
	// A single interior match rules out shortcuts based on tile endpoints.
	docs[77], docs[233] = -3, 11
	for _, bf16 := range []bool{false, true} {
		for _, causal := range []bool{false, true} {
			t.Run(fmt.Sprintf("BF16_%t_Causal_%t", bf16, causal), func(t *testing.T) {
				rng := rand.New(rand.NewSource(404))
				x := func(n int) []float32 {
					a := hostRandF32(rng, n, .6)
					if bf16 {
						return hostRoundBF16(a)
					}
					return a
				}
				q, key, v, dy := x(length*qh*dim), x(length*dim), x(length*dim), x(length*qh*dim)
				window := 0
				if !causal {
					window = 267
				}
				run, ptr := documentAttentionPair(t, k, q, key, v, dy, docs, length, valid, qh, bf16, causal, window)
				run()
				if err := k.Sync(); err != nil {
					t.Fatal(err)
				}
				o, dq, dk, dv := hostFlashAttnDocRef(q[:valid*qh*dim], key[:valid*dim], v[:valid*dim], dy[:valid*qh*dim], docs[:valid], 1, valid, qh, 1, dim, .125, causal, window)
				for i, want := range [][]float32{o, dq, dk, dv} {
					got := make([]float32, len(want))
					if bf16 && i == 0 {
						got = downloadFromBF16(t, k, ptr[i], len(got))
					} else if err := k.DownloadF32(got, ptr[i]); err != nil {
						t.Fatal(err)
					}
					tol := 1e-5
					if bf16 {
						tol = .02
					}
					for j, z := range got {
						if !(math.Abs(float64(z-want[j])) <= tol) {
							t.Fatalf("tensor %d element %d got %g want %g", i, j, z, want[j])
						}
					}
				}
			})
		}
	}
}

func BenchmarkFastDocumentAttention(b *testing.B) {
	k := requireFastKernels(b)
	defer k.Close()
	const n, qh, dim = 2048, 4, 64
	for _, span := range []int{0, n, 256, 64} {
		b.Run(fmt.Sprintf("DocLen_%d", span), func(b *testing.B) {
			var docs []int32
			if span != 0 {
				docs = make([]int32, n)
				for i := range docs {
					docs[i] = int32(i / span)
				}
			}
			rng := rand.New(rand.NewSource(200))
			x := func(h int) []float32 { return hostRandF32(rng, n*h*dim, .6) }
			run, _ := documentAttentionPair(b, k, x(qh), x(1), x(1), x(qh), docs, n, n, qh, true, true, 0)
			run()
			if err := k.Sync(); err != nil {
				b.Fatal(err)
			}
			b.ResetTimer()
			for range b.N {
				run()
			}
			if err := k.Sync(); err != nil {
				b.Fatal(err)
			}
			b.StopTimer()
		})
	}
}
