//go:build linux && cgo

package cuda

import (
	"fmt"
	"math"
	"testing"
)

// Every thread owns multiple columns. The IDs include repeated columns,
// an invalid ID and hits on both sides of the chunk boundary.
func TestFastSparseTeacherChunk(t *testing.T) {
	k := requireFastKernels(t)
	defer k.Close()
	for _, topK := range []int{1, 8, 32, 33} {
		t.Run(fmt.Sprintf("K%d", topK), func(t *testing.T) {
			const start, width, vocab = 91, 513, 704
			const softcap = 1.5
			const alpha = float32(.625)
			const rows = 2
			logits := make([]float32, rows*width)
			ids := make([]int32, rows*topK)
			probs := make([]float32, rows*topK)
			mass := make([]float64, vocab)
			var total float64
			for i := range topK {
				id := []int{start + 1, start + 129, start + 1, start - 1, -1, start + width - 1, start + width, start + 385}[i%8]
				ids[i] = int32(id)
				probs[i] = .75 / float32(topK)
				if id >= 0 && id < vocab {
					mass[id] += float64(probs[i])
					total += float64(probs[i])
				}
			}
			sum := float64(vocab - width)
			for i := range logits {
				logits[i] = float32(i%11-5) / 4
				if i < width {
					sum += math.Exp(softcap * math.Tanh(float64(logits[i])/softcap))
				}
			}
			alloc := func(v uint64, err error) uint64 {
				t.Helper()
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { k.Free(v) })
				return v
			}
			x := alloc(k.UploadF32(logits))
			targets := alloc(k.UploadI32([]int32{start + 1, -1}))
			teacher := alloc(k.UploadI32(ids))
			q := alloc(k.UploadF32(probs))
			maxRow := alloc(k.UploadF32([]float32{0, 0}))
			sums := alloc(k.UploadF32([]float32{float32(sum), 1}))
			valid := alloc(k.UploadI32([]int32{1}))
			loss := alloc(k.UploadF32([]float32{0}))
			if err := k.CEChunkDistillGradSoftcap(0, x, targets, teacher, q, maxRow, sums, maxRow, valid, loss, rows, start, width, vocab, topK, alpha, softcap, false, false); err != nil {
				t.Fatal(err)
			}
			got := make([]float32, len(logits))
			if err := k.DownloadF32(got, x); err != nil {
				t.Fatal(err)
			}
			var wantLoss float64
			for i, z := range logits {
				var want float64
				if i < width {
					u := math.Tanh(float64(z) / softcap)
					capped := softcap * u
					v := start + i
					scaled := float64(alpha) * mass[v]
					wantLoss += scaled * (math.Log(sum) - capped)
					if i == 1 {
						scaled += float64(1 - alpha)
					}
					want = ((float64(1-alpha)+float64(alpha)*total)*math.Exp(capped)/sum - scaled) * (1 - u*u)
				}
				if !(math.Abs(float64(got[i])-want) < 1e-6) {
					t.Fatalf("gradient %d got %.9g want %.9g", i, got[i], want)
				}
			}
			if err := k.DownloadF32(got[:1], loss); err != nil {
				t.Fatal(err)
			}
			if !(math.Abs(float64(got[0])-wantLoss) < 2e-5) {
				t.Fatalf("soft loss %.9g want %.9g", got[0], wantLoss)
			}
		})
	}
}

func BenchmarkFastSparseTeacherChunk(b *testing.B) {
	k := requireFastKernels(b)
	defer k.Close()
	const n, v, top = 512, 8192, 8
	alloc := func(p uint64, err error) uint64 {
		b.Helper()
		if err != nil {
			b.Fatal(err)
		}
		return p
	}
	y := make([]int32, n*top)
	q := make([]float32, n*top)
	for i := range y {
		y[i] = int32(i * 193 % v)
		q[i] = .1
	}
	x := alloc(k.UploadF32(make([]float32, n*v)))
	defer k.Free(x)
	ids := alloc(k.UploadI32(y))
	defer k.Free(ids)
	prob := alloc(k.UploadF32(q))
	defer k.Free(prob)
	zero := alloc(k.UploadF32(make([]float32, n)))
	defer k.Free(zero)
	sums := make([]float32, n)
	for i := range sums {
		sums[i] = v
	}
	sum := alloc(k.UploadF32(sums))
	defer k.Free(sum)
	valid := alloc(k.UploadI32([]int32{n}))
	defer k.Free(valid)
	loss := alloc(k.UploadF32([]float32{0}))
	defer k.Free(loss)
	if err := k.Sync(); err != nil {
		b.Fatal(err)
	}
	b.ResetTimer()
	for range b.N {
		if err := k.CEChunkDistillGrad(0, x, ids, ids, prob, zero, sum, zero, valid, loss, n, 0, v, v, top, .5, true, false); err != nil {
			b.Fatal(err)
		}
	}
	if err := k.Sync(); err != nil {
		b.Fatal(err)
	}
	b.StopTimer()
}
