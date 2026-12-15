//go:build linux && (amd64 || arm64)

package cuda

import (
	"context"
	"crypto/sha256"
	"os"
	"testing"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

func TestResidentExpertBankPoolSwitch(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	const width = backend.RoutedTQ3GroupSize
	const layers, sharedDown = 40, 16
	gate := make([]byte, backend.ExpertTQ3.MatrixBytes(2*width, width))
	down := make([]byte, backend.ExpertTQ3.MatrixBytes(width, width))
	changedDown := append([]byte(nil), down...)
	changedDown[0] = 1
	digests := make([][2][sha256.Size]byte, layers)
	for layer := range digests {
		digests[layer][0] = sha256.Sum256(gate)
		if layer < sharedDown {
			digests[layer][1] = sha256.Sum256(down)
		}
	}
	pool, err := NewResidentExpertBankPool(0, digests)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := pool.Close(); err != nil {
			t.Error(err)
		}
	})
	load := func(alternate bool) (*ResidentExperts, error) {
		return pool.Load(context.Background(), 0, width, width, 1, layers, 1,
			turboquant.NewHadamardRoundsWithSeed(width, 3, 3, 42).Spec(), func(layer int, isDown bool) ([]byte, error) {
				if isDown {
					if alternate && layer >= sharedDown {
						return changedDown, nil
					}
					return down, nil
				}
				return gate, nil
			})
	}
	first, err := load(false)
	if err != nil {
		t.Fatal(err)
	}
	if err := pool.Close(); err == nil {
		t.Error("closed the pool under a live decoder")
	}
	gatePtrs, firstStats := first.banks, first.Stats()
	if err := first.Close(); err != nil {
		t.Fatal(err)
	}
	gate[0] = 1
	if bad, err := load(true); err == nil {
		_ = bad.Close()
		t.Fatal("accepted a mismatched shared bank digest")
	}
	gate[0] = 0
	next, err := load(true)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = next.Close() })
	stats := next.Stats()
	for layer, bank := range next.banks {
		if bank[0] != gatePtrs[layer][0] || (layer < sharedDown && bank[1] != gatePtrs[layer][1]) {
			t.Fatalf("layer %d did not reuse the original device allocation", layer)
		}
	}
	gateBytes, downBytes := tq3CompactBytes(2*width, width), tq3CompactBytes(width, width)
	if firstStats.ReusedExpertBanks != 0 || stats.ReusedExpertBanks != layers+sharedDown ||
		stats.ReusedExpertBytes != uint64(layers*gateBytes+sharedDown*downBytes) ||
		stats.StartupExpertBytes != uint64((layers-sharedDown)*downBytes) {
		t.Fatalf("unexpected expert reuse: first=%+v switched=%+v", firstStats, stats)
	}
	if err := next.ForwardResident(layers-1, make([]float32, width), make([]float32, width), []backend.ExpertRoute{{Expert: 0, Weight: 1}}); err != nil {
		t.Fatal(err)
	}
}
