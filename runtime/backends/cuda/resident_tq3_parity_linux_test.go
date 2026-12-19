//go:build linux && (amd64 || arm64)

package cuda

import (
	"context"
	"encoding/binary"
	"math"
	"math/rand"
	"os"
	"testing"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

func TestRecurrentMoECUDATQ3ShortBatchBits(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	t.Run("wholeTiles", func(t *testing.T) { checkTQ3ShortBatchBits(t, 512, 512) })
	t.Run("mini", func(t *testing.T) { checkTQ3ShortBatchBits(t, 2304, 1152) })
	t.Run("threeGroupTail", func(t *testing.T) { checkTQ3ShortBatchBits(t, 896, 384) })
}

func checkTQ3ShortBatchBits(t *testing.T, hidden, expertWidth int) {
	const (
		numLayers  = 1
		numExperts = 8
		topK       = 4
		tokens     = 16
	)
	// Deterministic inputs and routes shared by both cases.
	inRng := rand.New(rand.NewSource(90210))
	inputs := make([]float32, tokens*hidden)
	for i := range inputs {
		inputs[i] = float32(inRng.NormFloat64()) * 0.05
	}
	routesAll := make([]backend.ExpertRoute, tokens*topK)
	for tok := range tokens {
		// Force collisions on expert 0 while rotating the other routes.
		experts := [topK]int{0, 1 + tok%7, 1 + (tok+1)%7, 1 + (tok+3)%7}
		for k, e := range experts {
			w := float32(0.173 + 0.031*float64((tok+2*k)%5) + 0.007*float64((tok*k+k)%3))
			routesAll[tok*topK+k] = backend.ExpertRoute{Expert: e, Weight: w}
		}
	}
	// Exercise fused (tile 8) and split gate/up with both norm formats.
	spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
	cases := []struct{ tile, normBytes int }{{tile: 8, normBytes: 1}, {tile: 16, normBytes: 4}, {tile: 40, normBytes: 1}}
	for _, tc := range cases {
		p := backend.ExpertTQ3
		rng := rand.New(rand.NewSource(int64(7000 + tc.tile)))
		expertBank := func(rows, cols int) []byte {
			page := p.MatrixBytes(rows, cols)
			codes := rows * cols * 3 / 8
			bank := make([]byte, numExperts*page)
			for e := range numExperts {
				base := e * page
				_, _ = rng.Read(bank[base : base+codes])
				for i := codes; i+4 <= page; i += 4 {
					binary.LittleEndian.PutUint32(bank[base+i:], math.Float32bits(0.02+0.02*rng.Float32()))
				}
			}
			return bank
		}
		gateBank := expertBank(2*expertWidth, hidden) // gate+up, as source bytes
		downBank := expertBank(hidden, expertWidth)   // down, as source bytes
		m, err := NewResidentExperts(context.Background(), 0, hidden, expertWidth, topK, numLayers, numExperts, p, spec,
			func(layer int, down bool) ([]byte, error) {
				if down {
					return downBank, nil
				}
				return gateBank, nil
			}, tc.normBytes)
		if err != nil {
			t.Fatalf("tile%d: NewResidentExperts: %v", tc.tile, err)
		}
		t.Cleanup(func() { _ = m.Close() })
		if err := m.EnableTQ3PrefillWithTile(tokens, tc.tile); err != nil {
			t.Fatalf("tile%d: EnableTQ3PrefillWithTile: %v", tc.tile, err)
		}
		// Offset the same packed banks by one word for an independent
		// scalar reference. The codes and FP32 norms stay word-aligned.
		aligned := m.banks[0]
		if err := m.r.withContext(func() error {
			for col, stride := range []int{m.gateBytes, m.downBytes} {
				n := numExperts * stride
				var base uint64
				if err := m.r.allocate(&base, n+4, true); err != nil {
					return err
				}
				m.banks[0][col] = base + 4
				if err := routedCUDAError("copy scalar TQ3 bank", m.r.d.copyAsync(base+4, aligned[col], uintptr(n), 0)); err != nil {
					return err
				}
			}
			return nil
		}); err != nil {
			t.Fatal(err)
		}
		// Independent per-token references, computed once for this case.
		refs := make([]float32, tokens*hidden)
		nonzero := 0
		for tok := range tokens {
			dst := refs[tok*hidden : (tok+1)*hidden]
			in := inputs[tok*hidden : (tok+1)*hidden]
			if err := m.ForwardResident(0, dst, in, routesAll[tok*topK:(tok+1)*topK]); err != nil {
				t.Fatalf("tile%d tok%d: ForwardResident: %v", tc.tile, tok, err)
			}
			for i, v := range dst {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					t.Fatalf("tile%d tok%d idx%d: nonfinite reference %v", tc.tile, tok, i, v)
				}
				if v != 0 {
					nonzero++
				}
			}
		}
		if nonzero == 0 {
			t.Fatalf("tile%d: all-zero reference outputs (broken setup)", tc.tile)
		}
		m.banks[0] = aligned
		gotToken := make([]float32, hidden)
		for tok := range tokens {
			if err := m.ForwardResident(0, gotToken, inputs[tok*hidden:(tok+1)*hidden], routesAll[tok*topK:(tok+1)*topK]); err != nil {
				t.Fatal(err)
			}
			for j, v := range gotToken {
				want := refs[tok*hidden+j]
				if math.Float32bits(v) != math.Float32bits(want) {
					t.Fatalf("tile%d tok%d idx%d: vector %08x != scalar %08x", tc.tile, tok, j, math.Float32bits(v), math.Float32bits(want))
				}
			}
		}
		for n := 2; n <= tokens; n++ {
			got := make([]float32, n*hidden)
			if err := m.ForwardResidentBlock(0, got, inputs[:n*hidden], routesAll[:n*topK]); err != nil {
				t.Fatalf("tile%d n=%d: ForwardResidentBlock: %v", tc.tile, n, err)
			}
			for i, v := range got {
				if math.Float32bits(v) != math.Float32bits(refs[i]) {
					t.Fatalf("tile%d n=%d tok%d idx%d: bits %08x != reference %08x",
						tc.tile, n, i/hidden, i%hidden, math.Float32bits(v), math.Float32bits(refs[i]))
				}
			}
		}
	}
}
