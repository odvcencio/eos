//go:build linux && (amd64 || arm64)

package cuda

import (
	"bytes"
	"context"
	"encoding/binary"
	"math"
	"math/rand"
	"os"
	"testing"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

func TestRecurrentMoECUDAResidentExpertsUVASpillParity(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	const (
		hidden  = 256
		width   = 128
		topK    = 2
		layers  = 4
		experts = 4
		block   = 4
	)
	spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
	packing := backend.ExpertTQ3
	gatePage := packing.MatrixBytes(2*width, hidden)
	gateCodes := 2 * width * hidden * 3 / 8
	downPage := packing.MatrixBytes(hidden, width)
	downCodes := hidden * width * 3 / 8

	rng := rand.New(rand.NewSource(90210))
	makeBank := func(pages, codes int) []byte {
		bank := make([]byte, experts*pages)
		for e := range experts {
			p := bank[e*pages : (e+1)*pages]
			_, _ = rng.Read(p[:codes])
			for i := codes; i < pages; i += 4 {
				binary.LittleEndian.PutUint32(p[i:], math.Float32bits(0.02+0.03*rng.Float32()))
			}
		}
		return bank
	}

	gateBanks := make([][]byte, layers)
	downBanks := make([][]byte, layers)
	for l := range layers {
		gateBanks[l] = makeBank(gatePage, gateCodes)
		downBanks[l] = makeBank(downPage, downCodes)
	}
	read := func(layer int, down bool) ([]byte, error) {
		src := gateBanks[layer]
		if down {
			src = downBanks[layer]
		}
		out := make([]byte, len(src))
		copy(out, src)
		return out, nil
	}

	gpu, err := NewResidentExperts(context.Background(), 0, hidden, width, topK, layers, experts, packing, spec, read, 1)
	if err != nil {
		t.Fatalf("NewResidentExperts: %v", err)
	}
	defer func() {
		if err := gpu.Close(); err != nil {
			t.Errorf("gpu.Close: %v", err)
		}
	}()
	if err := gpu.EnableTQ3Prefill(block); err != nil {
		t.Fatalf("gpu.EnableTQ3Prefill: %v", err)
	}

	inputSingle := make([]float32, hidden)
	for i := range inputSingle {
		inputSingle[i] = rng.Float32()*2 - 1
	}
	routesSingle := []backend.ExpertRoute{
		{Expert: 1, Weight: 0.65},
		{Expert: 3, Weight: 0.35},
	}
	inputBlock := make([]float32, block*hidden)
	for i := range inputBlock {
		inputBlock[i] = rng.Float32()*2 - 1
	}
	routesBlock := make([]backend.ExpertRoute, block*topK)
	for tok := range block {
		routesBlock[tok*topK] = backend.ExpertRoute{Expert: tok % experts, Weight: 0.6}
		routesBlock[tok*topK+1] = backend.ExpertRoute{Expert: (tok + 2) % experts, Weight: 0.4}
	}

	wantSingle := make([][]float32, layers)
	wantBlock := make([][]float32, layers)
	for layer := range layers {
		wantSingle[layer] = make([]float32, hidden)
		if err := gpu.ForwardResident(layer, wantSingle[layer], inputSingle, routesSingle); err != nil {
			t.Fatalf("gpu.ForwardResident(layer=%d): %v", layer, err)
		}
		wantBlock[layer] = make([]float32, block*hidden)
		if err := gpu.ForwardResidentBlock(layer, wantBlock[layer], inputBlock, routesBlock); err != nil {
			t.Fatalf("gpu.ForwardResidentBlock(layer=%d): %v", layer, err)
		}
	}

	checkParity := func(label string, candidate *ResidentExperts) {
		t.Helper()
		if err := candidate.EnableTQ3Prefill(block); err != nil {
			t.Fatalf("%s EnableTQ3Prefill: %v", label, err)
		}
		gotSingle := make([]float32, hidden)
		gotBlock := make([]float32, block*hidden)
		for layer := range layers {
			if err := candidate.ForwardResident(layer, gotSingle, inputSingle, routesSingle); err != nil {
				t.Fatalf("%s ForwardResident(layer=%d): %v", label, layer, err)
			}
			for i := range gotSingle {
				if d := math.Abs(float64(wantSingle[layer][i] - gotSingle[i])); d > 1e-6 {
					t.Fatalf("%s ForwardResident layer %d diff=%e > 1e-6", label, layer, d)
				}
			}
			if err := candidate.ForwardResidentBlock(layer, gotBlock, inputBlock, routesBlock); err != nil {
				t.Fatalf("%s ForwardResidentBlock(layer=%d): %v", label, layer, err)
			}
			for i := range gotBlock {
				if d := math.Abs(float64(wantBlock[layer][i] - gotBlock[i])); d > 1e-6 {
					t.Fatalf("%s ForwardResidentBlock layer %d diff=%e > 1e-6", label, layer, d)
				}
			}
		}
	}

	gs := gpu.Stats()

	t.Run("full_layers", func(t *testing.T) {
		uva, err := NewResidentExpertsWithUVALayers(context.Background(), 0, hidden, width, topK, layers, experts, packing, spec, read, 1, 2)
		if err != nil {
			t.Fatalf("NewResidentExpertsWithUVALayers: %v", err)
		}
		defer func() {
			if err := uva.Close(); err != nil {
				t.Errorf("uva.Close: %v", err)
			}
		}()
		us := uva.Stats()
		if us.ResidentExpertUVALayers != 2 || us.ResidentExpertUVABanks != 4 || us.ResidentExpertUVABytes == 0 {
			t.Fatalf("unexpected full-layer UVA stats: %+v", us)
		}
		if us.ResidentExpertBytes+us.ResidentExpertUVABytes != gs.ResidentExpertBytes {
			t.Fatalf("byte accounting mismatch: gpu=%d uva=(%d+%d)",
				gs.ResidentExpertBytes, us.ResidentExpertBytes, us.ResidentExpertUVABytes)
		}
		checkParity("uvaLayers=2", uva)
	})

	t.Run("down_first_banks", func(t *testing.T) {
		uva, err := NewResidentExpertsWithUVABanks(context.Background(), 0, hidden, width, topK, layers, experts, packing, spec, read, 1, 0, 2)
		if err != nil {
			t.Fatalf("NewResidentExpertsWithUVABanks: %v", err)
		}
		defer func() {
			if err := uva.Close(); err != nil {
				t.Errorf("uva.Close: %v", err)
			}
		}()
		us := uva.Stats()
		wantDownBytes := uint64(2 * experts * tq3CompactBytes(hidden, width))
		if us.ResidentExpertUVABanks != 2 || us.ResidentExpertUVALayers != 2 || us.ResidentExpertUVABytes != wantDownBytes {
			t.Fatalf("unexpected down-first bank UVA stats: got %+v want banks=2 layers=2 bytes=%d", us, wantDownBytes)
		}
		if us.ResidentExpertBytes+us.ResidentExpertUVABytes != gs.ResidentExpertBytes {
			t.Fatalf("byte accounting mismatch: gpu=%d uva=(%d+%d)",
				gs.ResidentExpertBytes, us.ResidentExpertBytes, us.ResidentExpertUVABytes)
		}
		checkParity("uvaBanks=2", uva)
	})

	for _, tc := range []struct {
		name string
		tile int
	}{
		{"shared_memory_down_prefill", 16},
		{"shared_memory_down_prefill_tile32", 32},
		{"shared_memory_down_prefill_tile40", 40},
	} {
		t.Run(tc.name, func(t *testing.T) {
			const tokens = residentUVADownPrefillMinTokens + 9
			const wide = residentUVADownPrefillWidth
			var wideBanks [layers][2][]byte
			for layer := range wideBanks {
				wideBanks[layer][0] = makeBank(packing.MatrixBytes(2*wide, hidden), 2*wide*hidden*3/8)
				wideBanks[layer][1] = makeBank(packing.MatrixBytes(hidden, wide), hidden*wide*3/8)
			}
			readWide := func(layer int, down bool) ([]byte, error) {
				if down {
					return wideBanks[layer][1], nil
				}
				return wideBanks[layer][0], nil
			}
			newModel := func(pinned, tile int) *ResidentExperts {
				t.Helper()
				model, err := NewResidentExpertsWithUVABanks(context.Background(), 0, hidden, wide, topK,
					layers, experts, packing, spec, readWide, 1, 0, pinned)
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() {
					if err := model.Close(); err != nil {
						t.Error(err)
					}
				})
				if err := model.EnableTQ3PrefillWithTile(tokens, tile); err != nil {
					t.Fatal(err)
				}
				return model
			}
			reference, shared := newModel(0, 16), newModel(2, tc.tile)
			deviceBytes := shared.Stats().TotalDeviceBufferBytes
			input := make([]float32, tokens*hidden)
			for i := range input {
				input[i] = rng.Float32()*2 - 1
			}
			routes := make([]backend.ExpertRoute, tokens*topK)
			want, got := make([]float32, len(input)), make([]float32, len(input))
			for expertPair := range 2 {
				for token := range tokens {
					routes[token*topK] = backend.ExpertRoute{Expert: 2 * expertPair, Weight: 0.6}
					routes[token*topK+1] = backend.ExpertRoute{Expert: 2*expertPair + 1, Weight: 0.4}
				}
				for layer := range layers {
					if err := reference.ForwardResidentBlock(layer, want, input, routes); err != nil {
						t.Fatal(err)
					}
					if err := shared.ForwardResidentBlock(layer, got, input, routes); err != nil {
						t.Fatal(err)
					}
					for i := range want {
						if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
							t.Fatalf("expert pair %d layer %d output %d: got %g, want %g", expertPair, layer, i, got[i], want[i])
						}
					}
				}
			}
			stats := shared.Stats()
			if stats.PrefillUVASharedDownBanks != 4 {
				t.Fatalf("used shared memory for %d down banks, want 4", stats.PrefillUVASharedDownBanks)
			}
			if stats.TotalDeviceBufferBytes != deviceBytes {
				t.Fatalf("shared-memory prefill allocated %d device bytes", stats.TotalDeviceBufferBytes-deviceBytes)
			}
		})
	}
}

func TestCompactTQ3BankParallelParity(t *testing.T) {
	const (
		rows = 128
		cols = 256
	)
	oldStride := backend.ExpertTQ3.MatrixBytes(rows, cols)
	newStride := tq3CompactBytes(rows, cols)
	codes := rows * cols * 3 / 8
	minNorm, maxNorm := math.Exp2(-16), math.Exp2(15.75)

	seqCompact := func(data []byte, experts int) ([]byte, error) {
		out := make([]byte, experts*newStride)
		for id := range experts {
			src := data[id*oldStride : (id+1)*oldStride]
			dst := out[id*newStride : (id+1)*newStride]
			copy(dst[:codes], src[:codes])
			for i := range newStride - codes {
				norm := float64(math.Float32frombits(binary.LittleEndian.Uint32(src[codes+i*4:])))
				if norm == 0 {
					continue
				}
				if norm < minNorm || norm > maxNorm || math.IsNaN(norm) {
					return nil, os.ErrInvalid
				}
				dst[codes+i] = byte(int(math.Round(math.Log2(norm)*8)) + 129)
			}
		}
		return out, nil
	}

	rng := rand.New(rand.NewSource(12345))
	for _, experts := range []int{1, 64} {
		data := make([]byte, experts*oldStride)
		for id := range experts {
			p := data[id*oldStride : (id+1)*oldStride]
			_, _ = rng.Read(p[:codes])
			for i := codes; i < oldStride; i += 4 {
				if (i/4)%17 == 0 {
					binary.LittleEndian.PutUint32(p[i:], 0)
					continue
				}
				binary.LittleEndian.PutUint32(p[i:], math.Float32bits(0.005+2.5*rng.Float32()))
			}
		}
		want, err := seqCompact(data, experts)
		if err != nil {
			t.Fatalf("seqCompact(%d): %v", experts, err)
		}
		got, err := compactTQ3Bank(data, experts, rows, cols)
		if err != nil {
			t.Fatalf("compactTQ3Bank(%d): %v", experts, err)
		}
		if !bytes.Equal(got, want) {
			t.Fatalf("compactTQ3Bank(%d) output mismatch vs sequential", experts)
		}
	}

	bad := make([]byte, 16*oldStride)
	binary.LittleEndian.PutUint32(bad[11*oldStride+codes:], math.Float32bits(1e9))
	if _, err := compactTQ3Bank(bad, 16, rows, cols); err == nil {
		t.Fatal("expected out-of-range norm error from compactTQ3Bank")
	}
}
