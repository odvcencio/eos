package viaalign

import (
	"math"
	"math/rand"
	"testing"
)

func TestCUDABatchDALIScoreParity(t *testing.T) {
	if !CUDAAvailable() {
		t.Skip("CUDA driver/device unavailable")
	}
	scorer, err := NewCUDABatchScorer(0)
	if err != nil {
		t.Skipf("CUDA initialization unavailable: %v", err)
	}
	defer scorer.Close()
	rng := rand.New(rand.NewSource(42))
	query := makeRandomChain("query", 32, rng)
	targets := []*Chain{makeRandomChain("a", 32, rng), makeRandomChain("b", 32, rng), makeRandomChain("c", 32, rng)}
	const length = 28
	packedQ, err := PackChainCoords([]*Chain{query}, length)
	if err != nil {
		t.Fatal(err)
	}
	packedT, err := PackChainCoords(targets, length)
	if err != nil {
		t.Fatal(err)
	}
	packed, err := scorer.ScorePacked(packedQ, packedT, len(targets), length)
	if err != nil {
		t.Fatal(err)
	}
	wantPacked, err := BatchDALIScorePackedCPU(packedQ, packedT, len(targets), length)
	if err != nil {
		t.Fatal(err)
	}
	cpu, err := BatchDALIScoreCPU(query, targets, length)
	if err != nil {
		t.Fatal(err)
	}
	chains, err := scorer.ScoreChains(query, targets, length)
	if err != nil {
		t.Fatal(err)
	}
	for i := range targets {
		tol := func(v float64) float64 { return math.Max(.05, 1e-3*math.Abs(v)) }
		if math.Abs(float64(packed[i]-wantPacked[i])) > tol(float64(wantPacked[i])) {
			t.Errorf("packed target %d: got %g want %g", i, packed[i], wantPacked[i])
		}
		if math.Abs(float64(packed[i])-cpu[i]) > tol(cpu[i]) {
			t.Errorf("CPU target %d: got %g want %g", i, packed[i], cpu[i])
		}
		if math.Abs(chains[i]-cpu[i]) > tol(cpu[i]) {
			t.Errorf("ScoreChains target %d: got %g want %g", i, chains[i], cpu[i])
		}
	}
}

func TestPrecomputeQueryDists(t *testing.T) {
	got, err := PrecomputeQueryDists([]float32{0, 0, 0, 3, 4, 0}, 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 4 || got[1] != 5 || got[2] != 5 || got[0] != 0 {
		t.Fatalf("unexpected distances: %v", got)
	}
	if _, err := PrecomputeQueryDists(nil, -1); err == nil {
		t.Fatal("expected invalid length error")
	}
	if _, err := PrecomputeQueryDists(nil, 1); err == nil {
		t.Fatal("expected coordinate length error")
	}
}

func TestPackChainWindows(t *testing.T) {
	c := makeRandomChain("target", 7, rand.New(rand.NewSource(2)))
	short := makeRandomChain("short", 2, rand.New(rand.NewSource(3)))
	packed, owners, err := PackChainWindows([]*Chain{c, short}, 3, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(packed) != 9 || len(owners) != 1 || owners[0].Offset != 0 {
		t.Fatalf("step zero: %d coords, %v", len(packed), owners)
	}
	_, owners, err = PackChainWindows([]*Chain{c, short}, 3, 3)
	if err != nil {
		t.Fatal(err)
	}
	want := []int{0, 3, 4}
	if len(owners) != len(want) {
		t.Fatalf("owners: %+v", owners)
	}
	for i, off := range want {
		if owners[i].Offset != off {
			t.Fatalf("owner %d offset=%d want %d", i, owners[i].Offset, off)
		}
	}
	if _, _, err := PackChainWindows(nil, -1, 1); err == nil {
		t.Fatal("expected invalid length error")
	}
}
