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
