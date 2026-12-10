package nedotrain

import (
	"bytes"
	"context"
	"math"
	"slices"
	"testing"

	"m31labs.dev/eos/runtime/nedo"
)

func pressureFixture(size int, phase float64) PressureSample {
	n := size * size * size
	sample := PressureSample{RowPtr: make([]uint32, n+1), RHS: make([]float32, n)}
	p := make([]float32, n)
	for i := range n {
		x, y, z := i%size, (i/size)%size, i/(size*size)
		p[i] = float32(math.Sin(float64(x)*.6+phase) + math.Cos(float64(y)*.8+float64(z)*.5+phase))
		var row []uint32
		for _, shift := range [][2]int{{x, 1}, {y, size}, {z, size * size}} {
			if shift[0] > 0 {
				row = append(row, uint32(i-shift[1]))
			}
			if shift[0] < size-1 {
				row = append(row, uint32(i+shift[1]))
			}
		}
		slices.Sort(row)
		sample.ColIdx = append(sample.ColIdx, row...)
		for range row {
			sample.Conductance = append(sample.Conductance, 1)
		}
		sample.RowPtr[i+1] = uint32(len(sample.ColIdx))
	}
	sample.apply(sample.RHS, p)
	return sample
}

func TestPressureWarmStartPostTraining(t *testing.T) {
	cfg := nedo.DefaultConfig(16)
	initial, err := NewInitWeights(cfg, NewRNG(71))
	if err != nil {
		t.Fatal(err)
	}
	oldBytes, err := initial.EncodeMLL("fp32")
	if err != nil {
		t.Fatal(err)
	}
	samples := []PressureSample{pressureFixture(4, .4), pressureFixture(4, 1.2), pressureFixture(5, 1.5)}
	weights, stats, err := TrainPressureWarmStart(context.Background(), initial, samples, PressureTrainOptions{Steps: 128, LearningRate: .001})
	if err != nil {
		t.Fatal(err)
	}
	if !(stats.FinalLoss < stats.InitialLoss*.85) {
		t.Fatalf("post-training did not improve residual loss: %+v", stats)
	}
	freshBytes, err := initial.EncodeMLL("fp32")
	if err != nil || !bytes.Equal(oldBytes, freshBytes) {
		t.Fatal("post-training mutated the source checkpoint")
	}
	packed, err := weights.EncodeMLL("fp16")
	if err != nil {
		t.Fatal(err)
	}
	reloaded, err := nedo.LoadMLLBytes(packed)
	if err != nil {
		t.Fatal(err)
	}
	held := pressureFixture(6, 3.2)
	rawLoss, err := evaluatePressureLoss(initial, held)
	if err != nil {
		t.Fatal(err)
	}
	trainedLoss, err := evaluatePressureLoss(reloaded, held)
	if err != nil {
		t.Fatal(err)
	}
	if !(trainedLoss < rawLoss) {
		t.Fatalf("held-out loss %.6g did not improve over %.6g", trainedLoss, rawLoss)
	}
	t.Logf("mean training loss %.6g → %.6g; held-out loss %.6g → %.6g after FP16 reload", stats.InitialLoss, stats.FinalLoss, rawLoss, trainedLoss)
	if p, err := PredictPressureWarmStart(reloaded, held); err != nil || len(p) != len(held.RHS) {
		t.Fatalf("pressure prediction failed: %v", err)
	}
}
