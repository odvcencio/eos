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

func TestPressureWorkspace(t *testing.T) {
	weights, err := NewInitWeights(nedo.DefaultConfig(16), NewRNG(71))
	if err != nil {
		t.Fatal(err)
	}
	var ws PressureWorkspace
	for _, sample := range []PressureSample{pressureFixture(4, .3), pressureFixture(4, 1.1), pressureFixture(6, 3.2), pressureFixture(4, .3)} {
		in, norm := pressureInput(weights.Config, sample)
		history, err := nedo.NewHistoryState(len(sample.RHS), weights.Config)
		if err != nil {
			t.Fatal(err)
		}
		original, err := weights.StepCPU(history, in.GradCurr, in.RowPtr, in.ColIdx)
		if err != nil {
			t.Fatal(err)
		}
		want, _, scale := pressureDirection(sample, original, norm)
		for i, x := range want {
			want[i] = float32(float64(x) * float64(scale) * norm)
		}
		got := make([]float32, len(want))
		if err := ws.PredictInto(got, weights, sample); err != nil || !slices.Equal(got, want) {
			t.Fatalf("different cold-history proposal, size %d: %v", len(got), err)
		}
		if allocs := testing.AllocsPerRun(5, func() {
			if err := ws.PredictInto(got, weights, sample); err != nil {
				t.Fatal(err)
			}
		}); allocs != 0 {
			t.Fatalf("warmed workspace allocated %.0f times", allocs)
		}
		if err := ws.PredictInto(got[1:], weights, sample); err == nil {
			t.Fatal("accepted short output")
		}
		clear(sample.RHS)
		if err := ws.PredictInto(got, weights, sample); err != nil || !slices.Equal(got, make([]float32, len(got))) {
			t.Fatal("zero input retained earlier pressure", err)
		}
		if len(sample.Conductance) > 0 {
			sample.Conductance[0] = -1
		}
		if err := ws.PredictInto(got, weights, sample); err == nil {
			t.Fatal("accepted an invalid graph after reuse")
		}
	}
}

func BenchmarkPressurePrediction(b *testing.B) {
	weights, err := NewInitWeights(nedo.DefaultConfig(16), NewRNG(71))
	if err != nil {
		b.Fatal(err)
	}
	sample := pressureFixture(8, 3.2)
	b.Run("Fresh", func(b *testing.B) {
		for b.Loop() {
			if _, err := PredictPressureWarmStart(weights, sample); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("Reuse", func(b *testing.B) {
		var ws PressureWorkspace
		dst := make([]float32, len(sample.RHS))
		if err := ws.PredictInto(dst, weights, sample); err != nil {
			b.Fatal(err)
		}
		for b.Loop() {
			if err := ws.PredictInto(dst, weights, sample); err != nil {
				b.Fatal(err)
			}
		}
	})
}
