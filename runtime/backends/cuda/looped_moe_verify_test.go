//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"bytes"
	"math"
	"slices"
	"testing"
)

func TestLoopedCUDAVerifyBlock(t *testing.T) {
	for _, format := range []string{"fp32", "q4"} {
		t.Run(format, func(t *testing.T) {
			t.Setenv("EOS_LOOPED_NO_GRAPH", "0")
			const passes = 2
			m := newLoopedTestGPU(t, format, 19, passes)
			embed := func(i int) []float32 {
				row := make([]float32, 64)
				for j := range row {
					row[j] = float32(math.Sin(float64(i+17*j) * .31))
				}
				return row
			}
			step := func(row []float32) int32 {
				t.Helper()
				tok, err := m.DecodeGreedyLoopedTokenGPU(row, passes)
				if err != nil {
					t.Fatal(err)
				}
				return tok
			}
			snapshot := func() []byte {
				t.Helper()
				s, err := m.SnapshotLoopedStateGPU()
				if err != nil {
					t.Fatal(err)
				}
				return s.Data
			}
			// The sliding ring wraps at 16, the full ring at 19.
			for _, seq := range []struct{ pos, size int }{{1, 2}, {14, 8}, {18, 4}, {35, 8}} {
				for m.loopedDevice().pos < seq.pos {
					step(embed(m.loopedDevice().pos))
				}
				initial := snapshot()
				restore, err := m.CheckpointLoopedStateGPU(seq.size)
				if err != nil {
					t.Fatal(err)
				}
				rows := make([][]float32, seq.size)
				want, got := make([]int32, seq.size), make([]int32, seq.size)
				for i := range rows {
					rows[i] = embed(seq.pos + i)
					want[i] = step(rows[i])
				}
				final := snapshot()
				if err := restore(); err != nil {
					t.Fatal(err)
				}
				rewind, err := m.VerifyLoopedDraftGPU(rows, got)
				if err != nil || rewind == nil {
					t.Fatalf("verify block at %d failed or unavailable: %v", seq.pos, err)
				}
				if !slices.Equal(want, got) || !bytes.Equal(final, snapshot()) {
					t.Fatalf("block at %d changed state or choices: got %v, want %v", seq.pos, got, want)
				}
				if err := rewind(); err != nil {
					t.Fatal(err)
				}
				if m.loopedDevice().pos != seq.pos || !bytes.Equal(initial, snapshot()) {
					t.Fatalf("inexact rewind at %d", seq.pos)
				}
				if err := rewind(); err == nil {
					t.Fatal("reused an expired verifier checkpoint")
				}
			}
			t.Setenv("EOS_LOOPED_NO_GRAPH", "1")
			before := snapshot()
			rewind, err := m.VerifyLoopedDraftGPU([][]float32{embed(1), embed(2)}, make([]int32, 2))
			if err != nil || rewind != nil || !bytes.Equal(before, snapshot()) {
				t.Fatalf("disabled graph must decline before advancing: %v", err)
			}
		})
	}
}
