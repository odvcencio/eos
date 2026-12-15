package eosruntime

import (
	"context"
	"errors"
	"slices"
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

func TestLoopedKVGrowthAndRollback(t *testing.T) {
	for _, format := range []LoopedKVFormat{LoopedKVFP32, LoopedKVQ8, LoopedKVQ4} {
		t.Run(string(format), func(t *testing.T) {
			// Odd row widths exercise the spare nibble in a packed Q4 row.
			const capacity = 39
			r := newLoopedKVRing(format, capacity, 2, 1, 3)
			ref := newLoopedKVRing(format, capacity, 2, 1, 3)
			ref.ensureStorage(capacity)
			write := func(ring *loopedKVRing, i int) {
				x := float32(i + 1)
				ring.appendKV(2*i, []float32{x, -x, 3}, []float32{1, x, 2 * x})
			}
			check := func() {
				t.Helper()
				if r.visitCount != ref.visitCount || r.count != ref.count {
					t.Fatalf("visits/count %d/%d want %d/%d", r.visitCount, r.count, ref.visitCount, ref.count)
				}
				for i := 0; i < r.count; i++ {
					for j := 0; j < 3; j++ {
						if r.posCache[i] != ref.posCache[i] || r.kValue(i, j) != ref.kValue(i, j) || r.vValue(i, j) != ref.vValue(i, j) {
							t.Fatalf("after %d tokens, row %d column %d changed", r.visitCount, i, j)
						}
					}
				}
			}
			for _, n := range []int{1, 15, 36, 39, 76, 80} {
				for r.visitCount < n {
					write(r, r.visitCount)
					write(ref, ref.visitCount)
				}
				if n == 1 && len(r.posCache) >= capacity {
					t.Fatal("one token allocated the entire ring")
				}
				check()
				saved := r.snapshotKV(6)
				rows := 0
				for _, part := range saved.rows {
					rows += len(part.posCache)
				}
				if want := max(0, min(n, capacity)+6-capacity); rows != want {
					t.Fatalf("saved %d rows at %d visits, want %d", rows, n, want)
				}
				for _, size := range []int{6, 2} {
					for i := range size {
						write(r, 200+i)
					}
					r.restoreKV(&saved)
					check()
				}
			}
		})
	}
}

func TestLoopedSpeculativeLookupIsReadOnly(t *testing.T) {
	mock := &loopedMoEFastMockExecutor{greedySeq: []int32{10, 11, 42, 13}}
	dec, _, _ := buildLoopedMoEFastTestFixture(t, mock)
	st := dec.NewState()
	got, stats, err := dec.GenerateSpeculative(st, []int{10, 11, 12}, 4, nil, LoopedSpeculativeConfig{EnablePromptLookup: true})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, []int{10, 11, 42, 13}) || stats.Accepted != 1 || stats.Rollbacks != 0 || st.pos != 6 {
		t.Fatalf("lookup output %v, stats %+v, pos %d", got, stats, st.pos)
	}
	if mock.snapshotCalls != 0 || mock.restoreCalls != 0 || mock.forwardWithLogitsCalls != 0 || mock.decodeGreedyCalls != 4 {
		t.Fatalf("unexpected device work %+v", mock)
	}
}

type loopedFailingCheckpoint struct {
	*loopedMoEFastMockExecutor
	saveErr, restoreErr error
}

func (m *loopedFailingCheckpoint) SnapshotLoopedStateGPU() (*backend.LoopedMoEStateSnapshot, error) {
	return &backend.LoopedMoEStateSnapshot{}, m.saveErr
}

func (m *loopedFailingCheckpoint) RestoreLoopedStateGPU(*backend.LoopedMoEStateSnapshot) error {
	return m.restoreErr
}

func TestLoopedCheckpointFailureStopsBranch(t *testing.T) {
	failure := errors.New("device checkpoint failed")
	mock := &loopedMoEFastMockExecutor{greedySeq: []int32{10, 11, 12}}
	dec, tok, _ := buildLoopedMoEFastTestFixture(t, mock)
	for _, save := range []bool{true, false} {
		device := &loopedFailingCheckpoint{loopedMoEFastMockExecutor: mock}
		if save {
			device.saveErr = failure
		} else {
			device.restoreErr = failure
		}
		dec.deviceExec = device
		_, _, err := dec.GenerateSpeculative(dec.NewState(), []int{10}, 3, nil, LoopedSpeculativeConfig{EnableLoopEarlyExit: true, DraftPasses: 1})
		if !errors.Is(err, failure) {
			t.Fatalf("save=%v draft error = %v", save, err)
		}
		_, err = loopedGenerateTokens(context.Background(), dec, tok, []int32{10}, loopedGenerationOptions{MaxNewTokens: 2, BestOf: 2})
		if !errors.Is(err, failure) {
			t.Fatalf("save=%v best-of error = %v", save, err)
		}
	}
}
