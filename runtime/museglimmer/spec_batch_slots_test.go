//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"testing"
)

func TestSpecBatchValidateArgs(t *testing.T) {
	cases := []struct {
		name      string
		slots     []int
		positions []int
		tokens    []int
		maxSlots  int
		capFull   int
		wantErr   bool
	}{
		{"empty", nil, nil, nil, 4, 128, true},
		{"over_max_16", make([]int, 17), make([]int, 17), make([]int, 17), 4, 128, true},
		{"len_mismatch_pos", []int{0, 0}, []int{1}, []int{10, 11}, 4, 128, true},
		{"len_mismatch_tok", []int{0, 0}, []int{1, 2}, []int{10}, 4, 128, true},
		{"neg_slot", []int{-1}, []int{0}, []int{10}, 4, 128, true},
		{"slot_oob", []int{4}, []int{0}, []int{10}, 4, 128, true},
		{"neg_pos", []int{0}, []int{-1}, []int{10}, 4, 128, true},
		{"pos_oob", []int{0}, []int{128}, []int{10}, 4, 128, true},
		{"non_monotonic_same_pos", []int{0, 0}, []int{5, 5}, []int{10, 11}, 4, 128, true},
		{"non_monotonic_decreasing", []int{0, 0}, []int{5, 4}, []int{10, 11}, 4, 128, true},
		{"non_monotonic_gap", []int{0, 0}, []int{5, 7}, []int{10, 11}, 4, 128, true},
		{"non_monotonic_interleaved", []int{0, 1, 0}, []int{5, 10, 7}, []int{1, 2, 3}, 4, 128, true},
		{"valid_single_slot", []int{0, 0, 0, 0}, []int{4, 5, 6, 7}, []int{1, 2, 3, 4}, 4, 128, false},
		{"valid_multi_slot_interleaved", []int{0, 1, 0, 1, 2}, []int{4, 10, 5, 11, 0}, []int{1, 2, 3, 4, 5}, 4, 128, false},
		{"valid_exact_16", []int{0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3}, []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, make([]int, 16), 4, 128, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := validateSpecBatchArgs(tc.slots, tc.positions, tc.tokens, tc.maxSlots, tc.capFull)
			if tc.wantErr && err == nil {
				t.Fatalf("expected error, got nil")
			}
			if !tc.wantErr && err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
		})
	}
}

func TestSpecBatchSlideSpan(t *testing.T) {
	if err := validateSpecBatchSlideSpan([]int{0, 0, 0, 0}, []int{0, 1, 2, 3}, 4); err != nil {
		t.Fatalf("span 4 in cap 4 should succeed: %v", err)
	}
	if err := validateSpecBatchSlideSpan([]int{0, 0, 0, 0}, []int{0, 1, 2, 3}, 3); err == nil {
		t.Fatalf("span 4 in cap 3 should fail")
	}
	if err := validateSpecBatchSlideSpan([]int{0, 0, 0, 0}, []int{0, 1, 2, 3}, 0); err != nil {
		t.Fatalf("disabled slide cap should succeed: %v", err)
	}
}

func TestEnsureSlotMetaCapAndSetSlotSeqLen(t *testing.T) {
	var nextPtr uint64 = 4096
	var freed []uint64
	e := SM120Engine{
		maxBatchSlots: 4,
		slotCapFull:   64,
		slotSeqLens:   make([]int, 4),
		slotMetaH:     make([]int32, glimmerMaxBatch*4),
		dSlotMeta:     1024,
		gpuUsedB:      int64(glimmerMaxBatch * 4 * 4),
		d: nvfp4Driver{
			alloc: func(dst *uint64, n uintptr) int32 {
				*dst = nextPtr
				nextPtr += uint64(n)
				return 0
			},
			free: func(p uint64) int32 {
				freed = append(freed, p)
				return 0
			},
		},
	}
	// Fits in initial allocation (glimmerMaxBatch*4 = 32 int32s).
	if err := e.ensureSlotMetaCap(8); err != nil {
		t.Fatalf("B=8: %v", err)
	}
	if e.dSlotMeta != 1024 || len(freed) != 0 {
		t.Fatalf("unexpected realloc for B=8: ptr=%d freed=%v", e.dSlotMeta, freed)
	}
	// Growing past glimmerMaxBatch frees old ptr and allocates 4*16 int32s.
	if err := e.ensureSlotMetaCap(12); err != nil {
		t.Fatalf("B=12: %v", err)
	}
	if e.dSlotMeta != 4096 || len(freed) != 1 || freed[0] != 1024 {
		t.Fatalf("expected free(1024) and new ptr 4096, got ptr=%d freed=%v", e.dSlotMeta, freed)
	}
	if len(e.slotMetaH) != 4*glimmerMaxStagedVerify {
		t.Fatalf("slotMetaH len=%d, want %d", len(e.slotMetaH), 4*glimmerMaxStagedVerify)
	}
	if e.gpuUsedB != int64(4*glimmerMaxStagedVerify*4) {
		t.Fatalf("gpuUsedB=%d, want %d", e.gpuUsedB, 4*glimmerMaxStagedVerify*4)
	}

	e.SetSlotSeqLen(1, 20)
	e.SetSlotSeqLen(2, 999)
	e.SetSlotSeqLen(-1, 5)
	e.SetSlotSeqLen(4, 5)
	e.SetSlotSeqLen(0, -1)
	if e.slotSeqLens[1] != 20 || e.slotSeqLens[2] != 64 || e.slotSeqLens[0] != 0 {
		t.Fatalf("unexpected slotSeqLens: %v", e.slotSeqLens)
	}
}
