//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"bytes"
	"fmt"
	"os"
	"testing"
	"time"
)

func TestSM120EOSKV1RoundTripParity(t *testing.T) {
	if _, err := os.Stat("/usr/lib/x86_64-linux-gnu/libcuda.so.1"); err != nil {
		if _, err2 := os.Stat("/usr/local/cuda/lib64/libcuda.so.1"); err2 != nil {
			t.Skip("CUDA driver library unavailable")
		}
	}
	dir := cudaMixedTestCheckpoint(t)
	// Prompt len 12 > SlidingWindow (4) so sliding ring wraps multiple times!
	prompt := []int{20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31}

	for _, bits := range []int{4, 16} {
		t.Run(fmt.Sprintf("KV%d", bits), func(t *testing.T) {
			e, err := OpenSM120EngineWithOptions(dir, SM120Options{
				VRAMCapGiB:    4,
				SlotPrefill:   true,
				FullKVBits:    bits,
				MaxFullSlots:  256,
				MaxBatchSlots: 2,
				PrefillBatch:  8,
			})
			if err != nil {
				t.Skipf("SM120Engine unavailable: %v", err)
			}
			defer func() { _ = e.Close() }()

			firstTok, err := e.PrefillSlot(0, prompt, nil)
			if err != nil {
				t.Fatalf("PrefillSlot(0): %v", err)
			}

			t0 := time.Now()
			snap, err := e.ExportSlotKV(0, firstTok)
			if err != nil {
				t.Fatalf("ExportSlotKV: %v", err)
			}
			exportMS := float64(time.Since(t0).Microseconds()) / 1000.0

			t1 := time.Now()
			var wire bytes.Buffer
			if err := EncodeSlotKV(&wire, snap); err != nil {
				t.Fatalf("EncodeSlotKV: %v", err)
			}
			encodeMS := float64(time.Since(t1).Microseconds()) / 1000.0

			t2 := time.Now()
			decSnap, err := DecodeSlotKV(bytes.NewReader(wire.Bytes()))
			if err != nil {
				t.Fatalf("DecodeSlotKV: %v", err)
			}
			decodeMS := float64(time.Since(t2).Microseconds()) / 1000.0

			t3 := time.Now()
			if err := e.ImportSlotKV(1, decSnap); err != nil {
				t.Fatalf("ImportSlotKV(1): %v", err)
			}
			importMS := float64(time.Since(t3).Microseconds()) / 1000.0

			if decSnap.FirstToken != firstTok || decSnap.SeqLen != len(prompt) {
				t.Fatalf("metadata mismatch: firstTok=%d/%d seqLen=%d/%d",
					decSnap.FirstToken, firstTok, decSnap.SeqLen, len(prompt))
			}

			tok0, tok1 := firstTok, decSnap.FirstToken
			var seq0, seq1 []int
			for step := 0; step < 8; step++ {
				next, err := e.StepBatchSlots([]int{0, 1}, []int{tok0, tok1})
				if err != nil {
					t.Fatalf("StepBatchSlots step %d: %v", step, err)
				}
				tok0, tok1 = next[0], next[1]
				seq0 = append(seq0, tok0)
				seq1 = append(seq1, tok1)
				if tok0 != tok1 {
					t.Fatalf("token mismatch at step %d: slot0=%d slot1=%d (seq0=%v seq1=%v)", step, tok0, tok1, seq0, seq1)
				}
			}
			t.Logf("CUDA EOSKV1 KV%d (seqLen=%d sw=%d) wire=%d bytes export=%.3fms encode=%.3fms decode=%.3fms import=%.3fms tokens=%v",
				bits, len(prompt), snap.SlidingWindow, wire.Len(), exportMS, encodeMS, decodeMS, importMS, seq0)
		})
	}
}
