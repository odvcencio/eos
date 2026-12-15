package eosruntime

import (
	"testing"
	"time"
)

func TestRecurrentMoEDFlashAdaptiveControllerThroughput(t *testing.T) {
	// High acceptance converges to maxDraft.
	ctrl := newRecurrentMoEDFlashController(16)
	for i := 0; i < 12; i++ {
		ctrl.ObserveTimed(ctrl.NextDraftCount(15), 15, 6*time.Millisecond)
	}
	if got := ctrl.NextDraftCount(15); got != 15 {
		t.Fatalf("high-acceptance NextDraftCount=%d, want 15", got)
	}

	// Low acceptance shrinks toward minDraft to avoid wasted verification time.
	low := newRecurrentMoEDFlashController(16)
	for i := 0; i < 12; i++ {
		k := low.NextDraftCount(15)
		low.ObserveTimed(k, 1, time.Duration(4+k)*time.Millisecond)
	}
	if got := low.NextDraftCount(15); got > 5 {
		t.Fatalf("low-acceptance NextDraftCount=%d, want <= 5", got)
	}

	// Slow large-block verify cost shifts optimal block downward vs fast large block.
	costly := newRecurrentMoEDFlashController(16)
	for i := 0; i < 10; i++ {
		costly.ObserveTimed(15, 6, 40*time.Millisecond)
		costly.ObserveTimed(3, 3, 4*time.Millisecond)
	}
	if got := costly.NextDraftCount(15); got > 6 {
		t.Fatalf("slow-verify NextDraftCount=%d, want <= 6", got)
	}
}
