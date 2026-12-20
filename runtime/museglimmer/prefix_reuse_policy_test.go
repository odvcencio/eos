package museglimmer

import "testing"

func TestLongPrefixReuse(t *testing.T) {
	tests := []struct {
		name          string
		prevKVLen     int
		ringCap       int
		slidingWindow int
		maxFullSlots  int
		lcp           int
		dflashCtxLen  int
		dflashWindow  int
		useDFlash     bool
		wantN         int
		wantOK        bool
	}{
		{
			name: "zero_lcp", prevKVLen: 1000, ringCap: 2048, slidingWindow: 2048,
			maxFullSlots: 16384, lcp: 0, wantN: 0, wantOK: false,
		},
		{
			name: "zero_prev_kv", prevKVLen: 0, ringCap: 2048, slidingWindow: 2048,
			maxFullSlots: 16384, lcp: 100, wantN: 0, wantOK: false,
		},
		{
			name: "below_2048_partial_rollback", prevKVLen: 1800, ringCap: 2048, slidingWindow: 2048,
			maxFullSlots: 16384, lcp: 1200, wantN: 1200, wantOK: true,
		},
		{
			name: "exact_2048_boundary", prevKVLen: 2048, ringCap: 2048, slidingWindow: 2048,
			maxFullSlots: 16384, lcp: 1024, wantN: 1024, wantOK: true,
		},
		{
			name: "exact_2048_append", prevKVLen: 2048, ringCap: 2048, slidingWindow: 2048,
			maxFullSlots: 16384, lcp: 2048, wantN: 2048, wantOK: true,
		},
		{
			name: "2500_exact_append_no_slack", prevKVLen: 2500, ringCap: 2048, slidingWindow: 2048,
			maxFullSlots: 16384, lcp: 2500, wantN: 2500, wantOK: true,
		},
		{
			name: "2500_rollback_1_no_slack_ok", prevKVLen: 2500, ringCap: 2048, slidingWindow: 2048,
			maxFullSlots: 16384, lcp: 2499, wantN: 2499, wantOK: true,
		},
		{
			name: "2500_rollback_2_no_slack_rejected", prevKVLen: 2500, ringCap: 2048, slidingWindow: 2048,
			maxFullSlots: 16384, lcp: 2498, wantN: 0, wantOK: false,
		},
		{
			name: "2500_slack_127_rollback_50_ok", prevKVLen: 2500, ringCap: 2048 + 127, slidingWindow: 2048,
			maxFullSlots: 16384, lcp: 2450, wantN: 2450, wantOK: true,
		},
		{
			name: "2500_slack_127_rollback_128_boundary_ok", prevKVLen: 2500, ringCap: 2048 + 127, slidingWindow: 2048,
			maxFullSlots: 16384, lcp: 2372, wantN: 2372, wantOK: true,
		},
		{
			name: "2500_slack_127_rollback_129_boundary_rejected", prevKVLen: 2500, ringCap: 2048 + 127, slidingWindow: 2048,
			maxFullSlots: 16384, lcp: 2371, wantN: 0, wantOK: false,
		},
		{
			name: "2500_slack_127_rollback_200_rejected", prevKVLen: 2500, ringCap: 2048 + 127, slidingWindow: 2048,
			maxFullSlots: 16384, lcp: 2300, wantN: 0, wantOK: false,
		},
		{
			name: "exceeds_max_full_slots", prevKVLen: 16385, ringCap: 2048 + 127, slidingWindow: 2048,
			maxFullSlots: 16384, lcp: 16385, wantN: 0, wantOK: false,
		},
		{
			name: "ring_cap_less_than_sliding_window", prevKVLen: 2500, ringCap: 1024, slidingWindow: 2048,
			maxFullSlots: 16384, lcp: 2500, wantN: 0, wantOK: false,
		},
		{
			name: "lcp_clamped_to_prev_kv", prevKVLen: 2500, ringCap: 2048, slidingWindow: 2048,
			maxFullSlots: 16384, lcp: 2600, wantN: 2500, wantOK: true,
		},
		{
			name: "no_sliding_window", prevKVLen: 5000, ringCap: 0, slidingWindow: 0,
			maxFullSlots: 16384, lcp: 1200, wantN: 1200, wantOK: true,
		},
		{
			name: "dflash_below_2048_rollback_ok", prevKVLen: 1800, ringCap: 2048, slidingWindow: 2048,
			maxFullSlots: 16384, lcp: 1200, dflashCtxLen: 1800, dflashWindow: 2048, useDFlash: true,
			wantN: 1200, wantOK: true,
		},
		{
			name: "dflash_at_2048_rollback_ok", prevKVLen: 2048, ringCap: 2048, slidingWindow: 2048,
			maxFullSlots: 16384, lcp: 1500, dflashCtxLen: 2048, dflashWindow: 2048, useDFlash: true,
			wantN: 1500, wantOK: true,
		},
		{
			name: "dflash_over_2048_exact_append_ok", prevKVLen: 2500, ringCap: 2048, slidingWindow: 2048,
			maxFullSlots: 16384, lcp: 2500, dflashCtxLen: 2500, dflashWindow: 2048, useDFlash: true,
			wantN: 2500, wantOK: true,
		},
		{
			name: "dflash_over_2048_rollback_1_rejected", prevKVLen: 2500, ringCap: 2048 + 127, slidingWindow: 2048,
			maxFullSlots: 16384, lcp: 2499, dflashCtxLen: 2500, dflashWindow: 2048, useDFlash: true,
			wantN: 0, wantOK: false,
		},
		{
			name: "dflash_over_2048_lagging_ctx_1_ok", prevKVLen: 2500, ringCap: 2048, slidingWindow: 2048,
			maxFullSlots: 16384, lcp: 2500, dflashCtxLen: 2499, dflashWindow: 2048, useDFlash: true,
			wantN: 2499, wantOK: true,
		},
		{
			name: "dflash_over_2048_lagging_ctx_desync_rejected", prevKVLen: 2500, ringCap: 2048, slidingWindow: 2048,
			maxFullSlots: 16384, lcp: 2500, dflashCtxLen: 2148, dflashWindow: 2048, useDFlash: true,
			wantN: 0, wantOK: false,
		},
		{
			name: "dflash_smaller_window_wrapped_rollback_rejected", prevKVLen: 1500, ringCap: 2048, slidingWindow: 2048,
			maxFullSlots: 16384, lcp: 1400, dflashCtxLen: 1500, dflashWindow: 1024, useDFlash: true,
			wantN: 0, wantOK: false,
		},
		{
			name: "dflash_empty_ctx_rejected", prevKVLen: 1500, ringCap: 2048, slidingWindow: 2048,
			maxFullSlots: 16384, lcp: 1500, dflashCtxLen: 0, dflashWindow: 2048, useDFlash: true,
			wantN: 0, wantOK: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			gotN, gotOK := ComputeLongPrefixReuse(
				tc.prevKVLen, tc.ringCap, tc.slidingWindow, tc.maxFullSlots,
				tc.lcp, tc.dflashCtxLen, tc.dflashWindow, tc.useDFlash,
			)
			if gotN != tc.wantN || gotOK != tc.wantOK {
				t.Fatalf("ComputeLongPrefixReuse(%d, %d, %d, %d, %d, %d, %d, %v) = (%d, %v), want (%d, %v)",
					tc.prevKVLen, tc.ringCap, tc.slidingWindow, tc.maxFullSlots,
					tc.lcp, tc.dflashCtxLen, tc.dflashWindow, tc.useDFlash,
					gotN, gotOK, tc.wantN, tc.wantOK,
				)
			}
		})
	}
}
