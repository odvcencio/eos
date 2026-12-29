package museglimmer

import "testing"

func makeSeqTokens(start, n int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = start + i
	}
	return out
}

func TestRadixKVManager_16SlotZeroCopySharing(t *testing.T) {
	const (
		maxSlots         = 16
		prefixLen        = 64 // 4 full 16-token blocks
		maxBlocksPerSlot = 8
		numBlocks        = 32
	)
	m := NewRadixKVManager(maxSlots, numBlocks, maxBlocksPerSlot)
	if _, err := m.EnsureBlocksForWrite(0, prefixLen); err != nil {
		t.Fatalf("EnsureBlocksForWrite(0): %v", err)
	}
	for s := 1; s < maxSlots; s++ {
		aligned, err := m.SharePrefixZeroCopy(s, 0, prefixLen)
		if err != nil {
			t.Fatalf("SharePrefixZeroCopy(%d, 0, %d): %v", s, prefixLen, err)
		}
		if aligned != prefixLen {
			t.Fatalf("slot %d alignedLen=%d want %d", s, aligned, prefixLen)
		}
	}
	st := m.Stats()
	wantBlocks := prefixLen / PagedKVBlockSize
	if st.UsedBlocks != wantBlocks {
		t.Fatalf("UsedBlocks=%d want %d (1x physical sharing across 16 slots)", st.UsedBlocks, wantBlocks)
	}
	if st.CoWCopies != 0 {
		t.Fatalf("CoWCopies=%d want 0", st.CoWCopies)
	}
	if st.ZeroCopyHits != uint64((maxSlots-1)*wantBlocks) {
		t.Fatalf("ZeroCopyHits=%d want %d", st.ZeroCopyHits, (maxSlots-1)*wantBlocks)
	}
	flat := m.BlockTableFlat()
	if len(flat) != maxSlots*maxBlocksPerSlot {
		t.Fatalf("BlockTableFlat len=%d want %d", len(flat), maxSlots*maxBlocksPerSlot)
	}
	for s := 1; s < maxSlots; s++ {
		for b := 0; b < wantBlocks; b++ {
			if flat[s*maxBlocksPerSlot+b] != flat[b] {
				t.Fatalf("slot %d block %d = %d != slot 0 block %d", s, b, flat[s*maxBlocksPerSlot+b], flat[b])
			}
		}
	}
}

func TestRadixKVManager_CoWForkNonAligned23(t *testing.T) {
	m := NewRadixKVManager(4, 16, 8)
	prompt := makeSeqTokens(100, 23)
	if _, err := m.EnsureBlocksForWrite(0, len(prompt)); err != nil {
		t.Fatalf("EnsureBlocksForWrite(0, 23): %v", err)
	}
	m.CommitRadixBlocks(0, prompt)

	// Path A: SharePrefixZeroCopy + private fork tail block at prefixLen = 23.
	aligned, err := m.SharePrefixZeroCopy(1, 0, 23)
	if err != nil {
		t.Fatalf("SharePrefixZeroCopy: %v", err)
	}
	if aligned != 16 {
		t.Fatalf("aligned=%d want 16", aligned)
	}
	srcTail, dstTail, hasTail, err := m.AllocateForkTailBlock(1, 0, 23)
	if err != nil || !hasTail {
		t.Fatalf("AllocateForkTailBlock: hasTail=%v err=%v", hasTail, err)
	}
	b0s0, _ := m.SlotBlock(0, 0)
	b0s1, _ := m.SlotBlock(1, 0)
	if b0s0 != b0s1 {
		t.Fatalf("aligned block 0 should be zero-copy shared: slot0=%d slot1=%d", b0s0, b0s1)
	}
	b1s0, _ := m.SlotBlock(0, 1)
	b1s1, _ := m.SlotBlock(1, 1)
	if srcTail != b1s0 || dstTail != b1s1 || b1s0 == b1s1 {
		t.Fatalf("tail block split invalid: srcTail=%d dstTail=%d b1s0=%d b1s1=%d", srcTail, dstTail, b1s0, b1s1)
	}

	// Path B: EnsureBlocksForWrite CoW split when two slots share the partial tail block.
	if err := m.shareAllBlocksForWriteCoW(2, 0, 23); err != nil {
		t.Fatalf("shareAllBlocksForWriteCoW: %v", err)
	}
	cows, err := m.EnsureBlocksForWrite(2, 24)
	if err != nil {
		t.Fatalf("EnsureBlocksForWrite(2, 24): %v", err)
	}
	if len(cows) != 1 || cows[0][0] != b1s0 {
		t.Fatalf("expected 1 CoW copy of tail block %d, got %v", b1s0, cows)
	}
	b1s2, _ := m.SlotBlock(2, 1)
	if b1s2 != cows[0][1] || b1s2 == b1s0 {
		t.Fatalf("slot 2 tail block not updated after CoW: got %d want %d", b1s2, cows[0][1])
	}
	// Block 0 must remain shared across all 3 slots.
	b0s2, _ := m.SlotBlock(2, 0)
	if b0s2 != b0s0 {
		t.Fatalf("block 0 unnecessarily copied: slot0=%d slot2=%d", b0s0, b0s2)
	}
	// Extending slot 0 must not trigger CoW because slot 0 is now sole owner of b1s0.
	cows0, err := m.EnsureBlocksForWrite(0, 24)
	if err != nil || len(cows0) != 0 {
		t.Fatalf("slot 0 unexpected CoW after slot 2 forked: cows=%v err=%v", cows0, err)
	}
}

func TestRadixKVManager_LRUEvictionTightBudget(t *testing.T) {
	// Exactly 4 physical blocks. Cache two distinct 2-block prefixes, then
	// allocate 2 fresh blocks for a third prefix: oldest prefix must evict first.
	m := NewRadixKVManager(4, 4, 4)
	p1 := makeSeqTokens(1000, 32)
	p2 := makeSeqTokens(2000, 32)
	p3 := makeSeqTokens(3000, 33)

	if _, err := m.EnsureBlocksForWrite(0, len(p1)); err != nil {
		t.Fatalf("p1 alloc: %v", err)
	}
	m.CommitRadixBlocks(0, p1)
	m.ReleaseSlot(0)

	if _, err := m.EnsureBlocksForWrite(1, len(p2)); err != nil {
		t.Fatalf("p2 alloc: %v", err)
	}
	m.CommitRadixBlocks(1, p2)
	m.ReleaseSlot(1)

	st := m.Stats()
	if st.UsedBlocks != 0 || st.CachedRadixBlocks != 4 {
		t.Fatalf("expected 0 used / 4 cached, got %+v", st)
	}

	// Touch p1 so p2 becomes LRU.
	hit, _ := m.MatchAndPin(2, append(p1, 9999))
	if hit != 32 {
		t.Fatalf("p1 match=%d want 32", hit)
	}
	m.ReleaseSlot(2)

	// Allocate 2 blocks for p3 -> must evict p2 (2 blocks), keeping p1 cached!
	if _, err := m.EnsureBlocksForWrite(3, 32); err != nil {
		t.Fatalf("p3 alloc: %v", err)
	}
	m.CommitRadixBlocks(3, p3[:32])
	st = m.Stats()
	if st.LRUEvictions != 2 {
		t.Fatalf("LRUEvictions=%d want 2 (got %+v)", st.LRUEvictions, st)
	}
	if hit2, _ := m.MatchAndPin(0, append(p2, 9999)); hit2 != 0 {
		t.Fatalf("expected p2 evicted, got hit=%d", hit2)
	}
	if hit1, _ := m.MatchAndPin(0, append(p1, 9999)); hit1 != 32 {
		t.Fatalf("expected p1 retained as MRU, got hit=%d", hit1)
	}
}

func TestRadixKVManager_FullRadixHitAfterReleaseAndFinalTokenGuard(t *testing.T) {
	m := NewRadixKVManager(4, 16, 8)
	prompt := makeSeqTokens(42, 48) // exactly 3 full blocks
	if _, err := m.EnsureBlocksForWrite(0, len(prompt)); err != nil {
		t.Fatalf("alloc: %v", err)
	}
	m.CommitRadixBlocks(0, prompt)
	b0, _ := m.SlotBlock(0, 0)
	b1, _ := m.SlotBlock(0, 1)
	b2, _ := m.SlotBlock(0, 2)
	m.ReleaseSlot(0)

	// Exact 48-token prompt must never match all 48 tokens (leaves >=1 token for logits).
	matched, blks := m.MatchAndPin(1, prompt)
	if matched != 32 || len(blks) != 2 {
		t.Fatalf("exact-boundary MatchAndPin=%d (%v), want 32 (2 blocks)", matched, blks)
	}
	m.ReleaseSlot(1)

	// 49-token prompt hits all 3 full blocks!
	longer := append(append([]int(nil), prompt...), 777)
	matched, blks = m.MatchAndPin(2, longer)
	if matched != 48 || len(blks) != 3 {
		t.Fatalf("longer MatchAndPin=%d (%v), want 48 (3 blocks)", matched, blks)
	}
	if blks[0] != b0 || blks[1] != b1 || blks[2] != b2 {
		t.Fatalf("blocks mismatch: got %v want [%d %d %d]", blks, b0, b1, b2)
	}
	st := m.Stats()
	if st.UsedBlocks != 3 || st.CachedRadixBlocks != 0 {
		t.Fatalf("unexpected stats after pin: %+v", st)
	}

	// Verify deduplication when another slot writes the identical prompt.
	if _, err := m.EnsureBlocksForWrite(3, len(prompt)); err != nil {
		t.Fatalf("slot 3 alloc: %v", err)
	}
	m.CommitRadixBlocks(3, prompt)
	d0, _ := m.SlotBlock(3, 0)
	d1, _ := m.SlotBlock(3, 1)
	d2, _ := m.SlotBlock(3, 2)
	if d0 != b0 || d1 != b1 || d2 != b2 {
		t.Fatalf("CommitRadixBlocks did not deduplicate: got [%d %d %d] want [%d %d %d]", d0, d1, d2, b0, b1, b2)
	}
	if m.Stats().UsedBlocks != 3 {
		t.Fatalf("expected UsedBlocks=3 after dedup, got %+v", m.Stats())
	}
}

func TestRadixInvalidateBeforeLinearGeneration(t *testing.T) {
	m := NewRadixKVManager(2, 8, 4)
	prompt := make([]int, 2*PagedKVBlockSize+1)
	for i := range prompt {
		prompt[i] = i + 1
	}
	for _, pinned := range []bool{false, true} {
		if _, err := m.EnsureBlocksForWrite(0, len(prompt)); err != nil {
			t.Fatal(err)
		}
		m.CommitRadixBlocks(0, prompt)
		m.ReleaseSlot(0)
		if n, _ := m.MatchAndPin(1, prompt); n != len(prompt)-1 {
			t.Fatalf("setup matched %d tokens", n)
		}
		if !pinned {
			m.ReleaseSlot(1)
		}
		before := m.Stats()
		if !m.invalidatePages() || m.invalidatePages() {
			t.Fatal("expected one invalidation")
		}
		if n, _ := m.MatchAndPin(1, prompt); n != 0 {
			t.Fatal("reused a page overwritten by linear generation")
		}
		if st := m.Stats(); st.CachedRadixBlocks != 0 || st.UsedBlocks != 0 || st.ZeroCopyHits != before.ZeroCopyHits {
			t.Fatalf("unexpected counters %+v", st)
		}
	}
}
