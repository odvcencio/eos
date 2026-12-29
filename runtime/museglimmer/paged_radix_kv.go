package museglimmer

import (
	"fmt"
	"sync"
)

// PagedKVBlockSize is the fixed physical KV block granularity (tokens per block)
// shared by the Metal 4 and CUDA sm_120 paged full-attention kernels.
const PagedKVBlockSize = 16

// PagedKVStats reports live physical block pool and radix prefix cache metrics.
type PagedKVStats struct {
	TotalBlocks       int
	UsedBlocks        int
	CachedRadixBlocks int
	ZeroCopyHits      uint64
	CoWCopies         uint64
	LRUEvictions      uint64
}

type radixBlockKey [PagedKVBlockSize]int

type radixNode struct {
	key      radixBlockKey
	block    int32
	parent   *radixNode
	children map[radixBlockKey]*radixNode

	// Intrusive doubly-linked list for O(1) LRU eviction of zero-refcount leaves.
	inLRU bool
	prev  *radixNode
	next  *radixNode
}

// RadixKVManager manages a unified pool of physical 16-token KV blocks with
// per-block reference counts, copy-on-write (CoW) splitting, a radix prefix
// tree keyed by exact 16-token blocks, and LRU eviction of zero-refcount leaves.
type RadixKVManager struct {
	mu               sync.Mutex
	maxSlots         int
	numBlocks        int
	maxBlocksPerSlot int

	refcount   []int32
	inRadix    []bool
	radixNodes []*radixNode
	freeList   []int32

	slotTables [][]int32
	slotLen    []int

	root    *radixNode
	lruHead *radixNode // least recently used (evict first)
	lruTail *radixNode // most recently used

	stats PagedKVStats
}

// NewRadixKVManager constructs a manager over numBlocks physical blocks
// [0..numBlocks) shared across maxSlots logical sequence slots, each mapped by
// up to maxBlocksPerSlot logical blocks.
func NewRadixKVManager(maxSlots, numBlocks, maxBlocksPerSlot int) *RadixKVManager {
	if maxSlots < 1 {
		maxSlots = 1
	}
	if maxBlocksPerSlot < 1 {
		maxBlocksPerSlot = 1
	}
	if numBlocks < 0 {
		numBlocks = 0
	}
	free := make([]int32, numBlocks)
	// Push in reverse order so low block IDs are popped first (preserving natural
	// physical contiguity for fresh sequential allocations).
	for i := 0; i < numBlocks; i++ {
		free[i] = int32(numBlocks - 1 - i)
	}
	tables := make([][]int32, maxSlots)
	for s := 0; s < maxSlots; s++ {
		tables[s] = make([]int32, 0, maxBlocksPerSlot)
	}
	return &RadixKVManager{
		maxSlots:         maxSlots,
		numBlocks:        numBlocks,
		maxBlocksPerSlot: maxBlocksPerSlot,
		refcount:         make([]int32, numBlocks),
		inRadix:          make([]bool, numBlocks),
		radixNodes:       make([]*radixNode, numBlocks),
		freeList:         free,
		slotTables:       tables,
		slotLen:          make([]int, maxSlots),
		root:             &radixNode{block: -1},
		stats: PagedKVStats{
			TotalBlocks: numBlocks,
		},
	}
}

// MaxSlots returns the number of logical slots managed.
func (m *RadixKVManager) MaxSlots() int { return m.maxSlots }

// NumBlocks returns the total number of physical 16-token blocks in the pool.
func (m *RadixKVManager) NumBlocks() int { return m.numBlocks }

// MaxBlocksPerSlot returns the maximum logical block table width per slot.
func (m *RadixKVManager) MaxBlocksPerSlot() int { return m.maxBlocksPerSlot }

func makeRadixBlockKey(tokens []int) radixBlockKey {
	var k radixBlockKey
	copy(k[:], tokens[:PagedKVBlockSize])
	return k
}

func (m *RadixKVManager) lruRemoveLocked(n *radixNode) {
	if n == nil || !n.inLRU {
		return
	}
	if n.prev != nil {
		n.prev.next = n.next
	} else {
		m.lruHead = n.next
	}
	if n.next != nil {
		n.next.prev = n.prev
	} else {
		m.lruTail = n.prev
	}
	n.prev = nil
	n.next = nil
	n.inLRU = false
}

func (m *RadixKVManager) lruPushTailLocked(n *radixNode) {
	if n == nil || n == m.root || n.inLRU {
		return
	}
	if m.refcount[n.block] != 0 || len(n.children) != 0 {
		return
	}
	n.prev = m.lruTail
	n.next = nil
	if m.lruTail != nil {
		m.lruTail.next = n
	} else {
		m.lruHead = n
	}
	m.lruTail = n
	n.inLRU = true
}

func (m *RadixKVManager) lruPushHeadLocked(n *radixNode) {
	if n == nil || n == m.root || n.inLRU {
		return
	}
	if m.refcount[n.block] != 0 || len(n.children) != 0 {
		return
	}
	n.prev = nil
	n.next = m.lruHead
	if m.lruHead != nil {
		m.lruHead.prev = n
	} else {
		m.lruTail = n
	}
	m.lruHead = n
	n.inLRU = true
}

func (m *RadixKVManager) decRefLocked(blk int32) {
	if blk < 0 || int(blk) >= m.numBlocks {
		return
	}
	if m.refcount[blk] <= 0 {
		return
	}
	m.refcount[blk]--
	if m.refcount[blk] == 0 {
		m.stats.UsedBlocks--
		if m.inRadix[blk] {
			m.stats.CachedRadixBlocks++
			node := m.radixNodes[blk]
			if node != nil && len(node.children) == 0 {
				m.lruPushTailLocked(node)
			}
		} else {
			m.freeList = append(m.freeList, blk)
		}
	}
}

func (m *RadixKVManager) incRefLocked(blk int32) {
	if m.refcount[blk] == 0 {
		m.stats.UsedBlocks++
		if m.inRadix[blk] {
			m.stats.CachedRadixBlocks--
			m.lruRemoveLocked(m.radixNodes[blk])
		}
	}
	m.refcount[blk]++
}

func (m *RadixKVManager) evictOneLRULocked() (int32, bool) {
	n := m.lruHead
	if n == nil {
		return -1, false
	}
	m.lruRemoveLocked(n)
	blk := n.block
	if n.parent != nil && n.parent.children != nil {
		delete(n.parent.children, n.key)
		if n.parent != m.root && m.refcount[n.parent.block] == 0 && len(n.parent.children) == 0 {
			m.lruPushHeadLocked(n.parent)
		}
	}
	n.parent = nil
	m.inRadix[blk] = false
	m.radixNodes[blk] = nil
	m.stats.CachedRadixBlocks--
	m.stats.LRUEvictions++
	return blk, true
}

func (m *RadixKVManager) allocBlockLocked() (int32, error) {
	if len(m.freeList) > 0 {
		last := len(m.freeList) - 1
		blk := m.freeList[last]
		m.freeList = m.freeList[:last]
		m.refcount[blk] = 1
		m.stats.UsedBlocks++
		return blk, nil
	}
	blk, ok := m.evictOneLRULocked()
	if !ok {
		return -1, fmt.Errorf("paged radix kv: out of physical blocks (total=%d used=%d cached=%d)",
			m.numBlocks, m.stats.UsedBlocks, m.stats.CachedRadixBlocks)
	}
	m.refcount[blk] = 1
	m.stats.UsedBlocks++
	return blk, nil
}

func (m *RadixKVManager) releaseSlotLocked(slot int) {
	tbl := m.slotTables[slot]
	for _, blk := range tbl {
		m.decRefLocked(blk)
	}
	m.slotTables[slot] = tbl[:0]
	m.slotLen[slot] = 0
}

// MatchAndPin walks the radix prefix tree across full 16-token blocks of
// promptIDs (never matching the final token so at least 1 token is always
// evaluated for logits), pins the matched blocks into slotTables[slot], and
// returns the matched token count and a copy of the pinned block IDs.
func (m *RadixKVManager) MatchAndPin(slot int, promptIDs []int) (matchedTokens int, blocks []int32) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if slot < 0 || slot >= m.maxSlots {
		return 0, nil
	}
	m.releaseSlotLocked(slot)
	if len(promptIDs) <= 1 {
		return 0, nil
	}
	maxFullBlocks := (len(promptIDs) - 1) / PagedKVBlockSize
	if maxFullBlocks > m.maxBlocksPerSlot {
		maxFullBlocks = m.maxBlocksPerSlot
	}
	cur := m.root
	for bi := 0; bi < maxFullBlocks; bi++ {
		if cur.children == nil {
			break
		}
		key := makeRadixBlockKey(promptIDs[bi*PagedKVBlockSize:])
		child, ok := cur.children[key]
		if !ok {
			break
		}
		m.incRefLocked(child.block)
		m.slotTables[slot] = append(m.slotTables[slot], child.block)
		cur = child
	}
	tbl := m.slotTables[slot]
	if len(tbl) == 0 {
		return 0, nil
	}
	matchedTokens = len(tbl) * PagedKVBlockSize
	m.slotLen[slot] = matchedTokens
	m.stats.ZeroCopyHits += uint64(len(tbl))
	blocks = make([]int32, len(tbl))
	copy(blocks, tbl)
	return matchedTokens, blocks
}

// EnsureBlocksForWrite ensures slotTables[slot] maps ceil(targetLen/16) physical
// blocks. Any existing block being written (covering positions
// existingLen..targetLen-1, or any shared/cached partial tail block) that has
// refcount > 1 or belongs to the radix tree is copy-on-write split into a fresh
// block (evicting LRU zero-refcount radix leaves if the free list is empty).
// Each returned pair is [srcBlock, dstBlock] for the GPU to copy before writing.
func (m *RadixKVManager) EnsureBlocksForWrite(slot, targetLen int) (cowCopies [][2]int32, err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if slot < 0 || slot >= m.maxSlots {
		return nil, fmt.Errorf("paged radix kv: slot %d out of range [0,%d)", slot, m.maxSlots)
	}
	if targetLen <= 0 {
		return nil, nil
	}
	needBlocks := (targetLen + PagedKVBlockSize - 1) / PagedKVBlockSize
	if needBlocks > m.maxBlocksPerSlot {
		return nil, fmt.Errorf("paged radix kv: targetLen %d needs %d blocks > maxBlocksPerSlot %d",
			targetLen, needBlocks, m.maxBlocksPerSlot)
	}

	tbl := m.slotTables[slot]
	existingLen := m.slotLen[slot]
	// Any existing block overlapping the newly written range [existingLen..targetLen-1]
	// must be private (refcount == 1 and not pinned inside the radix tree).
	if len(tbl) > 0 && existingLen < targetLen {
		firstWriteBlk := existingLen / PagedKVBlockSize
		lastWriteBlk := (targetLen - 1) / PagedKVBlockSize
		if lastWriteBlk >= len(tbl) {
			lastWriteBlk = len(tbl) - 1
		}
		for bi := firstWriteBlk; bi <= lastWriteBlk; bi++ {
			oldBlk := tbl[bi]
			if m.refcount[oldBlk] > 1 || m.inRadix[oldBlk] {
				newBlk, aerr := m.allocBlockLocked()
				if aerr != nil {
					return cowCopies, aerr
				}
				m.decRefLocked(oldBlk)
				tbl[bi] = newBlk
				cowCopies = append(cowCopies, [2]int32{oldBlk, newBlk})
				m.stats.CoWCopies++
			}
		}
	}

	for len(tbl) < needBlocks {
		blk, aerr := m.allocBlockLocked()
		if aerr != nil {
			m.slotTables[slot] = tbl
			return cowCopies, aerr
		}
		tbl = append(tbl, blk)
	}
	m.slotTables[slot] = tbl
	if targetLen > m.slotLen[slot] {
		m.slotLen[slot] = targetLen
	}
	return cowCopies, nil
}

// AllocateForkTailBlock appends a single private physical block to dstSlot for a
// non-multiple-of-16 prefix fork and returns (srcTailBlock, dstTailBlock, true).
// Callers copy srcTailBlock -> dstTailBlock on GPU so aligned prefix blocks stay
// zero-copy shared while the partial tail block is immediately private.
func (m *RadixKVManager) AllocateForkTailBlock(dstSlot, srcSlot, prefixLen int) (srcBlock, dstBlock int32, hasTail bool, err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if dstSlot < 0 || dstSlot >= m.maxSlots || srcSlot < 0 || srcSlot >= m.maxSlots {
		return -1, -1, false, fmt.Errorf("paged radix kv: fork slot out of range dst=%d src=%d", dstSlot, srcSlot)
	}
	if prefixLen%PagedKVBlockSize == 0 {
		return -1, -1, false, nil
	}
	tailIdx := prefixLen / PagedKVBlockSize
	if tailIdx >= len(m.slotTables[srcSlot]) {
		return -1, -1, false, fmt.Errorf("paged radix kv: srcSlot %d missing tail block %d", srcSlot, tailIdx)
	}
	if tailIdx >= m.maxBlocksPerSlot {
		return -1, -1, false, fmt.Errorf("paged radix kv: fork tail block %d exceeds max %d", tailIdx, m.maxBlocksPerSlot)
	}
	newBlk, aerr := m.allocBlockLocked()
	if aerr != nil {
		return -1, -1, false, aerr
	}
	srcBlock = m.slotTables[srcSlot][tailIdx]
	if len(m.slotTables[dstSlot]) == tailIdx {
		m.slotTables[dstSlot] = append(m.slotTables[dstSlot], newBlk)
	} else {
		old := m.slotTables[dstSlot][tailIdx]
		m.decRefLocked(old)
		m.slotTables[dstSlot][tailIdx] = newBlk
	}
	if prefixLen > m.slotLen[dstSlot] {
		m.slotLen[dstSlot] = prefixLen
	}
	m.stats.CoWCopies++
	return srcBlock, newBlk, true, nil
}

// CommitRadixBlocks inserts newly completed aligned 16-token blocks from
// slotTables[slot] into the radix prefix tree. If an identical block path
// already exists, slotTables[slot] deduplicates onto the existing tree block
// and returns the redundant block to the free list.
func (m *RadixKVManager) CommitRadixBlocks(slot int, tokens []int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if slot < 0 || slot >= m.maxSlots {
		return
	}
	tbl := m.slotTables[slot]
	nFull := len(tokens) / PagedKVBlockSize
	if nFull > len(tbl) {
		nFull = len(tbl)
	}
	cur := m.root
	for bi := 0; bi < nFull; bi++ {
		key := makeRadixBlockKey(tokens[bi*PagedKVBlockSize:])
		if cur.children != nil {
			if existing, ok := cur.children[key]; ok {
				curBlk := tbl[bi]
				if existing.block != curBlk {
					m.incRefLocked(existing.block)
					tbl[bi] = existing.block
					m.decRefLocked(curBlk)
				}
				cur = existing
				continue
			}
		}
		blk := tbl[bi]
		if m.inRadix[blk] {
			// Block is already anchored at a different radix path; stop instead of
			// corrupting the tree.
			break
		}
		if cur != m.root && cur.inLRU {
			m.lruRemoveLocked(cur)
		}
		if cur.children == nil {
			cur.children = make(map[radixBlockKey]*radixNode)
		}
		node := &radixNode{
			key:    key,
			block:  blk,
			parent: cur,
		}
		cur.children[key] = node
		m.inRadix[blk] = true
		m.radixNodes[blk] = node
		cur = node
	}
	m.slotTables[slot] = tbl
	if len(tokens) > m.slotLen[slot] {
		m.slotLen[slot] = len(tokens)
	}
}

// ReleaseSlot unpins all blocks held by slot. Radix-indexed blocks stay cached
// at refcount 0 and become eligible for LRU eviction when they are tree leaves;
// non-radix blocks return to the free list immediately.
func (m *RadixKVManager) ReleaseSlot(slot int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if slot < 0 || slot >= m.maxSlots {
		return
	}
	m.releaseSlotLocked(slot)
}

// SharePrefixZeroCopy pins srcSlot's aligned full 16-token blocks
// 0..(prefixLen/16)-1 directly into dstSlot's block table with zero byte copies.
func (m *RadixKVManager) SharePrefixZeroCopy(dstSlot, srcSlot, prefixLen int) (alignedLen int, err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if dstSlot < 0 || dstSlot >= m.maxSlots || srcSlot < 0 || srcSlot >= m.maxSlots {
		return 0, fmt.Errorf("paged radix kv: share slot out of range dst=%d src=%d", dstSlot, srcSlot)
	}
	if dstSlot == srcSlot {
		return 0, fmt.Errorf("paged radix kv: cannot share slot %d with itself", dstSlot)
	}
	if prefixLen < 0 {
		return 0, fmt.Errorf("paged radix kv: negative prefixLen %d", prefixLen)
	}
	nFull := prefixLen / PagedKVBlockSize
	if nFull > len(m.slotTables[srcSlot]) {
		return 0, fmt.Errorf("paged radix kv: srcSlot %d has %d blocks, need %d for prefixLen %d",
			srcSlot, len(m.slotTables[srcSlot]), nFull, prefixLen)
	}
	m.releaseSlotLocked(dstSlot)
	for bi := 0; bi < nFull; bi++ {
		blk := m.slotTables[srcSlot][bi]
		m.incRefLocked(blk)
		m.slotTables[dstSlot] = append(m.slotTables[dstSlot], blk)
	}
	alignedLen = nFull * PagedKVBlockSize
	m.slotLen[dstSlot] = alignedLen
	if nFull > 0 {
		m.stats.ZeroCopyHits += uint64(nFull)
	}
	return alignedLen, nil
}

// SharePrefixWithTailForTest shares aligned blocks AND also shares the partial
// tail block (incrementing its refcount > 1) so tests can exercise CoW splits
// triggered by EnsureBlocksForWrite on a shared partial block.
func (m *RadixKVManager) shareAllBlocksForWriteCoW(dstSlot, srcSlot, prefixLen int) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if dstSlot < 0 || dstSlot >= m.maxSlots || srcSlot < 0 || srcSlot >= m.maxSlots || dstSlot == srcSlot {
		return fmt.Errorf("paged radix kv: invalid share args")
	}
	need := (prefixLen + PagedKVBlockSize - 1) / PagedKVBlockSize
	if need > len(m.slotTables[srcSlot]) {
		return fmt.Errorf("paged radix kv: srcSlot %d has %d blocks < %d", srcSlot, len(m.slotTables[srcSlot]), need)
	}
	m.releaseSlotLocked(dstSlot)
	for bi := 0; bi < need; bi++ {
		blk := m.slotTables[srcSlot][bi]
		m.incRefLocked(blk)
		m.slotTables[dstSlot] = append(m.slotTables[dstSlot], blk)
	}
	m.slotLen[dstSlot] = prefixLen
	return nil
}

// SetSlotLen updates the tracked sequence length for slot (without allocating blocks).
func (m *RadixKVManager) SetSlotLen(slot, seqLen int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if slot < 0 || slot >= m.maxSlots {
		return
	}
	if seqLen < 0 {
		seqLen = 0
	}
	maxCap := len(m.slotTables[slot]) * PagedKVBlockSize
	if seqLen > maxCap {
		seqLen = maxCap
	}
	m.slotLen[slot] = seqLen
}

// SlotBlock returns the physical block ID mapped to (slot, logicalBlock), or (-1, false).
func (m *RadixKVManager) SlotBlock(slot, logicalBlock int) (int32, bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if slot < 0 || slot >= m.maxSlots || logicalBlock < 0 || logicalBlock >= len(m.slotTables[slot]) {
		return -1, false
	}
	return m.slotTables[slot][logicalBlock], true
}

// IsSlotRangeContiguous reports whether logical blocks covering [0..endPos)
// are mapped to strictly consecutive physical blocks baseBlock, baseBlock+1, ...
// When true, the caller can safely run contiguous FA2 prefill starting at
// physical row baseBlock * PagedKVBlockSize.
func (m *RadixKVManager) IsSlotRangeContiguous(slot, endPos int) (baseBlock int32, ok bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if slot < 0 || slot >= m.maxSlots || endPos <= 0 {
		return 0, false
	}
	need := (endPos + PagedKVBlockSize - 1) / PagedKVBlockSize
	tbl := m.slotTables[slot]
	if need > len(tbl) {
		return 0, false
	}
	base := tbl[0]
	for i := 1; i < need; i++ {
		if tbl[i] != base+int32(i) {
			return 0, false
		}
	}
	return base, true
}

// BlockTableFlat returns a row-major [maxSlots * maxBlocksPerSlot] snapshot of
// all slot block tables. Unmapped entries are filled with -1.
func (m *RadixKVManager) BlockTableFlat() []int32 {
	m.mu.Lock()
	defer m.mu.Unlock()
	flat := make([]int32, m.maxSlots*m.maxBlocksPerSlot)
	for i := range flat {
		flat[i] = -1
	}
	for s := 0; s < m.maxSlots; s++ {
		off := s * m.maxBlocksPerSlot
		copy(flat[off:], m.slotTables[s])
	}
	return flat
}

// Stats returns a snapshot of the pool and radix cache counters.
func (m *RadixKVManager) Stats() PagedKVStats {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.stats
}

// invalidatePages forgets pinned and cached pages before a linear writer
// takes over the KV storage. Keep the allocation and cumulative counters.
func (m *RadixKVManager) invalidatePages() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	if len(m.freeList) == m.numBlocks {
		return false
	}
	clear(m.refcount)
	clear(m.inRadix)
	clear(m.radixNodes)
	clear(m.slotLen)
	for i := range m.slotTables {
		m.slotTables[i] = m.slotTables[i][:0]
	}
	m.freeList = m.freeList[:m.numBlocks]
	for i := range m.freeList {
		m.freeList[i] = int32(m.numBlocks - 1 - i)
	}
	m.root = &radixNode{block: -1}
	m.lruHead, m.lruTail = nil, nil
	m.stats.UsedBlocks, m.stats.CachedRadixBlocks = 0, 0
	return true
}
