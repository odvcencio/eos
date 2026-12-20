package museglimmer

import "sync"

type slotPrefixEntry struct { tokens []int; used uint64 }

// SlotPrefixTable tracks recent prompt+KV token prefixes per KV slot for LRU+LCP affinity reuse.
type SlotPrefixTable struct { mu sync.Mutex; entries []slotPrefixEntry; slide, full int; clock uint64 }
type slotPrefixTable = SlotPrefixTable

func NewSlotPrefixTable(maxSlots, slotCapSlide, slotCapFull int) *SlotPrefixTable { if maxSlots<0 { maxSlots=0 }; return &SlotPrefixTable{entries:make([]slotPrefixEntry,maxSlots),slide:slotCapSlide,full:slotCapFull} }
func newSlotPrefixTable(maxSlots, slotCapSlide, slotCapFull int) *slotPrefixTable { return NewSlotPrefixTable(maxSlots, slotCapSlide, slotCapFull) }
func (t *SlotPrefixTable) Record(slot int,tokens []int) { t.mu.Lock(); defer t.mu.Unlock(); if slot<0||slot>=len(t.entries){return}; t.clock++; cp:=append([]int(nil),tokens...); cap:=t.full; if t.slide>0&&(cap<=0||t.slide<cap){cap=t.slide}; if cap>0&&len(cp)>cap {cp=cp[:cap]}; t.entries[slot]=slotPrefixEntry{cp,t.clock} }
func (t *SlotPrefixTable) Clear(slot int) { t.mu.Lock(); defer t.mu.Unlock(); if slot>=0&&slot<len(t.entries){t.entries[slot]=slotPrefixEntry{}} }
func (t *SlotPrefixTable) ClearAll() { t.mu.Lock(); defer t.mu.Unlock(); for i:=range t.entries { t.entries[i]=slotPrefixEntry{} } }
func (t *SlotPrefixTable) LongestPrefix(slot int,prompt []int) int { t.mu.Lock(); defer t.mu.Unlock(); if slot<0||slot>=len(t.entries){return 0}; e:=t.entries[slot]; n:=len(e.tokens); if len(prompt)<n{n=len(prompt)}; i:=0; for i<n&&e.tokens[i]==prompt[i]{i++}; t.clock++; if len(e.tokens)>0 {t.entries[slot].used=t.clock}; return i }
func (t *SlotPrefixTable) AcquireBestSlot(freeSlots []int,prompt []int)(int,int) { t.mu.Lock(); defer t.mu.Unlock(); best:=-1; reuse:=0; oldest:=uint64(^uint64(0)); for _,s:=range freeSlots {if s<0||s>=len(t.entries){continue}; e:=t.entries[s]; n:=len(e.tokens); if len(prompt)<n{n=len(prompt)}; i:=0; for i<n&&prompt[i]==e.tokens[i]{i++}; if i>=len(prompt){i=len(prompt)-1}; if t.slide>0&&i>=t.slide{i=0}; if i>reuse||(i==reuse&&(best<0||e.used<oldest)){best=s;reuse=i;oldest=e.used} }; if best>=0 {t.clock++;t.entries[best].used=t.clock}; return best,reuse }
