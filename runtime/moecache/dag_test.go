package moecache

import (
	"slices"
	"testing"
)

func TestScheduleSplitJoin(t *testing.T) {
	for _, slots := range []int{1, 4} {
		p := Plan{Hits: []Assignment{{}}, Misses: make([]Assignment, 5)}
		schedule(Config{TransientSlots: slots, GateUpBytes: 10, DownBytes: 20, Hook: true}, &p)
		// Replay each lane at its earliest legal start. Choose a slow hook
		// and slow compute to expose missing waits and unnecessary barriers.
		dur := [...]int{HitGateUp: 1, HitDown: 1, Hook: 40, CopyGateUp: 1, CopyDown: 3, MissGateUp: 6, MissDown: 5, Reduce: 1}
		var lane [3]int
		finish := make([]int, len(p.Ops))
		var downs []int
		for i, op := range p.Ops {
			start := lane[op.Lane]
			for _, dep := range op.Wait {
				if dep < 0 || dep >= i {
					t.Fatalf("op %d waits on %d", i, dep)
				}
				start = max(start, finish[dep])
			}
			finish[i] = start + dur[op.Kind]
			lane[op.Lane] = finish[i]
			switch op.Kind {
			case Hook:
				if start != 2 {
					t.Fatal("hook must follow the hit pass")
				}
			case CopyGateUp:
				if g := op.Group - min(slots, 2); g >= 0 {
					if !slices.Contains(op.Wait, downs[g]) || start < finish[downs[g]] {
						t.Fatalf("slots=%d group=%d overwrites a live tile", slots, op.Group)
					}
				} else if op.Group == 1 && start >= finish[downs[0]] {
					t.Fatal("second tile did not overlap first miss compute")
				}
			case MissGateUp:
				if op.Group == 0 && (start != 2 || start >= lane[Copy]) {
					t.Fatal("first gate/up should overlap the down copy")
				}
				if !slices.Contains(op.Wait, i-2) || p.Ops[i-2].Kind != CopyGateUp {
					t.Fatal("gate/up missing its bank dependency")
				}
			case MissDown:
				if !slices.Contains(op.Wait, i-1) || !slices.Contains(op.Wait, i-2) || p.Ops[i-2].Kind != CopyDown {
					t.Fatal("down must join both inputs")
				}
				downs = append(downs, i)
			case Reduce:
				if start < lane[Auxiliary] || i != len(p.Ops)-1 {
					t.Fatal("early reduction")
				}
			}
		}
		if len(downs) != (len(p.Misses)-1)/max(1, slots/2)+1 || p.Ops[len(p.Ops)-1].Kind != Reduce {
			t.Fatal("incomplete miss schedule")
		}
	}
}

func TestSchedulePendingRanges(t *testing.T) {
	for _, unified := range []bool{false, true} {
		p := Plan{Misses: []Assignment{{Pending: true}, {}, {Pending: true}, {}, {}, {Pending: true}, {Pending: true}}}
		schedule(Config{TransientSlots: 10, GateUpBytes: 10, DownBytes: 20, Unified: unified}, &p)
		var copied, computed [2][7]int
		for _, op := range p.Ops {
			if op.Kind == Reduce {
				continue
			}
			if op.Start < 0 || op.Count < 1 || op.Start+op.Count > len(p.Misses) {
				t.Fatalf("invalid range %+v", op)
			}
			if op.Lane == Copy && (unified || op.Bytes != uint64(op.Count)*[2]uint64{10, 20}[op.Bank]) {
				t.Fatalf("invalid copy %+v", op)
			}
			for i := op.Start; i < op.Start+op.Count; i++ {
				if op.Lane == Copy {
					copied[op.Bank][i]++
				} else {
					computed[op.Bank][i]++
				}
			}
		}
		for bank := range copied {
			for i, miss := range p.Misses {
				want := 1
				if unified || miss.Pending {
					want = 0
				}
				if copied[bank][i] != want || computed[bank][i] != 1 {
					t.Fatalf("unified=%t bank=%d row=%d copied=%d computed=%d", unified, bank, i, copied[bank][i], computed[bank][i])
				}
			}
		}
	}
}
