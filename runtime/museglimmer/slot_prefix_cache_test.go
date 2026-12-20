package museglimmer

import (
	"math"
	"sync"
	"testing"
)

func TestSlotPrefixCache(t *testing.T) {
	c := newSlotPrefixTable(3, 0, 20)
	c.Record(0, []int{1, 2, 3})
	c.Record(1, []int{1, 2, 4})
	if n := c.LongestPrefix(0, []int{1, 2, 3, 4}); n != 3 {
		t.Fatal(n)
	}
	if s, n := c.AcquireBestSlot([]int{0, 1}, []int{1, 2, 3, 8}); s != 0 || n != 3 {
		t.Fatalf("%d %d", s, n)
	}
	if _, n := c.AcquireBestSlot([]int{0}, []int{1, 2, 3}); n != 2 {
		t.Fatal(n)
	}
	c.Record(2, []int{9, 8})
	if n := c.LongestPrefix(2, []int{9, 7}); n != 1 {
		t.Fatal(n)
	}

	// Previously this asserted n==0 because any prefix >= slide was rejected.
	// With long-context reuse policy, kvLen==slidingWindow has not wrapped yet.
	slide := newSlotPrefixTable(1, 4, 20)
	slide.Record(0, []int{1, 2, 3, 4})
	if _, n := slide.AcquireBestSlot([]int{0}, []int{1, 2, 3, 4, 5}); n != 4 {
		t.Fatalf("unwrapped slide boundary: got %d, want 4", n)
	}

	// Past sliding window with slack=0 (ringCap=4, slidingWindow=4):
	// exact append and rollback of 1 are intact; rollback of 2 is rejected.
	slide.Record(0, []int{1, 2, 3, 4, 5, 6})
	if _, n := slide.AcquireBestSlot([]int{0}, []int{1, 2, 3, 4, 5, 6, 7}); n != 6 {
		t.Fatalf("wrapped exact append: got %d, want 6", n)
	}
	if _, n := slide.AcquireBestSlot([]int{0}, []int{1, 2, 3, 4, 5, 9, 9}); n != 5 {
		t.Fatalf("wrapped rollback 1: got %d, want 5", n)
	}
	if _, n := slide.AcquireBestSlot([]int{0}, []int{1, 2, 3, 4, 9, 9, 9}); n != 0 {
		t.Fatalf("wrapped rollback 2: got %d, want 0", n)
	}

	// With ring slack (ringCap=6, slidingWindow=4 -> slack=2):
	// rollback up to slack+1=3 is allowed; rollback 4 is rejected.
	slackTbl := NewSlotPrefixTable(1, 6, 20)
	slackTbl.SetSlidingWindow(4)
	slackTbl.RecordWithKVLen(0, []int{1, 2, 3, 4, 5, 6, 7, 8}, 8)
	if _, n := slackTbl.AcquireBestSlot([]int{0}, []int{1, 2, 3, 4, 5, 9, 9}); n != 5 {
		t.Fatalf("slack rollback 3: got %d, want 5", n)
	}
	if _, n := slackTbl.AcquireBestSlot([]int{0}, []int{1, 2, 3, 4, 9, 9, 9}); n != 0 {
		t.Fatalf("slack rollback 4: got %d, want 0", n)
	}

	// RecordWithKVLen exceeding full capacity rejects reuse.
	slackTbl.RecordWithKVLen(0, []int{1, 2, 3, 4, 5}, 21)
	if _, n := slackTbl.AcquireBestSlot([]int{0}, []int{1, 2, 3, 4, 5, 6}); n != 0 {
		t.Fatalf("over full cap: got %d, want 0", n)
	}

	l := newSlotPrefixTable(2, 0, 10)
	l.Record(0, []int{1})
	l.Record(1, []int{2})
	l.AcquireBestSlot([]int{0}, []int{8})
	if s, _ := l.AcquireBestSlot([]int{0, 1}, []int{9}); s != 1 {
		t.Fatal(s)
	}

	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 100; j++ {
				c.Record(0, []int{1, 2})
				c.LongestPrefix(0, []int{1})
				c.AcquireBestSlot([]int{0, 1}, []int{1, 2, 3})
			}
		}()
	}
	wg.Wait()
	_ = math.MaxFloat64
}
