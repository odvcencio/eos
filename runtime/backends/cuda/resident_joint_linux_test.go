//go:build linux && (amd64 || arm64)

package cuda

import (
	"sync"
	"testing"
)

func TestResidentJointAccounting(t *testing.T) {
	for _, v := range []struct {
		prompt, total int
		valid         bool
	}{
		{0, 64, false}, {-1, 88, false}, {1, 1, false}, {52, 44, false}, {5, 6, true}, {119, 178, true},
	} {
		for _, yes := range []bool{true, false} {
			pre, cont, ok := residentJointLogicalTokens(v.prompt, v.total, yes)
			if ok != v.valid {
				t.Fatalf("valid=%v for inputs %v", ok, v)
			}
			if !ok {
				continue
			}
			if pre+cont != uint64(v.total) || (yes && pre != uint64(v.prompt)) || (!yes && pre != 0) {
				t.Fatalf("wrong partition %v => %d+%d", v, pre, cont)
			}
			r := &RoutedQ4{stats: RoutedQ4Stats{ResidentJointBlocks: 1, ResidentJointTokens: uint64(v.total), ResidentJointNanos: 13, ResidentPrefillTokens: 8, ResidentContinuationTokens: 1}}
			finish := r.finishResidentJoint(v.prompt, v.total)
			finish(yes)
			var wg sync.WaitGroup
			for range 8 {
				wg.Add(1)
				go func() { defer wg.Done(); finish(!yes) }()
			}
			wg.Wait()
			s := r.stats
			if s.ResidentJointAccepted+s.ResidentJointRejected != 1 || (s.ResidentJointAccepted == 1) != yes || s.ResidentJointBlocks != 1 || s.ResidentJointTokens != uint64(v.total) || s.ResidentJointNanos != 13 || s.ResidentPrefillTokens != 8+pre || s.ResidentContinuationTokens != 1+cont {
				t.Fatalf("unexpected resident joint counters %+v", s)
			}
		}
	}
}
