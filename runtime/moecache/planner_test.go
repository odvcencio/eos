package moecache

import (
	"reflect"
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

func testRoutes(experts ...int) []backend.ExpertRoute {
	routes := make([]backend.ExpertRoute, len(experts))
	for i, expert := range experts {
		routes[i] = backend.ExpertRoute{Expert: expert, Weight: 1 / float32(len(experts))}
	}
	return routes
}

func testConfig(experts int) Config {
	return Config{Layers: 1, Experts: experts, TopK: 4, ExpertBytes: 100,
		GateUpBytes: 60, DownBytes: 40, BudgetBytes: 1000, TransientSlots: 2,
		DecayEvery: 1, RebalanceEvery: 512}
}

func TestDecodeAssignmentsAndDAG(t *testing.T) {
	p, err := New(testConfig(8))
	if err != nil {
		t.Fatal(err)
	}
	plan, err := p.PlanDecode(0, testRoutes(1, 2, 1, 3))
	if err != nil {
		t.Fatal(err)
	}
	seen := make(map[int]int)
	for _, group := range [][]Assignment{plan.Hits, plan.Misses} {
		for _, a := range group {
			for _, row := range a.Rows {
				seen[row]++
			}
		}
	}
	for row := range testRoutes(1, 2, 1, 3) {
		if seen[row] != 1 {
			t.Errorf("route row %d appears %d times", row, seen[row])
		}
	}
	for i, op := range plan.Ops {
		for _, wait := range op.Wait {
			if wait < 0 || wait >= i {
				t.Fatalf("op %d waits on non-earlier op %d", i, wait)
			}
		}
	}
	if len(plan.Ops) == 0 || plan.Ops[len(plan.Ops)-1].Kind != Reduce {
		t.Fatal("Reduce must be the final operation")
	}
}

func TestDeterministicPlansAndPrefillDeduplicates(t *testing.T) {
	cfg := testConfig(8)
	p1, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	p2, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	routes := testRoutes(1, 2, 1, 3)
	a, err := p1.PlanDecode(0, routes)
	if err != nil {
		t.Fatal(err)
	}
	b, err := p2.PlanDecode(0, routes)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(a, b) {
		t.Fatal("identical inputs produced different plans")
	}
	p, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	prefill, err := p.PlanPrefill(0, [][]backend.ExpertRoute{testRoutes(4, 5), testRoutes(4, 6)})
	if err != nil {
		t.Fatal(err)
	}
	counts := map[Key]int{}
	for _, miss := range prefill.Misses {
		counts[miss.Key]++
	}
	for key, n := range counts {
		if n != 1 {
			t.Errorf("prefill duplicated %v %d times", key, n)
		}
	}
}

func TestLifecycleGenerationAndNoPrematureHit(t *testing.T) {
	p, err := New(testConfig(8))
	if err != nil {
		t.Fatal(err)
	}
	first, err := p.PlanDecode(0, testRoutes(1))
	if err != nil {
		t.Fatal(err)
	}
	if len(first.Misses) != 1 {
		t.Fatalf("expected miss, got %+v", first)
	}
	a := first.Misses[0]
	if a.Admit {
		if err := p.Complete(a.Slot, a.Generation); err != nil {
			t.Fatal(err)
		}
		if err := p.Complete(a.Slot, a.Generation); err == nil {
			t.Fatal("stale/repeated generation unexpectedly completed")
		}
		if err := p.Release(first); err != nil {
			t.Fatal(err)
		}
	}
	hit, err := p.PlanDecode(0, testRoutes(1))
	if err != nil {
		t.Fatal(err)
	}
	if len(hit.Hits) != 1 {
		t.Fatalf("completed expert not a hit: %+v", hit)
	}
	if err := p.Release(hit); err != nil {
		t.Fatal(err)
	}
}

func TestBudgetAndAbortGeneration(t *testing.T) {
	cfg := testConfig(12)
	cfg.BudgetBytes = 500
	p, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if got := p.ResidentBytes(); got > cfg.BudgetBytes-uint64(cfg.TransientSlots)*cfg.ExpertBytes {
		t.Fatalf("resident bytes %d exceed non-transient budget", got)
	}
	plan, err := p.PlanDecode(0, testRoutes(1, 2, 3))
	if err != nil {
		t.Fatal(err)
	}
	filled := map[Key]bool{}
	for _, a := range plan.Misses {
		if filled[a.Key] {
			t.Errorf("duplicate fill for %v", a.Key)
		}
		filled[a.Key] = true
		if a.Admit {
			if err := p.Abort(a.Slot, a.Generation); err != nil {
				t.Fatal(err)
			}
			if err := p.Abort(a.Slot, a.Generation); err == nil {
				t.Fatal("stale abort unexpectedly succeeded")
			}
		}
	}
	if got := p.ResidentBytes(); got > cfg.BudgetBytes-uint64(cfg.TransientSlots)*cfg.ExpertBytes {
		t.Fatalf("resident bytes %d exceed non-transient budget", got)
	}
}

func TestHintPromotionDoesNotDuplicateDemandTransfer(t *testing.T) {
	p, err := New(testConfig(8))
	if err != nil {
		t.Fatal(err)
	}
	pred := p.Hint(0, []Prediction{{Key: Key{Layer: 0, Expert: 7}, Confidence: 65535}})
	if len(pred) == 0 {
		t.Fatal("expected a speculative reservation")
	}
	plan, err := p.PlanDecode(0, testRoutes(7))
	if err != nil {
		t.Fatal(err)
	}
	count := 0
	for _, a := range plan.Misses {
		if a.Key == (Key{Layer: 0, Expert: 7}) {
			count++
			if !a.Pending || a.Slot != pred[0].Slot || a.Generation != pred[0].Generation {
				t.Fatal("did not join speculative fill")
			}
		}
	}
	if count != 1 || plan.TransferBytes != 0 {
		t.Fatalf("demand generated %d duplicate assignments", count)
	}
}

func TestSharedExpertsArePinned(t *testing.T) {
	cfg := testConfig(8)
	cfg.SharedExperts = 1
	p, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	for _, expert := range []int{1, 2, 3, 4, 5} {
		plan, err := p.PlanDecode(0, testRoutes(expert))
		if err != nil {
			t.Fatal(err)
		}
		for _, slot := range plan.Evict {
			if slot < 0 {
				t.Errorf("invalid eviction slot %d", slot)
			}
		}
		for _, a := range plan.Misses {
			if a.Admit {
				if err := p.Complete(a.Slot, a.Generation); err != nil {
					t.Fatal(err)
				}
			}
		}
		if err := p.Release(plan); err != nil {
			t.Fatal(err)
		}
	}
}

func TestPinsIncludeLateHitAndOutstandingReaders(t *testing.T) {
	c := testConfig(8)
	c.BudgetBytes = 300
	p, err := New(c)
	if err != nil {
		t.Fatal(err)
	}
	next := func(ids ...int) Plan {
		pl, err := p.PlanDecode(0, testRoutes(ids...))
		if err != nil {
			t.Fatal(err)
		}
		return pl
	}
	first := next(1)
	a := first.Misses[0]
	other := next(1)
	if len(other.Hits) != 0 || !other.Misses[0].Pending || other.TransferBytes != 0 || p.Release(first) == nil {
		t.Fatal("in-flight reservation published or released early")
	}
	if p.Complete(a.Slot, a.Generation) != nil || p.Release(first) != nil || p.Release(first) == nil {
		t.Fatal("lease validation")
	}
	for range 4 {
		pl := next(2)
		if pl.Misses[0].Admit {
			t.Fatal("eviction while pinned")
		}
		if err := p.Release(pl); err != nil {
			t.Fatal(err)
		}
	}
	if err := p.Release(other); err != nil {
		t.Fatal(err)
	}
	mixed := next(2, 1)
	if len(mixed.Hits) != 1 || mixed.Misses[0].Admit {
		t.Fatalf("late hit evicted %+v", mixed)
	}
	if err := p.Release(mixed); err != nil {
		t.Fatal(err)
	}
	replacement := next(2)
	b := replacement.Misses[0]
	if !b.Admit || b.Slot != a.Slot || p.Complete(a.Slot, a.Generation) == nil || p.Abort(b.Slot, b.Generation) != nil {
		t.Fatal("replacement generation error")
	}
	retry := next(2)
	if err := p.Release(replacement); err != nil {
		t.Fatal(err)
	}
	b = retry.Misses[0]
	if p.Complete(b.Slot, b.Generation) != nil || p.Release(retry) != nil {
		t.Fatal("recovery after abort failed")
	}
}

func TestPlannerBoundsAndUnified(t *testing.T) {
	c := testConfig(8)
	c.SharedExperts = 1
	c.BudgetBytes = 299
	if _, err := New(c); err == nil {
		t.Fatal("oversubscribed pinned and scratch slots")
	}
	c.BudgetBytes = 400
	p, err := New(c)
	if err != nil || p.ResidentBytes() != 200 || p.ReservedBytes() != 400 || !reflect.DeepEqual(p.LayerQuotas(), []int{1}) {
		t.Fatal("budget", err)
	}
	if _, err := p.PlanDecode(0, testRoutes(1, 8)); err == nil || p.Stats() != (Stats{}) {
		t.Fatal("failed admission changed state")
	}
	c.Unified = true
	p, err = New(c)
	if err != nil {
		t.Fatal(err)
	}
	pl, err := p.PlanPrefill(0, [][]backend.ExpertRoute{testRoutes(2, 1), testRoutes(2, 7)})
	if err != nil || pl.TransferBytes != 0 || !reflect.DeepEqual(pl.Misses[0].Rows, []int{0, 2}) || !reflect.DeepEqual(pl.Routes, testRoutesForBatch()) {
		t.Fatal("unified prefill", pl, err)
	}
	for _, op := range pl.Ops {
		if op.Lane == Copy {
			t.Fatal("shared weights copied")
		}
	}
}

func testRoutesForBatch() []backend.ExpertRoute { return append(testRoutes(2, 1), testRoutes(2, 7)...) }

func TestDecayAdmissionAndRebalance(t *testing.T) {
	c := testConfig(8)
	c.Layers = 2
	c.BudgetBytes = 500
	c.DecayEvery = 8
	c.RebalanceEvery = 4
	p, err := New(c)
	if err != nil {
		t.Fatal(err)
	}
	run := func(l int, ids ...int) Plan {
		pl, e := p.PlanDecode(l, testRoutes(ids...))
		if e != nil {
			t.Fatal(e)
		}
		for _, a := range pl.Misses {
			if a.Admit {
				if err := p.Complete(a.Slot, a.Generation); err != nil {
					t.Fatal(err)
				}
			}
		}
		if err := p.Release(pl); err != nil {
			t.Fatal(err)
		}
		return pl
	}
	for range 4 {
		run(0, 1)
		run(1, 0, 1)
	}
	if !reflect.DeepEqual(p.LayerQuotas(), []int{1, 2}) {
		t.Fatal(p.LayerQuotas())
	}
	for range 4 {
		run(0, 1)
	}
	if got := p.entries[0][1].decode; got != 4 {
		t.Fatal("decay", got)
	}
	if pl := run(0, 2); pl.Misses[0].Admit {
		t.Fatal("churn on rare expert")
	}
	for range 4 {
		run(0, 2)
	}
	if p.Stats().Evictions != 1 {
		t.Fatal("hot candidate should be admitted", p.Stats())
	}
}

func TestFullAndZeroCacheCoverage(t *testing.T) {
	for _, n := range []int{0, 8} {
		c := testConfig(8)
		c.BudgetBytes = uint64(n+2) * 100
		trace, err := GenerateTrace(c, "scan", 24, 606)
		if err != nil {
			t.Fatal(err)
		}
		for _, policy := range []string{"proposed", "lru", "lfu", "belady", "static"} {
			result, err := Replay(c, policy, trace)
			if err != nil || n == 0 && result.Hits != 0 || n == 8 && result.Hits != result.Unique-8 {
				t.Fatal(policy, n, result, err)
			}
		}
	}
}
