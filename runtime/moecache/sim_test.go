package moecache

import (
	"math"
	"reflect"
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

func simConfig(layers, experts, k, resident int, gateUp, down uint64) Config {
	c := Config{Layers: layers, Experts: experts, TopK: k, SharedExperts: 1,
		TransientSlots: 2 * k, ExpertBytes: gateUp + down, GateUpBytes: gateUp, DownBytes: down}
	c.BudgetBytes = uint64(resident+c.TransientSlots+layers*c.SharedExperts) * c.ExpertBytes
	return c
}

func TestReplayGeometries(t *testing.T) {
	// Synthetic FP4 payloads exclude scales, shared expert execution, and
	// non-expert layers. The 72-layer stress case is not Nano's hybrid layout.
	const nano, small = 768 * 4096 / 2, 4096 * 2048 / 2
	for _, tc := range []struct {
		name string
		c    Config
	}{
		{"NemoChonk-Nano", simConfig(28, 512, 10, 0, nano, nano)},
		{"Mistral-Small-4", simConfig(36, 128, 4, 0, 2*small, small)},
		{"72-layer-stress", simConfig(72, 512, 10, 0, 2*nano, nano)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			trace, err := GenerateTrace(tc.c, "zipf-1.0", 96, 734)
			if err != nil {
				t.Fatal(err)
			}
			var last float64
			t.Log("cache% policy hit% PCIeGB/token ceilingTok/s scheduledTok/s")
			for _, pct := range []int{10, 25, 50, 75} {
				c := tc.c
				c.BudgetBytes += uint64(c.Layers*c.Experts*pct/100) * c.ExpertBytes
				rates := map[string]float64{}
				for _, policy := range []string{"proposed", "lru", "lfu", "static", "belady"} {
					s, err := Replay(c, policy, trace)
					if err != nil {
						t.Fatal(err)
					}
					if s.Unique != uint64(len(trace)*c.Layers*c.TopK) || s.TransferBytes != (s.Unique-s.Hits)*c.ExpertBytes {
						t.Fatalf("%s: incorrect accounting unique %d hits %d bytes %d", policy, s.Unique, s.Hits, s.TransferBytes)
					}
					p := Project(s, 50, 896, c.ExpertBytes, c.Layers*c.TopK)
					if !(p.ScheduledTokensPerSecond > 0 && p.ScheduledTokensPerSecond <= p.OptimisticTokensPerSecond+1e-8) {
						t.Fatalf("%s: invalid timing %+v", policy, p)
					}
					t.Logf("%d %s %.2f %.3f %.1f %.1f", pct, policy, 100*p.RouteHitRate, p.PCIeBytesPerToken/1e9, p.OptimisticTokensPerSecond, p.ScheduledTokensPerSecond)
					rates[policy] = p.RouteHitRate
				}
				if rates["belady"] < last || rates["belady"] < rates["lru"] || rates["belady"] < rates["proposed"]-.02 {
					t.Fatalf("%d%% offline bound violated: previous %g, %v", pct, last, rates)
				}
				if pct == 25 && rates["proposed"] < rates["lru"]-.02 {
					t.Errorf("25%% hit rate regression: %v", rates)
				}
				last = rates["belady"]
			}
		})
	}
	cold := Project(SimResult{Tokens: 1, TransferBytes: 72 * 10 * 3 * nano}, 50, 896, 3*nano, 72*10)
	if math.Abs(cold.OptimisticTokensPerSecond/14.7-1) > .05 {
		t.Fatal(cold)
	}
}

func TestReplayTraceAndScan(t *testing.T) {
	c := simConfig(2, 64, 10, 16, 60, 40)
	for _, kind := range []string{"uniform", "zipf-0.5", "zipf-1.0", "zipf-1.5", "phase", "correlated", "scan"} {
		trace, err := GenerateTrace(c, kind, 80, 7)
		if err != nil {
			t.Fatal(err)
		}
		again, _ := GenerateTrace(c, kind, 80, 7)
		if !reflect.DeepEqual(trace, again) {
			t.Fatalf("%s not repeatable", kind)
		}
		for i, token := range trace {
			for l, rows := range token {
				set := map[int]bool{}
				for _, r := range rows {
					set[r.Expert] = true
				}
				if len(set) != c.TopK {
					t.Fatalf("%s duplicate route", kind)
				}
				if kind == "correlated" && i > 0 {
					n := 0
					for _, r := range trace[i-1][l] {
						if set[r.Expert] {
							n++
						}
					}
					if n != 6 {
						t.Fatalf("expected 60%% overlap, got %d", n)
					}
				}
			}
		}
		if kind == "scan" {
			p, err := Replay(c, "proposed", trace)
			if err != nil {
				t.Fatal(err)
			}
			l, err := Replay(c, "lru", trace)
			if err != nil {
				t.Fatal(err)
			}
			if p.Evictions*2 >= l.Evictions {
				t.Fatalf("scan evictions proposed %d LRU %d", p.Evictions, l.Evictions)
			}
		}
	}
}

func TestReplayBudgetDuplicatesAndUnified(t *testing.T) {
	c := simConfig(1, 8, 3, 1, 60, 40)
	trace := [][][]backend.ExpertRoute{
		{{{Expert: 0}}},
		{{{Expert: 0}, {Expert: 0}, {Expert: 1}}},
		{{{Expert: 0}}},
	}
	for _, policy := range []string{"lru", "lfu", "belady", "proposed"} {
		s, err := Replay(c, policy, trace)
		if err != nil {
			t.Fatal(err)
		}
		if s.Routes != 5 || s.Unique != 4 || s.HitRoutes != s.Hits+1 || s.TransferBytes != (4-s.Hits)*100 {
			t.Fatalf("%s: %+v", policy, s)
		}
		if policy == "lru" && s.Hits != 1 || policy == "belady" && s.Hits != 2 {
			t.Fatalf("%s: budget/bypass mismatch %d", policy, s.Hits)
		}
		u := c
		u.Unified = true
		s, err = Replay(u, policy, trace)
		if err != nil || s.TransferBytes != 0 {
			t.Fatalf("%s unified bytes %d, %v", policy, s.TransferBytes, err)
		}
	}
	if _, err := Replay(c, "unknown", trace); err == nil {
		t.Fatal("unknown policy accepted")
	}
	if _, err := Replay(c, "belady", [][][]backend.ExpertRoute{{{{Expert: 8}}}}); err == nil {
		t.Fatal("bad expert accepted")
	}
}

func TestProjectSplitJoin(t *testing.T) {
	c := simConfig(1, 2, 1, 0, 60, 40)
	s, err := Replay(c, "proposed", [][][]backend.ExpertRoute{{{{Expert: 0}}}})
	if err != nil {
		t.Fatal(err)
	}
	// At 1 byte/ns the first bank takes 60 ns to copy and 60 ns to read.
	// The other copy completes at 100 ns, leaving a final 40 ns read.
	p := Project(s, 1, 1, c.ExpertBytes, 1)
	if math.Abs(p.OptimisticTokensPerSecond-1e7) > 1e-6 || math.Abs(p.ScheduledTokensPerSecond-6.25e6) > 1e-6 {
		t.Fatalf("split join: %+v", p)
	}
}

func TestStaticAndLatency(t *testing.T) {
	c := simConfig(1, 4, 1, 1, 60, 40)
	trace := [][][]backend.ExpertRoute{{testRoutes(0)}, {testRoutes(1)}, {testRoutes(1)}, {testRoutes(1)}}
	s, err := Replay(c, "static", trace)
	if err != nil || s.Hits != 2 || s.TransferBytes != 200 || s.ReservedBytes != c.BudgetBytes || s.Layers[0].Unique != 4 {
		t.Fatal(s, err)
	}
	p := Project(s, 1, 1, 100, 1)
	if math.Abs(p.MedianStepSeconds-130e-9) > 1e-15 || math.Abs(p.P95StepSeconds-160e-9) > 1e-15 || math.Abs(p.CopyOverlapFraction-.4) > 1e-12 {
		t.Fatal(p)
	}
}
