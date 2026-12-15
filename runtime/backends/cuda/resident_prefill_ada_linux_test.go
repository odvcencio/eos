//go:build linux && (amd64 || arm64)

package cuda

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"os"
	"sort"
	"testing"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

// TestRecurrentMoECUDAAdaPackedPrefillBits is intentionally serial: it temporarily
// zeroes the packed-B handles on one resident model to obtain the tile-40
// reference path from the same weights, then restores them.
func TestRecurrentMoECUDAAdaPackedPrefillBits(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	t.Setenv("EOS_RECURRENT_MOE_SM89_PACKED_B", "1")

	const (
		hidden      = 2048
		expertWidth = 512
		topK        = 8
		numLayers   = 1
		numExperts  = 256
		blockTokens = 1024
	)

	input, makeRoutes, reader := testTQ3PrefillData()
	p := backend.ExpertTQ3
	spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
	m, err := NewResidentExperts(context.Background(), 0, hidden, expertWidth, topK, numLayers, numExperts, p, spec,
		reader, 1)
	if err != nil {
		t.Fatalf("NewResidentExperts: %v", err)
	}
	t.Cleanup(func() {
		if err := m.Close(); err != nil {
			t.Error(err)
		}
	})
	t.Logf("device 0: resident smMajor=%d hidden=%d width=%d topK=%d", m.r.smMajor, m.r.hidden, m.r.width, m.r.topK)
	if m.r.smMajor != 8 || m.r.smMinor != 9 {
		t.Skipf("Ada SM89-only test: actual device sm_%d%d", m.r.smMajor, m.r.smMinor)
	}
	if err := m.EnableTQ3PrefillWithTile(blockTokens, 40); err != nil {
		t.Fatalf("EnableTQ3PrefillWithTile(%d,40): %v", blockTokens, err)
	}
	b := m.prefill
	if b == nil {
		t.Fatal("prefill is nil after EnableTQ3PrefillWithTile")
	}
	savedFull, savedRotate, savedSwiglu, savedGate, savedDown :=
		b.matvecFullBlock32, b.rotatePackedB, b.swigluPackedB, b.matvecGatePackedB32, b.matvecDownPackedB32
	if savedFull == 0 || savedRotate == 0 || savedSwiglu == 0 || savedGate == 0 || savedDown == 0 {
		t.Fatalf("packed-B handles not loaded with EOS_RECURRENT_MOE_SM89_PACKED_B=1: fullBlock32=%d rotate=%d swiglu=%d gate=%d down=%d",
			savedFull, savedRotate, savedSwiglu, savedGate, savedDown)
	}
	zeroHandles := func() {
		b.matvecFullBlock32, b.rotatePackedB, b.swigluPackedB, b.matvecGatePackedB32, b.matvecDownPackedB32 = 0, 0, 0, 0, 0
	}
	restoreHandles := func() {
		b.matvecFullBlock32, b.rotatePackedB, b.swigluPackedB, b.matvecGatePackedB32, b.matvecDownPackedB32 =
			savedFull, savedRotate, savedSwiglu, savedGate, savedDown
	}
	defer restoreHandles()

	median := func(ds []time.Duration) time.Duration {
		s := append([]time.Duration(nil), ds...)
		sort.Slice(s, func(i, j int) bool { return s[i] < s[j] })
		return s[len(s)/2]
	}

	cases := []struct {
		name   string
		skewed bool
		tokens int
	}{
		{"balanced", false, blockTokens},
		{"balanced", false, blockTokens - 1},
		{"skewed-hot", true, blockTokens},
		{"skewed-hot", true, blockTokens - 1},
	}
	for _, tc := range cases {
		in := input[:tc.tokens*hidden]
		routes := makeRoutes(tc.skewed)[:tc.tokens*topK]
		runPath := func(packed bool) ([]float32, time.Duration, []time.Duration) {
			if packed {
				restoreHandles()
			} else {
				zeroHandles()
			}
			dst, perBlock, err := runAdaPrefill(m, in, routes, 11, false)
			if err != nil {
				t.Fatalf("%s tokens=%d packed=%v: %v", tc.name, tc.tokens, packed, err)
			}
			if len(perBlock) != 11 {
				t.Fatalf("%s tokens=%d packed=%v: got %d block timings, want 11", tc.name, tc.tokens, packed, len(perBlock))
			}
			return dst, median(perBlock), perBlock
		}

		refDst, refMedian, refPer := runPath(false)

		gotDst, gotMedian, gotPer := runPath(true)
		if tc.tokens != blockTokens {
			t.Logf("%s tokens=%d: non-full block, packed handles bypassed (fallback)", tc.name, tc.tokens)
		}
		t.Logf("%s tokens=%d reference(median of 11)=%v perBlock=%v", tc.name, tc.tokens, refMedian, refPer)
		t.Logf("%s tokens=%d packed  (median of 11)=%v perBlock=%v speedup=%.3fx", tc.name, tc.tokens, gotMedian, gotPer, float64(refMedian)/float64(gotMedian))

		if len(gotDst) != len(refDst) {
			t.Fatalf("%s tokens=%d: output len got %d want %d", tc.name, tc.tokens, len(gotDst), len(refDst))
		}
		first := -1
		nonzero := false
		var maxErr float64
		for i := range refDst {
			got, want := gotDst[i], refDst[i]
			nonzero = nonzero || want != 0
			if math.IsNaN(float64(got)) || math.IsInf(float64(got), 0) || math.IsNaN(float64(want)) || math.IsInf(float64(want), 0) {
				t.Fatalf("%s tokens=%d: non-finite at %d (token %d channel %d): got %v want %v", tc.name, tc.tokens, i, i/hidden, i%hidden, got, want)
			}
			if d := math.Abs(float64(got) - float64(want)); d > maxErr {
				maxErr = d
			}
			if first < 0 && math.Float32bits(got) != math.Float32bits(want) {
				first = i
			}
		}
		if !nonzero {
			t.Fatal("reference output contains only zeros")
		}
		if first >= 0 {
			t.Fatalf("%s tokens=%d: first bit mismatch at %d (token %d channel %d): got bits %#08x (%v) want bits %#08x (%v), maxErr=%g",
				tc.name, tc.tokens, first, first/hidden, first%hidden,
				math.Float32bits(gotDst[first]), gotDst[first], math.Float32bits(refDst[first]), refDst[first], maxErr)
		}
		t.Logf("%s tokens=%d: bit-identical (%d elements), maxErr=%g", tc.name, tc.tokens, len(refDst), maxErr)
	}
}

// Pass the device group count used by the real prefill stack so the down
// kernel also takes the packed path. Include a synchronizing read in each sample.
func runAdaPrefill(m *ResidentExperts, input []float32, routes []backend.ExpertRoute, repeats int, staged bool) (dst []float32, perBlock []time.Duration, err error) {
	if m == nil || m.r == nil {
		return nil, nil, fmt.Errorf("ada prefill: nil resident experts")
	}
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	b := m.prefill
	if b == nil || r.hidden <= 0 || r.topK <= 0 || m.numExperts <= 0 || len(m.banks) < 1 ||
		len(input) == 0 || len(input)%r.hidden != 0 || repeats < 1 {
		return nil, nil, fmt.Errorf("ada prefill: invalid model, input shape, layers, or repeats")
	}
	tokens := len(input) / r.hidden
	if tokens < 1 || tokens > b.tokens ||
		len(routes) != tokens*r.topK || len(b.metadata) == 0 || len(b.order) < len(routes) {
		return nil, nil, fmt.Errorf("ada prefill: invalid token or route count")
	}
	dst = make([]float32, len(input))
	perBlock = make([]time.Duration, repeats)
	err = r.withContext(func() (err error) {
		if err := routedCUDAError("upload ada prefill inputs", r.d.upload(b.input, unsafe.Pointer(&input[0]), uintptr(len(input)*4))); err != nil {
			return err
		}
		groups, err := b.packRoutes(routes, m.numExperts, r.topK)
		if err != nil {
			return fmt.Errorf("ada prefill pack routes: %w", err)
		}
		if err := routedCUDAError("upload ada prefill routing", r.d.upload(b.groups, unsafe.Pointer(&b.metadata[0]), uintptr(len(b.metadata)*4))); err != nil {
			return err
		}
		var active uint64
		if err := routedCUDAError("allocate ada prefill active", r.d.alloc(&active, uintptr(4))); err != nil {
			return err
		}
		defer func() {
			if ferr := routedCUDAError("free ada prefill active", r.d.free(active)); ferr != nil {
				err = errors.Join(err, ferr)
			}
		}()
		count := int32(groups)
		if err := routedCUDAError("upload ada prefill active", r.d.upload(active, unsafe.Pointer(&count), uintptr(4))); err != nil {
			return err
		}
		launch := func() error {
			var address uint64
			if staged {
				if m.prefillStack == nil || !m.prefillStack.shouldStageUVADown(tokens) {
					return fmt.Errorf("unexpected staging for %d tokens", tokens)
				}
				prefetched, err := m.prefetchUVADown(0)
				if err != nil {
					return fmt.Errorf("staged turn prefetch down: %w", err)
				}
				if prefetched == 0 {
					return fmt.Errorf("staged turn: prefetchUVADown returned zero address")
				}
				address = prefetched
			}
			if err := m.enqueuePrefillExpertsWithDown(0, tokens, b.input, groups, active, false, false, address); err != nil {
				return fmt.Errorf("staged turn enqueue experts: %w", err)
			}
			var tmp float32
			if err := routedCUDAError("synchronize ada prefill", r.d.download(unsafe.Pointer(&tmp), b.out, 4)); err != nil {
				return err
			}
			return nil
		}
		for i := 0; i < 3; i++ {
			if err := launch(); err != nil {
				return err
			}
		}
		for i := range perBlock {
			start := time.Now()
			if err := launch(); err != nil {
				return err
			}
			perBlock[i] = time.Since(start)
		}
		if err := routedCUDAError("download ada prefill outputs", r.d.download(unsafe.Pointer(&dst[0]), b.out, uintptr(len(dst)*4))); err != nil {
			return err
		}
		return nil
	})
	if err != nil {
		return nil, nil, err
	}
	return dst, perBlock, nil
}

func TestRecurrentMoEResidentAdaPackedB(t *testing.T) {
	cases := []struct {
		name      string
		major     int
		minor     int
		sm80      bool
		packedEnv string
		forkEnv   string
		want      bool
	}{
		{"SM12 module", 12, 0, true, "", "", true},
		{"SM12 no module", 12, 0, false, "1", "1", false},
		{"SM13 module", 13, 5, true, "0", "", true},
		{"SM89 module env1", 8, 9, true, "1", "", true},
		{"SM89 module env0", 8, 9, true, "0", "1", false},
		{"SM89 module unset", 8, 9, true, "", "1", false},
		{"SM89 module env true", 8, 9, true, "true", "", false},
		{"SM89 no module env1", 8, 9, false, "1", "", false},
		{"SM88 module env1", 8, 8, true, "1", "", false},
		{"SM89 minor10 env1", 8, 10, true, "1", "", false},
		{"SM90 module env1", 9, 0, true, "1", "", false},
		{"SM11 module env1", 11, 0, true, "1", "", false},
		{"negative major", -8, 9, true, "1", "", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("EOS_RECURRENT_MOE_SM89_PACKED_B", tc.packedEnv)
			t.Setenv("EOS_RECURRENT_MOE_SM89_SHARED_FORK", tc.forkEnv)
			if got := enableResidentPackedB(tc.major, tc.minor, tc.sm80); got != tc.want {
				t.Fatalf("got %v, want %v", got, tc.want)
			}
		})
	}
}

func TestRecurrentMoEResidentAdaSharedFork(t *testing.T) {
	cases := []struct {
		name      string
		major     int
		minor     int
		packedEnv string
		forkEnv   string
		want      bool
	}{
		{"SM12", 12, 0, "", "", true},
		{"SM13", 13, 5, "0", "", true},
		{"SM89 fork env1", 8, 9, "", "1", true},
		{"SM89 fork env0", 8, 9, "1", "0", false},
		{"SM89 fork unset", 8, 9, "1", "", false},
		{"SM89 fork env true", 8, 9, "", "true", false},
		{"SM88 fork env1", 8, 8, "", "1", false},
		{"SM89 minor10 env1", 8, 10, "", "1", false},
		{"SM90 fork env1", 9, 0, "", "1", false},
		{"SM11 fork env1", 11, 0, "", "1", false},
		{"negative minor", 12, -1, "", "", true},
		{"negative major", -8, 9, "", "1", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("EOS_RECURRENT_MOE_SM89_PACKED_B", tc.packedEnv)
			t.Setenv("EOS_RECURRENT_MOE_SM89_SHARED_FORK", tc.forkEnv)
			if got := enableResidentSharedFork(tc.major, tc.minor); got != tc.want {
				t.Fatalf("got %v, want %v", got, tc.want)
			}
		})
	}
}

func testTQ3PrefillData() ([]float32, func(bool) []backend.ExpertRoute, backend.ExpertBankReader) {
	const (
		hidden      = 2048
		expertWidth = 512
		topK        = 8

		numExperts  = 256
		blockTokens = 1024
	)

	inRng := rand.New(rand.NewSource(90210))
	input := make([]float32, blockTokens*hidden)
	for i := range input {
		input[i] = float32(inRng.NormFloat64()) * 0.05
	}
	weight := func(tok, k int) float32 {
		return float32(0.07 + 0.013*float64((tok*3+k*5)%9) + 0.004*float64((tok+k)%4))
	}
	makeRoutes := func(skewed bool) []backend.ExpertRoute {
		hot := []int{7, 42, 199}
		contains := func(xs []int, v int) bool {
			for _, x := range xs {
				if x == v {
					return true
				}
			}
			return false
		}
		routes := make([]backend.ExpertRoute, blockTokens*topK)
		for tok := 0; tok < blockTokens; tok++ {
			var chosen []int
			if skewed {
				chosen = append(chosen, hot[:1+tok%3]...)
				for e := (tok * 5) % numExperts; len(chosen) < topK; e = (e + 1) % numExperts {
					if !contains(chosen, e) {
						chosen = append(chosen, e)
					}
				}
			} else {
				base := (tok * topK) % numExperts
				for k := 0; k < topK; k++ {
					chosen = append(chosen, base+k)
				}
			}
			for k, e := range chosen {
				routes[tok*topK+k] = backend.ExpertRoute{Expert: e, Weight: weight(tok, k)}
			}
		}
		return routes
	}

	p := backend.ExpertTQ3

	rng := rand.New(rand.NewSource(7024))
	expertBank := func(rows, cols int) []byte {
		page := p.MatrixBytes(rows, cols)
		codes := rows * cols * 3 / 8
		bank := make([]byte, numExperts*page)
		for e := 0; e < numExperts; e++ {
			base := e * page
			_, _ = rng.Read(bank[base : base+codes])
			for i := codes; i+4 <= page; i += 4 {
				binary.LittleEndian.PutUint32(bank[base+i:], math.Float32bits(0.02+0.02*rng.Float32()))
			}
		}
		return bank
	}
	gateBank := expertBank(2*expertWidth, hidden)
	downBank := expertBank(hidden, expertWidth)

	return input, makeRoutes, func(layer int, down bool) ([]byte, error) {
		if down {
			return downBank, nil
		}
		return gateBank, nil
	}
}

func TestRecurrentMoEResidentAdaTurnStagingSelection(t *testing.T) {
	check := func(master, turns bool, tokens int) {
		t.Helper()
		f := &residentPrefillStack{stageUVADown: master, stageUVATurns: turns}
		want := master && (tokens == 1024 || (turns && tokens >= 96 && tokens < residentUVADownPrefillMinTokens))
		if got := f.shouldStageUVADown(tokens); got != want {
			t.Fatalf("stageUVADown=%v stageUVATurns=%v tokens=%d: got %v want %v", master, turns, tokens, got, want)
		}
	}
	for _, master := range []bool{false, true} {
		for _, turns := range []bool{false, true} {
			for tokens := -2; tokens <= 2048; tokens++ {
				check(master, turns, tokens)
			}
			for _, tokens := range []int{4096, 1 << 20, 1 << 30} {
				check(master, turns, tokens)
			}
		}
	}
}

func TestRecurrentMoECUDAStagedTurnBits(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	t.Setenv("EOS_RECURRENT_MOE_GRAPH_FORK", "1")

	const (
		hidden      = 2048
		expertWidth = 512
		topK        = 8
		numLayers   = 1
		numExperts  = 256
		repeats     = 11
	)
	input, makeRoutes, reader := testTQ3PrefillData()
	p := backend.ExpertTQ3
	spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
	m, err := NewResidentExpertsWithUVABanks(context.Background(), 0, hidden, expertWidth, topK, numLayers, numExperts, p, spec,
		reader, 1, 0, 1)
	if err != nil {
		t.Fatalf("NewResidentExpertsWithUVABanks: %v", err)
	}
	t.Cleanup(func() {
		if err := m.Close(); err != nil {
			t.Error(err)
		}
	})
	wantUVA := [2]bool{false, true}
	if len(m.uvaBanks) != 1 || m.uvaBanks[0] != wantUVA {
		t.Fatalf("uvaBanks=%v len=%d, want [%v] len=1", m.uvaBanks, len(m.uvaBanks), wantUVA)
	}
	if err := m.EnableRoutedDecodeGraph(); err != nil {
		t.Fatalf("EnableRoutedDecodeGraph: %v", err)
	}
	if err := m.EnableTQ3PrefillWithTile(1024, 40); err != nil {
		t.Fatalf("EnableTQ3PrefillWithTile(1024,40): %v", err)
	}
	m.prefillStack = &residentPrefillStack{stageUVADown: true, stageUVATurns: true}

	median := func(ds []time.Duration) time.Duration {
		s := append([]time.Duration(nil), ds...)
		sort.Slice(s, func(i, j int) bool { return s[i] < s[j] })
		return s[len(s)/2]
	}

	cases := []struct {
		name   string
		skewed bool
	}{
		{"balanced", false},
		{"hot", true},
	}
	for _, tokens := range []int{96, 160, 255} {
		for _, tc := range cases {
			in := input[:tokens*hidden]
			routes := makeRoutes(tc.skewed)[:tokens*topK]

			refDst, refTimes, err := runAdaPrefill(m, in, routes, repeats, false)
			if err != nil {
				t.Fatalf("%s tokens=%d direct: %v", tc.name, tokens, err)
			}
			if len(refTimes) != repeats {
				t.Fatalf("%s tokens=%d direct: got %d samples, want %d", tc.name, tokens, len(refTimes), repeats)
			}
			before := m.r.stats.PrefillUVAStagedDownBanks
			gotDst, gotTimes, err := runAdaPrefill(m, in, routes, repeats, true)
			if err != nil {
				t.Fatalf("%s tokens=%d staged: %v", tc.name, tokens, err)
			}
			if len(gotTimes) != repeats {
				t.Fatalf("%s tokens=%d staged: got %d samples, want %d", tc.name, tokens, len(gotTimes), repeats)
			}
			after := m.r.stats.PrefillUVAStagedDownBanks
			if after-before != repeats+3 {
				t.Fatalf("staged %d banks, want %d", after-before, repeats+3)
			}
			refMedian, gotMedian := median(refTimes), median(gotTimes)
			t.Logf("%s tokens=%d direct median=%v samples=%v", tc.name, tokens, refMedian, refTimes)
			t.Logf("%s tokens=%d staged median=%v samples=%v speedup=%.3fx counters=%v->%v",
				tc.name, tokens, gotMedian, gotTimes, float64(refMedian)/float64(gotMedian), before, after)

			if len(refDst) != tokens*hidden {
				t.Fatalf("%s tokens=%d: direct output len got %d want %d", tc.name, tokens, len(refDst), tokens*hidden)
			}
			if len(gotDst) != tokens*hidden {
				t.Fatalf("%s tokens=%d: staged output len got %d want %d", tc.name, tokens, len(gotDst), tokens*hidden)
			}
			nonzero := false
			for i := range refDst {
				got, want := gotDst[i], refDst[i]
				nonzero = nonzero || want != 0
				if math.IsNaN(float64(got)) || math.IsInf(float64(got), 0) || math.IsNaN(float64(want)) || math.IsInf(float64(want), 0) {
					t.Fatalf("%s tokens=%d: non-finite at %d (token %d channel %d): got %v want %v", tc.name, tokens, i, i/hidden, i%hidden, got, want)
				}
				if math.Float32bits(got) != math.Float32bits(want) {
					t.Fatalf("%s tokens=%d: bit mismatch at %d (token %d channel %d): got bits %#08x (%v) want bits %#08x (%v)",
						tc.name, tokens, i, i/hidden, i%hidden, math.Float32bits(got), got, math.Float32bits(want), want)
				}
			}
			if !nonzero {
				t.Fatalf("%s tokens=%d: reference output contains only zeros (%s)", tc.name, tokens, fmt.Sprint(refDst[:1]))
			}
		}
	}
}

func TestRecurrentMoEResidentAdaSparseDispatch(t *testing.T) {
	type testCase struct {
		name       string
		major      int
		minor      int
		sm80Module bool
		boundsEnv  string
		gqa8Env    string
		wantBounds bool
		wantGQA8   bool
	}

	tests := []testCase{
		{"8_0_both_env1_sm80", 8, 0, true, "1", "1", false, false},
		{"8_6_both_env1_sm80", 8, 6, true, "1", "1", false, false},
		{"9_0_both_env1_sm80", 9, 0, true, "1", "1", false, false},
		{"8_9_both_env1_sm80", 8, 9, true, "1", "1", true, true},
		{"8_9_bounds_env1_only_sm80", 8, 9, true, "1", "", true, false},
		{"8_9_gqa8_env1_only_sm80", 8, 9, true, "", "1", false, true},
		{"8_9_no_env_sm80", 8, 9, true, "", "", false, false},
		{"8_9_both_env1_no_sm80", 8, 9, false, "1", "1", false, true},
		{"8_9_both_env_true_sm80", 8, 9, true, "true", "true", false, false},
		{"8_9_both_env_0_sm80", 8, 9, true, "0", "0", false, false},
		{"8_9_both_env_01_sm80", 8, 9, true, "01", "01", false, false},
		{"12_0_no_env_no_sm80", 12, 0, false, "", "", true, true},
		{"12_0_no_env_sm80", 12, 0, true, "", "", true, true},
		{"13_0_no_env_no_sm80", 13, 0, false, "", "", true, true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("EOS_RECURRENT_MOE_SM89_BOUNDS", tc.boundsEnv)
			t.Setenv("EOS_RECURRENT_MOE_SM89_GQA8", tc.gqa8Env)

			if got := enableResidentIndexBounds(tc.major, tc.minor, tc.sm80Module); got != tc.wantBounds {
				t.Errorf("enableResidentIndexBounds(%d, %d, %v) = %v, want %v (EOS_RECURRENT_MOE_SM89_BOUNDS=%q, EOS_RECURRENT_MOE_SM89_GQA8=%q)", tc.major, tc.minor, tc.sm80Module, got, tc.wantBounds, tc.boundsEnv, tc.gqa8Env)
			}
			if got := enableResidentGQA8(tc.major, tc.minor); got != tc.wantGQA8 {
				t.Errorf("enableResidentGQA8(%d, %d) = %v, want %v (EOS_RECURRENT_MOE_SM89_BOUNDS=%q, EOS_RECURRENT_MOE_SM89_GQA8=%q)", tc.major, tc.minor, got, tc.wantGQA8, tc.boundsEnv, tc.gqa8Env)
			}
		})
	}
}

func TestRecurrentMoEResidentAdaProjectionDispatch(t *testing.T) {
	type dispatchCase struct {
		major, minor       int
		sm80               bool
		rowsEnv, warpEnv   string
		wantRows, wantWarp bool
	}
	for _, c := range []dispatchCase{
		{8, 0, true, "1", "1", false, false},
		{8, 6, true, "1", "1", false, false},
		{8, 9, true, "1", "1", true, true},
		{8, 9, true, "1", "0", true, false},
		{8, 9, true, "0", "1", false, true},
		{8, 9, true, "", "", false, false},
		{8, 9, true, "true", "yes", false, false},
		{8, 9, true, "01", " 1", false, false},
		{8, 9, true, "1 ", "2", false, false},
		{8, 9, false, "1", "1", false, false},
		{9, 0, true, "1", "1", false, false},
		{12, 0, false, "", "invalid", true, true},
		{13, 0, true, "0", "0", true, true},
	} {
		t.Setenv("EOS_RECURRENT_MOE_SM89_ROWS128", c.rowsEnv)
		t.Setenv("EOS_RECURRENT_MOE_SM89_WARP4", c.warpEnv)
		if got := enableResidentRows128(c.major, c.minor, c.sm80); got != c.wantRows {
			t.Errorf("Rows128(%d.%d, sm80=%v, env=%q) = %v, want %v", c.major, c.minor, c.sm80, c.rowsEnv, got, c.wantRows)
		}
		if got := enableResidentResidualWarp4(c.major, c.minor, c.sm80); got != c.wantWarp {
			t.Errorf("ResidualWarp4(%d.%d, sm80=%v, env=%q) = %v, want %v", c.major, c.minor, c.sm80, c.warpEnv, got, c.wantWarp)
		}
	}
}
