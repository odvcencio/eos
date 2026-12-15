package eosruntime

import (
	"context"
	"errors"
	"runtime"
	"slices"
	"sync"
	"testing"
)

func (s *checkpointFakeSession) CheckpointResidentBranch(prefix int) (func() error, error) {
	return s.CheckpointResidentPrompt()
}

func TestRecurrentMoESharedPrefixTwoBranches(t *testing.T) {
	fb := &fakeRecurrentMoEBatchBackend{maxBatch: 1}
	model, tok := newFakeRecurrentMoEBatchTestModel(t, fb)
	model.denseDecode = &checkpointFakeBackend{fb}
	model.prefillBlockSize = 4

	generate := func(prompt []int32, c *recurrentMoEPromptCache, maxNew int) (GenerateResult, error) {
		return model.generate(
			context.Background(),
			slices.Clone(prompt),
			GenerateOptions{Tokenizer: tok, MaxNewTokens: maxNew},
			func(string) error { return nil },
			c,
			nil,
		)
	}
	generateMust := func(prompt []int32, c *recurrentMoEPromptCache, maxNew int) GenerateResult {
		res, err := generate(prompt, c, maxNew)
		if err != nil {
			t.Fatalf("generate %v: %v", prompt, err)
		}
		return res
	}

	// One warmed root, published as the shared prefix before branching.
	rootPrompt := []int32{0, 1, 2, 3, 4, 0, 1, 2}

	shared := &recurrentMoESharedPrefix{
		active:  make(chan struct{}, 1),
		members: make(chan struct{}, 2),
	}

	rootCache := &recurrentMoEPromptCache{
		limit:    4096,
		moveOnly: true,
		shared:   shared,
	}
	generateMust(rootPrompt, rootCache, 3)
	if !slices.Equal(shared.root.tokens, rootPrompt) ||
		shared.root.state.position != len(rootPrompt) {
		t.Fatalf(
			"warmed root retained=%v pos=%d, want %v pos=%d",
			shared.root.tokens,
			shared.root.state.position,
			rootPrompt,
			len(rootPrompt),
		)
	}

	defer shared.root.close()

	prompts := [2][]int32{
		append(slices.Clone(rootPrompt), 4, 3, 2),
		append(slices.Clone(rootPrompt), 1, 0, 4),
	}

	shared.suspended = 1
	if _, err := shared.resumeAt([]int32{1, 2}, 10, 0, model.prefillBlockSize); !errors.Is(err, errRecurrentMoEPrefixBusy) {
		t.Fatalf("busy miss: %v", err)
	}
	shared.suspended = 0
	var ready sync.WaitGroup
	ready.Add(2)
	var hits [2]int
	var (
		results [2]GenerateResult
		errs    [2]error
		wg      sync.WaitGroup
	)

	for i := range prompts {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()

			// Distinct per-request cache; only the warmed root is shared.
			cache := &recurrentMoEPromptCache{
				limit:    4096,
				moveOnly: true,
				shared:   shared,
			}
			defer cache.close()

			shared.members <- struct{}{}
			ready.Done()
			ready.Wait()
			shared.active <- struct{}{}

			results[i], errs[i] = generate(prompts[i], cache, 12)

			hits[i] = cache.resumed
			<-shared.active
			<-shared.members
		}(i)
	}
	wg.Wait()

	for i := range errs {
		if hits[i] != len(rootPrompt) {
			t.Fatalf("branch %d reused %d tokens", i, hits[i])
		}
		if errs[i] != nil {
			t.Fatalf("branch %d generate %v: %v", i, prompts[i], errs[i])
		}
	}
	if len(shared.active) != 0 || len(shared.members) != 0 {
		t.Fatalf(
			"shared channels not drained: active=%d members=%d",
			len(shared.active),
			len(shared.members),
		)
	}
	if !slices.Equal(shared.root.tokens, rootPrompt) ||
		shared.root.state.position != len(rootPrompt) {
		t.Fatalf(
			"shared root mutated by branches: retained=%v pos=%d, want %v pos=%d",
			shared.root.tokens,
			shared.root.state.position,
			rootPrompt,
			len(rootPrompt),
		)
	}

	// Each divergent branch must match an independent cold replay.
	for i, prompt := range prompts {
		cold := generateMust(prompt, nil, 12)
		if !slices.Equal(results[i].GeneratedTokens, cold.GeneratedTokens) {
			t.Fatalf(
				"branch %d shared-prefix %v != cold %v (prompt %v)",
				i,
				results[i].GeneratedTokens,
				cold.GeneratedTokens,
				prompt,
			)
		}
	}
}

func TestRecurrentMoESharedPrefixCloseDrainsBranches(t *testing.T) {
	active := make(chan struct{}, 1)
	members := make(chan struct{}, 2)
	members <- struct{}{} // suspended, owns no active permit
	members <- struct{}{}
	shared := &recurrentMoESharedPrefix{active: active, members: members}
	slot := &recurrentMoELMSlot{active: active, shared: shared}
	done := make(chan error, 1)
	go func() { done <- slot.close() }()
	for !slot.closed.Load() {
		runtime.Gosched()
	}
	// Shutdown must leave the turn available until all agents leave.
	select {
	case <-done:
		t.Fatal("closed while branches still admitted")
	case active <- struct{}{}:
	}
	<-active
	<-members
	<-members
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	if len(active) != 0 || len(members) != 0 {
		t.Fatal("shutdown leaked an admission or turn")
	}
	if err := slot.acquire(context.Background()); err == nil {
		t.Fatal("closed slot admitted new work")
	}
}

func TestRecurrentMoESharedPrefixCancelledTurn(t *testing.T) {
	shared := &recurrentMoESharedPrefix{active: make(chan struct{}, 1), members: make(chan struct{}, 2)}
	shared.members <- struct{}{}
	shared.members <- struct{}{}
	shared.active <- struct{}{}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := shared.yield(ctx); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled turn: %v", err)
	}
	if len(shared.active) != 1 || shared.suspended != 0 {
		t.Fatal("cancelled request lost its permit")
	}
}

func TestRecurrentMoESharedPrefixResumeAtArchiveCut(t *testing.T) {
	fb := &fakeRecurrentMoEBatchBackend{maxBatch: 1}
	model, tok := newFakeRecurrentMoEBatchTestModel(t, fb)
	model.denseDecode = &checkpointFakeBackend{fb}
	model.prefillBlockSize = 4
	model.cfg.IndexerBlock = 2

	generate := func(prompt []int32, c *recurrentMoEPromptCache, maxNew int) (GenerateResult, error) {
		return model.generate(
			context.Background(),
			slices.Clone(prompt),
			GenerateOptions{Tokenizer: tok, MaxNewTokens: maxNew},
			func(string) error { return nil },
			c,
			nil,
		)
	}
	generateMust := func(prompt []int32, c *recurrentMoEPromptCache, maxNew int) GenerateResult {
		res, err := generate(prompt, c, maxNew)
		if err != nil {
			t.Fatalf("generate %v: %v", prompt, err)
		}
		return res
	}

	// Leave a suffix long enough to recycle the slot that held the root.
	prompt := []int32{0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 4, 3, 2, 1, 0, 4, 3, 2, 1, 0, 4, 3, 2}
	shared := &recurrentMoESharedPrefix{active: make(chan struct{}, 1), members: make(chan struct{}, 2)}
	c := &recurrentMoEPromptCache{limit: 4096, moveOnly: true, shared: shared, archiveTokens: 11}
	cold := generateMust(prompt, c, 3)
	defer shared.root.close()
	if c.resumed != 0 || !slices.Equal(shared.root.tokens, prompt[:10]) || shared.root.state.position != 10 {
		t.Fatalf("wrong root %v", shared.root.tokens)
	}
	warm := generateMust(prompt, c, 3)
	if c.resumed != 10 || !slices.Equal(warm.GeneratedTokens, cold.GeneratedTokens) {
		t.Fatalf("bad replay: resumed=%d got %v want %v", c.resumed, warm.GeneratedTokens, cold.GeneratedTokens)
	}
	changed := slices.Clone(prompt)
	changed[0] ^= 1
	shared.suspended = 1
	for _, tc := range []struct {
		ids []int32
		cut int
	}{{changed, 10}, {prompt, 0}, {prompt, 12}} {
		if _, err := shared.resumeAt(tc.ids, len(prompt), tc.cut, 4); !errors.Is(err, errRecurrentMoEPrefixBusy) {
			t.Fatalf("suspended mismatch: %v", err)
		}
	}
	shared.suspended = 0
	c.archiveTokens = 0
	generateMust(prompt, c, 3)
	if c.resumed != 0 || !slices.Equal(shared.root.tokens, prompt[:20]) {
		t.Fatalf("standard cache reused unaligned root: %v", shared.root.tokens)
	}
}

func TestRecurrentMoESharedPrefixYieldCadence(t *testing.T) {
	for i := 0; i <= 40; i++ {
		for _, n := range []int{0, 1, 2, 16, 32} {
			if recurrentMoESharedYieldDue(i, n, false) != (i >= 8) {
				t.Fatalf("ordinary or streaming yield changed at %d, %d pending", i, n)
			}
		}
	}
	for _, tc := range []struct {
		pending func(int) int
		want    []int
	}{
		{func(i int) int { return 16 - i%16 }, []int{15, 31, 47, 63}},
		{func(i int) int { return 20 }, []int{32, 64}},
		{func(i int) int { return 0 }, []int{8, 16, 24, 32, 40, 48, 56, 64}},
	} {
		last := 0
		var got []int
		for i := 0; i <= 64; i++ {
			if recurrentMoESharedYieldDue(i-last, tc.pending(i), true) {
				last = i
				got = append(got, i)
			}
		}
		if !slices.Equal(got, tc.want) {
			t.Fatalf("yields %v want %v", got, tc.want)
		}
	}
}

type recurrentMoETurnFixture struct {
	*checkpointFakeSession
	saveErr, restoreErr error
	onSave              func()
	restores, releases  int
}

func (f *recurrentMoETurnFixture) CheckpointResidentTurn(prefix int) (func() error, func(), error) {
	if prefix != 3 {
		return nil, nil, errors.New("bad prefix")
	}
	if f.onSave != nil {
		f.onSave()
	}
	return func() error { f.restores++; return f.restoreErr }, func() { f.releases++ }, f.saveErr
}

func TestRecurrentMoESharedPrefixTurnRelease(t *testing.T) {
	failure := errors.New("injected")
	for _, tc := range []struct {
		name          string
		save, restore error
		cancel        bool
		want          error
		restores      int
	}{
		{"ok", nil, nil, false, nil, 1},
		{"capture failed", failure, nil, false, failure, 0},
		{"restore failed", nil, failure, false, failure, 1},
		{"cancel after capture", nil, nil, true, context.Canceled, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			cp := &recurrentMoETurnFixture{saveErr: tc.save, restoreErr: tc.restore}
			if tc.cancel {
				cp.onSave = cancel
			}
			shared := &recurrentMoESharedPrefix{active: make(chan struct{}, 1), members: make(chan struct{}, 2)}
			shared.root.device = &recurrentMoEDeviceDecode{delta: cp}
			shared.root.tokens = []int32{1, 2, 3}
			shared.active <- struct{}{}
			shared.members <- struct{}{}
			if err := shared.yield(ctx); err != nil || cp.releases != 0 {
				t.Fatal("single member checkpointed", err)
			}
			shared.members <- struct{}{}
			if err := shared.yield(ctx); !errors.Is(err, tc.want) {
				t.Fatalf("got %v want %v", err, tc.want)
			}
			if cp.restores != tc.restores || cp.releases != 1 || len(shared.active) != 1 || shared.suspended != 0 {
				t.Fatalf("turn leaked or consumed twice: restores=%d releases=%d", cp.restores, cp.releases)
			}
		})
	}
}
