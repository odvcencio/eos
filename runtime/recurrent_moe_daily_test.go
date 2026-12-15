package eosruntime

import (
	"context"
	"errors"
	"math/rand"
	"slices"
	"testing"
)

// Count vocabulary transfers independently of the device's scalar readout.
type countingMoEHead struct {
	*fakeRecurrentMoEBatchVocabHead
	full, greedy int
}

func (h *countingMoEHead) ForwardVocabHead(dst, mixed []float32) error {
	h.full++
	return h.fakeRecurrentMoEBatchVocabHead.ForwardVocabHead(dst, mixed)
}
func (h *countingMoEHead) ForwardGreedyVocabHead(mixed []float32) (int32, error) {
	h.greedy++
	return h.fakeRecurrentMoEBatchVocabHead.ForwardGreedyVocabHead(mixed)
}

func TestRecurrentMoEDailyReadoutAndRetries(t *testing.T) {
	fb := &fakeRecurrentMoEBatchBackend{maxBatch: 1}
	model, tok := newFakeRecurrentMoEBatchTestModel(t, fb)
	model.denseDecode = &checkpointFakeBackend{fb}
	model.prefillBlockSize = 4
	head := &countingMoEHead{fakeRecurrentMoEBatchVocabHead: model.vocabHead.(*fakeRecurrentMoEBatchVocabHead)}
	model.vocabHead = head
	cache := &recurrentMoEPromptCache{limit: 4096, moveOnly: true}
	defer cache.close()
	call := func(prompt []int32, c *recurrentMoEPromptCache, temp float64) []int32 {
		t.Helper()
		res, err := model.generate(context.Background(), prompt, GenerateOptions{Tokenizer: tok, Temperature: temp, Seed: 7, MaxNewTokens: 3}, nil, c, nil)
		if err != nil {
			t.Fatal(err)
		}
		return res.GeneratedTokens
	}
	a := []int32{1, 2, 3}
	first := call(a, cache, 0)
	if cache.resFull.device != nil || head.full != 0 || head.greedy == 0 {
		t.Fatalf("unexpected snapshot %t or readout %+v", cache.resFull.device != nil, head)
	}
	second := call(a, cache, 0)
	if !cache.resFull.exactOnly || !slices.Equal(first, second) {
		t.Fatalf("short retry %v vs %v", first, second)
	}
	session := cache.resFull.device.delta.(*checkpointFakeSession)
	var blocks int
	fb.onResidentPrefill = func(int, int) { blocks++ }
	third := call(a, cache, 0)
	if cache.resumed != 3 || blocks != 0 || !slices.Equal(first, third) {
		t.Fatalf("resumed=%d blocks=%d ids=%v", cache.resumed, blocks, third)
	}
	sampled := call(a, cache, .8)
	if cache.resumed != 3 || head.full == 0 || blocks != 0 {
		t.Fatal("sampling did not reproject the cached prompt")
	}
	if replay := call(a, nil, .8); !slices.Equal(sampled, replay) {
		t.Fatalf("warm sample %v cold %v", sampled, replay)
	}
	if session.saves != 1 || session.restores != 3 {
		t.Fatalf("short retried prompt saved %d times and restored %d times", session.saves, session.restores)
	}
	for _, tc := range []struct {
		ids []int32
		hit int
	}{
		{[]int32{1, 2, 3, 4}, 0}, // A partial block must not be extended.
		{[]int32{1, 2, 3, 4}, 4},
		{[]int32{1, 2, 3, 4, 1, 0}, 4},
		{[]int32{1, 2, 3, 4}, 0}, // Earlier boundary lacks a final readout.
		{[]int32{1, 0, 3, 4}, 0},
	} {
		got := call(tc.ids, cache, 0)
		if cache.resumed != tc.hit {
			t.Fatalf("prompt %v hit %d, want %d", tc.ids, cache.resumed, tc.hit)
		}
		if want := call(tc.ids, nil, 0); !slices.Equal(got, want) {
			t.Fatalf("prompt %v warm %v cold %v", tc.ids, got, want)
		}
	}
	cache.close()
	if fb.openSessions != 0 || cache.lastShort != nil {
		t.Fatal("continuation survived close")
	}
}

func TestRecurrentMoERetryCheckpointOwnership(t *testing.T) {
	for _, tc := range []struct {
		name          string
		budget, saves int
	}{
		{"retained", 65, 1},
		{"only device fits", 64, 3},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fb := &fakeRecurrentMoEBatchBackend{maxBatch: 1}
			model, tok := newFakeRecurrentMoEBatchTestModel(t, fb)
			model.denseDecode = &checkpointFakeBackend{fb}
			model.prefillBlockSize = 4
			cache := &recurrentMoEPromptCache{limit: tc.budget, moveOnly: true}
			defer cache.close()
			prompt := []int32{1, 2, 3, 4}
			call := func(ids []int32) ([]int32, error) {
				r, err := model.generate(context.Background(), ids, GenerateOptions{Tokenizer: tok, MaxNewTokens: 3}, nil, cache, nil)
				return r.GeneratedTokens, err
			}
			var first []int32
			for i := 0; i < 3; i++ {
				got, err := call(prompt)
				if err != nil || (i > 0 && (!slices.Equal(first, got) || cache.resumed != len(prompt))) {
					t.Fatalf("retry %d tokens=%v hit=%d err=%v", i, got, cache.resumed, err)
				}
				first = got
			}
			s := &cache.resFull
			session := s.device.delta.(*checkpointFakeSession)
			if session.saves != tc.saves || session.restores != 3 || s.bytes > cache.limit ||
				s.bytes != model.residentSessionBytes(s.capacity)+s.device.retryBytes {
				t.Fatalf("saves=%d restores=%d bytes=%d buffers=%d", session.saves, session.restores, s.bytes, s.device.retryBytes)
			}
			if _, err := call([]int32{1, 2, 3, 4, 0, 1}); err != nil || cache.resumed != 4 {
				t.Fatalf("advance hit=%d err=%v", cache.resumed, err)
			}
			if s.device.promptRestore != nil || s.device.retryBytes != 0 || session.saves != tc.saves+1 {
				t.Fatal("extension retained the old retry checkpoint")
			}
			if _, err := call([]int32{0, 1, 2, 3}); err != nil || cache.resumed != 0 || !session.closed {
				t.Fatalf("divergent prompt hit=%d err=%v closed=%t", cache.resumed, err, session.closed)
			}
			if tc.saves == 1 {
				failure := errors.New("injected rewind failure")
				s.device.promptRestore = func() error { return failure }
				if _, err := call([]int32{0, 1, 2, 3}); !errors.Is(err, failure) || s.device != nil || fb.openSessions != 0 {
					t.Fatalf("failed restore left session alive: err=%v open=%d", err, fb.openSessions)
				}
			}
		})
	}
}

type growableMoESession struct {
	fakeResidentCloneSession
	capacity int
	fail     bool
}

func (s *growableMoESession) KVCapacity() int { return s.capacity }

func (s *growableMoESession) GrowKV(n int) error {
	if s.fail {
		return errors.New("no space")
	}
	s.capacity = n
	return nil
}

func TestRecurrentMoEGrowContinuation(t *testing.T) {
	m := &RecurrentMoETextModel{cfg: RecurrentMoETextConfig{MaxPositions: 64, HiddenSize: 1, KVHeads: 1, HeadWidth: 1}}
	for _, tc := range []struct {
		name                      string
		exact, fail, diverge, hit bool
	}{
		{name: "grow", hit: true},
		{name: "larger retry", exact: true, hit: true},
		{name: "failed", fail: true},
		{name: "diverge", diverge: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := &recurrentMoEPromptCache{moveOnly: true, limit: 1024}
			s := &growableMoESession{fail: tc.fail}
			dev := &recurrentMoEDeviceDecode{delta: s, retryBytes: 64, promptRestore: func() error { return errors.New("stale checkpoint") }}
			c.resFull = recurrentMoEResidentSnapshot{device: dev, state: &RecurrentMoETextState{position: 2}, tokens: []int32{1, 2}, capacity: 4, promptEnd: true}
			input := []int32{1, 2}
			if !tc.exact {
				input = append(input, 3)
			}
			if tc.diverge {
				input[0] = 4
			}
			c.growForPrompt(m, input, 8)
			hit := c.takeResident(input, 8)
			if (hit != nil) != tc.hit || s.closed == tc.hit || s.clones != 0 || tc.diverge && s.capacity != 0 {
				t.Fatalf("hit=%v session=%+v", hit != nil, s)
			}
			if hit != nil {
				if hit.capacity != s.capacity || s.capacity < 8 {
					t.Fatalf("bad growth %d", s.capacity)
				}
				if hit.device.promptRestore != nil || hit.device.retryBytes != 0 {
					t.Fatal("KV growth retained an old allocation's prompt checkpoint")
				}
				hit.close()
			}
		})
	}
}

func TestAetherIndexedGrammarMatchesScan(t *testing.T) {
	tok := buildLoopedServeTestTokenizer(t)
	index := indexMoEGrammarVocab(tok)
	fast := *tok
	fast.grammarVocab = func() *moeGrammarVocab { return index }
	rng := rand.New(rand.NewSource(63))
	for _, pattern := range []string{`\{"value":"(yes|no)"\}`, `(héllo€|héros|🌍)[0-9]{2}`, `[あ-お]{2}`, `(one|two|four)`} {
		for trial := 0; trial < 20; trial++ {
			scan, err := newRecurrentMoEGrammar(pattern)
			if err != nil {
				t.Fatal(err)
			}
			indexed := scan.fork()
			for step := 0; step < 30 && !scan.complete; step++ {
				logits := make([]float32, tok.VocabSize()+3)
				for i := range logits {
					logits[i] = float32(rng.Intn(4))
				}
				logits[len(logits)-1] = 30 // Force a masked first choice.
				stop := []int32{int32(rng.Intn(255))}
				want, e1 := scan.pick(logits, tok, -1, stop)
				got, e2 := indexed.pick(logits, &fast, -1, stop)
				if (e1 == nil) != (e2 == nil) || want != got || scan.complete != indexed.complete || !slices.Equal(scan.pending, indexed.pending) {
					t.Fatalf("%q at %d: scan %v %v indexed %v %v", pattern, step, want, e1, got, e2)
				}
				if e1 != nil {
					break
				}
			}
		}
	}
}
