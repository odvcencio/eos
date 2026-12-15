package eosruntime

import (
	"errors"
	"slices"
	"testing"
)

// Encode each input ID in the first embedding coordinate so a rollback
// test can check the exact inputs left in the decoder, not just its cursor.
type loopedBlockMock struct {
	*loopedMoEFastMockExecutor
	promptLen, calls, rewinds int
	tokens, script            []int
	decline                   bool
	verifyErr, rewindErr      error
}

func (m *loopedBlockMock) PrefillLoopedTokenGPU(row []float32, _ int) error {
	m.tokens = append(m.tokens, int(row[0]))
	return nil
}

func (m *loopedBlockMock) DecodeGreedyLoopedTokenGPU(row []float32, _ int) (int32, error) {
	m.tokens = append(m.tokens, int(row[0]))
	idx := len(m.tokens) - m.promptLen
	if idx > 0 && int(row[0]) != m.script[idx-1] {
		// A speculative row after a mismatch must never be published.
		return 188, nil
	}
	return int32(m.script[idx]), nil
}

func (m *loopedBlockMock) VerifyLoopedDraftGPU(rows [][]float32, next []int32) (func() error, error) {
	m.calls++
	if m.decline || m.verifyErr != nil {
		return nil, m.verifyErr
	}
	before := len(m.tokens)
	for i, row := range rows {
		next[i], _ = m.DecodeGreedyLoopedTokenGPU(row, 0)
	}
	return func() error {
		m.rewinds++
		m.tokens = m.tokens[:before]
		return m.rewindErr
	}, nil
}

func newLoopedBlockFixture(t *testing.T, prompt, script []int) (*LoopedMoEDecoder, *loopedBlockMock) {
	t.Helper()
	base := &loopedMoEFastMockExecutor{}
	dec, _, _ := buildLoopedMoEFastTestFixture(t, base)
	mock := &loopedBlockMock{loopedMoEFastMockExecutor: base, promptLen: len(prompt), script: script}
	for id, row := range dec.embedCache {
		row[0] = float32(id)
	}
	dec.deviceExec = mock
	return dec, mock
}

func TestLoopedVerifyBlock(t *testing.T) {
	stopErr := errors.New("stream disconnected")
	prompt := []int{10, 11, 12, 13, 14, 15}
	for _, tc := range []struct {
		name                string
		script              []int
		stop, calls, rewind int
		wantErr             error
	}{
		{"disabled", []int{10, 11, 12, 13, 14}, 0, 0, 0, nil},
		{"declined", []int{10, 11, 12, 13, 14}, 0, 1, 0, nil},
		{"accepted", []int{10, 11, 12, 13, 14}, 0, 1, 0, nil},
		{"first mismatch", []int{10, 40, 41, 42, 43}, 0, 1, 1, nil},
		{"middle mismatch", []int{10, 11, 40, 41, 42}, 0, 1, 1, nil},
		{"last mismatch", []int{10, 11, 12, 13, 40}, 0, 1, 0, nil},
		{"second block", []int{10, 11, 12, 13, 14, 10, 11, 12, 13, 14}, 0, 2, 0, nil},
		{"stop", []int{10, 11, 12, 13, 14}, 3, 1, 1, nil},
		{"disconnect", []int{10, 11, 12, 13, 14}, 2, 1, 1, stopErr},
		{"eos", []int{10, 11, 12, 13, 14}, 3, 1, 1, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("EOS_LOOPED_VERIFY_BLOCK", "1")
			if tc.name == "disabled" {
				t.Setenv("EOS_LOOPED_VERIFY_BLOCK", "0")
			}
			dec, mock := newLoopedBlockFixture(t, prompt, tc.script)
			mock.decline = tc.name == "declined"
			var eos, emitted []int
			if tc.name == "eos" {
				eos = []int{12}
			}
			state := dec.NewState()
			got, _, err := dec.generateSpeculative(state, prompt, len(tc.script), eos, LoopedSpeculativeConfig{EnablePromptLookup: true}, func(tok int) (bool, error) {
				emitted = append(emitted, tok)
				if len(emitted) == tc.stop && tc.name != "eos" {
					return true, tc.wantErr
				}
				return false, nil
			})
			want := tc.script
			if tc.stop != 0 {
				want = want[:tc.stop]
			}
			if !errors.Is(err, tc.wantErr) || !slices.Equal(got, want) || !slices.Equal(emitted, want) {
				t.Fatalf("got %v, stream %v, err %v, want %v", got, emitted, err, want)
			}
			processed := append(slices.Clone(prompt), want[:len(want)-1]...)
			if !slices.Equal(mock.tokens, processed) || state.pos != len(processed) || mock.calls != tc.calls || mock.rewinds != tc.rewind {
				t.Fatalf("device tokens %v, position %d, blocks %d, rewinds %d", mock.tokens, state.pos, mock.calls, mock.rewinds)
			}
		})
	}
}

func TestLoopedVerifyBlockErrors(t *testing.T) {
	t.Setenv("EOS_LOOPED_VERIFY_BLOCK", "1")
	failure := errors.New("block failed")
	prompt := []int{10, 11, 12, 13, 14, 15}
	for _, problem := range []string{"verify", "rewind", "invalid choice"} {
		t.Run(problem, func(t *testing.T) {
			dec, mock := newLoopedBlockFixture(t, prompt, []int{10, 25, 26, 27, 28})
			want := []int{10}
			switch problem {
			case "verify":
				mock.verifyErr = failure
			case "rewind":
				mock.rewindErr = failure
				want = append(want, 25)
			case "invalid choice":
				mock.script[1] = -1
			}
			var emitted []int
			_, _, err := dec.generateSpeculative(dec.NewState(), prompt, 5, nil, LoopedSpeculativeConfig{EnablePromptLookup: true}, func(tok int) (bool, error) {
				emitted = append(emitted, tok)
				return false, nil
			})
			if err == nil || (problem != "invalid choice" && !errors.Is(err, failure)) || !slices.Equal(emitted, want) {
				t.Fatalf("err %v, emitted %v, want %v", err, emitted, want)
			}
		})
	}
}
