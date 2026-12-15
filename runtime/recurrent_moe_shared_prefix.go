package eosruntime

import (
	"context"
	"errors"
	"fmt"
	"slices"
)

var errRecurrentMoEPrefixBusy = errors.New("another agent is using a different resident prefix")

type recurrentMoEBranchCheckpointer interface {
	CheckpointResidentBranch(prefix int) (func() error, error)
}

// Turn checkpoints are temporary. Unlike the reusable root, they have
// exactly one owner and are released even when a waiting caller cancels.
type recurrentMoETurnCheckpointer interface {
	CheckpointResidentTurn(prefix int) (restore func() error, release func(), err error)
}

// recurrentMoESharedPrefix is the multi-turn owner of a root resident prompt.
// Exactly one member holds active at a time; members counts joined turns.
type recurrentMoESharedPrefix struct {
	active    chan struct{}
	members   chan struct{}
	root      recurrentMoEResidentSnapshot
	suspended int
	semantic  *semanticPrefix
}

// yield suspends this member's use of the shared root so another member
// can run, then unconditionally reacquires active, restores this member's
// resident branch, and returns. It must be called with active occupied,
// and is a no-op when this is the only member.
func (s *recurrentMoESharedPrefix) yield(ctx context.Context) error {
	if len(s.members) <= 1 {
		return nil
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if s.root.device == nil || s.root.device.delta == nil {
		return fmt.Errorf("recurrentMoE: shared prefix has no resident device to checkpoint")
	}
	var restore func() error
	var err error
	switch cp := s.root.device.delta.(type) {
	case recurrentMoETurnCheckpointer:
		var release func()
		restore, release, err = cp.CheckpointResidentTurn(len(s.root.tokens))
		if release != nil {
			defer release()
		}
	case recurrentMoEBranchCheckpointer:
		restore, err = cp.CheckpointResidentBranch(len(s.root.tokens))
	default:
		return fmt.Errorf("recurrentMoE: resident device does not support branch checkpointing")
	}
	if err != nil {
		return err
	}

	s.suspended++
	<-s.active

	// Reacquire unconditionally: even if ctx is cancelled while suspended,
	// active must be retaken before restoring our branch over the root and
	// before returning, or the channel semaphore would be left empty.
	s.active <- struct{}{}
	s.suspended--
	if err := ctx.Err(); err != nil {
		return err
	}
	return restore()
}

// resumeAt returns an independent clone of the shared root when prompt has
// the root tokens as a prefix. On a miss it closes the root and returns
// (nil, nil) so the caller performs a fresh prefill, unless a member is
// currently suspended on the root, in which case it returns
// errRecurrentMoEPrefixBusy without touching the root.
func (s *recurrentMoESharedPrefix) resumeAt(prompt []int32, capacity, archiveCut, block int) (*recurrentMoEResidentSnapshot, error) {
	n := len(s.root.tokens)
	// A boundary has no logits. Leave at least one token to compute them.
	aligned := n%max(1, block) == 0
	if archiveCut > 0 {
		aligned = n == archiveCut
	}
	hit := aligned && n > 0 && n < len(prompt) && capacity <= s.root.capacity && slices.Equal(s.root.tokens, prompt[:n])
	if !hit {
		if s.suspended > 0 {
			return nil, errRecurrentMoEPrefixBusy
		}
		s.root.close()
		s.semantic = nil
		return nil, nil
	}

	if err := s.root.device.promptRestore(); err != nil {
		if s.suspended == 0 {
			s.root.close()
			s.semantic = nil
		}
		return nil, err
	}
	clone := s.root
	clone.state = s.root.state.clonePromptState()
	return &clone, nil
}

// In a non-streaming semantic block, queued tokens cost no GPU work until
// the last one. Avoid a branch round trip in the middle of such a block,
// but cap the delay even if the queue keeps refilling.
func recurrentMoESharedYieldDue(elapsed, pending int, coalesce bool) bool {
	return elapsed >= 8 && (!coalesce || pending <= 1 || elapsed >= 32)
}
