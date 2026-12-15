package eosruntime

import (
	"slices"
	"strconv"

	"m31labs.dev/eos/runtime/backend"
)

type recurrentMoEPromptSnapshot struct {
	tokens []int32
	state  *RecurrentMoETextState
	logits []float32
	bytes  int
}

type recurrentMoEResidentSnapshot struct {
	// A prompt-end readout can be projected again without retaining a
	// vocabulary-sized logit vector. A partial block is retry-only.
	promptEnd bool
	exactOnly bool
	tokens    []int32
	state     *RecurrentMoETextState
	logits    []float32
	device    *recurrentMoEDeviceDecode
	capacity  int
	bytes     int
}

func (s *recurrentMoEResidentSnapshot) close() {
	if s.device != nil && s.device.delta != nil {
		_ = s.device.delta.Close()
	}
	*s = recurrentMoEResidentSnapshot{}
}

// recurrentMoEPromptCache retains the latest prompt and its last complete block
// boundary before the end, plus optional GPU-resident snapshots for multi-turn
// agent sessions. The model's serving slot owns access to the cache.
type recurrentMoEPromptCache struct {
	limit int
	// The serial serving slot exclusively owns one movable end-of-turn session.
	archiveTokens int // optional per-request split from the shared tokenizer
	moveOnly      bool
	lastShort     []int32
	shared        *recurrentMoESharedPrefix
	resumed       int
	full, prefix  recurrentMoEPromptSnapshot
	resFull       recurrentMoEResidentSnapshot
	resPrefix     recurrentMoEResidentSnapshot
}

func (c *recurrentMoEPromptCache) close() {
	if c == nil {
		return
	}
	c.resFull.close()
	c.resPrefix.close()
	c.full = recurrentMoEPromptSnapshot{}
	c.prefix = recurrentMoEPromptSnapshot{}
	c.lastShort = nil
}

func (c *recurrentMoEPromptCache) matchResident(prompt []int32, reqCap int, allowGrow bool) *recurrentMoEResidentSnapshot {
	if c == nil || c.limit <= 0 {
		return nil
	}
	var best *recurrentMoEResidentSnapshot
	for _, snap := range []*recurrentMoEResidentSnapshot{&c.resFull, &c.resPrefix} {
		n := len(snap.tokens)
		if snap.device == nil || snap.state == nil || n == 0 || n > len(prompt) {
			continue
		}
		if reqCap > snap.capacity {
			if !allowGrow {
				continue
			}
			if _, ok := snap.device.delta.(backend.RecurrentMoEGrowableKVSession); !ok {
				continue
			}
		}
		if best != nil && n <= len(best.tokens) {
			continue
		}
		if snap.exactOnly && n != len(prompt) {
			continue
		}
		if n == len(prompt) && len(snap.logits) == 0 && !snap.promptEnd {
			continue
		}
		if slices.Equal(snap.tokens, prompt[:n]) {
			best = snap
		}
	}
	return best
}

// Grow only a matching, exclusively owned GPU session. On failure takeResident
// drops the undersized allocation before the ordinary cold prefill.
func (c *recurrentMoEPromptCache) growForPrompt(m *RecurrentMoETextModel, prompt []int32, capacity int) {
	s := &c.resFull
	if capacity <= s.capacity || c.matchResident(prompt, capacity, true) != s {
		return
	}
	// matchResident requires this interface for an undersized snapshot.
	growable, ok := s.device.delta.(backend.RecurrentMoEGrowableKVSession)
	target := m.residentPrefixAllocCap(capacity, c)
	if !ok || target < capacity || m.residentSessionBytes(target) > c.limit {
		return
	}
	if err := growable.GrowKV(target); err == nil {
		// The captured buffer addresses no longer describe this session.
		s.device.dropPromptRestore()
		s.capacity, s.bytes = target, m.residentSessionBytes(target)
	}
}

// takeResident consumes the snapshot under the serial slot lock. A mismatch
// must release the old device allocation before a cold prefilling attempt.
func (c *recurrentMoEPromptCache) takeResident(prompt []int32, capacity int) *recurrentMoEResidentSnapshot {
	if c.matchResident(prompt, capacity, false) != &c.resFull {
		c.resFull.close()
		return nil
	}
	detached := c.resFull
	c.resFull = recurrentMoEResidentSnapshot{}
	if !detached.promptEnd || len(detached.tokens) != len(prompt) {
		detached.device.dropPromptRestore()
	}
	return &detached
}

// rememberResident stores a GPU-resident prompt/turn snapshot. When cloneDevice
// is false, ownership of device is transferred to the cache iff true is returned.
func (c *recurrentMoEPromptCache) rememberResident(model *RecurrentMoETextModel, tokens []int32, state *RecurrentMoETextState,
	logits []float32, device *recurrentMoEDeviceDecode, capacity, bytes int, cloneDevice bool) bool {
	if c == nil || c.limit <= 0 || device == nil || state == nil || len(tokens) == 0 || bytes <= 0 || bytes > c.limit {
		return false
	}
	if c.moveOnly {
		if cloneDevice || len(logits) != 0 {
			return false
		}
		// Retain the device even if its additional host rewind buffers
		// would exceed the budget. The next retry can save them afresh.
		if device.retryBytes > c.limit-bytes {
			device.dropPromptRestore()
		}
		bytes += device.retryBytes
		c.resFull.close()
		c.resFull = recurrentMoEResidentSnapshot{tokens: slices.Clone(tokens), state: state, device: device, capacity: capacity, bytes: bytes}
		return true
	}
	if _, ok := device.delta.(backend.RecurrentMoECloneableSession); !ok {
		return false
	}
	target, other := &c.resFull, &c.resPrefix
	if len(logits) != 0 {
		// Post-prompt snapshot with logits goes into resPrefix so resFull can
		// independently hold the end-of-turn snapshot.
		target, other = &c.resPrefix, &c.resFull
	}
	if target.device != nil && slices.Equal(target.tokens, tokens) && target.capacity >= capacity {
		return false
	}
	stored := device
	if cloneDevice {
		cloned, err := cloneDeviceDecode(device, model)
		if err != nil {
			return false
		}
		stored = cloned
	}
	target.close()
	if other.device != nil && other.bytes > c.limit-bytes {
		other.close()
	}
	*target = recurrentMoEResidentSnapshot{
		tokens:   slices.Clone(tokens),
		state:    state.clonePromptState(),
		logits:   slices.Clone(logits),
		device:   stored,
		capacity: capacity,
		bytes:    bytes,
	}
	return !cloneDevice
}

func cloneDeviceDecode(src *recurrentMoEDeviceDecode, model *RecurrentMoETextModel) (*recurrentMoEDeviceDecode, error) {
	cloneable, ok := src.delta.(backend.RecurrentMoECloneableSession)
	if !ok {
		return nil, errNotCloneable
	}
	clonedDelta, err := cloneable.Clone()
	if err != nil {
		return nil, err
	}
	dst := &recurrentMoEDeviceDecode{
		delta:       clonedDelta,
		promptMixed: src.promptMixed,
		rotary:      src.rotary,
		pleLayers:   slices.Clone(src.pleLayers),
		pleInputs:   make([][]float32, len(src.pleLayers)),
	}
	dst.linear, _ = clonedDelta.(backend.DeltaNetLayerDecodeSession)
	if src.indexed != nil {
		dst.indexed, _ = clonedDelta.(backend.IndexedAttentionDecodeSession)
	}
	if src.routed != nil {
		dst.routed, _ = clonedDelta.(backend.RecurrentMoERoutedDecodeSession)
	}
	if src.greedyReadout != nil {
		dst.greedyReadout, _ = clonedDelta.(backend.RecurrentMoEGreedyReadoutSession)
	}
	for i, layer := range dst.pleLayers {
		if model != nil && layer >= 0 && layer < len(model.layers) && model.layers[layer].ple != nil {
			dst.pleInputs[i] = make([]float32, model.layers[layer].ple.embedWidth)
		} else if i < len(src.pleInputs) {
			dst.pleInputs[i] = make([]float32, len(src.pleInputs[i]))
		}
	}
	return dst, nil
}

var errNotCloneable = recurrentMoECacheErr("device session is not cloneable")

type recurrentMoECacheErr string

func (e recurrentMoECacheErr) Error() string { return string(e) }

func (c *recurrentMoEPromptCache) match(prompt []int32, blockSize int) *recurrentMoEPromptSnapshot {
	var best *recurrentMoEPromptSnapshot
	for _, snapshot := range []*recurrentMoEPromptSnapshot{&c.full, &c.prefix} {
		n := len(snapshot.tokens)
		if snapshot.state == nil || n > len(prompt) || (best != nil && n <= len(best.tokens)) {
			continue
		}
		canResume := n == len(prompt) && len(snapshot.logits) != 0 || n < len(prompt) && n%blockSize == 0
		if canResume && slices.Equal(snapshot.tokens, prompt[:n]) {
			best = snapshot
		}
	}
	return best
}

func (c *recurrentMoEPromptCache) remember(tokens []int32, state *RecurrentMoETextState, logits []float32) {
	if c == nil || c.limit <= 0 || c.moveOnly {
		return
	}
	target, other := &c.full, &c.prefix
	if logits == nil {
		target, other = other, target
	}
	if target.state != nil && slices.Equal(target.tokens, tokens) {
		return
	}
	bytes := 4*(len(tokens)+len(logits)) + state.promptStateBytes()
	if bytes > c.limit {
		return
	}
	if other.bytes > c.limit-bytes {
		*other = recurrentMoEPromptSnapshot{}
	}
	*target = recurrentMoEPromptSnapshot{tokens: slices.Clone(tokens), state: state.clonePromptState(), logits: slices.Clone(logits), bytes: bytes}
}

func (s *RecurrentMoETextState) promptStateBytes() int {
	bytes := 0
	for _, layer := range s.layers {
		a, p := &layer.attention, &layer.ple
		bytes += 4 * (len(a.keys) + len(a.values) + len(a.indexKeys) + len(a.indexSum) + len(p.conv))
		bytes += (strconv.IntSize / 8) * len(p.tokens)
		if l := layer.linear; l != nil {
			bytes += 4 * (len(l.conv) + len(l.recurrent))
		}
	}
	return bytes
}

func (s *RecurrentMoETextState) clonePromptState() *RecurrentMoETextState {
	copyState := *s
	copyState.layers = slices.Clone(s.layers)
	for i := range copyState.layers {
		layer := &copyState.layers[i]
		if layer.linear != nil {
			linear := *layer.linear
			linear.conv = slices.Clone(linear.conv)
			linear.recurrent = slices.Clone(linear.recurrent)
			layer.linear = &linear
		}
		a, p := &layer.attention, &layer.ple
		a.keys = slices.Clone(a.keys)
		a.values = slices.Clone(a.values)
		a.indexKeys = slices.Clone(a.indexKeys)
		a.indexSum = slices.Clone(a.indexSum)
		p.tokens = slices.Clone(p.tokens)
		p.conv = slices.Clone(p.conv)
	}
	return &copyState
}
