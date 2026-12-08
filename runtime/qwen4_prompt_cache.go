package eosruntime

import (
	"slices"
	"strconv"

	"m31labs.dev/eos/runtime/backend"
)

type qwen4PromptSnapshot struct {
	tokens []int32
	state  *Qwen4TextState
	logits []float32
	bytes  int
}

type qwen4ResidentSnapshot struct {
	tokens   []int32
	state    *Qwen4TextState
	logits   []float32
	device   *qwen4DeviceDecode
	capacity int
	bytes    int
}

func (s *qwen4ResidentSnapshot) close() {
	if s.device != nil && s.device.delta != nil {
		_ = s.device.delta.Close()
	}
	*s = qwen4ResidentSnapshot{}
}

// qwen4PromptCache retains the latest prompt and its last complete block
// boundary before the end, plus optional GPU-resident snapshots for multi-turn
// agent sessions. The model's serving slot owns access to the cache.
type qwen4PromptCache struct {
	limit          int
	full, prefix   qwen4PromptSnapshot
	resFull        qwen4ResidentSnapshot
	resPrefix      qwen4ResidentSnapshot
}

func (c *qwen4PromptCache) close() {
	if c == nil {
		return
	}
	c.resFull.close()
	c.resPrefix.close()
	c.full = qwen4PromptSnapshot{}
	c.prefix = qwen4PromptSnapshot{}
}

func (c *qwen4PromptCache) matchResident(prompt []int32, reqCap int, allowGrow bool) *qwen4ResidentSnapshot {
	if c == nil || c.limit <= 0 {
		return nil
	}
	var best *qwen4ResidentSnapshot
	for _, snap := range []*qwen4ResidentSnapshot{&c.resFull, &c.resPrefix} {
		n := len(snap.tokens)
		if snap.device == nil || snap.state == nil || n == 0 || n > len(prompt) {
			continue
		}
		if reqCap > snap.capacity {
			if !allowGrow {
				continue
			}
			if _, ok := snap.device.delta.(backend.Qwen4GrowableKVSession); !ok {
				continue
			}
		}
		if best != nil && n <= len(best.tokens) {
			continue
		}
		if n == len(prompt) && len(snap.logits) == 0 {
			continue
		}
		if slices.Equal(snap.tokens, prompt[:n]) {
			best = snap
		}
	}
	return best
}

// rememberResident stores a GPU-resident prompt/turn snapshot. When cloneDevice
// is false, ownership of device is transferred to the cache iff true is returned.
func (c *qwen4PromptCache) rememberResident(model *Qwen4TextModel, tokens []int32, state *Qwen4TextState,
	logits []float32, device *qwen4DeviceDecode, capacity, bytes int, cloneDevice bool) bool {
	if c == nil || c.limit <= 0 || device == nil || state == nil || len(tokens) == 0 || bytes <= 0 || bytes > c.limit {
		return false
	}
	if _, ok := device.delta.(backend.Qwen4CloneableSession); !ok {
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
	*target = qwen4ResidentSnapshot{
		tokens:   slices.Clone(tokens),
		state:    state.clonePromptState(),
		logits:   slices.Clone(logits),
		device:   stored,
		capacity: capacity,
		bytes:    bytes,
	}
	return !cloneDevice
}

func cloneDeviceDecode(src *qwen4DeviceDecode, model *Qwen4TextModel) (*qwen4DeviceDecode, error) {
	cloneable, ok := src.delta.(backend.Qwen4CloneableSession)
	if !ok {
		return nil, errNotCloneable
	}
	clonedDelta, err := cloneable.Clone()
	if err != nil {
		return nil, err
	}
	dst := &qwen4DeviceDecode{
		delta:     clonedDelta,
		rotary:    src.rotary,
		pleLayers: slices.Clone(src.pleLayers),
		pleInputs: make([][]float32, len(src.pleLayers)),
	}
	dst.linear, _ = clonedDelta.(backend.DeltaNetLayerDecodeSession)
	if src.indexed != nil {
		dst.indexed, _ = clonedDelta.(backend.IndexedAttentionDecodeSession)
	}
	if src.routed != nil {
		dst.routed, _ = clonedDelta.(backend.Qwen4RoutedDecodeSession)
	}
	if src.greedyReadout != nil {
		dst.greedyReadout, _ = clonedDelta.(backend.Qwen4GreedyReadoutSession)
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

var errNotCloneable = qwen4CacheErr("device session is not cloneable")

type qwen4CacheErr string

func (e qwen4CacheErr) Error() string { return string(e) }

func (c *qwen4PromptCache) match(prompt []int32, blockSize int) *qwen4PromptSnapshot {
	var best *qwen4PromptSnapshot
	for _, snapshot := range []*qwen4PromptSnapshot{&c.full, &c.prefix} {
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

func (c *qwen4PromptCache) remember(tokens []int32, state *Qwen4TextState, logits []float32) {
	if c == nil || c.limit <= 0 {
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
		*other = qwen4PromptSnapshot{}
	}
	*target = qwen4PromptSnapshot{tokens: slices.Clone(tokens), state: state.clonePromptState(), logits: slices.Clone(logits), bytes: bytes}
}

func (s *Qwen4TextState) promptStateBytes() int {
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

func (s *Qwen4TextState) clonePromptState() *Qwen4TextState {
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
