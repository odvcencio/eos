package neutts

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"

	eosruntime "m31labs.dev/eos/runtime"
)

// Bump the format when the native prefill math or snapshot layout changes.
const prefillMagic = "EOSPAKV\x01"

type cuePrefill struct {
	kv     *eosruntime.DecoderKVCache
	logits []float32
}

type airPrefill struct {
	cues    map[string]cuePrefill
	scratch *eosruntime.DecoderKVCache // Used only while holding admission.
	stats   PrefillCacheStats
}

type PrefillCacheStats struct {
	Entries int
	Bytes   int64
	Source  string
}

func (a *Air) PrefillCacheStats() PrefillCacheStats {
	if a.prefill == nil {
		return PrefillCacheStats{Source: "off"}
	}
	return a.prefill.stats
}

// WithPrefillCache returns a speech engine with every cue prefilled. The
// original engine stays usable while the new cache is prepared.
func (a *Air) WithPrefillCache(ctx context.Context, path string) (*Air, error) {
	var (
		cues   map[string]cuePrefill
		source string
	)
	file, err := os.Open(path)
	switch {
	case err == nil:
		defer file.Close()
		cues, err = a.readPrefills(ctx, file)
		source = "loaded"
	case errors.Is(err, os.ErrNotExist):
		cues, err = a.buildPrefills(ctx, path)
		source = "built"
	}
	if err != nil {
		return nil, fmt.Errorf("prepare NeuTTS prompt cache %q: %w", path, err)
	}
	maxLen := 0
	for _, line := range a.voice.Lines {
		maxLen = max(maxLen, len(line.Prompt)+a.generationLimit(line))
	}
	scratch, err := a.newDenseCache(maxLen)
	if err != nil {
		return nil, err
	}
	ready := *a
	ready.prefill = &airPrefill{
		cues: cues, scratch: scratch,
		stats: PrefillCacheStats{Entries: len(cues), Bytes: a.prefillPayloadBytes(), Source: source},
	}
	return &ready, nil
}

func (a *Air) newDenseCache(positions int) (*eosruntime.DecoderKVCache, error) {
	return a.model.NewKVCache(eosruntime.KVCacheModeDense, 0, positions)
}

func (a *Air) prefillPayloadBytes() int64 {
	cfg := a.model.Config
	stride := int64(cfg.LogicalLayers()) * int64(cfg.NumKeyValueHeads) * int64(cfg.HeadDim) * 2
	var floats int64
	for _, line := range a.voice.Lines {
		floats += int64(cfg.VocabSize) + int64(len(line.Prompt))*stride
	}
	return floats * 4
}

func (a *Air) prefillHeader() []byte {
	return append([]byte(prefillMagic), a.prefillIdentity[:]...)
}

func (a *Air) readPrefills(ctx context.Context, file *os.File) (map[string]cuePrefill, error) {
	info, err := file.Stat()
	if err != nil {
		return nil, err
	}
	header := a.prefillHeader()
	actual := make([]byte, len(header))
	if _, err := io.ReadFull(file, actual); err != nil {
		return nil, err
	}
	if string(actual) != string(header) {
		return nil, fmt.Errorf("format, model, voice pack, adapter or CPU backend differs")
	}
	if want := int64(len(header)+sha256.Size) + a.prefillPayloadBytes(); info.Size() != want {
		return nil, fmt.Errorf("cache has %d bytes, want %d", info.Size(), want)
	}
	digest := sha256.New()
	src := io.TeeReader(file, digest)
	cues := make(map[string]cuePrefill, len(a.voice.Lines))
	for _, line := range a.voice.Lines {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		cache, err := a.newDenseCache(len(line.Prompt))
		if err != nil {
			return nil, err
		}
		logits := make([]float32, a.model.Config.VocabSize)
		if err := binary.Read(src, binary.LittleEndian, logits); err != nil {
			return nil, fmt.Errorf("read %s logits: %w", line.ID, err)
		}
		stride := cache.NumKVHeads() * cache.HeadDim()
		keys := make([]float32, len(line.Prompt)*stride)
		values := make([]float32, len(keys))
		for layer := range cache.NumLayers() {
			if err := binary.Read(src, binary.LittleEndian, keys); err != nil {
				return nil, fmt.Errorf("read %s layer %d keys: %w", line.ID, layer, err)
			}
			if err := binary.Read(src, binary.LittleEndian, values); err != nil {
				return nil, fmt.Errorf("read %s layer %d values: %w", line.ID, layer, err)
			}
			for i := 0; i < len(keys); i += stride {
				if err := cache.Append(layer, keys[i:i+stride], values[i:i+stride]); err != nil {
					return nil, err
				}
			}
		}
		cues[line.ID] = cuePrefill{kv: cache, logits: logits}
	}
	var stored [sha256.Size]byte
	if _, err := io.ReadFull(file, stored[:]); err != nil {
		return nil, err
	}
	if string(stored[:]) != string(digest.Sum(nil)) {
		return nil, fmt.Errorf("cache payload checksum differs")
	}
	return cues, nil
}

func (a *Air) buildPrefills(ctx context.Context, path string) (map[string]cuePrefill, error) {
	file, err := os.CreateTemp(filepath.Dir(path), "."+filepath.Base(path)+"-*")
	if err != nil {
		return nil, err
	}
	defer os.Remove(file.Name())
	defer file.Close()
	if _, err := file.Write(a.prefillHeader()); err != nil {
		return nil, err
	}
	digest := sha256.New()
	dst := io.MultiWriter(file, digest)
	prefix := commonVoicePrefix(a.voice.Lines)
	var shared cuePrefill
	if len(prefix) > 0 {
		shared.kv, err = a.newDenseCache(len(prefix))
		if err != nil {
			return nil, err
		}
		defer shared.kv.Close()
		shared.logits, err = a.model.Prefill(prefix, shared.kv)
		if err != nil {
			return nil, err
		}
	}
	cues := make(map[string]cuePrefill, len(a.voice.Lines))
	for _, line := range a.voice.Lines {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		kv, err := a.newDenseCache(len(line.Prompt))
		if err != nil {
			return nil, err
		}
		if shared.kv != nil {
			if err := kv.CopyDensePrefixFrom(shared.kv); err != nil {
				return nil, err
			}
		}
		cue := cuePrefill{kv: kv, logits: shared.logits}
		if len(line.Prompt) > len(prefix) {
			cue.logits, err = a.model.Prefill(line.Prompt[len(prefix):], kv)
			if err != nil {
				return nil, fmt.Errorf("prefill %s: %w", line.ID, err)
			}
		}
		if err := writeCuePrefill(dst, cue); err != nil {
			return nil, fmt.Errorf("write cached %s: %w", line.ID, err)
		}
		cues[line.ID] = cue
	}
	if _, err := file.Write(digest.Sum(nil)); err != nil {
		return nil, err
	}
	if err := file.Sync(); err != nil {
		return nil, err
	}
	if err := file.Close(); err != nil {
		return nil, err
	}
	if err := os.Rename(file.Name(), path); err != nil {
		return nil, err
	}
	return cues, nil
}

func writeCuePrefill(dst io.Writer, cue cuePrefill) error {
	if err := binary.Write(dst, binary.LittleEndian, cue.logits); err != nil {
		return err
	}
	for layer := range cue.kv.NumLayers() {
		keys, values, _, err := cue.kv.ReadLayer(layer)
		if err != nil {
			return err
		}
		if err := binary.Write(dst, binary.LittleEndian, keys); err != nil {
			return err
		}
		if err := binary.Write(dst, binary.LittleEndian, values); err != nil {
			return err
		}
	}
	return nil
}

func commonVoicePrefix(lines []Line) []int32 {
	prefix := lines[0].Prompt
	for _, line := range lines[1:] {
		n := min(len(prefix), len(line.Prompt))
		for i := range n {
			if prefix[i] != line.Prompt[i] {
				n = i
				break
			}
		}
		prefix = prefix[:n]
	}
	return prefix
}
