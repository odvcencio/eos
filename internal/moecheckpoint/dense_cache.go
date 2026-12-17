package moecheckpoint

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"

	eos "m31labs.dev/eos/runtime"
)

const (
	denseCacheManifestName = "dense-cache.json"
	denseCacheDataName     = "dense-weights.q4g64"
	denseCacheVersion      = 1
)

type denseCacheManifest struct {
	Version     int                        `json:"version"`
	QuantFormat string                     `json:"quant_format"`
	GroupSize   int                        `json:"group_size"`
	Entries     map[string]denseCacheEntry `json:"entries"`
}

type denseCacheEntry struct {
	Rows       int   `json:"rows"`
	Cols       int   `json:"cols"`
	Offset     int64 `json:"offset"`
	Q4Bytes    int64 `json:"q4_bytes"`
	ScaleBytes int64 `json:"scale_bytes"`
}

func (s *Source) denseCacheManifestPath() string {
	return filepath.Join(s.Dir, denseCacheManifestName)
}

func (s *Source) denseCacheDataPath() string {
	return filepath.Join(s.Dir, denseCacheDataName)
}

func denseQ4ShapeBytes(rows, cols int) (q4Bytes, scaleBytes int64, ok bool) {
	if rows <= 0 || cols <= 0 || cols%eos.DefaultQ4GroupSize != 0 {
		return 0, 0, false
	}
	groupsPerRow := cols / eos.DefaultQ4GroupSize
	return int64(rows) * int64((cols+1)/2), int64(rows) * int64(groupsPerRow) * 4, true
}

func (s *Source) loadDenseCache() (denseCacheManifest, bool, error) {
	var manifest denseCacheManifest
	if s == nil || s.Dir == "" {
		return manifest, false, nil
	}
	data, err := os.ReadFile(s.denseCacheManifestPath())
	if errors.Is(err, os.ErrNotExist) {
		return manifest, false, nil
	}
	if err != nil {
		return manifest, false, err
	}
	if err := json.Unmarshal(data, &manifest); err != nil {
		return manifest, false, fmt.Errorf("parse dense Q4 cache manifest: %w", err)
	}
	if manifest.Version != denseCacheVersion || manifest.QuantFormat != string(eos.WeightFormatQ4) || manifest.GroupSize != eos.DefaultQ4GroupSize {
		return manifest, false, fmt.Errorf("unsupported dense Q4 cache manifest")
	}
	if manifest.Entries == nil {
		manifest.Entries = map[string]denseCacheEntry{}
	}
	info, err := os.Stat(s.denseCacheDataPath())
	if errors.Is(err, os.ErrNotExist) {
		return manifest, false, nil
	}
	if err != nil {
		return manifest, false, err
	}
	if !info.Mode().IsRegular() {
		return manifest, false, fmt.Errorf("dense Q4 cache data is not a regular file")
	}
	for name, entry := range manifest.Entries {
		q4Want, scaleWant, ok := denseQ4ShapeBytes(entry.Rows, entry.Cols)
		if !ok || entry.Offset < 0 || entry.Q4Bytes != q4Want || entry.ScaleBytes != scaleWant ||
			entry.Offset > info.Size() || entry.Q4Bytes > info.Size()-entry.Offset ||
			entry.ScaleBytes > info.Size()-entry.Offset-entry.Q4Bytes {
			return manifest, false, fmt.Errorf("invalid dense Q4 cache entry for %q", name)
		}
	}
	return manifest, true, nil
}

// Reports whether dense Q4 cache exists.
func (s *Source) HasDenseQ4Cache() bool {
	manifest, found, err := s.loadDenseCache()
	return err == nil && found && len(manifest.Entries) > 0
}

// Builds persistent dense Q4 cache.
func (s *Source) BuildDenseQ4Cache(spans ...[]tensorSpan) error {
	if s == nil {
		return fmt.Errorf("nil source")
	}
	if s.Dir == "" {
		return fmt.Errorf("empty checkpoint directory")
	}
	var list []tensorSpan
	if len(spans) > 0 {
		for _, group := range spans {
			list = append(list, group...)
		}
	} else {
		work, err := s.pending(PrepareOptions{DenseOnly: true})
		if err != nil {
			return err
		}
		list = work.allDense
	}
	filtered := make([]tensorSpan, 0, len(list))
	seen := make(map[string]bool, len(list))
	for _, span := range list {
		if len(span.shape) != 2 {
			continue
		}
		if strings.HasSuffix(span.name, "embed.weight") || strings.HasSuffix(span.name, "embed_tokens.weight") {
			continue
		}
		rows, cols := int(span.shape[0]), int(span.shape[1])
		if rows <= 0 || cols <= 0 || cols%eos.DefaultQ4GroupSize != 0 {
			continue
		}
		switch strings.ToUpper(span.dtype) {
		case "BF16", "F16", "FP16", "F32", "FP32":
		default:
			continue
		}
		if seen[span.name] {
			continue
		}
		seen[span.name] = true
		filtered = append(filtered, span)
	}
	if len(filtered) == 0 {
		for _, path := range []string{s.denseCacheDataPath(), s.denseCacheManifestPath()} {
			if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
				return err
			}
		}
		return nil
	}
	if err := os.MkdirAll(s.Dir, 0o755); err != nil {
		return err
	}
	type converted struct {
		q4     []byte
		scales []float32
		err    error
	}
	results := make([]converted, len(filtered))
	workers := min(runtime.GOMAXPROCS(0), len(filtered))
	var wg sync.WaitGroup
	wg.Add(workers)
	for worker := 0; worker < workers; worker++ {
		go func(worker int) {
			defer wg.Done()
			for idx := worker; idx < len(filtered); idx += workers {
				span := filtered[idx]
				if err := s.ctxCheck(); err != nil {
					results[idx].err = err
					continue
				}
				rows, cols := int(span.shape[0]), int(span.shape[1])
				data, err := s.Read(span.name, nil)
				if err != nil {
					results[idx].err = fmt.Errorf("read dense tensor %s: %w", span.name, err)
					continue
				}
				vals, err := decodeFloat32Values(data.DType, data.Bytes)
				if err != nil {
					results[idx].err = fmt.Errorf("decode dense tensor %s: %w", span.name, err)
					continue
				}
				if len(vals) != rows*cols {
					results[idx].err = fmt.Errorf("dense tensor %s has %d values, want %d", span.name, len(vals), rows*cols)
					continue
				}
				qw, err := eos.QuantizeLinearWeight(rows, cols, vals, eos.WeightFormatQ4, eos.DefaultQ4GroupSize)
				if err != nil {
					results[idx].err = fmt.Errorf("quantize dense tensor %s: %w", span.name, err)
					continue
				}
				results[idx].q4, results[idx].scales = qw.Q4, qw.Scales
			}
		}(worker)
	}
	wg.Wait()
	entries := make(map[string]denseCacheEntry, len(filtered))
	var offset int64
	err := writeAtomic(s.denseCacheDataPath(), func(out *os.File) error {
		w := bufio.NewWriter(out)
		var scaleBuf [4]byte
		for idx, span := range filtered {
			result := results[idx]
			if result.err != nil {
				return result.err
			}
			if _, err := w.Write(result.q4); err != nil {
				return err
			}
			for _, scale := range result.scales {
				binary.LittleEndian.PutUint32(scaleBuf[:], math.Float32bits(scale))
				if _, err := w.Write(scaleBuf[:]); err != nil {
					return err
				}
			}
			q4Bytes := int64(len(result.q4))
			scaleBytes := int64(len(result.scales)) * 4
			entries[span.name] = denseCacheEntry{Rows: int(span.shape[0]), Cols: int(span.shape[1]), Offset: offset, Q4Bytes: q4Bytes, ScaleBytes: scaleBytes}
			offset += q4Bytes + scaleBytes
		}
		return w.Flush()
	})
	if err != nil {
		return err
	}
	manifest := denseCacheManifest{
		Version:     denseCacheVersion,
		QuantFormat: string(eos.WeightFormatQ4),
		GroupSize:   eos.DefaultQ4GroupSize,
		Entries:     entries,
	}
	raw, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	return writeAtomic(s.denseCacheManifestPath(), func(out *os.File) error {
		_, err := out.Write(raw)
		return err
	})
}

// Reads packed dense Q4 matrix.
func (s *Source) DenseQ4Matrix(name string, rows, cols int) (q4 []byte, scales []float32, ok bool, err error) {
	if s == nil || s.Dir == "" || name == "" {
		return nil, nil, false, nil
	}
	manifest, found, err := s.loadDenseCache()
	if err != nil {
		return nil, nil, false, err
	}
	if !found {
		return nil, nil, false, nil
	}
	entry, exists := manifest.Entries[name]
	if !exists || entry.Rows != rows || entry.Cols != cols {
		return nil, nil, false, nil
	}
	f, err := os.Open(s.denseCacheDataPath())
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil, false, nil
	}
	if err != nil {
		return nil, nil, false, err
	}
	defer f.Close()
	q4 = make([]byte, entry.Q4Bytes)
	if _, err := f.ReadAt(q4, entry.Offset); err != nil {
		return nil, nil, false, fmt.Errorf("read dense Q4 tensor %s: %w", name, err)
	}
	rawScales := make([]byte, entry.ScaleBytes)
	if _, err := f.ReadAt(rawScales, entry.Offset+entry.Q4Bytes); err != nil {
		return nil, nil, false, fmt.Errorf("read dense Q4 scales %s: %w", name, err)
	}
	scales = make([]float32, len(rawScales)/4)
	for i := range scales {
		scales[i] = math.Float32frombits(binary.LittleEndian.Uint32(rawScales[i*4:]))
	}
	return q4, scales, true, nil
}
