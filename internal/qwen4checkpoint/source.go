// Package qwen4checkpoint prepares pinned Qwen4 text weights for Eos.
package qwen4checkpoint

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	eos "m31labs.dev/eos/runtime"
)

const (
	Model    = "Qwen/Qwen4-35B-A3B"
	Revision = "c06f0c19d9411aba77f8d5948f69ae825c7161cb"
)

// Checkpoint identifies a supported immutable Hugging Face export and its Eos alias.
type Checkpoint struct {
	Model, Revision, Alias string
}

var stock = Checkpoint{Model: Model, Revision: Revision, Alias: "qwen4-35b-a3b"}
var obliterated = Checkpoint{
	Model: "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED", Revision: "94ee70b716ad6a2182673a5f880bd251ef1c1392",
	Alias: "qwen4-35b-a3b-obliterated",
}

func Resolve(name string) (Checkpoint, error) {
	switch name {
	case "stock":
		return stock, nil
	case "obliterated":
		return obliterated, nil
	default:
		return Checkpoint{}, fmt.Errorf("unknown Qwen4 checkpoint %q (expected stock or obliterated)", name)
	}
}

type shardHeader struct {
	tensors map[string]eos.SafeTensorInfo
	base    int64
}

type indexedTensorFile struct {
	span       tensorSpan
	file       *os.File
	q4RowBytes int64
}

func (e *indexedTensorFile) rowSlice(index int64) (fileOff, fileSize, outSize int64, err error) {
	offset, size, err := e.span.slice(index)
	if err != nil {
		return 0, 0, 0, err
	}
	if e.q4RowBytes > 0 {
		return index * e.q4RowBytes, e.q4RowBytes, size, nil
	}
	return offset, size, size, nil
}

type Source struct {
	Dir          string
	Config       eos.Qwen4TextConfig
	baseURL      string
	authHeader   string
	ctx          context.Context
	client       *http.Client
	index        eos.SafeTensorsIndex
	mu           sync.Mutex
	headers      map[string]shardHeader
	indexedFiles sync.Map // tensor name -> *indexedTensorFile (prepared full table files only)
	received     atomic.Int64
	retryAt      atomic.Int64
}

func Open(ctx context.Context, root string) (*Source, error) {
	return OpenCheckpoint(ctx, root, stock)
}

func OpenCheckpoint(ctx context.Context, root string, checkpoint Checkpoint) (*Source, error) {
	if checkpoint != stock && checkpoint != obliterated {
		return nil, fmt.Errorf("unsupported Qwen4 checkpoint %q at %q", checkpoint.Model, checkpoint.Revision)
	}
	s := &Source{Dir: filepath.Join(root, checkpoint.Revision), ctx: ctx,
		baseURL:    "https://huggingface.co/" + checkpoint.Model + "/resolve/" + checkpoint.Revision + "/",
		authHeader: resolveHFAuthHeader(),
		client:     &http.Client{Timeout: 20 * time.Minute}, headers: make(map[string]shardHeader)}
	if err := os.MkdirAll(s.Dir, 0o755); err != nil {
		return nil, err
	}
	for _, name := range []string{"config.json", "model.safetensors.index.json"} {
		if err := s.fetch(name, filepath.Join(s.Dir, name), 0, 0, 2<<20); err != nil {
			return nil, err
		}
	}
	var err error
	s.Config, err = eos.ReadQwen4TextConfig(filepath.Join(s.Dir, "config.json"))
	if err != nil {
		return nil, err
	}
	s.index, err = eos.ReadSafeTensorsIndex(filepath.Join(s.Dir, "model.safetensors.index.json"))
	return s, err
}

func (s *Source) Tokenizer() (*eos.HFBPETokenizer, error) {
	path := filepath.Join(s.Dir, "tokenizer.json")
	if err := s.fetch("tokenizer-compat/tokenizer.json", path, 0, 0, 32<<20); err != nil {
		return nil, err
	}
	return eos.LoadHFBPETokenizerFromFile(path)
}

func (s *Source) DownloadedBytes() int64 { return s.received.Load() }

type tensorSpan struct {
	name, shard, dtype string
	shape              []int64
	offset, size       int64
}

func (s *Source) span(name string) (tensorSpan, error) {
	return s.readSpan(name, false)
}

func (s *Source) readSpan(name string, localOnly bool) (tensorSpan, error) {
	file := s.index.WeightMap[name]
	if file == "" || filepath.Base(file) != file || !strings.HasSuffix(file, ".safetensors") {
		return tensorSpan{}, fmt.Errorf("invalid Qwen4 shard for %q", name)
	}
	header, err := s.readShardHeader(file, localOnly)
	if err != nil {
		return tensorSpan{}, err
	}
	info, ok := header.tensors[name]
	start, end := info.DataOffsets[0], info.DataOffsets[1]
	const maxTensorBytes = 8 << 30
	if !ok || start < 0 || end <= start || end-start > maxTensorBytes || end > math.MaxInt64-header.base {
		return tensorSpan{}, fmt.Errorf("invalid tensor range for %q in %s", name, file)
	}
	return tensorSpan{name: name, shard: file, dtype: info.DType, shape: info.Shape,
		offset: header.base + start, size: end - start}, nil
}

func (s *Source) readShardHeader(file string, localOnly bool) (shardHeader, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if header, ok := s.headers[file]; ok {
		return header, nil
	}
	lengthPath := filepath.Join(s.Dir, file+".len")
	if localOnly {
		if !sameSize(lengthPath, 8) {
			return shardHeader{}, os.ErrNotExist
		}
	} else if err := s.fetch(file, lengthPath, 0, 8, 8); err != nil {
		return shardHeader{}, err
	}
	data, err := os.ReadFile(lengthPath)
	if err != nil {
		return shardHeader{}, err
	}
	length := binary.LittleEndian.Uint64(data)
	if length == 0 || length > 2<<20 {
		return shardHeader{}, fmt.Errorf("invalid safetensors header length for %s", file)
	}
	path := filepath.Join(s.Dir, file+".header.json")
	if localOnly {
		if !sameSize(path, int64(length)) {
			return shardHeader{}, os.ErrNotExist
		}
	} else if err := s.fetch(file, path, 8, int64(length), int64(length)); err != nil {
		return shardHeader{}, err
	}
	data, err = os.ReadFile(path)
	if err != nil {
		return shardHeader{}, err
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(data, &fields); err != nil {
		return shardHeader{}, err
	}
	delete(fields, "__metadata__")
	header := shardHeader{base: 8 + int64(length), tensors: make(map[string]eos.SafeTensorInfo, len(fields))}
	for name, field := range fields {
		var info eos.SafeTensorInfo
		if err := json.Unmarshal(field, &info); err != nil {
			return shardHeader{}, err
		}
		header.tensors[name] = info
	}
	s.headers[file] = header
	return header, nil
}

// NGramTablesPrepared reports whether all n-gram weights and their metadata
// are available as local tensor files, eagerly opening their file descriptors
// with POSIX_FADV_RANDOM so the first prompt avoids lazy open stalls.
func (s *Source) NGramTablesPrepared() bool {
	var names []string
	for name := range s.index.WeightMap {
		if !strings.Contains(name, ".ngram_embedding.") {
			continue
		}
		names = append(names, name)
	}
	if len(names) == 0 {
		return false
	}
	for _, name := range names {
		entry, err := s.openIndexedTensor(name, true)
		if err != nil || entry == nil {
			return false
		}
	}
	// Also pre-open embed_tokens.weight if locally prepared.
	_, _ = s.openIndexedTensor("model.language_model.embed_tokens.weight", true)
	return true
}

func (s *Source) tensorPath(name string) string {
	return filepath.Join(s.Dir, fmt.Sprintf("tensor-%x.bin", sha256.Sum256([]byte(name))))
}

func (s *Source) slicePath(shard string, start, size int64) string {
	key := fmt.Sprintf("%s:%d-%d", shard, start, start+size-1)
	return filepath.Join(s.Dir, fmt.Sprintf("%x.bf", sha256.Sum256([]byte(key))))
}

func (t tensorSpan) slice(index int64) (offset, size int64, err error) {
	if len(t.shape) == 0 || index < 0 || index >= t.shape[0] || t.size%t.shape[0] != 0 {
		return 0, 0, fmt.Errorf("invalid leading-axis slice for %q", t.name)
	}
	size = t.size / t.shape[0]
	return index * size, size, nil
}

// Read returns a prepared tensor or an exact checkpoint range. A single row
// lookup from the disk-backed embedding tables does not load the table.
func (s *Source) Read(name string, index *int64) (eos.SafeTensorData, error) {
	return s.read(name, index, false)
}

// ReadLocal serves speculative embedding lookups using only prepared data.
func (s *Source) ReadLocal(name string, index *int64) (eos.SafeTensorData, error) {
	return s.read(name, index, true)
}

func (s *Source) openIndexedTensor(name string, localOnly bool) (*indexedTensorFile, error) {
	if cached, ok := s.indexedFiles.Load(name); ok {
		return cached.(*indexedTensorFile), nil
	}
	t, err := s.readSpan(name, localOnly)
	if err != nil {
		return nil, err
	}
	path := s.tensorPath(name)
	var rowBytes int64
	if !sameSize(path, t.size) {
		if canQ4NGramSpan(t) {
			q4Path := s.tensorQ4Path(name)
			if sameSize(q4Path, q4ShardBytes(t)) {
				path = q4Path
				rowBytes = q4RowBytes(t.shape[1])
			} else {
				return nil, nil
			}
		} else {
			return nil, nil
		}
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	fadviseRandom(f)
	entry := &indexedTensorFile{span: t, file: f, q4RowBytes: rowBytes}
	if actual, loaded := s.indexedFiles.LoadOrStore(name, entry); loaded {
		_ = f.Close()
		return actual.(*indexedTensorFile), nil
	}
	return entry, nil
}

func (s *Source) read(name string, index *int64, localOnly bool) (eos.SafeTensorData, error) {
	if index != nil {
		entry, err := s.openIndexedTensor(name, localOnly)
		if err != nil {
			return eos.SafeTensorData{}, err
		}
		if entry != nil {
			t := entry.span
			fileOff, fileSize, outSize, err := entry.rowSlice(*index)
			if err != nil {
				return eos.SafeTensorData{}, err
			}
			raw := make([]byte, outSize)
			if entry.q4RowBytes > 0 {
				var stackBuf [256]byte
				packed := stackBuf[:0]
				if int(fileSize) <= len(stackBuf) {
					packed = stackBuf[:fileSize]
				} else {
					packed = make([]byte, fileSize)
				}
				if _, err := entry.file.ReadAt(packed, fileOff); err != nil {
					return eos.SafeTensorData{}, err
				}
				unpackQ4RowToBF16(raw, packed)
			} else {
				if _, err := entry.file.ReadAt(raw, fileOff); err != nil {
					return eos.SafeTensorData{}, err
				}
			}
			return eos.SafeTensorData{Name: name, SourceFile: t.shard, DType: t.dtype, Shape: t.shape[1:], ByteLength: outSize, Bytes: raw}, nil
		}
	}
	t, err := s.readSpan(name, localOnly)
	if err != nil {
		return eos.SafeTensorData{}, err
	}
	shape, offset, size := t.shape, int64(0), t.size
	if index != nil {
		offset, size, err = t.slice(*index)
		if err != nil {
			return eos.SafeTensorData{}, err
		}
		shape = shape[1:]
	}
	path := s.tensorPath(name)
	if !sameSize(path, t.size) {
		if index != nil {
			path = s.slicePath(t.shard, t.offset+offset, size)
		}
		if localOnly {
			if !sameSize(path, size) {
				return eos.SafeTensorData{}, os.ErrNotExist
			}
		} else if err := s.fetch(t.shard, path, t.offset+offset, size, size); err != nil {
			return eos.SafeTensorData{}, fmt.Errorf("%s: %w", name, err)
		}
		offset = 0
	}
	file, err := os.Open(path)
	if err != nil {
		return eos.SafeTensorData{}, err
	}
	defer file.Close()
	raw := make([]byte, size)
	if _, err := file.ReadAt(raw, offset); err != nil {
		return eos.SafeTensorData{}, err
	}
	if index == nil && size >= 1<<20 {
		fadviseDontNeed(file)
	}
	return eos.SafeTensorData{Name: name, SourceFile: t.shard, DType: t.dtype, Shape: shape, ByteLength: size, Bytes: raw}, nil
}

func sameSize(path string, size int64) bool {
	info, err := os.Stat(path)
	return err == nil && info.Mode().IsRegular() && info.Size() == size
}

func (s *Source) fetch(name, path string, start, size, limit int64) error {
	if size > 0 && sameSize(path, size) {
		return nil
	}
	if size == 0 {
		if info, err := os.Stat(path); err == nil && info.Mode().IsRegular() && info.Size() > 0 && info.Size() <= limit {
			return nil
		}
	}
	return s.retry(s.ctx, func() error { return s.fetchOnce(name, path, start, size, limit) })
}

func (s *Source) retry(ctx context.Context, fetch func() error) error {
	var err error
	for attempt := range 3 {
		if attempt > 0 {
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-time.After(time.Duration(attempt) * time.Second):
			}
		}
		for {
			wait := time.Until(time.Unix(0, s.retryAt.Load()))
			if wait <= 0 {
				break
			}
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-time.After(wait):
			}
		}
		err = fetch()
		if err == nil {
			return nil
		}
	}
	return err
}

func (s *Source) fetchOnce(name, path string, start, size, limit int64) error {
	resp, err := s.openDownload(s.ctx, name, start, size)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	return writeAtomic(path, func(out *os.File) error {
		n, err := io.Copy(out, io.LimitReader(resp.Body, limit+1))
		s.received.Add(n)
		if err != nil {
			return err
		}
		if n <= 0 || n > limit || (size > 0 && n != size) {
			return fmt.Errorf("unexpected download length %d for %s", n, name)
		}
		return nil
	})
}

func (s *Source) openDownload(ctx context.Context, name string, start, size int64) (_ *http.Response, err error) {
	address := s.baseURL + name
	var rangeValue string
	if size > 0 {
		rangeValue = fmt.Sprintf("%d-%d", start, start+size-1)
		address += "?download=true&eos_range=" + rangeValue
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, address, nil)
	if err != nil {
		return nil, err
	}
	if size > 0 {
		req.Header.Set("Range", "bytes="+rangeValue)
	}
	if s.authHeader != "" && strings.HasPrefix(s.baseURL, "https://huggingface.co/") {
		req.Header.Set("Authorization", s.authHeader)
	}
	resp, err := s.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer func() {
		if err != nil {
			_ = resp.Body.Close()
		}
	}()
	if resp.StatusCode == http.StatusTooManyRequests {
		now := time.Now()
		delay := hubRetryDelay(resp.Header, now)
		retry := now.Add(delay).UnixNano()
		for current := s.retryAt.Load(); retry > current; current = s.retryAt.Load() {
			if s.retryAt.CompareAndSwap(current, retry) {
				fmt.Fprintf(os.Stderr, "Hugging Face rate limit reached, retrying after %s\n", delay.Round(time.Second))
				break
			}
		}
		return nil, fmt.Errorf("%s returned %s (retry after %s)", name, resp.Status, delay.Round(time.Second))
	}
	if size > 0 {
		if resp.StatusCode != http.StatusPartialContent || !strings.HasPrefix(resp.Header.Get("Content-Range"), "bytes "+rangeValue+"/") {
			return nil, fmt.Errorf("%s range %s returned %s with Content-Range %q", name, rangeValue, resp.Status, resp.Header.Get("Content-Range"))
		}
	} else if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("%s returned %s", name, resp.Status)
	}
	return resp, nil
}

func resolveHFAuthHeader() string {
	for _, key := range []string{"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"} {
		if tok := strings.TrimSpace(os.Getenv(key)); tok != "" {
			return "Bearer " + tok
		}
	}
	if home, err := os.UserHomeDir(); err == nil {
		if raw, err := os.ReadFile(filepath.Join(home, ".cache", "huggingface", "token")); err == nil {
			if tok := strings.TrimSpace(string(raw)); tok != "" {
				return "Bearer " + tok
			}
		}
	}
	return ""
}

func hubRetryDelay(headers http.Header, now time.Time) time.Duration {
	var delay time.Duration
	var specified bool
	useSeconds := func(value string) {
		seconds, err := strconv.ParseInt(strings.TrimSpace(value), 10, 32)
		if err == nil && seconds >= 0 {
			delay = max(delay, time.Duration(seconds)*time.Second)
			specified = true
		}
	}
	retry := headers.Get("Retry-After")
	if date, err := http.ParseTime(retry); err == nil {
		delay, specified = max(0, date.Sub(now)), true
	} else {
		useSeconds(retry)
	}
	for _, header := range headers.Values("RateLimit") {
		for _, field := range strings.FieldsFunc(header, func(r rune) bool { return r == ',' || r == ';' }) {
			if seconds, ok := strings.CutPrefix(strings.TrimSpace(field), "t="); ok {
				useSeconds(seconds)
			}
		}
	}
	if !specified {
		return 5 * time.Minute
	}
	return max(time.Second, delay)
}

func writeAtomic(path string, write func(*os.File) error) error {
	f, err := os.CreateTemp(filepath.Dir(path), filepath.Base(path)+".part-")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	if err := errors.Join(write(f), f.Close()); err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}
