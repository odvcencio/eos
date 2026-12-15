// Package recurrentMoEcheckpoint prepares pinned RecurrentMoE text weights for Eos.
package moecheckpoint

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
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	eos "m31labs.dev/eos/runtime"
)

// Checkpoint identifies a Hugging Face export.
type Checkpoint struct {
	Model, Revision, Alias string
}

type recurrentShardHeader struct {
	tensors map[string]eos.SafeTensorInfo
	base    int64
}

type indexedTensorFile struct {
	span       recurrentTensorSpan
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

type RecurrentSource struct {
	Dir          string
	Config       eos.RecurrentMoETextConfig
	Model        string
	Revision     string
	baseURL      string
	authHeader   string
	ctx          context.Context
	client       *http.Client
	index        eos.SafeTensorsIndex
	mu           sync.Mutex
	headers      map[string]recurrentShardHeader
	indexedFiles sync.Map // tensor name -> *indexedTensorFile (prepared full table files only)
	rowMu        sync.Mutex
	rowLoads     map[string]*rowLoad // exact slice path -> active download
	received     atomic.Int64
	retryAt      atomic.Int64

	local           bool
	localDir        string
	tensorPrefix    string
	hasTensorPrefix bool
}

// OpenRecurrent opens a checkpoint.
func OpenRecurrent(ctx context.Context, opts OpenOptions) (*RecurrentSource, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if opts.Local {
		dir := opts.Dir
		if dir == "" {
			dir = opts.Model
		}
		s, err := OpenRecurrentLocal(ctx, dir)
		if err != nil {
			return nil, err
		}
		if opts.TensorPrefix != "" {
			s.tensorPrefix = opts.TensorPrefix
			s.hasTensorPrefix = true
		}
		return s, nil
	}
	model := strings.TrimSpace(opts.Model)
	revision := strings.TrimSpace(opts.Revision)
	baseURL := strings.TrimSpace(opts.BaseURL)
	prefix := opts.TensorPrefix
	hasPrefix := opts.TensorPrefix != ""
	model, revision = splitRecurrentModelRevision(model, revision)
	if opts.Dir != "" {
		meta, ok, err := loadSourceMeta(opts.Dir)
		if err != nil {
			return nil, err
		}
		if ok {
			if model == "" {
				model = meta.Model
			}
			if revision == "" {
				revision = meta.Revision
			}
			if baseURL == "" {
				baseURL = meta.BaseURL
			}
			if p, present := meta.prefix(); present && !hasPrefix {
				prefix = p
				hasPrefix = true
			}
		}
	}
	model, revision = splitRecurrentModelRevision(model, revision)
	if model == "" && hasLocalCheckpoint(opts.Dir) {
		s, err := OpenRecurrentLocal(ctx, opts.Dir)
		if err != nil {
			return nil, err
		}
		if hasPrefix {
			s.tensorPrefix = prefix
			s.hasTensorPrefix = true
		}
		return s, nil
	}
	if model != "" && baseURL == "" && opts.Dir == "" && hasLocalCheckpoint(model) {
		s, err := OpenRecurrentLocal(ctx, model)
		if err != nil {
			return nil, err
		}
		if hasPrefix {
			s.tensorPrefix = prefix
			s.hasTensorPrefix = true
		}
		return s, nil
	}
	if revision == "" {
		revision = "main"
	}
	if baseURL == "" {
		if model == "" {
			return nil, fmt.Errorf("recurrent checkpoint model is empty")
		}
		baseURL = "https://huggingface.co/" + model + "/resolve/" + revision + "/"
	}
	if !strings.HasSuffix(baseURL, "/") {
		baseURL += "/"
	}
	dir := opts.Dir
	if dir == "" {
		dirModel := model
		if dirModel == "" {
			sum := sha256.Sum256([]byte(baseURL))
			dirModel = fmt.Sprintf("custom-%x", sum[:6])
		}
		dir = checkpointCacheDir(dirModel, revision)
	}
	s := &RecurrentSource{Dir: dir, Model: model, Revision: revision, ctx: ctx,
		baseURL: baseURL, authHeader: recurrentResolveHFAuthHeader(),
		tensorPrefix: prefix, hasTensorPrefix: hasPrefix,
		client: &http.Client{Timeout: 20 * time.Minute}, headers: make(map[string]recurrentShardHeader)}
	if err := os.MkdirAll(s.Dir, 0o755); err != nil {
		return nil, err
	}
	if err := s.fetch("config.json", filepath.Join(s.Dir, "config.json"), 0, 0, 2<<20); err != nil {
		return nil, err
	}
	var err error
	s.Config, err = eos.ReadRecurrentMoETextConfig(filepath.Join(s.Dir, "config.json"))
	if err != nil {
		return nil, err
	}
	indexPath := filepath.Join(s.Dir, "model.safetensors.index.json")
	if err := s.fetch("model.safetensors.index.json", indexPath, 0, 0, 2<<20); err == nil {
		idx, err := eos.ReadSafeTensorsIndex(indexPath)
		if err != nil {
			return nil, err
		}
		s.index = idx
	} else {
		s.index = eos.SafeTensorsIndex{WeightMap: map[string]string{}}
		discovered := false
		foundShard := ""
		var lastErr error
		for _, cand := range candidateShards {
			if _, herr := s.readShardHeader(cand, false); herr != nil {
				lastErr = herr
				continue
			}
			foundShard = cand
			discovered = true
			break
		}
		if !discovered {
			if lastErr != nil {
				return nil, fmt.Errorf("recurrent checkpoint shard discovery: %w", lastErr)
			}
			return nil, fmt.Errorf("recurrent checkpoint shard discovery failed")
		}
		hdr, herr := s.readShardHeader(foundShard, false)
		if herr != nil {
			return nil, herr
		}
		for name := range hdr.tensors {
			s.index.WeightMap[name] = foundShard
		}
	}
	if s.index.WeightMap == nil {
		s.index.WeightMap = map[string]string{}
	}
	if err := s.persistSourceMeta(); err != nil {
		return nil, err
	}
	return s, nil
}

// OpenRecurrentLocal opens a local checkpoint.
func OpenRecurrentLocal(ctx context.Context, dir string) (*RecurrentSource, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if dir == "" {
		return nil, fmt.Errorf("empty local checkpoint directory")
	}
	info, err := os.Stat(dir)
	if err != nil {
		return nil, err
	}
	if !info.IsDir() {
		return nil, fmt.Errorf("local checkpoint %q is not a directory", dir)
	}
	s := &RecurrentSource{Dir: dir, localDir: dir, local: true, ctx: ctx,
		client: http.DefaultClient, headers: make(map[string]recurrentShardHeader)}
	cfg, err := eos.ReadRecurrentMoETextConfig(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	s.Config = cfg
	if meta, ok, merr := loadSourceMeta(dir); merr != nil {
		return nil, merr
	} else if ok {
		s.Model = meta.Model
		s.Revision = meta.Revision
		s.baseURL = meta.BaseURL
		if p, present := meta.prefix(); present {
			s.tensorPrefix = p
			s.hasTensorPrefix = true
		}
	}
	s.index = eos.SafeTensorsIndex{WeightMap: map[string]string{}}
	indexPath := filepath.Join(dir, "model.safetensors.index.json")
	hasIndex := false
	if _, err := os.Stat(indexPath); err == nil {
		idx, err := eos.ReadSafeTensorsIndex(indexPath)
		if err != nil {
			return nil, err
		}
		s.index = idx
		hasIndex = true
		if s.index.WeightMap == nil {
			s.index.WeightMap = map[string]string{}
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	if !hasIndex {
		shards := recurrentLocalShards(dir)
		if len(shards) == 0 {
			return nil, fmt.Errorf("no .safetensors files in %q", dir)
		}
		for _, shard := range shards {
			hdr, err := s.readShardHeader(shard, false)
			if err != nil {
				return nil, err
			}
			for name := range hdr.tensors {
				if s.index.WeightMap[name] == "" {
					s.index.WeightMap[name] = shard
				}
			}
		}
	}
	return s, nil
}

// OpenRecurrentCheckpoint opens a checkpoint.
func OpenRecurrentCheckpoint(ctx context.Context, root string, checkpoint Checkpoint) (*RecurrentSource, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	model := strings.TrimSpace(checkpoint.Model)
	revision := strings.TrimSpace(checkpoint.Revision)
	model, revision = splitRecurrentModelRevision(model, revision)
	if root != "" && recurrentHasLocalConfig(root) {
		s, err := OpenRecurrentLocal(ctx, root)
		if err != nil {
			return nil, err
		}
		if model != "" {
			s.Model = model
		}
		if revision != "" {
			s.Revision = revision
		} else if s.Revision == "" {
			s.Revision = "main"
		}
		return s, nil
	}
	if model == "" {
		return nil, fmt.Errorf("recurrent checkpoint model is empty")
	}
	if revision == "" {
		revision = "main"
	}
	dir := root
	if dir != "" {
		dir = filepath.Join(root, revision)
	}
	return OpenRecurrent(ctx, OpenOptions{Model: model, Revision: revision, Dir: dir})
}

func splitRecurrentModelRevision(model, revision string) (string, string) {
	if at := strings.LastIndex(model, "@"); at > 0 {
		if revision == "" && at < len(model)-1 {
			revision = strings.TrimSpace(model[at+1:])
		}
		model = strings.TrimSpace(model[:at])
	}
	return model, revision
}

func recurrentHasLocalConfig(dir string) bool {
	if dir == "" {
		return false
	}
	info, err := os.Stat(filepath.Join(dir, "config.json"))
	return err == nil && !info.IsDir()
}

func recurrentLocalShards(dir string) []string {
	seen := map[string]bool{}
	var shards []string
	for _, cand := range candidateShards {
		if info, err := os.Stat(filepath.Join(dir, cand)); err == nil && !info.IsDir() {
			seen[cand] = true
			shards = append(shards, cand)
		}
	}
	if len(shards) != 0 {
		return shards
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return shards
	}
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(strings.ToLower(entry.Name()), ".safetensors") {
			continue
		}
		if !seen[entry.Name()] {
			seen[entry.Name()] = true
			shards = append(shards, entry.Name())
		}
	}
	return shards
}

func (s *RecurrentSource) persistSourceMeta() error {
	if s == nil || s.Dir == "" || s.local {
		return nil
	}
	prefix := s.tensorPrefix
	if !s.hasTensorPrefix {
		prefix = s.TensorPrefix()
	}
	meta := sourceMeta{Model: s.Model, Revision: s.Revision, BaseURL: s.baseURL, TensorPrefix: prefix}
	data, err := json.MarshalIndent(meta, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	return recurrentWriteAtomic(filepath.Join(s.Dir, "source.json"), func(out *os.File) error {
		_, err := out.Write(data)
		return err
	})
}

func (s *RecurrentSource) contextOr() context.Context {
	if s != nil && s.ctx != nil {
		return s.ctx
	}
	return context.Background()
}

func (s *RecurrentSource) clientOr() *http.Client {
	if s != nil && s.client != nil {
		return s.client
	}
	return http.DefaultClient
}

func (s *RecurrentSource) localDirOrDir() string {
	if s.localDir != "" {
		return s.localDir
	}
	return s.Dir
}

// TensorPrefix returns the detected prefix.
func (s *RecurrentSource) TensorPrefix() string {
	if s == nil {
		return ""
	}
	if s.hasTensorPrefix {
		return s.tensorPrefix
	}
	if s.tensorPrefix != "" {
		return s.tensorPrefix
	}
	set := map[string]bool{}
	for name := range s.index.WeightMap {
		set[name] = true
	}
	s.mu.Lock()
	for _, hdr := range s.headers {
		for name := range hdr.tensors {
			set[name] = true
		}
	}
	s.mu.Unlock()
	names := make([]string, 0, len(set))
	for name := range set {
		names = append(names, name)
	}
	slices.Sort(names)
	candidates := []string{"model.language_model.", "model.llm.", "language_model.model.", "model.", ""}
	for _, prefix := range candidates {
		for _, name := range names {
			if name == prefix+"embed.weight" || name == prefix+"embed_tokens.weight" || strings.HasPrefix(name, prefix+"layers.") {
				return prefix
			}
		}
	}
	for _, name := range names {
		if idx := strings.Index(name, ".layers."); idx >= 0 {
			return name[:idx+1]
		}
		if strings.HasPrefix(name, "layers.") {
			return ""
		}
	}
	for _, name := range names {
		if strings.HasSuffix(name, "embed_tokens.weight") {
			return strings.TrimSuffix(name, "embed_tokens.weight")
		}
		if strings.HasSuffix(name, "embed.weight") {
			return strings.TrimSuffix(name, "embed.weight")
		}
	}
	return ""
}

func (s *RecurrentSource) Tokenizer() (*eos.HFBPETokenizer, error) {
	path := filepath.Join(s.Dir, "tokenizer.json")
	if s.Dir != "" {
		if info, err := os.Stat(path); err == nil && info.Mode().IsRegular() && info.Size() > 0 {
			return eos.LoadHFBPETokenizerFromFile(path)
		}
		compat := filepath.Join(s.Dir, "tokenizer-compat", "tokenizer.json")
		if info, err := os.Stat(compat); err == nil && info.Mode().IsRegular() && info.Size() > 0 {
			return eos.LoadHFBPETokenizerFromFile(compat)
		}
	}
	if s.local {
		return nil, fmt.Errorf("tokenizer.json: %w", os.ErrNotExist)
	}
	if err := s.fetch("tokenizer.json", path, 0, 0, 32<<20); err != nil {
		if ferr := s.fetch("tokenizer-compat/tokenizer.json", path, 0, 0, 32<<20); ferr != nil {
			return nil, ferr
		}
	}
	return eos.LoadHFBPETokenizerFromFile(path)
}

func (s *RecurrentSource) DownloadedBytes() int64 { return s.received.Load() }

type recurrentTensorSpan struct {
	name, shard, dtype string
	shape              []int64
	offset, size       int64
}

func (s *RecurrentSource) span(name string) (recurrentTensorSpan, error) {
	return s.readSpan(name, false)
}

func (s *RecurrentSource) readSpan(name string, localOnly bool) (recurrentTensorSpan, error) {
	file := s.index.WeightMap[name]
	if file == "" || filepath.Base(file) != file || !strings.HasSuffix(file, ".safetensors") {
		return recurrentTensorSpan{}, fmt.Errorf("invalid RecurrentMoE shard for %q", name)
	}
	header, err := s.readShardHeader(file, localOnly)
	if err != nil {
		return recurrentTensorSpan{}, err
	}
	info, ok := header.tensors[name]
	start, end := info.DataOffsets[0], info.DataOffsets[1]
	const maxTensorBytes = 8 << 30
	if !ok || start < 0 || end <= start || end-start > maxTensorBytes || end > math.MaxInt64-header.base {
		return recurrentTensorSpan{}, fmt.Errorf("invalid tensor range for %q in %s", name, file)
	}
	return recurrentTensorSpan{name: name, shard: file, dtype: info.DType, shape: info.Shape,
		offset: header.base + start, size: end - start}, nil
}

func (s *RecurrentSource) readShardHeader(file string, localOnly bool) (recurrentShardHeader, error) {
	if file == "" || filepath.Base(file) != file || !strings.HasSuffix(file, ".safetensors") {
		return recurrentShardHeader{}, fmt.Errorf("invalid shard name %q", file)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.headers == nil {
		s.headers = make(map[string]recurrentShardHeader)
	}
	if header, ok := s.headers[file]; ok {
		return header, nil
	}
	const maxHeaderBytes = 64 << 20
	var data []byte
	if s.local {
		path := filepath.Join(s.localDirOrDir(), file)
		if info, err := os.Stat(path); err == nil && info.Mode().IsRegular() {
			f, err := os.Open(path)
			if err != nil {
				return recurrentShardHeader{}, err
			}
			defer f.Close()
			var lenBuf [8]byte
			if _, err := io.ReadFull(f, lenBuf[:]); err != nil {
				return recurrentShardHeader{}, err
			}
			length := binary.LittleEndian.Uint64(lenBuf[:])
			if length == 0 || length > maxHeaderBytes {
				return recurrentShardHeader{}, fmt.Errorf("invalid safetensors header length for %s", file)
			}
			data = make([]byte, length)
			if _, err := io.ReadFull(f, data); err != nil {
				return recurrentShardHeader{}, err
			}
		}
	}
	if data == nil {
		cachedOnly := localOnly || s.local
		lengthPath := filepath.Join(s.Dir, file+".len")
		if cachedOnly {
			if !recurrentSameSize(lengthPath, 8) {
				return recurrentShardHeader{}, os.ErrNotExist
			}
		} else if err := s.fetch(file, lengthPath, 0, 8, 8); err != nil {
			return recurrentShardHeader{}, err
		}
		raw, err := os.ReadFile(lengthPath)
		if err != nil {
			return recurrentShardHeader{}, err
		}
		length := binary.LittleEndian.Uint64(raw)
		if length == 0 || length > maxHeaderBytes {
			return recurrentShardHeader{}, fmt.Errorf("invalid safetensors header length for %s", file)
		}
		path := filepath.Join(s.Dir, file+".header.json")
		if cachedOnly {
			if !recurrentSameSize(path, int64(length)) {
				return recurrentShardHeader{}, os.ErrNotExist
			}
		} else if err := s.fetch(file, path, 8, int64(length), int64(length)); err != nil {
			return recurrentShardHeader{}, err
		}
		data, err = os.ReadFile(path)
		if err != nil {
			return recurrentShardHeader{}, err
		}
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(data, &fields); err != nil {
		return recurrentShardHeader{}, err
	}
	delete(fields, "__metadata__")
	header := recurrentShardHeader{base: 8 + int64(len(data)), tensors: make(map[string]eos.SafeTensorInfo, len(fields))}
	for name, field := range fields {
		var info eos.SafeTensorInfo
		if err := json.Unmarshal(field, &info); err != nil {
			return recurrentShardHeader{}, err
		}
		header.tensors[name] = info
	}
	s.headers[file] = header
	return header, nil
}

// NGramTablesPrepared reports whether all n-gram weights and their metadata
// are available as local tensor files, eagerly opening their file descriptors
// with POSIX_FADV_RANDOM so the first prompt avoids lazy open stalls.
func (s *RecurrentSource) NGramTablesPrepared() bool {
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
	_, _ = s.openIndexedTensor(s.TensorPrefix()+"embed_tokens.weight", true)
	return true
}

func (s *RecurrentSource) tensorPath(name string) string {
	return filepath.Join(s.Dir, fmt.Sprintf("tensor-%x.bin", sha256.Sum256([]byte(name))))
}

func (s *RecurrentSource) slicePath(shard string, start, size int64) string {
	key := fmt.Sprintf("%s:%d-%d", shard, start, start+size-1)
	return filepath.Join(s.Dir, fmt.Sprintf("%x.bf", sha256.Sum256([]byte(key))))
}

func (t recurrentTensorSpan) slice(index int64) (offset, size int64, err error) {
	if len(t.shape) == 0 || index < 0 || index >= t.shape[0] || t.size%t.shape[0] != 0 {
		return 0, 0, fmt.Errorf("invalid leading-axis slice for %q", t.name)
	}
	size = t.size / t.shape[0]
	return index * size, size, nil
}

// Read returns a prepared tensor or an exact checkpoint range. A single row
// lookup from the disk-backed embedding tables does not load the table.
func (s *RecurrentSource) Read(name string, index *int64) (eos.SafeTensorData, error) {
	return s.read(name, index, false)
}

// ReadLocal serves speculative embedding lookups using only prepared data.
func (s *RecurrentSource) ReadLocal(name string, index *int64) (eos.SafeTensorData, error) {
	return s.read(name, index, true)
}

func (s *RecurrentSource) openIndexedTensor(name string, localOnly bool) (*indexedTensorFile, error) {
	if cached, ok := s.indexedFiles.Load(name); ok {
		return cached.(*indexedTensorFile), nil
	}
	t, err := s.readSpan(name, localOnly)
	if err != nil {
		return nil, err
	}
	path := s.tensorPath(name)
	var rowBytes int64
	if !recurrentSameSize(path, t.size) {
		if canQ4NGramSpan(t) {
			q4Path := s.tensorQ4Path(name)
			if recurrentSameSize(q4Path, q4ShardBytes(t)) {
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

func (s *RecurrentSource) read(name string, index *int64, localOnly bool) (eos.SafeTensorData, error) {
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
	if !recurrentSameSize(path, t.size) {
		if index != nil {
			path = s.slicePath(t.shard, t.offset+offset, size)
		}
		if s.local {
			shardPath := filepath.Join(s.localDirOrDir(), t.shard)
			if info, err := os.Stat(shardPath); err == nil && info.Mode().IsRegular() && info.Size() >= t.offset+offset+size {
				f, err := os.Open(shardPath)
				if err != nil {
					return eos.SafeTensorData{}, err
				}
				defer f.Close()
				raw := make([]byte, size)
				if _, err := f.ReadAt(raw, t.offset+offset); err != nil {
					return eos.SafeTensorData{}, err
				}
				return eos.SafeTensorData{Name: name, SourceFile: t.shard, DType: t.dtype, Shape: shape, ByteLength: size, Bytes: raw}, nil
			}
		}
		if localOnly {
			if !recurrentSameSize(path, size) {
				return eos.SafeTensorData{}, os.ErrNotExist
			}
		} else if index != nil && !s.local {
			if !recurrentSameSize(path, size) {
				row := cacheRow{shard: t.shard, path: path, start: t.offset + offset, size: size}
				if err := s.fetchRows(s.contextOr(), []cacheRow{row}); err != nil {
					return eos.SafeTensorData{}, fmt.Errorf("%s: %w", name, err)
				}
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

func recurrentSameSize(path string, size int64) bool {
	info, err := os.Stat(path)
	return err == nil && info.Mode().IsRegular() && info.Size() == size
}

func (s *RecurrentSource) fetch(name, path string, start, size, limit int64) error {
	if size > 0 && recurrentSameSize(path, size) {
		return nil
	}
	if size == 0 {
		if info, err := os.Stat(path); err == nil && info.Mode().IsRegular() && info.Size() > 0 && info.Size() <= limit {
			return nil
		}
	}
	if s.local {
		return s.fetchLocal(name, path, start, size, limit)
	}
	ctx := s.contextOr()
	return s.retry(ctx, func() error { return s.fetchOnce(ctx, name, path, start, size, limit) })
}

func (s *RecurrentSource) fetchLocal(name, path string, start, size, limit int64) error {
	f, err := os.Open(filepath.Join(s.localDirOrDir(), name))
	if err != nil {
		return err
	}
	defer f.Close()
	if size > 0 {
		if _, err := f.Seek(start, io.SeekStart); err != nil {
			return err
		}
	}
	return recurrentWriteAtomic(path, func(out *os.File) error {
		var r io.Reader = f
		if size > 0 {
			r = io.LimitReader(f, size)
		} else if limit > 0 {
			r = io.LimitReader(f, limit+1)
		}
		n, err := io.Copy(out, r)
		if err != nil {
			return err
		}
		if n <= 0 || (limit > 0 && n > limit) || (size > 0 && n != size) {
			return fmt.Errorf("unexpected local length %d for %s", n, name)
		}
		return nil
	})
}

func (s *RecurrentSource) retry(ctx context.Context, fetch func() error) error {
	if ctx == nil {
		ctx = context.Background()
	}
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

func (s *RecurrentSource) fetchOnce(ctx context.Context, name, path string, start, size, limit int64) error {
	resp, err := s.openDownload(ctx, name, start, size)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	return recurrentWriteAtomic(path, func(out *os.File) error {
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

type recurrentFileBody struct {
	f *os.File
	r io.Reader
}

func (b *recurrentFileBody) Read(p []byte) (int, error) { return b.r.Read(p) }
func (b *recurrentFileBody) Close() error               { return b.f.Close() }

func (s *RecurrentSource) openDownload(ctx context.Context, name string, start, size int64) (_ *http.Response, err error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if s.local {
		f, err := os.Open(filepath.Join(s.localDirOrDir(), name))
		if err != nil {
			return nil, err
		}
		if size > 0 {
			if _, err := f.Seek(start, io.SeekStart); err != nil {
				_ = f.Close()
				return nil, err
			}
			return &http.Response{StatusCode: http.StatusPartialContent, Header: make(http.Header), Body: &recurrentFileBody{f: f, r: io.LimitReader(f, size)}}, nil
		}
		return &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: f}, nil
	}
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
	resp, err := s.clientOr().Do(req)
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
		delay := recurrentHubRetryDelay(resp.Header, now)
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

func recurrentResolveHFAuthHeader() string {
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

func recurrentHubRetryDelay(headers http.Header, now time.Time) time.Duration {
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

func recurrentWriteAtomic(path string, write func(*os.File) error) error {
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
