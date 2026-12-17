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
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	eos "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
)

const (
	ExpertQ4  = backend.ExpertQ4
	ExpertTQ3 = backend.ExpertTQ3
)

var candidateShards = []string{"model.safetensors", "model-00001-of-00001.safetensors"}

type shardHeader struct {
	tensors map[string]eos.SafeTensorInfo
	base    int64
}

type tensorSpan struct {
	name, shard, dtype string
	shape              []int64
	offset, size       int64
}

type Source struct {
	Dir             string
	Config          eos.LoopedMoEConfig
	baseURL         string
	authHeader      string
	ctx             context.Context
	client          *http.Client
	index           eos.SafeTensorsIndex
	mu              sync.Mutex
	headers         map[string]shardHeader
	received        atomic.Int64
	retryAt         atomic.Int64
	local           bool
	localDir        string
	Model           string
	Revision        string
	tensorPrefix    string
	hasTensorPrefix bool
	hasTokenizer    bool
	tokenizerKnown  bool
}

func (s *Source) contextOr() context.Context {
	if s.ctx != nil {
		return s.ctx
	}
	return context.Background()
}

func (s *Source) clientOr() *http.Client {
	if s.client != nil {
		return s.client
	}
	return http.DefaultClient
}

func (s *Source) localDirOrDir() string {
	if s.localDir != "" {
		return s.localDir
	}
	return s.Dir
}

// OpenOptions configures Open.
type OpenOptions struct {
	Model, Revision, BaseURL, Dir, TensorPrefix string
	Local                                       bool
}

type sourceMeta struct {
	Model        string `json:"model"`
	Revision     string `json:"revision"`
	BaseURL      string `json:"base_url"`
	TensorPrefix string `json:"tensor_prefix"`
	hasPrefix    bool
}

func (m sourceMeta) prefix() (string, bool) {
	if !m.hasPrefix {
		return "", false
	}
	return m.TensorPrefix, true
}

func loadSourceMeta(dir string) (sourceMeta, bool, error) {
	var meta sourceMeta
	if dir == "" {
		return meta, false, nil
	}
	data, err := os.ReadFile(filepath.Join(dir, "source.json"))
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return meta, false, nil
		}
		return meta, false, err
	}
	var raw map[string]any
	if err := json.Unmarshal(data, &raw); err != nil {
		return meta, false, err
	}
	pick := func(keys ...string) string {
		for _, key := range keys {
			if value, ok := raw[key].(string); ok && strings.TrimSpace(value) != "" {
				return strings.TrimSpace(value)
			}
		}
		return ""
	}
	meta.Model = pick("model", "repo", "repository")
	meta.Revision = pick("revision", "rev", "ref")
	meta.BaseURL = pick("base_url", "baseURL", "baseUrl", "url")
	if at := strings.LastIndex(meta.Model, "@"); at > 0 {
		if meta.Revision == "" && at < len(meta.Model)-1 {
			meta.Revision = strings.TrimSpace(meta.Model[at+1:])
		}
		meta.Model = strings.TrimSpace(meta.Model[:at])
	}
	for _, key := range []string{"tensor_prefix", "tensorPrefix", "prefix"} {
		if value, ok := raw[key].(string); ok {
			_ = value
			meta.TensorPrefix = value
			meta.hasPrefix = true
			break
		}
	}
	return meta, true, nil
}

func cachedHeaderShards(dir string) []string {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil
	}
	var shards []string
	for _, entry := range entries {
		if entry.IsDir() || !entry.Type().IsRegular() {
			continue
		}
		name := entry.Name()
		if !strings.HasSuffix(name, ".safetensors.header.json") {
			continue
		}
		shard := strings.TrimSuffix(name, ".header.json")
		if sameSize(filepath.Join(dir, shard+".len"), 8) {
			shards = append(shards, shard)
		}
	}
	slices.Sort(shards)
	return shards
}

func hasLocalCheckpoint(dir string) bool {
	if dir == "" {
		return false
	}
	info, err := os.Stat(filepath.Join(dir, "config.json"))
	if err != nil || info.IsDir() {
		return false
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return false
	}
	for _, entry := range entries {
		if !entry.IsDir() && strings.HasSuffix(strings.ToLower(entry.Name()), ".safetensors") {
			return true
		}
	}
	return len(cachedHeaderShards(dir)) > 0
}

func checkpointCacheDir(model, revision string) string {
	safeParts := func(value, fallback string) []string {
		value = strings.Trim(value, "/")
		if value == "" {
			value = fallback
		}
		parts := strings.Split(value, "/")
		for i, part := range parts {
			if part == "" || part == "." || part == ".." {
				parts[i] = "_"
			}
		}
		return parts
	}
	if revision == "" {
		revision = "main"
	}
	base, err := os.UserCacheDir()
	if err != nil || base == "" {
		base = filepath.Join(os.TempDir(), "eos-moecheckpoint")
	}
	parts := []string{base, "eos", "moecheckpoint"}
	parts = append(parts, safeParts(model, "custom")...)
	parts = append(parts, safeParts(revision, "main")...)
	return filepath.Join(parts...)
}

func (s *Source) persistSourceMeta() error {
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
	return writeAtomic(filepath.Join(s.Dir, "source.json"), func(out *os.File) error {
		_, err := out.Write(data)
		return err
	})
}

func (s *Source) orderedShardCandidates() []string {
	var first, rest []string
	for _, cand := range candidateShards {
		cached := false
		if s != nil && s.Dir != "" {
			s.mu.Lock()
			_, cached = s.headers[cand]
			s.mu.Unlock()
			if !cached && sameSize(filepath.Join(s.Dir, cand+".len"), 8) {
				if info, err := os.Stat(filepath.Join(s.Dir, cand+".header.json")); err == nil && info.Mode().IsRegular() && info.Size() > 0 {
					cached = true
				}
			}
		}
		if cached {
			first = append(first, cand)
		} else {
			rest = append(rest, cand)
		}
	}
	return append(first, rest...)
}

// Open opens a routed MoE checkpoint.
func Open(ctx context.Context, opts OpenOptions) (*Source, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if opts.Local {
		dir := opts.Dir
		if dir == "" {
			dir = opts.Model
		}
		return OpenLocal(ctx, dir)
	}
	model := strings.TrimSpace(opts.Model)
	revision := strings.TrimSpace(opts.Revision)
	baseURL := strings.TrimSpace(opts.BaseURL)
	prefix := opts.TensorPrefix
	hasPrefix := opts.TensorPrefix != ""
	if at := strings.LastIndex(model, "@"); at > 0 {
		if revision == "" && at < len(model)-1 {
			revision = strings.TrimSpace(model[at+1:])
		}
		model = strings.TrimSpace(model[:at])
	}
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
	if at := strings.LastIndex(model, "@"); at > 0 {
		if revision == "" && at < len(model)-1 {
			revision = strings.TrimSpace(model[at+1:])
		}
		model = strings.TrimSpace(model[:at])
	}
	if model == "" && hasLocalCheckpoint(opts.Dir) {
		return OpenLocal(ctx, opts.Dir)
	}
	if model != "" && baseURL == "" && opts.Dir == "" && hasLocalCheckpoint(model) {
		return OpenLocal(ctx, model)
	}
	if revision == "" {
		revision = "main"
	}
	if baseURL == "" {
		if model == "" {
			return nil, fmt.Errorf("routed MoE checkpoint model is empty")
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
	s := &Source{Dir: dir, Model: model, Revision: revision, ctx: ctx,
		baseURL:    baseURL,
		authHeader: resolveHFAuthHeader(), tensorPrefix: prefix, hasTensorPrefix: hasPrefix,
		client: &http.Client{Timeout: 20 * time.Minute}, headers: make(map[string]shardHeader)}
	if err := os.MkdirAll(s.Dir, 0o755); err != nil {
		return nil, err
	}
	if err := s.fetch("config.json", filepath.Join(s.Dir, "config.json"), 0, 0, 2<<20); err != nil {
		return nil, err
	}
	cfg, err := readTextConfig(filepath.Join(s.Dir, "config.json"))
	if err != nil {
		return nil, err
	}
	s.Config = cfg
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
		var hdr shardHeader
		var herr error
		for _, cand := range s.orderedShardCandidates() {
			hdr, herr = s.readShardHeader(cand, false)
			if herr != nil {
				lastErr = herr
				continue
			}
			foundShard = cand
			discovered = true
			break
		}
		if !discovered {
			if lastErr != nil {
				return nil, fmt.Errorf("routed MoE checkpoint shard discovery: %w", lastErr)
			}
			return nil, fmt.Errorf("routed MoE checkpoint shard discovery failed")
		}
		hdr, herr = s.readShardHeader(foundShard, false)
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
	tokErr := s.fetch("tokenizer.json", filepath.Join(s.Dir, "tokenizer.json"), 0, 0, 32<<20)
	if tokErr == nil {
		s.hasTokenizer = true
	}
	s.tokenizerKnown = true
	return s, nil
}

// Detects MoE class from checkpoint config.
func DetectSourceClass(ctx context.Context, opts OpenOptions) (eos.InferenceClass, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	tryRead := func(dir string) (eos.InferenceClass, bool, error) {
		if dir == "" {
			return "", false, nil
		}
		path := filepath.Join(dir, "config.json")
		info, err := os.Stat(path)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				return "", false, nil
			}
			return "", false, err
		}
		if info.IsDir() {
			return "", false, nil
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return "", false, err
		}
		class, err := eos.DetectMoEInferenceClass(data)
		return class, true, err
	}
	if opts.Local {
		dir := opts.Dir
		if dir == "" {
			dir = opts.Model
		}
		if dir != "" {
			if class, ok, err := tryRead(dir); err != nil {
				return "", err
			} else if ok {
				return class, nil
			}
			return "", fmt.Errorf("config.json: %w", os.ErrNotExist)
		}
	}
	if hasLocalCheckpoint(opts.Dir) {
		if class, ok, err := tryRead(opts.Dir); err != nil {
			return "", err
		} else if ok {
			return class, nil
		}
	}
	if hasLocalCheckpoint(opts.Model) {
		if class, ok, err := tryRead(opts.Model); err != nil {
			return "", err
		} else if ok {
			return class, nil
		}
	}
	if class, ok, err := tryRead(opts.Dir); err != nil {
		return "", err
	} else if ok {
		return class, nil
	}
	if info, err := os.Stat(opts.Model); err == nil && info.IsDir() {
		if class, ok, err := tryRead(opts.Model); err != nil {
			return "", err
		} else if ok {
			return class, nil
		}
	}
	model := strings.TrimSpace(opts.Model)
	revision := strings.TrimSpace(opts.Revision)
	baseURL := strings.TrimSpace(opts.BaseURL)
	if at := strings.LastIndex(model, "@"); at > 0 {
		if revision == "" && at < len(model)-1 {
			revision = strings.TrimSpace(model[at+1:])
		}
		model = strings.TrimSpace(model[:at])
	}
	if opts.Dir != "" {
		meta, ok, err := loadSourceMeta(opts.Dir)
		if err != nil {
			return "", err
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
		}
	}
	if revision == "" {
		revision = "main"
	}
	if baseURL == "" {
		if model == "" {
			return "", fmt.Errorf("routed MoE checkpoint model is empty")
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
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	src := &Source{Dir: dir, Model: model, Revision: revision, ctx: ctx,
		baseURL:    baseURL,
		authHeader: resolveHFAuthHeader(),
		client:     &http.Client{Timeout: 20 * time.Minute}, headers: make(map[string]shardHeader)}
	if err := src.fetch("config.json", filepath.Join(dir, "config.json"), 0, 0, 2<<20); err != nil {
		return "", err
	}
	data, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return "", err
	}
	return eos.DetectMoEInferenceClass(data)
}

// OpenLocal reads a local checkpoint directory.
func OpenLocal(ctx context.Context, dir string) (*Source, error) {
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
	s := &Source{Dir: dir, localDir: dir, local: true, ctx: ctx,
		client: http.DefaultClient, headers: make(map[string]shardHeader)}
	cfg, err := readTextConfig(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	s.Config = cfg
	s.index = eos.SafeTensorsIndex{WeightMap: map[string]string{}}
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
	if _, terr := os.Stat(filepath.Join(dir, "tokenizer.json")); terr == nil {
		s.hasTokenizer = true
		s.tokenizerKnown = true
	}
	indexPath := filepath.Join(dir, "model.safetensors.index.json")
	if _, err := os.Stat(indexPath); err == nil {
		idx, err := eos.ReadSafeTensorsIndex(indexPath)
		if err != nil {
			return nil, err
		}
		s.index = idx
		if s.index.WeightMap == nil {
			s.index.WeightMap = map[string]string{}
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var shards []string
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".safetensors") {
			continue
		}
		shards = append(shards, entry.Name())
	}
	slices.Sort(shards)
	type shardResult struct {
		header shardHeader
		err    error
	}
	loadShards := func(shardNames []string, localOnly bool) []shardResult {
		results := make([]shardResult, len(shardNames))
		workers := min(runtime.GOMAXPROCS(0), len(shardNames))
		var wg sync.WaitGroup
		wg.Add(workers)
		for worker := 0; worker < workers; worker++ {
			go func(worker int) {
				defer wg.Done()
				for i := worker; i < len(shardNames); i += workers {
					results[i].header, results[i].err = s.readShardHeader(shardNames[i], localOnly)
				}
			}(worker)
		}
		wg.Wait()
		return results
	}
	if len(shards) == 0 {
		cached := cachedHeaderShards(dir)
		if len(cached) == 0 {
			return nil, fmt.Errorf("no .safetensors files in %q", dir)
		}
		s.local = false
		s.authHeader = resolveHFAuthHeader()
		shards = cached
	}
	localOnly := !s.local
	for i, result := range loadShards(shards, localOnly) {
		if result.err != nil {
			return nil, result.err
		}
		for name := range result.header.tensors {
			if s.index.WeightMap[name] == "" {
				s.index.WeightMap[name] = shards[i]
			}
		}
	}
	_ = s.inferConfig()
	return s, nil
}

func readTextConfig(path string) (eos.LoopedMoEConfig, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return eos.LoopedMoEConfig{}, err
	}
	var cfg eos.LoopedMoEConfig
	if parsed, err := eos.ReadLoopedMoEConfig(path); err == nil {
		cfg = parsed
	}
	var raw map[string]any
	if err := json.Unmarshal(data, &raw); err != nil {
		if cfg.HiddenSize == 0 && cfg.NumLayers == 0 {
			return eos.LoopedMoEConfig{}, err
		}
		return cfg, nil
	}
	applyFlexibleConfig(&cfg, raw)
	if cfg.ExpertWidth == 0 {
		cfg.ExpertWidth = cfg.MoEIntermediate
	}
	if cfg.MoEIntermediate == 0 {
		cfg.MoEIntermediate = cfg.ExpertWidth
	}
	if cfg.NumExperts == 0 {
		cfg.NumExperts = cfg.NumRoutedExperts
	}
	if cfg.NumRoutedExperts == 0 {
		cfg.NumRoutedExperts = cfg.NumExperts
	}
	if cfg.VocabSize == 0 {
		cfg.VocabSize = cfg.UnpaddedVocabSize
	}
	if cfg.NumLayers == 0 {
		cfg.NumLayers = cfg.NumHiddenLayers
	}
	if cfg.NumHiddenLayers == 0 {
		cfg.NumHiddenLayers = cfg.NumLayers
	}
	return cfg, nil
}

func applyFlexibleConfig(cfg *eos.LoopedMoEConfig, raw map[string]any) {
	objects := configObjects(raw)
	if v, ok := findConfigInt(objects, []string{"vocab_size", "unpadded_vocab_size"}); ok && cfg.VocabSize == 0 {
		cfg.VocabSize = v
		if cfg.UnpaddedVocabSize == 0 {
			cfg.UnpaddedVocabSize = v
		}
	}
	if v, ok := findConfigInt(objects, []string{"hidden_size", "d_model", "hidden_dim", "model_dim", "n_embd", "embedding_dim", "dim"}); ok && cfg.HiddenSize == 0 {
		cfg.HiddenSize = v
	}
	if v, ok := findConfigInt(objects, []string{"num_hidden_layers", "n_layers", "num_layers", "num_decoder_layers", "decoder_layers", "n_layer", "layers"}); ok && cfg.NumLayers == 0 {
		cfg.NumLayers = v
	}
	if v, ok := findConfigInt(objects, []string{"num_experts", "n_experts", "num_local_experts", "num_routed_experts", "n_routed_experts", "expert_count"}); ok && cfg.NumExperts == 0 {
		cfg.NumExperts = v
	}
	if v, ok := findConfigInt(objects, []string{"expert_intermediate_size", "moe_intermediate_size", "expert_width", "moe_intermediate_dim", "intermediate_size", "ffn_intermediate_size", "intermediate_dim", "expert_dim", "moe_dim", "expert_hidden_size"}); ok {
		cfg.ExpertWidth = v
		cfg.MoEIntermediate = v
		cfg.MoEIntermediateSize = v
	}
}

func configObjects(raw map[string]any) []map[string]any {
	preferred := []string{"text_config", "language_config", "llm_config", "decoder_config", "language_model", "text", "llm", "model_config", "model"}
	excluded := map[string]bool{
		"vision_config": true, "visual": true, "vision": true, "image": true,
		"audio": true, "multimodal": true, "vit": true, "clip": true,
	}
	var ordered []map[string]any
	var visitPreferred func(map[string]any)
	visitPreferred = func(m map[string]any) {
		ordered = append(ordered, m)
		for _, key := range preferred {
			if sub, ok := m[key].(map[string]any); ok {
				visitPreferred(sub)
			}
		}
	}
	visitPreferred(raw)
	queue := []map[string]any{raw}
	for len(queue) > 0 {
		m := queue[0]
		queue = queue[1:]
		for key, value := range m {
			if excluded[strings.ToLower(key)] {
				continue
			}
			if sub, ok := value.(map[string]any); ok {
				ordered = append(ordered, sub)
				queue = append(queue, sub)
			}
		}
	}
	return ordered
}

func findConfigInt(objects []map[string]any, keys []string) (int, bool) {
	lowered := make([]map[string]any, len(objects))
	for i, obj := range objects {
		m := make(map[string]any, len(obj))
		for key, value := range obj {
			m[strings.ToLower(key)] = value
		}
		lowered[i] = m
	}
	for _, key := range keys {
		for _, obj := range lowered {
			value, ok := obj[key]
			if !ok {
				continue
			}
			if n, ok := configNumber(value); ok && n > 0 {
				return n, true
			}
		}
	}
	return 0, false
}

func configNumber(value any) (int, bool) {
	switch v := value.(type) {
	case float64:
		return int(v), true
	case json.Number:
		n, err := v.Int64()
		if err != nil {
			f, ferr := v.Float64()
			return int(f), ferr == nil
		}
		return int(n), true
	case int:
		return v, true
	case int64:
		return int(v), true
	default:
		return 0, false
	}
}

// TensorPrefix returns the tensor prefix.
func (s *Source) TensorPrefix() string {
	if s == nil {
		return ""
	}
	if s.hasTensorPrefix {
		return s.tensorPrefix
	}
	if s.tensorPrefix != "" {
		return s.tensorPrefix
	}
	names := s.knownTensorNames()
	candidates := []string{"model.llm.", "model.language_model.", "language_model.model.", "model.", ""}
	for _, prefix := range candidates {
		for _, name := range names {
			if name == prefix+"embed.weight" || name == prefix+"embed_tokens.weight" || strings.HasPrefix(name, prefix+"layers.0.") {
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

func (s *Source) knownTensorNames() []string {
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
	if len(set) == 0 && s.local {
		_ = s.loadLocalHeaders()
		s.mu.Lock()
		for _, hdr := range s.headers {
			for name := range hdr.tensors {
				set[name] = true
			}
		}
		s.mu.Unlock()
	}
	if len(set) == 0 && !s.local {
		return s.tensorNames()
	}
	names := make([]string, 0, len(set))
	for name := range set {
		names = append(names, name)
	}
	slices.Sort(names)
	return names
}

// Tokenizer loads the checkpoint tokenizer file.
func (s *Source) Tokenizer() (*eos.HFBPETokenizer, error) {
	if s.local {
		for _, dir := range []string{s.localDirOrDir(), s.Dir} {
			if dir == "" {
				continue
			}
			path := filepath.Join(dir, "tokenizer.json")
			if info, err := os.Stat(path); err == nil && info.Mode().IsRegular() {
				return eos.LoadHFBPETokenizerFromFile(path)
			}
		}
		return nil, fmt.Errorf("tokenizer.json: %w", os.ErrNotExist)
	}
	if s.tokenizerKnown && !s.hasTokenizer {
		return nil, fmt.Errorf("tokenizer.json: %w", os.ErrNotExist)
	}
	path := filepath.Join(s.Dir, "tokenizer.json")
	if err := s.fetch("tokenizer.json", path, 0, 0, 32<<20); err != nil {
		return nil, err
	}
	return eos.LoadHFBPETokenizerFromFile(path)
}

// DownloadedBytes reports bytes received so far.
func (s *Source) DownloadedBytes() int64 { return s.received.Load() }

func (s *Source) tensorPath(name string) string {
	return filepath.Join(s.Dir, fmt.Sprintf("tensor-%x.bin", sha256.Sum256([]byte(name))))
}

func (s *Source) slicePath(shard string, start, size int64) string {
	key := fmt.Sprintf("%s:%d-%d", shard, start, start+size-1)
	return filepath.Join(s.Dir, fmt.Sprintf("%x.bf", sha256.Sum256([]byte(key))))
}

func (s *Source) tmpTensorPath(name string) string {
	return filepath.Join(s.Dir, fmt.Sprintf("tmp-%x.bin", sha256.Sum256([]byte(name))))
}

func (t tensorSpan) slice(index int64) (offset, size int64, err error) {
	if len(t.shape) == 0 || index < 0 || index >= t.shape[0] || t.size%t.shape[0] != 0 {
		return 0, 0, fmt.Errorf("invalid leading-axis slice for %q", t.name)
	}
	size = t.size / t.shape[0]
	return index * size, size, nil
}

func (s *Source) span(name string) (tensorSpan, error) {
	return s.readSpan(name, false)
}

func (s *Source) shardFor(name string) string {
	if s.index.WeightMap != nil {
		if file := s.index.WeightMap[name]; file != "" {
			return file
		}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	files := make([]string, 0, len(s.headers))
	for file := range s.headers {
		files = append(files, file)
	}
	slices.Sort(files)
	for _, file := range files {
		if _, ok := s.headers[file].tensors[name]; ok {
			return file
		}
	}
	return ""
}

func (s *Source) loadLocalHeaders() error {
	dir := s.localDirOrDir()
	entries, err := os.ReadDir(dir)
	if err != nil {
		return err
	}
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".safetensors") {
			continue
		}
		if _, err := s.readShardHeader(entry.Name(), false); err != nil {
			return err
		}
	}
	return nil
}

func (s *Source) readSpan(name string, localOnly bool) (tensorSpan, error) {
	shard := s.shardFor(name)
	if shard == "" && s.local {
		if err := s.loadLocalHeaders(); err == nil {
			shard = s.shardFor(name)
		}
	}
	if shard == "" && !s.local && !localOnly {
		for _, cand := range candidateShards {
			if hdr, err := s.readShardHeader(cand, false); err == nil {
				if _, ok := hdr.tensors[name]; ok {
					shard = cand
					if s.index.WeightMap == nil {
						s.index.WeightMap = map[string]string{}
					}
					s.index.WeightMap[name] = cand
					break
				}
			}
		}
	}
	if shard == "" || filepath.Base(shard) != shard || !strings.HasSuffix(shard, ".safetensors") {
		return tensorSpan{}, fmt.Errorf("invalid checkpoint shard for %q", name)
	}
	header, err := s.readShardHeader(shard, localOnly)
	if err != nil {
		return tensorSpan{}, err
	}
	info, ok := header.tensors[name]
	start, end := info.DataOffsets[0], info.DataOffsets[1]
	const maxTensorBytes = 8 << 30
	if !ok || start < 0 || end <= start || end-start > maxTensorBytes || end > math.MaxInt64-header.base {
		return tensorSpan{}, fmt.Errorf("invalid tensor range for %q in %s", name, shard)
	}
	return tensorSpan{name: name, shard: shard, dtype: info.DType, shape: info.Shape,
		offset: header.base + start, size: end - start}, nil
}

func parseShardHeader(data []byte) (shardHeader, error) {
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(data, &fields); err != nil {
		return shardHeader{}, err
	}
	delete(fields, "__metadata__")
	const maxHeaderBytes = 64 << 20
	if len(data) > maxHeaderBytes {
		return shardHeader{}, fmt.Errorf("invalid safetensors header length %d", len(data))
	}
	header := shardHeader{base: 8 + int64(len(data)), tensors: make(map[string]eos.SafeTensorInfo, len(fields))}
	for name, field := range fields {
		var info eos.SafeTensorInfo
		if err := json.Unmarshal(field, &info); err != nil {
			return shardHeader{}, err
		}
		header.tensors[name] = info
	}
	return header, nil
}

func (s *Source) readShardHeader(file string, localOnly bool) (shardHeader, error) {
	if file == "" || filepath.Base(file) != file || !strings.HasSuffix(file, ".safetensors") {
		return shardHeader{}, fmt.Errorf("invalid shard name %q", file)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.headers == nil {
		s.headers = make(map[string]shardHeader)
	}
	if header, ok := s.headers[file]; ok {
		return header, nil
	}
	const maxHeaderBytes = 64 << 20
	var data []byte
	if s.local {
		path := filepath.Join(s.localDirOrDir(), file)
		f, err := os.Open(path)
		if err != nil {
			return shardHeader{}, err
		}
		defer f.Close()
		var lenBuf [8]byte
		if _, err := io.ReadFull(f, lenBuf[:]); err != nil {
			return shardHeader{}, err
		}
		length := binary.LittleEndian.Uint64(lenBuf[:])
		if length == 0 || length > maxHeaderBytes {
			return shardHeader{}, fmt.Errorf("invalid safetensors header length for %s", file)
		}
		data = make([]byte, length)
		if _, err := io.ReadFull(f, data); err != nil {
			return shardHeader{}, err
		}
	} else if localOnly {
		lengthPath := filepath.Join(s.Dir, file+".len")
		if !sameSize(lengthPath, 8) {
			return shardHeader{}, os.ErrNotExist
		}
		raw, err := os.ReadFile(lengthPath)
		if err != nil {
			return shardHeader{}, err
		}
		length := binary.LittleEndian.Uint64(raw)
		if length == 0 || length > maxHeaderBytes {
			return shardHeader{}, fmt.Errorf("invalid safetensors header length for %s", file)
		}
		path := filepath.Join(s.Dir, file+".header.json")
		if !sameSize(path, int64(length)) {
			return shardHeader{}, os.ErrNotExist
		}
		data, err = os.ReadFile(path)
		if err != nil {
			return shardHeader{}, err
		}
	} else {
		lengthPath := filepath.Join(s.Dir, file+".len")
		if err := s.fetchLocked(file, lengthPath, 0, 8, 8); err != nil {
			return shardHeader{}, err
		}
		raw, err := os.ReadFile(lengthPath)
		if err != nil {
			return shardHeader{}, err
		}
		length := binary.LittleEndian.Uint64(raw)
		if length == 0 || length > maxHeaderBytes {
			return shardHeader{}, fmt.Errorf("invalid safetensors header length for %s", file)
		}
		path := filepath.Join(s.Dir, file+".header.json")
		if err := s.fetchLocked(file, path, 8, int64(length), int64(length)); err != nil {
			return shardHeader{}, err
		}
		data, err = os.ReadFile(path)
		if err != nil {
			return shardHeader{}, err
		}
	}
	header, err := parseShardHeader(data)
	if err != nil {
		return shardHeader{}, err
	}
	s.headers[file] = header
	return header, nil
}

func (s *Source) tensorNames() []string {
	set := map[string]bool{}
	for name := range s.index.WeightMap {
		set[name] = true
	}
	if s.local {
		_ = s.loadLocalHeaders()
	}
	s.mu.Lock()
	for _, hdr := range s.headers {
		for name := range hdr.tensors {
			set[name] = true
		}
	}
	s.mu.Unlock()
	if len(set) == 0 && !s.local {
		for _, cand := range candidateShards {
			if hdr, err := s.readShardHeader(cand, false); err == nil {
				for name := range hdr.tensors {
					set[name] = true
				}
			}
		}
	}
	names := make([]string, 0, len(set))
	for name := range set {
		names = append(names, name)
	}
	slices.Sort(names)
	return names
}

// Read returns a prepared or checkpoint tensor.
func (s *Source) Read(name string, index *int64) (eos.SafeTensorData, error) {
	return s.read(name, index, false)
}

// ReadLocal serves only prepared or local tensors.
func (s *Source) ReadLocal(name string, index *int64) (eos.SafeTensorData, error) {
	return s.read(name, index, true)
}

func readFileRange(path string, offset, size int64) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	raw := make([]byte, size)
	if size == 0 {
		return raw, nil
	}
	if _, err := f.ReadAt(raw, offset); err != nil {
		return nil, err
	}
	return raw, nil
}

func (s *Source) read(name string, index *int64, localOnly bool) (eos.SafeTensorData, error) {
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
	if path := s.tensorPath(name); sameSize(path, t.size) {
		raw, err := readFileRange(path, offset, size)
		if err != nil {
			return eos.SafeTensorData{}, err
		}
		return eos.SafeTensorData{Name: name, SourceFile: t.shard, DType: t.dtype, Shape: shape, ByteLength: size, Bytes: raw}, nil
	}
	if s.local {
		raw, err := readFileRange(filepath.Join(s.localDirOrDir(), t.shard), t.offset+offset, size)
		if err != nil {
			return eos.SafeTensorData{}, err
		}
		return eos.SafeTensorData{Name: name, SourceFile: t.shard, DType: t.dtype, Shape: shape, ByteLength: size, Bytes: raw}, nil
	}
	if localOnly {
		return eos.SafeTensorData{}, os.ErrNotExist
	}
	var path string
	if index != nil {
		path = s.slicePath(t.shard, t.offset+offset, size)
		if err := s.fetch(t.shard, path, t.offset+offset, size, size); err != nil {
			return eos.SafeTensorData{}, fmt.Errorf("%s: %w", name, err)
		}
	} else {
		path = s.tensorPath(name)
		if err := s.fetch(t.shard, path, t.offset, size, size); err != nil {
			return eos.SafeTensorData{}, fmt.Errorf("%s: %w", name, err)
		}
	}
	raw, err := readFileRange(path, 0, size)
	if err != nil {
		return eos.SafeTensorData{}, err
	}
	return eos.SafeTensorData{Name: name, SourceFile: t.shard, DType: t.dtype, Shape: shape, ByteLength: size, Bytes: raw}, nil
}

func sameSize(path string, size int64) bool {
	info, err := os.Stat(path)
	return err == nil && info.Mode().IsRegular() && info.Size() == size
}

func (s *Source) fetch(name, path string, start, size, limit int64) error {
	return s.fetchLocked(name, path, start, size, limit)
}

func (s *Source) fetchLocked(name, path string, start, size, limit int64) error {
	if size > 0 && sameSize(path, size) {
		return nil
	}
	if size == 0 {
		if info, err := os.Stat(path); err == nil && info.Mode().IsRegular() && info.Size() > 0 && info.Size() <= limit {
			return nil
		}
	}
	return s.retry(s.contextOr(), func() error { return s.fetchOnce(name, path, start, size, limit) })
}

func (s *Source) retry(ctx context.Context, fetch func() error) error {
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

func (s *Source) fetchOnce(name, path string, start, size, limit int64) error {
	resp, err := s.openDownload(s.contextOr(), name, start, size)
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
	if ctx == nil {
		ctx = context.Background()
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
