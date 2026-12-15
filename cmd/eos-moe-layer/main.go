// eos-moe-layer checks one layer.
package main

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	eos "m31labs.dev/eos/runtime"
)

type sliceReceipt struct {
	Tensor string  `json:"tensor"`
	Index  *int64  `json:"index"`
	File   string  `json:"file"`
	Shape  []int64 `json:"shape"`
	DType  string  `json:"dtype"`
	Bytes  int64   `json:"bytes"`
	SHA256 string  `json:"sha256"`
}

type remoteWeights struct {
	checkpointURL string
	dir           string
	client        *http.Client
	index         eos.SafeTensorsIndex
	headers       map[string]map[string]eos.SafeTensorInfo
	headerLen     map[string]int64
	used          map[string]sliceReceipt
	transfer      int64
}

func main() {
	modelFlag := flag.String("model", "", "checkpoint model owner/repo")
	revisionFlag := flag.String("revision", "main", "checkpoint revision")
	baseURLFlag := flag.String("base-url", "", "checkpoint base URL")
	tokens := flag.String("tokens", "785,6722,315", "comma-separated token IDs")
	cacheDir := flag.String("cache", filepath.Join(os.TempDir(), "eos-rmoe"), "directory for public weight ranges")
	outputDir := flag.String("out", "", "optional directory for hidden states and a JSON report")
	format := flag.String("experts", "f32", "expert format: f32, q8, or q4")
	flag.Parse()
	if strings.TrimSpace(*modelFlag) == "" && strings.TrimSpace(*baseURLFlag) == "" {
		fmt.Fprintln(os.Stderr, "error: --model or --base-url is required")
		flag.Usage()
		os.Exit(2)
	}
	revision := strings.TrimSpace(*revisionFlag)
	if revision == "" {
		revision = "main"
	}
	checkpointURL := strings.TrimSpace(*baseURLFlag)
	if checkpointURL != "" {
		if !strings.HasSuffix(checkpointURL, "/") {
			checkpointURL += "/"
		}
	} else {
		checkpointURL = "https://huggingface.co/" + strings.TrimSpace(*modelFlag) + "/resolve/" + revision + "/"
	}
	if err := run(*tokens, *cacheDir, *outputDir, *format, strings.TrimSpace(*modelFlag), revision, checkpointURL); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run(rawTokens, cacheDir, outputDir, format, model, revision, checkpointURL string) error {
	model = strings.TrimSpace(model)
	revision = strings.TrimSpace(revision)
	if revision == "" {
		revision = "main"
	}
	checkpointURL = strings.TrimSpace(checkpointURL)
	if checkpointURL == "" {
		if model == "" {
			return fmt.Errorf("--model or --base-url is required")
		}
		checkpointURL = "https://huggingface.co/" + model + "/resolve/" + revision + "/"
	}
	if !strings.HasSuffix(checkpointURL, "/") {
		checkpointURL += "/"
	}
	start := time.Now()
	var tokens []int64
	for _, raw := range strings.Split(rawTokens, ",") {
		token, err := strconv.ParseInt(strings.TrimSpace(raw), 10, 32)
		if err != nil || token < 0 {
			return fmt.Errorf("invalid token ID %q", raw)
		}
		tokens = append(tokens, token)
	}
	if len(tokens) > 16 {
		return fmt.Errorf("this layer check accepts up to 16 tokens")
	}
	precision, err := eos.ParseWeightQuantFormat(format)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(cacheDir, 0o755); err != nil {
		return err
	}
	w := &remoteWeights{checkpointURL: checkpointURL, dir: cacheDir, client: &http.Client{Timeout: 90 * time.Second}, headers: make(map[string]map[string]eos.SafeTensorInfo),
		headerLen: make(map[string]int64), used: make(map[string]sliceReceipt)}
	for _, file := range []string{"config.json", "model.safetensors.index.json"} {
		if _, err := w.download(file, "", file, 2<<20); err != nil {
			return err
		}
	}
	w.index, err = eos.ReadSafeTensorsIndex(filepath.Join(cacheDir, "model.safetensors.index.json"))
	if err != nil {
		return err
	}
	cfg, err := eos.ReadRecurrentMoETextConfig(filepath.Join(cacheDir, "config.json"))
	if err != nil {
		return err
	}
	layer, err := eos.NewRecurrentMoELinearLayer(cfg, 0, w.read, eos.RecurrentMoEMoEOptions{ExpertFormat: precision, CacheBytes: 256 << 20})
	if err != nil {
		return err
	}
	state := layer.NewState()
	embedName := ""
	for _, prefix := range []string{"model.language_model.", "model.llm.", "language_model.model.", "model.", ""} {
		candidate := prefix + "embed_tokens.weight"
		if _, ok := w.index.WeightMap[candidate]; ok {
			embedName = candidate
			break
		}
	}
	if embedName == "" {
		embedName = eos.ResolveRecurrentMoETensorPrefix(w.read, "") + "embed_tokens.weight"
	}
	var routes [][]eos.RecurrentMoERoute
	var hidden []float32
	for _, token := range tokens {
		embed, err := w.read(embedName, &token)
		if err != nil {
			return err
		}
		if embed.DType != "BF16" || len(embed.Shape) != 1 || embed.Shape[0] != int64(cfg.HiddenSize) {
			return fmt.Errorf("unexpected RecurrentMoE embedding row layout: %s %v", embed.DType, embed.Shape)
		}
		streams := make([]float32, cfg.HiddenSize*cfg.ResidualStreams)
		for i := range streams[:cfg.HiddenSize] {
			streams[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(embed.Bytes[i*2:])) << 16)
		}
		for i := 1; i < cfg.ResidualStreams; i++ {
			copy(streams[i*cfg.HiddenSize:], streams[:cfg.HiddenSize])
		}
		route, err := layer.ForwardToken(streams, streams, state)
		if err != nil {
			return err
		}
		routes = append(routes, route)
		hidden = append(hidden, streams...)
		fmt.Fprintf(os.Stderr, "token %d position=%d experts=%v\n", token, state.Position(), route)
	}
	report := map[string]any{"model": model, "revision": revision, "checkpoint_url": checkpointURL, "backend": "eos_go_cpu", "layer": 0,
		"tokens": tokens, "routing": routes, "expert_format": precision, "elapsed_seconds": time.Since(start).Seconds(),
		"weight_range_bytes_downloaded": w.transfer, "weight_ranges": w.used}
	encoded, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		return err
	}
	if outputDir != "" {
		if err := os.MkdirAll(outputDir, 0o755); err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(outputDir, "report.json"), append(encoded, '\n'), 0o644); err != nil {
			return err
		}
		data := make([]byte, 0, 4*len(hidden))
		for _, x := range hidden {
			data = binary.LittleEndian.AppendUint32(data, math.Float32bits(x))
		}
		return os.WriteFile(filepath.Join(outputDir, "hidden.f32"), data, 0o644)
	}
	fmt.Println(string(encoded))
	return nil
}

func (w *remoteWeights) read(name string, index *int64) (eos.SafeTensorData, error) {
	file := w.index.WeightMap[name]
	if file == "" || filepath.Base(file) != file || !strings.HasSuffix(file, ".safetensors") {
		return eos.SafeTensorData{}, fmt.Errorf("invalid source shard for %q", name)
	}
	if w.headers[file] == nil {
		if err := w.loadHeader(file); err != nil {
			return eos.SafeTensorData{}, err
		}
	}
	info, ok := w.headers[file][name]
	if !ok {
		return eos.SafeTensorData{}, fmt.Errorf("missing tensor %q in %s", name, file)
	}
	shape := info.Shape
	start, end := info.DataOffsets[0], info.DataOffsets[1]
	if start < 0 || end <= start {
		return eos.SafeTensorData{}, fmt.Errorf("invalid offsets for %q", name)
	}
	size := end - start
	if index != nil {
		if len(shape) == 0 || *index < 0 || *index >= shape[0] || size%shape[0] != 0 {
			return eos.SafeTensorData{}, fmt.Errorf("invalid leading-axis index for %q shape %v", name, shape)
		}
		size /= shape[0]
		shape = shape[1:]
		start += *index * size
	}
	if size < 1 || size > 128<<20 || start > math.MaxInt64-w.headerLen[file]-size {
		return eos.SafeTensorData{}, fmt.Errorf("tensor range outside the layer check limits for %q", name)
	}
	start += w.headerLen[file]
	byteRange := fmt.Sprintf("%d-%d", start, start+size-1)
	key := fmt.Sprintf("%x.bf", sha256.Sum256([]byte(file+":"+byteRange)))
	data, err := w.download(file, byteRange, key, size)
	if err != nil {
		return eos.SafeTensorData{}, err
	}
	if int64(len(data)) != size {
		return eos.SafeTensorData{}, fmt.Errorf("tensor range %q has %d bytes, want %d", name, len(data), size)
	}
	var savedIndex *int64
	if index != nil {
		v := *index
		savedIndex = &v
	}
	w.used[key] = sliceReceipt{Tensor: name, Index: savedIndex, File: key, DType: info.DType, Shape: shape,
		Bytes: size, SHA256: fmt.Sprintf("%x", sha256.Sum256(data))}
	return eos.SafeTensorData{Name: name, DType: info.DType, Shape: shape, SourceFile: file, ByteOffset: start, ByteLength: size, Bytes: data}, nil
}

func (w *remoteWeights) loadHeader(file string) error {
	first, err := w.download(file, "0-7", file+".len", 8)
	if err != nil {
		return err
	}
	if len(first) != 8 {
		return fmt.Errorf("invalid header prefix for %s", file)
	}
	size := binary.LittleEndian.Uint64(first)
	if size == 0 || size > 2<<20 {
		return fmt.Errorf("invalid header length for %s", file)
	}
	header, err := w.download(file, fmt.Sprintf("8-%d", size+7), file+".header.json", int64(size))
	if err != nil {
		return err
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(header, &raw); err != nil {
		return err
	}
	delete(raw, "__metadata__")
	info := make(map[string]eos.SafeTensorInfo, len(raw))
	for name, value := range raw {
		var tensor eos.SafeTensorInfo
		if err := json.Unmarshal(value, &tensor); err != nil {
			return err
		}
		info[name] = tensor
	}
	w.headers[file], w.headerLen[file] = info, int64(size)+8
	return nil
}

func (w *remoteWeights) download(file, byteRange, key string, limit int64) ([]byte, error) {
	path := filepath.Join(w.dir, key)
	if cached, err := os.Stat(path); err == nil {
		if cached.Size() < 1 || cached.Size() > limit {
			return nil, fmt.Errorf("invalid cache file size for %s", path)
		}
		return os.ReadFile(path)
	} else if !os.IsNotExist(err) {
		return nil, err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 85*time.Second)
	defer cancel()
	address := w.checkpointURL + url.PathEscape(file)
	if byteRange != "" {
		address += "?download=true&eos_range=" + byteRange
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, address, nil)
	if err != nil {
		return nil, err
	}
	if byteRange != "" {
		req.Header.Set("Range", "bytes="+byteRange)
	}
	resp, err := w.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if byteRange == "" && resp.StatusCode != http.StatusOK || byteRange != "" && (resp.StatusCode != http.StatusPartialContent ||
		!strings.HasPrefix(resp.Header.Get("Content-Range"), "bytes "+byteRange+"/")) {
		return nil, fmt.Errorf("unexpected HTTP %d for %s range %q", resp.StatusCode, file, byteRange)
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > limit || byteRange != "" && int64(len(data)) != limit {
		return nil, fmt.Errorf("unexpected response length %d from %s", len(data), file)
	}
	tmp, err := os.CreateTemp(w.dir, ".weight-*")
	if err != nil {
		return nil, err
	}
	defer os.Remove(tmp.Name())
	_, writeErr := tmp.Write(data)
	closeErr := tmp.Close()
	if writeErr != nil {
		return nil, writeErr
	}
	if closeErr != nil {
		return nil, closeErr
	}
	if err := os.Rename(tmp.Name(), path); err != nil {
		return nil, err
	}
	if strings.HasSuffix(key, ".bf") {
		w.transfer += int64(len(data))
	}
	return data, nil
}
