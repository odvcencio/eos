package eosruntime

import (
	"bufio"
	"compress/gzip"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"math/bits"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"
)

const (
	tokenShardMagic      = "EOSK"
	tokenShardVersion    = uint32(1)
	tokenShardHeaderSize = 4096
)

// TokenShardHeader describes one self-contained .etok pre-tokenized binary shard.
type TokenShardHeader struct {
	Version         int    `json:"version"`
	VocabSize       int    `json:"vocab_size"`
	EOSTokenID      int32  `json:"eos_token_id"`
	PADTokenID      int32  `json:"pad_token_id"`
	TokenizerSHA256 string `json:"tokenizer_sha256,omitempty"`
	NumTokens       int64  `json:"num_tokens"`
	NumDocs         int64  `json:"num_docs"`
	HasTargets      bool   `json:"has_targets"`
	Seed            int64  `json:"seed,omitempty"`
}

// TokenizeCorpusConfig configures streaming parallel corpus tokenization into .etok shards.
type TokenizeCorpusConfig struct {
	CorpusPaths       []string
	TokenizerPath     string
	OutDir            string
	MaxTokensPerShard int64
	MaskPrompt        bool
	Workers           int
	Seed              int64
}

// TokenizeCorpusReport summarizes a completed streaming tokenization job.
type TokenizeCorpusReport struct {
	Status          string   `json:"status"`
	OutDir          string   `json:"out_dir"`
	VocabSize       int      `json:"vocab_size"`
	TokenizerSHA256 string   `json:"tokenizer_sha256"`
	MaskPrompt      bool     `json:"mask_prompt"`
	ShardsWritten   int      `json:"shards_written"`
	ShardPaths      []string `json:"shard_paths"`
	TotalDocs       int64    `json:"total_docs"`
	TotalTokens     int64    `json:"total_tokens"`
	TotalBytes      int64    `json:"total_bytes"`
	TokensPerSecond float64  `json:"tokens_per_second"`
	ElapsedSeconds  float64  `json:"elapsed_seconds"`
}

// TokenShardWriter writes packed binary .etok token shards with atomic rollover and finalize.
type TokenShardWriter struct {
	outDir            string
	maxTokensPerShard int64
	headerTemplate    TokenShardHeader

	shardIdx   int
	curFile    *os.File
	curTmpPath string
	curOutPath string
	bw         *bufio.Writer
	curTokens  int64
	curDocs    int64

	ShardPaths  []string
	TotalTokens int64
	TotalDocs   int64
	TotalBytes  int64
}

// NewTokenShardWriter creates an auto-rolling .etok shard writer in outDir.
func NewTokenShardWriter(outDir string, maxTokensPerShard int64, tmpl TokenShardHeader) (*TokenShardWriter, error) {
	if strings.TrimSpace(outDir) == "" {
		return nil, fmt.Errorf("TokenShardWriter: outDir is required")
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return nil, fmt.Errorf("create shard dir %q: %w", outDir, err)
	}
	if maxTokensPerShard <= 0 {
		maxTokensPerShard = 100_000_000
	}
	tmpl.Version = int(tokenShardVersion)
	return &TokenShardWriter{
		outDir:            outDir,
		maxTokensPerShard: maxTokensPerShard,
		headerTemplate:    tmpl,
	}, nil
}

func (w *TokenShardWriter) openNextShard() error {
	name := fmt.Sprintf("shard_%04d.etok", w.shardIdx)
	outPath := filepath.Join(w.outDir, name)
	tmp, err := os.CreateTemp(w.outDir, fmt.Sprintf(".%s.*.tmp", name))
	if err != nil {
		return fmt.Errorf("create temp shard %q: %w", outPath, err)
	}
	var hdrPad [tokenShardHeaderSize]byte
	if _, err := tmp.Write(hdrPad[:]); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmp.Name())
		return err
	}
	w.curFile = tmp
	w.curTmpPath = tmp.Name()
	w.curOutPath = outPath
	w.bw = bufio.NewWriterSize(tmp, 4<<20)
	w.curTokens = 0
	w.curDocs = 0
	w.shardIdx++
	return nil
}

func (w *TokenShardWriter) finalizeCurrentShard() error {
	if w.curFile == nil {
		return nil
	}
	if err := w.bw.Flush(); err != nil {
		tmpPath := w.curTmpPath
		_ = w.curFile.Close()
		w.curFile = nil
		_ = os.Remove(tmpPath)
		return err
	}
	hdr := w.headerTemplate
	hdr.NumTokens = w.curTokens
	hdr.NumDocs = w.curDocs
	hdrBytes, err := marshalTokenShardPrefix(hdr)
	if err != nil {
		tmpPath := w.curTmpPath
		_ = w.curFile.Close()
		w.curFile = nil
		_ = os.Remove(tmpPath)
		return err
	}
	if _, err := w.curFile.WriteAt(hdrBytes, 0); err != nil {
		tmpPath := w.curTmpPath
		_ = w.curFile.Close()
		w.curFile = nil
		_ = os.Remove(tmpPath)
		return err
	}
	info, err := w.curFile.Stat()
	var shardSize int64
	if err == nil {
		shardSize = info.Size()
	}
	tmpPath := w.curTmpPath
	outPath := w.curOutPath
	if err := w.curFile.Close(); err != nil {
		w.curFile = nil
		_ = os.Remove(tmpPath)
		return err
	}
	w.curFile = nil
	if err := os.Rename(tmpPath, outPath); err != nil {
		_ = os.Remove(tmpPath)
		return err
	}
	w.ShardPaths = append(w.ShardPaths, outPath)
	w.TotalBytes += shardSize
	return nil
}

func marshalTokenShardPrefix(hdr TokenShardHeader) ([]byte, error) {
	hdr.Version = int(tokenShardVersion)
	jsonBytes, err := json.Marshal(hdr)
	if err != nil {
		return nil, err
	}
	if 16+len(jsonBytes) > tokenShardHeaderSize {
		return nil, fmt.Errorf("token shard JSON header too large: %d > %d", len(jsonBytes), tokenShardHeaderSize-16)
	}
	buf := make([]byte, tokenShardHeaderSize)
	copy(buf[0:4], tokenShardMagic)
	binary.LittleEndian.PutUint32(buf[4:8], tokenShardVersion)
	binary.LittleEndian.PutUint32(buf[8:12], uint32(len(jsonBytes)))
	binary.LittleEndian.PutUint32(buf[12:16], uint32(tokenShardHeaderSize))
	copy(buf[16:], jsonBytes)
	return buf, nil
}

func readTokenShardHeaderAtZero(f *os.File) (TokenShardHeader, int64, error) {
	var prefix [tokenShardHeaderSize]byte
	if _, err := io.ReadFull(io.NewSectionReader(f, 0, tokenShardHeaderSize), prefix[:]); err != nil {
		return TokenShardHeader{}, 0, fmt.Errorf("read token shard header: %w", err)
	}
	if string(prefix[0:4]) != tokenShardMagic {
		return TokenShardHeader{}, 0, fmt.Errorf("invalid token shard magic %q", string(prefix[0:4]))
	}
	ver := binary.LittleEndian.Uint32(prefix[4:8])
	if ver != tokenShardVersion {
		return TokenShardHeader{}, 0, fmt.Errorf("unsupported token shard version %d", ver)
	}
	jsonLen := binary.LittleEndian.Uint32(prefix[8:12])
	dataOff := binary.LittleEndian.Uint32(prefix[12:16])
	if jsonLen == 0 || int(16+jsonLen) > tokenShardHeaderSize || dataOff < tokenShardHeaderSize {
		return TokenShardHeader{}, 0, fmt.Errorf("corrupt token shard header lengths (jsonLen=%d dataOff=%d)", jsonLen, dataOff)
	}
	var hdr TokenShardHeader
	if err := json.Unmarshal(prefix[16:16+jsonLen], &hdr); err != nil {
		return TokenShardHeader{}, 0, fmt.Errorf("unmarshal token shard header: %w", err)
	}
	return hdr, int64(dataOff), nil
}

// AppendDoc writes one tokenized document to the active .etok shard, rolling to a new shard if full.
func (w *TokenShardWriter) AppendDoc(ids []int32, promptBoundary int) error {
	if len(ids) == 0 {
		return nil
	}
	if w.curFile != nil && w.curTokens > 0 && w.curTokens+int64(len(ids)) > w.maxTokensPerShard {
		if err := w.finalizeCurrentShard(); err != nil {
			return err
		}
	}
	if w.curFile == nil {
		if err := w.openNextShard(); err != nil {
			return err
		}
	}

	var buf [8]byte
	if !w.headerTemplate.HasTargets {
		for _, tokID := range ids {
			binary.LittleEndian.PutUint32(buf[0:4], uint32(tokID))
			if _, err := w.bw.Write(buf[0:4]); err != nil {
				return err
			}
		}
	} else {
		n := len(ids)
		for i := 0; i < n; i++ {
			var tgt int32 = -100
			if i+1 < n {
				if promptBoundary < 0 || (i+1) > promptBoundary {
					tgt = ids[i+1]
				}
			}
			binary.LittleEndian.PutUint32(buf[0:4], uint32(ids[i]))
			binary.LittleEndian.PutUint32(buf[4:8], uint32(tgt))
			if _, err := w.bw.Write(buf[:]); err != nil {
				return err
			}
		}
	}

	w.curTokens += int64(len(ids))
	w.curDocs++
	w.TotalTokens += int64(len(ids))
	w.TotalDocs++
	return nil
}

// Close flushes and finalizes any open shard file.
func (w *TokenShardWriter) Close() error {
	return w.finalizeCurrentShard()
}

type openTokenShard struct {
	path       string
	file       *os.File
	hdr        TokenShardHeader
	dataOffset int64
	seqStart   int64
	seqCount   int64
}

// TokenShardDataset streams sequences on demand from one or more .etok binary shards using ReadAt.
type TokenShardDataset struct {
	shards    []openTokenShard
	seqLen    int
	seed      int64
	vocabSize int
	eosID     int32
	padID     int32
	totalSeqs int64
	totalToks int64
}

// IsTokenShardCorpus returns true if every resolved path in paths is a .etok file (or directory containing .etok files).
func IsTokenShardCorpus(paths []string) bool {
	if len(paths) == 0 {
		return false
	}
	files, err := resolveTokenShardFiles(paths)
	if err != nil || len(files) == 0 {
		return false
	}
	for _, f := range files {
		if !strings.HasSuffix(strings.ToLower(f), ".etok") {
			return false
		}
	}
	return true
}

func resolveTokenShardFiles(paths []string) ([]string, error) {
	var files []string
	for _, raw := range paths {
		p := strings.TrimSpace(raw)
		if p == "" {
			continue
		}
		info, err := os.Stat(p)
		if err != nil {
			return nil, err
		}
		if !info.IsDir() {
			files = append(files, p)
			continue
		}
		var dirShards []string
		err = filepath.WalkDir(p, func(sub string, d fs.DirEntry, walkErr error) error {
			if walkErr != nil {
				return walkErr
			}
			if d.IsDir() {
				if strings.HasPrefix(d.Name(), ".") && sub != p {
					return filepath.SkipDir
				}
				return nil
			}
			if strings.HasSuffix(strings.ToLower(sub), ".etok") {
				dirShards = append(dirShards, sub)
			} else if !strings.HasPrefix(d.Name(), ".") {
				return fmt.Errorf("directory %q contains non-.etok file %q", p, sub)
			}
			return nil
		})
		if err != nil {
			return nil, err
		}
		files = append(files, dirShards...)
	}
	sort.Strings(files)
	return files, nil
}

// OpenTokenShardDataset opens a directory or list of .etok files for zero-RAM streaming batch reads.
func OpenTokenShardDataset(paths []string, seqLen int, seed int64) (*TokenShardDataset, error) {
	if seqLen <= 0 {
		return nil, fmt.Errorf("seqLen must be > 0, got %d", seqLen)
	}
	files, err := resolveTokenShardFiles(paths)
	if err != nil {
		return nil, err
	}
	if len(files) == 0 {
		return nil, fmt.Errorf("no .etok files found in %v", paths)
	}
	ds := &TokenShardDataset{
		shards: make([]openTokenShard, 0, len(files)),
		seqLen: seqLen,
		seed:   seed,
	}
	closeOnErr := true
	defer func() {
		if closeOnErr {
			_ = ds.Close()
		}
	}()

	var seqCursor int64
	for i, path := range files {
		f, err := os.Open(path)
		if err != nil {
			return nil, fmt.Errorf("open shard %q: %w", path, err)
		}
		hdr, dataOff, err := readTokenShardHeaderAtZero(f)
		if err != nil {
			_ = f.Close()
			return nil, fmt.Errorf("read shard %q: %w", path, err)
		}
		if i == 0 {
			ds.vocabSize = hdr.VocabSize
			ds.eosID = hdr.EOSTokenID
			ds.padID = hdr.PADTokenID
		} else if hdr.VocabSize != ds.vocabSize {
			_ = f.Close()
			return nil, fmt.Errorf("shard %q vocab_size=%d mismatches first shard vocab_size=%d", path, hdr.VocabSize, ds.vocabSize)
		}
		var nSeq int64
		if hdr.NumTokens >= 2 {
			nSeq = (hdr.NumTokens + int64(seqLen) - 1) / int64(seqLen)
		}
		if nSeq == 0 {
			_ = f.Close()
			continue
		}
		ds.shards = append(ds.shards, openTokenShard{
			path:       path,
			file:       f,
			hdr:        hdr,
			dataOffset: dataOff,
			seqStart:   seqCursor,
			seqCount:   nSeq,
		})
		seqCursor += nSeq
		ds.totalToks += hdr.NumTokens
	}
	if seqCursor == 0 {
		return nil, fmt.Errorf("no valid training sequences in .etok shards %v", paths)
	}
	ds.totalSeqs = seqCursor
	closeOnErr = false
	return ds, nil
}

func (ds *TokenShardDataset) Close() error {
	if ds == nil {
		return nil
	}
	var firstErr error
	for i := range ds.shards {
		if ds.shards[i].file != nil {
			if err := ds.shards[i].file.Close(); err != nil && firstErr == nil {
				firstErr = err
			}
			ds.shards[i].file = nil
		}
	}
	return firstErr
}

func (ds *TokenShardDataset) VocabSize() int      { return ds.vocabSize }
func (ds *TokenShardDataset) TotalTokens() int64  { return ds.totalToks }
func (ds *TokenShardDataset) TotalSequences() int64 { return ds.totalSeqs }
func (ds *TokenShardDataset) ShardCount() int     { return len(ds.shards) }

func gcdInt64(a, b int64) int64 {
	if a < 0 {
		a = -a
	}
	if b < 0 {
		b = -b
	}
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

func permSeq(idx, totalSeqs, seed int64) int64 {
	if totalSeqs <= 1 {
		return 0
	}
	epoch := idx / totalSeqs
	pos := idx % totalSeqs
	if pos < 0 {
		pos += totalSeqs
	}
	stride := int64(float64(totalSeqs) * 0.6180339887498949)
	if stride < 1 {
		stride = 1
	}
	for gcdInt64(stride, totalSeqs) != 1 {
		stride++
		if stride >= totalSeqs {
			stride = 1
			break
		}
	}
	offset := int64(uint64(seed^((epoch+1)*0x517cc1b727220a95)) % uint64(totalSeqs))
	hi, lo := bits.Mul64(uint64(pos), uint64(stride))
	_, rem := bits.Div64(hi, lo, uint64(totalSeqs))
	return (int64(rem) + offset) % totalSeqs
}

func (ds *TokenShardDataset) locateSeq(globalSeqIdx int64) (int, int64) {
	lo, hi := 0, len(ds.shards)-1
	for lo <= hi {
		mid := (lo + hi) / 2
		s := &ds.shards[mid]
		if globalSeqIdx < s.seqStart {
			hi = mid - 1
		} else if globalSeqIdx >= s.seqStart+s.seqCount {
			lo = mid + 1
		} else {
			return mid, globalSeqIdx - s.seqStart
		}
	}
	return 0, 0
}

// ReadBatch streams batchSize sequences starting at cursor via deterministic per-epoch permutation.
func (ds *TokenShardDataset) ReadBatch(cursor int64, batchSize int) (tokens, targets []int32, nextCursor int64, err error) {
	if ds == nil || len(ds.shards) == 0 {
		return nil, nil, 0, fmt.Errorf("closed or empty TokenShardDataset")
	}
	if batchSize <= 0 {
		return nil, nil, cursor, fmt.Errorf("batchSize must be > 0, got %d", batchSize)
	}
	seqLen := ds.seqLen
	tokens = make([]int32, batchSize*seqLen)
	targets = make([]int32, batchSize*seqLen)

	rawBuf := make([]byte, (seqLen+1)*8)
	for b := 0; b < batchSize; b++ {
		permIdx := permSeq(cursor+int64(b), ds.totalSeqs, ds.seed)
		shardIdx, localSeq := ds.locateSeq(permIdx)
		sh := &ds.shards[shardIdx]
		dstOff := b * seqLen
		tokOff := localSeq * int64(seqLen)

		if !sh.hdr.HasTargets {
			wantToks := int64(seqLen + 1)
			avail := sh.hdr.NumTokens - tokOff
			if avail > wantToks {
				avail = wantToks
			}
			if avail < 0 {
				avail = 0
			}
			byteLen := int(avail * 4)
			if byteLen > 0 {
				if _, readErr := sh.file.ReadAt(rawBuf[:byteLen], sh.dataOffset+tokOff*4); readErr != nil && readErr != io.EOF {
					return nil, nil, 0, fmt.Errorf("read shard %q seq %d: %w", sh.path, localSeq, readErr)
				}
			}
			for i := 0; i < seqLen; i++ {
				if int64(i) < avail {
					tok := int32(binary.LittleEndian.Uint32(rawBuf[i*4:]))
					tokens[dstOff+i] = tok
					if int64(i+1) < avail && tok != sh.hdr.EOSTokenID {
						targets[dstOff+i] = int32(binary.LittleEndian.Uint32(rawBuf[(i+1)*4:]))
					} else {
						targets[dstOff+i] = -100
					}
				} else {
					tokens[dstOff+i] = sh.hdr.PADTokenID
					targets[dstOff+i] = -100
				}
			}
		} else {
			wantToks := int64(seqLen)
			avail := sh.hdr.NumTokens - tokOff
			if avail > wantToks {
				avail = wantToks
			}
			if avail < 0 {
				avail = 0
			}
			byteLen := int(avail * 8)
			if byteLen > 0 {
				if _, readErr := sh.file.ReadAt(rawBuf[:byteLen], sh.dataOffset+tokOff*8); readErr != nil && readErr != io.EOF {
					return nil, nil, 0, fmt.Errorf("read shard %q target seq %d: %w", sh.path, localSeq, readErr)
				}
			}
			for i := 0; i < seqLen; i++ {
				if int64(i) < avail {
					tokens[dstOff+i] = int32(binary.LittleEndian.Uint32(rawBuf[i*8:]))
					targets[dstOff+i] = int32(binary.LittleEndian.Uint32(rawBuf[i*8+4:]))
				} else {
					tokens[dstOff+i] = sh.hdr.PADTokenID
					targets[dstOff+i] = -100
				}
			}
		}
	}
	return tokens, targets, cursor + int64(batchSize), nil
}

func resolveRawCorpusInputFiles(paths []string) ([]string, error) {
	if len(paths) == 0 {
		return nil, fmt.Errorf("at least one corpus path is required")
	}
	var resolved []string
	for _, raw := range paths {
		p := strings.TrimSpace(raw)
		if p == "" {
			continue
		}
		info, err := os.Stat(p)
		if err != nil {
			return nil, fmt.Errorf("stat corpus %q: %w", p, err)
		}
		if !info.IsDir() {
			resolved = append(resolved, p)
			continue
		}
		err = filepath.WalkDir(p, func(sub string, d fs.DirEntry, walkErr error) error {
			if walkErr != nil {
				return walkErr
			}
			if d.IsDir() {
				if strings.HasPrefix(d.Name(), ".") && sub != p {
					return filepath.SkipDir
				}
				return nil
			}
			resolved = append(resolved, sub)
			return nil
		})
		if err != nil {
			return nil, fmt.Errorf("walk corpus dir %q: %w", p, err)
		}
	}
	sort.Strings(resolved)
	if len(resolved) == 0 {
		return nil, fmt.Errorf("no input files found in %v", paths)
	}
	return resolved, nil
}

func parseCorpusRecordLine(line string) (CorpusSample, bool, error) {
	line = strings.TrimSpace(line)
	if line == "" {
		return CorpusSample{}, false, nil
	}
	if !strings.HasPrefix(line, "{") {
		return CorpusSample{Text: line}, true, nil
	}
	var rec CorpusSample
	if err := json.Unmarshal([]byte(line), &rec); err != nil {
		return CorpusSample{}, false, err
	}
	if rec.Text == "" {
		if rec.FIMPrefix != "" || rec.FIMSuffix != "" || rec.FIMMiddle != "" {
			rec.Text = fmt.Sprintf("<|repo_ctx|>%s\n<|fim_prefix|>%s<|fim_suffix|>%s<|fim_middle|>%s",
				rec.RepoCtx, rec.FIMPrefix, rec.FIMSuffix, rec.FIMMiddle)
		} else if rec.Before != "" || rec.Edit != "" {
			rec.Text = fmt.Sprintf("<|repo_ctx|>%s\n<|file|>%s\n<|before|>%s\n<|task|>%s\n<|edit|>%s",
				rec.RepoCtx, rec.File, rec.Before, rec.Task, rec.Edit)
		}
	}
	if strings.TrimSpace(rec.Text) == "" {
		return CorpusSample{}, false, nil
	}
	return rec, true, nil
}

// TokenizeCorpusToShards streams .jsonl, .jsonl.gz, or text files in bounded memory and writes .etok binary shards.
func TokenizeCorpusToShards(cfg TokenizeCorpusConfig) (TokenizeCorpusReport, error) {
	started := time.Now()
	if strings.TrimSpace(cfg.TokenizerPath) == "" {
		return TokenizeCorpusReport{}, fmt.Errorf("TokenizerPath is required")
	}
	if strings.TrimSpace(cfg.OutDir) == "" {
		return TokenizeCorpusReport{}, fmt.Errorf("OutDir is required")
	}
	tokBytes, err := os.ReadFile(cfg.TokenizerPath)
	if err != nil {
		return TokenizeCorpusReport{}, fmt.Errorf("read tokenizer %q: %w", cfg.TokenizerPath, err)
	}
	tok, err := LoadHFBPETokenizerFromBytes(tokBytes)
	if err != nil {
		return TokenizeCorpusReport{}, fmt.Errorf("load tokenizer %q: %w", cfg.TokenizerPath, err)
	}
	sum := sha256.Sum256(tokBytes)
	tokSHA := hex.EncodeToString(sum[:])

	files, err := resolveRawCorpusInputFiles(cfg.CorpusPaths)
	if err != nil {
		return TokenizeCorpusReport{}, err
	}

	eosID, padID, _ := resolveSpecialTokenIDs(tok)
	fimMiddleID, hasFIMMiddle := tok.TokenID("<|fim_middle|>")
	editID, hasEdit := tok.TokenID("<|edit|>")

	writer, err := NewTokenShardWriter(cfg.OutDir, cfg.MaxTokensPerShard, TokenShardHeader{
		VocabSize:       tok.VocabSize(),
		EOSTokenID:      eosID,
		PADTokenID:      padID,
		TokenizerSHA256: tokSHA,
		HasTargets:      cfg.MaskPrompt,
		Seed:            cfg.Seed,
	})
	if err != nil {
		return TokenizeCorpusReport{}, err
	}
	defer writer.Close()

	workers := cfg.Workers
	if workers <= 0 {
		workers = runtime.NumCPU()
	}
	if workers < 1 {
		workers = 1
	}

	const batchSizeDocs = 256
	flushBatch := func(batch []CorpusSample) error {
		if len(batch) == 0 {
			return nil
		}
		encoded := make([][]int32, len(batch))
		boundaries := make([]int, len(batch))
		wCount := min(workers, len(batch))
		if wCount <= 1 || len(batch) < 8 {
			for i, s := range batch {
				encoded[i], boundaries[i] = encodeTLMCorpusSample(s, tok, cfg.MaskPrompt, eosID, fimMiddleID, hasFIMMiddle, editID, hasEdit)
			}
		} else {
			var wg sync.WaitGroup
			wg.Add(wCount)
			for w := 0; w < wCount; w++ {
				go func(wid int) {
					defer wg.Done()
					for i := wid; i < len(batch); i += wCount {
						encoded[i], boundaries[i] = encodeTLMCorpusSample(batch[i], tok, cfg.MaskPrompt, eosID, fimMiddleID, hasFIMMiddle, editID, hasEdit)
					}
				}(w)
			}
			wg.Wait()
		}
		for i, ids := range encoded {
			if len(ids) == 0 {
				continue
			}
			if err := writer.AppendDoc(ids, boundaries[i]); err != nil {
				return err
			}
		}
		return nil
	}

	batch := make([]CorpusSample, 0, batchSizeDocs)
	for _, filePath := range files {
		lower := strings.ToLower(filePath)
		switch {
		case strings.HasSuffix(lower, ".jsonl") || strings.HasSuffix(lower, ".jsonl.gz") || strings.HasSuffix(lower, ".json.gz"):
			f, err := os.Open(filePath)
			if err != nil {
				return TokenizeCorpusReport{}, fmt.Errorf("open corpus %q: %w", filePath, err)
			}
			var reader io.Reader = f
			var gz *gzip.Reader
			if strings.HasSuffix(lower, ".gz") {
				gz, err = gzip.NewReader(f)
				if err != nil {
					_ = f.Close()
					return TokenizeCorpusReport{}, fmt.Errorf("gzip reader %q: %w", filePath, err)
				}
				reader = gz
			}
			scanner := bufio.NewScanner(reader)
			scanner.Buffer(make([]byte, 0, 64*1024), 32*1024*1024)
			lineNo := 0
			for scanner.Scan() {
				lineNo++
				rec, ok, parseErr := parseCorpusRecordLine(scanner.Text())
				if parseErr != nil {
					if gz != nil {
						_ = gz.Close()
					}
					_ = f.Close()
					return TokenizeCorpusReport{}, fmt.Errorf("%s:%d: parse line: %w", filePath, lineNo, parseErr)
				}
				if !ok {
					continue
				}
				batch = append(batch, rec)
				if len(batch) >= batchSizeDocs {
					if err := flushBatch(batch); err != nil {
						if gz != nil {
							_ = gz.Close()
						}
						_ = f.Close()
						return TokenizeCorpusReport{}, err
					}
					batch = batch[:0]
				}
			}
			scanErr := scanner.Err()
			if gz != nil {
				_ = gz.Close()
			}
			_ = f.Close()
			if scanErr != nil {
				return TokenizeCorpusReport{}, fmt.Errorf("scan %q: %w", filePath, scanErr)
			}

		default:
			raw, err := os.ReadFile(filePath)
			if err != nil {
				return TokenizeCorpusReport{}, fmt.Errorf("read corpus %q: %w", filePath, err)
			}
			text := string(raw)
			if strings.TrimSpace(text) != "" {
				batch = append(batch, CorpusSample{Text: text, File: filePath})
				if len(batch) >= batchSizeDocs {
					if err := flushBatch(batch); err != nil {
						return TokenizeCorpusReport{}, err
					}
					batch = batch[:0]
				}
			}
		}
	}
	if err := flushBatch(batch); err != nil {
		return TokenizeCorpusReport{}, err
	}
	if writer.TotalTokens == 0 {
		return TokenizeCorpusReport{}, fmt.Errorf("corpus %v produced zero tokens", cfg.CorpusPaths)
	}
	if err := writer.Close(); err != nil {
		return TokenizeCorpusReport{}, err
	}
	elapsed := time.Since(started).Seconds()
	tokPerSec := 0.0
	if elapsed > 0 {
		tokPerSec = float64(writer.TotalTokens) / elapsed
	}
	return TokenizeCorpusReport{
		Status:          "ok",
		OutDir:          cfg.OutDir,
		VocabSize:       tok.VocabSize(),
		TokenizerSHA256: tokSHA,
		MaskPrompt:      cfg.MaskPrompt,
		ShardsWritten:   len(writer.ShardPaths),
		ShardPaths:      writer.ShardPaths,
		TotalDocs:       writer.TotalDocs,
		TotalTokens:     writer.TotalTokens,
		TotalBytes:      writer.TotalBytes,
		TokensPerSecond: tokPerSec,
		ElapsedSeconds:  elapsed,
	}, nil
}

type lmTrainCheckpointState struct {
	Version         int    `json:"version"`
	GlobalStep      int    `json:"global_step"`
	Cursor          int64  `json:"cursor"`
	TokensProcessed int64  `json:"tokens_processed"`
	TotalSteps      int    `json:"total_steps"`
	SeqLen          int    `json:"seq_len"`
	BatchSize       int    `json:"batch_size"`
	GradAccumSteps  int    `json:"grad_accum_steps"`
	Seed            int64  `json:"seed"`
	ShardDataset    bool   `json:"shard_dataset,omitempty"`
	UpdatedAt       string `json:"updated_at"`
}

func lmCheckpointStatePath(ckptPath string) string {
	return ckptPath + ".state.json"
}

func writeLMCheckpointState(ckptPath string, st lmTrainCheckpointState) error {
	if strings.TrimSpace(ckptPath) == "" {
		return nil
	}
	st.Version = 1
	st.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	raw, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	statePath := lmCheckpointStatePath(ckptPath)
	dir := filepath.Dir(statePath)
	if dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	tmp, err := os.CreateTemp(dir, ".ckpt-state-*.tmp")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	if _, err := tmp.Write(raw); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpPath)
		return err
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return err
	}
	if err := os.Rename(tmpPath, statePath); err != nil {
		_ = os.Remove(tmpPath)
		return err
	}
	return nil
}

func readLMCheckpointState(ckptPath string) (lmTrainCheckpointState, bool, error) {
	if strings.TrimSpace(ckptPath) == "" {
		return lmTrainCheckpointState{}, false, nil
	}
	raw, err := os.ReadFile(lmCheckpointStatePath(ckptPath))
	if err != nil {
		if os.IsNotExist(err) {
			return lmTrainCheckpointState{}, false, nil
		}
		return lmTrainCheckpointState{}, false, err
	}
	var st lmTrainCheckpointState
	if err := json.Unmarshal(raw, &st); err != nil {
		return lmTrainCheckpointState{}, false, fmt.Errorf("parse checkpoint state %q: %w", lmCheckpointStatePath(ckptPath), err)
	}
	return st, true, nil
}
