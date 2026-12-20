package eosruntime

import (
	"bytes"
	containerheap "container/heap"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"
)

// HFBPETokenizer implements Hugging Face byte-level BPE tokenization
// compatible with GPT-2, Qwen2, Qwen3, Llama-3, and StarCoder2 tokenizer.json.
type HFBPETokenizer struct {
	vocab              map[string]int32
	idToToken          map[int32]string
	mergeRanks         map[bpePair]int
	addedTokens        []hfBPEAddedToken
	addedByFirst       [256][]int
	addedByID          map[int32]hfBPEAddedToken
	byteToUnicode      [256]rune
	unicodeToByte      map[rune]byte
	unkTokenID         *int32
	bosTokenID         *int32
	eosTokenID         *int32
	trailingSpecialIDs []int32
	maxVocabID         int32
	grammarVocab       func() *moeGrammarVocab
}

type bpePair struct {
	left  string
	right string
}

type hfBPEAddedToken struct {
	ID         int32  `json:"id"`
	Content    string `json:"content"`
	SingleWord bool   `json:"single_word"`
	LStrip     bool   `json:"lstrip"`
	RStrip     bool   `json:"rstrip"`
	Normalized bool   `json:"normalized"`
	Special    bool   `json:"special"`
}

type hfTokenizerJSON struct {
	Version     string            `json:"version"`
	AddedTokens []hfBPEAddedToken `json:"added_tokens"`
	Model       struct {
		Type         string            `json:"type"`
		UnkToken     *string           `json:"unk_token"`
		ByteFallback bool              `json:"byte_fallback"`
		Vocab        map[string]int32  `json:"vocab"`
		Merges       []json.RawMessage `json:"merges"`
	} `json:"model"`
	PostProcessor json.RawMessage `json:"post_processor"`
}

// LoadHFBPETokenizerFromDir loads tokenizer.json from a Hugging Face snapshot
// directory, falling back to vocab.json + merges.txt (+ optional
// tokenizer_config.json) when tokenizer.json does not exist.
func LoadHFBPETokenizerFromDir(dir string) (*HFBPETokenizer, error) {
	if dir == "" {
		return nil, fmt.Errorf("tokenizer directory is required")
	}
	tokJSONPath := filepath.Join(dir, "tokenizer.json")
	if _, err := os.Stat(tokJSONPath); err == nil {
		return LoadHFBPETokenizerFromFile(tokJSONPath)
	} else if !os.IsNotExist(err) {
		return nil, err
	}

	vocabBytes, err := os.ReadFile(filepath.Join(dir, "vocab.json"))
	if err != nil {
		return nil, fmt.Errorf("read vocab.json (fallback after missing tokenizer.json): %w", err)
	}
	mergesBytes, err := os.ReadFile(filepath.Join(dir, "merges.txt"))
	if err != nil {
		return nil, fmt.Errorf("read merges.txt (fallback after missing tokenizer.json): %w", err)
	}
	var cfgBytes []byte
	cfgPath := filepath.Join(dir, "tokenizer_config.json")
	if data, err := os.ReadFile(cfgPath); err == nil {
		cfgBytes = data
	} else if !os.IsNotExist(err) {
		return nil, fmt.Errorf("read tokenizer_config.json: %w", err)
	}
	return LoadHFBPETokenizerFromVocabMerges(vocabBytes, mergesBytes, cfgBytes)
}

type hfTokenizerConfigJSON struct {
	AddedTokensDecoder map[string]hfBPEAddedToken `json:"added_tokens_decoder"`
	EOSToken           json.RawMessage            `json:"eos_token"`
	BOSToken           json.RawMessage            `json:"bos_token"`
	UnkToken           json.RawMessage            `json:"unk_token"`
}

func parseHFTokenizerConfigToken(raw json.RawMessage) string {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return ""
	}
	var s string
	if err := json.Unmarshal(trimmed, &s); err == nil {
		return s
	}
	var obj struct {
		Content string `json:"content"`
	}
	if err := json.Unmarshal(trimmed, &obj); err == nil {
		return obj.Content
	}
	return ""
}

// LoadHFBPETokenizerFromVocabMerges parses a byte-level BPE tokenizer from
// Hugging Face vocab.json, merges.txt, and optional tokenizer_config.json
// payloads (as shipped by Qwen2/Qwen3 models without tokenizer.json).
func LoadHFBPETokenizerFromVocabMerges(vocabJSON, mergesTxt, tokenizerConfigJSON []byte) (*HFBPETokenizer, error) {
	if len(bytes.TrimSpace(vocabJSON)) == 0 {
		return nil, fmt.Errorf("vocab.json is empty")
	}
	var vocab map[string]int32
	if err := json.Unmarshal(vocabJSON, &vocab); err != nil {
		return nil, fmt.Errorf("parse vocab.json: %w", err)
	}
	if len(vocab) == 0 {
		return nil, fmt.Errorf("vocab.json is empty")
	}

	var merges []bpePair
	for lineNo, rawLine := range strings.Split(string(mergesTxt), "\n") {
		line := strings.TrimSuffix(rawLine, "\r")
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		parts := strings.SplitN(line, " ", 2)
		if len(parts) != 2 || parts[0] == "" || parts[1] == "" {
			return nil, fmt.Errorf("merges.txt line %d: invalid merge entry %q", lineNo+1, line)
		}
		merges = append(merges, bpePair{left: parts[0], right: parts[1]})
	}

	var added []hfBPEAddedToken
	var unkToken, bosToken, eosToken string
	if len(bytes.TrimSpace(tokenizerConfigJSON)) > 0 {
		var cfg hfTokenizerConfigJSON
		if err := json.Unmarshal(tokenizerConfigJSON, &cfg); err != nil {
			return nil, fmt.Errorf("parse tokenizer_config.json: %w", err)
		}
		for key, at := range cfg.AddedTokensDecoder {
			id64, err := strconv.ParseInt(key, 10, 32)
			if err != nil {
				return nil, fmt.Errorf("tokenizer_config.json added_tokens_decoder key %q: %w", key, err)
			}
			at.ID = int32(id64)
			added = append(added, at)
		}
		sort.Slice(added, func(i, j int) bool { return added[i].ID < added[j].ID })
		unkToken = parseHFTokenizerConfigToken(cfg.UnkToken)
		bosToken = parseHFTokenizerConfigToken(cfg.BOSToken)
		eosToken = parseHFTokenizerConfigToken(cfg.EOSToken)
	}

	return buildHFBPETokenizer(vocab, merges, added, unkToken, bosToken, eosToken, nil)
}

// LoadHFBPETokenizerFromFile loads a byte-level BPE tokenizer from a tokenizer.json path.
func LoadHFBPETokenizerFromFile(path string) (*HFBPETokenizer, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return LoadHFBPETokenizerFromBytes(data)
}

// LoadHFBPETokenizerFromBytes parses a Hugging Face tokenizer.json payload.
func LoadHFBPETokenizerFromBytes(data []byte) (*HFBPETokenizer, error) {
	if len(bytes.TrimSpace(data)) == 0 {
		return nil, fmt.Errorf("tokenizer.json is empty")
	}
	var raw hfTokenizerJSON
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("parse tokenizer.json: %w", err)
	}
	if len(raw.Model.Vocab) == 0 {
		return nil, fmt.Errorf("tokenizer.json missing model.vocab")
	}
	if raw.Model.Type != "" && !strings.EqualFold(raw.Model.Type, "BPE") {
		return nil, fmt.Errorf("unsupported tokenizer.json model.type %q, want BPE", raw.Model.Type)
	}

	merges := make([]bpePair, 0, len(raw.Model.Merges))
	for rank, entry := range raw.Model.Merges {
		left, right, err := parseHFBPEMergeEntry(entry)
		if err != nil {
			return nil, fmt.Errorf("tokenizer.json merge[%d]: %w", rank, err)
		}
		merges = append(merges, bpePair{left: left, right: right})
	}
	unkToken := ""
	if raw.Model.UnkToken != nil {
		unkToken = *raw.Model.UnkToken
	}
	return buildHFBPETokenizer(raw.Model.Vocab, merges, raw.AddedTokens, unkToken, "", "", raw.PostProcessor)
}

func buildHFBPETokenizer(
	vocab map[string]int32,
	merges []bpePair,
	addedTokens []hfBPEAddedToken,
	unkToken string,
	bosToken string,
	eosToken string,
	postProcessor json.RawMessage,
) (*HFBPETokenizer, error) {
	b2u, u2b := buildGPT2ByteToUnicode()
	tok := &HFBPETokenizer{
		vocab:         make(map[string]int32, len(vocab)+len(addedTokens)),
		idToToken:     make(map[int32]string, len(vocab)+len(addedTokens)),
		mergeRanks:    make(map[bpePair]int, len(merges)),
		addedByID:     make(map[int32]hfBPEAddedToken, len(addedTokens)),
		byteToUnicode: b2u,
		unicodeToByte: u2b,
	}

	for piece, id := range vocab {
		if id < 0 {
			return nil, fmt.Errorf("tokenizer token %q has negative id %d", piece, id)
		}
		tok.vocab[piece] = id
		tok.idToToken[id] = piece
		if id > tok.maxVocabID {
			tok.maxVocabID = id
		}
	}

	for rank, pair := range merges {
		if _, exists := tok.mergeRanks[pair]; !exists {
			tok.mergeRanks[pair] = rank
		}
	}

	for _, at := range addedTokens {
		if at.Content == "" {
			continue
		}
		if at.ID < 0 {
			return nil, fmt.Errorf("tokenizer added token %q has negative id %d", at.Content, at.ID)
		}
		tok.addedTokens = append(tok.addedTokens, at)
		tok.addedByID[at.ID] = at
		tok.vocab[at.Content] = at.ID
		tok.idToToken[at.ID] = at.Content
		if at.ID > tok.maxVocabID {
			tok.maxVocabID = at.ID
		}
	}

	// Longest added tokens first so prefixes like <|fim_prefix|> win cleanly.
	sort.Slice(tok.addedTokens, func(i, j int) bool {
		if len(tok.addedTokens[i].Content) != len(tok.addedTokens[j].Content) {
			return len(tok.addedTokens[i].Content) > len(tok.addedTokens[j].Content)
		}
		return tok.addedTokens[i].ID < tok.addedTokens[j].ID
	})
	for i := range tok.addedTokens {
		content := tok.addedTokens[i].Content
		tok.addedByFirst[content[0]] = append(tok.addedByFirst[content[0]], i)
	}

	if unkToken != "" {
		if id, ok := tok.vocab[unkToken]; ok {
			tok.unkTokenID = &id
		}
	}
	if eosToken != "" {
		if id, ok := tok.vocab[eosToken]; ok {
			idCopy := id
			tok.eosTokenID = &idCopy
		}
	}
	if tok.eosTokenID == nil {
		for _, candidate := range []string{"<|endoftext|>", "<|im_end|>", "</s>", "<eos>"} {
			if id, ok := tok.vocab[candidate]; ok {
				idCopy := id
				tok.eosTokenID = &idCopy
				break
			}
		}
	}
	if bosToken != "" {
		if id, ok := tok.vocab[bosToken]; ok {
			idCopy := id
			tok.bosTokenID = &idCopy
		}
	}
	if tok.bosTokenID == nil {
		for _, candidate := range []string{"<|begin_of_text|>", "<s>", "<bos>"} {
			if id, ok := tok.vocab[candidate]; ok {
				idCopy := id
				tok.bosTokenID = &idCopy
				break
			}
		}
	}
	tok.trailingSpecialIDs = tok.parsePostProcessorTrailingIDs(postProcessor)
	// Only Mini and Max constrained decoding need this index. Build it
	// once on the first masked readout, never during ordinary generation.
	if len(tok.idToToken) >= 4096 {
		tok.grammarVocab = sync.OnceValue(func() *moeGrammarVocab { return indexMoEGrammarVocab(tok) })
	}

	return tok, nil
}

func (t *HFBPETokenizer) parsePostProcessorTrailingIDs(raw json.RawMessage) []int32 {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil
	}
	seenSeq := false
	return t.collectPostProcessorTrailingIDs(trimmed, &seenSeq)
}

func (t *HFBPETokenizer) collectPostProcessorTrailingIDs(raw json.RawMessage, seenSeq *bool) []int32 {
	var node struct {
		Type          string            `json:"type"`
		Processors    []json.RawMessage `json:"processors"`
		Single        []json.RawMessage `json:"single"`
		SpecialTokens map[string]struct {
			IDs []int32 `json:"ids"`
		} `json:"special_tokens"`
	}
	if err := json.Unmarshal(raw, &node); err != nil {
		return nil
	}
	switch node.Type {
	case "Sequence":
		var out []int32
		for _, p := range node.Processors {
			out = append(out, t.collectPostProcessorTrailingIDs(p, seenSeq)...)
		}
		return out
	case "TemplateProcessing":
		var out []int32
		for _, entry := range node.Single {
			var item struct {
				Sequence *struct {
					ID string `json:"id"`
				} `json:"Sequence"`
				SpecialToken *struct {
					ID string `json:"id"`
				} `json:"SpecialToken"`
			}
			if err := json.Unmarshal(entry, &item); err != nil {
				continue
			}
			if item.Sequence != nil {
				*seenSeq = true
				continue
			}
			if item.SpecialToken != nil && *seenSeq {
				if spec, ok := node.SpecialTokens[item.SpecialToken.ID]; ok && len(spec.IDs) > 0 {
					out = append(out, spec.IDs...)
				} else if id, ok := t.vocab[item.SpecialToken.ID]; ok {
					out = append(out, id)
				}
			}
		}
		return out
	default:
		return nil
	}
}

func parseHFBPEMergeEntry(raw json.RawMessage) (string, string, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return "", "", fmt.Errorf("empty merge entry")
	}
	if trimmed[0] == '[' {
		var pair []string
		if err := json.Unmarshal(trimmed, &pair); err != nil {
			return "", "", err
		}
		if len(pair) != 2 {
			return "", "", fmt.Errorf("array merge entry must have 2 elements, got %d", len(pair))
		}
		return pair[0], pair[1], nil
	}
	var line string
	if err := json.Unmarshal(trimmed, &line); err != nil {
		return "", "", err
	}
	parts := strings.SplitN(line, " ", 2)
	if len(parts) != 2 {
		return "", "", fmt.Errorf("string merge entry %q missing space separator", line)
	}
	return parts[0], parts[1], nil
}

func buildGPT2ByteToUnicode() ([256]rune, map[rune]byte) {
	var b2u [256]rune
	u2b := make(map[rune]byte, 256)
	isDirect := func(b int) bool {
		return (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)
	}
	nextExtra := rune(256)
	for b := 0; b < 256; b++ {
		var r rune
		if isDirect(b) {
			r = rune(b)
		} else {
			r = nextExtra
			nextExtra++
		}
		b2u[b] = r
		u2b[r] = byte(b)
	}
	return b2u, u2b
}

// VocabSize returns the number of token entries in the vocabulary.
func (t *HFBPETokenizer) VocabSize() int {
	if t == nil {
		return 0
	}
	return max(len(t.vocab), int(t.maxVocabID)+1)
}

// TokenID returns the vocabulary ID for an exact token string.
func (t *HFBPETokenizer) TokenID(token string) (int32, bool) {
	if t == nil {
		return 0, false
	}
	id, ok := t.vocab[token]
	return id, ok
}

// TokenString returns the raw vocabulary string for an ID.
func (t *HFBPETokenizer) TokenString(id int32) (string, bool) {
	if t == nil {
		return "", false
	}
	s, ok := t.idToToken[id]
	return s, ok
}

// EOSTokenID returns the inferred EOS token ID if present in the vocabulary.
func (t *HFBPETokenizer) EOSTokenID() (int32, bool) {
	if t == nil || t.eosTokenID == nil {
		return 0, false
	}
	return *t.eosTokenID, true
}

// BOSTokenID returns the inferred BOS token ID if present in the vocabulary.
func (t *HFBPETokenizer) BOSTokenID() (int32, bool) {
	if t == nil || t.bosTokenID == nil {
		return 0, false
	}
	return *t.bosTokenID, true
}

// TrailingSpecialTokenIDs returns any trailing special token IDs appended by tokenizer.json post_processor.
func (t *HFBPETokenizer) TrailingSpecialTokenIDs() []int32 {
	if t == nil || len(t.trailingSpecialIDs) == 0 {
		return nil
	}
	out := make([]int32, len(t.trailingSpecialIDs))
	copy(out, t.trailingSpecialIDs)
	return out
}

// Encode encodes text into token IDs, matching added/special tokens first and
// applying GPT-2/Qwen2/Llama-3 pre-tokenization + byte-level BPE merges.
func (t *HFBPETokenizer) Encode(text string) []int32 {
	if t == nil || text == "" {
		return nil
	}
	// Cache offsets in this request only. A growing ids slice can move.
	const maxPieces = 2048
	type span struct {
		start, end int
	}
	segments := t.splitAddedTokens(text)
	var ids []int32
	useCache := len(text) >= 4096
	var cache map[string]span
	if useCache {
		outCap := min(len(text)/2, 1<<20)
		ids = make([]int32, 0, outCap)
		cache = make(map[string]span, min(len(text)/32, 512))
	}
	for _, seg := range segments {
		if seg.isAdded {
			ids = append(ids, seg.id)
			continue
		}
		if !useCache {
			forEachByteLevelPiece(seg.text, func(piece string) {
				ids = t.appendBPEPiece(ids, piece)
			})
			continue
		}
		forEachByteLevelPiece(seg.text, func(piece string) {
			if len(piece) <= 64 {
				if sp, ok := cache[piece]; ok {
					ids = append(ids, ids[sp.start:sp.end]...)
					return
				}
			}
			start := len(ids)
			ids = t.appendBPEPiece(ids, piece)
			if len(piece) <= 64 && len(cache) < maxPieces {
				cache[piece] = span{start: start, end: len(ids)}
			}
		})
	}
	if len(ids) == 0 {
		return nil
	}
	return ids
}

// appendBPEPiece applies BPE merges to one pre-tokenized piece and appends
// the resulting token IDs, using the same vocab and fallback logic as Encode.
func (t *HFBPETokenizer) appendBPEPiece(ids []int32, piece string) []int32 {
	bpeTokens := t.bpeEncodePiece(piece)
	for _, tok := range bpeTokens {
		if id, ok := t.vocab[tok]; ok {
			ids = append(ids, id)
			continue
		}
		// Fallback to single byte-unicode tokens if a merged token is absent,
		// or unk_token if configured.
		for _, r := range tok {
			rs := string(r)
			if id, ok := t.vocab[rs]; ok {
				ids = append(ids, id)
			} else if t.unkTokenID != nil {
				ids = append(ids, *t.unkTokenID)
			}
		}
	}
	return ids
}

// Decode converts token IDs back into a UTF-8 string, keeping added/special tokens intact.
func (t *HFBPETokenizer) Decode(ids []int32) string {
	return t.DecodeWithOptions(ids, false)
}

// DecodeWithOptions converts token IDs back into a UTF-8 string, optionally
// omitting special added tokens.
func (t *HFBPETokenizer) DecodeWithOptions(ids []int32, skipSpecialTokens bool) string {
	if t == nil || len(ids) == 0 {
		return ""
	}
	var out strings.Builder
	var pendingBytes []byte
	flushBytes := func() {
		if len(pendingBytes) > 0 {
			out.Write(pendingBytes)
			pendingBytes = pendingBytes[:0]
		}
	}

	for _, id := range ids {
		if at, ok := t.addedByID[id]; ok {
			if skipSpecialTokens && at.Special {
				continue
			}
			flushBytes()
			out.WriteString(at.Content)
			continue
		}
		tok, ok := t.idToToken[id]
		if !ok {
			continue
		}
		for _, r := range tok {
			if b, ok := t.unicodeToByte[r]; ok {
				pendingBytes = append(pendingBytes, b)
			} else {
				flushBytes()
				out.WriteRune(r)
			}
		}
	}
	flushBytes()
	return out.String()
}

type textOrAddedSegment struct {
	text    string
	id      int32
	isAdded bool
}

func (t *HFBPETokenizer) splitAddedTokens(text string) []textOrAddedSegment {
	if len(t.addedTokens) == 0 {
		return []textOrAddedSegment{{text: text}}
	}
	var segments []textOrAddedSegment
	pos := 0
	plainStart := 0
	for pos < len(text) {
		var matched *hfBPEAddedToken
		candidates := t.addedByFirst[text[pos]]
		for _, idx := range candidates {
			cand := &t.addedTokens[idx]
			if strings.HasPrefix(text[pos:], cand.Content) {
				if cand.SingleWord {
					leftOK := pos == 0 || !isAddedWordBoundary(prevRuneAt(text, pos))
					rightPos := pos + len(cand.Content)
					rightOK := rightPos == len(text) || !isAddedWordBoundary(nextRuneAt(text, rightPos))
					if !leftOK || !rightOK {
						continue
					}
				}
				matched = cand
				break
			}
		}
		if matched == nil {
			_, size := utf8.DecodeRuneInString(text[pos:])
			if size <= 0 {
				size = 1
			}
			pos += size
			continue
		}
		plainEnd := pos
		if matched.LStrip {
			for plainEnd > plainStart {
				r, size := utf8.DecodeLastRuneInString(text[plainStart:plainEnd])
				if !unicode.IsSpace(r) {
					break
				}
				plainEnd -= size
			}
		}
		if plainEnd > plainStart {
			segments = append(segments, textOrAddedSegment{text: text[plainStart:plainEnd]})
		}
		segments = append(segments, textOrAddedSegment{
			text:    matched.Content,
			id:      matched.ID,
			isAdded: true,
		})
		pos += len(matched.Content)
		if matched.RStrip {
			for pos < len(text) {
				r, size := utf8.DecodeRuneInString(text[pos:])
				if !unicode.IsSpace(r) {
					break
				}
				pos += size
			}
		}
		plainStart = pos
	}
	if plainStart < len(text) {
		segments = append(segments, textOrAddedSegment{text: text[plainStart:]})
	}
	return segments
}

func isAddedWordBoundary(r rune) bool {
	return unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_'
}

func prevRuneAt(s string, pos int) rune {
	r, _ := utf8.DecodeLastRuneInString(s[:pos])
	return r
}

func nextRuneAt(s string, pos int) rune {
	r, _ := utf8.DecodeRuneInString(s[pos:])
	return r
}

// pretokenizeByteLevel splits text into GPT-2/Qwen2/Llama-3 pre-tokens without
// losing or altering any byte of the original string.
func pretokenizeByteLevel(text string) []string {
	if text == "" {
		return nil
	}
	var pieces []string
	forEachByteLevelPiece(text, func(piece string) {
		pieces = append(pieces, piece)
	})
	return pieces
}

func forEachByteLevelPiece(text string, visit func(string)) {
	i := 0
	for i < len(text) {
		// 1. English contractions: 's, 't, 're, 've, 'm, 'll, 'd (case-insensitive)
		if n := matchContraction(text[i:]); n > 0 {
			visit(text[i : i+n])
			i += n
			continue
		}

		r, rSize := utf8.DecodeRuneInString(text[i:])

		// 2. Single optional space followed by letters: " ?\p{L}+"
		if unicode.IsLetter(r) {
			j := i + rSize
			for j < len(text) {
				nr, ns := utf8.DecodeRuneInString(text[j:])
				if !unicode.IsLetter(nr) {
					break
				}
				j += ns
			}
			visit(text[i:j])
			i = j
			continue
		}
		if r == ' ' && i+rSize < len(text) {
			nr, ns := utf8.DecodeRuneInString(text[i+rSize:])
			if unicode.IsLetter(nr) {
				j := i + rSize + ns
				for j < len(text) {
					lr, ls := utf8.DecodeRuneInString(text[j:])
					if !unicode.IsLetter(lr) {
						break
					}
					j += ls
				}
				visit(text[i:j])
				i = j
				continue
			}
		}

		// 3. Digits in chunks of up to 3: "\p{N}{1,3}"
		if unicode.IsNumber(r) {
			j := i + rSize
			count := 1
			for j < len(text) && count < 3 {
				nr, ns := utf8.DecodeRuneInString(text[j:])
				if !unicode.IsNumber(nr) {
					break
				}
				j += ns
				count++
			}
			visit(text[i:j])
			i = j
			continue
		}

		// 4. Optional single space followed by punctuation/symbol run: " ?[^\s\p{L}\p{N}]+"
		if !unicode.IsSpace(r) && !unicode.IsLetter(r) && !unicode.IsNumber(r) {
			j := i + rSize
			for j < len(text) {
				nr, ns := utf8.DecodeRuneInString(text[j:])
				if unicode.IsSpace(nr) || unicode.IsLetter(nr) || unicode.IsNumber(nr) {
					break
				}
				j += ns
			}
			visit(text[i:j])
			i = j
			continue
		}
		if r == ' ' && i+rSize < len(text) {
			nr, ns := utf8.DecodeRuneInString(text[i+rSize:])
			if !unicode.IsSpace(nr) && !unicode.IsLetter(nr) && !unicode.IsNumber(nr) {
				j := i + rSize + ns
				for j < len(text) {
					pr, ps := utf8.DecodeRuneInString(text[j:])
					if unicode.IsSpace(pr) || unicode.IsLetter(pr) || unicode.IsNumber(pr) {
						break
					}
					j += ps
				}
				visit(text[i:j])
				i = j
				continue
			}
		}

		// 5. Newline sequences: [\r\n]+
		if r == '\r' || r == '\n' {
			j := i + rSize
			for j < len(text) {
				nr, ns := utf8.DecodeRuneInString(text[j:])
				if nr != '\r' && nr != '\n' {
					break
				}
				j += ns
			}
			visit(text[i:j])
			i = j
			continue
		}

		// 6. Horizontal whitespace run. If followed by non-whitespace (except digits)
		// and ending with a single ASCII space ' ', leave that trailing ' ' for the next piece.
		j := i + rSize
		lastStart := i
		lastRune := r
		for j < len(text) {
			nr, ns := utf8.DecodeRuneInString(text[j:])
			if !unicode.IsSpace(nr) || nr == '\r' || nr == '\n' {
				break
			}
			lastStart = j
			lastRune = nr
			j += ns
		}
		if j < len(text) && lastRune == ' ' && lastStart > i {
			nr, _ := utf8.DecodeRuneInString(text[j:])
			if nr != '\r' && nr != '\n' && !unicode.IsNumber(nr) {
				j = lastStart
			}
		}
		visit(text[i:j])
		i = j
	}
}

func matchContraction(s string) int {
	if len(s) < 2 || s[0] != '\'' {
		return 0
	}
	c1 := toLowerASCII(s[1])
	if c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd' {
		return 2
	}
	if len(s) >= 3 {
		c2 := toLowerASCII(s[2])
		if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l') {
			return 3
		}
	}
	return 0
}

func toLowerASCII(b byte) byte {
	if b >= 'A' && b <= 'Z' {
		return b + ('a' - 'A')
	}
	return b
}

type bpeCandidate struct {
	left  int
	right int
	rank  int
}

type bpeCandidateHeap []bpeCandidate

func (h bpeCandidateHeap) Len() int { return len(h) }
func (h bpeCandidateHeap) Less(i, j int) bool {
	if h[i].rank != h[j].rank {
		return h[i].rank < h[j].rank
	}
	return h[i].left < h[j].left
}
func (h bpeCandidateHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *bpeCandidateHeap) Push(x any)   { *h = append(*h, x.(bpeCandidate)) }
func (h *bpeCandidateHeap) Pop() any {
	old := *h
	x := old[len(old)-1]
	*h = old[:len(old)-1]
	return x
}

type bpeScratch struct {
	values []string
	prev   []int
	next   []int
	heap   bpeCandidateHeap
}

var bpeScratchPool = sync.Pool{New: func() any { return new(bpeScratch) }}

func (t *HFBPETokenizer) bpeEncodePiece(piece string) []string {
	if piece == "" {
		return nil
	}
	s := bpeScratchPool.Get().(*bpeScratch)
	n := len(piece)
	if cap(s.values) < n {
		s.values = make([]string, n)
		s.prev = make([]int, n)
		s.next = make([]int, n)
	} else {
		s.values = s.values[:n]
		s.prev = s.prev[:n]
		s.next = s.next[:n]
	}
	for i := 0; i < n; i++ {
		s.values[i] = string(t.byteToUnicode[piece[i]])
		s.prev[i], s.next[i] = i-1, i+1
	}
	s.next[n-1] = -1
	s.heap = s.heap[:0]
	pushPair := func(i int) {
		if i < 0 || s.next[i] < 0 {
			return
		}
		pair := bpePair{s.values[i], s.values[s.next[i]]}
		if rank, ok := t.mergeRanks[pair]; ok {
			containerheap.Push(&s.heap, bpeCandidate{i, s.next[i], rank})
		}
	}
	for i := 0; i+1 < n; i++ {
		pushPair(i)
	}
	for s.heap.Len() > 0 {
		c := containerheap.Pop(&s.heap).(bpeCandidate)
		i := c.left
		j := s.next[i]
		if j < 0 || j != c.right {
			continue
		}
		rank, ok := t.mergeRanks[bpePair{s.values[i], s.values[j]}]
		if !ok || rank != c.rank {
			continue
		}
		s.values[i] += s.values[j]
		r := s.next[j]
		s.next[i] = r
		if r >= 0 {
			s.prev[r] = i
		}
		s.next[j] = -1
		pushPair(s.prev[i])
		pushPair(i)
	}
	out := make([]string, 0, n)
	for i := 0; i >= 0; i = s.next[i] {
		out = append(out, s.values[i])
	}
	for i := range s.values {
		s.values[i] = ""
	}
	s.heap = s.heap[:0]
	bpeScratchPool.Put(s)
	return out
}
