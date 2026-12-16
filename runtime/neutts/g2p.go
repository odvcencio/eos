package neutts

import (
	"bytes"
	"context"
	"fmt"
	"os/exec"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"unicode"

	eosruntime "m31labs.dev/eos/runtime"
)

const (
	// espeakPunctMarks matches phonemizer's default Punctuation.default_marks()
	// so punctuation is preserved identically to EspeakBackend(preserve_punctuation=True).
	espeakPunctMarks = ";:,.!?¡¿—…\"«»“”(){}[]"
	espeakVoice      = "en-us"
)

var espeakLangFlagRE = regexp.MustCompile(`\([a-z]{2,3}(?:-[a-z]{2,3})?\)`)

type g2pPart struct {
	isPunct bool
	punct   string
	chunk   int
}

func isEspeakPunctAt(runes []rune, idx int) bool {
	r := runes[idx]
	if !strings.ContainsRune(espeakPunctMarks, r) {
		return false
	}
	// Preserve decimal/thousands separators embedded between ASCII digits (e.g. 3.14, 1,000)
	// so espeak-ng pronounces the whole number rather than splitting at the mark.
	if (r == '.' || r == ',') && idx > 0 && idx+1 < len(runes) &&
		runes[idx-1] >= '0' && runes[idx-1] <= '9' &&
		runes[idx+1] >= '0' && runes[idx+1] <= '9' {
		return false
	}
	return true
}

func splitForEspeak(text string) ([]string, []g2pPart) {
	normalized := strings.Join(strings.Fields(text), " ")
	if normalized == "" {
		return nil, nil
	}
	runes := []rune(normalized)
	n := len(runes)
	var chunks []string
	var parts []g2pPart
	var cur []rune
	i := 0
	for i < n {
		if isEspeakPunctAt(runes, i) {
			trimmed := strings.TrimRightFunc(string(cur), unicode.IsSpace)
			wsBefore := string(cur)[len(trimmed):]
			if trimmed != "" {
				chunks = append(chunks, trimmed)
				parts = append(parts, g2pPart{chunk: len(chunks) - 1})
			}
			cur = cur[:0]
			var mark strings.Builder
			mark.WriteString(wsBefore)
			for i < n && (isEspeakPunctAt(runes, i) || unicode.IsSpace(runes[i])) {
				mark.WriteRune(runes[i])
				i++
			}
			parts = append(parts, g2pPart{isPunct: true, punct: mark.String()})
		} else {
			cur = append(cur, runes[i])
			i++
		}
	}
	if tail := strings.TrimSpace(string(cur)); tail != "" {
		chunks = append(chunks, tail)
		parts = append(parts, g2pPart{chunk: len(chunks) - 1})
	}
	return chunks, parts
}

func runEspeakLines(ctx context.Context, bin, voice string, chunks []string) ([]string, error) {
	var in bytes.Buffer
	for _, c := range chunks {
		in.WriteString(c)
		in.WriteByte('\n')
	}
	cmd := exec.CommandContext(ctx, bin, "-v", voice, "--ipa", "-q")
	cmd.Stdin = &in
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		msg := strings.TrimSpace(stderr.String())
		if msg != "" {
			return nil, fmt.Errorf("espeak-ng failed: %w (%s)", err, msg)
		}
		return nil, fmt.Errorf("espeak-ng failed: %w", err)
	}
	raw := strings.TrimSuffix(stdout.String(), "\n")
	lines := strings.Split(raw, "\n")
	if len(lines) == len(chunks) {
		return lines, nil
	}
	// Fallback if espeak-ng ever broke a chunk into multiple lines: query per chunk.
	out := make([]string, len(chunks))
	for i, c := range chunks {
		sub := exec.CommandContext(ctx, bin, "-v", voice, "--ipa", "-q")
		sub.Stdin = strings.NewReader(c + "\n")
		var subOut, subErr bytes.Buffer
		sub.Stdout = &subOut
		sub.Stderr = &subErr
		if err := sub.Run(); err != nil {
			msg := strings.TrimSpace(subErr.String())
			if msg != "" {
				return nil, fmt.Errorf("espeak-ng chunk %d failed: %w (%s)", i, err, msg)
			}
			return nil, fmt.Errorf("espeak-ng chunk %d failed: %w", i, err)
		}
		out[i] = strings.Join(strings.Fields(subOut.String()), " ")
	}
	return out, nil
}

// EspeakPhonemize converts English text into stressed en-us IPA phonemes with
// punctuation preserved, matching NeuTTS Air's EspeakBackend configuration.
func EspeakPhonemize(ctx context.Context, text string) (string, error) {
	return phonemizeDialect(ctx, text, espeakVoice)
}

func phonemizeDialect(ctx context.Context, text, voice string) (string, error) {
	bin, err := exec.LookPath("espeak-ng")
	if err != nil {
		return "", fmt.Errorf("espeak-ng not found in PATH: %w", err)
	}

	chunks, parts := splitForEspeak(text)
	if len(chunks) == 0 {
		return "", nil
	}
	lines, err := runEspeakLines(ctx, bin, voice, chunks)
	if err != nil {
		return "", err
	}
	var out strings.Builder
	for _, p := range parts {
		if p.isPunct {
			s := out.String()
			if strings.HasSuffix(s, " ") {
				out.Reset()
				out.WriteString(s[:len(s)-1])
			}
			out.WriteString(p.punct)
		} else {
			ph := strings.TrimSpace(espeakLangFlagRE.ReplaceAllString(lines[p.chunk], ""))
			if ph != "" {
				out.WriteString(ph)
			}
		}
	}
	return strings.Join(strings.Fields(out.String()), " "), nil
}

type openTextTemplate struct {
	prefix       []int32
	middle       []int32
	speechPrompt []int32
	refPhones    string
}

func buildOpenTextTemplate(
	ctx context.Context,
	tok *eosruntime.HFBPETokenizer,
	refCodes []uint16,
	refText string,
	g2p func(context.Context, string) (string, error),
) (*openTextTemplate, error) {
	if tok == nil {
		return nil, fmt.Errorf("open-text synthesis requires a loaded tokenizer")
	}
	needToken := func(name string) (int32, error) {
		id, ok := tok.TokenID(name)
		if !ok {
			return 0, fmt.Errorf("NeuTTS tokenizer is missing required token %s", name)
		}
		return id, nil
	}
	textReplace, err := needToken("<|TEXT_REPLACE|>")
	if err != nil {
		return nil, err
	}
	speechReplace, err := needToken("<|SPEECH_REPLACE|>")
	if err != nil {
		return nil, err
	}
	textStart, err := needToken("<|TEXT_PROMPT_START|>")
	if err != nil {
		return nil, err
	}
	textEnd, err := needToken("<|TEXT_PROMPT_END|>")
	if err != nil {
		return nil, err
	}
	speechStart, err := needToken("<|SPEECH_GENERATION_START|>")
	if err != nil {
		return nil, err
	}
	// Encode the fixed chat wrapper components without scanning added tokens unnecessarily:
	// "user: Convert the text to speech:<|TEXT_REPLACE|>\nassistant:<|SPEECH_REPLACE|>"
	chat := tok.Encode("user: Convert the text to speech:<|TEXT_REPLACE|>\nassistant:<|SPEECH_REPLACE|>")
	textIdx := slices.Index(chat, textReplace)
	speechIdx := slices.Index(chat, speechReplace)
	if textIdx < 0 || speechIdx <= textIdx {
		return nil, fmt.Errorf("NeuTTS chat template tokenization did not preserve placeholder tokens")
	}
	prefix := make([]int32, 0, textIdx+1)
	prefix = append(prefix, chat[:textIdx]...)
	prefix = append(prefix, textStart)

	between := chat[textIdx+1 : speechIdx]
	middle := make([]int32, 0, len(between)+2)
	middle = append(middle, textEnd)
	middle = append(middle, between...)
	middle = append(middle, speechStart)

	speechPrompt := make([]int32, len(refCodes))
	for i, code := range refCodes {
		id, ok := tok.TokenID("<|speech_" + strconv.Itoa(int(code)) + "|>")
		if !ok {
			return nil, fmt.Errorf("NeuTTS tokenizer is missing speech code %d", code)
		}
		speechPrompt[i] = id
	}
	refPhones, err := g2p(ctx, refText)
	if err != nil {
		return nil, fmt.Errorf("phonemize voice reference: %w", err)
	}
	if refPhones == "" {
		return nil, fmt.Errorf("voice reference produced empty phonemes")
	}
	return &openTextTemplate{
		prefix:       prefix,
		middle:       middle,
		speechPrompt: speechPrompt,
		refPhones:    refPhones,
	}, nil
}

func (t *openTextTemplate) assemblePrompt(tok *eosruntime.HFBPETokenizer, targetPhones string) ([]int32, error) {
	targetPhones = strings.Join(strings.Fields(targetPhones), " ")
	if targetPhones == "" {
		return nil, fmt.Errorf("open-text input produced empty phonemes")
	}
	combined := t.refPhones + " " + targetPhones
	textTokens := tok.Encode(combined)
	prompt := make([]int32, 0, len(t.prefix)+len(textTokens)+len(t.middle)+len(t.speechPrompt))
	prompt = append(prompt, t.prefix...)
	prompt = append(prompt, textTokens...)
	prompt = append(prompt, t.middle...)
	prompt = append(prompt, t.speechPrompt...)
	return prompt, nil
}
