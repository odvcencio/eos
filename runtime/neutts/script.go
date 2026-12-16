package neutts

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Script supplies captions and optional delivery direction for an existing
// voice. Braces in Delivery select a verbatim stressed IPA pronunciation.
type Script struct {
	Dialect        string            `json:"dialect,omitempty"`
	Pronunciations map[string]string `json:"pronunciations"`
	Lines          []ScriptLine      `json:"lines"`
}

type ScriptLine struct {
	ID       string `json:"id"`
	Text     string `json:"text"`
	Delivery string `json:"delivery,omitempty"`
	Pickup   bool   `json:"pickup,omitempty"`
	Short    bool   `json:"short,omitempty"`
}

// ReadScript accepts exactly one script and rejects misspelled fields.
func ReadScript(r io.Reader) (Script, error) {
	var s Script
	d := json.NewDecoder(r)
	d.DisallowUnknownFields()
	if err := d.Decode(&s); err != nil {
		return Script{}, err
	}
	if d.Decode(new(any)) != io.EOF {
		return Script{}, fmt.Errorf("expected one NeuTTS script")
	}
	return s, nil
}

func (s Script) phones(ctx context.Context, text string, g2p func(context.Context, string) (string, error)) (string, error) {
	var out strings.Builder
	for len(text) > 0 {
		i := strings.IndexAny(text, "{}")
		if i < 0 {
			i = len(text)
		}
		part := text[:i]
		if strings.IndexFunc(part, func(r rune) bool { return unicode.IsLetter(r) || unicode.IsNumber(r) }) >= 0 {
			ph, err := g2p(ctx, part)
			if err != nil {
				return "", err
			}
			if strings.TrimSpace(ph) == "" {
				return "", fmt.Errorf("empty pronunciation for %q", part)
			}
			out.WriteString(ph)
		} else {
			out.WriteString(part)
		}
		if i == len(text) {
			break
		}
		if text[i] != '{' {
			return "", fmt.Errorf("unexpected closing brace")
		}
		key, rest, ok := strings.Cut(text[i+1:], "}")
		if !ok || strings.Contains(key, "{") {
			return "", fmt.Errorf("invalid pronunciation marker")
		}
		ipa := strings.TrimSpace(s.Pronunciations[key])
		if strings.TrimSpace(key) == "" || strings.IndexFunc(ipa, unicode.IsLetter) < 0 || strings.ContainsAny(ipa, "<>|{}[]/") || strings.IndexFunc(ipa, unicode.IsControl) >= 0 {
			return "", fmt.Errorf("missing or invalid pronunciation for %q", key)
		}
		out.WriteString(" " + ipa)
		if next, _ := utf8.DecodeRuneInString(rest); len(rest) > 0 && !strings.ContainsRune(espeakPunctMarks, next) {
			out.WriteByte(' ')
		}
		text = rest
	}
	return strings.Join(strings.Fields(out.String()), " "), nil
}

// WithScript compiles only the requested cues. The original speaker prompt,
// adapter and open-text policy stay intact. Do this before prefill caching.
func (a *Air) WithScript(ctx context.Context, s Script) (*Air, error) {
	if len(s.Lines) == 0 {
		return nil, fmt.Errorf("empty NeuTTS script")
	}
	source := *a
	switch s.Dialect {
	case "":
	case "en-us", "en-gb":
		// Rebuild reference phones in the same dialect as the requested lines.
		source.openTemplate = nil
		source.g2p = func(ctx context.Context, text string) (string, error) {
			return phonemizeDialect(ctx, text, s.Dialect)
		}
	default:
		return nil, fmt.Errorf("unsupported NeuTTS script dialect %q (use en-us or en-gb)", s.Dialect)
	}
	ready, err := source.WithOpenText(true)
	if err != nil {
		return nil, err
	}
	ready.openText = a.openText
	ready.prefill = nil
	ready.lines = make(map[string]Line, len(s.Lines)*2)
	ready.voice.Lines = make([]Line, 0, len(s.Lines))
	// A roster can repeat the same carrier phrase hundreds of times.
	// Avoid launching espeak-ng for each occurrence. Keep this cache local
	// to compilation so it cannot grow with HTTP traffic.
	phrases := make(map[string]string)
	phonemize := func(ctx context.Context, part string) (string, error) {
		if known, ok := phrases[part]; ok {
			return known, nil
		}
		ph, err := ready.g2p(ctx, part)
		if err == nil {
			phrases[part] = ph
		}
		return ph, err
	}
	compiler := *ready
	tmpl := *ready.openTemplate
	// A pickup replaces the pack reference with the last cue. Its speech
	// tokens are only known at render time.
	tmpl.speechPrompt = nil
	compiler.openTemplate = &tmpl
	tmpl.refPhones = ""
	for _, cue := range s.Lines {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		caption := strings.TrimSpace(cue.Text)
		if !cueFileID.MatchString(cue.ID) || caption == "" {
			return nil, fmt.Errorf("invalid NeuTTS script cue %q", cue.ID)
		}
		for _, key := range []string{cue.ID, caption} {
			if _, exists := ready.lines[key]; exists {
				return nil, fmt.Errorf("duplicate script ID or caption %q", key)
			}
		}
		delivery := strings.TrimSpace(cue.Delivery)
		if delivery == "" {
			delivery = caption
		}
		phones, err := s.phones(ctx, delivery, phonemize)
		if err != nil {
			return nil, fmt.Errorf("cue %q: %w", cue.ID, err)
		}
		line, err := ready.compilePhones(delivery, phones)
		if err != nil {
			return nil, fmt.Errorf("cue %q: %w", cue.ID, err)
		}
		line.ID, line.Text = cue.ID, caption
		line.pickup, line.short = cue.Pickup, cue.Short
		if cue.Pickup {
			if tmpl.refPhones == "" {
				return nil, fmt.Errorf("cue %q: pickup needs a preceding cue", cue.ID)
			}
			linked, err := compiler.compilePhones(delivery, phones)
			if err != nil {
				return nil, fmt.Errorf("cue %q: %w", cue.ID, err)
			}
			line.pickupPrompt = linked.Prompt
		}
		tmpl.refPhones = phones
		ready.voice.Lines = append(ready.voice.Lines, line)
		ready.lines[line.ID], ready.lines[caption] = line, line
	}
	// A script never changes the dialect of unrelated open-text requests.
	if s.Dialect != "" {
		ready.openTemplate = a.openTemplate
		ready.g2p = a.g2p
	}
	h := sha256.New()
	h.Write(a.prefillIdentity[:])
	if err := json.NewEncoder(h).Encode(ready.voice.Lines); err != nil {
		return nil, err
	}
	copy(ready.prefillIdentity[:], h.Sum(nil))
	return ready, nil
}
