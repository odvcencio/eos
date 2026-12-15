package omni

import (
	"archive/zip"
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"
)

func TestCoherence(t *testing.T) {
	m, _ := syntheticOrder(t, .5)
	for _, freq := range []map[int]int{{5: 5}, {0: 7, 5: 13}, {5: 2010, 6: 1, 7: 2, 10: 1, 240: 9}, {5: 1, 6: 1, 7: 3}} {
		actual := m.coherence(freq)
		for id := range freq {
			norm, dot := 0., 0.
			for k := 0; k < 512; k++ {
				at := func(row int) float64 {
					if m.packed[64*row+k/8]&(1<<(k%8)) != 0 {
						return 1
					}
					return -1
				}
				total := 0.
				for other, n := range freq {
					if other != id {
						total += float64(n) * float64(m.scales[other]) * at(other)
					}
				}
				norm += total * total
				dot += total * at(id)
			}
			want := 0.
			if norm > 512e-6 {
				want = dot / math.Sqrt(norm*512)
			}
			if math.Abs(actual[id]-want) > 1e-12 {
				t.Fatalf("token %d, got %g want %g", id, actual[id], want)
			}
		}
	}
}

func TestTokenFeatures(t *testing.T) {
	cases := map[string][3]float64{"123": {1, 0, -.4}, "!": {0, 1, -.8}, "é": {0, 0, -.8}, "長い": {0, 0, -.6}, "１": {0, 0, -.8}, "a1": {0, 0, -.6}, "abcdefjhijkl": {0, 0, 1}}
	for token, want := range cases {
		if got := wordKind(token); got != want {
			t.Errorf("wordKind(%q) = %v, want %v", token, got, want)
		}
	}
	words := []string{"葉a", "b", "aft", "d"}
	if err := expandVocabulary(words, "ABAC"); err != nil || !slices.Equal(words, []string{"葉a", "葉b", "aft", "afd"}) {
		t.Errorf("expanded %v, err %v", words, err)
	}
	for _, prefixes := range []string{"A", "aA", "被", "ABZ", "BA", "AZ"} {
		if expandVocabulary([]string{"a", "x"}, prefixes) == nil {
			t.Errorf("accepted %q", prefixes)
		}
	}
}

// Build and hash every member independently, so malformed fixtures reach
// the shape checks even when all their declared hashes are valid.
func focusArchive(t *testing.T, change func(map[string][]byte, *metadata)) []byte {
	t.Helper()
	m, parameters := syntheticOrder(t, 1)
	parameters = append(parameters[:36:36], make([]byte, 442)...)
	for idx, h := range map[int]uint16{12: 0x3800, 13: 0xb400, 17: 0x3c00, 210: 0x3c00} {
		binary.LittleEndian.PutUint16(parameters[36+2*idx:], h)
	}
	rows := make([]byte, 2*8192)
	words := make([]string, 8192)
	var added []map[string]any
	for i, word := range specials {
		words[i] = word
		added = append(added, map[string]any{"id": i, "content": word, "special": true})
	}
	for i := 5; i < 8192; i++ {
		words[i] = fmt.Sprintf("x%d", i)
		binary.LittleEndian.PutUint16(rows[i*2:], uint16(1000<<3|i%8))
	}
	words[5] = "a"
	words[6] = "b"
	words[7] = "1"
	tok, err := json.Marshal(map[string]any{
		"version": "1.0", "added_tokens": added,
		"normalizer":    map[string]any{"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "lowercase": true},
		"pre_tokenizer": map[string]string{"type": "BertPreTokenizer"},
		"model":         map[string]any{"type": "WordPiece", "vocab": words, "prefixes": strings.Repeat("A", len(words)), "unk_token": "[UNK]", "continuing_subword_prefix": "##", "max_input_chars_per_word": 100},
	})
	if err != nil {
		t.Fatal(err)
	}
	parts := map[string][]byte{"tokens.json": tok, "codes.bin": m.packed, "pool.bin": parameters, "rows.u16": rows}
	meta := metadata{Schema: prefixSchema, Vocab: 8192, Width: 512, Bits: 1, SHA256: map[string]string{}}
	if change != nil {
		change(parts, &meta)
	}
	for key, b := range parts {
		meta.SHA256[key] = fmt.Sprintf("%x", sha256.Sum256(b))
	}
	parts["meta.json"], err = json.Marshal(meta)
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	z := zip.NewWriter(&buf)
	for key, b := range parts {
		w, err := z.CreateHeader(&zip.FileHeader{Name: key, Method: zip.Store})
		if err != nil {
			t.Fatal(err)
		}
		if _, err = w.Write(b); err != nil {
			t.Fatal(err)
		}
	}
	if err := z.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestFocusArchive(t *testing.T) {
	m, err := Decode(focusArchive(t, nil))
	if err != nil {
		t.Fatal(err)
	}
	if m.Pooling() != "focus" || m.scales[5] != 1000./8192 || m.order.kind[7][0] != 1 || m.order.idf[7] != 1 {
		t.Fatal("incorrect row decoding")
	}
	a, b := m.Embed("a 1 b a"), m.Embed("b 1 a a")
	if slices.Equal(a, b) || !slices.Equal(a, m.Embed("a 1 b a")) {
		t.Fatal("missing order sensitivity or state leakage")
	}
	for name, change := range map[string]func(map[string][]byte, *metadata){
		"reserved":     func(p map[string][]byte, _ *metadata) { p["rows.u16"][17] |= 0x80 },
		"padding":      func(p map[string][]byte, _ *metadata) { p["rows.u16"][0] = 3 },
		"wrongVersion": func(_ map[string][]byte, m *metadata) { m.Schema = orderSchema },
		"short":        func(p map[string][]byte, _ *metadata) { p["rows.u16"] = p["rows.u16"][2:] },
		"double":       func(p map[string][]byte, _ *metadata) { p["scales.f16"] = p["rows.u16"] },
		"oldGate":      func(p map[string][]byte, _ *metadata) { p["pool.bin"] = p["pool.bin"][:262] },
		"noGate":       func(p map[string][]byte, _ *metadata) { p["pool.bin"] = p["pool.bin"][:36] },
		"invalid":      func(p map[string][]byte, _ *metadata) { binary.LittleEndian.PutUint16(p["pool.bin"][476:], 0xfc00) },
		"wrongScales":  func(p map[string][]byte, _ *metadata) { p["scales.f16"] = p["rows.u16"]; delete(p, "rows.u16") },
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := Decode(focusArchive(t, change)); err == nil {
				t.Error("accepted invalid archive")
			}
		})
	}
}
