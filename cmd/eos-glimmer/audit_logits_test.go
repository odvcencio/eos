package main

import (
	"bytes"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"m31labs.dev/eos/runtime/museglimmer"
)

func TestAuditLogitsRoundTrip(t *testing.T) {
	want := auditLogitsDump{
		KVBits:    16,
		VocabSize: 5,
		Positions: []int32{1, 3, 7},
		Logits: []float32{
			-1.5, 0.25, 3.75, 0.0, 2.0,
			10.5, -20.0, 1.25, 4.5, -0.125,
			0.0, 0.0, float32(math.Inf(-1)), 1.0, 0.5,
		},
		Argmax: []int32{2, 0, 3},
	}

	var buf bytes.Buffer
	if err := encodeAuditLogits(&buf, want); err != nil {
		t.Fatalf("encodeAuditLogits: %v", err)
	}
	got, err := decodeAuditLogits(&buf)
	if err != nil {
		t.Fatalf("decodeAuditLogits: %v", err)
	}
	if got.KVBits != want.KVBits || got.VocabSize != want.VocabSize {
		t.Fatalf("header mismatch: got (%d,%d) want (%d,%d)", got.KVBits, got.VocabSize, want.KVBits, want.VocabSize)
	}
	if !reflect.DeepEqual(got.Positions, want.Positions) {
		t.Fatalf("positions mismatch: got %v want %v", got.Positions, want.Positions)
	}
	if !reflect.DeepEqual(got.Argmax, want.Argmax) {
		t.Fatalf("argmax mismatch: got %v want %v", got.Argmax, want.Argmax)
	}
	if !slicesEqual(got.Logits, want.Logits) {
		t.Fatalf("logits mismatch: got %v want %v", got.Logits, want.Logits)
	}

	// Verify file write/read round trip as well.
	path := filepath.Join(t.TempDir(), "sub", "logits.bin")
	if err := writeAuditLogitsFile(path, want); err != nil {
		t.Fatalf("writeAuditLogitsFile: %v", err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("ReadFile: %v", err)
	}
	got2, err := decodeAuditLogits(bytes.NewReader(raw))
	if err != nil {
		t.Fatalf("decodeAuditLogits(file): %v", err)
	}
	if !slicesEqual(got2.Logits, want.Logits) {
		t.Fatalf("file round-trip logits mismatch")
	}

	// Bad magic must fail.
	bad := append([]byte(nil), raw...)
	bad[0] = 'X'
	if _, err := decodeAuditLogits(bytes.NewReader(bad)); err == nil {
		t.Fatalf("expected error on bad magic")
	}
}

func TestParseAuditLogitsArgsAndHelpers(t *testing.T) {
	var stderr bytes.Buffer
	m, tok, tf, out, batch, kv, vram, ps, mc, es, et, ok, code := parseAuditLogitsArgs([]string{
		"--model", "/m", "--tokens", "200000,10,20", "--out", "/o.bin",
		"--kv-bits", "16", "--vram-gb", "12.5", "--max-ctx", "4096",
		"--eval-start", "1", "--eval-tail", "8", "--pin-spill-mib", "512",
	}, &stderr)
	if !ok || code != 0 {
		t.Fatalf("unexpected parse failure: ok=%v code=%d stderr=%s", ok, code, stderr.String())
	}
	if m != "/m" || tok != "200000,10,20" || tf != "" || out != "/o.bin" || batch != "" ||
		kv != 16 || vram != 12.5 || ps != 512 || mc != 4096 || es != 1 || et != 8 {
		t.Fatalf("unexpected parsed values")
	}

	// Missing required flags.
	stderr.Reset()
	if _, _, _, _, _, _, _, _, _, _, _, ok, code = parseAuditLogitsArgs([]string{"--model", "/m"}, &stderr); ok || code != 2 {
		t.Fatalf("expected exit code 2 for missing args, got ok=%v code=%d", ok, code)
	}

	// Invalid kv-bits.
	stderr.Reset()
	if _, _, _, _, _, _, _, _, _, _, _, ok, code = parseAuditLogitsArgs([]string{
		"--model", "/m", "--tokens", "1", "--out", "/o", "--kv-bits", "8",
	}, &stderr); ok || code != 2 {
		t.Fatalf("expected exit code 2 for invalid kv-bits, got ok=%v code=%d", ok, code)
	}

	// Both tokens and tokens-file rejected.
	stderr.Reset()
	if _, _, _, _, _, _, _, _, _, _, _, ok, code = parseAuditLogitsArgs([]string{
		"--model", "/m", "--tokens", "1", "--tokens-file", "/t", "--out", "/o",
	}, &stderr); ok || code != 2 {
		t.Fatalf("expected exit code 2 when both token flags given, got ok=%v code=%d", ok, code)
	}

	// parseTokenIDList handles commas and whitespace.
	ids, err := parseTokenIDList(" 200000, 42\n99\t7 ")
	if err != nil || !reflect.DeepEqual(ids, []int{200000, 42, 99, 7}) {
		t.Fatalf("parseTokenIDList failed: ids=%v err=%v", ids, err)
	}

	// resolveEvalPositionSet tail + explicit positions.
	set, err := resolveEvalPositionSet(10, nil, 1, 3)
	if err != nil || len(set) != 3 || !set[7] || !set[8] || !set[9] {
		t.Fatalf("unexpected tail set: %v err=%v", set, err)
	}
	set2, err := resolveEvalPositionSet(10, []int{0, 5}, 0, 0)
	if err != nil || len(set2) != 2 || !set2[0] || !set2[5] {
		t.Fatalf("unexpected explicit set: %v err=%v", set2, err)
	}
}

type mockAuditEngine struct {
	pos      int
	resets   int
	fullLog  []int
	greedy   []int
	vocab    int
	reuseBuf []float32
}

func (m *mockAuditEngine) Config() museglimmer.Config {
	return museglimmer.Config{TextConfig: museglimmer.TextConfig{VocabSize: m.vocab}}
}
func (m *mockAuditEngine) Stats() museglimmer.GenerateStats {
	return museglimmer.GenerateStats{FullKVBits: 16, MaxFullSlots: 64}
}
func (m *mockAuditEngine) Reset() { m.pos = 0; m.resets++ }
func (m *mockAuditEngine) ForwardToken(id int) ([]float32, error) {
	m.fullLog = append(m.fullLog, m.pos)
	for i := range m.reuseBuf {
		m.reuseBuf[i] = float32(m.pos*10 + i)
	}
	m.reuseBuf[id%m.vocab] = 999.0 + float32(m.pos)
	m.pos++
	return m.reuseBuf, nil
}
func (m *mockAuditEngine) ForwardTokenGreedy(id int) (int, error) {
	m.greedy = append(m.greedy, m.pos)
	m.pos++
	return id, nil
}
func (m *mockAuditEngine) Generate([]int, museglimmer.GenerateOptions) ([]int, museglimmer.GenerateStats, error) {
	return nil, museglimmer.GenerateStats{}, nil
}
func (m *mockAuditEngine) Close() error { return nil }

func TestRunAuditSequenceCopiesReusedBuffer(t *testing.T) {
	eng := &mockAuditEngine{vocab: 4, reuseBuf: make([]float32, 4)}
	tokens := []int{0, 1, 2, 3}
	dump, _, err := runAuditSequence(eng, tokens, map[int]bool{1: true, 3: true}, 16, 4)
	if err != nil {
		t.Fatalf("runAuditSequence: %v", err)
	}
	if eng.resets != 1 {
		t.Fatalf("expected 1 reset, got %d", eng.resets)
	}
	if !reflect.DeepEqual(eng.greedy, []int{0, 2}) || !reflect.DeepEqual(eng.fullLog, []int{1, 3}) {
		t.Fatalf("unexpected call routing: greedy=%v full=%v", eng.greedy, eng.fullLog)
	}
	if !reflect.DeepEqual(dump.Positions, []int32{1, 3}) || !reflect.DeepEqual(dump.Argmax, []int32{1, 3}) {
		t.Fatalf("unexpected positions/argmax: pos=%v argmax=%v", dump.Positions, dump.Argmax)
	}
	if dump.Logits[1] != 1000.0 || dump.Logits[4+3] != 1002.0 {
		t.Fatalf("reused buffer was not copied independently: %v", dump.Logits)
	}
}
