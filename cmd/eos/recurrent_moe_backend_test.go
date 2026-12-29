package main

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	eosartifact "m31labs.dev/eos/artifact/eos"
	eos "m31labs.dev/eos/runtime"
)

func TestResolveRecurrentMoEBackend(t *testing.T) {
	darwinReports := []eos.BackendCapabilityReport{
		{Backend: eosartifact.BackendMetal, Compiled: true, Available: true, HardwareGPU: true},
	}
	linuxBothReports := []eos.BackendCapabilityReport{
		{Backend: eosartifact.BackendCUDA, Compiled: true, Available: true, HardwareGPU: true},
		{Backend: eosartifact.BackendVulkan, Compiled: true, Available: true, HardwareGPU: true},
	}
	linuxVulkanOnlyReports := []eos.BackendCapabilityReport{
		{Backend: eosartifact.BackendCUDA, Compiled: false, Available: false},
		{Backend: eosartifact.BackendVulkan, Compiled: true, Available: true, HardwareGPU: true},
	}

	cases := []struct {
		name     string
		req      string
		hostOnly bool
		os       string
		reports  []eos.BackendCapabilityReport
		want     string
		wantErr  bool
	}{
		{"darwin auto chooses metal", "", false, "darwin", darwinReports, "metal", false},
		{"darwin explicit auto chooses metal", "auto", false, "darwin", darwinReports, "metal", false},
		{"linux auto prefers cuda when available", "", false, "linux", linuxBothReports, "cuda", false},
		{"linux auto falls back to hardware vulkan", "auto", false, "linux", linuxVulkanOnlyReports, "vulkan", false},
		{"explicit vulkan on linux", "vulkan", false, "linux", linuxBothReports, "vulkan", false},
		{"explicit metal", "metal", false, "darwin", darwinReports, "metal", false},
		{"explicit cpu", "cpu", false, "linux", linuxBothReports, "cpu", false},
		{"host-only forces cpu", "", true, "darwin", darwinReports, "cpu", false},
		{"host-only conflicts with metal", "metal", true, "darwin", darwinReports, "", true},
		{"host-only conflicts with vulkan", "vulkan", true, "linux", linuxBothReports, "", true},
		{"unsupported backend rejected", "directml", false, "windows", linuxBothReports, "", true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := resolveRecurrentMoEBackend(tc.req, tc.hostOnly, tc.os, tc.reports)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error, got %q", got)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got != tc.want {
				t.Fatalf("got %q, want %q", got, tc.want)
			}
		})
	}
}

func TestNormalizeRecurrentMoEStage(t *testing.T) {
	for _, validGPU := range []string{"gpu", "cuda", "metal", "vulkan", " CUDA ", "Metal"} {
		if !isRecurrentMoEGPUStage(validGPU) {
			t.Errorf("expected %q to be recognized as GPU stage", validGPU)
		}
	}
	if normalizeRecurrentMoEStage("cpu") != "cpu" || isRecurrentMoEGPUStage("cpu") {
		t.Errorf("cpu should normalize to cpu")
	}
	if normalizeRecurrentMoEStage("invalid") != "" {
		t.Errorf("invalid stage should normalize to empty string")
	}
}

func TestPackRecurrentMoENeedleCLIAndNeedleIndex(t *testing.T) {
	peftDir := t.TempDir()
	outDir := t.TempDir()
	outFile := filepath.Join(outDir, "go-fix.eosn")
	idxFile := filepath.Join(outDir, "needle.idx")

	if err := os.WriteFile(filepath.Join(peftDir, "adapter_config.json"),
		[]byte(`{"peft_type":"LORA","r":2,"lora_alpha":4.0,"base_model_name_or_path":"test-org/recurrent-sparse-moe-test"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	// Write a minimal valid PEFT adapter_model.safetensors targeting layer 0 shared_expert.down_proj.
	aVals := make([]float32, 2*512)
	bVals := make([]float32, 2048*2)
	aVals[0], bVals[0] = 0.5, 0.25
	hdr := map[string]any{
		"base_model.model.model.language_model.layers.0.mlp.shared_expert.down_proj.lora_A.weight": map[string]any{
			"dtype": "F32", "shape": []int64{2, 512}, "data_offsets": []int64{0, int64(len(aVals) * 4)},
		},
		"base_model.model.model.language_model.layers.0.mlp.shared_expert.down_proj.lora_B.weight": map[string]any{
			"dtype": "F32", "shape": []int64{2048, 2}, "data_offsets": []int64{int64(len(aVals) * 4), int64((len(aVals) + len(bVals)) * 4)},
		},
	}
	hdrJSON, err := json.Marshal(hdr)
	if err != nil {
		t.Fatal(err)
	}
	raw := make([]byte, 8+len(hdrJSON)+(len(aVals)+len(bVals))*4)
	binary.LittleEndian.PutUint64(raw[0:8], uint64(len(hdrJSON)))
	copy(raw[8:8+len(hdrJSON)], hdrJSON)
	pos := 8 + len(hdrJSON)
	for _, v := range aVals {
		binary.LittleEndian.PutUint32(raw[pos:], math.Float32bits(v))
		pos += 4
	}
	for _, v := range bVals {
		binary.LittleEndian.PutUint32(raw[pos:], math.Float32bits(v))
		pos += 4
	}
	if err := os.WriteFile(filepath.Join(peftDir, "adapter_model.safetensors"), raw, 0o644); err != nil {
		t.Fatal(err)
	}

	out := captureRunOutput(t, []string{
		"pack-recurrent-moe-needle",
		"--adapter", peftDir,
		"--out", outFile,
		"--id", "go-fix",
		"--lang", "go",
		"--tags", "go,errors",
		"--desc", "Fix Go error wrapping",
		"--json",
	})
	var report struct {
		Status      string `json:"status"`
		ID          string `json:"id"`
		Projections int    `json:"projections"`
		Rank        int    `json:"rank"`
	}
	if err := json.Unmarshal([]byte(out), &report); err != nil {
		t.Fatalf("decode pack report: %v\n%s", err, out)
	}
	if report.Status != "ok" || report.ID != "go-fix" || report.Projections != 1 || report.Rank != 2 {
		t.Fatalf("unexpected pack report: %+v", report)
	}

	// Verify `eos needle-index` indexes the packed `.eosn` v2 file directly!
	idxOut := captureRunOutput(t, []string{
		"needle-index",
		"--dir", outDir,
		"--out", idxFile,
		"--json",
	})
	if !strings.Contains(idxOut, `"count": 1`) && !strings.Contains(idxOut, `"count":1`) {
		t.Fatalf("unexpected needle-index output on .eosn dir: %s", idxOut)
	}
}

func TestServeRecurrentMoETrainingOptions(t *testing.T) {
	for _, tc := range []struct {
		args []string
		want string
	}{
		{[]string{"--recurrent-moe-trace-in", "teacher.json"}, "--recurrent-moe-trace-out"},
		{[]string{"--recurrent-moe-trace-out", "states.jsonl"}, "--recurrent-moe-trace-in"},
		{[]string{"--recurrent-moe-trace-in", "teacher.json", "--recurrent-moe-trace-out", "states.jsonl"}, "--recurrent-moe-shared-prefix"},
		{[]string{"--recurrent-moe-evidence-adapter", "adapter.json", "--recurrent-moe-max-batch", "2"}, "--recurrent-moe-max-batch"},
		{[]string{"--recurrent-moe-semantic-adapter", "strings.json", "--recurrent-moe-max-batch", "2"}, "--recurrent-moe-max-batch"},
		{[]string{"--recurrent-moe-semantic-adapter", "strings.json", "--recurrent-moe-max-batch", "1", "--recurrent-moe-evidence-adapter", "numbers.json"}, "numeric adapter"},
		{[]string{"--recurrent-moe-evidence-adapter", "adapter.json", "--recurrent-moe-max-batch", "1", "--recurrent-moe-trace-in", "teacher.json"}, "without tracing"},
	} {
		args := append([]string{"serve", "--recurrent-moe-cache", t.TempDir()}, tc.args...)
		if _, err := captureRunOutputAndError(t, args); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%v: expected error containing %q, got %v", tc.args, tc.want, err)
		}
	}
}

func TestServeRecurrentMoEPagedQ4(t *testing.T) {
	base := []string{"serve", "--recurrent-moe-cache", t.TempDir(), "--recurrent-moe-profile", "resident",
		"--lm-backend", "cuda", "--recurrent-moe-expert-format", "q4", "--recurrent-moe-expert-storage", "disk",
		"--recurrent-moe-q4-cache-mib", "8192"}
	// These flags must pass the early GPU stage checks and reach the
	// incompatible UVA check before opening a checkpoint.
	args := append(base, "--recurrent-moe-device-readout", "--recurrent-moe-continuation-cache",
		"--recurrent-moe-prefix-cache-mib", "64", "--recurrent-moe-expert-uva-banks", "1")
	if _, err := captureRunOutputAndError(t, args); err == nil || !strings.Contains(err.Error(), "paged Q4 does not support") {
		t.Fatalf("expected paged Q4 UVA validation, got %v", err)
	}
	args = append(base, "--recurrent-moe-q4-cache-policy", "segmented", "--recurrent-moe-max-batch", "2", "--recurrent-moe-kv-format", "q4", "--recurrent-moe-expert-uva-banks", "1")
	if _, err := captureRunOutputAndError(t, args); err == nil || !strings.Contains(err.Error(), "paged Q4 does not support") {
		t.Fatalf("explicit paged Q4 batch should reach UVA validation, got %v", err)
	}
	args = append(base, "--recurrent-moe-q4-cache-policy", "segmented", "--recurrent-moe-q4-cache-mib", "0")
	if _, err := captureRunOutputAndError(t, args); err == nil || !strings.Contains(err.Error(), "requires a positive") {
		t.Fatalf("expected segmented cache budget error, got %v", err)
	}
	for _, tc := range []struct{ flag, value, want string }{
		{"--recurrent-moe-q4-cache-policy", "unknown", "lru or segmented"},
		{"--recurrent-moe-q4-cache-mib", "-1", "nonnegative MiB"},
		{"--recurrent-moe-q4-cache-mib", "8796093022208", "nonnegative MiB"},
		{"--recurrent-moe-profile", "auto", "paged Q4 requires"},
		{"--recurrent-moe-expert-storage", "gpu", "paged Q4 requires"},
		{"--recurrent-moe-max-batch", "17", "between 0 and 16"},
		{"--recurrent-moe-expert-uva-banks", "1", "paged Q4 does not support"},
		{"--recurrent-moe-dense-format", "q8", "paged Q4 requires"},
		{"--lm-backend", "cpu", "paged Q4 requires"},
	} {
		t.Run(tc.flag+"="+tc.value, func(t *testing.T) {
			if _, err := captureRunOutputAndError(t, append(base, tc.flag, tc.value)); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("expected %q, got %v", tc.want, err)
			}
		})
	}
}

func TestServeRecurrentMoEProfileAndDefaultTTCValidation(t *testing.T) {
	if _, err := captureRunOutputAndError(t, []string{"serve", "--recurrent-moe-profile", "bogus"}); err == nil || !strings.Contains(err.Error(), "--recurrent-moe-profile") {
		t.Fatalf("expected --recurrent-moe-profile validation error, got %v", err)
	}
	if _, err := captureRunOutputAndError(t, []string{"serve", "--recurrent-moe-default-ttc", "auto"}); err == nil || !strings.Contains(err.Error(), "--recurrent-moe-cache") {
		t.Fatalf("expected --recurrent-moe-default-ttc requires --recurrent-moe-cache error, got %v", err)
	}
	if _, err := captureRunOutputAndError(t, []string{"serve", "--recurrent-moe-adaptive-entropy", "0"}); err == nil || !strings.Contains(err.Error(), "--recurrent-moe-adaptive-entropy") {
		t.Fatalf("expected --recurrent-moe-adaptive-entropy > 0 error, got %v", err)
	}
	if _, err := captureRunOutputAndError(t, []string{"serve", "--recurrent-moe-kv-format", "q4"}); err == nil || !strings.Contains(err.Error(), "--recurrent-moe-cache") {
		t.Fatalf("expected --recurrent-moe-kv-format requires --recurrent-moe-cache error, got %v", err)
	}
	if _, err := captureRunOutputAndError(t, []string{"serve", "--recurrent-moe-cache", "/tmp/nonexistent-recurrent-moe", "--recurrent-moe-kv-format", "q2"}); err == nil || !strings.Contains(err.Error(), "--recurrent-moe-kv-format") {
		t.Fatalf("expected invalid --recurrent-moe-kv-format error, got %v", err)
	}
}

func TestResolveMoEBackend(t *testing.T) {
	darwinReports := []eos.BackendCapabilityReport{
		{Backend: eosartifact.BackendMetal, Compiled: true, Available: true, HardwareGPU: true},
	}
	darwinNoMetalReports := []eos.BackendCapabilityReport{
		{Backend: eosartifact.BackendMetal, Compiled: false, Available: false},
	}
	linuxBothReports := []eos.BackendCapabilityReport{
		{Backend: eosartifact.BackendCUDA, Compiled: true, Available: true, HardwareGPU: true},
		{Backend: eosartifact.BackendVulkan, Compiled: true, Available: true, HardwareGPU: true},
	}
	linuxVulkanOnlyReports := []eos.BackendCapabilityReport{
		{Backend: eosartifact.BackendCUDA, Compiled: false, Available: false},
		{Backend: eosartifact.BackendVulkan, Compiled: true, Available: true, HardwareGPU: true},
	}
	noneReports := []eos.BackendCapabilityReport{
		{Backend: eosartifact.BackendCUDA, Compiled: false, Available: false},
		{Backend: eosartifact.BackendVulkan, Compiled: false, Available: false},
		{Backend: eosartifact.BackendMetal, Compiled: false, Available: false},
	}

	cases := []struct {
		name     string
		req      string
		hostOnly bool
		os       string
		reports  []eos.BackendCapabilityReport
		want     string
		wantErr  bool
	}{
		{"darwin auto chooses metal", "", false, "darwin", darwinReports, "metal", false},
		{"darwin explicit auto chooses metal", "auto", false, "darwin", darwinReports, "metal", false},
		{"darwin auto falls back to cpu without metal", "auto", false, "darwin", darwinNoMetalReports, "cpu", false},
		{"darwin explicit metal", "metal", false, "darwin", darwinReports, "metal", false},
		{"windows auto prefers cuda when available", "auto", false, "windows", linuxBothReports, "cuda", false},
		{"windows auto falls back to hardware vulkan", "", false, "windows", linuxVulkanOnlyReports, "vulkan", false},
		{"windows auto falls back to cpu", "auto", false, "windows", noneReports, "cpu", false},
		{"linux auto prefers cuda when available", "", false, "linux", linuxBothReports, "cuda", false},
		{"linux auto falls back to hardware vulkan", "auto", false, "linux", linuxVulkanOnlyReports, "vulkan", false},
		{"linux auto falls back to cpu", "auto", false, "linux", noneReports, "cpu", false},
		{"explicit vulkan on linux", "vulkan", false, "linux", linuxBothReports, "vulkan", false},
		{"explicit cuda on windows", "cuda", false, "windows", linuxBothReports, "cuda", false},
		{"explicit cpu", "cpu", false, "linux", linuxBothReports, "cpu", false},
		{"host-only forces cpu", "", true, "darwin", darwinReports, "cpu", false},
		{"host-only allows explicit cpu", "cpu", true, "linux", linuxBothReports, "cpu", false},
		{"host-only conflicts with metal", "metal", true, "darwin", darwinReports, "", true},
		{"host-only conflicts with vulkan", "vulkan", true, "linux", linuxBothReports, "", true},
		{"host-only conflicts with cuda", "cuda", true, "windows", linuxBothReports, "", true},
		{"unsupported backend rejected", "directml", false, "windows", linuxBothReports, "", true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := resolveMoEBackend(tc.req, tc.hostOnly, tc.os, tc.reports)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error, got %q", got)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got != tc.want {
				t.Fatalf("got %q, want %q", got, tc.want)
			}
		})
	}
}

func TestMoESpeculativeAndKVParsing(t *testing.T) {
	for _, tc := range []struct {
		value  string
		prompt bool
		loop   bool
		on     bool
	}{
		{"off", false, false, false},
		{"", false, false, false},
		{"prompt", true, false, true},
		{"loop", false, true, true},
		{"auto", true, true, true},
	} {
		cfg, on, err := parseMoESpeculative(tc.value)
		if err != nil {
			t.Fatalf("parseMoESpeculative(%q): %v", tc.value, err)
		}
		if on != tc.on || cfg.EnablePromptLookup != tc.prompt || cfg.EnableLoopEarlyExit != tc.loop {
			t.Errorf("parseMoESpeculative(%q) = %+v on=%v, want prompt=%v loop=%v on=%v", tc.value, cfg, on, tc.prompt, tc.loop, tc.on)
		}
	}
	if _, _, err := parseMoESpeculative("bogus"); err == nil {
		t.Fatal("expected bogus speculative mode to be rejected")
	}
	for value, want := range map[string]eos.LoopedKVFormat{
		"":     eos.LoopedKVFP32,
		"fp32": eos.LoopedKVFP32,
		"q8":   eos.LoopedKVQ8,
		"q4":   eos.LoopedKVQ4,
	} {
		got, err := parseMoEKVFormat(value)
		if err != nil {
			t.Fatalf("parseMoEKVFormat(%q): %v", value, err)
		}
		if got != want {
			t.Errorf("parseMoEKVFormat(%q) = %q, want %q", value, got, want)
		}
	}
	if _, err := parseMoEKVFormat("q2"); err == nil {
		t.Fatal("expected bogus KV format to be rejected")
	}
}
