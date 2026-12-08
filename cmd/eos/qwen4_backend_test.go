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

func TestResolveQwen4Backend(t *testing.T) {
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
			got, err := resolveQwen4Backend(tc.req, tc.hostOnly, tc.os, tc.reports)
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

func TestNormalizeQwen4Stage(t *testing.T) {
	for _, validGPU := range []string{"gpu", "cuda", "metal", "vulkan", " CUDA ", "Metal"} {
		if !isQwen4GPUStage(validGPU) {
			t.Errorf("expected %q to be recognized as GPU stage", validGPU)
		}
	}
	if normalizeQwen4Stage("cpu") != "cpu" || isQwen4GPUStage("cpu") {
		t.Errorf("cpu should normalize to cpu")
	}
	if normalizeQwen4Stage("invalid") != "" {
		t.Errorf("invalid stage should normalize to empty string")
	}
}

func TestPackQwen4NeedleCLIAndNeedleIndex(t *testing.T) {
	peftDir := t.TempDir()
	outDir := t.TempDir()
	outFile := filepath.Join(outDir, "go-fix.eosn")
	idxFile := filepath.Join(outDir, "needle.idx")

	if err := os.WriteFile(filepath.Join(peftDir, "adapter_config.json"),
		[]byte(`{"peft_type":"LORA","r":2,"lora_alpha":4.0,"base_model_name_or_path":"Qwen/Qwen4-35B-A3B"}`), 0o644); err != nil {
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
		"pack-qwen4-needle",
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

func TestServeQwen4ProfileAndDefaultTTCValidation(t *testing.T) {
	if _, err := captureRunOutputAndError(t, []string{"serve", "--qwen4-profile", "bogus"}); err == nil || !strings.Contains(err.Error(), "--qwen4-profile") {
		t.Fatalf("expected --qwen4-profile validation error, got %v", err)
	}
	if _, err := captureRunOutputAndError(t, []string{"serve", "--qwen4-default-ttc", "auto"}); err == nil || !strings.Contains(err.Error(), "--qwen4-cache") {
		t.Fatalf("expected --qwen4-default-ttc requires --qwen4-cache error, got %v", err)
	}
	if _, err := captureRunOutputAndError(t, []string{"serve", "--qwen4-adaptive-entropy", "0"}); err == nil || !strings.Contains(err.Error(), "--qwen4-adaptive-entropy") {
		t.Fatalf("expected --qwen4-adaptive-entropy > 0 error, got %v", err)
	}
	if _, err := captureRunOutputAndError(t, []string{"serve", "--qwen4-kv-format", "q4"}); err == nil || !strings.Contains(err.Error(), "--qwen4-cache") {
		t.Fatalf("expected --qwen4-kv-format requires --qwen4-cache error, got %v", err)
	}
	if _, err := captureRunOutputAndError(t, []string{"serve", "--qwen4-cache", "/tmp/nonexistent-qwen4", "--qwen4-kv-format", "q2"}); err == nil || !strings.Contains(err.Error(), "--qwen4-kv-format") {
		t.Fatalf("expected invalid --qwen4-kv-format error, got %v", err)
	}
}
