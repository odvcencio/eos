package main

import (
	"encoding/json"
	"slices"
	"strings"
	"testing"

	eosruntime "m31labs.dev/eos/runtime"
)

func TestBackendsCLI(t *testing.T) {
	t.Run("table", func(t *testing.T) {
		out := captureRunOutput(t, []string{"backends"})
		lines := strings.Split(strings.TrimSpace(out), "\n")
		want := []string{"BACKEND", "cpu", "cuda", "metal", "vulkan", "webgpu", "directml"}
		if len(lines) != len(want) {
			t.Fatalf("unexpected table rows:\n%s", out)
		}
		for i, backend := range want {
			if !strings.HasPrefix(lines[i], backend+" ") {
				t.Errorf("row %d = %q, want %q first", i, lines[i], backend)
			}
		}
		cpu := strings.Join(strings.Fields(lines[1]), " ")
		if !strings.HasPrefix(cpu, "cpu true true false false false false ") {
			t.Errorf("unexpected CPU row: %q", lines[1])
		}
		directML := strings.Join(strings.Fields(lines[6]), " ")
		if !strings.HasPrefix(directML, "directml false false false false false true - ") {
			t.Errorf("unexpected DirectML row: %q", lines[6])
		}
	})

	t.Run("json", func(t *testing.T) {
		out := captureRunOutput(t, []string{"backends", "--json"})
		var got []eosruntime.BackendCapabilityReport
		if err := json.Unmarshal([]byte(out), &got); err != nil {
			t.Fatalf("decode backend reports: %v\n%s", err, out)
		}
		if want := eosruntime.ProbeBackendCapabilities(); !slices.Equal(got, want) {
			t.Errorf("backend reports = %+v, want %+v", got, want)
		}
	})

	t.Run("unexpected argument", func(t *testing.T) {
		out, err := captureRunOutputAndError(t, []string{"backends", "cuda"})
		if out != "" || err == nil || !strings.Contains(err.Error(), "eos backends [--json]") {
			t.Errorf("got output %q and error %v, want a usage error", out, err)
		}
	})
}
