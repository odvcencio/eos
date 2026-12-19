package zygotepool

import (
	"encoding/json"
	"flag"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestMain(m *testing.M) {
	// Subprocess helper mode for persistent Unix-socket worker tests.
	if os.Getenv("EOS_ZYGOTE_WORKER") == "1" {
		sock := flag.String("socket", "", "unix socket path")
		flag.Parse()
		_ = ServeUnixWorker(*sock, func(req EvalRequest) EvalResponse {
			return EvalResponse{ID: req.ID, OK: true, Result: req.Payload}
		})
		return
	}
	os.Exit(m.Run())
}

func TestZygotePoolLatencyAndGPULock(t *testing.T) {
	self, err := os.Executable()
	if err != nil {
		t.Fatalf("os.Executable: %v", err)
	}
	t.Setenv("EOS_ZYGOTE_WORKER", "1")
	lockFile := filepath.Join(t.TempDir(), "gpu.lock")

	pool, err := NewPool(2, self, nil, lockFile)
	if err != nil {
		t.Fatalf("NewPool: %v", err)
	}
	defer pool.Close()

	// Warmup call.
	payload := json.RawMessage(`{"x":1}`)
	if _, err := pool.Call(EvalRequest{Op: "echo", Payload: payload}, true); err != nil {
		t.Fatalf("warmup call: %v", err)
	}

	const calls = 20
	t0 := time.Now()
	for i := 0; i < calls; i++ {
		resp, err := pool.Call(EvalRequest{Op: "echo", Payload: payload}, true)
		if err != nil || !resp.OK {
			t.Fatalf("call %d failed: %+v err=%v", i, resp, err)
		}
	}
	warmAvgMS := float64(time.Since(t0)) / float64(time.Millisecond) / calls

	// Cold spawn baseline (1 process spawn + exit with worker mode disabled).
	t1 := time.Now()
	cmd := exec.Command(self, "-test.run=^$")
	cmd.Env = append(os.Environ(), "EOS_ZYGOTE_WORKER=0")
	if err := cmd.Run(); err != nil {
		t.Fatalf("cold baseline: %v", err)
	}
	coldMS := float64(time.Since(t1)) / float64(time.Millisecond)
	t.Logf("ZygotePool warm Unix-socket+flock RPC: %.3f ms/call vs cold spawn %.2f ms (%.1fx faster)", warmAvgMS, coldMS, coldMS/warmAvgMS)
}

func TestBriefCompilerAndLinter(t *testing.T) {
	text, err := CompileBrief(HarnessState{
		Title:       "Eos Wave X",
		ActiveWave:  "X",
		CommitSHA:   "6417157",
		Objective:   "Verify SM120 gates, Theseus self-spec, JSD/CE, and ZygotePool.",
		Metrics:     []string{"Q4 32K KV: 117 MiB", "ptxas spill: 0 B"},
		Constraints: []string{"No os.fork() for CUDA workers"},
		NextActions: []string{"Run live SM120 cold-L2 benches"},
	})
	if err != nil {
		t.Fatalf("CompileBrief: %v", err)
	}
	if errs := LintBrief(text, []string{"ONE complete python block"}); len(errs) != 0 {
		t.Fatalf("unexpected lint errors: %v", errs)
	}
	bad := text + "\nPlease output ONE complete python block.\n" + strings.Repeat("line\n", MaxBriefLines)
	errs := LintBrief(bad, []string{"ONE complete python block"})
	if len(errs) != 2 {
		t.Fatalf("expected 2 lint errors, got %v", errs)
	}
}
