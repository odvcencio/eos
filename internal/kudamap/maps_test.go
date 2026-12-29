package kudamap

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestKudaEntry(t *testing.T) {
	if _, err := Binary("add", "x()"); err == nil {
		t.Fatal("accepted invalid PTX entry")
	}
	if _, err := Binary("unknown", "x"); err == nil {
		t.Fatal("accepted unknown operation")
	}
}

func TestKudaModule(t *testing.T) {
	if !strings.HasPrefix(maps, header) || !strings.HasPrefix(norms, header) || !strings.HasPrefix(activations, header) || !strings.HasPrefix(Module(), header) || strings.Count(Module(), ".version") != 1 {
		t.Fatal("incompatible Kuda images")
	}
	for _, op := range []string{"add", "sub", "mul", "div", "add_inplace", "f32_to_bf16", "bf16_to_f32", "add_bf16", "add_inplace_bf16", "rms_f32", "rms_bf16", "add_rms_f32", "add_rms_bf16", "normalize", "layernorm", "layer_f32", "layer_bf16", "layer_grad_f32", "layer_grad_bf16", "rms_grad_f32", "rms_grad_bf16", "gelu", "gelu_bf16", "gelu_grad", "gelu_grad_bf16"} {
		code, err := Binary(op, "test_entry")
		if err != nil || bytes.Count(code, []byte(marker)) != 1 || !bytes.Contains(code, []byte(marker+"test_entry(")) {
			t.Fatalf("bad entry %s: %v", op, err)
		}
		if strings.HasPrefix(op, "gelu") && bytes.Count(code, []byte("ex2.approx.f32")) != 1 {
			t.Fatalf("expected a single exponential for %s", op)
		}
	}
}

func TestKudaRebuild(t *testing.T) {
	bin := os.Getenv("EOS_TEST_KUDA_BIN")
	if bin == "" {
		t.Skip("set EOS_TEST_KUDA_BIN to the self-hosted Kuda compiler")
	}
	for name, want := range map[string]string{"maps": maps, "gelu": activations} {
		path := filepath.Join(t.TempDir(), name+".ptx")
		if out, err := exec.Command(bin, "build", "--target=ptx", name+".kd", path).CombinedOutput(); err != nil {
			t.Fatalf("%s.kd: %v: %s", name, err, out)
		}
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(data, []byte(want)) {
			t.Fatalf("%s.ptx is stale, run go generate ./internal/kudamap", name)
		}
	}
	output, err := exec.Command(bin, "run", "norm.kd").Output()
	if err != nil {
		t.Fatalf("norm.kd: %v", err)
	}
	if !bytes.Equal(output, []byte(norms)) {
		t.Fatal("norm.ptx is stale, run go generate ./internal/kudamap")
	}
}
