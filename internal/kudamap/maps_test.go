package kudamap

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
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

func TestKudaRebuild(t *testing.T) {
	bin := os.Getenv("EOS_TEST_KUDA_BIN")
	if bin == "" {
		t.Skip("set EOS_TEST_KUDA_BIN to the self-hosted Kuda compiler")
	}
	path := filepath.Join(t.TempDir(), "maps.ptx")
	if out, err := exec.Command(bin, "build", "--target=ptx", "maps.kd", path).CombinedOutput(); err != nil {
		t.Fatalf("kuda: %v: %s", err, out)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(data, []byte(Module())) {
		t.Fatal("maps.ptx is stale, run go generate ./internal/kudamap")
	}
}
