package webgpu

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func TestOmniWGSLKernels(t *testing.T) {
	naga, err := exec.LookPath("naga")
	if err != nil {
		t.Skip("naga is not in PATH")
	}
	for _, kernel := range OmniWGSLKernels() {
		t.Run(kernel.Entry, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), kernel.Entry+".wgsl")
			if err := os.WriteFile(path, []byte(kernel.Source), 0600); err != nil {
				t.Fatal(err)
			}
			if out, err := exec.Command(naga, path).CombinedOutput(); err != nil {
				t.Fatalf("naga validation: %v: %s", err, out)
			}
		})
	}
}
