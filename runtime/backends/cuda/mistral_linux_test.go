//go:build linux && (amd64 || arm64)

package cuda

import (
	"os"
	"testing"
)

func TestMistralProjectorGPU(t *testing.T) {
	if os.Getenv("EOS_MISTRAL_GPU_TEST") != "1" {
		t.Skip("set EOS_MISTRAL_GPU_TEST=1")
	}
	p, err := NewMistralProjector(0)
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	if _, err = p.MatVec(123, 0, 1, 1, 1, 1, []float32{1}); err == nil {
		t.Fatal("accepted invalid handle")
	}
}
