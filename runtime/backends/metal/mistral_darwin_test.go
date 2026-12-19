//go:build darwin && cgo

package metal

import (
	"os"
	"testing"
)

func TestMistralProjectorGPUOptIn(t *testing.T) {
	if os.Getenv("EOS_MISTRAL_GPU_TEST") != "1" {
		t.Skip("set EOS_MISTRAL_GPU_TEST=1 to run Metal parity tests")
	}
	p, err := NewMistralProjector(0)
	if err != nil {
		t.Fatalf("create Metal Mistral projector: %v", err)
	}
	defer p.Close()
	if err := p.Free(0); err == nil {
		t.Fatal("Free accepted an invalid allocation handle")
	}
}
