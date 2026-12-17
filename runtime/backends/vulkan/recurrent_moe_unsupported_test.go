//go:build (linux || windows) && cgo

package vulkan

import (
	"strings"
	"testing"
)

func TestRecurrentMoEStandaloneOperationsUnsupported(t *testing.T) {
	s := &vkRecurrentMoESession{}
	if err := s.ForwardDeltaNetToken(0, nil, nil); err == nil || !strings.Contains(err.Error(), "does not support standalone") {
		t.Fatalf("DeltaNet error = %v", err)
	}
	if err := s.ForwardIndexedAttentionToken(0, nil, nil, nil); err == nil || !strings.Contains(err.Error(), "does not support standalone") {
		t.Fatalf("indexed attention error = %v", err)
	}
}
