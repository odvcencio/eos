//go:build !darwin || !cgo

package museglimmer

import (
	"errors"
	"testing"
	"unsafe"
)

func TestDFlash2MetalStub(t *testing.T) {
	if _, err := newDFlash2MetalEngine(nil, nil, nil, nil, 0, nil); !errors.Is(err, ErrMetalUnavailable) {
		t.Fatalf("constructor error = %v, want ErrMetalUnavailable", err)
	}
	m := &dflash2MetalEngine{}
	if _, err := m.DraftBatch(nil, nil, nil, 0, 1, 1); !errors.Is(err, ErrMetalUnavailable) { t.Fatalf("DraftBatch error = %v", err) }
	if m.MetalBytes() != 0 { t.Fatal("stub reports Metal allocations") }
	m.Close()
	_ = unsafe.Pointer(nil)
}
