//go:build (linux && (amd64 || arm64 || cgo)) || (windows && amd64)

package cuda

import (
	"bytes"
	"compress/gzip"
	_ "embed"
	"encoding/binary"
	"fmt"
	"io"
	"sync"
	"unsafe"
)

//go:embed kuda_looped.ptx.gz
var kudaLoopedPTX []byte

//go:embed kuda_readout.ptx.gz
var kudaReadoutPTX []byte

var ptxGzipCache sync.Map // map[*byte]string

func decompressPTX(gz []byte) (string, error) {
	if len(gz) == 0 {
		return "", fmt.Errorf("empty compressed PTX")
	}
	key := &gz[0]
	if value, ok := ptxGzipCache.Load(key); ok {
		return value.(string), nil
	}
	r, err := gzip.NewReader(bytes.NewReader(gz))
	if err != nil {
		return "", err
	}
	var buf bytes.Buffer
	if len(gz) >= 18 {
		hint := binary.LittleEndian.Uint32(gz[len(gz)-4:])
		if hint > 64<<20 {
			hint = 64 << 20
		}
		buf.Grow(int(hint) + 1)
	}
	_, readErr := io.Copy(&buf, r)
	closeErr := r.Close()
	if readErr != nil {
		return "", readErr
	}
	if closeErr != nil {
		return "", closeErr
	}
	ptx := buf.Bytes()
	// The string takes ownership of this buffer's backing storage. Do not
	// mutate or reuse buf after creating it.
	text := unsafe.String(unsafe.SliceData(ptx), len(ptx))
	actual, _ := ptxGzipCache.LoadOrStore(key, text)
	return actual.(string), nil
}

func loadPTXGZ(load func(*uintptr, string) int32, mod *uintptr, gz []byte) int32 {
	ptx, err := decompressPTX(gz)
	if err != nil {
		return -1
	}
	return load(mod, ptx)
}
