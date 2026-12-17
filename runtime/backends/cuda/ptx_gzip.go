//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"bytes"
	"compress/gzip"
	"fmt"
	"io"
	"sync"
)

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
	ptx, readErr := io.ReadAll(r)
	closeErr := r.Close()
	if readErr != nil {
		return "", readErr
	}
	if closeErr != nil {
		return "", closeErr
	}
	text := string(ptx)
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
