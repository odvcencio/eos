//go:build unix

package qwen3tts

import (
	"fmt"
	"math"
	"os"
	"syscall"
)

type mappedShard struct {
	data []byte
}

func openMappedShard(path string, fileSize int64) (*mappedShard, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	if fileSize <= 0 {
		st, err := f.Stat()
		if err != nil {
			return nil, err
		}
		fileSize = st.Size()
	}
	if fileSize == 0 {
		return &mappedShard{}, nil
	}
	if fileSize > int64(math.MaxInt) {
		return nil, fmt.Errorf("safetensors shard %s too large to mmap (%d bytes)", path, fileSize)
	}
	data, err := syscall.Mmap(int(f.Fd()), 0, int(fileSize), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return nil, fmt.Errorf("mmap %s: %w", path, err)
	}
	return &mappedShard{data: data}, nil
}

func (m *mappedShard) readSlice(offset, length int64) ([]byte, error) {
	if m == nil {
		return nil, fmt.Errorf("safetensors shard is closed")
	}
	if offset < 0 || length < 0 || offset+length > int64(len(m.data)) {
		return nil, fmt.Errorf("safetensors slice [%d:%d] out of bounds (size %d)", offset, offset+length, len(m.data))
	}
	return m.data[offset : offset+length], nil
}

func (m *mappedShard) Close() error {
	if m == nil || m.data == nil {
		return nil
	}
	err := syscall.Munmap(m.data)
	m.data = nil
	return err
}
