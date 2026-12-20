//go:build !unix

package qwen3tts

import (
	"fmt"
	"io"
	"os"
)

type mappedShard struct {
	file *os.File
	size int64
}

func openMappedShard(path string, fileSize int64) (*mappedShard, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	if fileSize <= 0 {
		st, err := f.Stat()
		if err != nil {
			_ = f.Close()
			return nil, err
		}
		fileSize = st.Size()
	}
	return &mappedShard{file: f, size: fileSize}, nil
}

func (m *mappedShard) readSlice(offset, length int64) ([]byte, error) {
	if m == nil || m.file == nil {
		return nil, fmt.Errorf("safetensors shard is closed")
	}
	if offset < 0 || length < 0 || offset+length > m.size {
		return nil, fmt.Errorf("safetensors slice [%d:%d] out of bounds (size %d)", offset, offset+length, m.size)
	}
	if length == 0 {
		return nil, nil
	}
	buf := make([]byte, length)
	n, err := m.file.ReadAt(buf, offset)
	if err != nil && !(err == io.EOF && int64(n) == length) {
		return nil, err
	}
	if int64(n) != length {
		return nil, io.ErrUnexpectedEOF
	}
	return buf, nil
}

func (m *mappedShard) Close() error {
	if m == nil || m.file == nil {
		return nil
	}
	err := m.file.Close()
	m.file = nil
	return err
}
