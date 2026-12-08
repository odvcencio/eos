//go:build linux

package qwen4checkpoint

import (
	"io"
	"os"
	"syscall"
)

func fadviseDontNeed(f *os.File) {
	if f == nil {
		return
	}
	const posixFadvDontNeed = 4
	_, _, _ = syscall.Syscall6(syscall.SYS_FADVISE64, f.Fd(), 0, 0, posixFadvDontNeed, 0, 0)
}

func fadviseRandom(f *os.File) {
	if f == nil {
		return
	}
	const posixFadvRandom = 1
	_, _, _ = syscall.Syscall6(syscall.SYS_FADVISE64, f.Fd(), 0, 0, posixFadvRandom, 0, 0)
}

func readFileNoCache(path string) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() {
		fadviseDontNeed(f)
		_ = f.Close()
	}()
	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	size := info.Size()
	if size < 0 {
		return io.ReadAll(f)
	}
	buf := make([]byte, size)
	if _, err := io.ReadFull(f, buf); err != nil {
		return nil, err
	}
	return buf, nil
}
