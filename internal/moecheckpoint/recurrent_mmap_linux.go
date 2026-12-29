//go:build linux

package moecheckpoint

import (
	"io"
	"os"
	"syscall"
)

func hasQ4FDHeadroom(needed, reserve int) bool {
	if needed < 0 || reserve < 0 {
		return false
	}
	var lim syscall.Rlimit
	if err := syscall.Getrlimit(syscall.RLIMIT_NOFILE, &lim); err != nil {
		return false
	}
	entries, err := os.ReadDir("/proc/self/fd")
	if err != nil {
		return false
	}
	// ReadDir closes its own directory FD after returning.
	used := uint64(len(entries))
	need := uint64(needed) + uint64(reserve)
	return used < lim.Cur && lim.Cur-used >= need
}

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
