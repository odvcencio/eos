//go:build linux && (amd64 || arm64)

// Package nvrtcguard preserves process signal handlers across NVRTC compilation.
package nvrtcguard

import (
	"sync"
	"unsafe"

	"golang.org/x/sys/unix"
)

// Linux rt_sigaction ABI on amd64 and arm64. The kernel signal mask is
// eight bytes, unlike libc's sigset_t. The pure-Go loader also needs this.
type action struct {
	handler  uintptr
	flags    uint64
	restorer uintptr
	mask     uint64
}

func sigaction(sig unix.Signal, set, get *action) error {
	_, _, errno := unix.RawSyscall6(unix.SYS_RT_SIGACTION, uintptr(sig),
		uintptr(unsafe.Pointer(set)), uintptr(unsafe.Pointer(get)), unsafe.Sizeof(action{}.mask), 0, 0)
	if errno != 0 {
		return errno
	}
	return nil
}

func overwritten(sig unix.Signal, before, after action) bool {
	const (
		onStack  = 0x08000000 // SA_ONSTACK
		sigInfo  = 0x4        // SA_SIGINFO
		restart  = 0x10000000 // SA_RESTART
		restorer = 0x04000000 // SA_RESTORER
	)
	// glibc signal() restores just the function pointer with a one-signal
	// mask. Leave a changed handler, SIG_DFL, SIG_IGN and custom actions alone.
	return before.handler > 1 && before.handler == after.handler &&
		before.flags&(onStack|sigInfo) == onStack|sigInfo &&
		after.flags&^restorer == restart && after.mask == 1<<(sig-1)
}

var compileMu sync.Mutex

// Compile serializes only the compiler calls that can touch process-wide
// dispositions. NVRTC 13 on WSL restores handlers with signal(), losing
// SA_ONSTACK, SA_SIGINFO and the mask. A later SIGTERM can crash the Go
// runtime on a goroutine stack even after signal.Notify has been called.
func Compile[T any](fn func() T) T {
	compileMu.Lock()
	defer compileMu.Unlock()
	signals := [...]unix.Signal{unix.SIGINT, unix.SIGTERM, unix.SIGXFSZ}
	var saved [len(signals)]action
	for i, sig := range signals {
		if sigaction(sig, nil, &saved[i]) != nil {
			saved[i] = action{}
		}
	}
	defer func() {
		for i, sig := range signals {
			var now action
			if sigaction(sig, nil, &now) == nil && overwritten(sig, saved[i], now) {
				_ = sigaction(sig, &saved[i], nil)
			}
		}
	}()
	return fn()
}

// Wrap protects a dynamically bound nvrtcCompileProgram, including retries.
func Wrap[P any](fn func(uintptr, int32, P) int32) func(uintptr, int32, P) int32 {
	return func(prog uintptr, n int32, opts P) int32 {
		return Compile(func() int32 { return fn(prog, n, opts) })
	}
}
