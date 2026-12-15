//go:build windows && amd64

package cuda

import (
	"syscall"

	"github.com/ebitengine/purego"
)

// openCUDADriverLib dynamically loads the CUDA driver library (nvcuda.dll).
func openCUDADriverLib() (uintptr, error) {
	handle, err := syscall.LoadLibrary("nvcuda.dll")
	if err != nil {
		return 0, err
	}
	return uintptr(handle), nil
}

// lookupCUDASym resolves a symbol from an open CUDA driver library.
func lookupCUDASym(lib uintptr, name string) (uintptr, error) {
	return syscall.GetProcAddress(syscall.Handle(lib), name)
}

// registerCUDAFunc binds a Go function value to a driver symbol address.
func registerCUDAFunc(fptr any, addr uintptr) {
	purego.RegisterFunc(fptr, addr)
}

// closeCUDADriverLib unloads a CUDA driver library opened by openCUDADriverLib.
func closeCUDADriverLib(lib uintptr) error {
	if lib == 0 {
		return nil
	}
	return syscall.FreeLibrary(syscall.Handle(lib))
}
