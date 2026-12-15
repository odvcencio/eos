//go:build linux && (amd64 || arm64)

package cuda

import "github.com/ebitengine/purego"

// openCUDADriverLib dynamically loads the CUDA driver library.
func openCUDADriverLib() (uintptr, error) {
	return purego.Dlopen("libcuda.so.1", purego.RTLD_NOW|purego.RTLD_LOCAL)
}

// lookupCUDASym resolves a symbol from an open CUDA driver library.
func lookupCUDASym(lib uintptr, name string) (uintptr, error) {
	return purego.Dlsym(lib, name)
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
	return purego.Dlclose(lib)
}
