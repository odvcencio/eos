//go:build linux && !amd64 && !arm64

package nvrtcguard

// Compile leaves unsupported Linux signal ABIs alone.
func Compile[T any](fn func() T) T { return fn() }
