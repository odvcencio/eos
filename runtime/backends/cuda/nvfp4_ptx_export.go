//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

// NVFP4SM120PTX returns the embedded gzip-compressed Blackwell SM 12.0 NVFP4 PTX blob.
func NVFP4SM120PTX() []byte {
	return nvfp4SM120PTX
}
