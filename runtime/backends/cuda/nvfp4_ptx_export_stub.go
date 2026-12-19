//go:build !((linux && (amd64 || arm64)) || (windows && amd64))

package cuda

// NVFP4SM120PTX returns nil on platforms without the embedded SM 12.0 NVFP4 PTX.
func NVFP4SM120PTX() []byte {
	return nil
}
