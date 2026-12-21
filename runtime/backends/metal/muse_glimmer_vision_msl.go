package metal

import _ "embed"

//go:embed muse_glimmer_vision.metal
var museGlimmerVisionMetalSource string

// MuseGlimmerVisionMetalSource returns the embedded Metal shader source for the
// 50-layer Muse Glimmer 1.5 vision encoder (MXFP8 + NVFP4 + BF16).
func MuseGlimmerVisionMetalSource() string { return museGlimmerVisionMetalSource }
