package metal

import _ "embed"

// Each entry in this library can be passed by name to eosMetalCompileKernel.
//
//go:embed kernels.metal
var computeKernelSource string
