//go:build darwin && cgo

package metal

import (
	"strings"
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

func TestMetalCompileComputeKernels(t *testing.T) {
	rt, err := newDeviceRuntime()
	if err != nil {
		if strings.Contains(err.Error(), "no Metal device") {
			t.Skip(err)
		}
		t.Fatal(err)
	}
	defer rt.close()
	for _, entry := range metalKernelEntries {
		t.Run(entry, func(t *testing.T) {
			kernel, err := rt.compileKernel(backend.CompiledKernel{Entry: entry, Source: computeKernelSource}, metalShapeUnsupported)
			if err != nil {
				t.Fatal(err)
			}
			kernel.close()
		})
	}
}
