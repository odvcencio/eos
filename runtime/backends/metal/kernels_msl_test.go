package metal

import (
	"strings"
	"testing"
)

var metalKernelEntries = []string{
	"eos_layernorm", "eos_rmsnorm", "eos_gelu", "eos_rope", "eos_q8_gemv", "eos_q4_gemv",
}

func TestMetalKernelSources(t *testing.T) {
	for _, entry := range metalKernelEntries {
		if !strings.Contains(computeKernelSource, "kernel void "+entry+"(") {
			t.Errorf("missing Metal compute entry %q", entry)
		}
	}
}
